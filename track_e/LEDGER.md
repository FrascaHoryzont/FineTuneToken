# Track E experiment ledger

Every attempted run, including failed and superseded ones (`AGENTS.md`,
`docs/PROTOCOL.md` §74). Newest section last. Raw evidence for each entry is in
[`evidence/`](evidence/); scripts are in [`scripts/`](scripts/).

## Common setup (all entries below unless stated)

| | |
|---|---|
| Code | commit `87c7ed3` (`train_sft.py`, `chat.py` unmodified) |
| Base checkpoint | `baselines/50b/final_l3_mix.pt`, sha256 `957249a4…7a7898`, 49,999,872,000 inherited pretraining tokens |
| Data | `data/train.jsonl` sha256 `7ec4a07f…dd63` (13,183 conv.), `data/dev.jsonl` sha256 `52023742…91b3` (732 conv., 66,977 assistant targets) |
| Budget | 1,000,000 non-padding input tokens (`--max-sft-tokens 1000000`), 1 epoch touched |
| Optimizer | AdamW, cosine decay to 0, warmup 3%, grad clip 1.0, 32 conversations per update |
| Seed | 1337 only, so all results are **preliminary** |
| Hardware | 1x RTX 4070 12 GB (200 W limit), WSL2 Ubuntu 24.04, torch 2.8.0+cu128, flash-attn 2.8.3.post1, liger-kernel 0.8.4, bf16. Not the 3090 used for pretraining. |
| Owner | Andreca |

Dev loss is always the assistant-token (`response`-mask) loss, so `response` and
`all` runs are compared on the same quantity.

## 2026-12-08: pilot

| Run | Mode | LR | mb x ga | Updates | Tokens | Supervised | Wall s | Peak GiB | Final dev | git dirty |
|---|---|---|---|---|---|---|---|---|---|---|
| `pilot_response_1m` | response | 1e-5 | 8x4 | 199 | 1,001,892 | 491,687 | 980 | 16.4 | 2.3065 | True* |
| `pilot_response_1m_mb4` | response | 1e-5 | 4x8 | 178 | 1,003,057 | 485,782 | 161 | 10.5 | 2.3120 | False |

- **`pilot_response_1m` is superseded, kept on record.** Micro-batch 8 needed
  16.4 GiB on a 12 GiB card; the driver spilled into shared system memory, so
  its 980 s is not a valid timing. *`git_dirty` was caused only by a stray
  untracked `install.log` in the repo root (no code change); it was moved out
  before the next run.
- `pilot_response_1m_mb4` reruns it with the same 32 conversations per update.
  It is also the `response @ 1e-5` point of the sweep below.
- Pre-clip |g| was between 1.9 and 6.7 at every logged update (every 10th) of
  every run in this ledger, so updates are routinely clipped at 1.0 and the
  effective step is smaller than the nominal LR.
- **Micro-batch size changes the data.** `Plan` length-buckets conversations per
  micro-batch (`bucket_indices`), so a different micro-batch size selects a
  different set and order of conversations under the same token budget (199 vs
  178 updates above). Decision: **micro-batch 4 x grad-accum 8 for every
  comparison run**, on every machine.

## 2026-12-08: learning-rate sweep

Same setup as `pilot_response_1m_mb4`; only `--loss-mode` and `--lr` change.
Selection on dev loss only.

| Run | Mode | LR | Wall s | Peak GiB | Final dev |
|---|---|---|---|---|---|
| `sweep_response_lr5e-6` | response | 5e-6 | 165 | 10.5 | 2.3463 |
| `pilot_response_1m_mb4` | response | 1e-5 | 161 | 10.5 | 2.3120 |
| `sweep_response_lr5e-5` | response | **5e-5** | 164 | 10.5 | **2.2912** |
| `sweep_response_lr1e-4` | response | 1e-4 | 165 | 10.5 | 2.3244 |
| `sweep_all_lr5e-6` | all | 5e-6 | 195 | 11.1 | 2.3576 |
| `sweep_all_lr1e-5` | all | 1e-5 | 193 | 11.1 | 2.3244 |
| `sweep_all_lr5e-5` | all | **5e-5** | 191 | 11.1 | **2.2890** |
| `sweep_all_lr1e-4` | all | 1e-4 | 191 | 11.1 | 2.3082 |

All runs: 178 updates, 1,003,057 tokens processed; supervised 485,782
(`response`) or 1,003,057 (`all`); exit 0; git clean.

1e-4 was added after 5e-5 came out best at the top of the planned grid
(5e-6 / 1e-5 / 5e-5), to bracket the optimum. It was worse in both modes.

**Decision: LR 5e-5 for both modes** (one LR per mode, as agreed; both happen
to pick the same value). Preliminary: one seed, 1M-token pilot budget.

## 2026-12-08: base-model dev loss

`scripts/dev_loss.py` on the base checkpoint (6 s): **2.6441** over 66,977
targets. Method check: the same script on `pilot_response_1m_mb4/sft_final.pt`
gives 2.311971…, identical to that run's logged final dev loss. So SFT at 5e-5
lowers dev loss by ~0.35 in both modes. Every LR was already below the base at
its first dev evaluation (update 25).

## 2026-12-09: does the model learn to stop?

`scripts/stopcheck.py`: `chat.py` generation, greedy, `--max-new-tokens 512`,
batch 16, on 100 dev prompts (random sample, seed 1337, user turn only; ids in
`evidence/stopcheck/dev_prompts_100_ids.txt`). Only counts were looked at; no
response text was read. Reference answers for these prompts: median 47 tokens,
3 of 100 longer than 512.

| Model | Ends with `<\|assistant_end\|>` | Ends with `<\|bos\|>` | Hits 512 cap | Median tokens | Gen. s |
|---|---|---|---|---|---|
| base | 0 | 11 | 89 | 512 | 580 |
| `response` @ 5e-5 | **90** | 0 | 10 | 30 | 227 |
| `all` @ 5e-5 | **84** | 0 | 16 | 36.5 | 194 |

`chat.py` reports both stop tokens as `stop_token`; the script separates them,
because only `<|assistant_end|>` means the chat template's stop was learned.

**Decision: no role-token reset.** After 1M tokens both modes end most answers
with `<|assistant_end|>`, so the agreed condition for an extra reset pilot
(model does not learn to stop) is not met. This applies identically to
`response`, `all` and the ablation. Note for the report: `response` stops a bit
more often (90 vs 84 of 100; one seed, small sample, not tested for
significance), the direction `docs/SFT.md` anticipates; if `response` wins on
IFEval, stopping behaviour must be reported as a possible mechanism.

## 2026-12-10: IFEval subset frozen and evaluator ready

Protocol, subset and scorer: [`ifeval/PROTOCOL.md`](ifeval/PROTOCOL.md).

- Eval tools installed in the training venv: `requirements-eval.txt`
  (lm-eval @ `d6de816`) plus `langdetect`, `nltk`, `immutabledict`. A dry run
  first; the only existing package changed was `python-dateutil` 4.0.0 →
  2.9.0.post0 (not used by training or `chat.py`). torch 2.8.0, numpy 2.5.5,
  flash-attn 2.8.3.post1 unchanged.
- Source `google/IFEval` @ `966cd895…`, 541 prompts.
- **Decision (team, option A): 525 prompts / 803 instructions**, sha256
  `b4fe85bd…be25a`. Excluded 15 prompts needing more than ~376 words (does not
  fit in 512 new tokens) and 1 prompt (key 1999) whose text is in
  `data/train.jsonl`. Option B (also drop "at least N sentences" with N > 21,
  514 prompts) rejected: short sentences can fit.
- Primary metric: strict prompt-level; strict/loose × prompt/instruction level
  all reported.
- Scorer self-tested on hand-written responses (10/10 as expected, empty
  answers score 0, incomplete or differently decoded outputs refused).
  `chat.py` smoke-tested on 2 subset prompts with 8 new tokens (format check
  only; outputs deleted unread). No model has been evaluated on IFEval yet.

## 2026-12-10: IFEval, base model

`track_e/ifeval/run_ifeval.sh base baselines/50b/final_l3_mix.pt` on the RTX
4070 (generation 1,009 s, 245,340 tokens). Scores read from `scores.json`
only; no response was read. Outputs sha256 `ef247222…`.

| Metric | Base |
|---|---|
| Prompt-level strict (primary) | **0.2076** |
| Instruction-level strict | 0.3275 |
| Prompt-level loose | 0.2248 |
| Instruction-level loose | 0.3474 |
| Stops (`stop_token` / 512 cap) | 65 / 460 |

Caveat for the report: the base model runs to the 512-token cap on 460 of 525
prompts, and long text passes "include X" checks by chance more often (e.g.
`detectable_format:title` 0.89, `detectable_content:postscript` 0.81,
`keywords:existence` 0.79), while it scores 0 on format checks such as JSON,
quotation and response language. Tuned models answer much more briefly, so
per-type comparisons against the base must keep answer length in mind.

Proposal to the team: evaluate every model on this same GPU, so greedy bf16
decoding does not differ by hardware.

## 2026-12-11: own prompt set frozen; base model

Protocol and rules: [`prompt_set/PROTOCOL.md`](prompt_set/PROTOCOL.md).

- 28 prompts, 7 categories of 4, fully automatic scoring (each prompt: a
  correctness check plus a length cap; passes only if every check passes).
  Approved by the whole team **before any model was run on it**; frozen as
  `track_e/prompt_set/prompts.jsonl`, sha256 `fe06d624…deb16`, byte-identical
  to the approved draft. The scorer refuses any other file.
- Before freezing: open-ended rewrite tasks replaced (many correct wordings);
  rules checked against ~60 alternative correct answers and against hedged
  answers; 0 overlap with the SFT data (one question, "capital of France", was
  in train.jsonl word for word and was replaced).
- Base model (`run_prompt_set.sh base`, RTX 4070, 50 s): **0 / 28 prompts
  passed**, 26.2% of individual checks, median answer 351 words, 24 of 28
  answers run to the 512-token cap. Expected: the base model does not stop, so
  it fails the length caps. Scores only were read; no answer was read.

## 2026-12-11: retention benchmarks, base model (reproduction)

`scripts/evaluate.py --checkpoint baselines/50b/final_l3_mix.pt --data-dir
baselines/validation --batch-size 8` (zero-shot, no `--limit`, pinned dataset
revisions, 0 truncated requests) on the RTX 4070, to check that our setup
reproduces the course's own scores in `baselines/50b/evaluation.json`.

| Benchmark (metric) | Course (other GPU) | Ours (RTX 4070) | Difference |
|---|---|---|---|
| HellaSwag (acc_norm, n=10,042) | 0.3923 | 0.3917 | −0.06 pt |
| PIQA (acc, n=1,838) | 0.6795 | 0.6779 | −0.16 pt |
| ARC-Easy (acc, n=2,376) | 0.5838 | 0.5838 | 0 |
| ARC-Challenge (acc_norm, n=1,172) | 0.2765 | 0.2790 | +0.26 pt |

Every difference is a handful of questions (e.g. 3 of 1,172 on ARC-Challenge)
and far inside one standard error (0.5–1.3 pt). Same code, data and
checkpoint, so it comes from GPU numerics. Two consequences: our setup is
validated, and **all models should be compared on scores from the same GPU**
(use ours for the base, not the course file, when comparing with tuned models
evaluated here). Scoring took about 2.5 min.

## 2026-12-11: benchmark contamination check

All items of the four retention benchmarks, at the revisions and splits
`scripts/evaluate.py` uses (HellaSwag validation 10,042; PIQA validation
1,838; ARC-Easy test 2,376; ARC-Challenge test 1,172), checked against every
message of our SFT data (Dolly train/dev/test) and of the oasst2 probe: any
shared 13-word sequence (question/context plus answer options), or the
question alone equal to an SFT user message after lower-casing and removing
punctuation.

Result: **1 hit in 15,428 items.** ARC-Easy test item 1375, "What is at the
center of our solar system?", is word for word a Dolly user question. A common
question rather than copied benchmark text, worth 0.04 points on ARC-Easy;
to be disclosed in the report, not removed (the benchmark stays as the course
defines it). No 13-gram overlap anywhere; nothing in oasst2. Together with
the IFEval check (1 prompt, already excluded) and our prompt set (0 overlap,
one question replaced before freezing), the leakage question in the proposal
is answered.

## 2026-12-11: validation CE on `val_l2.bin`, base model (reproduction)

`scripts/evaluate_loss.py --checkpoint baselines/50b/final_l3_mix.pt
--data-dir baselines/validation` (course protocol: 128 × 2048 tokens, full
vocabulary, bf16, Liger loss) on the RTX 4070: **2.79969** (perplexity 16.44).
Course value for the 50B checkpoint in `docs/BASELINE.md`: 2.79972. Difference
−0.00003. Our setup reproduces the course's retention measure.

Environment note: the script's Liger/Triton loss compiles a small C helper on
first use, so the WSL system needed `build-essential` and `python3.12-dev`
(installed 2026-12-11). No Python package changed; training does not use this
path (`train_sft.py` uses its own chunked loss).

## 2026-12-11: one-command script for the final runs

[`final_runs.sh`](final_runs.sh) with instructions in
[`FINAL_RUNS.md`](FINAL_RUNS.md): installs, verifies base and data hashes,
refuses a dirty repo, runs the tests, then `response`, `all` and the
supervised-matched ablation per seed with the fixed settings, and packs the
results. Smoke-tested on the RTX 4070 with `BUDGET=200000` (three runs, exit
0; re-running skipped finished runs); smoke outputs deleted, not part of the
experiment.

## 2026-12-11: budget pilot (rule written before running)

Question: how many tokens for the final runs? Pilot on the RTX 4070:
`response` and `all`, `--epochs 3` (3 × 2,248,221 tokens), LR 5e-5,
micro-batch 4 × grad-accum 8, seed 1337, dev loss every 25 updates
(`runs/budget_response_3ep`, `runs/budget_all_3ep`).

**Rule, fixed before the runs:** at each evaluation take the mean dev loss of
the two arms (same updates, same batches); budget = `tokens_processed` at the
lowest mean, rounded to the nearest half epoch (1,124,111 tokens); if the mean
is still falling at the end, budget = 3 epochs. Averaging the arms keeps the
choice from favouring either. Caveat: both runs use a 3-epoch cosine schedule,
so an intermediate point is not identical to a shorter run that decays to zero
there; the rule uses the curve as an approximation.

**Result** (both exit 0, git clean, 1,236 updates, 6,744,663 tokens each;
wall 1,151 s `response`, 1,428 s `all`, with dev evaluated every 25 updates):

| Epochs | `response` dev | `all` dev | Mean |
|---|---|---|---|
| 0.06 | 2.3998 | 2.4096 | 2.4047 |
| 0.55 | 2.3224 | 2.3083 | 2.3153 |
| 1.03 | 2.3205 | 2.2970 | 2.3087 |
| 1.52 | 2.3209 | 2.2925 | 2.3067 |
| **1.94** (lowest) | **2.3082** | **2.2827** | **2.2955** |
| 2.23 | 2.3438 | 2.3026 | 2.3232 |
| 3.00 | 2.3486 | 2.3022 | 2.3254 |

Both arms reach their own minimum at the same point (1.94 epochs, update
800); in the third epoch dev loss rises in both (overfitting on a third pass
over the same 13k conversations). Rule applied: 4,366,422 tokens rounded to
the nearest half epoch → **budget = 2 epochs = 4,496,442 tokens** (proposed
to the team). Dev-only decision; no test data used. Observation, not a
result: at equal tokens `all` has the lower dev assistant-token loss
throughout this pilot.

## 2026-12-14: oasst2 mechanism experiment, data and budget pilot (rule written before running)

Purpose: test the mechanism. On Dolly the assistant answer is ~48% of the
tokens; on oasst2 it is ~88%, so `response` and `all` supervise almost the
same tokens. If the advantage of `response` comes from not supervising user
tokens, the response−all gap should be smaller on oasst2. Separate from the
main result; decided after the main runs were seen (disclosed as such).

Data: `track_e/oasst2/build_data.py` (OpenAssistant/oasst2 @ `179dd21f`,
Apache-2.0; English, top-1 ranked path, quality filters, fits 2048, MinHash
dedup inside oasst2 and against Dolly, no IFEval / prompt-set overlap; split
90/5/5, seed 1337): train 4,782 / dev 266 / test 266 conversations, hashes
frozen in the script, rebuild byte-identical, `sft.py validate` clean.

Budget pilot on the RTX 4070, **rule fixed before running, identical to
Dolly's**: `response` and `all`, `--epochs 3`, LR 5e-5 (Dolly's value, not
re-swept: a disclosed limitation), micro-batch 4 × grad-accum 8, seed 1337,
dev loss every 25 updates; budget = `tokens_processed` at the lowest mean dev
loss of the two arms, rounded to the nearest half epoch; 3 epochs if still
falling.

**Result** (both exit 0, git clean, 448 updates, 6,108,700 tokens each; one
epoch = 2,037,279 tokens; `response` supervises 88% of them): both arms reach
their own lowest dev loss at 2.00 epochs (update 300; mean 1.9238, `response`
1.9249, `all` 1.9227), then it rises slightly. Rule → **oasst2 budget = 2
epochs = 4,074,558 tokens**, the same number of epochs as on Dolly. As
expected, the two arms are much closer on oasst2 dev (0.002 apart) than on
Dolly dev (0.026). Runs: `runs/oasst2_budget_*_3ep`.

Final oasst2 runs and their evaluation are packaged in
[`extra_runs.sh`](extra_runs.sh) (instructions in
[`EXTRA_RUNS.md`](EXTRA_RUNS.md)), together with the Dolly test-split loss of
every final model.

## 2026-12-12: final runs on A100 (Daniele)

`final_runs.sh` unchanged at commit `06e3814`, run through a small Modal
wrapper (`track_e/scripts/final_runs_modal.py`, to be committed by Daniele),
`BUDGET=4496442`, seeds 1337 (A100-SXM4-80GB) and 1338/1339 (A100-SXM4-40GB),
`TAG=a100`. All 9 runs exit 0, git clean, 95 tests passed; the `response`
runs supervise 2,157,506 tokens and the ablation stops at that many. All
models evaluated on the A100 too (base included). Planned on a 3090; the
A100 set was first meant as a trial, then kept as a full replica.
Evidence: [`evidence/final_a100/`](evidence/final_a100/) (readable JSON plus
the original packages in `archive/`, generated answers included).

## 2026-12-13: final runs on RTX 3090 (Daniele)

Same script, commit and settings, `TAG=3090`, all on one RTX 3090; all 9
runs exit 0, git clean, tests passed; evaluated on the same 3090. Evidence:
[`evidence/final_3090/`](evidence/final_3090/).

Every per-model number, paired difference and McNemar test is in
[`RESULTS.md`](RESULTS.md), generated from the evidence by
`scripts/summarise_results.py`. Headline (3090, mean of 3 seeds; A100 within
about a point):

| | Base | response | all | ablation |
|---|---|---|---|---|
| IFEval prompt-level strict | 20.19 | 10.60 | 9.52 | 10.54 |
| Prompt set (/28) | 0 | 11.0 | 9.3 | 10.0 |
| 4-benchmark average | 48.30 | 49.26 | 49.01 | 48.46 |
| `val_l2` CE | 2.799 | 2.953 | 2.952 | 2.912 |
| Dolly test CE | 2.806 | 2.391 | 2.378 | 2.370 |

- **Primary hypothesis not supported.** `response` beats `all` on IFEval
  prompt-level strict in every seed on both GPUs (+1.08 on the 3090, +1.27
  on the A100), but no McNemar test is significant (pooled p = 0.125 and
  0.080), and the margin is not larger than the spread across seeds (the
  proposal's criterion). Same-seed runs on two GPUs are not independent
  evidence.
- **Retention criterion met:** neither arm loses on the four benchmarks
  (both slightly above the base); `val_l2` CE rises equally for both
  (2.80 → 2.95), so `all` does not forget more.
- **Ablation ≈ response > all** on IFEval: weak hint that the amount of
  all-token supervision (or the shorter training) matters rather than which
  tokens are supervised.
- **All tuned models score below the base on IFEval.** The base writes up
  to the 512-token cap and passes "include X" checks by chance (title,
  postscript, keyword existence); tuned models answer in a few words and win
  only on genuine constraints (no commas, forbidden words, end phrase).
- **Stopping confound:** `response` ends its answer itself more often (381
  vs 318 of 525 IFEval prompts on the 3090), as `docs/SFT.md` anticipated.
- **Test split** (touched once, at the end) keeps the dev ordering
  (ablation < all < response), differences ≈0.01.
- **Hardware noise:** the same base checkpoint scores 20.76 (4070), 20.95
  (A100), 20.19 (3090) on IFEval; same-seed models differ by up to ~1.9
  points across GPUs. Each set is therefore compared only within its GPU.

Open: which set is the main result was not declared before the results; the
3090 set (the planned hardware) is reported as main here and the A100 set as
a replica, both in full. Dolly test CE for the A100 set not computed.

## 2026-12-15: Dolly test loss and oasst2 experiment, results (Daniele, RTX 3090)

`TAG=3090 bash track_e/extra_runs.sh` at commit `612d880`: 6 oasst2 runs exit
0, git clean, oasst2 data hashes match the frozen build; Dolly test CE for
the base and all 9 final 3090 models. Evidence:
[`evidence/extra_3090/`](evidence/extra_3090/).

| response − all (3090, 3 seeds) | Dolly | oasst2 |
|---|---|---|
| IFEval prompt strict | +0.19, +1.71, +1.33 (mean +1.08) | −0.19, −0.19, +0.38 (mean 0.00) |
| IFEval instruction strict | mean +1.87 (3/3 positive) | mean −1.25 (0/3 positive) |
| Prompts passed only by one arm | 63 vs 46 | 48 vs 48 |

The response−all gap disappears on oasst2, where user tokens are ~12% of the
text: consistent with the proposed mechanism, but weak evidence (the Dolly
gap itself is not significant, and oasst2 also differs in turns, answer
length and size). oasst2 models: IFEval 8.5 both arms, prompt set 8.0 / 6.7,
fewer self-stops (199 / 171), `val_l2` CE 2.89–2.90 (less drift than Dolly
models), oasst2 test CE 1.816 both (base 2.098).

## Compute so far

| Item | GPU seconds (RTX 4070) |
|---|---|
| Training, 9 runs above | 2,405 |
| Base dev loss | 6 |
| Stop check, 3 models | 1,001 |
| IFEval, base model | 1,009 |
| Prompt set, base model | 50 |
| Benchmarks, base model (scoring) | ~152 |
| Budget pilot, 2 runs × 3 epochs | 2,579 |
| oasst2 budget pilot, 2 runs × 3 epochs | 1,420 |
| **Total** | **about 8,600 (about 2.4 GPU-hours)** |

Final runs on Daniele's machines (training wall time only, from each
`run_meta.json`; evaluation not included): A100 9 runs 6,274 s; RTX 3090 9
runs 4,262 s; RTX 3090 oasst2 6 runs 1,583 s; about 3.4 GPU-hours. Not
counted: script smoke tests (tiny budgets, outputs deleted).

Measured wall time of each step; model loading and startup (a few seconds per
process) not included.

## Notes on scripts

The runs above were launched from equivalent scripts kept outside the repo, so
that `git_dirty` stayed clean; those originals are in
`evidence/original_scripts/`. `scripts/` holds the same commands in reusable
form (paths relative to the repo root). The `train_sft.py` command of every run
is also recorded verbatim in its `run_meta.json`.
