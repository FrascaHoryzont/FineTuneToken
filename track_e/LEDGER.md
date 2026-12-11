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

## Compute so far

| Item | GPU seconds (RTX 4070) |
|---|---|
| Training, 9 runs above | 2,405 |
| Base dev loss | 6 |
| Stop check, 3 models | 1,001 |
| IFEval, base model | 1,009 |
| Prompt set, base model | 50 |
| **Total** | **4,471 (about 1.2 GPU-hours)** |

Measured wall time of each step; model loading and startup (a few seconds per
process) not included.

## Notes on scripts

The runs above were launched from equivalent scripts kept outside the repo, so
that `git_dirty` stayed clean; those originals are in
`evidence/original_scripts/`. `scripts/` holds the same commands in reusable
form (paths relative to the repo root). The `train_sft.py` command of every run
is also recorded verbatim in its `run_meta.json`.
