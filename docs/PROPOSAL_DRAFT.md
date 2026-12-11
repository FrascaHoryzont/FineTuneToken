# Experiment proposal — draft for team review

Filled from `templates/PROPOSAL.md`. **Status, 2026-12-09:** pipeline, corpus,
learning rate, batch geometry and throughput are fixed and measured. The
comparison runs have not started. Everything still open is marked **[OPEN]** and
collected in the last section.

Every number below is either read from a raw log in `track_e/evidence/` or
computed from one. Pilot figures are from 1M-token pilots and are labelled as
such — they are not results.

- **Team / authors:** Ariana (SFT pipeline), Frasca (data), Andreca (GPU pilots,
  IFEval), Daniele (infrastructure, final runs).

- **Primary track:** E — instruction tuning. Starting condition: the supplied
  50B-token checkpoint `baselines/50b/final_l3_mix.pt`.

- **One-sentence research question:** At an equal SFT token budget, does
  supervising only assistant tokens produce a better instruction follower, and
  forget less, than supervising every token?

- **Hypothesis and mechanism:** Response-only masking spends the entire gradient
  signal on the behaviour we want — producing a well-formed answer and stopping.
  All-token supervision additionally trains the model to predict user turns and
  template markers, which is (a) wasted capacity for instruction following and
  (b) a second, unrelated distribution shift away from the pretraining
  objective, which should cost more of the base model's general ability. So we
  predict response-only wins on IFEval **and** retains more on the four base
  benchmarks. The mechanism is falsifiable: if the effect is really about the
  *amount* of supervision rather than *which* tokens are supervised, matching
  the arms on supervised tokens instead should erase the gap (see the ablation).

- **Primary metric and exact success criterion:** IFEval accuracy, reported at
  **prompt level and instruction level separately** (`docs/PROTOCOL.md`).
  Success: response-only beats all-token on prompt-level IFEval by a margin
  larger than the spread across the seeds actually run, **and** its mean drop
  across the four benchmarks relative to the unmodified base model is within
  2 points. Rejection: the gap lies inside run-to-run variability, or
  response-only is worse on either axis. Both outcomes get reported;
  `docs/DELIVERABLES.md` scores a controlled negative result well.

- **Control and treatment:**
  - *Control* — `--loss-mode all`: every non-padding target supervised.
  - *Treatment* — `--loss-mode response`: assistant content and each turn's
    `<|assistant_end|>` supervised.
  - *Second reference* — the unmodified base model, evaluated under identical
    prompting and decoding.
  - **Held fixed:** base checkpoint and its SHA256, chat template, corpus and
    splits, seed, batch geometry, learning rate and schedule, optimizer,
    precision, number of optimizer updates, and the decoding settings at
    evaluation. The two arms see byte-identical batches: batching is derived
    from conversation lengths and the seed only, never from the loss mode, and
    `tests/test_sft_train.py` asserts both arms consume identical
    `tokens_processed` over identical steps.

- **Parameters:** 146,496,016 total, all trainable (full fine-tuning, no
  adapters, no auxiliary heads), 146,496,016 active per token. Inside the
  131,846,415–161,145,617 band. The frozen tokenizer is kept and no embedding is
  resized, so the count is unchanged from the base model. Peak VRAM measured in
  the pilots at micro-batch 4 × accumulation 8: **10.53 GiB** (`response`),
  **11.07 GiB** (`all`) — comfortable on a 24 GB 3090.

- **Starting checkpoint and inherited budget:** `baselines/50b/final_l3_mix.pt`,
  SHA256 `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898`
  (verified against `baselines/manifest.json`). Inherited pretraining budget
  **49,999,872,000 tokens**, reported separately and never pooled with SFT
  tokens. Only `model_config` and `model` are loaded; the optimizer and schedule
  are new.

- **Data, tokenizer, splits, mixture, repeats:** frozen course tokenizer
  (32,768 entries, SHA256 `78025606…e4272`), unchanged. Conversations in the
  JSONL format of `docs/SFT.md` §7, split by source and conversation
  **before** batching, document-disjoint, exact and near-duplicates removed
  (MinHash+LSH candidates scored by exact Jaccard ≥ 0.7 over 4-word shingles).
  IFEval prompts and responses, the four benchmarks, `val_l2.bin` and our
  preregistered prompt set must not appear in tuning data. **One exception was
  found:** IFEval prompt key 1999 shares 116 of its 156 13-word sequences with
  `data/train.jsonl`, so its text was in the training data of every pilot. It
  is excluded from our IFEval subset and must be disclosed in the report.
  Repeated exposures are counted as tokens and every epoch boundary is logged.

  **Corpus (fixed):** `databricks/databricks-dolly-15k`, revision
  `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a`, licence CC BY-SA 3.0,
  human-written — no teacher model to disclose. Built by `python sft.py
  build-data`, which reproduces the splits byte for byte. 15,011 rows → 37
  dropped for exceeding the 2048-token context → 327 exact and near-duplicates
  removed **before** splitting → **train 13,183 / dev 732 / test 732**. Eight
  source categories, each present in all three splits. Median rendered length
  106 tokens, p99 ≈ 1,035. Assistant tokens are **47.7%** of train. Provenance
  in `data/provenance.json`; the corpus itself is not committed.
  **[OPEN]** whether to add a second source (e.g. `no_robots`) — Frasca. Adding
  one means re-running `build-data` and re-checking duplicates across both.

- **Training budget, evaluation grid, LR schedule:** budget expressed in
  `tokens_processed` (non-padding input tokens), identical across arms;
  `tokens_supervised` differs by design and is reported separately. Dev
  assistant-token loss every 50 updates, always under the `response` mask
  whatever the arm trains with, so both are compared on the same quantity.
  AdamW, cosine decay, 3% warmup, grad-clip 1.0, BF16 autocast on CUDA.

  **Learning rate (fixed): 5e-5 for both arms**, chosen from a sweep run
  separately per mode at an equal 1M-token pilot budget, so the tuning budget is
  matched as `docs/PROTOCOL.md` requires. Dev assistant-token loss, lower better:

  | peak LR | `response` | `all` |
  |---|---:|---:|
  | 5e-6 | 2.3463 | 2.3576 |
  | 1e-5 | 2.3120 | 2.3244 |
  | **5e-5** | **2.2912** | **2.2890** |
  | 1e-4 | 2.3244 | 2.3082 |

  5e-5 wins in both modes, so one value serves both arms without favouring
  either. Note the two arms are within 0.0022 of each other at 1M tokens, with
  `all` marginally ahead — at this budget that is noise, not evidence, but it
  does mean the hypothesis is not yet supported.

  **Batch geometry (fixed): micro-batch 4 × accumulation 8.** The sweep was run
  at this geometry, so the chosen LR only transfers if the reported runs use it
  too. It is also what fits: at 8 × 4 the pilot peaked at **16.42 GiB** on a
  12 GB RTX 4070 and spilled to host memory, taking **980 s** against **161 s**
  for the same 1M tokens at 4 × 8 — a sixfold slowdown with no change to the
  objective. 8 × 4 would fit a 24 GB 3090, but switching now would invalidate
  the sweep.

  **[OPEN]** the token budget for the reported runs — Daniele, from the
  throughput below.

- **GPU model, allocation, estimated hours:** RTX 4070 for pilots (Andreca),
  one **self-funded** rented RTX 3090 on Vast.ai for every reported run. CPU-only
  development on Ariana's MacBook. No institutional allocation exists, so the
  budget is a spending decision, not an entitlement.

  Measured on the 4070 at 4 × 8: **165 s per 1M tokens** (`response`),
  **192 s** (`all`). `all` is consistently ~17% slower because the masked loss
  projects only supervised rows to logits, and `all` has roughly twice as many —
  so equal-token runs are **not** equal-time, and the report must say so.

  One epoch of `train.jsonl` is 2,248,221 input tokens. At a 20M-token budget
  that is ~8.9 epochs, about 55 min per `response` run and 64 min per `all` run,
  so roughly **3 GPU-hours for three runs** and **7 GPU-hours for seven**. 3090
  throughput is expected to differ from the 4070 and will be re-measured on the
  rented card before the budget is finalized.

- **Pilot, correctness check, ablation:**
  - *Pilot — done.* Nine 1M-token pilots on an RTX 4070, raw logs in
    `track_e/evidence/`. Dev loss falls in every one; pre-clip gradient
    norms were 1.9–6.7 at every logged update, so updates are clipped at 1.0
    throughout and the effective step is smaller than the nominal LR; memory
    fits at 4 × 8. All nine consumed `tokens_processed` of
    1,001,892–1,003,057, confirming the equal-budget guarantee holds on real
    data and not only in the tests.
  - *Correctness checks — already built and passing,* 95 tests on CPU in ~40 s:
    the mask/shift test with hand-written expected indices; supervised labels
    that decode to exactly the assistant turns; `response` ⊂ `all`; padding
    inert in both modes with a padding-invariant supervised count; the masked
    loss equal to a hand-computed full-softmax CE to 1e-6; accumulated gradients
    equal to full-batch gradients; causality; and an end-to-end train-then-chat
    round trip where an overfitted tiny model returns its memorized answer
    verbatim and stops on its own.
  - *Ablation (the discriminating one):* a third arm with `--loss-mode all` on a
    reduced example set chosen so `tokens_supervised` matches the response-only
    arm. If response-only still wins, the effect is about *which* tokens are
    supervised. If the gap disappears, it was only about *how much* supervision
    there was, and our stated mechanism is wrong.
  - *Learning-rate sensitivity — already covered* by the per-mode sweep above,
    which shows the same optimum for both arms.

- **Stopping conditions and target-checkpoint saving:** stop at the token
  budget; `--save-every` writes `latest.pt` and the final `sft_final.pt` always.
  Abort a run on a non-finite loss (the trainer exits) or if dev loss rises for
  several consecutive evaluations — recorded as a failed pilot, not deleted.

- **Final evaluation / untouched test plan:** everything below on both arms and
  on the unmodified base model, under identical prompting and decoding (greedy,
  `--max-new-tokens 512`, same stop tokens, seed 1337):
  1. held-out assistant-token loss on the test split;
  2. IFEval on a frozen subset, prompt-level and instruction-level separately;
  3. a preregistered prompt set with a written rubric, fixed before any
     generations are inspected;
  4. the four base benchmarks with no `--limit` — HellaSwag `acc_norm`, PIQA
     `acc`, ARC-Easy `acc`, ARC-Challenge `acc_norm`;
  5. frozen full-vocabulary validation CE on `val_l2.bin` as an English
     retention measure.
  Decisions are made on dev only. The test split stays untouched until the final
  report, and results are labelled development-set until the instructor supplies
  a held-out set.
  **IFEval (fixed, 2026-12-10):** frozen subset of **525 prompts / 803
  instructions** (all 25 types) from `google/IFEval` @ `966cd895`, sha256
  `b4fe85bd…be25a`; protocol, subset and scorer in `track_e/ifeval/`
  (`PROTOCOL.md`). Dropped, by the rule agreed in the team chat: 15 prompts
  that need more words than 512 new tokens can hold (~376 words at the
  tokenizer's measured 1.36 tokens per word), and 1 prompt found in our
  training data (see Data). Scoring uses lm-eval's port of the official IFEval
  checks unchanged, on `chat.py --prompts/--out` outputs; `scripts/evaluate.py`
  is not touched. Primary metric: strict prompt-level. Deviation to report:
  lm-eval's own task allows 1280 new tokens and no chat template; we use 512
  and our template, so scores are not comparable with published IFEval
  numbers.
  **[OPEN]** the preregistered prompt set and its rubric (Andreca).

- **Primary references and code revisions:** assignment source
  `spindro/miniple-challenge` @ `9d61d15` (tag v1.1.0); our work on
  `FrascaHoryzont/FineTuneToken`, branch `track-e-sft`. Pipeline
  specification: `docs/SFT.md`. Commands: `docs/SFT.md` §11.
  **[OPEN]** the published work on response-only masking that we cite — to be
  read and cited with its exact revision before the report. `AGENTS.md`: *"Read
  linked research when relying on it… A technique's success on H100s or another
  dataset is a hypothesis for this 3090 task."* We should treat our hypothesis
  as exactly that.

- **Known risks and uncertainties:**
  1. **Role-token rows — closed, no re-initialization.** Ids 32760–32767 never
     appeared in pretraining. Measured on the base checkpoint: norm 5.44, the
     99th percentile of ordinary rows, so not decayed to zero — but cosine with
     the mean hidden state is +0.027 against +0.0995 for ordinary tokens, which
     puts `<|assistant_end|>`'s logit in the bottom 1%, 10–12 nats below
     average. The decision not to re-initialize was recorded **before** any
     training, and the pilots then confirmed it
     (`track_e/evidence/stopcheck/summary.json`, 100 dev prompts, greedy):
     tuned models emit `<|assistant_end|>` in **90/100** (`response`) and
     **84/100** (`all`) generations, against **0/100** for the base model.

     One precision the report must keep: the base model is not simply
     non-terminating. It emitted the pretraining document delimiter `<|bos|>`
     11 times and ran to the length cap in the other 89, with a median of 512
     generated tokens against 30 for the tuned `response` model. `chat.py`
     counts both markers as `stop_token`, so "never stops" is wrong — "never
     emits the end-of-turn marker" is right.

     Whatever is decided stays frozen and applies identically to both arms and
     the ablation.

     The consequence stands as a confound: the stop token is a larger share of
     the `response` arm's supervision, and the pilot gap (90 vs 84) is in the
     predicted direction. If `response` wins on IFEval, we must check how much
     of that is simply terminating properly, and report it as the mechanism.
  2. **Effect size versus seed noise.** At 1M tokens the two arms differ by
     0.0022 on dev, which is nothing. The team agreed to add seeds 1338/1339
     *only if the pilots showed runs were cheap enough* — they do (~1 GPU-hour
     per run at a 20M budget), so **the agreed condition is met and three seeds
     are now the plan**. If the schedule slips, fall back to seed 1337 alone and
     label the claim preliminary, which `docs/PROTOCOL.md` §72 permits.
  3. **The base model is not a chat model.** It will usually run to the length
     cap rather than stopping. That is a reportable result, not something to fix
     by changing its decoding — doing so would break the parity requirement.
  4. **Generation cost.** `chat.py` recomputes the prefix each step, because
     `inference.KVGenerator` needs CUDA plus the pinned FlashAttention build and
     `model.py` is not ours to modify. A full IFEval sweep may be slow; measure
     a small batch first. A faster path means a portable cached-attention branch
     in `model.py`, which needs approval and its own correctness check.
  5. **Dev-set overfitting through repeated decisions.** Every pilot that reads
     dev consumes some of its value. Keep the ledger and the decision count.
  6. **Corpus quality confound.** If the corpus has many very short responses,
     response-only supervision sees far fewer tokens and the arms differ in
     effective signal as well as in masking. The supervised fraction per file is
     reported by the validator; the supervised-matched ablation exists for
     precisely this.

---

## Experiment ledger

Raw logs for every row below are in `track_e/evidence/`. Pilots are labelled as
pilots and are not results.

| Run | Change / hypothesis | Seed | Tokens processed / supervised | Wall | Dev loss | Status |
|---|---|---|---:|---:|---:|---|
| pilot_response_1m | smoke test at 8 × 4 | 1337 | 1,001,892 / 491,687 | 980 s | 2.3065 | **done** — 16.42 GiB peak on a 12 GB card, spilled to host memory; geometry rejected |
| pilot_response_1m_mb4 | same at 4 × 8 | 1337 | 1,003,057 / 485,782 | 161 s | 2.3120 | **done** — 10.53 GiB, 6× faster; geometry adopted |
| sweep_response_lr5e-6 | LR sensitivity, dev only | 1337 | 1,003,057 / 485,782 | 165 s | 2.3463 | **done** |
| sweep_response_lr5e-5 | LR sensitivity, dev only | 1337 | 1,003,057 / 485,782 | 164 s | **2.2912** | **done** — best for `response` |
| sweep_response_lr1e-4 | LR sensitivity, dev only | 1337 | 1,003,057 / 485,782 | 165 s | 2.3244 | **done** |
| sweep_all_lr5e-6 | LR sensitivity, dev only | 1337 | 1,003,057 / 1,003,057 | 195 s | 2.3576 | **done** |
| sweep_all_lr1e-5 | LR sensitivity, dev only | 1337 | 1,003,057 / 1,003,057 | 193 s | 2.3244 | **done** |
| sweep_all_lr5e-5 | LR sensitivity, dev only | 1337 | 1,003,057 / 1,003,057 | 191 s | **2.2890** | **done** — best for `all` |
| sweep_all_lr1e-4 | LR sensitivity, dev only | 1337 | 1,003,057 / 1,003,057 | 191 s | 2.3082 | **done** |
| control (`--loss-mode all`) | all-token supervision | 1337 | budget / equal to it | — | — | **not run** |
| candidate (`--loss-mode response`) | response-only supervision | 1337 | budget (equal) / ~48% of it | — | — | **not run** |
| ablation (supervised-matched) | isolates *which* tokens from *how many* | 1337 | lower / matched to candidate | — | — | **not run** — decides the mechanism claim |
| seeds 1338, 1339 | both arms repeated | 1338/1339 | budget | — | — | **not run** — condition met, planned |

Nine pilots consumed about 9M tokens and roughly 0.6 GPU-hours in total.

## Open questions for the team

1. **Token budget** — what is `--max-sft-tokens` for the reported runs?
   Throughput is known, so this is now a choice, not a blocker. Daniele.
2. **A second corpus source** — is dolly-15k enough on its own? Frasca.
3. **Benchmark leakage — checked.** IFEval: one prompt (key 1999) is in
   `train.jsonl` and was dropped from the subset. Four multiple-choice
   benchmarks (15,428 items, 13-gram plus exact-question check): one hit,
   ARC-Easy test item 1375 ("What is at the center of our solar system?") is
   a Dolly question word for word; disclosed, not removed. Our prompt set: 0
   overlap. Details in `track_e/LEDGER.md`.
4. **Preregistered prompt set and rubric** — frozen before any generation is
   inspected. Andreca. (IFEval subset and evaluator: done.)
5. **Where checkpoint files are submitted**, and how the discussion dates
   (14, 17, 18, 23 December) are assigned. For the professor.
6. **A citation for response-only masking.** `AGENTS.md` requires reading what
   we rely on and citing the exact revision. Our hypothesis is currently our
   own reasoning, not a reproduction, and the report should say so unless we
   find and read a source.

## What changed since the first draft

- Corpus chosen, built and verified; was `[OPEN]`.
- Learning rate fixed at 5e-5 from a per-mode sweep; was `[OPEN]`.
- Batch geometry fixed at 4 × 8 with a measured reason; was unstated.
- Throughput and VRAM measured; GPU-hours were `[OPEN]`.
- Role-token question closed with a measurement plus a pilot confirmation; was
  risk 1 and a blocker.
- Branch name corrected from `feature/sft-pipeline` to `track-e-sft`.
- Seeds: the team's own condition for three seeds has been met.
- Added: `all` runs ~17% slower than `response` at equal tokens, so equal-token
  is not equal-time.
- IFEval subset frozen (525 prompts) and evaluator added; was `[OPEN]`.
- One IFEval prompt found in the training corpus: dropped from the subset and
  to be disclosed.
- Corrected: pilot updates are clipped throughout; an earlier version of this
  draft said the gradient norms stayed off the clip.
