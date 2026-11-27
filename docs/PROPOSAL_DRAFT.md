# Experiment proposal — draft for team review

Filled from `templates/PROPOSAL.md`. **Draft status:** the pipeline, the
template, the masks and the correctness checks are built and tested; the corpus,
the exact budget and the GPU allocation are not yet fixed. Everything still open
is marked **[OPEN]** and collected in the last section. No result in this
document has been measured — there are no runs yet.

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
  larger than the spread across seeds 1337/1338/1339, **and** its mean drop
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
  resized, so the count is unchanged from the base model. **[OPEN]** peak VRAM —
  to be measured in the 1M-token pilot and read from `run_meta.json`.

- **Starting checkpoint and inherited budget:** `baselines/50b/final_l3_mix.pt`,
  SHA256 `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898`
  (verified against `baselines/manifest.json`). Inherited pretraining budget
  **49,999,872,000 tokens**, reported separately and never pooled with SFT
  tokens. Only `model_config` and `model` are loaded; the optimizer and schedule
  are new.

- **Data, tokenizer, splits, mixture, repeats:** frozen course tokenizer
  (32,768 entries, SHA256 `78025606…e4272`), unchanged. Conversations in the
  JSONL format of `docs/SFT_SPEC.md` §7, split by source and conversation
  **before** batching, document-disjoint, exact and near-duplicates removed
  (MinHash+LSH candidates scored by exact Jaccard ≥ 0.7 over 4-word shingles).
  IFEval prompts and responses, the four benchmarks, `val_l2.bin` and our
  preregistered prompt set are excluded from tuning data. Repeated exposures are
  counted as tokens and every epoch boundary is logged.
  **[OPEN]** corpus choice, source revisions, licences, mixture by token count,
  and split sizes — Frasca, with provenance recorded before any training.

- **Training budget, evaluation grid, LR schedule:** budget expressed in
  `tokens_processed` (non-padding input tokens), identical across arms;
  `tokens_supervised` differs by design and is reported separately. Dev
  assistant-token loss every 50 updates, always under the `response` mask
  whatever the arm trains with, so both are compared on the same quantity.
  AdamW, cosine decay, 3% warmup, grad-clip 1.0, BF16 autocast on CUDA.
  **[OPEN]** the budget itself and the peak learning rate — chosen from the
  pilots in §3 of `docs/SFT_USAGE.md`, on the **dev** split only.

- **GPU model, allocation, estimated hours:** RTX 4070 for pilots (Andreca),
  Modal A10G for infrastructure dry runs (Daniele), one rented RTX 3090 on
  Vast.ai for every reported run. CPU-only development on Ariana's MacBook.
  **[OPEN]** per-run and total GPU-hours — estimated from the 1M-token pilot,
  then confirmed against the instructor's allocation before the final runs.
  `AGENTS.md` requires an allocation before a long GPU job.

- **Pilot, correctness check, ablation:**
  - *Pilot:* 1M `tokens_processed`, response-only, labelled as a pilot, to check
    the dev loss falls, the gradient norm is not pinned at the clip, and memory
    fits.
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
  - *Second ablation if budget allows:* learning-rate sensitivity, since a
    difference that only appears at one LR is not a robust finding.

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
  **[OPEN]** the IFEval subset and harness (Andreca) — the existing
  `scripts/evaluate.py` scores multiple-choice likelihoods only and raises
  `NotImplementedError` for `generate_until`, so a generation evaluator must be
  added without touching the multiple-choice scoring. `chat.py --prompts/--out`
  is the agreed interface.

- **Primary references and code revisions:** assignment source
  `spindro/miniple-challenge` @ `9d61d15` (tag v1.1.0); our work on
  `FrascaHoryzont/FineTuneToken`, branch `feature/sft-pipeline`. Pipeline
  specification: `docs/SFT_SPEC.md`. Commands: `docs/SFT_USAGE.md`.
  **[OPEN]** the published work on response-only masking that we cite — to be
  read and cited with its exact revision before the report. `AGENTS.md`: *"Read
  linked research when relying on it… A technique's success on H100s or another
  dataset is a hypothesis for this 3090 task."* We should treat our hypothesis
  as exactly that.

- **Known risks and uncertainties:**
  1. **Untrained role-token rows.** Ids 32760–32767 never appeared as inputs or
     targets in pretraining, yet with tied embeddings their rows absorbed
     softmax-denominator gradient and weight decay for 50B tokens. If they are
     strongly suppressed, the model may resist emitting `<|assistant_end|>` and
     fail to stop — which would hurt both arms, but response-only more, since
     the stop token is a larger share of its supervision. **Check the row norms
     against the mean row norm before the controlled runs**, and decide then
     whether a documented re-initialization is warranted. Deciding afterwards
     would not be a controlled comparison.
  2. **Effect size versus seed noise.** A 146.5M model tuned on a modest corpus
     may show a difference smaller than seed variance. Three seeds are planned;
     with one seed the claim is labelled preliminary.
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

No run has been performed. Rows are filled as runs complete, failed pilots
included.

| Run | Change / hypothesis | Seed | Tokens (processed / supervised) | GPU-hours | Result / status | Next decision |
|---|---|---|---|---|---|---|
| pilot_response_1m | smoke: does dev loss fall, does memory fit | 1337 | 1M / tbd | — | **not run** | gate for the LR sweep |
| pilot_lr_sweep | LR sensitivity on dev only | 1337 | 1M each / tbd | — | **not run** | pick the peak LR |
| control (`--loss-mode all`) | all-token supervision | 1337 | tbd / tbd | — | **not run** | — |
| candidate (`--loss-mode response`) | response-only supervision | 1337 | tbd (equal) / tbd (lower) | — | **not run** | — |
| ablation (supervised-matched) | isolates *which* tokens from *how many* | 1337 | lower / matched to candidate | — | **not run** | decides the mechanism claim |
| seeds 1338, 1339 | both arms repeated | 1338/1339 | tbd | — | **not run** | robustness, budget permitting |

## Open questions for the team

1. **Corpus** — which SFT dataset, which revision, what licence, how big?
   (Frasca.) Everything budget-shaped depends on this.
2. **Token budget** — what is `--max-sft-tokens` for the reported runs? Needs
   the corpus size and the GPU allocation.
3. **GPU allocation** — how many GPU-hours do we actually have? `AGENTS.md`
   requires this before a long job, and three seeds × three arms may not fit.
4. **IFEval subset and harness** — which subset, scored how, by whom? Needs to
   be frozen before any generations are inspected.
5. **Preregistered prompt set and rubric** — who writes them, and when? They
   must be fixed before we look at any output.
6. **Role-token embedding norms** — needs the 1.4 GB checkpoint downloaded, and
   a decision recorded before the controlled runs (risk 1).
7. **Supervised-matched ablation** — confirm it is in scope; it is the only
   experiment that tests the stated mechanism rather than the headline effect.
