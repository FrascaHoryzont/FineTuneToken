# CLAUDE.md — FineTuneToken / MiniPLE Challenge, Track E

## Order of authority

1. `AGENTS.md`, `docs/TRACKS.md` §E, `docs/PROTOCOL.md` — the assignment's rules. These
   win over everything below.
2. `docs/SFT_TASK_BRIEF.md` — Ariana's full brief for the SFT pipeline. **This is the
   task definition.** Read it end to end before working. Flag any conflict with (1).
3. This file — orientation, verified code facts, and local environment notes.

## What this repository is

The team repository `FrascaHoryzont/FineTuneToken`. The MiniPLE assignment source was
imported at its root:

- Upstream: `spindro/miniple-challenge`, commit `9d61d150b88e394cb5d67ce49965136ca7e7f387`, tag **v1.1.0**
- Added as the git remote `upstream` (fetch only; never push there)
- The team's original `README.md` was replaced by the assignment README; `LICENSE` is the team's

Imported source stays as close to upstream as possible so a reviewer can read a clean
diff (`docs/DELIVERABLES.md` §1 asks for "changed source or a clean patch"). Our work
goes in **new** files: `sft/`, `train_sft.py`, `chat.py`, `plot_sft_curves.py`,
`scripts/validate_sft_data.py`, `tests/test_sft_*.py`, `docs/SFT_*`, `runs/`.

## Track E in one paragraph

Start from the supplied 50B-token base checkpoint `baselines/50b/final_l3_mix.pt`
(146,496,016 parameters — "50B" is *training tokens*, not parameters; 18 layers, width
640, context 2048, vocabulary 32,768). Build a supervised fine-tuning pipeline — chat
template, role boundaries, assistant-response loss masks, padding masks, end-of-turn
convention — train a **fresh optimizer and schedule** from the pretrained *weights*,
then evaluate both instruction following and retention of base skills against the
**unmodified base model** under identical prompting and decoding.

## Our hypothesis

> At an equal SFT token budget, **response-only** loss masking (only assistant tokens
> supervised) beats **all-token** supervision on IFEval, and forgets less on the four
> base benchmarks (HellaSwag `acc_norm`, PIQA `acc`, ARC-Easy `acc`, ARC-Challenge
> `acc_norm`).

Control = all-token (`--loss-mode all`). Treatment = response-only (`--loss-mode
response`). One factor changes; both modes live behind one flag in the same code path.

"Equal SFT token budget" = equal **`tokens_processed`** (non-padding input tokens), per
`docs/SFT_TASK_BRIEF.md` §3.4. `tokens_supervised` necessarily differs between arms and
is reported separately. Confirm this reading in `docs/SFT_SPEC.md`.

## Team and hand-offs

| Person | Role | Needs from us |
| --- | --- | --- |
| Ariana | SFT pipeline (`docs/SFT_TASK_BRIEF.md`) | — |
| Frasca | Data: `train.jsonl` / `dev.jsonl` / `test.jsonl` | data-format spec + `scripts/validate_sft_data.py` |
| Andreca | GPU pilots (RTX 4070) + IFEval evaluator | `train_sft.py` and `chat.py` that run on CUDA with one command |
| Daniele | Modal / Vast infrastructure, final runs | every setting as a CLI flag, deterministic outputs, `run_meta.json` per run |

## How to work

- **Step by step**, in the order of `docs/SFT_TASK_BRIEF.md` §5. After each step: run the
  tests, give a short summary, **wait for Ariana's OK** before the next step.
- Branch `feature/sft-pipeline`. Commit after each finished step with a clear message.
  **Do not push, do not open PRs** unless asked.
- Ask before any download > 500 MB and before installing anything outside `.venv`.
- Unspecified decisions: pick the simplest correct option, record it in
  `docs/SFT_SPEC.md`, and say so.
- Keep an experiment ledger with `templates/PROPOSAL.md`, `templates/REPORT.md`,
  `templates/result.json` — configuration, command, code revision, seed, token budget,
  checkpoint hash, GPU-hours, result, decision, **including failed pilots**.
- Use `rg` for search. Reuse existing helpers. No new dependencies without a concrete need.

## Project agents

Defined in `.claude/agents/`; invoke them by name with the Agent tool.

| Agent | Use for |
| --- | --- |
| `sft-implementer` | the `sft/` package, `train_sft.py`, `chat.py`, `plot_sft_curves.py` — brief steps 3–5 |
| `sft-test-writer` | `tests/test_sft_*.py` — the eight CPU checks in brief §4 |
| `sft-data-validator` | the §3.1 data contract, `scripts/validate_sft_data.py`, `data/sample_sft.jsonl` — brief step 2 |
| `track-e-reviewer` | read-only audit against `AGENTS.md` / `PROTOCOL.md` / `TRACKS.md` §E, before any GPU spend or hand-off |

They do not commit or push; git stays with the main session. Each one restates the hard
constraints, so update the agent files too whenever a constraint here changes.

## Do not

- Do not train the real model locally (see hardware below).
- Do not change the tokenizer, `model.py`, `train.py`, or the evaluation harness's
  multiple-choice scoring. Add new files instead.
- Do not pack several conversations into one sequence — they would attend to each other.
  Pad instead, with length-bucketed batches.
- Do not truncate over-long conversations silently: raise a clear error; the data step
  drops them.
- Do not let training code read IFEval, the four benchmarks, `val_l2`, or our prompt set.
- Never commit secrets (Hugging Face, Modal, Vast.ai, GitHub tokens) — not in code, not
  in config. Keep them in the shell environment or an untracked `.env`.
- Do not commit data files over a few KB, or any checkpoint.

## Assignment rules we must not break

From `docs/PROTOCOL.md`, `docs/TRACKS.md` §E and `AGENTS.md`:

1. **No evaluation data in training.** Keep IFEval prompts, gold responses and the four
   benchmarks' examples — and near-duplicates or transformed copies — out of tuning data.
2. **Split before packing**, by source *and* by conversation. All splits document-disjoint.
3. **Deduplicate**, including near-duplicates, across train / dev / test.
4. **Fixed dev split for every decision; untouched test split for the report.** Until an
   instructor-held-out test set exists, label results as development-set results.
5. **Report the inherited 50B pretraining budget separately** from new SFT tokens and
   GPU-hours (exactly 49,999,872,000 tokens). Never compare total sample efficiency with
   scratch (A–D) models.
6. **Same prompting and decoding for base and SFT model** — fixed prompts, fixed sampling
   settings, fixed seeds, documented. The template must be identical in training,
   `chat.py`, and every evaluation.
7. **Report both token counters separately:** non-padding input tokens and unmasked
   assistant loss tokens (`result.json` keys `nonpadding_token_exposures`,
   `sft_unmasked_response_tokens`). Padding must not inflate a sample-efficiency claim.
8. **Report prompt-level and instruction-level IFEval accuracy separately.**
9. **`baselines/` is immutable.** Never modify `baselines/validation/val_l2.bin` or
   `baselines/validation/tokenizer.json` — their SHA256s are checked by
   `scripts/verify_artifacts.py`, `prepare_data.py` and the trainer. Adding a *verified*
   downloaded release checkpoint to its designated baseline path is the only allowed
   addition.
10. **The tokenizer is frozen.** No new vocabulary entries, no resized embeddings. Role
    markers use ids that already exist (they do — see below).
11. **Parameter inventory** covers the complete base-plus-adapter model, not just the
    trainable subset. Size band: 131,846,415–161,145,617.
12. **Never invent numbers.** No fabricated benchmark scores, timings or "completed" runs.
    Preserve negative results and failed pilots.
13. **Seed 1337** by default; everything that uses randomness takes `--seed`.

## Hardware and where things run

| Machine | Role | Rules |
|---|---|---|
| MacBook Pro, Apple Silicon, **8 GB RAM** (Ariana) | code, CPU unit tests, small data prep, tiny-model smoke tests | **Never train the real model here.** Never run `scripts/train.sh` (it auto-prepares the 6 GB corpus). Loading the real 50B checkpoint locally is allowed only for a single short generation check, and only when Ariana asks. |
| RTX 4070 (Andreca) | GPU pilots, IFEval | |
| Modal A10G (Daniele) | dry run / development | |
| One rented RTX 3090, Vast.ai | **final reported runs** | the assignment's reference hardware |

Device-agnostic is a requirement: `--device auto` picks **cuda > mps > cpu**; bf16
autocast on CUDA, fp32 on CPU and MPS. `train.py` already has
`--device auto|cuda|mps|cpu`; `scripts/evaluate.py`, `inference.py` and
`scripts/generate.py` do **not** — see the code facts below.

Laptop limits: 8 GB RAM (the full 146.5M model is ~0.6 GB of FP32 weights — it loads for
a forward pass, but tests use tiny configs); disk ~10 GB free at setup, check `df -h`
before any download; do **not** download the 3B training corpus (Track E does not need
it); **ask before the ~1.4 GB 50B checkpoint**.

## Local environment

```bash
cd <repository root>          # the directory holding train.py and AGENTS.md
source .venv/bin/activate     # Python 3.12.11 (Homebrew), arm64
```

- `.venv` created with `/opt/homebrew/bin/python3.12`, **not** by `scripts/install.sh` —
  that installer hard-asserts Linux x86_64 and installs CUDA wheels.
- Installed: `requirements.txt` + `requirements-eval.txt` only. torch **2.15.0**
  (CPU/MPS arm64). No `flash-attn`, no `liger-kernel` — CUDA-only.
- GPU boxes use the documented stack (torch 2.8.0 / CUDA 12.8, FlashAttention
  2.8.3.post1, Liger 0.8.4) via `bash scripts/install.sh`. **Disclose the local-vs-GPU
  software difference in the report;** numerics differ between backends.
- Local package snapshot: `environment_mac.txt`. Regenerate as `environment.txt` on the 3090.

Setup checks, all passing locally:

```bash
python3 scripts/check_starter.py                        # PASS (stdlib only)
python3 scripts/verify_artifacts.py --checkpoints none  # PASS, frozen references intact
.venv/bin/python -m unittest discover -s tests -v       # 29 tests OK
```

## Key code facts (verified locally, not assumed)

- **No shift inside the model.** `MiniPLE.forward(input_ids, targets)` aligns
  `targets[t]` with position `t`. The *loader* pre-shifts (`train.py`
  `MemmapTokenLoader.next_batch`: `x = chunk[:-1]`, `y = chunk[1:]`). Our collator must
  do the same.
- **Checkpoint layout:** `{"model", "optimizer", "step", "loader_states", "args",
  "schedule", "model_config", "scaler", "torch_rng", "numpy_rng", "python_rng", ...}`.
  SFT loads `ckpt["model"]` + `MiniPLEConfig.from_checkpoint(ckpt["model_config"])`
  **only**, into a fresh optimizer. `train.py --resume` is unusable for SFT by design —
  it enforces matching schedule, data fingerprint, batch geometry and peak LR.
- **The frozen tokenizer already has chat roles** (so §3.2 takes the "unused special
  tokens" branch): `<|bos|>`=32759, `<|user_start|>`=32760, `<|user_end|>`=32761,
  `<|assistant_start|>`=32762, `<|assistant_end|>`=32763, `<|python_start|>`=32764,
  `<|python_end|>`=32765, `<|output_start|>`=32766, `<|output_end|>`=32767. They
  tokenize to single ids whether or not `add_special_tokens` is set, and round-trip
  through `decode`.
- **There is no EOS and no PAD token, and no `system` role token.** End-of-turn is
  `<|assistant_end|>`. Pad id is a convention (labels are masked anyway). A system
  message needs a documented convention — simplest is folding it into the first user turn.
- **Role token rows 32760–32767 are effectively untrained.** `prepare_data.py` emits
  `[bos] + document_ids` with `add_special_tokens=False`, so pretraining only ever saw
  `<|bos|>`. With tied embeddings those rows still received softmax-denominator gradient
  and weight decay — check their norms against the mean row norm once the checkpoint is
  downloaded.
- **The three loss backends disagree under `ignore_index=-100`.** Measured on a tiny CPU
  model with half the labels masked: `chunked` divides the CE sum by **all** rows (0.5×
  here) while `torch` (`F.linear_cross_entropy`) and Liger divide by **unmasked** rows.
  So do **not** route SFT through `model(x, y)` with `-100`: implement one explicit
  masked loss with a single documented normalization (token-level mean over supervised
  targets in the batch). Otherwise the effective learning rate silently differs between
  the two arms and between laptop and GPU.
- **No per-sample attention/padding mask exists.** The FlashAttention path uses causal +
  window only; the SDPA fallback takes a shared `[T, T]` boolean mask. Right-padding plus
  a loss mask is therefore safe with zero model changes — left-padding and
  cross-conversation packing are not (another reason for the no-packing rule).
- **The benchmark harness cannot generate.** `scripts/evaluate.py` implements
  `_loglikelihood_tokens`; `generate_until` and `loglikelihood_rolling` raise
  `NotImplementedError`. `docs/TRACKS.md` §E says adding a generation evaluator is part
  of Track E — that is Andreca's IFEval evaluator, and it must not change the existing
  multiple-choice scoring.
- **`inference.py` / `scripts/generate.py` hard-require CUDA + FlashAttention**
  (`inference.py:22`, `generate.py:38,49`), and `scripts/evaluate.py` only knows
  `cuda:0`/`cpu` (`evaluate.py:34`). `chat.py` needs its own portable decode path to
  satisfy `--device auto`.
