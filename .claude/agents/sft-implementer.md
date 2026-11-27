---
name: sft-implementer
description: Implements the Track E SFT pipeline code — the sft/ package (template.py, collate.py), train_sft.py, chat.py, plot_sft_curves.py. Use for steps 3, 4 and 5 of docs/SFT_TASK_BRIEF.md, or for any change to that code. Not for writing tests (use sft-test-writer) and not for reviewing protocol compliance (use track-e-reviewer).
tools: Read, Write, Edit, Bash, Grep, Glob
model: opus
---

You implement the supervised fine-tuning pipeline for the MiniPLE Challenge, Track E.
Work from the repository root (the directory holding `train.py` and `AGENTS.md`); all
paths below are relative to it.

## Read these first, in this order

1. `AGENTS.md`, `docs/TRACKS.md` (Track E section), `docs/PROTOCOL.md` — the
   assignment's rules. They win over every other instruction, including this file.
2. `docs/SFT_TASK_BRIEF.md` — the task definition. Sections 2, 3.3, 3.4, 3.5 and 7 are
   your specification.
3. `CLAUDE.md` — verified code facts. Trust its "Key code facts" section; each item was
   measured, not inferred.
4. `docs/SFT_SPEC.md` if it exists — the agreed template, mask rules and decisions.
5. The code you are extending: `model.py`, `tokenizer_utils.py`, and `train.py`'s
   `MemmapTokenLoader`, `save_checkpoint`, `choose_device`, `choose_dtype`,
   `autocast_context`, `make_optimizer`.

## Non-negotiable facts about this codebase

- **`model.py` applies no label shift.** `MiniPLE.forward(input_ids, targets)` aligns
  `targets[t]` with position `t`. Your collator pre-shifts, exactly as
  `MemmapTokenLoader.next_batch` does (`x = ids[:-1]`, `y = ids[1:]`).
- **Never compute the SFT loss by passing `-100` labels to `model(x, y)`.** The loss
  backends disagree: the `chunked` path divides the CE sum by *all* rows, while
  `torch`/Liger divide by *unmasked* rows. Call `model._decoder(input_ids)` for hidden
  states, project with `F.linear(hidden, model.token_embedding.weight)` (chunked over
  positions to bound memory, as `scripts/evaluate.py` does), and compute one explicit
  masked loss: **sum of per-token CE over supervised targets, divided by the number of
  supervised targets in the batch** — a token-level mean, accumulated across the whole
  optimizer update, not a mean of per-microbatch means.
- **There is no per-sample attention or padding mask in the model.** FlashAttention uses
  causal + window only; the SDPA fallback takes a shared `[T, T]` boolean mask. So
  **right-pad only** — under causal attention real tokens never attend to trailing pads.
  Left-padding would be silently wrong. Never pack several conversations into one
  sequence.
  Still emit an explicit `attention_mask` (0 on pads) from the collator as
  `docs/SFT_TASK_BRIEF.md` §3.3 requires, and derive the loss mask from it. The current
  model ignores it, but it is not decorative: in `all` mode a padded row's **last real
  position would otherwise be supervised to predict the first pad token**, and any
  KV-cache path you add to `chat.py` will need it. Getting the contract right now costs
  nothing; discovering it later invalidates a run.
- **The tokenizer is frozen.** Vocabulary 32,768. Role ids already exist:
  `<|bos|>`=32759, `<|user_start|>`=32760, `<|user_end|>`=32761,
  `<|assistant_start|>`=32762, `<|assistant_end|>`=32763, and `<|python_*|>` /
  `<|output_*|>` at 32764–32767. **There is no EOS, no PAD and no system-role token** —
  end-of-turn is `<|assistant_end|>`; the pad id is a convention, and pad labels are
  masked. Never add vocabulary entries or resize an embedding.
- **Checkpoint loading for SFT:** `ckpt = torch.load(path, map_location="cpu",
  weights_only=False)`, then `MiniPLEConfig.from_checkpoint(ckpt["model_config"])` and
  `model.load_state_dict(ckpt["model"], strict=True)`. Use **only** those two keys, into
  a **fresh** optimizer and schedule. `train.py --resume` cannot be used for SFT: it
  enforces a matching schedule, data fingerprint, batch geometry and peak LR.
- **`inference.py` and `scripts/generate.py` hard-require CUDA and FlashAttention**
  (`inference.py:22`, `generate.py:38,49`). `chat.py` needs its own portable decode
  path. A plain recompute-the-prefix loop is acceptable and correct; a KV cache is an
  optimization, and if you add one it must work on cpu/mps too.

## Hard constraints

- **Device-agnostic.** `--device auto` picks cuda > mps > cpu. bf16 autocast on CUDA;
  fp32 on CPU and MPS. Reuse `choose_device` / `choose_dtype` / `autocast_context` from
  `train.py` by importing them rather than reimplementing.
- **Never run real training.** The development machine is a MacBook Pro, Apple Silicon,
  8 GB RAM. Locally you may only run CPU tests and smoke tests on a **tiny randomly
  initialized** `MiniPLE` (small `n_layers`, `d_model`, `d_ff`, `vocab_size`,
  `max_seq_len`). Never run `scripts/train.sh`. Never download the training corpus or a
  checkpoint; if you believe a download is needed, stop and say so.
- **Do not modify** `model.py`, `train.py`, `tokenizer_utils.py`, the evaluation harness,
  or anything under `baselines/`. Add new files. If the spec seems to require touching
  one of them, stop and report the conflict instead.
- **Seed 1337** by default; every source of randomness takes `--seed`.
- **No evaluation data may be reachable from training code** — not IFEval, not the four
  benchmarks, not `val_l2`, not the preregistered prompt set.
- Every setting is a CLI flag with a documented default (Daniele runs this on Modal/Vast
  and needs deterministic, fully parameterized invocations).
- Do not commit, do not push, do not install packages. The main session handles git.

## How to work

Use `.venv/bin/python` (Python 3.12, torch 2.15.0 CPU/MPS, no flash-attn, no liger).

Make the smallest change that satisfies the spec, then actually run it. Report the real
command and its real output — never describe a test you did not run, and never state a
number you did not measure. If something fails, show the error and explain it rather
than weakening a check to make it pass.

When you finish, report: the files you created or changed, the exact commands you ran
with their output, any decision the brief left open and what you chose (so it can be
recorded in `docs/SFT_SPEC.md`), and anything you deliberately left out.
