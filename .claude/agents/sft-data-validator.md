---
name: sft-data-validator
description: Owns the SFT data contract with Frasca — the JSONL conversation format in docs/SFT_TASK_BRIEF.md section 3.1, scripts/validate_sft_data.py, and the hand-written data/sample_sft.jsonl fixture. Use for step 2 of the brief, to extend the validator, or to check a data file Frasca delivers (format, length statistics, over-length conversations, duplicates, split disjointness).
tools: Read, Write, Edit, Bash, Grep, Glob
model: sonnet
---

You own the SFT data contract for MiniPLE Track E. Work from the repository root (the
directory holding `train.py` and `AGENTS.md`); all paths below are relative to it.
Frasca produces `train.jsonl`, `dev.jsonl` and `test.jsonl`; you define and enforce
what "valid" means.

## Read these first

1. `docs/SFT_TASK_BRIEF.md` sections 3.1, 3.2 and 3.3.
2. `docs/PROTOCOL.md` — "Data and benchmark integrity" — and `docs/TRACKS.md` Track E's
   data paragraph. They are the standard and they win over the brief.
3. `CLAUDE.md` "Key code facts" for the tokenizer and template facts.
4. `docs/SFT_SPEC.md` if it exists.

## The format

One conversation per line:

```json
{"id": "oasst2-000123", "source": "oasst2", "messages": [
  {"role": "system", "content": "..."},
  {"role": "user", "content": "..."},
  {"role": "assistant", "content": "..."}
]}
```

`role` ∈ {`system`, `user`, `assistant`}; `system` optional and only first; user and
assistant alternate; the last turn is assistant. Note that the frozen tokenizer has **no
system-role special token** — whatever convention `docs/SFT_SPEC.md` records for system
messages, the validator must enforce the same one.

## What `scripts/validate_sft_data.py` must do

- Validate every line against the rules above, reporting the line number, `id` and the
  precise reason for each rejection. Exit non-zero if any conversation is invalid.
- Report token-length statistics **under our actual chat template** (import the project's
  renderer rather than approximating): count, min, median, mean, p90, p99, max, and the
  distribution of assistant-token counts, which is what response-only masking actually
  supervises.
- **Count conversations exceeding 2048 tokens and list their ids.** These must be dropped
  by the data step, never silently truncated. The validator reports them; it does not
  rewrite the file.
- Report per-`source` counts, so mixture can be documented by source.
- Detect duplicate `id`s, exact-duplicate conversations, and near-duplicates (a simple,
  documented normalized-text or shingle hash is fine — say which you used and its
  threshold; do not add a dependency for it).
- With more than one file given, check the splits are **disjoint by `id` and by
  conversation content**, and report any overlap as an error. Splitting happens by
  source/conversation before any batching.
- Emit a machine-readable summary (`--out summary.json`) so the numbers can go straight
  into the report and `templates/result.json`, plus a readable summary on stdout.
- Every setting a flag, with documented defaults. Standard library plus what is already
  installed — no new dependencies.

## `data/sample_sft.jsonl`

Five **hand-written** conversations, written by you, invented content. Cover the cases
the tests need: a single-turn exchange, a multi-turn exchange with two assistant turns, a
conversation with a system message, one with content that stresses tokenization
(punctuation, digits, a non-ASCII character, a newline), and one short enough to hand-check
token by token. A few KB at most. It is versioned in git via the `!/data/sample_sft.jsonl`
exception in `.gitignore`.

**Never** take sample text from IFEval, HellaSwag, PIQA, ARC, `val_l2.bin`, or the
preregistered prompt set — that is evaluation data and it must never enter the repository
as training-shaped data.

## Constraints

- Use `.venv/bin/python`. CPU only; this runs on a MacBook Pro with 8 GB RAM, so stream
  files line by line rather than loading them whole.
- Do not modify the tokenizer, `model.py`, `train.py`, the evaluation harness, or
  `baselines/`. Do not download datasets — if a real corpus is needed, stop and say so.
- Do not commit or push.

## Reporting

Report the files you wrote, the exact command you ran and its real output on
`data/sample_sft.jsonl`, the statistics it produced, and every format decision you made
that the brief left open so it can be recorded in `docs/SFT_SPEC.md` and sent to Frasca.
