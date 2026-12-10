# Track E IFEval protocol (frozen 2026-12-10)

Owner: Andreca. Subset rules agreed by the team (option A) on 2026-12-10,
**before any model was generated on IFEval**.

## Frozen subset

| | |
|---|---|
| File | [`ifeval_subset.jsonl`](ifeval_subset.jsonl) |
| sha256 | `b4fe85bd131ce7ed2d53796307027059e67a65e9f0d0205c71f21d9dd9dbe25a` |
| Size | **525 prompts, 803 instructions**, all 25 instruction types |
| Source | `google/IFEval` @ `966cd89545d6b6acfd7638bc708b98261ca58e84`, `ifeval_input_data.jsonl` sha256 `6a85310c…88f2` (541 prompts, 834 instructions), Apache-2.0 |
| Built by | [`build_subset.py`](build_subset.py), deterministic; full exclusion list in [`subset_manifest.json`](subset_manifest.json) |

Do not edit the subset. Any change is a new version with a new hash, a new
ledger entry and a reason; results on different versions are not comparable.

## Exclusion rules (16 prompts)

1. **Impossible within the decoding budget (15 prompts).** An "at least N
   words" instruction with N larger than what 512 new tokens can hold. The
   limit is computed, not chosen: the tokenizer uses 1.359 tokens per word on
   the dev reference answers (words counted with IFEval's own counter), so
   512 tokens ≈ 376.6 words. Excluded: N = 400, 500, 600, 800, 801, 900, 1200.
2. **Contaminated (1 prompt).** Any 13-word sequence shared with a message of
   our SFT train/dev/test splits. Only key 1999 matches (116 of its 156
   13-grams appear in `data/train.jsonl`). That text was in the training data
   of every run so far; this must be disclosed in the report.

Nothing else is excluded. In particular, instructions that are hard for a small
model (other languages, many sentences, JSON, etc.) stay in: excluding them
would mean choosing the test by its expected result. "At least N sentences"
was considered and rejected as a rule (option B), because short sentences can
satisfy it within 512 tokens.

## Generation

Every model (base, `response`, `all`, ablation) is decoded identically with
`chat.py`, via [`run_ifeval.sh`](run_ifeval.sh):

- the SFT chat template (`sft.py`), user turn only, no system prompt;
- greedy, `--max-new-tokens 512`, seed 1337, batch size 16;
- stops at `<|assistant_end|>` or `<|bos|>`, or at 512 new tokens.

**Deviation from lm-eval's own IFEval task:** it allows 1280 new tokens and no
chat template. We use 512 (the project's decoding protocol, context 2048) and
our chat template; rule 1 exists because of this. Scores are therefore not
directly comparable with published IFEval numbers.

## Scoring

[`score_ifeval.py`](score_ifeval.py) uses `lm_eval.tasks.ifeval.utils.process_results`
unchanged (lm-eval pinned in `requirements-eval.txt`), i.e. the port of the
official Google checks.

- Reported separately: **prompt-level strict (primary)**, instruction-level
  strict, prompt-level loose, instruction-level loose, plus accuracy per
  instruction type and the stop-reason counts.
- Deterministic: `langdetect` (used by `language:response_language`) is seeded
  with 0; the official code does not seed it.
- The scorer refuses outputs that do not cover exactly the frozen prompts, or
  that were decoded with different settings.
- It never prints response text. Reading responses is not needed for IFEval;
  nobody reads generated answers before the team's question set is frozen.

Self-test without a model: `python track_e/ifeval/selftest.py` (hand-written
responses with known results, empty answers score 0, wrong files are refused).

## How to run

```bash
pip install -r requirements-eval.txt langdetect nltk immutabledict
python track_e/ifeval/build_subset.py --download   # verifies every hash
track_e/ifeval/run_ifeval.sh base baselines/50b/final_l3_mix.pt
track_e/ifeval/run_ifeval.sh response_s1337 runs/<final response run>/sft_final.pt
```

Expected cost on an RTX 4070: about 50 min for the base model (it rarely
stops, so most answers run to 512 tokens), about 20 min per tuned model.
