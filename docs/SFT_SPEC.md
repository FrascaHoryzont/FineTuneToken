# SFT specification — MiniPLE Track E

Chat template, tokenization, loss masks, loss normalization and data format for
the instruction-tuning pipeline. This document is the contract between the data
step (Frasca), the trainer, `chat.py`, and every evaluator.

**Authority.** `AGENTS.md`, `docs/PROTOCOL.md` and `docs/TRACKS.md` §E win over
this document. `docs/SFT_TASK_BRIEF.md` is the task definition. Where this file
resolves something the brief left open, it is recorded in §8.

Implemented by `sft/template.py`. Every number and token id below was produced
by running that module against the frozen tokenizer; none is hand-copied.

---

## 1. The frozen tokenizer

Read from `baselines/validation/tokenizer.json` (SHA256
`78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272`, checked by
`scripts/verify_artifacts.py`). Byte-level BPE, 32,759 learned entries plus 9
added special tokens, 65,229 merges.

| Property | Value |
|---|---|
| Vocabulary size | **32,768** |
| BOS | `<|bos|>` = **32759** |
| EOS | **does not exist** |
| PAD | **does not exist** |
| System-role token | **does not exist** |

The nine added tokens occupy ids 32759–32767:

| id | token | used by this template |
|---:|---|---|
| 32759 | `<\|bos\|>` | yes — conversation start |
| 32760 | `<\|user_start\|>` | yes |
| 32761 | `<\|user_end\|>` | yes |
| 32762 | `<\|assistant_start\|>` | yes |
| 32763 | `<\|assistant_end\|>` | yes — end of turn |
| 32764–32767 | `<\|python_start\|>`, `<\|python_end\|>`, `<\|output_start\|>`, `<\|output_end\|>` | **reserved, unused** |

Three properties were checked rather than assumed:

1. Each marker encodes to a **single id** whether `add_special_tokens` is true or
   false, and `decode(..., skip_special_tokens=False)` reproduces it exactly.
2. `prepare_data.py:223-226` encodes documents with `add_special_tokens=False`
   and emits `[<|bos|>] + document_ids`. Pretraining therefore only ever saw
   `<|bos|>`; **ids 32760–32767 are unused slots**, not repurposed text tokens.
3. Because the output head is tied to the token embedding, those rows still
   received softmax-denominator gradient and AdamW weight decay over 50B tokens.
   Their norms relative to the mean row norm are unknown until the checkpoint is
   downloaded — see §9.

No vocabulary entry is added and no embedding is resized, as
`docs/PROTOCOL.md` and `docs/TRACKS.md` §E require ("Keep the frozen tokenizer
initially").

## 2. Chat template

```
<|bos|> ( <|user_start|> user_text <|user_end|>
          <|assistant_start|> assistant_text <|assistant_end|> )+
```

- **BOS**: every rendering starts with `<|bos|>`, matching the pretraining
  document convention, so position 0 is in distribution.
- **End of turn**: `<|assistant_end|>` closes an assistant turn and is the
  generation stop token; `<|user_end|>` closes a user turn.
- **Generation prompt**: rendering stops after `<|assistant_start|>`, so the
  first sampled token is the first response token.
- **Control tokens are inserted as ids, never as text.** Each message's content
  is encoded on its own (`sft/template.py::_encode`), so no BPE merge can span a
  marker or join two messages. Message content containing a marker as literal
  text is rejected, not escaped.
- **System messages are folded into the first user turn**, separated by a blank
  line (`"\n\n"`), inside the normal `<|user_start|>…<|user_end|>` span. The
  separator is prepended to the user piece so the system text and the user text
  keep independent, exact token boundaries. Rationale and alternatives: §8.1.

### Role labels

Every token carries one of `marker` / `system` / `user` / `assistant`.

| Token | Role label |
|---|---|
| `<\|bos\|>`, `<\|user_start\|>`, `<\|user_end\|>`, `<\|assistant_start\|>` | `marker` |
| folded system content | `system` |
| user content (and the `"\n\n"` separator) | `user` |
| assistant content **and `<\|assistant_end\|>`** | `assistant` |

`<|assistant_end|>` is labelled `assistant`, not `marker`, because the model
must learn to emit it — so response-only supervision is exactly
`role == "assistant"` with no special case. `<|assistant_start|>` stays a
`marker`: it is supplied at generation time and never predicted.

### Worked example — `sample-0001`, 13 tokens

User `"Name two colors."`, assistant `"Red and blue."`:

| j | id | role | token |
|--:|--:|---|---|
| 0 | 32759 | marker | `<\|bos\|>` |
| 1 | 32760 | marker | `<\|user_start\|>` |
| 2 | 15273 | user | `Name` |
| 3 | 802 | user | `Ġtwo` |
| 4 | 2844 | user | `Ġcolors` |
| 5 | 46 | user | `.` |
| 6 | 32761 | marker | `<\|user_end\|>` |
| 7 | 32762 | marker | `<\|assistant_start\|>` |
| 8 | 7338 | assistant | `Red` |
| 9 | 288 | assistant | `Ġand` |
| 10 | 2854 | assistant | `Ġblue` |
| 11 | 46 | assistant | `.` |
| 12 | 32763 | assistant | `<\|assistant_end\|>` |

Generation prompt for the same user turn:
`[32759, 32760, 15273, 802, 2844, 46, 32761, 32762]`.

### Worked example — system fold-in, `sample-0003`, 42 tokens

Segment map (`role`, token span, length):

```
[ 0.. 0] marker     1  <|bos|>
[ 1.. 1] marker     1  <|user_start|>
[ 2.. 8] system     7  "You answer in exactly one sentence."
[ 9..17] user       9  "\n\nWhy do leaves change color in autumn?"
[18..18] marker     1  <|user_end|>
[19..19] marker     1  <|assistant_start|>
[20..40] assistant 21  "Shorter days slow chlorophyll production, so …"
[41..41] assistant  1  <|assistant_end|>
```

### Round trip

For all five conversations in `data/sample_sft.jsonl`,
`tokenizer.decode(ids, skip_special_tokens=False)` reproduces the rendered
string byte for byte, including `café`, `thé`, `水`, digits and newlines.

Note what is **not** claimed: piecewise encoding does not generally equal
encoding the whole rendered string, because BPE merges can cross a piece
boundary. The canonical token sequence is **defined** by the piecewise
encoding above; the verified invariant is the decode round trip.

## 3. Labels, masks, and the shift

`MiniPLE.forward(input_ids, targets)` applies **no shift** — `targets[t]` is the
label for position `t`. The pretraining loader pre-shifts
(`train.py::MemmapTokenLoader.next_batch`: `x = chunk[:-1]`, `y = chunk[1:]`),
and the SFT collator does the same.

For a rendering `ids` of length `n`:

```
input_ids = ids[:-1]          # length n-1
targets   = ids[1:]           # length n-1, targets[t] == ids[t+1]
```

**The mask is applied to the target token**, i.e. to index `t+1` of the
rendering. Index 0 is never a target — nothing predicts `<|bos|>`.

| `--loss-mode` | supervised targets |
|---|---|
| `response` | `roles[t+1] == "assistant"` — assistant content and each turn's `<\|assistant_end\|>`. Every assistant turn of a multi-turn conversation is supervised. |
| `all` | every non-pad target, i.e. all of `1 … n-1`. |

`response` is a strict subset of `all` by construction.

Verified on the sample file: `sample-0001` supervises targets
`[8, 9, 10, 11, 12]` under `response`, which decode to exactly
`"Red and blue.<|assistant_end|>"` — nothing from the user turn, nothing from a
marker. The multi-turn `sample-0002` supervises 21 of 38 targets under
`response`, spanning **both** assistant turns (`[11…15]` and `[23…38]`), and
those decode to `"Lisbon.<|assistant_end|>Oslo. Both are coastal capitals,
which is common in Europe.<|assistant_end|>"`.

### Padding

- **Right-padding only**, with length-bucketed batches. No packing of several
  conversations into one sequence.
- The pad **input** id is `<|bos|>` (an in-distribution token); its value is
  irrelevant because pad targets are always masked.
- The collator emits an explicit `attention_mask` (0 on pads) and derives the
  loss mask from it, so a padded row's final real position is **not** supervised
  to predict the first pad token in `all` mode.
- Why right-padding is safe without model changes: `model.py` has no per-sample
  attention mask. The FlashAttention path takes causal + window only
  (`attention_sinks.flash_attention_with_sink`), and the SDPA fallback takes a
  **shared** `[T, T]` boolean mask (`sdpa_attention_with_sink`). Under causal
  attention a real token never attends to a trailing pad. Left-padding would be
  silently wrong, and cross-conversation packing would let conversations attend
  to each other — hence the no-packing rule.

## 4. Loss and its normalization

**Token-level mean over supervised targets in the whole optimizer update:**

```
loss = (Σ over microbatches Σ over supervised targets  CE(logit, target))
       ────────────────────────────────────────────────────────────────────
       (Σ over microbatches  count of supervised targets)
```

Accumulate the CE **sum** and the supervised **count** across all
`--grad-accum` microbatches and divide once. A mean of per-microbatch means
would upweight examples with few response tokens, and a per-sequence mean would
upweight short responses.

**How that works with gradient accumulation.** You cannot divide by the total
supervised count after the fact, because each microbatch's `backward()` has
already run. But the loss masks are known *before* any forward pass, so the
total is computed first:

```python
microbatches = [collate(group) for group in groups]
total = supervised_total(microbatches)          # sft/collate.py
for microbatch in microbatches:
    chunk_sum, _ = masked_loss_sum(model, microbatch)
    (chunk_sum / total).backward()
```

The accumulated gradient is then exactly the gradient of the token-level mean
over the update. `tests/test_sft_collate.py::AccumulationTests` checks this two
ways: accumulated gradients match the full-batch gradients to within 1e-5 of the
gradient scale, and dividing each microbatch by its *own* count gives a
measurably different objective when the counts differ.

**Do not route the SFT loss through `model(x, y)` with `ignore_index=-100`.**
Measured on a tiny CPU model with half the labels masked:

| `loss_backend` | masked loss | normalizes by |
|---|---:|---|
| `chunked` (portable, used on CPU/MPS) | 2.0626 | **all** rows, masked included |
| `torch` (`F.linear_cross_entropy`) | 4.1253 | unmasked rows |
| `liger` (CUDA) | — (CUDA only) | unmasked rows |

Reference values computed directly from the logits: mean over unmasked rows
4.1253, CE-sum over all rows 2.0626. So `model.py::_chunked_linear_cross_entropy`
divides by every row while the other two divide by unmasked rows only. Relying
on it would make the effective gradient scale differ **between the laptop and
the GPU**, and **between the two arms of our own experiment** (they have
different supervised fractions). The SFT trainer therefore computes its own
masked loss from `model._decoder(input_ids)` plus a chunked tied-head projection
(the pattern in `scripts/evaluate.py:88-94`).

**Dev metric.** Held-out assistant-token loss is always computed with the
`response` mask, whatever `--loss-mode` training used, so the two arms are
compared on the same quantity.

## 5. Token accounting

`docs/PROTOCOL.md`: *"For SFT, report total non-padding input tokens and unmasked
assistant loss tokens separately. Padding is not useful data and should not
inflate a sample-efficiency claim."*

| Counter | Definition | `templates/result.json` key |
|---|---|---|
| `tokens_processed` | non-pad input positions forwarded, summed over updates, repeats included | `data.nonpadding_token_exposures` |
| `tokens_supervised` | targets with loss mask 1 | `data.sft_unmasked_response_tokens` |

**The equal-budget quantity is `tokens_processed`.** The two arms see identical
data, identical batches and identical step counts; only which targets are
supervised differs. `tokens_supervised` therefore differs between arms by
design and is reported, never equalized. The inherited pretraining budget —
**49,999,872,000 tokens** — is reported separately and never pooled with SFT
tokens.

On `data/sample_sft.jsonl`, response-only supervision covers **46.5%** of
rendered tokens (92 of 198). Real corpora will differ; the validator reports
this fraction per file.

## 6. Context limit

A rendering is capped at **2,048 ids** (`MiniPLEConfig.max_seq_len`), which
yields 2,047 training positions after the shift — one token conservative, and
simpler than reasoning about the off-by-one at the boundary.

Over-long conversations raise `ConversationTooLongError`. **Nothing is ever
truncated silently**; the data step drops them and the validator lists them.

## 7. Data format

One conversation per line, JSONL:

```json
{"id": "oasst2-000123", "source": "oasst2", "messages": [
  {"role": "system", "content": "..."},
  {"role": "user", "content": "..."},
  {"role": "assistant", "content": "..."}
]}
```

Keys are exactly `id`, `source`, `messages`; extra keys are reported. Rules:

- `id` — non-empty string, unique within a file and **disjoint across splits**.
- `source` — non-empty string; used for the mixture table and for splitting.
- `messages` — non-empty list of `{role, content}`; `role` ∈
  `system` | `user` | `assistant`; `content` a non-empty string.
- At most one `system` message, and only as the first message.
- The first non-system message is `user`; `user` and `assistant` alternate;
  the last message is `assistant` (or `user` for a generation prompt).
- Message content may not contain a template control token as literal text.
- Splits are built by source/conversation **before** any batching, and are
  document-disjoint. Evaluation data — IFEval, HellaSwag, PIQA, ARC,
  `val_l2.bin`, our preregistered prompt set — must never appear.

### Validator

```bash
.venv/bin/python scripts/validate_sft_data.py data/sample_sft.jsonl
.venv/bin/python scripts/validate_sft_data.py data/train.jsonl data/dev.jsonl data/test.jsonl \
    --out runs/data_summary.json
```

Exit 0 clean, 1 problems found, 2 bad usage. It reports, and never rewrites a
data file. Checks: format rules above; rendered- and assistant-token statistics
(min/median/mean/p90/p99/max/total) under the real template; the supervised
fraction; per-source counts; over-long conversations with their ids; duplicate
ids; exact duplicates; near-duplicates; and id overlap between files.

| Flag | Default | Meaning |
|---|---|---|
| `--tokenizer-dir` | `baselines/validation` | directory holding the frozen `tokenizer.json` |
| `--max-seq-len` | 2048 | context cap for the rendering |
| `--allow-over-length` | off | report over-long conversations as a warning, not a failure |
| `--near-dup` / `--no-near-dup` | on | near-duplicate check |
| `--near-dup-threshold` | 0.7 | exact Jaccard that counts as a near-duplicate |
| `--shingle-size` | 4 | words per shingle |
| `--max-report` | 20 | ids listed per category on stdout |
| `--out` | — | machine-readable summary |

**Duplicate method.** Text is normalized to role-tagged, whitespace-collapsed,
lowercased form. Exact duplicates: blake2b-128 of the normalized conversation.
Near-duplicates: MinHash+LSH (128 permutations, 32 bands × 4 rows) over 4-word
shingles generates candidate pairs, and each candidate is then scored with an
**exact** Jaccard over the shingle hashes. LSH is only a candidate generator, so
the threshold is not blurred by MinHash estimation noise (±0.04 at 128
permutations). Candidate recall `1-(1-s⁴)³²` is 0.873 at s=0.5, 0.988 at s=0.6
and ≈1.0 at s≥0.7. Very short texts fall back to character shingles.

## 8. Decisions made here

### 8.1 System messages are folded into the first user turn
The frozen vocabulary has no system-role token. Folding needs no new marker and
keeps the token stream unambiguous; the tokens still carry the `system` role
label, so accounting and any future mask variant remain possible. The
alternative considered was repurposing `<|output_start|>`/`<|output_end|>` as
system delimiters — role-distinguishable in a decoded transcript, but with
misleading token names. **Chosen by Ariana.** Reversible: it is one branch in
`render`.

### 8.2 `sft/template.py` was written in step 2, not step 3
Step 2 requires the validator to report token statistics "under our template",
and step 3 owns the `sft/` package. Rather than implement the template twice —
which would break the brief's own rule that the template be identical in
training, `chat.py` and every evaluation — the canonical renderer was written
now and the validator imports it. Step 3 adds `sft/collate.py` (masks, padding,
batching) and tests 1–7 against both.

### 8.3 Rendering cap is 2,048 ids, not 2,049
See §6. One token conservative; avoids boundary reasoning.

### 8.4 Pad input id is `<|bos|>`
Any id works because pad targets are masked; `<|bos|>` is in distribution.

### 8.5 Over-length is an error by default
`scripts/validate_sft_data.py` exits non-zero when a file contains an over-long
conversation, since a delivered `train.jsonl` must already have them dropped.
`--allow-over-length` downgrades it for exploratory runs.

### 8.6 `.gitignore` was modified
Upstream `/data/` became `/data/*` plus `!/data/sample_sft.jsonl`, so the
hand-written fixture is versioned while prepared corpora stay ignored. This is
the only upstream file the team has changed.

### 8.7 Near-duplicate defaults are 4-word shingles at Jaccard 0.7
Chosen against a measured case: two conversations differing by two words out of
about forty score 0.763 / 0.711 / 0.658 at 3- / 4- / 5-word shingles. 5-word
shingles at 0.8 — the first configuration tried — missed it. Frasca can raise
the threshold if the real corpus produces false positives; the exact score is
reported for every flagged pair.

### 8.8 Fresh AdamW, no weight decay on 1-D parameters
`docs/SFT_TASK_BRIEF.md` §3.4 specifies AdamW, so `train_sft.py` does not reuse
the pretraining `MuonAdamW`. Decay applies to matrices and embeddings
(`ndim >= 2`); RMSNorm gains and the per-head sink logits are excluded, the usual
convention. Default `--weight-decay 0.0`.

### 8.9 SFT checkpoints store `schedule.tokens_per_step = 0`
`scripts/evaluate_loss.py:67` reads that field and reports
`step x tokens_per_step` as `training_tokens`. The product is meaningless for
variable-length padded batches, so it is set to an obviously non-physical 0
rather than a plausible wrong number. Authoritative counters live in the
checkpoint's `sft` block and in `run_meta.json`. `docs/SETUP.md` §7 gives the
same instruction. **When reading an `evaluate_loss.py` report for an SFT
checkpoint, ignore `training_tokens`.**

### 8.10 The trailing partial update is dropped
Every optimizer update has exactly `--grad-accum` microbatches, so a leftover
tail shorter than that is not trained on and its tokens are never counted as
consumed. The alternative — a short final update — would change the effective
batch size for one step.

### 8.11 Over-long conversations stop the trainer
`train_sft.py` exits with the offending file, line and id, and points at
`scripts/validate_sft_data.py`. `--skip-over-length` records the skipped ids in
`run_meta.json` instead. Nothing is truncated either way.

### 8.12 The LR schedule is exact, not estimated
Lengths and masks are known before training, so the token budget resolves to an
exact update count and warmup/decay are computed against it. A budget that
stops mid-epoch is honoured at the next completed update, and the overshoot is
recorded as `run_meta.json: budget_overshoot`.

### 8.13 `chat.py` recomputes the prefix instead of using a KV cache
`inference.KVGenerator` requires CUDA and the pinned FlashAttention build
(`inference.py:22`), and its cached path goes through
`attention_sinks.cached_attention_with_sink`, which raises without it. `model.py`
is not ours to change, so `chat.py` runs its own portable decode loop through the
SDPA path: O(T²) rather than O(T), amortized by batching. Prompts are
length-bucketed and right-padded, each row writing at its own cursor — left
padding would be unsafe for the same reason it is in training.

A faster path would mean adding a portable cached-attention branch to `model.py`,
which needs approval before anyone attempts it.

### 8.14 Generation stops at `<|assistant_end|>` **or** `<|bos|>`
`<|bos|>` is the pretraining document delimiter, so a base model that never
learned the chat template typically emits it to end a "document". Honouring both
keeps decoding literally identical between base and tuned models rather than
special-casing either. The stop token is excluded from the response text.

## 9. Open questions

1. **Untrained role-token rows.** Ids 32760–32767 were never inputs or targets
   during pretraining but, with tied embeddings, their rows took
   softmax-denominator gradient and weight decay for 50B tokens. Measure their
   norms against the mean row norm once `baselines/50b/final_l3_mix.pt` is
   downloaded. If they are strongly suppressed, consider whether a documented
   re-initialization is warranted — that would be a disclosed deviation and
   needs a decision before the controlled runs, not after.
2. **A supervised-token-matched third arm.** The hypothesis holds
   `tokens_processed` equal (§5). A third arm matching `tokens_supervised`
   instead would separate "which tokens are supervised" from "how much
   supervision signal". Worth it only if the GPU budget allows.
3. **Does `prepare_data.py`'s source text ever contain a marker literally?**
   Negligible for web text, but it means the role-token rows may have seen a
   handful of exposures rather than exactly zero. Only matters for the wording
   of a claim, not for the design.

## 10. Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```

**95 tests, all passing on CPU in about 40 s**: the 29 upstream tests plus 66
SFT tests. Checks 1–8 of `docs/SFT_TASK_BRIEF.md` §4 are covered.

| Brief §4 check | Where |
|---|---|
| 1 mask and shift | `test_sft_template.py`: `test_shift_is_next_token_everywhere`, `test_response_mask_matches_hand_written_indices`, `test_supervised_labels_decode_to_the_assistant_turns_only`, `test_no_marker_bos_or_user_token_is_supervised`, `test_end_of_turn_is_supervised_in_response_mode`, `test_assistant_start_is_never_supervised` |
| 2 loss modes | `test_all_mode_supervises_every_target`, `test_response_is_a_strict_subset_of_all` |
| 3 padding | `test_sft_collate.py`: `test_padding_positions_have_no_attention_and_no_loss`, `test_all_mode_does_not_supervise_the_first_pad_target`, `test_supervised_count_is_padding_invariant`, `test_padding_does_not_change_the_loss`, `test_pad_id_choice_does_not_change_the_loss` |
| 4 loss equivalence | `test_masked_loss_matches_manual_cross_entropy` (δ ≤ 1e-6), `test_loss_is_a_token_mean_not_a_sequence_mean`, `test_chunking_does_not_change_the_loss` |
| 5 template round trip | `test_documented_ids_and_roles`, `test_round_trip_decodes_to_rendered_text`, `test_round_trip_survives_non_ascii_digits_and_newlines`, `test_turn_by_turn_encoding_keeps_boundaries_exact` |
| 6 multi-turn | `test_every_assistant_turn_is_supervised`, `test_system_message_is_folded_and_not_supervised` |
| 7 over-length | `test_over_length_conversation_raises_and_does_not_truncate`, `test_exactly_at_the_limit_is_accepted` |
| 8 overfit smoke test | `test_sft_train.py`: `test_loss_drops_clearly` and the rest of `TrainerSmokeTests` / `TrainerGuardTests`; `test_sft_chat.py::TrainThenChatTests` closes the loop — train to overfit, then `chat.py` returns the memorized answer and stops on its own |

Beyond the brief, because `docs/CODE_GUIDE.md` asks for them:

- **Accumulation equivalence** — full batch versus split-and-accumulated
  gradients (see §4).
- **Causality** — altering the last three input tokens leaves every earlier
  hidden state bit-identical, which is *why* trailing pads are harmless.
- **Batching is independent of `--loss-mode`** — the two arms get identical
  batches, which is what makes `tokens_processed` equal by construction.
- **Batched generation matches single-prompt generation** token for token under
  greedy decoding, so right-padded rows of different lengths cannot influence
  each other during inference either.
- **Base and tuned models run under identical decoding** — the two sidecar
  `decoding` blocks must compare equal, which is `docs/TRACKS.md` §E's
  requirement made testable.

Expected ids, roles and supervised index lists are written into the tests as
literals, not derived by calling the code under test, so they can be checked by
eye against §2.
