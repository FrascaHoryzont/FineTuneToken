# SFT pipeline — MiniPLE Track E

Specification (§1–10) and commands (§11) for the instruction-tuning pipeline.
The contract between the data step (Frasca), the trainer, `chat.py`, and every
evaluator.

**Authority.** `AGENTS.md`, `docs/PROTOCOL.md` and `docs/TRACKS.md` §E win over
this document. Where this file
resolves something the brief left open, it is recorded in §8.

Implemented by `sft.py`. Every number and token id below was produced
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
  is encoded on its own (`sft.py::_encode`), so no BPE merge can span a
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

### Worked example — a single turn, 13 tokens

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

### Worked example — system fold-in, 42 tokens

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

`tokenizer.decode(ids, skip_special_tokens=False)` reproduces the rendered
string byte for byte, including `café`, `水`, digits and newlines. Checked in
`tests/test_sft.py`.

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

Verified in `tests/test_sft.py`: the single-turn example supervises targets
`[8, 9, 10, 11, 12]` under `response`, which decode to exactly
`"Red and blue.<|assistant_end|>"` — nothing from the user turn, nothing from a
marker. A two-turn conversation supervises 21 of 38 targets under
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
total = supervised_total(microbatches)          # sft.py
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

On the current corpus (§7.1) response-only supervision covers **47.7%** of
non-padding input tokens in `train.jsonl`. The validator reports this fraction
per file.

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
.venv/bin/python sft.py validate data/train.jsonl data/dev.jsonl data/test.jsonl
.venv/bin/python sft.py validate data/train.jsonl data/dev.jsonl data/test.jsonl \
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

### 8.2 `sft.py` was written in step 2, not step 3
Step 2 requires the validator to report token statistics "under our template",
and step 3 owns the `sft/` package. Rather than implement the template twice —
which would break the brief's own rule that the template be identical in
training, `chat.py` and every evaluation — the canonical renderer was written
now and the validator imports it. Step 3 adds `sft.py` (masks, padding,
batching) and tests 1–7 against both.

### 8.3 Rendering cap is 2,048 ids, not 2,049
See §6. One token conservative; avoids boundary reasoning.

### 8.4 Pad input id is `<|bos|>`
Any id works because pad targets are masked; `<|bos|>` is in distribution.

### 8.5 Over-length is an error by default
`python sft.py validate` exits non-zero when a file contains an over-long
conversation, since a delivered `train.jsonl` must already have them dropped.
`--allow-over-length` downgrades it for exploratory runs.

### 8.6 No upstream file is modified
Our work is six new files. `data/` stays ignored by the upstream `.gitignore`,
so corpora and `provenance.json` live locally and are submitted as evidence
rather than committed (`docs/DELIVERABLES.md` prefers artifact storage to Git
for data).

### 8.7 Near-duplicate defaults are 4-word shingles at Jaccard 0.7
Chosen against a measured case: two conversations differing by two words out of
about forty score 0.763 / 0.711 / 0.658 at 3- / 4- / 5-word shingles. 5-word
shingles at 0.8 — the first configuration tried — missed it. Frasca can raise
the threshold if the real corpus produces false positives; the exact score is
reported for every flagged pair.

### 8.8 Fresh AdamW, no weight decay on 1-D parameters
the agreed budget definition specifies AdamW, so `train_sft.py` does not reuse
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
`python sft.py validate`. `--skip-over-length` records the skipped ids in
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

1. **Role-token rows — measured, question closed.** Ids 32760–32767 never
   appeared as inputs or targets in pretraining. Measured on
   `baselines/50b/final_l3_mix.pt` (SHA256 `957249a4…`):

   | | |
   |---|---|
   | row norm | **5.44**, the 99th percentile of ordinary rows (mean 3.20) |
   | all eight rows | within 0.007 of each other |
   | cosine with the mean hidden state | **+0.027**, against +0.0995 for ordinary tokens |
   | logit rank on ordinary text | **~32,400 of 32,768**, bottom ~1%, on all three probes |
   | gap to the mean ordinary logit | **10–12 nats**, consistently |

   So the rows are not decayed toward zero — they are large but nearly
   orthogonal to the hidden-state direction, which leaves the logit far down.
   The base model will effectively never emit `<|assistant_end|>`, which is why
   it runs to the length cap.

   **Decision: no re-initialization.** The rows are well-conditioned, not
   degenerate; SFT only has to move a 10–12 nat gap on a token that appears once
   per response. Re-initializing would be a disclosed deviation with its own risk
   and no measured benefit.

   One consequence to watch: both arms supervise `<|assistant_end|>` identically,
   but it is a larger *share* of the response-only arm's supervision, so that arm
   may learn to stop sooner. If response-only wins on IFEval partly because it
   terminates properly, that is a real mechanism — but it must be reported as
   such, not folded into "better instruction following". Track the fraction of
   generations ending in `stop_token`; `chat.py` already writes that histogram
   into its sidecar.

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
SFT tests. Checks 1–8 of the correctness checklist are covered.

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

---

## 11. Usage

Copy-paste commands for the pipeline specified above.

### 11.1 Set up and check

**On a CUDA box** (Linux x86_64, Python 3.12) — the documented stack, with
FlashAttention and Liger:

```bash
git clone git@github.com:FrascaHoryzont/FineTuneToken.git
cd FineTuneToken
bash scripts/install.sh
source .venv/bin/activate
python -m pip freeze > environment.txt
```

**On a Mac for development** — `scripts/install.sh` asserts Linux x86_64 and
will refuse, so install the CPU/MPS wheels instead:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-eval.txt
```

Verify before anything else. All three must pass:

```bash
python3 scripts/check_starter.py
python3 scripts/verify_artifacts.py --checkpoints none
python -m unittest discover -s tests -v        # 95 tests, about 40s on CPU
```

Get the base checkpoint (~1.4 GB; **ask Ariana before downloading**):

```bash
python3 scripts/download_checkpoints.py --checkpoint 50b
python3 scripts/verify_artifacts.py --checkpoints 50b
```

It must hash to
`957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898`
(`baselines/manifest.json`). `train_sft.py` checks this automatically for any
checkpoint inside `baselines/`, and `--expect-sha256` forces the check anywhere.

### 11.2 Build the corpus

```bash
python sft.py build-data          # writes data/{train,dev,test}.jsonl + provenance.json
```

Fetches `databricks/databricks-dolly-15k` at the pinned revision
`bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a` (CC BY-SA 3.0, human-written, so
there is no teacher model to disclose), drops conversations over the context
limit, removes exact and near-duplicates **before** splitting so no cluster can
straddle two splits, then writes a 90/5/5 split at seed 1337.

Current result: 15,011 rows → 37 over-length dropped → 327 duplicates removed →
**13,183 / 732 / 732**. `data/provenance.json` records the source, revision,
licence, what was dropped and the dedup thresholds; **submit it with the
report** — `data/` is not committed.

### 11.3 Validate a data file (Frasca)

Format and rules: `docs/SFT.md` §7. The validator reports; it never
rewrites a file.

```bash
python sft.py validate data/train.jsonl

## all three splits at once, which also checks they are disjoint
python sft.py validate data/train.jsonl data/dev.jsonl data/test.jsonl \
    --out runs/data_summary.json
```

Exit 0 clean, 1 problems found, 2 bad usage. It prints rendered- and
assistant-token statistics under the real chat template, the supervised
fraction, per-source counts, and the ids of anything over 2048 tokens.

**A delivered file must exit 0.** Over-long conversations have to be dropped by
the data step — `train_sft.py` refuses to train on them and nothing is ever
truncated silently.

Keep `runs/data_summary.json`: its numbers go straight into the report and
`templates/result.json`.

### 11.4 A 1M-token pilot on CUDA (Andreca)

A short labelled pilot before any budgeted run. Its wall time on a 4070 has not
been measured — `run_meta.json` records `wall_seconds`, and that measurement is
what the budget estimate should be built from. Do not quote a figure nobody has
observed.

```bash
python train_sft.py \
    --init-checkpoint baselines/50b/final_l3_mix.pt \
    --expect-sha256 957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898 \
    --train data/train.jsonl --dev data/dev.jsonl \
    --out-dir runs/pilot_response_1m \
    --loss-mode response \
    --max-sft-tokens 1000000 \
    --lr 1e-5 --micro-batch-size 8 --grad-accum 4 \
    --eval-every 25 --save-every 0 \
    --device auto --seed 1337
```

What to check before spending more:

- the plan line: updates, epochs, `tokens_processed`, `tokens_supervised`;
- the dev assistant-token loss falls;
- `|g|` (gradient norm) is not pinned at `--grad-clip`, which would mean the
  learning rate is too high;
- peak GPU memory in `run_meta.json` leaves headroom on a 24 GB 3090.

Then try a few learning rates on the **dev** split only — `docs/PROTOCOL.md`
reserves the test split for the final report:

```bash
for lr in 5e-6 1e-5 2e-5 5e-5; do
  python train_sft.py --init-checkpoint baselines/50b/final_l3_mix.pt \
      --train data/train.jsonl --dev data/dev.jsonl \
      --out-dir runs/pilot_lr$lr --loss-mode response \
      --max-sft-tokens 1000000 --lr $lr --eval-every 25 --device auto
done
```

Record every pilot in the ledger, including the ones that fail.
`AGENTS.md`: *"Preserve negative results and failed pilots."*

### 11.5 The controlled comparison (Daniele)

Two arms, one factor. **Everything except `--loss-mode` must be identical**,
seed included. Batching is derived from conversation lengths and the seed and
never from the loss mode, so both arms see the same batches and consume the same
`tokens_processed` by construction — `tests/test_sft_train.py` asserts this.

```bash
BASE=baselines/50b/final_l3_mix.pt
SHA=957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898
BUDGET=20000000        # agree the real number with Ariana first

for mode in response all; do
  python train_sft.py \
      --init-checkpoint $BASE --expect-sha256 $SHA \
      --train data/train.jsonl --dev data/dev.jsonl \
      --out-dir runs/sft_${mode}_s1337 \
      --loss-mode $mode \
      --max-sft-tokens $BUDGET \
      --lr 1e-5 --warmup-ratio 0.03 --schedule cosine \
      --micro-batch-size 8 --grad-accum 4 --grad-clip 1.0 \
      --eval-every 50 --save-every 500 \
      --device auto --seed 1337
done
```

Repeat with `--seed 1338` and `--seed 1339` if the budget allows;
`docs/PROTOCOL.md` calls a single seed a preliminary observation, not a result.
Use a fresh `--out-dir` per run — the trainer refuses to overwrite one.

Each run writes `metrics.jsonl`, `run_meta.json` and `sft_final.pt`. Keep all
three: `run_meta.json` carries the git commit, the base and data hashes, both
token counters, the environment and the final checkpoint hash.

### 11.6 Batch generation for the evaluators

Input: one JSON object per line, `{"id": ..., "messages": [...]}`, ending on a
`user` turn. Output: the same object plus `"response"` and `"generation"`, in
input order, with a `.meta.json` sidecar.

```bash
## the tuned model
python chat.py --checkpoint runs/sft_response_s1337/sft_final.pt \
    --prompts eval/ifeval_prompts.jsonl \
    --out runs/sft_response_s1337/ifeval_outputs.jsonl \
    --max-new-tokens 512 --batch-size 16 --device auto

## the unmodified base model, under byte-identical decoding
python chat.py --checkpoint baselines/50b/final_l3_mix.pt \
    --prompts eval/ifeval_prompts.jsonl \
    --out runs/base_50b/ifeval_outputs.jsonl \
    --max-new-tokens 512 --batch-size 16 --device auto
```

**Change no decoding flag between the two.** The sidecars' `decoding` blocks
must compare equal; that is `docs/TRACKS.md` §E's parity requirement, and a test
enforces it for the pipeline.

Expect the base model to run to the length cap on most prompts
(`stop_reason: "length"`) — it never learned `<|assistant_end|>`. That is a
result to report, not a bug to patch.

Interactive, for a quick look:

```bash
python chat.py --checkpoint runs/sft_response_s1337/sft_final.pt --interactive
python chat.py --checkpoint runs/sft_response_s1337/sft_final.pt --interactive \
    --system "Answer in one sentence."
```

**Speed.** `chat.py` recomputes the prefix each step, because
`inference.KVGenerator` requires CUDA plus the pinned FlashAttention build and
`model.py` is not ours to change (`docs/SFT.md` §8.13). Cost grows with the
square of sequence length, so raise `--batch-size` as far as memory allows.
Measure one small batch before launching a full IFEval sweep; if it is too slow,
tell Ariana rather than editing `model.py`.

### 11.7 Plots and evaluation

```bash
## one run
python sft.py plot runs/sft_response_s1337

## both arms overlaid, which is the figure for the report
python sft.py plot runs/sft_response_s1337 runs/sft_all_s1337 \
    --out runs/arms_s1337 --log-y
```

The x axis is `tokens_processed`, the quantity held equal between arms.

Retention — the four multiple-choice benchmarks, with no `--limit`:

```bash
python -m pip install -r requirements-eval.txt
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate.py \
    --checkpoint runs/sft_response_s1337/sft_final.pt \
    --data-dir baselines/validation --batch-size 8 \
    --out runs/sft_response_s1337/evaluation.json
```

Run it on `baselines/50b/final_l3_mix.pt` too: the base model is the control.
Report HellaSwag `acc_norm`, PIQA `acc`, ARC-Easy `acc`, ARC-Challenge
`acc_norm`.

Frozen validation CE, for English retention:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate_loss.py \
    --checkpoint runs/sft_response_s1337/sft_final.pt \
    --data-dir baselines/validation --batch-size 20 \
    --out runs/sft_response_s1337/validation.json
```

> **Ignore the `training_tokens` field in that report for an SFT checkpoint.**
> It is computed as `step × schedule.tokens_per_step`, which is meaningless for
> variable-length padded batches, so our checkpoints store `tokens_per_step = 0`
> deliberately. The real counters are `tokens_processed` and
> `tokens_supervised` in `run_meta.json`. `docs/SETUP.md` §7 says the same.

### 11.8 Every flag and its default

### `train_sft.py`

| Flag | Default | Meaning |
|---|---|---|
| `--init-checkpoint` | *required* | Pretrained checkpoint; **weights only** are loaded |
| `--expect-sha256` | — | Fail unless the base checkpoint hashes to this |
| `--train` | *required* | Training JSONL |
| `--dev` | — | Dev JSONL for held-out assistant-token loss |
| `--tokenizer-dir` | `baselines/validation` | Directory holding the frozen `tokenizer.json` |
| `--skip-over-length` | off | Skip over-long conversations instead of failing |
| `--loss-mode` | `response` | `response` or `all` — **the experiment's one factor** |
| `--lr` | `1e-05` | Peak learning rate |
| `--weight-decay` | `0.0` | Matrices and embeddings only; never norms or sinks |
| `--beta1` / `--beta2` | `0.9` / `0.95` | AdamW betas |
| `--eps` | `1e-08` | AdamW epsilon |
| `--warmup-ratio` | `0.03` | Fraction of updates spent warming up |
| `--schedule` | `cosine` | `cosine` or `linear` decay |
| `--min-lr-ratio` | `0.0` | Final LR as a fraction of the peak |
| `--grad-clip` | `1.0` | 0 disables clipping |
| `--micro-batch-size` | `8` | Conversations per microbatch |
| `--grad-accum` | `4` | Microbatches per optimizer update |
| `--max-sft-tokens` | — | Stop at this many non-padding input tokens |
| `--epochs` | — | Stop after this many passes; repeats count as tokens |
| `--chunk-size` | `2048` | Supervised rows projected to logits at a time |
| `--out-dir` | *required* | Fresh directory per run |
| `--overwrite` | off | Reuse an existing output directory |
| `--device` | `auto` | `auto` picks cuda > mps > cpu |
| `--dtype` | `auto` | BF16 on CUDA, FP32 on CPU and MPS |
| `--seed` | `1337` | |
| `--log-every` | `10` | Updates between log lines |
| `--eval-every` | `50` | Updates between dev evaluations; 0 disables |
| `--save-every` | `0` | Updates between checkpoints; 0 saves only at the end |

At least one of `--max-sft-tokens` and `--epochs` is required.

### `chat.py`

| Flag | Default | Meaning |
|---|---|---|
| `--checkpoint` | *required* | Base or SFT checkpoint |
| `--tokenizer-dir` | `baselines/validation` | Frozen tokenizer directory |
| `--interactive` | off | Manual chat loop (mutually exclusive with `--prompts`) |
| `--prompts` | — | JSONL of `{id, messages}` to answer in batch |
| `--out` | — | Output JSONL; required with `--prompts` |
| `--system` | — | System message for interactive mode |
| `--max-new-tokens` | `512` | |
| `--temperature` | `0.0` | 0 is greedy — **the default for every comparison** |
| `--top-k` | `0` | 0 disables top-k |
| `--top-p` | `1.0` | 1 disables nucleus filtering |
| `--batch-size` | `8` | Prompts generated together |
| `--device` | `auto` | cuda > mps > cpu |
| `--dtype` | `auto` | BF16 on CUDA, FP32 on CPU and MPS |
| `--seed` | `1337` | |

### `python sft.py validate`

| Flag | Default | Meaning |
|---|---|---|
| `files` | *required* | One or more JSONL files; several are checked for mutual overlap |
| `--tokenizer-dir` | `baselines/validation` | Frozen tokenizer directory |
| `--max-seq-len` | `2048` | Context limit for the rendering |
| `--allow-over-length` | off | Downgrade over-length from failure to warning |
| `--near-dup` / `--no-near-dup` | on | Near-duplicate check |
| `--near-dup-threshold` | `0.7` | Exact Jaccard that counts as a near-duplicate |
| `--shingle-size` | `4` | Words per shingle |
| `--max-report` | `20` | Ids listed per category on stdout |
| `--out` | — | Machine-readable summary |

### `python sft.py plot`

| Flag | Default | Meaning |
|---|---|---|
| `runs` | *required* | One or more run directories; several are overlaid |
| `--out` | `<first run>/losses` | Output path without suffix; `.png` and `.svg` are written |
| `--title` | — | Overrides the generated title |
| `--mark-epochs` / `--no-mark-epochs` | on | Faint line at each epoch boundary |
| `--log-y` | off | Logarithmic loss axis |

### 11.9 Things that will bite

- **Never run `bash scripts/train.sh`.** It is the pretraining launcher and it
  prepares the 6 GB corpus automatically when `DATA_DIR` has no metadata. Track E
  does not need that corpus.
- **Never use `train.py --resume` on a base or SFT checkpoint.** `docs/SETUP.md`
  §6 forbids it, and it would reject ours anyway: SFT saves AdamW state, which
  fails the launcher's `muon_version` check.
- **Do not edit `model.py`, `train.py`, the tokenizer, or anything in
  `baselines/`.** `scripts/verify_artifacts.py` checks the frozen references and
  the whole comparison depends on them.
- **Keep the splits apart.** Decisions on dev, the test split untouched until the
  final report. Until the instructor supplies a held-out set, label results as
  development-set results.
- **Both token counters, always.** `tokens_processed` (non-padding input) and
  `tokens_supervised` (loss-mask targets) are different numbers and
  `docs/PROTOCOL.md` requires them reported separately. The inherited
  **49,999,872,000** pretraining tokens are reported separately again, and never
  pooled with SFT tokens.
- **The arms differ by `--loss-mode` and nothing else.** Any other difference
  makes the comparison a different experiment.
- **No invented numbers.** If a run did not finish, say so. `AGENTS.md`: *"Never
  invent benchmark scores, GPU timings, paper claims, or completed runs."*
- **No secrets in the repo.** Hugging Face, Modal, Vast.ai and GitHub tokens live
  in the shell environment or an untracked `.env`.
