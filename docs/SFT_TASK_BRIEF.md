# Task brief: SFT pipeline (owner: Ariana)

MiniPLE Challenge, Track E (instruction tuning). This file is the full brief for Claude Code. Read it end to end before doing anything.

---

## 0. How to work

- Work **step by step**, in the order of section 5. After each step: run the tests, show me a short summary, and **wait for my OK** before the next step.
- Ask before any large download (> 500 MB) and before installing anything outside the project's virtual environment.
- Work on a git branch `feature/sft-pipeline`. Commit after each finished step with a clear message. **Do not push** unless I ask.
- Never commit secrets (Modal, Vast, Hugging Face, GitHub tokens). Never put them in code or config files.
- If something in the repo contradicts this brief, the repo's `AGENTS.md`, `docs/TRACKS.md` and `docs/PROTOCOL.md` win. Tell me about the conflict.
- If a decision is not specified here, choose the simplest correct option, write it down in `docs/SFT_SPEC.md`, and tell me.

## 1. Project context

- Assignment repo: https://github.com/spindro/miniple-challenge (read `README.md`, `AGENTS.md`, `docs/TRACKS.md` Track E, `docs/PROTOCOL.md`, `docs/DELIVERABLES.md`).
- Track E: supervised fine-tuning (SFT) of the supplied 50B-token base model `baselines/50b/final_l3_mix.pt` (146.5M parameters, 18 layers, width 640, context 2048, vocabulary 32,768, frozen tokenizer) into an instruction follower. We must show instruction-following gains AND retention of base skills, compared with the unmodified base model under identical prompting and decoding.
- Team hypothesis: at an equal SFT token budget, **response-only** loss masking (only assistant tokens supervised) beats **all-token** supervision on IFEval and forgets less on HellaSwag / PIQA / ARC-Easy / ARC-Challenge. So the pipeline must support both modes behind one flag.
- The supplied `train.py` is for pretraining only. SFT support is ours to write.

### Team and hand-offs

| Person | Role | What they need from me |
| --- | --- | --- |
| Ariana (me) | SFT pipeline (this brief) | n/a |
| Frasca | Data: produces `train.jsonl`, `dev.jsonl`, `test.jsonl` in the format of section 3.1 | The data format spec and a validator script |
| Andreca | GPU pilots on an RTX 4070 + IFEval evaluator | A training script and `chat.py` that run on CUDA with one command |
| Daniele | Modal / Vast infrastructure, final runs | A CLI with every setting as a flag, deterministic outputs, and a metadata file per run |

## 2. Hard constraints

- **My machine: MacBook Pro, Apple Silicon, 8 GB RAM.** Never run real training locally. Locally: write code, run CPU unit tests, and use a **tiny randomly initialized model** (built from `model.py` with small dimensions) for smoke tests. Loading the real 50B checkpoint locally is allowed only for a single short generation check, and only when I ask.
- Code must be **device-agnostic**: `--device auto` picks cuda > mps > cpu. bf16 autocast on CUDA; fp32 on CPU and MPS.
- **Keep the frozen tokenizer.** No new vocabulary entries, no resized embeddings.
- **Reuse** `model.py`, `tokenizer_utils.py` and the repo's checkpoint-loading code. Do not modify the model architecture or the pretraining scripts; add new files instead.
- **No packing** of several conversations into one sequence (it would let conversations attend to each other). Pad instead, with length-bucketed batches.
- Seed **1337** by default; everything that uses randomness takes `--seed`.
- No evaluation data (IFEval, the four benchmarks, `val_l2`, our prompt set) may ever be read by the training code.

## 3. Specifications

### 3.1 Data format (agree this with Frasca)

One conversation per line, JSONL:

```json
{"id": "oasst2-000123", "source": "oasst2", "messages": [
  {"role": "system", "content": "..."},
  {"role": "user", "content": "..."},
  {"role": "assistant", "content": "..."}
]}
```

- `role` is one of `system` (optional, only first), `user`, `assistant`. Turns alternate user/assistant; the last turn is assistant.
- Write `scripts/validate_sft_data.py` that checks a file against these rules, reports token-length statistics under our template, and counts conversations that exceed 2048 tokens (those must be dropped by the data step, not truncated silently).

### 3.2 Chat template

1. First inspect the tokenizer: vocabulary size, BOS / EOS / PAD ids, and whether any **unused special tokens** exist that we could use for roles. Report this to me before choosing.
2. If unused special tokens exist, use them for role markers. Otherwise use **plain-text role markers** that tokenize cleanly, for example `<|user|>\n`, `<|assistant|>\n` encoded as normal text, and use the existing **EOS token as end-of-turn**.
3. Document the exact template in `docs/SFT_SPEC.md`, with one fully rendered example and its token ids.
4. Rendering rules:
   - Sequence starts with BOS (if the base model was trained with BOS).
   - Each turn = role marker + content + end-of-turn token.
   - At generation time the prompt ends with the assistant role marker; generation stops at end-of-turn.
   - The template must be identical in training, `chat.py`, and every evaluation, for both base and SFT models.

### 3.3 Tokenization, masks, labels

- Tokenize **turn by turn** (not the whole rendered string at once) so token boundaries between turns are exact. Assert that the concatenation equals tokenizing pieces in order, and that decode(encode(text)) round-trips.
- For each token keep a role label (system / user / assistant / marker).
- `loss_mask` modes, selected by `--loss-mode`:
  - `response`: 1 on assistant **content tokens and their end-of-turn token**; 0 on BOS, role markers, system and user tokens. Every assistant turn in a multi-turn conversation is supervised.
  - `all`: 1 on every real (non-pad) token except the first position (nothing predicts BOS).
- `attention_mask` / padding mask: 0 on pad positions; pad positions never contribute to loss.
- Labels: standard next-token shift. Position *t* predicts token *t+1*; the mask is applied to the target token. Use `-100` (or an explicit mask) so masked targets are ignored.
- Loss = sum of per-token CE over supervised targets / number of supervised targets in the batch (token-level mean, not per-sequence mean). Document this choice.

### 3.4 Training script `train_sft.py`

- Loads base weights from `--init-checkpoint`, verifies its SHA256 against the repo's manifest, and logs the hash.
- **Fresh optimizer and schedule**: AdamW, configurable `--lr`, `--weight-decay`, `--betas`, `--warmup-ratio`, cosine or linear decay to `--min-lr-ratio`, gradient clipping `--grad-clip` (default 1.0), gradient accumulation `--grad-accum`, `--micro-batch-size`.
- Budget by **tokens**: `--max-sft-tokens` (stop when reached) and optionally `--epochs`. Never silently loop over data: log every epoch boundary; repeats count as tokens.
- Count and log separately:
  - `tokens_processed`: all non-pad tokens forwarded (this is the SFT token budget we report);
  - `tokens_supervised`: targets with loss mask 1.
- Every `--eval-every` steps: **dev assistant-token loss**, always computed with the `response` mask regardless of `--loss-mode`, so both conditions are compared on the same metric.
- Every `--save-every` steps and at the end: checkpoint in the same format the repo's loader expects, plus `run_meta.json` containing: all CLI args, git commit, base checkpoint SHA256, data file SHA256s, tokens processed / supervised, steps, wall time, device name, PyTorch and CUDA versions, precision, peak GPU memory, final dev loss.
- Logs: `metrics.jsonl` with one line per log step (step, tokens_processed, train loss, lr, grad norm) and per eval (dev loss). Plus a small `plot_sft_curves.py` that draws train/dev curves against tokens.
- Output folder `--out-dir runs/<name>`; refuse to overwrite an existing run unless `--overwrite`.

### 3.5 Inference script `chat.py`

- Loads a checkpoint (base or SFT) and uses the exact template of 3.2.
- Fixed default decoding: **greedy**, `--max-new-tokens 512`, stop at end-of-turn, also stop at 2048 total tokens.
- Modes:
  - interactive (`--interactive`) for manual checks;
  - batch: `--prompts prompts.jsonl --out outputs.jsonl`, where each input line is `{"id": ..., "messages": [...]}` and each output line adds `"response"` and generation metadata. Andreca's IFEval evaluator and our prompt-set scoring both use this mode.
- Log model hash and decoding settings into the output file header or a sidecar JSON.

## 4. Tests (`tests/test_sft_*.py`, must run on CPU in under a minute)

1. **Mask and shift test** on a hand-written 2-turn conversation: user tokens and markers get no loss; each supervised label equals the next input token; end-of-turn tokens are supervised in `response` mode.
2. **Mode test:** `all` mode supervises every non-pad target; `response` mode is a strict subset of it.
3. **Padding test:** a batch with different lengths; pad positions have mask 0 and do not change the loss.
4. **Loss equivalence:** our masked loss equals a hand-computed full-softmax cross-entropy over the same targets (use a tiny vocabulary and tiny model, compare to 1e-6).
5. **Template round trip:** render → tokenize → decode gives back the rendered text; turn-by-turn tokenization equals the documented ids.
6. **Multi-turn:** all assistant turns supervised, none of the user turns.
7. **Too-long input:** conversations over 2048 tokens raise a clear error (no silent truncation).
8. **Smoke test:** a tiny random model trained for ~50 steps on 2 conversations overfits (loss drops clearly) on CPU, and `chat.py` runs on it end to end.

All tests must pass before any GPU run by Andreca. Add a one-line command to run them to `docs/SFT_SPEC.md`.

## 5. Step-by-step plan

Stop and report to me after each step.

1. **Read and inspect.** Read the docs listed in section 1. Explain how `model.py`, `tokenizer_utils.py` and checkpoint loading work. Inspect the tokenizer (3.2 step 1). Propose the template. *No code yet.*
2. **Spec.** Write `docs/SFT_SPEC.md`: template, rendered example with token ids, mask rules, loss normalization, data format, decisions made. Write `scripts/validate_sft_data.py` plus a 5-conversation sample file `data/sample_sft.jsonl` (hand-written, no real dataset) for tests.
3. **Template + tokenization + masks.** Implement them in a small module (e.g. `sft/` package: `template.py`, `collate.py`). Write tests 1–7. All pass.
4. **Training script.** Implement `train_sft.py` per 3.4. Write test 8 with a tiny model. Run it locally on CPU only.
5. **Inference.** Implement `chat.py` per 3.5, both modes, tested on the tiny model.
6. **Hand-off docs.** Add `docs/SFT_USAGE.md` with copy-paste commands for: running the tests, a 1M-token pilot on CUDA (for Andreca), a full run (for Daniele), batch generation (for the evaluators). List every flag with its default.
7. **Proposal draft.** Fill `templates/PROPOSAL.md` into `docs/PROPOSAL_DRAFT.md` using our plan: hypothesis (response-only vs all-token at equal SFT tokens), what changes vs what stays fixed, metrics (held-out assistant-token loss, IFEval prompt- and instruction-level accuracy, preregistered prompt set, the four benchmarks, validation CE), success criterion (IFEval gap larger than seed spread over seeds 1337/1338/1339, mean benchmark drop within 2 points of base), rejection criterion (gap within run-to-run variability, or response-only worse), compute plan (4070 pilots, Modal A10G dry run, RTX 3090 final). Mark anything uncertain as an open question.

## 6. Definition of done

- [ ] `docs/SFT_SPEC.md` documents tokenizer, template, masks, loss normalization, data format.
- [ ] All tests in section 4 pass on CPU with one command.
- [ ] `train_sft.py` supports `--loss-mode response|all`, token budgets, dev assistant-token loss, checkpoints and `run_meta.json`.
- [ ] `chat.py` works interactively and in batch mode with the same template.
- [ ] `docs/SFT_USAGE.md` lets Andreca and Daniele run everything without asking me.
- [ ] `docs/PROPOSAL_DRAFT.md` is ready for the team to review.
- [ ] Branch `feature/sft-pipeline` has clean commits; no secrets, no data files over a few KB, no checkpoints committed.

## 7. Do not

- Do not train on the real model locally.
- Do not change the tokenizer, `model.py`, `train.py` or the evaluation harness.
- Do not pack conversations or truncate them silently.
- Do not read IFEval, benchmark, validation or prompt-set data from training code.
- Do not push, open PRs, or download large files without asking me.
