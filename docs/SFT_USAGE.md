# SFT pipeline usage

Copy-paste commands for the Track E instruction-tuning pipeline. Specification:
`docs/SFT_SPEC.md`. Task definition: `docs/SFT_TASK_BRIEF.md`. The assignment's
rules in `AGENTS.md`, `docs/PROTOCOL.md` and `docs/TRACKS.md` §E override both.

| Who | Section |
|---|---|
| Frasca — data | [2](#2-validate-a-data-file-frasca) |
| Andreca — GPU pilots and IFEval | [3](#3-a-1m-token-pilot-on-cuda-andreca), [5](#5-batch-generation-for-the-evaluators) |
| Daniele — Modal / Vast final runs | [4](#4-the-controlled-comparison-daniele), [6](#6-plots-and-evaluation) |
| Anyone | [1](#1-set-up-and-check), [7](#7-every-flag-and-its-default), [8](#8-things-that-will-bite) |

---

## 1. Set up and check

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

## 2. Validate a data file (Frasca)

Format and rules: `docs/SFT_SPEC.md` §7. The validator reports; it never
rewrites a file.

```bash
python scripts/validate_sft_data.py data/train.jsonl

# all three splits at once, which also checks they are disjoint
python scripts/validate_sft_data.py data/train.jsonl data/dev.jsonl data/test.jsonl \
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

## 3. A 1M-token pilot on CUDA (Andreca)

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

## 4. The controlled comparison (Daniele)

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

## 5. Batch generation for the evaluators

Input: one JSON object per line, `{"id": ..., "messages": [...]}`, ending on a
`user` turn. Output: the same object plus `"response"` and `"generation"`, in
input order, with a `.meta.json` sidecar.

```bash
# the tuned model
python chat.py --checkpoint runs/sft_response_s1337/sft_final.pt \
    --prompts eval/ifeval_prompts.jsonl \
    --out runs/sft_response_s1337/ifeval_outputs.jsonl \
    --max-new-tokens 512 --batch-size 16 --device auto

# the unmodified base model, under byte-identical decoding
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
`model.py` is not ours to change (`docs/SFT_SPEC.md` §8.13). Cost grows with the
square of sequence length, so raise `--batch-size` as far as memory allows.
Measure one small batch before launching a full IFEval sweep; if it is too slow,
tell Ariana rather than editing `model.py`.

## 6. Plots and evaluation

```bash
# one run
python plot_sft_curves.py runs/sft_response_s1337

# both arms overlaid, which is the figure for the report
python plot_sft_curves.py runs/sft_response_s1337 runs/sft_all_s1337 \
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

## 7. Every flag and its default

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

### `scripts/validate_sft_data.py`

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

### `plot_sft_curves.py`

| Flag | Default | Meaning |
|---|---|---|
| `runs` | *required* | One or more run directories; several are overlaid |
| `--out` | `<first run>/losses` | Output path without suffix; `.png` and `.svg` are written |
| `--title` | — | Overrides the generated title |
| `--mark-epochs` / `--no-mark-epochs` | on | Faint line at each epoch boundary |
| `--log-y` | off | Logarithmic loss axis |

## 8. Things that will bite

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
