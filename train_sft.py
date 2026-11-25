"""Supervised fine-tuning for MiniPLE Track E.

Loads pretrained **weights** from a checkpoint into a deliberately new training
stage with a fresh AdamW optimizer and schedule, as `docs/TRACKS.md` §E and
`docs/PROTOCOL.md` require. It does not touch `train.py`, which remains the
pretraining implementation, and it cannot be resumed by it: the saved optimizer
state is AdamW, so `train.py --resume` refuses the file by its own
`muon_version` check.

    python train_sft.py --init-checkpoint baselines/50b/final_l3_mix.pt \
        --train data/train.jsonl --dev data/dev.jsonl \
        --out-dir runs/sft_response_1m --loss-mode response --max-sft-tokens 1000000

See `docs/SFT_SPEC.md` for the template, masks and loss normalization, and
`docs/SFT_USAGE.md` for ready-made commands.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import MiniPLE, MiniPLEConfig
from sft.collate import (
    Example,
    bucket_indices,
    build_example,
    collate,
    masked_loss_sum,
    supervised_total,
)
from sft.template import MAX_SEQ_LEN, ConversationTooLongError, load_tokenizer
from train import autocast_context, choose_device, log_metrics, sha256_file

REPO_ROOT = Path(__file__).resolve().parent
CHECKPOINT_MANIFEST = REPO_ROOT / "baselines" / "manifest.json"


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #


class ConversationSet:
    """Validated conversations with lengths measured once, examples built lazily.

    Rendered token ids are not retained. A real SFT corpus held as Python tuples
    would cost gigabytes; re-rendering a microbatch costs microseconds, and
    keeps memory proportional to the raw file.
    """

    def __init__(self, path: Path, tokenizer, *, max_seq_len: int,
                 skip_over_length: bool = False):
        self.path = path
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.records: list[dict[str, Any]] = []
        self.rendered_lengths: list[int] = []
        self.assistant_counts: list[int] = []
        self.keys: list[str] = []
        self.skipped_over_length: list[str] = []

        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            record = json.loads(line)
            conversation_id = record.get("id") or f"{path.name}:{line_number}"
            try:
                rendered = build_example(
                    record["messages"], tokenizer, loss_mode="response",
                    conversation_id=conversation_id, max_seq_len=max_seq_len,
                ).rendered
            except ConversationTooLongError as error:
                if skip_over_length:
                    self.skipped_over_length.append(conversation_id)
                    continue
                raise SystemExit(
                    f"{path}:{line_number} (id={conversation_id}): {error}\n"
                    "Run scripts/validate_sft_data.py on this file; the data step must "
                    "drop over-long conversations, and nothing is truncated here."
                ) from error
            except Exception as error:
                raise SystemExit(
                    f"{path}:{line_number} (id={conversation_id}): {error}\n"
                    "Run scripts/validate_sft_data.py on this file; the data step must "
                    "drop over-long and invalid conversations, and nothing is truncated here."
                ) from error
            self.records.append(record)
            self.rendered_lengths.append(len(rendered))
            self.assistant_counts.append(rendered.assistant_token_count)
            self.keys.append(str(conversation_id))

        if not self.records:
            raise SystemExit(f"{path} contains no usable conversations")

    def __len__(self) -> int:
        return len(self.records)

    def input_tokens(self, index: int) -> int:
        """Non-padding input positions: one fewer than the rendering."""
        return self.rendered_lengths[index] - 1

    def supervised_tokens(self, index: int, loss_mode: str) -> int:
        if loss_mode == "response":
            return self.assistant_counts[index]
        return self.input_tokens(index)

    def input_lengths(self) -> list[int]:
        return [length - 1 for length in self.rendered_lengths]

    def example(self, index: int, loss_mode: str) -> Example:
        record = self.records[index]
        return build_example(
            record["messages"], self.tokenizer, loss_mode=loss_mode,
            conversation_id=self.keys[index], source=record.get("source"),
            max_seq_len=self.max_seq_len,
        )

    def sha256(self) -> str:
        return sha256_file(self.path)


# --------------------------------------------------------------------------- #
# Update plan
# --------------------------------------------------------------------------- #


class Plan:
    """The exact sequence of optimizer updates, computed before training.

    Lengths and loss masks are known up front, so the token budget resolves to
    an exact update count. That makes the learning-rate schedule exact rather
    than estimated, and lets each microbatch divide by the update's total
    supervised count (see `sft.collate.supervised_total`).
    """

    def __init__(self, dataset: ConversationSet, *, micro_batch_size: int, grad_accum: int,
                 loss_mode: str, seed: int, max_tokens: int | None, epochs: int | None):
        if max_tokens is None and epochs is None:
            raise SystemExit("Give --max-sft-tokens, --epochs, or both: a run needs a budget.")

        self.updates: list[list[list[int]]] = []
        self.update_tokens: list[int] = []
        self.update_supervised: list[int] = []
        self.epoch_boundaries: list[tuple[int, int]] = []  # (update index, epoch finished)

        epoch_tokens = sum(dataset.input_tokens(i) for i in range(len(dataset)))
        if epochs is not None:
            epoch_cap = epochs
        else:
            # Exact bound, so a token budget can never loop forever.
            epoch_cap = math.ceil(max_tokens / max(1, epoch_tokens)) + 1

        tokens = 0
        pending: list[list[int]] = []
        for epoch in range(epoch_cap):
            batches = bucket_indices(dataset.input_lengths(), dataset.keys,
                                     micro_batch_size, seed=seed + epoch)
            for batch in batches:
                pending.append(batch)
                if len(pending) < grad_accum:
                    continue
                self._commit(pending, dataset, loss_mode)
                tokens += self.update_tokens[-1]
                pending = []
                if max_tokens is not None and tokens >= max_tokens:
                    self._mark_epoch(epoch)
                    self._finish(tokens, epoch_tokens, epoch + 1)
                    return
            self._mark_epoch(epoch)
        # The trailing partial update is dropped so every update has the same
        # accumulation count; its tokens are never counted as consumed.
        self._finish(tokens, epoch_tokens, epoch_cap)

    def _mark_epoch(self, epoch: int) -> None:
        """Record the last update that completed at or before this epoch's end.

        An update can straddle an epoch boundary when the batch count is not a
        multiple of --grad-accum, so the boundary is reported at the nearest
        completed update rather than invented between two.
        """
        if self.updates:
            self.epoch_boundaries.append((len(self.updates) - 1, epoch))

    def _commit(self, pending: list[list[int]], dataset: ConversationSet, loss_mode: str) -> None:
        self.updates.append([list(batch) for batch in pending])
        self.update_tokens.append(
            sum(dataset.input_tokens(i) for batch in pending for i in batch))
        self.update_supervised.append(
            sum(dataset.supervised_tokens(i, loss_mode) for batch in pending for i in batch))

    def _finish(self, tokens: int, epoch_tokens: int, epochs_touched: int) -> None:
        self.total_tokens = tokens
        self.total_supervised = sum(self.update_supervised)
        self.epoch_tokens = epoch_tokens
        self.epochs_touched = epochs_touched
        if not self.updates:
            raise SystemExit(
                "The budget does not cover one optimizer update "
                "(--micro-batch-size x --grad-accum conversations). Lower them or raise the budget."
            )

    def __len__(self) -> int:
        return len(self.updates)


def learning_rate(step: int, total_steps: int, *, peak: float, warmup_ratio: float,
                  schedule: str, min_ratio: float) -> float:
    """Linear warmup, then cosine or linear decay to `min_ratio * peak`."""
    warmup_steps = max(1, int(round(warmup_ratio * total_steps)))
    if step < warmup_steps:
        return peak * (step + 1) / warmup_steps
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, (step - warmup_steps) / decay_steps)
    if schedule == "cosine":
        factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    else:
        factor = 1.0 - progress
    return peak * (min_ratio + (1.0 - min_ratio) * factor)


# --------------------------------------------------------------------------- #
# Model, optimizer, checkpoints
# --------------------------------------------------------------------------- #


def choose_dtype(spec: str, device: torch.device) -> torch.dtype:
    """BF16 autocast on CUDA, FP32 on CPU and MPS.

    Deliberately not `train.choose_dtype`, which selects FP16 on MPS:
    `docs/SFT_TASK_BRIEF.md` §2 fixes FP32 for CPU and MPS, and FP16 without a
    GradScaler would be unsafe for a correctness check anyway.
    """
    if spec == "bf16":
        return torch.bfloat16
    if spec == "fp32":
        return torch.float32
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32


def verify_init_checkpoint(path: Path, expect_sha256: str | None) -> dict[str, Any]:
    """Hash the base checkpoint and check it against the manifest when listed."""
    digest = sha256_file(path)
    record: dict[str, Any] = {
        "path": str(path), "sha256": digest, "bytes": path.stat().st_size,
        "manifest_entry": None, "manifest_verified": False,
    }
    if CHECKPOINT_MANIFEST.is_file():
        manifest = json.loads(CHECKPOINT_MANIFEST.read_text())
        for name, entry in manifest.items():
            if Path(path).resolve() == (CHECKPOINT_MANIFEST.parent / name).resolve():
                record["manifest_entry"] = name
                if entry["sha256"] != digest:
                    raise SystemExit(
                        f"{path} does not match baselines/manifest.json for {name}:\n"
                        f"  expected {entry['sha256']}\n  actual   {digest}\n"
                        "Re-download it with scripts/download_checkpoints.py; do not "
                        "edit the manifest."
                    )
                record["manifest_verified"] = True
    if expect_sha256 and expect_sha256 != digest:
        raise SystemExit(f"--expect-sha256 {expect_sha256} != actual {digest} for {path}")
    return record


def load_base_model(path: Path, device: torch.device) -> tuple[MiniPLE, dict[str, Any]]:
    """Load pretrained weights only, into a fresh stage.

    Uses `model_config` and `model` and nothing else: no optimizer state, no
    data-loader position, no schedule. `train.py --resume` is the wrong tool for
    this and `docs/SETUP.md` §6 says so explicitly.
    """
    state = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("model_config", "model"):
        if key not in state:
            raise SystemExit(f"{path} has no {key!r}; it is not a MiniPLE checkpoint")
    cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
    cfg.attn_backend = "auto"
    cfg.loss_backend = "chunked"  # unused: sft.collate computes its own loss
    cfg.gradient_checkpointing = False
    model = MiniPLE(cfg)
    model.load_state_dict(state["model"], strict=True)
    lineage = {
        "base_step": int(state.get("step", -1)) + 1,
        "base_schedule_tokens_per_step": int(
            state.get("schedule", {}).get("tokens_per_step", 0) or 0),
    }
    lineage["inherited_training_tokens"] = (
        lineage["base_step"] * lineage["base_schedule_tokens_per_step"]
    )
    del state
    return model.to(device), lineage


def make_optimizer(model: MiniPLE, args: argparse.Namespace) -> torch.optim.AdamW:
    """Fresh AdamW. Weight decay on matrices and embeddings only.

    1-D parameters (RMSNorm weights, the per-head sink logits) are excluded, the
    usual convention; decaying a norm gain changes the function for no
    regularization benefit.
    """
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(args.beta1, args.beta2), eps=args.eps,
    )


def save_checkpoint(path: Path, model: MiniPLE, optimizer, *, step: int,
                    args: argparse.Namespace, sft_block: dict[str, Any]) -> None:
    """Write a checkpoint the repo's own loaders can read.

    `scripts/evaluate_loss.py` reads `schedule["tokens_per_step"]` and reports
    `step x tokens_per_step` as `training_tokens`. That product is meaningless
    for variable-length padded SFT batches, so it is set to 0: an obviously
    non-physical value is safer than a plausible wrong one. The authoritative
    counters are `sft.tokens_processed` / `sft.tokens_supervised` here and in
    `run_meta.json`. `docs/SETUP.md` §7 gives the same instruction.
    """
    payload = {
        "model": model.state_dict(),
        # AdamW state, so train.py --resume refuses this file (it requires
        # muon_version == 1). SFT checkpoints are not pretraining resumptions.
        "optimizer": optimizer.state_dict(),
        "step": step,
        "model_config": asdict(model.cfg),
        "schedule": {
            "stage": "sft",
            "tokens_per_step": 0,
            "tokens_per_step_is_not_meaningful": True,
            "note": "Variable-length padded batches; use sft.tokens_processed instead.",
        },
        "sft": sft_block,
        "args": {key: (str(value) if isinstance(value, Path) else value)
                 for key, value in vars(args).items()},
        "torch_rng": torch.get_rng_state(),
        "numpy_rng": np.random.get_state(),
        "python_rng": random.getstate(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #


@torch.no_grad()
def dev_loss(model: MiniPLE, dataset: ConversationSet, *, micro_batch_size: int,
             device: torch.device, dtype: torch.dtype, pad_id: int,
             chunk_size: int) -> tuple[float, int]:
    """Held-out assistant-token loss.

    Always the `response` mask, whatever `--loss-mode` training uses, so the
    response-only and all-token arms are compared on the same quantity.
    """
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    try:
        for indices in bucket_indices(dataset.input_lengths(), dataset.keys,
                                      micro_batch_size):
            batch = collate([dataset.example(i, "response") for i in indices],
                            pad_id=pad_id, device=device)
            with autocast_context(device, dtype):
                chunk_sum, chunk_count = masked_loss_sum(model, batch, chunk_size=chunk_size)
            total += float(chunk_sum)
            count += chunk_count
    finally:
        model.train(was_training)
    if count == 0:
        raise SystemExit("The dev set has no supervised assistant tokens")
    return total / count, count


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    group = parser.add_argument_group("data and lineage")
    group.add_argument("--init-checkpoint", type=Path, required=True,
                       help="Pretrained checkpoint; weights only are loaded")
    group.add_argument("--expect-sha256", default=None,
                       help="Fail unless the base checkpoint hashes to this")
    group.add_argument("--train", type=Path, required=True, help="Training JSONL")
    group.add_argument("--dev", type=Path, default=None,
                       help="Dev JSONL for held-out assistant-token loss")
    group.add_argument("--tokenizer-dir", type=Path, default=None,
                       help="Directory holding the frozen tokenizer.json "
                            "(default: baselines/validation)")
    group.add_argument("--skip-over-length", action="store_true",
                       help="Skip conversations longer than the context instead of failing")

    group = parser.add_argument_group("objective")
    group.add_argument("--loss-mode", choices=["response", "all"], default="response",
                       help="Supervise assistant tokens only, or every token (default: response)")

    group = parser.add_argument_group("optimizer and schedule")
    group.add_argument("--lr", type=float, default=1e-5, help="Peak learning rate")
    group.add_argument("--weight-decay", type=float, default=0.0,
                       help="Applied to matrices and embeddings only")
    group.add_argument("--beta1", type=float, default=0.9)
    group.add_argument("--beta2", type=float, default=0.95)
    group.add_argument("--eps", type=float, default=1e-8)
    group.add_argument("--warmup-ratio", type=float, default=0.03,
                       help="Fraction of updates spent warming up")
    group.add_argument("--schedule", choices=["cosine", "linear"], default="cosine")
    group.add_argument("--min-lr-ratio", type=float, default=0.0,
                       help="Final learning rate as a fraction of the peak")
    group.add_argument("--grad-clip", type=float, default=1.0, help="0 disables clipping")

    group = parser.add_argument_group("batching and budget")
    group.add_argument("--micro-batch-size", type=int, default=8)
    group.add_argument("--grad-accum", type=int, default=4)
    group.add_argument("--max-sft-tokens", type=int, default=None,
                       help="Stop once this many non-padding input tokens are consumed")
    group.add_argument("--epochs", type=int, default=None,
                       help="Stop after this many passes; repeats count as tokens")
    group.add_argument("--chunk-size", type=int, default=2048,
                       help="Supervised rows projected to logits at a time")

    group = parser.add_argument_group("runtime")
    group.add_argument("--out-dir", type=Path, required=True)
    group.add_argument("--overwrite", action="store_true",
                       help="Reuse an existing output directory")
    group.add_argument("--device", default="auto", help="auto, cuda, mps, cpu, cuda:0, ...")
    group.add_argument("--dtype", choices=["auto", "bf16", "fp32"], default="auto")
    group.add_argument("--seed", type=int, default=1337)
    group.add_argument("--log-every", type=int, default=10, help="Updates between log lines")
    group.add_argument("--eval-every", type=int, default=50,
                       help="Updates between dev evaluations (0 disables)")
    group.add_argument("--save-every", type=int, default=0,
                       help="Updates between checkpoints (0 saves only at the end)")

    args = parser.parse_args(argv)
    for name in ("micro_batch_size", "grad_accum", "log_every", "chunk_size"):
        if getattr(args, name) <= 0:
            raise SystemExit(f"--{name.replace('_', '-')} must be positive")
    for name in ("eval_every", "save_every"):
        if getattr(args, name) < 0:
            raise SystemExit(f"--{name.replace('_', '-')} must not be negative")
    if args.max_sft_tokens is not None and args.max_sft_tokens < 1:
        raise SystemExit("--max-sft-tokens must be positive")
    if args.epochs is not None and args.epochs < 1:
        raise SystemExit("--epochs must be positive")
    if not 0 <= args.warmup_ratio < 1:
        raise SystemExit("--warmup-ratio must be in [0, 1)")
    if not 0 <= args.min_lr_ratio <= 1:
        raise SystemExit("--min-lr-ratio must be in [0, 1]")
    if args.eval_every and args.dev is None:
        raise SystemExit("--eval-every needs --dev, or pass --eval-every 0")
    return args


def git_commit() -> str | None:
    try:
        result = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                                capture_output=True, text=True, timeout=10, check=True)
        return result.stdout.strip()
    except Exception:
        return None


def git_dirty() -> bool | None:
    try:
        result = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
                                capture_output=True, text=True, timeout=10, check=True)
        return bool(result.stdout.strip())
    except Exception:
        return None


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    started = time.monotonic()

    if args.out_dir.exists() and any(args.out_dir.iterdir()) and not args.overwrite:
        raise SystemExit(
            f"{args.out_dir} already exists and is not empty. Use a fresh directory "
            "per run, or pass --overwrite."
        )
    args.out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.set_float32_matmul_precision("high")

    device = choose_device(args.device)
    dtype = choose_dtype(args.dtype, device)

    base = verify_init_checkpoint(args.init_checkpoint, args.expect_sha256)
    model, lineage = load_base_model(args.init_checkpoint, device)
    model.train()
    tokenizer = load_tokenizer(args.tokenizer_dir) if args.tokenizer_dir else load_tokenizer()
    pad_id = tokenizer.token_to_id("<|bos|>")
    render_cap = min(MAX_SEQ_LEN, model.cfg.max_seq_len)

    print(f"device: {device}; autocast dtype: {dtype}")
    print(f"base checkpoint: {args.init_checkpoint} sha256={base['sha256']}"
          + (f" (manifest {base['manifest_entry']} verified)" if base["manifest_verified"]
             else " (not a manifest entry)"))
    print(f"inherited pretraining tokens: {lineage['inherited_training_tokens']:,} "
          "(reported separately from SFT tokens)")
    print(f"parameters: {model.num_parameters():,} trainable; context {model.cfg.max_seq_len}")

    train_set = ConversationSet(args.train, tokenizer, max_seq_len=render_cap,
                                skip_over_length=args.skip_over_length)
    dev_set = (ConversationSet(args.dev, tokenizer, max_seq_len=render_cap,
                               skip_over_length=args.skip_over_length)
               if args.dev else None)
    for name, dataset in (("train", train_set), ("dev", dev_set)):
        if dataset is None:
            continue
        print(f"{name}: {len(dataset):,} conversations from {dataset.path}"
              + (f"; skipped {len(dataset.skipped_over_length)} over-length"
                 if dataset.skipped_over_length else ""))

    plan = Plan(train_set, micro_batch_size=args.micro_batch_size, grad_accum=args.grad_accum,
                loss_mode=args.loss_mode, seed=args.seed,
                max_tokens=args.max_sft_tokens, epochs=args.epochs)
    total_steps = len(plan)
    optimizer = make_optimizer(model, args)

    print(f"loss mode: {args.loss_mode}")
    print(f"plan: {total_steps:,} updates of {args.grad_accum} x {args.micro_batch_size} "
          f"conversations over {plan.epochs_touched} epoch(s)")
    print(f"budget: {plan.total_tokens:,} non-padding input tokens "
          f"(requested {args.max_sft_tokens:,})" if args.max_sft_tokens
          else f"budget: {plan.total_tokens:,} non-padding input tokens")
    print(f"supervised targets: {plan.total_supervised:,} "
          f"({plan.total_supervised / max(1, plan.total_tokens):.1%} of input tokens)")
    print(f"peak lr {args.lr:.2e}; {args.schedule} decay to "
          f"{args.lr * args.min_lr_ratio:.2e}; warmup {args.warmup_ratio:.1%}")

    log_metrics(args.out_dir, "start", device=str(device), dtype=str(dtype),
                loss_mode=args.loss_mode, total_steps=total_steps,
                planned_tokens=plan.total_tokens,
                planned_supervised=plan.total_supervised,
                base_sha256=base["sha256"],
                inherited_training_tokens=lineage["inherited_training_tokens"],
                train_sha256=train_set.sha256(),
                dev_sha256=dev_set.sha256() if dev_set else None)

    tokens_processed = 0
    tokens_supervised = 0
    epoch_ends = dict(plan.epoch_boundaries)
    last_dev: float | None = None
    peak_memory = 0

    for step in range(total_steps):
        lr = learning_rate(step, total_steps, peak=args.lr,
                           warmup_ratio=args.warmup_ratio, schedule=args.schedule,
                           min_ratio=args.min_lr_ratio)
        for group in optimizer.param_groups:
            group["lr"] = lr

        microbatches = [
            collate([train_set.example(i, args.loss_mode) for i in indices],
                    pad_id=pad_id, device=device)
            for indices in plan.updates[step]
        ]
        # Known before any forward pass, so each microbatch divides by the
        # update's total and the accumulated gradient is the exact token mean.
        update_supervised = supervised_total(microbatches)
        if update_supervised == 0:
            raise SystemExit(
                f"update {step} has no supervised targets; check --loss-mode and the data")

        optimizer.zero_grad(set_to_none=True)
        update_loss = 0.0
        for microbatch in microbatches:
            with autocast_context(device, dtype):
                chunk_sum, _ = masked_loss_sum(model, microbatch, chunk_size=args.chunk_size)
            loss = chunk_sum / update_supervised
            loss.backward()
            update_loss += float(loss.detach())
            tokens_processed += microbatch.n_input_tokens
            tokens_supervised += microbatch.n_supervised

        if args.grad_clip > 0:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip))
        else:
            grad_norm = float(torch.sqrt(sum(
                (p.grad.detach() ** 2).sum() for p in model.parameters() if p.grad is not None)))
        optimizer.step()

        if device.type == "cuda":
            peak_memory = max(peak_memory, torch.cuda.max_memory_allocated())

        if not math.isfinite(update_loss):
            raise SystemExit(f"non-finite loss at update {step}; stopping")

        if step % args.log_every == 0 or step == total_steps - 1:
            print(f"step {step + 1:>6}/{total_steps}  loss {update_loss:.4f}  "
                  f"lr {lr:.3e}  |g| {grad_norm:.3f}  "
                  f"tokens {tokens_processed:,}  supervised {tokens_supervised:,}")
            log_metrics(args.out_dir, "train", step=step + 1, loss=update_loss, lr=lr,
                        grad_norm=grad_norm, tokens_processed=tokens_processed,
                        tokens_supervised=tokens_supervised)

        if step in epoch_ends:
            print(f"  epoch {epoch_ends[step] + 1} complete at update {step + 1}")
            log_metrics(args.out_dir, "epoch", step=step + 1, epoch=epoch_ends[step] + 1,
                        tokens_processed=tokens_processed)

        due = args.eval_every and ((step + 1) % args.eval_every == 0 or step == total_steps - 1)
        if dev_set is not None and due:
            value, targets = dev_loss(model, dev_set,
                                      micro_batch_size=args.micro_batch_size,
                                      device=device, dtype=dtype, pad_id=pad_id,
                                      chunk_size=args.chunk_size)
            last_dev = value
            print(f"  dev assistant-token loss {value:.4f} over {targets:,} targets")
            log_metrics(args.out_dir, "dev", step=step + 1, dev_loss=value,
                        dev_supervised_targets=targets,
                        tokens_processed=tokens_processed)

        if args.save_every and (step + 1) % args.save_every == 0 and step != total_steps - 1:
            save_checkpoint(args.out_dir / "latest.pt", model, optimizer, step=step,
                            args=args, sft_block=sft_block(args, base, lineage, plan,
                                                           tokens_processed, tokens_supervised,
                                                           step + 1, last_dev, train_set, dev_set))
            print(f"  saved {args.out_dir / 'latest.pt'}")

    elapsed = time.monotonic() - started
    block = sft_block(args, base, lineage, plan, tokens_processed, tokens_supervised,
                      total_steps, last_dev, train_set, dev_set)
    final = args.out_dir / "sft_final.pt"
    save_checkpoint(final, model, optimizer, step=total_steps - 1, args=args, sft_block=block)

    meta = {
        "schema_version": 1,
        "stage": "sft",
        "args": {key: (str(value) if isinstance(value, Path) else value)
                 for key, value in vars(args).items()},
        "command": " ".join([sys.executable.split("/")[-1], "train_sft.py", *(argv or sys.argv[1:])]),
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "base_checkpoint": base,
        "inherited_training_tokens": lineage["inherited_training_tokens"],
        "data": {
            "train": {"path": str(train_set.path), "sha256": train_set.sha256(),
                      "conversations": len(train_set),
                      "skipped_over_length": train_set.skipped_over_length},
            "dev": ({"path": str(dev_set.path), "sha256": dev_set.sha256(),
                     "conversations": len(dev_set),
                     "skipped_over_length": dev_set.skipped_over_length}
                    if dev_set else None),
            "tokenizer_dir": str(args.tokenizer_dir or "baselines/validation"),
        },
        "tokens_processed": tokens_processed,
        "tokens_supervised": tokens_supervised,
        "supervised_fraction": (tokens_supervised / tokens_processed) if tokens_processed else 0.0,
        "steps": total_steps,
        "epochs_touched": plan.epochs_touched,
        "tokens_per_epoch": plan.epoch_tokens,
        "budget_overshoot": (tokens_processed - args.max_sft_tokens
                             if args.max_sft_tokens else None),
        "final_dev_loss": last_dev,
        "wall_seconds": elapsed,
        "parameters": {"trainable": model.num_parameters()},
        "environment": {
            "device": str(device), "device_name": device_name(device), "precision": str(dtype),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "cuda_device_capability": (list(torch.cuda.get_device_capability())
                                       if device.type == "cuda" else None),
            "peak_gpu_memory_bytes": peak_memory if device.type == "cuda" else None,
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "checkpoint": {"path": str(final), "sha256": sha256_file(final)},
    }
    (args.out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")

    log_metrics(args.out_dir, "complete", step=total_steps,
                tokens_processed=tokens_processed, tokens_supervised=tokens_supervised,
                dev_loss=last_dev, wall_seconds=elapsed, checkpoint=str(final))
    print(f"\nsaved {final}")
    print(f"wrote {args.out_dir / 'run_meta.json'}")
    print(f"tokens_processed {tokens_processed:,}  tokens_supervised {tokens_supervised:,}  "
          f"in {elapsed:.1f}s")
    return 0


def device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if device.type == "mps":
        return f"Apple {platform.machine()} (MPS)"
    return platform.processor() or platform.machine()


def sft_block(args: argparse.Namespace, base: dict[str, Any], lineage: dict[str, Any],
              plan: Plan, tokens_processed: int, tokens_supervised: int, steps: int,
              dev: float | None, train_set: ConversationSet,
              dev_set: ConversationSet | None) -> dict[str, Any]:
    """Lineage and counters stored inside the checkpoint itself."""
    return {
        "stage": "sft",
        "sft_format_version": 1,
        "loss_mode": args.loss_mode,
        "loss_normalization": "token-level mean over supervised targets per optimizer update",
        "base_checkpoint_sha256": base["sha256"],
        "inherited_training_tokens": lineage["inherited_training_tokens"],
        "tokens_processed": tokens_processed,
        "tokens_supervised": tokens_supervised,
        "steps": steps,
        "planned_steps": len(plan),
        "epochs_touched": plan.epochs_touched,
        "dev_loss": dev,
        "train_sha256": train_set.sha256(),
        "dev_sha256": dev_set.sha256() if dev_set else None,
        "seed": args.seed,
    }


if __name__ == "__main__":
    raise SystemExit(main())
