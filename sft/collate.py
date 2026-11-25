"""Examples, padding, batching and the masked SFT loss.

The next-token shift lives here, matching `train.py::MemmapTokenLoader`:
`MiniPLE.forward` applies no shift, so a rendering of `n` ids becomes `n-1`
input positions whose target at index `t` is `ids[t+1]`.

The loss is a **token-level mean over supervised targets in the whole optimizer
update**. `masked_loss_sum` therefore returns the CE *sum* and the supervised
*count*; the trainer accumulates both across microbatches and divides once. A
mean of per-microbatch means would upweight examples with few response tokens.

Why this module computes cross entropy itself instead of calling
`model(input_ids, targets)` with `ignore_index=-100`: the model's loss backends
disagree on normalization under a masked label. Measured on a tiny CPU model
with half the labels masked, `chunked` divides the CE sum by *all* rows while
`torch`/Liger divide by *unmasked* rows -- a factor of two apart. Relying on it
would change the effective learning rate between CPU and CUDA, and between the
response-only and all-token arms of the experiment. See `docs/SFT_SPEC.md` §4.

Reading hidden states through `model._decoder` and projecting with the tied
embedding is the pattern `scripts/evaluate.py:88-94` already uses.
"""
from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any, Iterable, Sequence

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from sft.template import (
    BOS_ID,
    MAX_SEQ_LEN,
    ROLE_ASSISTANT,
    Rendered,
    render,
)

LOSS_MODES = ("response", "all")

#: Rows of hidden state projected to logits at a time. Bounds the logit
#: temporary without changing the result.
DEFAULT_CHUNK_SIZE = 2_048


@dataclass(frozen=True)
class Example:
    """One conversation, shifted and masked, before padding."""

    input_ids: tuple[int, ...]
    targets: tuple[int, ...]
    #: One flag per target position; True means this target contributes loss.
    loss_mask: tuple[bool, ...]
    loss_mode: str
    conversation_id: str | None = None
    source: str | None = None
    rendered: Rendered | None = None

    def __post_init__(self) -> None:
        if not (len(self.input_ids) == len(self.targets) == len(self.loss_mask)):
            raise ValueError("input_ids, targets and loss_mask must have equal length")
        if not self.input_ids:
            raise ValueError("an example needs at least one position")

    def __len__(self) -> int:
        return len(self.input_ids)

    @property
    def n_input_tokens(self) -> int:
        """Non-padding input positions forwarded: `tokens_processed`."""
        return len(self.input_ids)

    @property
    def n_supervised(self) -> int:
        """Targets with loss mask 1: `tokens_supervised`."""
        return sum(self.loss_mask)


@dataclass(frozen=True)
class Batch:
    """A right-padded microbatch of examples as tensors."""

    input_ids: torch.Tensor      # [B, T] long
    targets: torch.Tensor        # [B, T] long
    loss_mask: torch.Tensor      # [B, T] bool
    attention_mask: torch.Tensor  # [B, T] bool, 0 on padding
    conversation_ids: tuple[str | None, ...]
    loss_mode: str

    @property
    def n_input_tokens(self) -> int:
        return int(self.attention_mask.sum())

    @property
    def n_supervised(self) -> int:
        return int(self.loss_mask.sum())

    @property
    def n_padding(self) -> int:
        return int(self.attention_mask.numel() - self.attention_mask.sum())

    @property
    def padding_fraction(self) -> float:
        return self.n_padding / self.attention_mask.numel()


def build_example(
    messages: Sequence[dict[str, str]],
    tokenizer: Tokenizer,
    *,
    loss_mode: str = "response",
    conversation_id: str | None = None,
    source: str | None = None,
    max_seq_len: int | None = MAX_SEQ_LEN,
) -> Example:
    """Render, shift by one, and build the loss mask.

    `response` supervises assistant content and each turn's `<|assistant_end|>`
    (every assistant turn of a multi-turn conversation). `all` supervises every
    real target. Index 0 of the rendering is never a target -- nothing predicts
    `<|bos|>` -- so both modes operate on targets `ids[1:]`.

    Raises `ConversationTooLongError` for an over-long conversation; nothing is
    ever truncated.
    """
    if loss_mode not in LOSS_MODES:
        raise ValueError(f"loss_mode must be one of {LOSS_MODES}, got {loss_mode!r}")
    rendered = render(messages, tokenizer, max_seq_len=max_seq_len,
                      conversation_id=conversation_id)
    if len(rendered) < 2:
        raise ValueError("a conversation must render to at least two tokens")

    input_ids = rendered.ids[:-1]
    targets = rendered.ids[1:]
    if loss_mode == "response":
        # The mask applies to the TARGET, i.e. index t+1 of the rendering.
        mask = tuple(role == ROLE_ASSISTANT for role in rendered.roles[1:])
    else:
        mask = tuple(True for _ in targets)

    return Example(input_ids, targets, mask, loss_mode, conversation_id, source, rendered)


def collate(
    examples: Sequence[Example],
    *,
    pad_id: int = BOS_ID,
    device: torch.device | str | None = None,
) -> Batch:
    """Right-pad examples into one batch.

    Right-padding is the only safe padding here: `model.py` has no per-sample
    attention mask, and under causal attention a real token never attends to a
    trailing pad. Left-padding would be silently wrong.

    `attention_mask` is 0 on padding and `loss_mask` is conjoined with it, so a
    padded row's last real position is not supervised to predict the first pad
    token in `all` mode. The model currently ignores `attention_mask`; it is part
    of the contract so a later change (a KV cache, document masking) has it.

    Pad target ids are set to `pad_id` only to keep them in range; they are
    masked out and never contribute. `pad_id` must still be a valid id for the
    model's vocabulary, since padded rows are embedded like any other.
    """
    if not examples:
        raise ValueError("collate needs at least one example")
    modes = {example.loss_mode for example in examples}
    if len(modes) != 1:
        raise ValueError(f"all examples in a batch must share a loss mode, got {sorted(modes)}")

    batch_size = len(examples)
    width = max(len(example) for example in examples)

    input_ids = torch.full((batch_size, width), pad_id, dtype=torch.long)
    targets = torch.full((batch_size, width), pad_id, dtype=torch.long)
    loss_mask = torch.zeros((batch_size, width), dtype=torch.bool)
    attention_mask = torch.zeros((batch_size, width), dtype=torch.bool)

    for row, example in enumerate(examples):
        length = len(example)
        input_ids[row, :length] = torch.tensor(example.input_ids, dtype=torch.long)
        targets[row, :length] = torch.tensor(example.targets, dtype=torch.long)
        loss_mask[row, :length] = torch.tensor(example.loss_mask, dtype=torch.bool)
        attention_mask[row, :length] = True

    loss_mask &= attention_mask

    if device is not None:
        input_ids = input_ids.to(device)
        targets = targets.to(device)
        loss_mask = loss_mask.to(device)
        attention_mask = attention_mask.to(device)

    return Batch(
        input_ids, targets, loss_mask, attention_mask,
        tuple(example.conversation_id for example in examples),
        next(iter(modes)),
    )


def bucket_batches(
    examples: Sequence[Example],
    micro_batch_size: int,
    *,
    seed: int | None = None,
    drop_last: bool = False,
) -> list[list[Example]]:
    """Group examples of similar length, then shuffle the batch order."""
    grouped = bucket_indices(
        [len(example) for example in examples],
        [str(example.conversation_id) for example in examples],
        micro_batch_size, seed=seed, drop_last=drop_last,
    )
    return [[examples[index] for index in batch] for batch in grouped]


def bucket_indices(
    lengths: Sequence[int],
    keys: Sequence[str],
    micro_batch_size: int,
    *,
    seed: int | None = None,
    drop_last: bool = False,
) -> list[list[int]]:
    """Batch *indices* by length, so a planner needs no materialized examples.

    Depends only on `lengths`, `keys` and `seed` -- never on `loss_mode` -- so
    the response-only and all-token arms see identical batches, which is what
    makes `tokens_processed` equal between them by construction.

    `keys` breaks ties so equal-length items order deterministically whatever
    the input order.
    """
    if micro_batch_size < 1:
        raise ValueError("micro_batch_size must be positive")
    if len(lengths) != len(keys):
        raise ValueError("lengths and keys must have equal length")
    # Length first, then key, so equal-length items order deterministically.
    order = sorted(range(len(lengths)), key=lambda i: (lengths[i], keys[i]))
    batches = [order[start:start + micro_batch_size]
               for start in range(0, len(order), micro_batch_size)]
    if drop_last and batches and len(batches[-1]) < micro_batch_size:
        batches.pop()
    if seed is not None:
        random.Random(seed).shuffle(batches)
    return batches


def supervised_total(batches: Iterable[Batch]) -> int:
    """Supervised targets across the microbatches of one optimizer update.

    The loss masks are known before any forward pass, so the trainer sums this
    first and then backwards `masked_loss_sum(...)[0] / total` per microbatch.
    That makes the accumulated gradient exactly the gradient of the token-level
    mean over the whole update -- which dividing each microbatch by its own
    count would not, since it would upweight microbatches with few supervised
    targets.
    """
    return sum(batch.n_supervised for batch in batches)


def masked_loss_sum(
    model: Any,
    batch: Batch,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> tuple[torch.Tensor, int]:
    """Return (summed CE over supervised targets, number of supervised targets).

    The caller accumulates both across the microbatches of one optimizer update
    and divides once, so the result is a token-level mean over supervised
    targets in the update. Returns a 0-dim tensor and an int; the tensor carries
    gradient.

    Only supervised rows are projected to logits, which in `response` mode is a
    large saving over projecting every position.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")

    hidden = model._decoder(batch.input_ids)
    weight = model.token_embedding.weight

    flat_hidden = hidden.reshape(-1, hidden.size(-1))
    selected = batch.loss_mask.reshape(-1).nonzero(as_tuple=True)[0]
    count = int(selected.numel())
    if count == 0:
        return flat_hidden.sum() * 0.0, 0

    rows = flat_hidden.index_select(0, selected)
    labels = batch.targets.reshape(-1).index_select(0, selected)

    total = rows.new_zeros((), dtype=torch.float32)
    for start in range(0, count, chunk_size):
        end = min(start + chunk_size, count)
        logits = F.linear(rows[start:end], weight).float()
        total = total + F.cross_entropy(logits, labels[start:end], reduction="sum")
    return total, count


def masked_loss(model: Any, batch: Batch, *, chunk_size: int = DEFAULT_CHUNK_SIZE) -> torch.Tensor:
    """Token-level mean CE over this batch's supervised targets."""
    total, count = masked_loss_sum(model, batch, chunk_size=chunk_size)
    if count == 0:
        raise ValueError("batch has no supervised targets")
    return total / count


def examples_from_records(
    records: Iterable[dict[str, Any]],
    tokenizer: Tokenizer,
    *,
    loss_mode: str = "response",
    max_seq_len: int | None = MAX_SEQ_LEN,
) -> list[Example]:
    """Build examples from validated `{id, source, messages}` records."""
    return [
        build_example(
            record["messages"], tokenizer, loss_mode=loss_mode,
            conversation_id=record.get("id"), source=record.get("source"),
            max_seq_len=max_seq_len,
        )
        for record in records
    ]
