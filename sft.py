"""Chat template, batching, masked loss and data tooling for MiniPLE Track E.

Importable as a library by `train_sft.py` and `chat.py`, and runnable as three
data commands:

    python sft.py build-data            # fetch dolly-15k at a pinned revision, split it
    python sft.py validate data/*.jsonl # check format, lengths, duplicates, split overlap
    python sft.py plot runs/a runs/b    # training and dev curves against consumed tokens

The template uses the frozen tokenizer's existing chat control tokens
(32,760-32,767), which never appear in the pretraining stream, so no vocabulary
entry is added and no embedding is resized.

Serialization of one conversation:

    <|bos|> ( <|user_start|> user <|user_end|>
              <|assistant_start|> assistant <|assistant_end|> )+

Control tokens are inserted as ids, never as text, and each message's content is
encoded on its own, so no BPE merge can span a marker or join two messages. A
`system` message is folded into the first user turn, because the frozen
vocabulary has no system-role token.

`MiniPLE.forward` applies no label shift, so the collator here pre-shifts exactly
as `train.py`'s loader does. The loss is a token-level mean over supervised
targets in the whole optimizer update, computed here rather than through
`model(x, y)` with ignore_index=-100: the model's loss backends disagree on
normalization under a masked label.

See `docs/SFT.md` for the specification.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import re
import statistics
import sys
from typing import Any, Iterable, Iterator, Sequence

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parent

#: Frozen tokenizer shipped in the Git checkout. Loading it needs no network.
DEFAULT_TOKENIZER_DIR = REPO_ROOT / "baselines" / "validation"


# --------------------------------------------------------------------------- #
# Chat template
# --------------------------------------------------------------------------- #

#: Frozen tokenizer shipped in the Git checkout. Loading it needs no network.
DEFAULT_TOKENIZER_DIR = REPO_ROOT / "baselines" / "validation"

BOS_ID = 32_759
USER_START_ID = 32_760
USER_END_ID = 32_761
ASSISTANT_START_ID = 32_762
ASSISTANT_END_ID = 32_763

#: Present in the vocabulary, deliberately unused by this template.
RESERVED_IDS = frozenset(range(32_764, 32_768))

CONTROL_IDS = frozenset(
    {BOS_ID, USER_START_ID, USER_END_ID, ASSISTANT_START_ID, ASSISTANT_END_ID}
)

#: `MiniPLEConfig.max_seq_len`. A rendering of N ids yields N-1 training
#: positions after the next-token shift, so this cap is one token conservative.
MAX_SEQ_LEN = 2_048

#: Inserted between a folded system message and the first user message.
SYSTEM_SEPARATOR = "\n\n"

ROLE_MARKER = "marker"
ROLE_SYSTEM = "system"
ROLE_USER = "user"
ROLE_ASSISTANT = "assistant"

MESSAGE_ROLES = ("system", "user", "assistant")


class InvalidConversationError(ValueError):
    """The message list violates the data contract in docs/SFT.md."""


class ConversationTooLongError(ValueError):
    """The rendering exceeds the context window.

    Raised instead of truncating: the data contract requires
    over-long conversations to be dropped by the data step, visibly.
    """

    def __init__(self, rendered_tokens: int, max_seq_len: int, conversation_id: str | None = None):
        self.rendered_tokens = rendered_tokens
        self.max_seq_len = max_seq_len
        self.conversation_id = conversation_id
        where = f" (id={conversation_id!r})" if conversation_id else ""
        super().__init__(
            f"Conversation{where} renders to {rendered_tokens:,} tokens, "
            f"over the {max_seq_len:,}-token limit. Drop it in the data step; "
            "this template never truncates silently."
        )


@dataclass(frozen=True)
class Segment:
    """One contiguous run of token ids sharing a role label."""

    role: str
    ids: tuple[int, ...]
    #: Source text, or None for a control-token segment.
    text: str | None = None

    def __len__(self) -> int:
        return len(self.ids)


@dataclass(frozen=True)
class Rendered:
    """A rendered conversation: parallel id and role sequences, plus segments."""

    ids: tuple[int, ...]
    roles: tuple[str, ...]
    segments: tuple[Segment, ...]
    #: True when the rendering is a generation prompt ending in
    #: <|assistant_start|> rather than a complete conversation.
    for_generation: bool = False

    def __post_init__(self) -> None:
        if len(self.ids) != len(self.roles):
            raise ValueError("ids and roles must have equal length")

    def __len__(self) -> int:
        return len(self.ids)

    @property
    def assistant_token_count(self) -> int:
        """Tokens response-only supervision would supervise.

        Content plus each turn's ``<|assistant_end|>``. Note this counts *token
        positions*, which equals the number of supervised targets only for a
        complete conversation; the collator owns the shift.
        """
        return sum(1 for role in self.roles if role == ROLE_ASSISTANT)

    def text(self, tokenizer: Tokenizer) -> str:
        """Decode back to the rendered string, control tokens included."""
        return tokenizer.decode(list(self.ids), skip_special_tokens=False)


def load_tokenizer(directory: Path | str = DEFAULT_TOKENIZER_DIR) -> Tokenizer:
    """Load the frozen tokenizer and check the ids this template depends on.

    Delegates to `tokenizer_utils.load_fixed_nanochat_tokenizer`, which verifies
    the vocabulary size, the presence of <|bos|> and a byte-level round trip.
    The shipped `baselines/validation/tokenizer.json` is used as-is: no write,
    no download.
    """
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from tokenizer_utils import load_fixed_nanochat_tokenizer

    tokenizer, _ = load_fixed_nanochat_tokenizer(Path(directory))
    expected = {
        "<|bos|>": BOS_ID,
        "<|user_start|>": USER_START_ID,
        "<|user_end|>": USER_END_ID,
        "<|assistant_start|>": ASSISTANT_START_ID,
        "<|assistant_end|>": ASSISTANT_END_ID,
    }
    for token, token_id in expected.items():
        actual = tokenizer.token_to_id(token)
        if actual != token_id:
            raise RuntimeError(
                f"Frozen tokenizer maps {token!r} to {actual}, expected {token_id}. "
                "The template's control ids and this tokenizer disagree."
            )
    return tokenizer


def validate_messages(messages: Any, *, for_generation: bool = False) -> list[dict[str, str]]:
    """Check one conversation against the data contract and return it normalized.

    Rules: roles are system/user/assistant; at most one system message and only
    first; user and assistant alternate; the first non-system message is user;
    the last message is assistant, or user when ``for_generation``; content is a
    non-empty string.
    """
    if not isinstance(messages, list) or not messages:
        raise InvalidConversationError("messages must be a non-empty list")

    normalized: list[dict[str, str]] = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise InvalidConversationError(f"messages[{index}] is not an object")
        unknown = set(message) - {"role", "content"}
        if unknown:
            raise InvalidConversationError(
                f"messages[{index}] has unexpected keys: {sorted(unknown)}"
            )
        role = message.get("role")
        content = message.get("content")
        if role not in MESSAGE_ROLES:
            raise InvalidConversationError(
                f"messages[{index}] has role {role!r}; expected one of {MESSAGE_ROLES}"
            )
        if not isinstance(content, str) or not content.strip():
            raise InvalidConversationError(
                f"messages[{index}] (role={role}) has empty or non-string content"
            )
        normalized.append({"role": role, "content": content})

    roles = [message["role"] for message in normalized]
    if "system" in roles[1:]:
        raise InvalidConversationError(
            "a system message may appear only as the first message"
        )
    body = normalized[1:] if roles[0] == "system" else normalized
    if not body:
        raise InvalidConversationError("a conversation needs more than a system message")
    if body[0]["role"] != "user":
        raise InvalidConversationError("the first non-system message must be from the user")
    for index, message in enumerate(body):
        expected = "user" if index % 2 == 0 else "assistant"
        if message["role"] != expected:
            raise InvalidConversationError(
                f"turns must alternate user/assistant; message {index} in the body "
                f"is {message['role']!r}, expected {expected!r}"
            )
    final = "user" if for_generation else "assistant"
    if body[-1]["role"] != final:
        raise InvalidConversationError(
            f"the last message must be from the {final}"
            + (" for a generation prompt" if for_generation else "")
        )
    return normalized


def render(
    messages: Sequence[dict[str, str]],
    tokenizer: Tokenizer,
    *,
    for_generation: bool = False,
    max_seq_len: int | None = MAX_SEQ_LEN,
    conversation_id: str | None = None,
) -> Rendered:
    """Serialize a conversation to token ids with a role label per token.

    With ``for_generation`` the conversation ends with a user message and the
    rendering stops after ``<|assistant_start|>``, so the next sampled token is
    the first response token.

    ``max_seq_len=None`` disables the length check; it exists so a validator can
    measure how long an over-long conversation actually is.
    """
    normalized = validate_messages(messages, for_generation=for_generation)

    segments: list[Segment] = [Segment(ROLE_MARKER, (BOS_ID,))]
    pending_system: str | None = None

    for message in normalized:
        role, content = message["role"], message["content"]
        if role == "system":
            pending_system = content
            continue
        if role == "user":
            segments.append(Segment(ROLE_MARKER, (USER_START_ID,)))
            if pending_system is not None:
                segments.append(
                    Segment(ROLE_SYSTEM, _encode(tokenizer, pending_system), pending_system)
                )
                # The separator rides on the user piece so the system text and
                # the user text keep independent, exact token boundaries.
                user_text = SYSTEM_SEPARATOR + content
                pending_system = None
            else:
                user_text = content
            segments.append(Segment(ROLE_USER, _encode(tokenizer, user_text), user_text))
            segments.append(Segment(ROLE_MARKER, (USER_END_ID,)))
        else:
            segments.append(Segment(ROLE_MARKER, (ASSISTANT_START_ID,)))
            segments.append(Segment(ROLE_ASSISTANT, _encode(tokenizer, content), content))
            # Labelled assistant, not marker: the model must learn to stop.
            segments.append(Segment(ROLE_ASSISTANT, (ASSISTANT_END_ID,)))

    if for_generation:
        segments.append(Segment(ROLE_MARKER, (ASSISTANT_START_ID,)))

    ids: list[int] = []
    roles: list[str] = []
    for segment in segments:
        ids.extend(segment.ids)
        roles.extend([segment.role] * len(segment.ids))

    if max_seq_len is not None and len(ids) > max_seq_len:
        raise ConversationTooLongError(len(ids), max_seq_len, conversation_id)

    return Rendered(tuple(ids), tuple(roles), tuple(segments), for_generation)


def _encode(tokenizer: Tokenizer, text: str) -> tuple[int, ...]:
    """Encode message text. Control tokens are inserted as ids, never here."""
    ids = tuple(tokenizer.encode(text, add_special_tokens=False).ids)
    leaked = CONTROL_IDS.intersection(ids)
    if leaked:
        names = sorted(tokenizer.id_to_token(i) for i in leaked)
        raise InvalidConversationError(
            f"message content tokenizes to control tokens {names}; "
            "a conversation may not contain the template's role markers as text"
        )
    return ids


# --------------------------------------------------------------------------- #
# Examples, batching and the masked loss
# --------------------------------------------------------------------------- #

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


# --------------------------------------------------------------------------- #
# validate: the data contract
# --------------------------------------------------------------------------- #

# Near-duplicate detection. MinHash+LSH generates candidate pairs so there is no
# quadratic scan; each candidate is then scored with an *exact* Jaccard over the
# shingle hashes, so the threshold means what it says.
#
# 128 permutations in 32 bands of 4 gives candidate recall 1-(1-s^4)^32: 0.873 at
# s=0.5, 0.988 at s=0.6, ~1.0 at s>=0.7. The earlier 8x8 banding reached only
# 0.770 at s=0.8 and 0.127 at s=0.6, i.e. it silently missed real duplicates.
PERMUTATIONS = 128
BANDS = 32
MERSENNE_PRIME = (1 << 61) - 1
WHITESPACE = re.compile(r"\s+")


class Problem:
    """One finding, with enough context for Frasca to fix the data."""

    def __init__(self, kind: str, detail: str, *, path: str | None = None,
                 line: int | None = None, conversation_id: str | None = None):
        self.kind = kind
        self.detail = detail
        self.path = path
        self.line = line
        self.conversation_id = conversation_id

    def __str__(self) -> str:
        where = []
        if self.path:
            where.append(self.path if self.line is None else f"{self.path}:{self.line}")
        if self.conversation_id:
            where.append(f"id={self.conversation_id}")
        prefix = f"{' '.join(where)}: " if where else ""
        return f"{prefix}[{self.kind}] {self.detail}"

    def as_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "detail": self.detail, "file": self.path,
                "line": self.line, "id": self.conversation_id}


def _validate_parser_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="sft.py validate",
        description="Validate SFT conversation files against the Track E data contract.",
    )
    parser.add_argument("files", nargs="+", type=Path,
                        help="JSONL conversation files; several are checked for mutual overlap")
    parser.add_argument("--tokenizer-dir", type=Path, default=None,
                        help="Directory holding the frozen tokenizer.json "
                             "(default: baselines/validation)")
    parser.add_argument("--max-seq-len", type=int, default=MAX_SEQ_LEN,
                        help=f"Context limit for the rendered conversation (default: {MAX_SEQ_LEN})")
    parser.add_argument("--allow-over-length", action="store_true",
                        help="Report over-long conversations as a warning instead of a failure")
    parser.add_argument("--near-dup", action=argparse.BooleanOptionalAction, default=True,
                        help="Check near-duplicates with MinHash (default: enabled)")
    parser.add_argument("--near-dup-threshold", type=float, default=0.7,
                        help="Exact Jaccard similarity that counts as a near-duplicate (default: 0.7)")
    parser.add_argument("--shingle-size", type=int, default=4,
                        help="Words per shingle; falls back to characters for very short text (default: 4)")
    parser.add_argument("--max-report", type=int, default=20,
                        help="Ids listed per finding category on stdout (default: 20)")
    parser.add_argument("--out", type=Path, default=None,
                        help="Write the machine-readable summary here")
    args = parser.parse_args(argv)
    if args.max_seq_len < 2 or args.shingle_size < 1 or args.max_report < 1:
        parser.error("--max-seq-len, --shingle-size and --max-report must be positive")
    if not 0 < args.near_dup_threshold <= 1:
        parser.error("--near-dup-threshold must be in (0, 1]")
    return args


def iter_lines(path: Path) -> Iterator[tuple[int, str]]:
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if line.strip():
                yield line_number, line


def normalize(messages: Sequence[dict[str, str]]) -> str:
    """Role-tagged, whitespace- and case-normalized text for duplicate checks."""
    parts = [f"{message['role']}: {message['content']}" for message in messages]
    return WHITESPACE.sub(" ", " ".join(parts)).strip().lower()


def shingles(text: str, size: int) -> set[str]:
    words = text.split()
    if len(words) >= size:
        return {" ".join(words[index:index + size]) for index in range(len(words) - size + 1)}
    # Too short for word shingles: fall back to characters so near-identical
    # one-liners still collide instead of silently skipping the check.
    if len(text) >= size:
        return {text[index:index + size] for index in range(len(text) - size + 1)}
    return {text} if text else set()


def _coefficients() -> list[tuple[int, int]]:
    """Deterministic MinHash permutation coefficients (no seed to configure)."""
    pairs = []
    for index in range(PERMUTATIONS):
        digest = hashlib.blake2b(index.to_bytes(4, "big"), digest_size=16).digest()
        a = int.from_bytes(digest[:8], "big") % (MERSENNE_PRIME - 1) + 1
        b = int.from_bytes(digest[8:], "big") % MERSENNE_PRIME
        pairs.append((a, b))
    return pairs


COEFFICIENTS = _coefficients()


def shingle_hashes(text: str, shingle_size: int) -> frozenset[int]:
    """64-bit hashes of the shingle set. Kept instead of the strings: compact
    enough to hold for a large file, and enough for an exact Jaccard."""
    return frozenset(
        int.from_bytes(hashlib.blake2b(piece.encode("utf-8"), digest_size=8).digest(), "big")
        for piece in shingles(text, shingle_size)
    )


def signature(hashed: frozenset[int]) -> tuple[int, ...] | None:
    if not hashed:
        return None
    return tuple(
        min((a * value + b) % MERSENNE_PRIME for value in hashed) for a, b in COEFFICIENTS
    )


def jaccard(left: frozenset[int], right: frozenset[int]) -> float:
    """Exact Jaccard similarity of two shingle-hash sets."""
    union = len(left | right)
    return len(left & right) / union if union else 0.0


def percentile(values: list[int], fraction: float) -> int:
    """Nearest-rank percentile on a sorted list; exact and dependency-free."""
    if not values:
        return 0
    index = min(len(values) - 1, max(0, round(fraction * (len(values) - 1))))
    return values[index]


def describe(values: list[int]) -> dict[str, float | int]:
    if not values:
        return {"count": 0}
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "min": ordered[0],
        "median": int(statistics.median(ordered)),
        "mean": round(statistics.fmean(ordered), 1),
        "p90": percentile(ordered, 0.90),
        "p99": percentile(ordered, 0.99),
        "max": ordered[-1],
        "total": sum(ordered),
    }


def validate_file(path: Path, tokenizer, args: argparse.Namespace,
                  problems: list[Problem]) -> dict[str, Any]:
    """Validate one file and return its statistics plus duplicate-check records."""
    rendered_lengths: list[int] = []
    assistant_lengths: list[int] = []
    turn_counts: list[int] = []
    by_source: dict[str, int] = {}
    over_length: list[dict[str, Any]] = []
    seen_ids: dict[str, int] = {}
    records: list[dict[str, Any]] = []
    valid = 0
    total = 0

    for line_number, line in iter_lines(path):
        total += 1
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as error:
            problems.append(Problem("bad-json", str(error), path=str(path), line=line_number))
            continue
        if not isinstance(payload, dict):
            problems.append(Problem("bad-record", "line is not a JSON object",
                                    path=str(path), line=line_number))
            continue

        conversation_id = payload.get("id")
        source = payload.get("source")
        unknown = set(payload) - {"id", "source", "messages"}
        if unknown:
            problems.append(Problem("unexpected-keys", f"extra keys {sorted(unknown)}",
                                    path=str(path), line=line_number,
                                    conversation_id=str(conversation_id)))
        if not isinstance(conversation_id, str) or not conversation_id.strip():
            problems.append(Problem("bad-id", "'id' must be a non-empty string",
                                    path=str(path), line=line_number))
            continue
        if not isinstance(source, str) or not source.strip():
            problems.append(Problem("bad-source", "'source' must be a non-empty string",
                                    path=str(path), line=line_number,
                                    conversation_id=conversation_id))
            continue
        if conversation_id in seen_ids:
            problems.append(Problem(
                "duplicate-id", f"id already used on line {seen_ids[conversation_id]}",
                path=str(path), line=line_number, conversation_id=conversation_id))
            continue
        seen_ids[conversation_id] = line_number

        messages = payload.get("messages")
        try:
            # max_seq_len=None so an over-long conversation is measured, not just rejected.
            rendering = render(messages, tokenizer, max_seq_len=None,
                               conversation_id=conversation_id)
        except InvalidConversationError as error:
            problems.append(Problem("invalid-conversation", str(error), path=str(path),
                                    line=line_number, conversation_id=conversation_id))
            continue

        length = len(rendering)
        if length > args.max_seq_len:
            over_length.append({"id": conversation_id, "line": line_number, "tokens": length})
            problems.append(Problem(
                "over-length",
                f"renders to {length:,} tokens, over the {args.max_seq_len:,} limit; "
                "drop this conversation in the data step",
                path=str(path), line=line_number, conversation_id=conversation_id))
            if not args.allow_over_length:
                continue

        valid += 1
        rendered_lengths.append(length)
        assistant_lengths.append(rendering.assistant_token_count)
        turn_counts.append(sum(1 for message in messages if message.get("role") == "assistant"))
        by_source[source] = by_source.get(source, 0) + 1
        records.append({
            "id": conversation_id,
            "line": line_number,
            "normalized": normalize(rendering_messages(messages)),
        })

    supervised = sum(assistant_lengths)
    rendered_total = sum(rendered_lengths)
    stats = {
        "file": str(path),
        "lines": total,
        "valid": valid,
        "over_length": len(over_length),
        "over_length_ids": [entry["id"] for entry in over_length],
        "rendered_tokens": describe(rendered_lengths),
        "assistant_tokens": describe(assistant_lengths),
        "assistant_turns": describe(turn_counts),
        "by_source": dict(sorted(by_source.items())),
        "supervised_fraction": round(supervised / rendered_total, 4) if rendered_total else 0.0,
    }
    return {"stats": stats, "records": records}


def rendering_messages(messages: Sequence[dict[str, str]]) -> list[dict[str, str]]:
    """Messages as plain role/content dicts for normalization."""
    return [{"role": m["role"], "content": m["content"]} for m in messages]


def check_duplicates(per_file: dict[str, list[dict[str, Any]]], args: argparse.Namespace,
                     problems: list[Problem]) -> dict[str, Any]:
    """Exact and near-duplicate checks within and across files."""
    exact: dict[str, list[tuple[str, str, int]]] = {}
    for path, records in per_file.items():
        for record in records:
            digest = hashlib.blake2b(record["normalized"].encode("utf-8"),
                                     digest_size=16).hexdigest()
            exact.setdefault(digest, []).append((path, record["id"], record["line"]))

    exact_groups = [group for group in exact.values() if len(group) > 1]
    for group in exact_groups:
        files = {path for path, _, _ in group}
        kind = "exact-duplicate-across-files" if len(files) > 1 else "exact-duplicate"
        where = ", ".join(f"{path}:{line} (id={cid})" for path, cid, line in group)
        problems.append(Problem(kind, f"identical normalized conversation at {where}"))

    near_pairs: list[dict[str, Any]] = []
    candidate_count = 0
    if args.near_dup:
        hashed: dict[tuple[str, str], frozenset[int]] = {}
        signatures: dict[tuple[str, str], tuple[int, ...]] = {}
        for path, records in per_file.items():
            for record in records:
                pieces = shingle_hashes(record["normalized"], args.shingle_size)
                sig = signature(pieces)
                if sig is not None:
                    hashed[(path, record["id"])] = pieces
                    signatures[(path, record["id"])] = sig

        rows = PERMUTATIONS // BANDS
        buckets: dict[tuple[int, bytes], list[tuple[str, str]]] = {}
        for key, sig in signatures.items():
            for band in range(BANDS):
                chunk = sig[band * rows:(band + 1) * rows]
                digest = hashlib.blake2b(
                    repr(chunk).encode("utf-8"), digest_size=8).digest()
                buckets.setdefault((band, digest), []).append(key)

        candidates: set[tuple[tuple[str, str], tuple[str, str]]] = set()
        for members in buckets.values():
            if len(members) < 2:
                continue
            ordered = sorted(members)
            for i in range(len(ordered)):
                for j in range(i + 1, len(ordered)):
                    candidates.add((ordered[i], ordered[j]))
        candidate_count = len(candidates)

        # LSH only proposes; the exact Jaccard decides, so the threshold is not
        # blurred by MinHash estimation noise (about +/-0.04 at 128 permutations).
        for left, right in sorted(candidates):
            score = jaccard(hashed[left], hashed[right])
            if score < args.near_dup_threshold:
                continue
            pair = {"left_file": left[0], "left_id": left[1],
                    "right_file": right[0], "right_id": right[1],
                    "jaccard": round(score, 3)}
            near_pairs.append(pair)
            kind = ("near-duplicate-across-files" if left[0] != right[0]
                    else "near-duplicate")
            problems.append(Problem(
                kind,
                f"{left[0]} id={left[1]} ~ {right[0]} id={right[1]} "
                f"(Jaccard {score:.3f} >= {args.near_dup_threshold})"))

    ids_by_file = {path: {record["id"] for record in records}
                   for path, records in per_file.items()}
    overlaps = []
    paths = sorted(ids_by_file)
    for i in range(len(paths)):
        for j in range(i + 1, len(paths)):
            shared = sorted(ids_by_file[paths[i]] & ids_by_file[paths[j]])
            if shared:
                overlaps.append({"left": paths[i], "right": paths[j], "ids": shared})
                problems.append(Problem(
                    "split-id-overlap",
                    f"{paths[i]} and {paths[j]} share {len(shared)} id(s): "
                    f"{shared[:args.max_report]}"))

    return {
        "method": {
            "normalization": "role-tagged text, whitespace collapsed, lowercased",
            "exact": "blake2b-128 of the normalized conversation",
            "near_duplicate": (
                f"MinHash+LSH candidates ({PERMUTATIONS} permutations, {BANDS} bands x "
                f"{PERMUTATIONS // BANDS} rows) over {args.shingle_size}-word shingles "
                "(character shingles for very short text), scored with an exact Jaccard"
                if args.near_dup else "disabled"
            ),
            "near_duplicate_threshold": args.near_dup_threshold if args.near_dup else None,
            "near_duplicate_candidate_pairs": candidate_count if args.near_dup else None,
        },
        "exact_duplicate_groups": [
            [{"file": path, "id": cid, "line": line} for path, cid, line in group]
            for group in exact_groups
        ],
        "near_duplicate_pairs": near_pairs,
        "split_id_overlaps": overlaps,
    }


def cmd_validate(argv: Sequence[str] | None = None) -> int:
    args = _validate_parser_args(argv)
    for path in args.files:
        if not path.is_file():
            print(f"error: not a file: {path}", file=sys.stderr)
            return 2

    tokenizer = (load_tokenizer(args.tokenizer_dir) if args.tokenizer_dir
                 else load_tokenizer())

    problems: list[Problem] = []
    file_stats = []
    per_file: dict[str, list[dict[str, Any]]] = {}
    for path in args.files:
        result = validate_file(path, tokenizer, args, problems)
        file_stats.append(result["stats"])
        per_file[str(path)] = result["records"]

    duplicates = check_duplicates(per_file, args, problems)

    blocking = [p for p in problems
                if not (args.allow_over_length and p.kind == "over-length")]
    summary = {
        "schema_version": 1,
        "files": file_stats,
        "duplicates": duplicates,
        "settings": {
            "max_seq_len": args.max_seq_len,
            "allow_over_length": args.allow_over_length,
            "shingle_size": args.shingle_size,
            "near_dup": args.near_dup,
            "near_dup_threshold": args.near_dup_threshold,
        },
        "problem_count": len(problems),
        "problems": [p.as_dict() for p in problems],
        "ok": not blocking,
    }

    for stats in file_stats:
        print(f"\n{stats['file']}")
        print(f"  lines {stats['lines']:,}  valid {stats['valid']:,}  "
              f"over-length {stats['over_length']:,}")
        rendered, assistant = stats["rendered_tokens"], stats["assistant_tokens"]
        if rendered.get("count"):
            print(f"  rendered tokens   min {rendered['min']}  median {rendered['median']}  "
                  f"mean {rendered['mean']}  p90 {rendered['p90']}  p99 {rendered['p99']}  "
                  f"max {rendered['max']}  total {rendered['total']:,}")
            print(f"  assistant tokens  min {assistant['min']}  median {assistant['median']}  "
                  f"mean {assistant['mean']}  p90 {assistant['p90']}  p99 {assistant['p99']}  "
                  f"max {assistant['max']}  total {assistant['total']:,}")
            print(f"  supervised fraction (response-only / all non-pad): "
                  f"{stats['supervised_fraction']:.1%}")
            print(f"  by source: {stats['by_source']}")
        if stats["over_length_ids"]:
            shown = stats["over_length_ids"][:args.max_report]
            more = len(stats["over_length_ids"]) - len(shown)
            print(f"  over-length ids: {shown}" + (f" (+{more} more)" if more else ""))

    if problems:
        print(f"\n{len(problems)} problem(s):")
        for problem in problems[:args.max_report * 5]:
            print(f"  {problem}")
        if len(problems) > args.max_report * 5:
            print(f"  ... {len(problems) - args.max_report * 5} more")
    else:
        print("\nNo problems found.")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"\nSummary written to {args.out}")

    return 0 if summary["ok"] else 1


# --------------------------------------------------------------------------- #
# plot: training and dev curves
# --------------------------------------------------------------------------- #

def _read_run(directory: Path) -> dict[str, Any]:
    path = directory / "metrics.jsonl"
    if not path.is_file():
        raise SystemExit(f"No metrics.jsonl in {directory}")
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    train = [(record["tokens_processed"], record["loss"])
             for record in records if record["event"] == "train"]
    dev = [(record["tokens_processed"], record["dev_loss"])
           for record in records if record["event"] == "dev" and record.get("dev_loss") is not None]
    epochs = [record["tokens_processed"] for record in records if record["event"] == "epoch"]
    start = next((record for record in records if record["event"] == "start"), {})
    meta_path = directory / "run_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    return {
        "name": directory.name,
        "train": train,
        "dev": dev,
        "epochs": epochs,
        "loss_mode": meta.get("args", {}).get("loss_mode") or start.get("loss_mode") or "?",
        "tokens_supervised": meta.get("tokens_supervised"),
        "tokens_processed": meta.get("tokens_processed"),
    }


def _draw(runs: Sequence[dict[str, Any]], out: Path, *, title: str | None,
         mark_epochs: bool, logy: bool) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(figsize=(9, 5.5))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for index, run in enumerate(runs):
        color = colors[index % len(colors)]
        label = f"{run['name']} ({run['loss_mode']})"
        if run["train"]:
            x, y = zip(*run["train"])
            axes.plot(x, y, color=color, alpha=0.75, linewidth=1.2,
                      label=f"{label} train")
        if run["dev"]:
            x, y = zip(*run["dev"])
            axes.plot(x, y, color=color, linestyle="--", marker="o", markersize=4,
                      linewidth=1.6, label=f"{label} dev (assistant tokens)")
        if mark_epochs:
            for boundary in run["epochs"]:
                axes.axvline(boundary, color=color, alpha=0.12, linewidth=0.8)

    axes.set_xlabel("tokens_processed (non-padding input tokens)")
    axes.set_ylabel("cross entropy per supervised token (nats)")
    if logy:
        axes.set_yscale("log")
    axes.grid(alpha=0.25)
    axes.legend(fontsize=8)
    if title:
        axes.set_title(title)
    elif len(runs) == 1:
        run = runs[0]
        detail = ""
        if run["tokens_processed"] and run["tokens_supervised"]:
            detail = (f" — {run['tokens_processed']:,} processed, "
                      f"{run['tokens_supervised']:,} supervised")
        axes.set_title(f"SFT: {run['name']}{detail}")
    else:
        axes.set_title("SFT arms: dev loss is always the response mask")

    figure.tight_layout()
    written = []
    for suffix in (".png", ".svg"):
        target = out.with_suffix(suffix)
        target.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(target, dpi=150)
        written.append(target)
    plt.close(figure)
    return written


def cmd_plot(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sft.py plot",
        description="Plot SFT training and dev curves against consumed tokens.")
    parser.add_argument("runs", nargs="+", type=Path, help="Run directories")
    parser.add_argument("--out", type=Path, default=None,
                        help="Output path without suffix (default: <first run>/losses)")
    parser.add_argument("--title", default=None)
    parser.add_argument("--mark-epochs", action=argparse.BooleanOptionalAction, default=True,
                        help="Faint vertical line at each epoch boundary")
    parser.add_argument("--log-y", action="store_true", help="Logarithmic loss axis")
    args = parser.parse_args(argv)

    runs = [_read_run(directory) for directory in args.runs]
    if not any(run["train"] for run in runs):
        raise SystemExit("No training records found; has the run logged anything yet?")
    out = args.out or (args.runs[0] / "losses")
    for path in _draw(runs, out, title=args.title, mark_epochs=args.mark_epochs,
                     logy=args.log_y):
        print(f"wrote {path}")
    return 0

# --------------------------------------------------------------------------- #
# build-data: fetch and split the tuning corpus
# --------------------------------------------------------------------------- #

#: Pinned so the corpus is reproducible. Human-written, so no teacher model to
#: disclose under `docs/TRACKS.md` §E.
DATASET_REPO = "databricks/databricks-dolly-15k"
DATASET_FILE = "databricks-dolly-15k.jsonl"
DATASET_REVISION = "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"
DATASET_LICENCE = "CC BY-SA 3.0"


def cmd_build_data(argv: Sequence[str] | None = None) -> int:
    """Download the corpus, drop over-long rows, deduplicate, then split.

    Deduplication runs **before** splitting, so no near-duplicate cluster can
    straddle two splits -- which is what `docs/PROTOCOL.md` requires of the
    train/dev/test boundary.
    """
    parser = argparse.ArgumentParser(
        prog="sft.py build-data",
        description="Fetch the tuning corpus at a pinned revision and write train/dev/test.")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--revision", default=DATASET_REVISION)
    parser.add_argument("--dev-fraction", type=float, default=0.05)
    parser.add_argument("--test-fraction", type=float, default=0.05)
    parser.add_argument("--near-dup-threshold", type=float, default=0.7)
    parser.add_argument("--shingle-size", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=MAX_SEQ_LEN)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args(argv)
    if not 0 < args.dev_fraction + args.test_fraction < 1:
        parser.error("--dev-fraction plus --test-fraction must be between 0 and 1")

    from huggingface_hub import hf_hub_download

    path = hf_hub_download(DATASET_REPO, DATASET_FILE, repo_type="dataset",
                           revision=args.revision)
    raw = [json.loads(line) for line in
           Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"downloaded {len(raw):,} rows from {DATASET_REPO}@{args.revision[:12]}")

    tokenizer = load_tokenizer()
    kept: list[dict[str, Any]] = []
    dropped = {"empty": 0, "over_length": 0}
    for index, row in enumerate(raw):
        instruction = (row.get("instruction") or "").strip()
        context = (row.get("context") or "").strip()
        response = (row.get("response") or "").strip()
        if not instruction or not response:
            dropped["empty"] += 1
            continue
        # Dolly's optional `context` is reference text the answer depends on, so
        # it belongs to the user's turn, after a blank line.
        user = f"{instruction}\n\n{context}" if context else instruction
        record = {
            "id": f"dolly-{index:05d}",
            "source": f"{DATASET_REPO.split('/')[-1]}/{row.get('category', 'unknown')}",
            "messages": [{"role": "user", "content": user},
                         {"role": "assistant", "content": response}],
        }
        try:
            render(record["messages"], tokenizer, max_seq_len=args.max_seq_len)
        except ConversationTooLongError:
            dropped["over_length"] += 1
            continue
        except InvalidConversationError:
            dropped["empty"] += 1
            continue
        kept.append(record)
    print(f"kept {len(kept):,}; dropped {dropped}")

    removed = _duplicate_ids(kept, args.shingle_size, args.near_dup_threshold)
    kept = [record for record in kept if record["id"] not in removed]
    print(f"removed {len(removed):,} duplicates and near-duplicates")

    random.Random(args.seed).shuffle(kept)
    n_dev = max(1, round(args.dev_fraction * len(kept)))
    n_test = max(1, round(args.test_fraction * len(kept)))
    splits = {"dev": kept[:n_dev], "test": kept[n_dev:n_dev + n_test],
              "train": kept[n_dev + n_test:]}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        rows.sort(key=lambda record: record["id"])
        target = args.out_dir / f"{name}.jsonl"
        target.write_text("".join(json.dumps(record) + "\n" for record in rows))
        print(f"{target}: {len(rows):,}")

    provenance = {
        "dataset": DATASET_REPO, "revision": args.revision, "licence": DATASET_LICENCE,
        "human_written": True, "teacher_model": None,
        "rows_downloaded": len(raw), "dropped": dropped,
        "duplicates_removed": len(removed),
        "dedup": {"shingle_words": args.shingle_size,
                  "exact_jaccard_threshold": args.near_dup_threshold,
                  "minhash_permutations": PERMUTATIONS, "bands": BANDS},
        "split_seed": args.seed,
        "split_sizes": {name: len(rows) for name, rows in splits.items()},
        "user_turn": "instruction, then a blank line and context when context is non-empty",
        "max_seq_len": args.max_seq_len,
    }
    (args.out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"wrote {args.out_dir / 'provenance.json'} -- submit it with the report")
    return 0


def _duplicate_ids(records: Sequence[dict[str, Any]], shingle_size: int,
                   threshold: float) -> set[str]:
    """Ids to drop, keeping the earliest member of each duplicate cluster."""
    signatures, hashed, exact = {}, {}, {}
    for record in records:
        text = normalize(record["messages"])
        digest = hashlib.blake2b(text.encode("utf-8"), digest_size=16).hexdigest()
        exact.setdefault(digest, []).append(record["id"])
        pieces = shingle_hashes(text, shingle_size)
        value = signature(pieces)
        if value is not None:
            signatures[record["id"]] = value
            hashed[record["id"]] = pieces

    remove: set[str] = set()
    for ids in exact.values():
        remove.update(ids[1:])
    for left, right in sorted(_candidate_pairs(signatures)):
        if left in remove or right in remove:
            continue
        if jaccard(hashed[left], hashed[right]) >= threshold:
            remove.add(right)
    return remove


def _candidate_pairs(signatures: dict[str, tuple[int, ...]]) -> set[tuple[str, str]]:
    rows = PERMUTATIONS // BANDS
    buckets: dict[tuple[int, bytes], list[str]] = {}
    for key, value in signatures.items():
        for band in range(BANDS):
            chunk = value[band * rows:(band + 1) * rows]
            digest = hashlib.blake2b(repr(chunk).encode("utf-8"), digest_size=8).digest()
            buckets.setdefault((band, digest), []).append(key)
    pairs: set[tuple[str, str]] = set()
    for members in buckets.values():
        if len(members) < 2:
            continue
        ordered = sorted(members)
        for i in range(len(ordered)):
            for j in range(i + 1, len(ordered)):
                pairs.add((ordered[i], ordered[j]))
    return pairs


COMMANDS = {"build-data": cmd_build_data, "validate": cmd_validate, "plot": cmd_plot}


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in COMMANDS:
        print(__doc__.split("\n\n")[1].strip())
        print("\ncommands: " + ", ".join(COMMANDS))
        return 2
    return COMMANDS[argv[0]](argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
