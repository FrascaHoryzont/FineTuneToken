"""The MiniPLE Track E chat template.

The frozen 32,768-token tokenizer already carries nanochat's chat control
tokens, so no vocabulary entry is added and no embedding is resized. Ids
32,760-32,767 never appear in the pretraining stream (`prepare_data.py` emits
`[<|bos|>] + document_ids` with `add_special_tokens=False`), so the role markers
below are unused slots rather than repurposed text tokens.

Serialization of one conversation:

    <|bos|> ( <|user_start|> user <|user_end|>
              <|assistant_start|> assistant <|assistant_end|> )+

Control tokens are inserted **as ids**, never as text, and each message's
content is encoded on its own. Turn boundaries are therefore exact: no BPE merge
can span a marker or join two messages.

A `system` message is folded into the first user turn, separated by a blank
line, because the frozen vocabulary has no system-role token. Its tokens keep
the role label ``"system"`` so the distinction survives for accounting even
though the model sees one user span.

Role labels are ``marker`` / ``system`` / ``user`` / ``assistant``.
``<|assistant_end|>`` is labelled ``assistant``: the model must learn to emit
it, so response-only supervision is exactly ``role == "assistant"``.
``<|assistant_start|>`` is a ``marker`` -- it is supplied at generation time and
never predicted.

See `docs/SFT_SPEC.md` for the specification this implements.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]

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
    """The message list violates the data contract in docs/SFT_SPEC.md."""


class ConversationTooLongError(ValueError):
    """The rendering exceeds the context window.

    Raised instead of truncating: `docs/SFT_TASK_BRIEF.md` section 3.1 requires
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
    import sys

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
