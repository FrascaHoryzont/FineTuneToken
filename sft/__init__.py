"""Supervised fine-tuning pipeline for MiniPLE Track E.

Nothing here modifies the pretraining code. `template` is the single source of
truth for the chat serialization: training, `chat.py` and every evaluator import
it so the base model and the tuned model see byte-identical prompts.

See `docs/SFT_SPEC.md`.
"""
from __future__ import annotations

from sft.collate import (
    Batch,
    Example,
    LOSS_MODES,
    bucket_batches,
    build_example,
    collate,
    examples_from_records,
    masked_loss,
    masked_loss_sum,
)
from sft.template import (
    ASSISTANT_END_ID,
    ASSISTANT_START_ID,
    BOS_ID,
    ConversationTooLongError,
    InvalidConversationError,
    MAX_SEQ_LEN,
    Rendered,
    Segment,
    USER_END_ID,
    USER_START_ID,
    load_tokenizer,
    render,
    validate_messages,
)

__all__ = [
    "ASSISTANT_END_ID",
    "Batch",
    "Example",
    "LOSS_MODES",
    "bucket_batches",
    "build_example",
    "collate",
    "examples_from_records",
    "masked_loss",
    "masked_loss_sum",
    "ASSISTANT_START_ID",
    "BOS_ID",
    "ConversationTooLongError",
    "InvalidConversationError",
    "MAX_SEQ_LEN",
    "Rendered",
    "Segment",
    "USER_END_ID",
    "USER_START_ID",
    "load_tokenizer",
    "render",
    "validate_messages",
]
