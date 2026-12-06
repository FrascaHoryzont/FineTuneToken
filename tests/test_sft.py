"""CPU correctness tests for the Track E SFT pipeline.

The eight correctness checks recorded in `docs/SFT.md`:
template round trip, mask and shift, loss modes, padding, loss equivalence,
multi-turn, over-length refusal, and an end-to-end overfit through the real
CLIs. Plus the accumulation equivalence and causality checks
`docs/CODE_GUIDE.md` asks for, and the base-versus-tuned decoding parity
`docs/TRACKS.md` §E demands.

Tiny randomly initialized models only; the 146.5M checkpoint is never loaded.
Expected ids, roles and supervised index lists are literals, not values
re-derived from the code under test.
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import chat
from model import MiniPLE, MiniPLEConfig
from sft import (
    ASSISTANT_END_ID,
    ASSISTANT_START_ID,
    BOS_ID,
    ConversationTooLongError,
    Example,
    InvalidConversationError,
    MAX_SEQ_LEN,
    USER_END_ID,
    USER_START_ID,
    bucket_batches,
    build_example,
    collate,
    load_tokenizer,
    masked_loss,
    masked_loss_sum,
    render,
    supervised_total,
)

# A two-turn conversation, rendered token by token:
#
#   j   id      role       token
#   0   32759   marker     <|bos|>
#   1   32760   marker     <|user_start|>
#   2   31217   user       'Say'
#   3   24648   user       'Ġhi'
#   4   46      user       '.'
#   5   32761   marker     <|user_end|>
#   6   32762   marker     <|assistant_start|>
#   7   10793   assistant  'Hi'
#   8   46      assistant  '.'
#   9   32763   assistant  <|assistant_end|>
#   10  32760   marker     <|user_start|>
#   11  20074   user       'Again'
#   12  63      user       '?'
#   13  32761   marker     <|user_end|>
#   14  32762   marker     <|assistant_start|>
#   15  10793   assistant  'Hi'
#   16  1304    assistant  'Ġagain'
#   17  46      assistant  '.'
#   18  32763   assistant  <|assistant_end|>
TWO_TURN = [
    {"role": "user", "content": "Say hi."},
    {"role": "assistant", "content": "Hi."},
    {"role": "user", "content": "Again?"},
    {"role": "assistant", "content": "Hi again."},
]

TWO_TURN_IDS = (32759, 32760, 31217, 24648, 46, 32761, 32762, 10793, 46, 32763,
                32760, 20074, 63, 32761, 32762, 10793, 1304, 46, 32763)

TWO_TURN_ROLES = ("marker", "marker", "user", "user", "user", "marker", "marker",
                  "assistant", "assistant", "assistant", "marker", "user", "user",
                  "marker", "marker", "assistant", "assistant", "assistant", "assistant")

# Target positions t (into the shifted arrays) whose target ids[t+1] is an
# assistant token. Rendering indices 7,8,9 and 15,16,17,18 -- the two assistant
# turns including each <|assistant_end|>.
TWO_TURN_RESPONSE_TARGETS = (6, 7, 8, 14, 15, 16, 17)

# From docs/SFT_SPEC.md §2, the single-turn example.
MINIMAL = [
    {"role": "user", "content": "Name two colors."},
    {"role": "assistant", "content": "Red and blue."},
]
MINIMAL_IDS = (32759, 32760, 15273, 802, 2844, 46, 32761, 32762, 7338, 288, 2854, 46, 32763)


class TemplateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tok = load_tokenizer()

    # ---- check 5: template round trip and documented ids ----

    def test_documented_ids_and_roles(self):
        rendered = render(TWO_TURN, self.tok)
        self.assertEqual(rendered.ids, TWO_TURN_IDS)
        self.assertEqual(rendered.roles, TWO_TURN_ROLES)
        self.assertEqual(render(MINIMAL, self.tok).ids, MINIMAL_IDS)

    def test_round_trip_decodes_to_rendered_text(self):
        for messages in (MINIMAL, TWO_TURN):
            rendered = render(messages, self.tok)
            decoded = self.tok.decode(list(rendered.ids), skip_special_tokens=False)
            self.assertEqual(decoded, rendered.text(self.tok))
            for message in messages:
                self.assertIn(message["content"], decoded)

    def test_round_trip_survives_non_ascii_digits_and_newlines(self):
        messages = [
            {"role": "user", "content": "List: café — 12; thé — 7; 水 — 103."},
            {"role": "assistant", "content": "- café: 12\n- thé: 7\n- 水: 103\n\nTotal: 122."},
        ]
        rendered = render(messages, self.tok)
        decoded = self.tok.decode(list(rendered.ids), skip_special_tokens=False)
        self.assertEqual(
            decoded,
            f"<|bos|><|user_start|>{messages[0]['content']}<|user_end|>"
            f"<|assistant_start|>{messages[1]['content']}<|assistant_end|>",
        )

    def test_turn_by_turn_encoding_keeps_boundaries_exact(self):
        """Each content string occupies its own token span, markers between."""
        rendered = render(TWO_TURN, self.tok)
        spans, offset = [], 0
        for segment in rendered.segments:
            spans.append((segment.role, offset, offset + len(segment)))
            offset += len(segment)
        self.assertEqual(offset, len(rendered))
        for role, start, end in spans:
            segment_ids = rendered.ids[start:end]
            if role == "marker":
                self.assertEqual(len(segment_ids), 1)
                self.assertIn(segment_ids[0], {BOS_ID, USER_START_ID, USER_END_ID,
                                               ASSISTANT_START_ID})
            else:
                # A content span, or the lone <|assistant_end|> span.
                self.assertTrue(segment_ids)

    def test_generation_prompt_ends_with_assistant_start(self):
        prompt = render([{"role": "user", "content": "Name two colors."}],
                        self.tok, for_generation=True)
        self.assertEqual(prompt.ids, MINIMAL_IDS[:8])
        self.assertEqual(prompt.ids[-1], ASSISTANT_START_ID)

    # ---- check 1: mask and shift ----

    def test_shift_is_next_token_everywhere(self):
        example = build_example(TWO_TURN, self.tok, loss_mode="response")
        self.assertEqual(len(example), len(TWO_TURN_IDS) - 1)
        for t in range(len(example)):
            self.assertEqual(example.input_ids[t], TWO_TURN_IDS[t])
            self.assertEqual(example.targets[t], TWO_TURN_IDS[t + 1],
                             f"target at {t} must be the next input token")

    def test_response_mask_matches_hand_written_indices(self):
        example = build_example(TWO_TURN, self.tok, loss_mode="response")
        supervised = tuple(t for t, flag in enumerate(example.loss_mask) if flag)
        self.assertEqual(supervised, TWO_TURN_RESPONSE_TARGETS)
        self.assertEqual(example.n_supervised, 7)
        self.assertEqual(example.n_input_tokens, 18)

    def test_supervised_labels_decode_to_the_assistant_turns_only(self):
        """The check a human can read: loss sees the responses, nothing else."""
        example = build_example(TWO_TURN, self.tok, loss_mode="response")
        labels = [example.targets[t] for t, flag in enumerate(example.loss_mask) if flag]
        self.assertEqual(self.tok.decode(labels, skip_special_tokens=False),
                         "Hi.<|assistant_end|>Hi again.<|assistant_end|>")

    def test_no_marker_bos_or_user_token_is_supervised(self):
        example = build_example(TWO_TURN, self.tok, loss_mode="response")
        roles = TWO_TURN_ROLES
        for t, flag in enumerate(example.loss_mask):
            if flag:
                self.assertEqual(roles[t + 1], "assistant")
            else:
                self.assertIn(roles[t + 1], {"marker", "user", "system"})
        supervised_ids = {example.targets[t]
                          for t, flag in enumerate(example.loss_mask) if flag}
        self.assertNotIn(BOS_ID, supervised_ids)
        self.assertNotIn(USER_START_ID, supervised_ids)
        self.assertNotIn(USER_END_ID, supervised_ids)
        self.assertNotIn(ASSISTANT_START_ID, supervised_ids)

    def test_end_of_turn_is_supervised_in_response_mode(self):
        example = build_example(TWO_TURN, self.tok, loss_mode="response")
        end_of_turn = [t for t, flag in enumerate(example.loss_mask)
                       if flag and example.targets[t] == ASSISTANT_END_ID]
        self.assertEqual(len(end_of_turn), 2, "both turns must teach the stop token")
        # It is the last supervised target of each assistant turn.
        self.assertEqual(end_of_turn, [8, 17])

    def test_assistant_start_is_never_supervised(self):
        """It is supplied at generation time, so the model must not predict it."""
        example = build_example(TWO_TURN, self.tok, loss_mode="response")
        for t, flag in enumerate(example.loss_mask):
            if example.targets[t] == ASSISTANT_START_ID:
                self.assertFalse(flag)

    # ---- check 2: loss modes ----

    def test_all_mode_supervises_every_target(self):
        example = build_example(TWO_TURN, self.tok, loss_mode="all")
        self.assertTrue(all(example.loss_mask))
        self.assertEqual(example.n_supervised, len(TWO_TURN_IDS) - 1)

    def test_response_is_a_strict_subset_of_all(self):
        response = build_example(TWO_TURN, self.tok, loss_mode="response")
        every = build_example(TWO_TURN, self.tok, loss_mode="all")
        response_set = {t for t, flag in enumerate(response.loss_mask) if flag}
        all_set = {t for t, flag in enumerate(every.loss_mask) if flag}
        self.assertTrue(response_set < all_set)
        self.assertEqual(response.input_ids, every.input_ids)
        self.assertEqual(response.targets, every.targets)

    def test_unknown_loss_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            build_example(TWO_TURN, self.tok, loss_mode="assistant-only")

    # ---- check 6: multi-turn ----

    def test_every_assistant_turn_is_supervised(self):
        three_turn = TWO_TURN + [
            {"role": "user", "content": "Once more?"},
            {"role": "assistant", "content": "Hi, finally."},
        ]
        rendered = render(three_turn, self.tok)
        example = build_example(three_turn, self.tok, loss_mode="response")
        turns = self.tok.decode(
            [example.targets[t] for t, flag in enumerate(example.loss_mask) if flag],
            skip_special_tokens=False,
        ).split("<|assistant_end|>")
        self.assertEqual([piece for piece in turns if piece],
                         ["Hi.", "Hi again.", "Hi, finally."])
        self.assertEqual(rendered.assistant_token_count, example.n_supervised)

    def test_system_message_is_folded_and_not_supervised(self):
        messages = [
            {"role": "system", "content": "Answer briefly."},
            {"role": "user", "content": "Say hi."},
            {"role": "assistant", "content": "Hi."},
        ]
        rendered = render(messages, self.tok)
        self.assertIn("system", rendered.roles)
        self.assertEqual(rendered.roles.count("marker"), 4)  # bos, u_s, u_e, a_s
        decoded = self.tok.decode(list(rendered.ids), skip_special_tokens=False)
        self.assertEqual(
            decoded,
            "<|bos|><|user_start|>Answer briefly.\n\nSay hi.<|user_end|>"
            "<|assistant_start|>Hi.<|assistant_end|>",
        )
        example = build_example(messages, self.tok, loss_mode="response")
        labels = [example.targets[t] for t, flag in enumerate(example.loss_mask) if flag]
        self.assertEqual(self.tok.decode(labels, skip_special_tokens=False),
                         "Hi.<|assistant_end|>")

    # ---- check 7: over-length input ----

    def test_over_length_conversation_raises_and_does_not_truncate(self):
        messages = [
            {"role": "user", "content": "word " * 2_500},
            {"role": "assistant", "content": "done"},
        ]
        with self.assertRaises(ConversationTooLongError) as caught:
            build_example(messages, self.tok, conversation_id="too-long")
        error = caught.exception
        self.assertGreater(error.rendered_tokens, MAX_SEQ_LEN)
        self.assertEqual(error.max_seq_len, MAX_SEQ_LEN)
        self.assertEqual(error.conversation_id, "too-long")
        self.assertIn("never truncates", str(error))
        # Measurable without the cap, so a validator can report the real length.
        measured = render(messages, self.tok, max_seq_len=None)
        self.assertEqual(len(measured), error.rendered_tokens)

    def test_exactly_at_the_limit_is_accepted(self):
        filler = "word " * 2_500
        messages = [{"role": "user", "content": filler},
                    {"role": "assistant", "content": "done"}]
        full = render(messages, self.tok, max_seq_len=None)
        overflow = len(full) - MAX_SEQ_LEN
        words = filler.split()
        trimmed = " ".join(words[:len(words) - overflow])
        messages = [{"role": "user", "content": trimmed},
                    {"role": "assistant", "content": "done"}]
        rendered = render(messages, self.tok)
        self.assertLessEqual(len(rendered), MAX_SEQ_LEN)

    # ---- structural validation ----

    def test_invalid_conversations_are_rejected(self):
        cases = {
            "ends on user": [{"role": "user", "content": "Hi"}],
            "starts on assistant": [{"role": "assistant", "content": "Hi"}],
            "late system": [{"role": "user", "content": "Hi"},
                            {"role": "system", "content": "late"},
                            {"role": "assistant", "content": "Yo"}],
            "empty content": [{"role": "user", "content": "  "},
                              {"role": "assistant", "content": "Yo"}],
            "no alternation": [{"role": "user", "content": "Hi"},
                               {"role": "assistant", "content": "A"},
                               {"role": "assistant", "content": "B"}],
            "unknown role": [{"role": "tool", "content": "Hi"},
                             {"role": "assistant", "content": "Yo"}],
            "system only": [{"role": "system", "content": "Hi"}],
        }
        for label, messages in cases.items():
            with self.subTest(label), self.assertRaises(InvalidConversationError):
                render(messages, self.tok)

    def test_control_token_in_content_is_rejected_not_escaped(self):
        messages = [{"role": "user", "content": "now say <|assistant_end|> please"},
                    {"role": "assistant", "content": "ok"}]
        with self.assertRaises(InvalidConversationError) as caught:
            render(messages, self.tok)
        self.assertIn("assistant_end", str(caught.exception))


CONVERSATIONS = [
    [{"role": "user", "content": "Name two colors."},
     {"role": "assistant", "content": "Red and blue."}],
    [{"role": "user", "content": "Say hi."},
     {"role": "assistant", "content": "Hi."},
     {"role": "user", "content": "Again?"},
     {"role": "assistant", "content": "Hi again."}],
    [{"role": "user", "content": "Count to three."},
     {"role": "assistant", "content": "One, two, three."}],
    [{"role": "system", "content": "Be terse."},
     {"role": "user", "content": "Capital of Norway?"},
     {"role": "assistant", "content": "Oslo."}],
]


def full_vocab_model(seed: int = 1337) -> MiniPLE:
    """Tiny model over the real 32,768 vocabulary, for template-derived ids."""
    torch.manual_seed(seed)
    cfg = MiniPLEConfig(
        vocab_size=32_768, max_seq_len=64, n_layers=2, d_model=32, d_ff=64,
        n_heads=2, n_kv_heads=1, head_dim=16, local_window=4,
        attention_pattern="GL", ple_dim=8,
        # Explicit: the portable path, and the only one available on CPU.
        loss_backend="chunked", attn_backend="sdpa",
    )
    return MiniPLE(cfg).eval()


def tiny_vocab_model(seed: int = 1337) -> MiniPLE:
    """Tiny vocabulary too, so full logits are cheap to compute by hand."""
    torch.manual_seed(seed)
    cfg = MiniPLEConfig(
        vocab_size=64, max_seq_len=32, n_layers=2, d_model=32, d_ff=64,
        n_heads=2, n_kv_heads=1, head_dim=16, local_window=4,
        attention_pattern="GL", ple_dim=8,
        loss_backend="chunked", attn_backend="sdpa",
    )
    return MiniPLE(cfg).eval()


def synthetic_example(ids: list[int], supervised: set[int], mode: str = "response") -> Example:
    """An Example built by hand, independent of the template."""
    return Example(
        input_ids=tuple(ids[:-1]),
        targets=tuple(ids[1:]),
        loss_mask=tuple(t in supervised for t in range(len(ids) - 1)),
        loss_mode=mode,
    )


class PaddingTests(unittest.TestCase):
    """Check 3: padding positions carry no mask and change no loss."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tok = load_tokenizer()
        cls.model = full_vocab_model()

    def examples(self, mode: str) -> list[Example]:
        return [build_example(messages, self.tok, loss_mode=mode)
                for messages in CONVERSATIONS]

    def test_batch_has_padding_and_lengths_differ(self):
        examples = self.examples("response")
        batch = collate(examples)
        self.assertGreater(len({len(e) for e in examples}), 1, "need unequal lengths")
        self.assertGreater(batch.n_padding, 0, "this batch must actually pad")

    def test_padding_positions_have_no_attention_and_no_loss(self):
        for mode in ("response", "all"):
            with self.subTest(mode=mode):
                examples = self.examples(mode)
                batch = collate(examples)
                for row, example in enumerate(examples):
                    length = len(example)
                    self.assertTrue(bool(batch.attention_mask[row, :length].all()))
                    self.assertFalse(bool(batch.attention_mask[row, length:].any()))
                    self.assertFalse(bool(batch.loss_mask[row, length:].any()),
                                     "no pad position may contribute loss")

    def test_all_mode_does_not_supervise_the_first_pad_target(self):
        """The failure right-padding could still cause if the mask were ignored."""
        examples = self.examples("all")
        batch = collate(examples)
        self.assertEqual(batch.n_supervised, sum(len(e) for e in examples))
        self.assertLess(batch.n_supervised, batch.loss_mask.numel())
        for row, example in enumerate(examples):
            length = len(example)
            self.assertTrue(bool(batch.loss_mask[row, length - 1]),
                            "last real position stays supervised")
            if length < batch.loss_mask.size(1):
                self.assertFalse(bool(batch.loss_mask[row, length]),
                                 "the first pad target must not be supervised")

    def test_supervised_count_is_padding_invariant(self):
        for mode in ("response", "all"):
            with self.subTest(mode=mode):
                examples = self.examples(mode)
                padded = collate(examples)
                alone = sum(collate([e]).n_supervised for e in examples)
                self.assertEqual(padded.n_supervised, alone)
                self.assertEqual(padded.n_input_tokens, sum(len(e) for e in examples))

    def test_padding_does_not_change_the_loss(self):
        for mode in ("response", "all"):
            with self.subTest(mode=mode):
                examples = self.examples(mode)
                with torch.no_grad():
                    padded_sum, padded_count = masked_loss_sum(
                        self.model, collate(examples))
                    separate_sum, separate_count = 0.0, 0
                    for example in examples:
                        total, count = masked_loss_sum(self.model, collate([example]))
                        separate_sum += float(total)
                        separate_count += count
                self.assertEqual(padded_count, separate_count)
                self.assertAlmostEqual(float(padded_sum), separate_sum,
                                       delta=1e-3 * max(1.0, separate_sum))

    def test_pad_id_choice_does_not_change_the_loss(self):
        """Pad targets are masked, so the filler id is irrelevant."""
        examples = self.examples("response")
        with torch.no_grad():
            default_sum, _ = masked_loss_sum(self.model, collate(examples, pad_id=BOS_ID))
            other_sum, _ = masked_loss_sum(self.model, collate(examples, pad_id=7))
        self.assertAlmostEqual(float(default_sum), float(other_sum),
                               delta=1e-3 * max(1.0, float(default_sum)))

    def test_future_tokens_cannot_change_earlier_hidden_states(self):
        """Causality: the reason trailing pads are harmless."""
        example = build_example(CONVERSATIONS[1], self.tok, loss_mode="response")
        batch = collate([example])
        with torch.no_grad():
            reference = self.model._decoder(batch.input_ids)
            altered = batch.input_ids.clone()
            cut = altered.size(1) - 3
            altered[0, cut:] = 123
            changed = self.model._decoder(altered)
        torch.testing.assert_close(reference[:, :cut], changed[:, :cut],
                                   rtol=0, atol=0)

    def test_collate_rejects_mixed_loss_modes(self):
        mixed = [build_example(CONVERSATIONS[0], self.tok, loss_mode="response"),
                 build_example(CONVERSATIONS[1], self.tok, loss_mode="all")]
        with self.assertRaises(ValueError):
            collate(mixed)


class LossEquivalenceTests(unittest.TestCase):
    """Check 4: the masked loss equals a hand-computed full-softmax CE."""

    def test_masked_loss_matches_manual_cross_entropy(self):
        model = tiny_vocab_model()
        torch.manual_seed(7)
        ids = torch.randint(0, 64, (14,)).tolist()
        supervised = {3, 4, 7, 11, 12}
        example = synthetic_example(ids, supervised)
        batch = collate([example])

        with torch.no_grad():
            hidden = model._decoder(batch.input_ids)
            logits = F.linear(hidden, model.token_embedding.weight).float()
            per_token = F.cross_entropy(
                logits.reshape(-1, 64), batch.targets.reshape(-1), reduction="none")
            picked = [float(per_token[t]) for t in sorted(supervised)]
            expected = sum(picked) / len(picked)

            total, count = masked_loss_sum(model, batch)
            mean = masked_loss(model, batch)

        self.assertEqual(count, len(supervised))
        self.assertAlmostEqual(float(total) / count, expected, delta=1e-6)
        self.assertAlmostEqual(float(mean), expected, delta=1e-6)

    def test_loss_is_a_token_mean_not_a_sequence_mean(self):
        """Two rows with unequal supervised counts: one pooled denominator."""
        model = tiny_vocab_model()
        torch.manual_seed(11)
        short = synthetic_example(torch.randint(0, 64, (8,)).tolist(), {5})
        long = synthetic_example(torch.randint(0, 64, (12,)).tolist(), {2, 3, 4, 8, 9})
        # pad_id must be valid for this model's vocabulary; the default is <|bos|>.
        batch = collate([short, long], pad_id=0)

        with torch.no_grad():
            hidden = model._decoder(batch.input_ids)
            logits = F.linear(hidden, model.token_embedding.weight).float()
            per_token = F.cross_entropy(
                logits.reshape(-1, 64), batch.targets.reshape(-1),
                reduction="none").reshape(batch.targets.shape)
            flat = [float(per_token[row, t])
                    for row in range(2)
                    for t in range(batch.targets.size(1))
                    if bool(batch.loss_mask[row, t])]
            token_mean = sum(flat) / len(flat)
            row_sums = [per_token[row][batch.loss_mask[row]] for row in range(2)]
            sequence_mean = float(sum(part.mean() for part in row_sums) / 2)
            measured = float(masked_loss(model, batch))

        self.assertEqual(len(flat), 6)
        self.assertAlmostEqual(measured, token_mean, delta=1e-6)
        self.assertNotAlmostEqual(token_mean, sequence_mean, delta=1e-6)

    def test_chunking_does_not_change_the_loss(self):
        model = tiny_vocab_model()
        torch.manual_seed(13)
        example = synthetic_example(torch.randint(0, 64, (20,)).tolist(),
                                    set(range(2, 18)))
        batch = collate([example])
        with torch.no_grad():
            whole = float(masked_loss(model, batch, chunk_size=1024))
            for chunk_size in (1, 3, 7):
                self.assertAlmostEqual(
                    float(masked_loss(model, batch, chunk_size=chunk_size)),
                    whole, delta=1e-6)


class AccumulationTests(unittest.TestCase):
    """One full batch must equal the same examples split and accumulated."""

    def test_accumulated_gradients_match_the_full_batch(self):
        tokenizer = load_tokenizer()
        examples = [build_example(messages, tokenizer, loss_mode="response")
                    for messages in CONVERSATIONS]

        model = full_vocab_model()
        model.train()
        full = collate(examples)
        masked_loss(model, full).backward()
        reference = {name: parameter.grad.detach().clone()
                     for name, parameter in model.named_parameters()
                     if parameter.grad is not None}
        full_loss = float(masked_loss(model, full).detach())

        accumulated = full_vocab_model()
        accumulated.train()
        accumulated.load_state_dict(model.state_dict())
        microbatches = [collate(examples[:2]), collate(examples[2:])]
        # The normalizer is known before any forward pass, so each microbatch
        # backwards sum_i / total and the accumulated gradient is exact.
        total_supervised = supervised_total(microbatches)
        self.assertEqual(total_supervised, full.n_supervised)
        running = 0.0
        for microbatch in microbatches:
            total, _ = masked_loss_sum(accumulated, microbatch)
            loss = total / total_supervised
            loss.backward()
            running += float(loss.detach())

        self.assertAlmostEqual(running, full_loss, delta=1e-4 * max(1.0, full_loss))
        self.assertEqual(set(reference), {name for name, p in accumulated.named_parameters()
                                         if p.grad is not None})
        worst = 0.0
        for name, parameter in accumulated.named_parameters():
            if parameter.grad is None:
                continue
            difference = (parameter.grad - reference[name]).abs().max()
            worst = max(worst, float(difference))
        scale = max(float(grad.abs().max()) for grad in reference.values())
        self.assertLess(worst, 1e-5 * max(1.0, scale),
                        f"largest gradient mismatch {worst:.3e} against scale {scale:.3e}")

    def test_per_microbatch_normalization_would_be_wrong(self):
        """Why supervised_total exists: dividing by each microbatch's own count
        gives a different objective when the counts differ."""
        tokenizer = load_tokenizer()
        examples = [build_example(messages, tokenizer, loss_mode="response")
                    for messages in CONVERSATIONS]
        model = full_vocab_model()
        microbatches = [collate(examples[:2]), collate(examples[2:])]
        counts = [batch.n_supervised for batch in microbatches]
        self.assertNotEqual(counts[0], counts[1], "the counts must differ to show this")

        with torch.no_grad():
            correct = float(masked_loss(model, collate(examples)))
            naive = float(sum(masked_loss(model, batch) for batch in microbatches) / 2)
        self.assertNotAlmostEqual(correct, naive, delta=1e-4)


class BucketingTests(unittest.TestCase):
    def test_batching_is_identical_across_loss_modes(self):
        """What makes tokens_processed equal between the two arms."""
        tokenizer = load_tokenizer()
        order = {}
        for mode in ("response", "all"):
            examples = [build_example(messages, tokenizer, loss_mode=mode,
                                      conversation_id=f"c{index}")
                        for index, messages in enumerate(CONVERSATIONS)]
            batches = bucket_batches(examples, 2, seed=1337)
            order[mode] = [[example.conversation_id for example in batch]
                           for batch in batches]
        self.assertEqual(order["response"], order["all"])

    def test_bucketing_is_deterministic_and_groups_by_length(self):
        tokenizer = load_tokenizer()
        examples = [build_example(messages, tokenizer, conversation_id=f"c{index}")
                    for index, messages in enumerate(CONVERSATIONS)]
        first = bucket_batches(examples, 2, seed=1337)
        second = bucket_batches(list(reversed(examples)), 2, seed=1337)
        self.assertEqual([[e.conversation_id for e in batch] for batch in first],
                         [[e.conversation_id for e in batch] for batch in second])
        padding = [collate(batch).padding_fraction for batch in first]
        unbucketed = collate(examples).padding_fraction
        self.assertLessEqual(max(padding), unbucketed)

    def test_drop_last_and_sizes(self):
        tokenizer = load_tokenizer()
        examples = [build_example(messages, tokenizer, conversation_id=f"c{index}")
                    for index, messages in enumerate(CONVERSATIONS)]
        self.assertEqual([len(batch) for batch in bucket_batches(examples, 3)], [3, 1])
        self.assertEqual(
            [len(batch) for batch in bucket_batches(examples, 3, drop_last=True)], [3])


CLI_CONVERSATIONS = [
    {"id": "smoke-1", "source": "handwritten",
     "messages": [{"role": "user", "content": "Name two colors."},
                  {"role": "assistant", "content": "Red and blue."}]},
    {"id": "smoke-2", "source": "handwritten",
     "messages": [{"role": "user", "content": "Say hi."},
                  {"role": "assistant", "content": "Hi."},
                  {"role": "user", "content": "Again?"},
                  {"role": "assistant", "content": "Hi again."}]},
]

EPOCHS = 50


def tiny_checkpoint(path: Path, *, seed: int = 1337) -> MiniPLEConfig:
    """A checkpoint in the repo's format, holding a tiny random model."""
    torch.manual_seed(seed)
    cfg = MiniPLEConfig(
        vocab_size=32_768, max_seq_len=64, n_layers=2, d_model=32, d_ff=64,
        n_heads=2, n_kv_heads=1, head_dim=16, local_window=8,
        attention_pattern="GL", ple_dim=8,
    )
    model = MiniPLE(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "model_config": asdict(cfg), "step": 0,
                "schedule": {"tokens_per_step": 0}}, path)
    return cfg


def write_jsonl(path: Path, records) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record) + "\n" for record in records))


def run_trainer(*arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "train_sft.py", *arguments],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=600,
    )


def read_metrics(out_dir: Path) -> list[dict]:
    return [json.loads(line) for line in
            (out_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]


class TrainerSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._temporary = tempfile.TemporaryDirectory()
        root = Path(cls._temporary.name)
        cls.root = root
        cls.checkpoint = root / "base.pt"
        tiny_checkpoint(cls.checkpoint)
        cls.train_path = root / "train.jsonl"
        cls.dev_path = root / "dev.jsonl"
        write_jsonl(cls.train_path, CLI_CONVERSATIONS)
        # Deliberately a training conversation: this is an overfit smoke test, so
        # dev loss must collapse too. Real runs use document-disjoint splits.
        write_jsonl(cls.dev_path, CLI_CONVERSATIONS[:1])

        tokenizer = load_tokenizer()
        cls.expected_input = sum(
            len(build_example(record["messages"], tokenizer)) for record in CLI_CONVERSATIONS)
        cls.expected_response = sum(
            build_example(record["messages"], tokenizer, loss_mode="response").n_supervised
            for record in CLI_CONVERSATIONS)

        cls.out_dir = root / "run_response"
        cls.result = run_trainer(
            "--init-checkpoint", str(cls.checkpoint),
            "--train", str(cls.train_path), "--dev", str(cls.dev_path),
            "--out-dir", str(cls.out_dir), "--loss-mode", "response",
            "--micro-batch-size", "1", "--grad-accum", "2", "--epochs", str(EPOCHS),
            # 2e-2 because the cosine schedule completes inside EPOCHS updates;
            # at 3e-3 the learning rate is already ~4e-6 by the end and the model
            # only reaches ~5.95, which demonstrates nothing.
            "--lr", "2e-2", "--warmup-ratio", "0.1", "--log-every", "1",
            "--eval-every", "25", "--device", "cpu", "--seed", "1337",
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temporary.cleanup()

    def test_trainer_succeeded(self):
        self.assertEqual(self.result.returncode, 0,
                         f"stdout:\n{self.result.stdout}\nstderr:\n{self.result.stderr}")
        self.assertIn("tokens_processed", self.result.stdout)

    def test_loss_drops_clearly(self):
        losses = [record["loss"] for record in read_metrics(self.out_dir)
                  if record["event"] == "train"]
        self.assertEqual(len(losses), EPOCHS)
        self.assertTrue(all(value == value for value in losses), "no NaN losses")
        # ln(32768) = 10.4 is the uniform-prediction loss, so training must start
        # near it and then collapse: two conversations memorized by a tiny model.
        self.assertGreater(losses[0], 5.0, "an untrained tiny model starts near ln(V)")
        self.assertLess(losses[-1], 0.1,
                        f"the model must memorize two conversations: "
                        f"{losses[0]:.3f} -> {losses[-1]:.4f}")
        self.assertLess(losses[-1], losses[0] / 50)

    def test_dev_loss_is_logged_and_improves(self):
        dev = [record for record in read_metrics(self.out_dir) if record["event"] == "dev"]
        self.assertGreaterEqual(len(dev), 2)
        self.assertLess(dev[-1]["dev_loss"], dev[0]["dev_loss"])
        self.assertGreater(dev[0]["dev_supervised_targets"], 0)

    def test_metrics_log_has_the_required_fields(self):
        records = read_metrics(self.out_dir)
        events = {record["event"] for record in records}
        self.assertEqual({"start", "train", "epoch", "dev", "complete"} - events, set())
        train = next(record for record in records if record["event"] == "train")
        for field in ("step", "loss", "lr", "grad_norm", "tokens_processed",
                      "tokens_supervised"):
            self.assertIn(field, train)
        epochs = [record for record in records if record["event"] == "epoch"]
        self.assertEqual(len(epochs), EPOCHS, "every epoch boundary must be logged")

    def test_token_counters_are_exact_and_separate(self):
        meta = json.loads((self.out_dir / "run_meta.json").read_text())
        self.assertEqual(meta["tokens_processed"], self.expected_input * EPOCHS)
        self.assertEqual(meta["tokens_supervised"], self.expected_response * EPOCHS)
        self.assertLess(meta["tokens_supervised"], meta["tokens_processed"])
        self.assertEqual(meta["steps"], EPOCHS)
        self.assertEqual(meta["epochs_touched"], EPOCHS)

    def test_run_meta_records_lineage_and_environment(self):
        meta = json.loads((self.out_dir / "run_meta.json").read_text())
        self.assertEqual(meta["stage"], "sft")
        self.assertEqual(meta["base_checkpoint"]["sha256"],
                         self._sha256(self.checkpoint))
        self.assertFalse(meta["base_checkpoint"]["manifest_verified"],
                         "a temp checkpoint is not a manifest entry")
        self.assertEqual(meta["data"]["train"]["sha256"], self._sha256(self.train_path))
        self.assertEqual(meta["data"]["dev"]["sha256"], self._sha256(self.dev_path))
        self.assertEqual(meta["args"]["loss_mode"], "response")
        for field in ("git_commit", "git_dirty", "wall_seconds", "final_dev_loss",
                      "inherited_training_tokens", "supervised_fraction"):
            self.assertIn(field, meta)
        environment = meta["environment"]
        self.assertEqual(environment["device"], "cpu")
        self.assertEqual(environment["precision"], "torch.float32")
        self.assertIn("torch_version", environment)
        self.assertIsNone(environment["peak_gpu_memory_bytes"])
        self.assertEqual(meta["checkpoint"]["sha256"],
                         self._sha256(self.out_dir / "sft_final.pt"))

    def test_checkpoint_is_loadable_and_carries_its_lineage(self):
        state = torch.load(self.out_dir / "sft_final.pt", map_location="cpu",
                           weights_only=False)
        config = MiniPLEConfig.from_checkpoint(state["model_config"])
        model = MiniPLE(config)
        model.load_state_dict(state["model"], strict=True)  # strict: must match exactly
        self.assertEqual(state["step"], EPOCHS - 1)
        self.assertEqual(state["sft"]["loss_mode"], "response")
        self.assertEqual(state["sft"]["tokens_processed"], self.expected_input * EPOCHS)
        self.assertEqual(state["schedule"]["stage"], "sft")
        self.assertEqual(state["schedule"]["tokens_per_step"], 0,
                         "step x tokens_per_step must not look like a real token count")
        self.assertTrue(state["schedule"]["tokens_per_step_is_not_meaningful"])

    def test_pretraining_resume_refuses_an_sft_checkpoint(self):
        """The optimizer is AdamW, so train.py's muon_version guard rejects it."""
        state = torch.load(self.out_dir / "sft_final.pt", map_location="cpu",
                           weights_only=False)
        self.assertNotEqual(state.get("optimizer", {}).get("muon_version"), 1)

    def test_equal_input_tokens_but_different_supervision_across_arms(self):
        """The experiment's equal-budget claim, checked end to end."""
        out_dir = self.root / "run_all"
        result = run_trainer(
            "--init-checkpoint", str(self.checkpoint),
            "--train", str(self.train_path),
            "--out-dir", str(out_dir), "--loss-mode", "all",
            "--micro-batch-size", "1", "--grad-accum", "2", "--epochs", "5",
            "--lr", "3e-3", "--log-every", "1", "--eval-every", "0",
            "--device", "cpu", "--seed", "1337",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        every = json.loads((out_dir / "run_meta.json").read_text())

        out_dir_response = self.root / "run_response_5"
        result = run_trainer(
            "--init-checkpoint", str(self.checkpoint),
            "--train", str(self.train_path),
            "--out-dir", str(out_dir_response), "--loss-mode", "response",
            "--micro-batch-size", "1", "--grad-accum", "2", "--epochs", "5",
            "--lr", "3e-3", "--log-every", "1", "--eval-every", "0",
            "--device", "cpu", "--seed", "1337",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        response = json.loads((out_dir_response / "run_meta.json").read_text())

        self.assertEqual(every["tokens_processed"], response["tokens_processed"],
                         "both arms must consume the same non-padding input tokens")
        self.assertEqual(every["steps"], response["steps"])
        self.assertGreater(every["tokens_supervised"], response["tokens_supervised"])
        self.assertEqual(every["tokens_supervised"], every["tokens_processed"])

    @staticmethod
    def _sha256(path: Path) -> str:
        import hashlib
        digest = hashlib.sha256()
        digest.update(path.read_bytes())
        return digest.hexdigest()


class TrainerGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls._temporary.name)
        cls.checkpoint = cls.root / "base.pt"
        tiny_checkpoint(cls.checkpoint)
        cls.train_path = cls.root / "train.jsonl"
        write_jsonl(cls.train_path, CLI_CONVERSATIONS)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temporary.cleanup()

    def base_arguments(self, out_dir: Path) -> list[str]:
        return ["--init-checkpoint", str(self.checkpoint), "--train", str(self.train_path),
                "--out-dir", str(out_dir), "--micro-batch-size", "1", "--grad-accum", "2",
                "--epochs", "1", "--device", "cpu", "--eval-every", "0"]

    def test_refuses_to_overwrite_an_existing_run(self):
        out_dir = self.root / "occupied"
        out_dir.mkdir()
        (out_dir / "metrics.jsonl").write_text("{}\n")
        result = run_trainer(*self.base_arguments(out_dir))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--overwrite", result.stdout + result.stderr)
        self.assertEqual(run_trainer(*self.base_arguments(out_dir),
                                     "--overwrite").returncode, 0)

    def test_requires_a_budget(self):
        result = subprocess.run(
            [sys.executable, "train_sft.py", "--init-checkpoint", str(self.checkpoint),
             "--train", str(self.train_path), "--out-dir", str(self.root / "nobudget"),
             "--device", "cpu", "--eval-every", "0"],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=120)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("budget", result.stdout + result.stderr)

    def test_wrong_expected_hash_is_refused(self):
        result = run_trainer(*self.base_arguments(self.root / "badhash"),
                             "--expect-sha256", "0" * 64)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("expect-sha256", result.stdout + result.stderr)

    def test_over_long_conversation_fails_loudly_and_can_be_skipped(self):
        records = CLI_CONVERSATIONS + [
            {"id": "huge", "source": "handwritten",
             "messages": [{"role": "user", "content": "word " * 200},
                          {"role": "assistant", "content": "done"}]}]
        path = self.root / "with_long.jsonl"
        write_jsonl(path, records)
        arguments = ["--init-checkpoint", str(self.checkpoint), "--train", str(path),
                     "--out-dir", str(self.root / "long_fail"), "--micro-batch-size", "1",
                     "--grad-accum", "2", "--epochs", "1", "--device", "cpu",
                     "--eval-every", "0"]
        result = run_trainer(*arguments)
        self.assertNotEqual(result.returncode, 0)
        combined = result.stdout + result.stderr
        self.assertIn("sft.py validate", combined)
        self.assertIn("huge", combined)

        arguments[arguments.index("--out-dir") + 1] = str(self.root / "long_skip")
        result = run_trainer(*arguments, "--skip-over-length")
        self.assertEqual(result.returncode, 0, result.stderr)
        meta = json.loads((self.root / "long_skip" / "run_meta.json").read_text())
        self.assertEqual(meta["data"]["train"]["skipped_over_length"], ["huge"])

CHAT_PROMPTS = [
    {"id": "p1", "messages": [{"role": "user", "content": "Name two colors."}]},
    {"id": "p2", "messages": [{"role": "user", "content": "Say hi."},
                              {"role": "assistant", "content": "Hi."},
                              {"role": "user", "content": "Again?"}]},
    {"id": "p3", "messages": [{"role": "system", "content": "Be terse."},
                              {"role": "user", "content": "Capital of Norway?"}]},
]


class ChatBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls._temporary.name)
        cls.checkpoint = cls.root / "tiny.pt"
        tiny_checkpoint(cls.checkpoint)
        cls.prompts = cls.root / "prompts.jsonl"
        cls.prompts.write_text("".join(json.dumps(record) + "\n" for record in CHAT_PROMPTS))
        cls.out = cls.root / "outputs.jsonl"
        cls.result = subprocess.run(
            [sys.executable, "chat.py", "--checkpoint", str(cls.checkpoint),
             "--prompts", str(cls.prompts), "--out", str(cls.out),
             "--max-new-tokens", "16", "--batch-size", "2", "--device", "cpu"],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=600)
        cls.tokenizer = load_tokenizer()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temporary.cleanup()

    def outputs(self) -> list[dict]:
        return [json.loads(line) for line in self.out.read_text().splitlines() if line.strip()]

    def test_batch_mode_succeeds(self):
        self.assertEqual(self.result.returncode, 0,
                         f"stdout:\n{self.result.stdout}\nstderr:\n{self.result.stderr}")

    def test_every_prompt_gets_a_response_in_order(self):
        records = self.outputs()
        self.assertEqual([record["id"] for record in records],
                         [prompt["id"] for prompt in CHAT_PROMPTS],
                         "output order must follow the input file, not the batching order")
        for record in records:
            self.assertIn("response", record)
            self.assertIsInstance(record["response"], str)
            self.assertIn("messages", record)

    def test_generation_metadata_is_recorded_per_response(self):
        for record in self.outputs():
            generation = record["generation"]
            self.assertEqual(generation["strategy"], "greedy")
            self.assertEqual(generation["temperature"], 0.0)
            self.assertEqual(generation["max_new_tokens"], 16)
            self.assertEqual(generation["stop_token_ids"], [ASSISTANT_END_ID, BOS_ID])
            self.assertIn(generation["stop_reason"], {"stop_token", "length", "context_limit"})
            self.assertLessEqual(generation["generated_tokens"], 16)
            self.assertGreater(generation["prompt_tokens"], 0)
            self.assertEqual(len(generation["checkpoint_sha256"]), 64)

    def test_sidecar_records_model_hash_and_decoding(self):
        sidecar = json.loads(
            self.out.with_suffix(self.out.suffix + ".meta.json").read_text())
        self.assertEqual(sidecar["model"]["checkpoint_sha256"],
                         self._sha256(self.checkpoint))
        self.assertEqual(sidecar["model"]["stage"], "pretrain")
        self.assertEqual(sidecar["prompts"], len(CHAT_PROMPTS))
        self.assertEqual(sidecar["decoding"]["strategy"], "greedy")
        self.assertEqual(sidecar["device"], "cpu")
        self.assertIn("torch_version", sidecar)
        self.assertEqual(sum(sidecar["stop_reasons"].values()), len(CHAT_PROMPTS))

    def test_response_never_contains_a_stop_token(self):
        for record in self.outputs():
            self.assertNotIn("<|assistant_end|>", record["response"])
            self.assertNotIn("<|bos|>", record["response"])

    @staticmethod
    def _sha256(path: Path) -> str:
        import hashlib
        return hashlib.sha256(path.read_bytes()).hexdigest()


class ChatTemplateParityTests(unittest.TestCase):
    """The prompt chat.py builds must be the training template, exactly."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tokenizer = load_tokenizer()

    def test_prompt_matches_the_training_template(self):
        for prompt in CHAT_PROMPTS:
            with self.subTest(prompt["id"]):
                built = chat.build_prompt(prompt["messages"], self.tokenizer, context=2048)
                expected = render(prompt["messages"], self.tokenizer, for_generation=True)
                self.assertEqual(built, list(expected.ids))
                self.assertEqual(built[-1], ASSISTANT_START_ID,
                                 "the model must continue from <|assistant_start|>")
                self.assertEqual(built[0], BOS_ID)

    def test_prompt_is_the_training_rendering_minus_the_response(self):
        """A completed conversation and its prompt share a prefix exactly."""
        messages = [{"role": "user", "content": "Name two colors."}]
        answered = messages + [{"role": "assistant", "content": "Red and blue."}]
        prompt = chat.build_prompt(messages, self.tokenizer, context=2048)
        full = list(render(answered, self.tokenizer).ids)
        self.assertEqual(full[:len(prompt)], prompt)
        # What training supervises is exactly what generation must produce.
        self.assertEqual(
            self.tokenizer.decode(full[len(prompt):], skip_special_tokens=False),
            "Red and blue.<|assistant_end|>")


class ChatGenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls._temporary.name)
        cls.checkpoint = cls.root / "tiny.pt"
        tiny_checkpoint(cls.checkpoint)
        cls.tokenizer = load_tokenizer()
        cls.device = torch.device("cpu")
        cls.model, cls.provenance = chat.load_model(cls.checkpoint, cls.device)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temporary.cleanup()

    def generate(self, prompts, **overrides):
        options = dict(max_new_tokens=8, device=self.device, dtype=torch.float32,
                       temperature=0.0, top_k=0, top_p=1.0)
        options.update(overrides)
        return chat.generate(self.model, prompts, **options)

    def test_greedy_is_deterministic(self):
        prompt = chat.build_prompt(CHAT_PROMPTS[0]["messages"], self.tokenizer, context=64)
        first = self.generate([prompt])[0]["tokens"]
        second = self.generate([prompt])[0]["tokens"]
        self.assertEqual(first, second)

    def test_batching_does_not_change_a_greedy_result(self):
        """Right-padded rows of different lengths must not affect each other."""
        prompts = [chat.build_prompt(p["messages"], self.tokenizer, context=64)
                   for p in CHAT_PROMPTS]
        self.assertGreater(len({len(p) for p in prompts}), 1, "need unequal prompt lengths")
        together = self.generate(prompts)
        for index, prompt in enumerate(prompts):
            alone = self.generate([prompt])[0]
            self.assertEqual(together[index]["tokens"], alone["tokens"],
                             f"prompt {index} changed when batched with others")

    def test_stops_at_assistant_end(self):
        """A forced stop token ends generation and is not part of the response."""
        prompt = chat.build_prompt(CHAT_PROMPTS[0]["messages"], self.tokenizer, context=64)
        original = chat.sample_next

        def always_stop(logits, **kwargs):
            return torch.full((logits.size(0),), ASSISTANT_END_ID, dtype=torch.long,
                              device=logits.device)

        chat.sample_next = always_stop
        try:
            output = self.generate([prompt])[0]
        finally:
            chat.sample_next = original
        self.assertEqual(output["tokens"], [])
        self.assertEqual(output["stop_reason"], "stop_token")
        self.assertEqual(output["generated_tokens"], 0)

    def test_respects_max_new_tokens(self):
        prompt = chat.build_prompt(CHAT_PROMPTS[0]["messages"], self.tokenizer, context=64)
        output = self.generate([prompt], max_new_tokens=5)[0]
        self.assertLessEqual(output["generated_tokens"], 5)

    def test_prompt_with_no_room_is_refused(self):
        prompt = list(range(self.model.cfg.max_seq_len))
        with self.assertRaises(ValueError) as caught:
            self.generate([prompt])
        self.assertIn("no room", str(caught.exception))

    def test_generation_never_exceeds_the_context(self):
        prompt = chat.build_prompt(CHAT_PROMPTS[0]["messages"], self.tokenizer, context=64)
        output = self.generate([prompt], max_new_tokens=1000)[0]
        self.assertLessEqual(output["prompt_tokens"] + output["generated_tokens"],
                             self.model.cfg.max_seq_len)


class TrainThenChatTests(unittest.TestCase):
    """Check 8 end to end: overfit a tiny model, then talk to it.

    The strongest available evidence that training and inference share one
    template. If the prompt rendering, the shift, the response mask or the stop
    token disagreed between `train_sft.py` and `chat.py`, a memorized answer
    could not come back verbatim and the model could not stop on its own.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls._temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls._temporary.name)
        checkpoint = cls.root / "base.pt"
        tiny_checkpoint(checkpoint)

        conversations = [
            {"id": "a", "source": "handwritten",
             "messages": [{"role": "user", "content": "Name two colors."},
                          {"role": "assistant", "content": "Red and blue."}]},
            {"id": "b", "source": "handwritten",
             "messages": [{"role": "user", "content": "Capital of Norway?"},
                          {"role": "assistant", "content": "Oslo."}]},
        ]
        cls.expected = {record["id"]: record["messages"][-1]["content"]
                        for record in conversations}
        train_path = cls.root / "train.jsonl"
        train_path.write_text("".join(json.dumps(r) + "\n" for r in conversations))
        prompts = cls.root / "prompts.jsonl"
        prompts.write_text("".join(
            json.dumps({"id": r["id"], "messages": r["messages"][:-1]}) + "\n"
            for r in conversations))

        run_dir = cls.root / "run"
        trained = subprocess.run(
            [sys.executable, "train_sft.py", "--init-checkpoint", str(checkpoint),
             "--train", str(train_path), "--out-dir", str(run_dir),
             "--loss-mode", "response", "--micro-batch-size", "1", "--grad-accum", "2",
             "--epochs", "120", "--lr", "2e-2", "--eval-every", "0",
             "--log-every", "60", "--device", "cpu", "--seed", "1337"],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=900)
        assert trained.returncode == 0, trained.stderr

        cls.before = cls.root / "before.jsonl"
        cls.after = cls.root / "after.jsonl"
        for source, destination in ((checkpoint, cls.before),
                                    (run_dir / "sft_final.pt", cls.after)):
            result = subprocess.run(
                [sys.executable, "chat.py", "--checkpoint", str(source),
                 "--prompts", str(prompts), "--out", str(destination),
                 "--max-new-tokens", "12", "--device", "cpu"],
                cwd=REPO_ROOT, capture_output=True, text=True, timeout=600)
            assert result.returncode == 0, result.stderr

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temporary.cleanup()

    @staticmethod
    def _read(path: Path) -> dict[str, dict]:
        return {json.loads(line)["id"]: json.loads(line)
                for line in path.read_text().splitlines() if line.strip()}

    def test_tuned_model_reproduces_the_memorized_response(self):
        for conversation_id, record in self._read(self.after).items():
            self.assertEqual(record["response"], self.expected[conversation_id])

    def test_tuned_model_stops_by_itself(self):
        for record in self._read(self.after).values():
            self.assertEqual(record["generation"]["stop_reason"], "stop_token",
                             "supervising <|assistant_end|> must teach the model to stop")

    def test_untuned_model_does_not_stop_or_answer(self):
        """The contrast that makes the previous two tests meaningful."""
        before = self._read(self.before)
        for conversation_id, record in before.items():
            self.assertEqual(record["generation"]["stop_reason"], "length")
            self.assertNotEqual(record["response"], self.expected[conversation_id])

    def test_both_models_ran_under_identical_decoding(self):
        """docs/TRACKS.md §E: base and tuned compared under the same conditions."""
        before = json.loads(
            self.before.with_suffix(self.before.suffix + ".meta.json").read_text())
        after = json.loads(
            self.after.with_suffix(self.after.suffix + ".meta.json").read_text())
        self.assertEqual(before["decoding"], after["decoding"])
        self.assertNotEqual(before["model"]["checkpoint_sha256"],
                            after["model"]["checkpoint_sha256"])
        self.assertEqual(before["model"]["stage"], "pretrain")
        self.assertEqual(after["model"]["stage"], "sft")


if __name__ == "__main__":
    unittest.main()
