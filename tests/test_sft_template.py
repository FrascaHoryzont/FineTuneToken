"""Chat template, loss masks and the next-token shift.

Covers checks 1, 2, 5, 6 and 7 of `docs/SFT_TASK_BRIEF.md` §4. CPU only, no
network: the frozen tokenizer is in the Git checkout.

Expected ids, roles and supervised indices below are written out as literals,
not derived by calling the code under test, so a reviewer can check them by eye
against the table in `docs/SFT_SPEC.md` §2.
"""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sft.collate import build_example
from sft.template import (
    ASSISTANT_END_ID,
    ASSISTANT_START_ID,
    BOS_ID,
    ConversationTooLongError,
    InvalidConversationError,
    MAX_SEQ_LEN,
    USER_END_ID,
    USER_START_ID,
    load_tokenizer,
    render,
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


if __name__ == "__main__":
    unittest.main()
