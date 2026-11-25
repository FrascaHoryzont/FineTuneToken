"""Padding, the masked loss, and gradient accumulation.

Covers checks 3 and 4 of `docs/SFT_TASK_BRIEF.md` §4, plus the accumulation
equivalence `docs/CODE_GUIDE.md` asks for when batch geometry changes. CPU only,
tiny randomly initialized models, fixed seeds.
"""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model import MiniPLE, MiniPLEConfig
from sft.collate import (
    Example,
    build_example,
    bucket_batches,
    collate,
    masked_loss,
    masked_loss_sum,
    supervised_total,
)
from sft.template import BOS_ID, load_tokenizer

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


if __name__ == "__main__":
    unittest.main()
