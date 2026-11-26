"""`chat.py` on a tiny model: template parity, stop tokens, batch output.

Completes check 8 of `docs/SFT_TASK_BRIEF.md` §4 (its `chat.py` half) and checks
the parity `docs/TRACKS.md` §E demands: base and tuned models must be prompted
and decoded identically.

CPU only. Never loads the 146.5M base checkpoint.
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

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import chat
from model import MiniPLE, MiniPLEConfig
from sft.template import ASSISTANT_END_ID, ASSISTANT_START_ID, BOS_ID, load_tokenizer, render

PROMPTS = [
    {"id": "p1", "messages": [{"role": "user", "content": "Name two colors."}]},
    {"id": "p2", "messages": [{"role": "user", "content": "Say hi."},
                              {"role": "assistant", "content": "Hi."},
                              {"role": "user", "content": "Again?"}]},
    {"id": "p3", "messages": [{"role": "system", "content": "Be terse."},
                              {"role": "user", "content": "Capital of Norway?"}]},
]


def tiny_checkpoint(path: Path, *, seed: int = 1337) -> MiniPLEConfig:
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


class ChatBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls._temporary.name)
        cls.checkpoint = cls.root / "tiny.pt"
        tiny_checkpoint(cls.checkpoint)
        cls.prompts = cls.root / "prompts.jsonl"
        cls.prompts.write_text("".join(json.dumps(record) + "\n" for record in PROMPTS))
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
                         [prompt["id"] for prompt in PROMPTS],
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
        self.assertEqual(sidecar["prompts"], len(PROMPTS))
        self.assertEqual(sidecar["decoding"]["strategy"], "greedy")
        self.assertEqual(sidecar["device"], "cpu")
        self.assertIn("torch_version", sidecar)
        self.assertEqual(sum(sidecar["stop_reasons"].values()), len(PROMPTS))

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
        for prompt in PROMPTS:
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
        prompt = chat.build_prompt(PROMPTS[0]["messages"], self.tokenizer, context=64)
        first = self.generate([prompt])[0]["tokens"]
        second = self.generate([prompt])[0]["tokens"]
        self.assertEqual(first, second)

    def test_batching_does_not_change_a_greedy_result(self):
        """Right-padded rows of different lengths must not affect each other."""
        prompts = [chat.build_prompt(p["messages"], self.tokenizer, context=64)
                   for p in PROMPTS]
        self.assertGreater(len({len(p) for p in prompts}), 1, "need unequal prompt lengths")
        together = self.generate(prompts)
        for index, prompt in enumerate(prompts):
            alone = self.generate([prompt])[0]
            self.assertEqual(together[index]["tokens"], alone["tokens"],
                             f"prompt {index} changed when batched with others")

    def test_stops_at_assistant_end(self):
        """A forced stop token ends generation and is not part of the response."""
        prompt = chat.build_prompt(PROMPTS[0]["messages"], self.tokenizer, context=64)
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
        prompt = chat.build_prompt(PROMPTS[0]["messages"], self.tokenizer, context=64)
        output = self.generate([prompt], max_new_tokens=5)[0]
        self.assertLessEqual(output["generated_tokens"], 5)

    def test_prompt_with_no_room_is_refused(self):
        prompt = list(range(self.model.cfg.max_seq_len))
        with self.assertRaises(ValueError) as caught:
            self.generate([prompt])
        self.assertIn("no room", str(caught.exception))

    def test_generation_never_exceeds_the_context(self):
        prompt = chat.build_prompt(PROMPTS[0]["messages"], self.tokenizer, context=64)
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
