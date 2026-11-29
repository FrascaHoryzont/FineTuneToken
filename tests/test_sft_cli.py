"""`train_sft.py` and `chat.py` end to end on tiny randomly initialized models.

Check 8 of `docs/SFT_TASK_BRIEF.md` section 4, plus the base-versus-tuned parity
`docs/TRACKS.md` section E demands. The real CLIs run in a subprocess, so the
argument parsers, the update plan, the logs, the checkpoints and run_meta.json
are all exercised.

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
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import chat
from model import MiniPLE, MiniPLEConfig
from sft.collate import build_example
from sft.template import ASSISTANT_END_ID, ASSISTANT_START_ID, BOS_ID, load_tokenizer, render
CONVERSATIONS = [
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
        write_jsonl(cls.train_path, CONVERSATIONS)
        # Deliberately a training conversation: this is an overfit smoke test, so
        # dev loss must collapse too. Real runs use document-disjoint splits.
        write_jsonl(cls.dev_path, CONVERSATIONS[:1])

        tokenizer = load_tokenizer()
        cls.expected_input = sum(
            len(build_example(record["messages"], tokenizer)) for record in CONVERSATIONS)
        cls.expected_response = sum(
            build_example(record["messages"], tokenizer, loss_mode="response").n_supervised
            for record in CONVERSATIONS)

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
        write_jsonl(cls.train_path, CONVERSATIONS)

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
        records = CONVERSATIONS + [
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
        self.assertIn("validate_sft_data.py", combined)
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
