"""End-to-end `train_sft.py` on a tiny randomly initialized model.

Check 8 of `docs/SFT_TASK_BRIEF.md` §4 (the training half; the `chat.py` half
arrives with step 5). Runs the real CLI in a subprocess so the argument parser,
the plan, the logs, the checkpoint and `run_meta.json` are all exercised.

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

from model import MiniPLE, MiniPLEConfig
from sft.collate import build_example
from sft.template import load_tokenizer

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


def write_tiny_checkpoint(path: Path) -> MiniPLEConfig:
    """A checkpoint in the repo's format, holding a tiny random model."""
    torch.manual_seed(1337)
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
        write_tiny_checkpoint(cls.checkpoint)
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
        write_tiny_checkpoint(cls.checkpoint)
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


if __name__ == "__main__":
    unittest.main()
