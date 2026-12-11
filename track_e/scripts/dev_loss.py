"""Dev assistant-token loss of any MiniPLE checkpoint, without training.

Uses `train_sft.dev_loss` itself, so the number is the same quantity the
trainer logs (checked: it reproduces a trained run's final dev loss exactly).

    python track_e/scripts/dev_loss.py baselines/50b/final_l3_mix.pt \
        --out runs/base_dev_loss.json
"""
import argparse, json, sys, time
from pathlib import Path
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import train_sft as T  # noqa: E402
from sft import MAX_SEQ_LEN, load_tokenizer  # noqa: E402

p = argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("checkpoint", type=Path)
p.add_argument("--dev", type=Path, default=REPO / "data/dev.jsonl")
p.add_argument("--micro-batch-size", type=int, default=4)
p.add_argument("--out", type=Path, default=None, help="Also write the result here")
a = p.parse_args()

torch.manual_seed(1337)
torch.set_float32_matmul_precision("high")
device = T.choose_device("auto")
dtype = T.choose_dtype("auto", device)
model, _ = T.load_base_model(a.checkpoint, device)
tok = load_tokenizer()
dev = T.ConversationSet(a.dev, tok, max_seq_len=min(MAX_SEQ_LEN, model.cfg.max_seq_len),
                        skip_over_length=False)
start = time.monotonic()
value, n = T.dev_loss(model, dev, micro_batch_size=a.micro_batch_size, device=device,
                      dtype=dtype, pad_id=tok.token_to_id("<|bos|>"), chunk_size=2048)
result = {"checkpoint": str(a.checkpoint), "checkpoint_sha256": T.sha256_file(a.checkpoint),
          "dev_loss": value, "dev_supervised_targets": n,
          "micro_batch_size": a.micro_batch_size, "dtype": str(dtype), "device": str(device),
          "seconds": time.monotonic() - start, "git_commit": T.git_commit(),
          "git_dirty": T.git_dirty(), "torch": torch.__version__}
text = json.dumps(result, indent=1)
print(text)
if a.out:
    a.out.write_text(text + "\n")
