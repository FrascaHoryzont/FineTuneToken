"""Dev assistant-token loss of a checkpoint, using train_sft's own dev_loss."""
import json, sys, time
from pathlib import Path
import torch
repo = Path.home() / "FineTuneToken"
sys.path.insert(0, str(repo))
import train_sft as T
from sft import MAX_SEQ_LEN, load_tokenizer

ckpt = Path(sys.argv[1]); mb = int(sys.argv[2]) if len(sys.argv) > 2 else 4
torch.manual_seed(1337)
torch.set_float32_matmul_precision("high")
device = T.choose_device("auto"); dtype = T.choose_dtype("auto", device)
model, _ = T.load_base_model(ckpt, device)
tok = load_tokenizer(); pad_id = tok.token_to_id("<|bos|>")
dev = T.ConversationSet(repo / "data/dev.jsonl", tok,
                        max_seq_len=min(MAX_SEQ_LEN, model.cfg.max_seq_len),
                        skip_over_length=False)
t = time.monotonic()
value, n = T.dev_loss(model, dev, micro_batch_size=mb, device=device, dtype=dtype,
                      pad_id=pad_id, chunk_size=2048)
out = {"checkpoint": str(ckpt), "checkpoint_sha256": T.sha256_file(ckpt),
       "dev_loss": value, "dev_supervised_targets": n, "micro_batch_size": mb,
       "dtype": str(dtype), "device": str(device), "seconds": time.monotonic() - t,
       "git_commit": T.git_commit(), "git_dirty": T.git_dirty(),
       "torch": torch.__version__}
print(json.dumps(out, indent=1))
