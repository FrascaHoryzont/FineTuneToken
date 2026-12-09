"""Stop-reason check: generate with chat.py's own code, report only counts.

Records which stop token ended each answer (<|assistant_end|> vs <|bos|>),
which chat.py folds together as "stop_token". Never prints response text.
"""
import json, random, statistics, sys
from pathlib import Path
repo = Path.home() / "FineTuneToken"
sys.path.insert(0, str(repo))
import chat
from sft import ASSISTANT_END_ID, BOS_ID, load_tokenizer

out_dir = repo / "runs/stopcheck"; out_dir.mkdir(parents=True, exist_ok=True)
N, SEED, MAX_NEW = 100, 1337, 512

# 1. Prompt file: a fixed random sample of dev, user turn only.
dev = [json.loads(l) for l in open(repo / "data/dev.jsonl", encoding="utf-8")]
sample = random.Random(SEED).sample(dev, N)
prompts = out_dir / "dev_prompts_100.jsonl"
with prompts.open("w", encoding="utf-8") as f:
    for r in sample:
        f.write(json.dumps({"id": r["id"], "messages": r["messages"][:1]}) + "\n")
tok = load_tokenizer()
ref_len = [len(tok.encode(r["messages"][1]["content"]).ids) for r in sample]

# 2. Capture the token that stopped each row, through chat.py's own loop.
captured, records = [], []
orig_sample, orig_generate = chat.sample_next, chat.generate
def sample_next(logits, **kw):
    t = orig_sample(logits, **kw); captured.append(t.tolist()); return t
def generate(model, prompts, **kw):
    captured.clear()
    outs = orig_generate(model, prompts, **kw)
    for row, o in enumerate(outs):
        sid = captured[o["generated_tokens"]][row] if o["stop_reason"] == "stop_token" else None
        records.append({"stop_reason": o["stop_reason"], "stop_id": sid,
                        "generated_tokens": o["generated_tokens"]})
    return outs
chat.sample_next, chat.generate = sample_next, generate

summary = {"prompts_file": str(prompts.relative_to(repo)), "n": N, "sample_seed": SEED,
           "max_new_tokens": MAX_NEW, "decoding": "greedy, chat.py defaults",
           "reference_tokens_median": statistics.median(ref_len),
           "reference_over_512": sum(x > MAX_NEW for x in ref_len), "models": {}}
for name, ckpt in [("base", "baselines/50b/final_l3_mix.pt"),
                   ("response_lr5e-5", "runs/sweep_response_lr5e-5/sft_final.pt"),
                   ("all_lr5e-5", "runs/sweep_all_lr5e-5/sft_final.pt")]:
    records.clear()
    code = chat.main(["--checkpoint", ckpt, "--prompts", str(prompts),
                      "--out", str(out_dir / f"{name}.jsonl"),
                      "--max-new-tokens", str(MAX_NEW), "--batch-size", "16",
                      "--device", "auto", "--seed", str(SEED)])
    assert code == 0 and len(records) == N
    g = [r["generated_tokens"] for r in records]
    s = {"assistant_end": sum(r["stop_id"] == ASSISTANT_END_ID for r in records),
         "bos": sum(r["stop_id"] == BOS_ID for r in records),
         "length": sum(r["stop_reason"] == "length" for r in records),
         "context_limit": sum(r["stop_reason"] == "context_limit" for r in records),
         "generated_tokens_median": statistics.median(g),
         "generated_tokens_mean": round(statistics.mean(g), 1)}
    summary["models"][name] = s
    print("SUMMARY", name, json.dumps(s), flush=True)
(out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
print(json.dumps({k: v for k, v in summary.items() if k != "models"}))
