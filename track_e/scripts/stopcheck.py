"""Does the model learn to end its answer? Counts only; prints no response text.

Generates with `chat.py`'s own code and settings (greedy, 512 new tokens) on a
fixed random sample of dev prompts (user turn only), for each checkpoint.
`chat.py` reports `stop_token` for both `<|assistant_end|>` and `<|bos|>`; this
script also records which of the two ended each answer, because only
`<|assistant_end|>` means the model learned the chat template's stop.

    python track_e/scripts/stopcheck.py            # base + response/all @ 5e-5

Writes runs/stopcheck/: the prompt sample, chat.py's outputs and sidecars
(responses are not read here), and summary.json.
"""
import argparse, json, random, statistics, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import chat  # noqa: E402
from sft import ASSISTANT_END_ID, BOS_ID, load_tokenizer  # noqa: E402

DEFAULT = ["base=baselines/50b/final_l3_mix.pt",
           "response_lr5e-5=runs/sweep_response_lr5e-5/sft_final.pt",
           "all_lr5e-5=runs/sweep_all_lr5e-5/sft_final.pt"]
p = argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("models", nargs="*", default=DEFAULT, help="NAME=CHECKPOINT ...")
p.add_argument("--n", type=int, default=100)
p.add_argument("--seed", type=int, default=1337)
p.add_argument("--max-new-tokens", type=int, default=512)
p.add_argument("--batch-size", type=int, default=16)
p.add_argument("--out-dir", type=Path, default=REPO / "runs/stopcheck")
a = p.parse_args()
a.out_dir.mkdir(parents=True, exist_ok=True)

dev = [json.loads(line) for line in open(REPO / "data/dev.jsonl", encoding="utf-8")]
sample = random.Random(a.seed).sample(dev, a.n)
prompts = a.out_dir / f"dev_prompts_{a.n}.jsonl"
with prompts.open("w", encoding="utf-8") as f:
    for r in sample:
        f.write(json.dumps({"id": r["id"], "messages": r["messages"][:1]}) + "\n")
tok = load_tokenizer()
ref_len = [len(tok.encode(r["messages"][1]["content"]).ids) for r in sample]

# Record the token that stopped each row, from inside chat.py's own loop.
captured, records = [], []
orig_sample, orig_generate = chat.sample_next, chat.generate


def sample_next(logits, **kw):
    t = orig_sample(logits, **kw)
    captured.append(t.tolist())
    return t


def generate(model, batch, **kw):
    captured.clear()
    outs = orig_generate(model, batch, **kw)
    for row, o in enumerate(outs):
        stop_id = captured[o["generated_tokens"]][row] if o["stop_reason"] == "stop_token" else None
        records.append({"stop_reason": o["stop_reason"], "stop_id": stop_id,
                        "generated_tokens": o["generated_tokens"]})
    return outs


chat.sample_next, chat.generate = sample_next, generate

try:
    prompts_name = str(prompts.resolve().relative_to(REPO))
except ValueError:  # --out-dir outside the repo
    prompts_name = str(prompts)
summary = {"prompts_file": prompts_name, "n": a.n, "sample_seed": a.seed,
           "max_new_tokens": a.max_new_tokens, "decoding": "greedy, chat.py defaults",
           "reference_tokens_median": statistics.median(ref_len),
           "reference_over_max_new_tokens": sum(x > a.max_new_tokens for x in ref_len),
           "models": {}}
for spec in a.models:
    name, ckpt = spec.split("=", 1)
    records.clear()
    code = chat.main(["--checkpoint", ckpt, "--prompts", str(prompts),
                      "--out", str(a.out_dir / f"{name}.jsonl"),
                      "--max-new-tokens", str(a.max_new_tokens),
                      "--batch-size", str(a.batch_size), "--device", "auto",
                      "--seed", str(a.seed)])
    assert code == 0 and len(records) == a.n
    g = [r["generated_tokens"] for r in records]
    s = {"checkpoint": ckpt,
         "assistant_end": sum(r["stop_id"] == ASSISTANT_END_ID for r in records),
         "bos": sum(r["stop_id"] == BOS_ID for r in records),
         "length": sum(r["stop_reason"] == "length" for r in records),
         "context_limit": sum(r["stop_reason"] == "context_limit" for r in records),
         "generated_tokens_median": statistics.median(g),
         "generated_tokens_mean": round(statistics.mean(g), 1)}
    summary["models"][name] = s
    print("SUMMARY", name, json.dumps(s), flush=True)
(a.out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
print(json.dumps({k: v for k, v in summary.items() if k != "models"}))
