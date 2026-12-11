"""Do the four retention benchmarks appear in our SFT data (Dolly) or in the oasst2 probe?

Read-only. Same evaluation splits and revisions as scripts/evaluate.py.
Two checks per benchmark item:
  * 13-gram: any 13-word sequence of the item text shared with an SFT message
    (the usual contamination test; needs items of 13+ words);
  * exact: the question/context alone equals an SFT user message after
    lower-casing and removing punctuation (catches short items).
"""
import json, re, sys
from pathlib import Path
from datasets import load_dataset

REPO = Path.home() / "FineTuneToken"
PROBE = Path.home() / "oasst2_probe/oasst2_en_top1.jsonl"


def words(s): return re.sub(r"[^a-z0-9 ]", " ", s.lower()).split()
def grams(s, n=13): w = words(s); return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def corpus(paths):
    g, exact, texts = set(), set(), []
    for p in paths:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if line.strip():
                for m in json.loads(line)["messages"]:
                    g |= grams(m["content"]); texts.append(m["content"])
                    if m["role"] == "user":
                        exact.add(" ".join(words(m["content"])))
    return g, exact, texts


sources = {"dolly": [REPO / f"data/{s}.jsonl" for s in ("train", "dev", "test")]}
if PROBE.exists():
    sources["oasst2_probe"] = [PROBE]
indexes = {k: corpus(v) for k, v in sources.items()}

items = []
hs = load_dataset("Rowan/hellaswag", revision="218ec52e09a7e7462a5400043bb9a69a41d06b76", split="validation")
for i, r in enumerate(hs):
    items.append(("hellaswag", i, r["ctx"], r["ctx"] + " " + " ".join(r["endings"])))
pq = load_dataset("baber/piqa", revision="142f6d7367fd9877f0fb3b5734ea6a545f54cdd1", split="validation")
for i, r in enumerate(pq):
    items.append(("piqa", i, r["goal"], r["goal"] + " " + r["sol1"] + " " + r["sol2"]))
for cfg, name in (("ARC-Easy", "arc_easy"), ("ARC-Challenge", "arc_challenge")):
    arc = load_dataset("allenai/ai2_arc", cfg, revision="210d026faf9955653af8916fad021475a3f00453", split="test")
    for i, r in enumerate(arc):
        items.append((name, i, r["question"], r["question"] + " " + " ".join(r["choices"]["text"])))

counts = {}
hits = []
for bench, i, question, full in items:
    c = counts.setdefault(bench, {"items": 0})
    c["items"] += 1
    for src, (g, exact, _) in indexes.items():
        shared = grams(full) & g
        is_exact = " ".join(words(question)) in exact
        if shared:
            c[f"{src}: shared 13-gram"] = c.get(f"{src}: shared 13-gram", 0) + 1
        if is_exact:
            c[f"{src}: exact question"] = c.get(f"{src}: exact question", 0) + 1
        if shared or is_exact:
            hits.append({"bench": bench, "index": i, "source": src, "exact": is_exact,
                         "shared_13grams": len(shared), "question": question[:160],
                         "example_shared": sorted(shared)[:2]})
print(json.dumps(counts, indent=1))
out = REPO / "runs/benchmark_contamination.json"
out.write_text(json.dumps({"counts": counts, "hits": hits}, indent=1) + "\n", encoding="utf-8")
print("hits:", len(hits), "->", out)
for h in hits[:40]:
    print(h["bench"], h["index"], h["source"], "exact" if h["exact"] else f"{h['shared_13grams']} x 13g", "|", h["question"][:110], "|", h["example_shared"][:1])
