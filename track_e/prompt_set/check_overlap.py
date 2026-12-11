"""Check that no prompt of the set appears in the SFT data (train/dev/test).

Flags a prompt if a user turn matches an SFT message exactly (after
lower-casing and removing punctuation), or shares any 8-word sequence with one.

    python track_e/prompt_set/check_overlap.py
"""
import json, re, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PROMPTS = Path(__file__).resolve().parent / "prompts.jsonl"


def words(s):
    return re.sub(r"[^a-z0-9 ]", " ", s.lower()).split()


def grams(s, n=8):
    w = words(s)
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


texts = [m["content"] for split in ("train", "dev", "test")
         for line in (REPO / f"data/{split}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()
         for m in json.loads(line)["messages"]]
exact = {" ".join(words(t)) for t in texts}
seen = set().union(*(grams(t) for t in texts))
items = [json.loads(l) for l in PROMPTS.read_text(encoding="utf-8").splitlines() if l.strip()]
hits = 0
for item in items:
    turns = [m["content"] for m in item["messages"] if m["role"] == "user"]
    same = [t for t in turns if " ".join(words(t)) in exact]
    shared = set().union(*(grams(t) for t in turns)) & seen
    if same or shared:
        hits += 1
        print(f"{item['id']}: exact={bool(same)} shared 8-grams={len(shared)}")
print(f"{len(items)} prompts checked, {hits} overlap with the SFT data")
sys.exit(1 if hits else 0)
