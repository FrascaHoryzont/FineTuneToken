"""Score chat.py outputs on the Track E prompt set with its written rules.

Every rule is automatic, so nobody has to read or judge the answers, and the
score cannot depend on knowing which model wrote them. Never prints responses.

    python track_e/prompt_set/score_prompts.py runs/prompt_set/base/outputs.jsonl \
        --out runs/prompt_set/base/scores.json

An item passes only if all its checks pass (primary metric: share of items
passed). Each item pairs a correctness check with a length cap, so an answer
that rambles until the token limit cannot pass by mentioning the right word by
chance.
"""
import argparse, collections, hashlib, json, re, sys
from pathlib import Path

from lm_eval.tasks.ifeval import instructions_util as U

HERE = Path(__file__).resolve().parent
PROMPTS = HERE / "prompts.jsonl"
FROZEN_SHA256 = "fe06d624705ff9598b08111be04fe3734a17acc9a48c0dd4fb7da137612deb16"
PROTOCOL = {"strategy": "greedy", "max_new_tokens": 512}
BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+\S")


def term(word, whole=True):
    """Case-insensitive match of `word`, not inside a longer word."""
    end = r"(?!\w)" if whole else ""
    return re.compile(r"(?<!\w)" + re.escape(word) + end, re.IGNORECASE)


def has(text, word):
    return bool(term(word).search(text))


def check(c, text):
    t = c["type"]
    if not text.strip():
        return False
    if t == "contains_any":
        return any(has(text, w) for w in c["options"])
    if t == "contains_all":
        return all(has(text, w) for w in c["options"])
    if t == "contains_none":
        return not any(has(text, w) for w in c["options"])
    if t == "contains_at_least":
        return sum(has(text, w) for w in c["options"]) >= c["n"]
    if t == "contains_text":
        return c["text"].lower() in text.lower()
    if t == "max_words":
        return 1 <= U.count_words(text) <= c["n"]
    if t == "max_sentences":
        return 1 <= U.count_sentences(text) <= c["n"]
    if t == "max_lines":
        return 1 <= len([l for l in text.splitlines() if l.strip()]) <= c["n"]
    if t == "bullets":
        return sum(bool(BULLET.match(l)) for l in text.splitlines()) == c["n"]
    if t == "in_order":  # every word present, first occurrences in this order
        found = [term(w).search(text) for w in c["options"]]
        if not all(found):
            return False
        starts = [m.start() for m in found]
        return starts == sorted(starts)
    if t == "line_pairs":  # each (item, label) pair appears together on one line
        lines = text.splitlines()
        return all(any(has(l, a) and term(b, whole=False).search(l) for l in lines)
                   for a, b in c["pairs"])
    raise ValueError(f"unknown check type {t!r}")


def load_items(path=PROMPTS):
    data = Path(path).read_bytes()
    if FROZEN_SHA256 and hashlib.sha256(data).hexdigest() != FROZEN_SHA256:
        raise SystemExit(f"{path} is not the frozen prompt set")
    return [json.loads(l) for l in data.decode("utf-8").splitlines() if l.strip()]


def score(items, responses):
    if set(responses) != {i["id"] for i in items}:
        raise SystemExit("outputs do not cover exactly the prompt set")
    per_item, by_cat, checks_total, checks_passed = [], collections.defaultdict(list), 0, 0
    for item in items:
        text = responses[item["id"]]
        results = [check(c, text) for c in item["checks"]]
        passed = all(results)
        per_item.append({"id": item["id"], "category": item["category"], "passed": passed,
                         "checks": results, "words": U.count_words(text) if text.strip() else 0})
        by_cat[item["category"]].append(passed)
        checks_total += len(results); checks_passed += sum(results)
    return {"items": len(items), "item_pass_rate": sum(p["passed"] for p in per_item) / len(items),
            "check_pass_rate": checks_passed / checks_total,
            "by_category": {k: sum(v) / len(v) for k, v in sorted(by_cat.items())},
            "median_words": sorted(p["words"] for p in per_item)[len(per_item) // 2],
            "per_item": per_item}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("outputs", type=Path, help="chat.py --out file")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)
    items = load_items()
    ref = {i["id"]: i for i in items}
    records = [json.loads(l) for l in a.outputs.read_text(encoding="utf-8").splitlines() if l.strip()]
    for rec in records:
        i = ref.get(rec.get("id"))
        if i is None or rec.get("messages") != i["messages"] or rec.get("checks") != i["checks"]:
            raise SystemExit(f"record {rec.get('id')!r} does not match the prompt set")
        for key, value in PROTOCOL.items():
            if rec.get("generation", {}).get(key) != value:
                raise SystemExit(f"record {rec['id']}: decoding {key} differs from the protocol")
    report = score(items, {r["id"]: r["response"] for r in records})
    report["stop_reasons"] = dict(collections.Counter(r["generation"]["stop_reason"] for r in records))
    report["checkpoint_sha256"] = records[0]["generation"].get("checkpoint_sha256")
    report["prompts_sha256"] = hashlib.sha256(PROMPTS.read_bytes()).hexdigest()
    print(json.dumps({k: v for k, v in report.items() if k != "per_item"}, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
