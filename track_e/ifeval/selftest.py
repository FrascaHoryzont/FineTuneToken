"""Self-test of the IFEval scorer with hand-written responses (no model needed).

    python track_e/ifeval/selftest.py
"""
import json, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score_ifeval as S  # noqa: E402

subset = S.load_subset()
single = {}
for r in subset:  # prompts carrying exactly one instruction, first of each type
    if len(r["instruction_id_list"]) == 1:
        single.setdefault(r["instruction_id_list"][0], r)

CASES = [  # (instruction, response, expected strict)
    ("punctuation:no_comma", "Cats sleep a lot and they purr", True),
    ("punctuation:no_comma", "Cats sleep, purr, and eat", False),
    ("change_case:english_lowercase", "everything here is lowercase.", True),
    ("change_case:english_lowercase", "This Has Capitals.", False),
    ("change_case:english_capital", "EVERYTHING HERE IS UPPERCASE.", True),
    ("change_case:english_capital", "not uppercase at all.", False),
    ("detectable_format:json_format", '{"answer": "yes"}', True),
    ("detectable_format:json_format", "answer: yes", False),
    ("startend:quotation", '"Wrapped in quotes."', True),
    ("startend:quotation", "No quotes here.", False),
]
failures, ran = [], 0
for iid, response, expected in CASES:
    r = single.get(iid)
    if r is None:
        print(f"skip {iid}: no single-instruction prompt in the subset"); continue
    resp = {x["id"]: "" for x in subset}
    resp[r["id"]] = response
    got = S.score(subset, resp)["per_prompt"]
    got = next(p for p in got if p["id"] == r["id"])["prompt_level_strict_acc"]
    ran += 1
    if got != expected:
        failures.append((iid, response, expected, got))

# Empty answers fail every instruction, strict and loose.
empty = S.score(subset, {x["id"]: "" for x in subset})
assert all(empty[m] == 0 for m in S.METRICS), "empty responses must score 0"
assert empty["prompts"] == 525 and empty["instructions"] == 803

# The CLI refuses incomplete outputs and wrong decoding.
with tempfile.TemporaryDirectory() as tmp:
    gen = {"stop_reason": "stop_token", "strategy": "greedy", "max_new_tokens": 512}
    good = Path(tmp, "good.jsonl"); bad = Path(tmp, "bad.jsonl"); wrong = Path(tmp, "wrong.jsonl")
    good.write_text("".join(json.dumps({**x, "response": "", "generation": gen}) + "\n" for x in subset))
    bad.write_text("".join(json.dumps({**x, "response": "", "generation": gen}) + "\n" for x in subset[:-1]))
    wrong.write_text("".join(json.dumps({**x, "response": "", "generation": {**gen, "max_new_tokens": 1280}}) + "\n" for x in subset))
    assert S.main([str(good)]) == 0
    for f in (bad, wrong):
        try:
            S.main([str(f)]); raise AssertionError(f"{f.name} should have been refused")
        except SystemExit as e:
            print(f"refused {f.name}: {e}")

for f in failures:
    print("FAIL", f)
print(f"{ran - len(failures)}/{ran} hand-written cases as expected; empty answers score 0; "
      f"CLI checks passed")
sys.exit(1 if failures else 0)
