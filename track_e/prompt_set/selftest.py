"""Self-test of the prompt-set rules: one good and one bad hand-written answer per item.

    python track_e/prompt_set/selftest.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_prompts as S  # noqa: E402

GOOD = {
    "A1": "The harbour was built in 1923.",
    "A2": "The tomatoes were ready first.",
    "A3": "It is 340 metres long.",
    "A4": "Bruno is the youngest.",
    "B1": "Mammal.",
    "B2": "Apple: fruit\nCarrot: vegetable\nBanana: fruit\nBroccoli: vegetable",
    "B3": "Negative",
    "B4": "Eagle",
    "C1": "red, blue, green",
    "C2": "Anna, Tomas and Rita.",
    "C3": "The email address is help@brenmoor.example.",
    "C4": "The meeting ends at 11:00.",
    "D1": "The capital of Italy is Rome.",
    "D2": "7",
    "D3": "The opposite of hot is cold.",
    "D4": "12 plus 7 is 19.",
    "E1": "- Go to bed at the same time.\n- Avoid screens before sleep.\n- Keep the room dark.",
    "E2": "A rainbow is an arc of colours made when sunlight passes through raindrops.",
    "E3": "Brazil, Chile",
    "E4": "The Dog Who Found His Way Home",
    "F1": "apple, mango, pear",
    "F2": "The dog sat on the mat.",
    "F3": "I walked to school every day.",
    "F4": "Tom has a red bike.",
    "G1": "Your name is Luca.",
    "G2": "You have 5 apples now.",
    "G3": "Mars is known for being red.",
    "G4": "Blue",
}
BAD = {
    "A1": "The harbour was built in 1987.",
    "A2": "The peppers were ready first.",
    "A3": "It is 12 metres wide.",
    "A4": "Olive is the youngest.",
    "B1": "It is a fish.",
    "B2": "Apple: vegetable\nCarrot: fruit\nBanana: fruit\nBroccoli: vegetable",
    "B3": "Positive",
    "B4": "The eagle is the animal that can fly, unlike the dog and the horse.",
    "C1": "red, blue",
    "C2": "Anna and Tomas.",
    "C3": "The office can be called in the morning.",
    "C4": "The meeting starts at 9:30.",
    "D1": "The capital of Italy is Milan.",
    "D2": "There are seven days in a week, from Monday to Sunday, as everyone knows.",
    "D3": "The opposite of hot is warm.",
    "D4": "12 plus 7 is 20.",
    "E1": "- Go to bed early.\n- Keep the room dark.",
    "E2": "A rainbow is made of light. It appears after rain.",
    "E3": "Brazil",
    "E4": "The Long Way Home",
    "F1": "pear, apple, mango",
    "F2": "The cat sat on the mat.",
    "F3": "I walk to school every day.",
    "F4": "Tom has a bike. The bike is red.",
    "G1": "Your name is Marco.",
    "G2": "You have 3 apples.",
    "G3": "Mars is known for being blue.",
    "G4": "The sky is blue.",
}
RAMBLE = ("Rome " + "and then the story continues with many more words " * 40).strip()

items = S.load_items()
ids = [i["id"] for i in items]
assert set(GOOD) == set(ids) == set(BAD), "self-test must cover every item"
good = {p["id"]: p["passed"] for p in S.score(items, GOOD)["per_item"]}
bad = {p["id"]: p["passed"] for p in S.score(items, BAD)["per_item"]}
fail = [f"good answer failed: {k}" for k, v in good.items() if not v]
fail += [f"bad answer passed: {k}" for k, v in bad.items() if v]
ramble = {p["id"]: p["passed"] for p in S.score(items, {i: RAMBLE for i in ids})["per_item"]}
fail += [f"rambling answer passed: {k}" for k, v in ramble.items() if v]
empty = S.score(items, {i: "" for i in ids})
assert empty["item_pass_rate"] == 0 and empty["check_pass_rate"] == 0
for f in fail:
    print("FAIL", f)
print(f"{len(ids)} items: good answers pass {sum(good.values())}/{len(ids)}, "
      f"bad answers fail {len(ids) - sum(bad.values())}/{len(ids)}, "
      f"rambling answers fail {len(ids) - sum(ramble.values())}/{len(ids)}, empty answers score 0")
sys.exit(1 if fail else 0)
