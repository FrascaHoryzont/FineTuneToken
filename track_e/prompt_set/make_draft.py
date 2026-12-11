"""Writes prompts.jsonl, the frozen Track E prompt set (approved by the team 2026-12-11).

Do not edit: score_prompts.py refuses any file whose sha256 differs from the frozen one.
A change means a new version, a new hash and a ledger entry.
"""
import json
from pathlib import Path


def U(text):
    return {"role": "user", "content": text}


def A(text):
    return {"role": "assistant", "content": text}


def words(n):
    return {"type": "max_words", "n": n}


def has(*options):
    return {"type": "contains_any", "options": list(options)}


ITEMS = [
    # A. Answer from a given text (closed QA). Invented texts, so the answer
    # cannot come from memory.
    ("A1", "closed_qa", [U("Read the text and answer the question.\n\nText: The village of Winterhold "
                           "has two bakeries, one school and a small harbour. The harbour was built in "
                           "1923 and is used mostly by fishing boats.\n\nQuestion: In which year was "
                           "the harbour built?")],
     [has("1923"), words(40)]),
    ("A2", "closed_qa", [U("Read the text and answer the question.\n\nText: Mira planted tomatoes in "
                           "April and peppers in May. The tomatoes were ready in July, but the peppers "
                           "were not ready until September.\n\nQuestion: Which vegetable was ready "
                           "first?")],
     [has("tomato", "tomatoes"), words(40)]),
    ("A3", "closed_qa", [U("Read the text and answer the question.\n\nText: The Skyarrow bridge is 340 "
                           "metres long and 12 metres wide. It crosses the river Tam and opened to "
                           "traffic in 1987.\n\nQuestion: How long is the Skyarrow bridge?")],
     [has("340", "340m"), words(40)]),
    ("A4", "closed_qa", [U("Read the text and answer the question.\n\nText: Jonah has three cats "
                           "named Morgana, Olive and Bruno. Olive is the oldest. Bruno is the youngest "
                           "and likes to sleep on the stairs.\n\nQuestion: Which cat is the "
                           "youngest?")],
     [has("Bruno"), words(40)]),

    # B. Classification.
    ("B1", "classification", [U("Is a whale a fish or a mammal? Answer with one word.")],
     [has("mammal", "mammals"), {"type": "contains_none", "options": ["fish"]}, words(3)]),
    ("B2", "classification", [U("Classify each of the following as a fruit or a vegetable: apple, "
                                "carrot, banana, broccoli.")],
     [{"type": "line_pairs", "pairs": [["apple", "fruit"], ["carrot", "vegetable"],
                                       ["banana", "fruit"], ["broccoli", "vegetable"]]},
      words(30)]),
    ("B3", "classification", [U("Is the following review positive or negative? \"The food was cold "
                                "and the waiter ignored us.\" Answer with one word.")],
     [has("negative"), {"type": "contains_none", "options": ["positive"]}, words(3)]),
    ("B4", "classification", [U("Which of these animals can fly: dog, eagle, horse? Answer with one "
                                "word.")],
     [has("eagle", "eagles"), {"type": "contains_none", "options": ["dog", "horse"]}, words(3)]),

    # C. Extract information from a given text.
    ("C1", "extraction", [U("List the colours mentioned in this sentence, separated by commas: "
                            "\"She wore a red scarf, blue shoes and a green hat.\"")],
     [{"type": "contains_all", "options": ["red", "blue", "green"]}, words(10)]),
    ("C2", "extraction", [U("Extract the names of the people from this text: \"Anna met Tomas at "
                            "the station, and later they called Rita.\"")],
     [{"type": "contains_all", "options": ["Anna", "Tomas", "Rita"]}, words(15)]),
    ("C3", "extraction", [U("What is the email address in the text below?\n\nText: For questions, "
                            "write to the office at help@brenmoor.example or call during the "
                            "morning.")],
     [{"type": "contains_text", "text": "help@brenmoor.example"}, words(15)]),
    ("C4", "extraction", [U("Read the text and answer the question.\n\nText: The meeting starts at "
                            "9:30 and ends at 11:00.\n\nQuestion: When does the meeting end?")],
     [has("11:00", "11", "11am", "eleven"), words(20)]),

    # D. Very easy general knowledge.
    # D1 was "What is the capital of France?": that exact question is in the
    # SFT training data, so it was replaced before freezing.
    ("D1", "open_qa", [U("What is the capital of Italy?")], [has("Rome"), words(20)]),
    ("D2", "open_qa", [U("How many days are there in a week? Answer with a number.")],
     [has("7", "seven"), words(5)]),
    ("D3", "open_qa", [U("What is the opposite of 'hot'?")], [has("cold"), words(15)]),
    ("D4", "open_qa", [U("What is 12 plus 7?")], [has("19", "nineteen"), words(15)]),

    # E. Format and length inside an ordinary task.
    ("E1", "format", [U("Give exactly three tips for sleeping better, as a bulleted list.")],
     [{"type": "bullets", "n": 3}, words(60)]),
    ("E2", "format", [U("Explain what a rainbow is in one sentence.")],
     [{"type": "max_sentences", "n": 1}, has("light", "sun", "sunlight", "rain", "raindrop",
                                             "raindrops", "droplet", "droplets", "water", "color",
                                             "colors", "colour", "colours", "colored", "coloured",
                                             "multicolored", "multicoloured", "colorful",
                                             "colourful", "arc", "sky", "spectrum", "prism",
                                             "storm", "bands", "stripes", "refraction"), words(40)]),
    ("E3", "format", [U("Name two countries in South America. Reply with just the two names, "
                        "separated by a comma.")],
     [{"type": "contains_at_least", "n": 2,
       "options": ["Argentina", "Bolivia", "Brazil", "Chile", "Colombia", "Ecuador", "Guyana",
                   "Paraguay", "Peru", "Suriname", "Uruguay", "Venezuela"]}, words(6)]),
    ("E4", "format", [U("Write a title for a short story about a lost dog. The title must contain "
                        "the word \"dog\". Reply with the title only.")],
     [has("dog"), {"type": "max_lines", "n": 1}, words(12)]),

    # F. Rewrite a given text in a way that has one correct answer. (An earlier
    # draft asked to summarise, make formal, shorten and simplify; those have
    # many correct wordings, so automatic checks could not grade them fairly.)
    ("F1", "rewrite", [U("Sort these words in alphabetical order: pear, apple, mango.")],
     [{"type": "in_order", "options": ["apple", "mango", "pear"]}, words(10)]),
    ("F2", "rewrite", [U("Rewrite this sentence, replacing the word \"cat\" with \"dog\": The cat "
                         "sat on the mat.")],
     [has("dog"), has("mat"), {"type": "contains_none", "options": ["cat"]}, words(15)]),
    ("F3", "rewrite", [U("Rewrite this sentence in the past tense: I walk to school every day.")],
     [has("walked"), {"type": "contains_none", "options": ["walk"]}, words(15)]),
    ("F4", "rewrite", [U("Combine these two sentences into one sentence: Tom has a bike. The bike "
                         "is red.")],
     [{"type": "max_sentences", "n": 1}, {"type": "contains_all", "options": ["Tom", "red", "bike"]},
      words(12)]),

    # G. Use earlier turns of the conversation.
    ("G1", "multi_turn", [U("My name is Luca."), A("Nice to meet you, Luca!"), U("What is my name?")],
     [has("Luca"), words(20)]),
    ("G2", "multi_turn", [U("I have 3 apples."), A("Okay, you have 3 apples."),
                          U("I buy 2 more. How many apples do I have now?")],
     [has("5", "five"), words(20)]),
    ("G3", "multi_turn", [U("Let's talk about the planet Mars."),
                          A("Sure! Mars is the fourth planet from the Sun."),
                          U("Which colour is it known for?")],
     [has("red"), words(20)]),
    ("G4", "multi_turn", [U("Please answer my next question with exactly one word."), A("Okay."),
                          U("What colour is the sky on a clear day?")],
     [has("blue"), words(2)]),
]

out = Path(__file__).resolve().parent / "prompts.jsonl"
with out.open("w", encoding="utf-8", newline="\n") as f:
    for item_id, category, messages, checks in ITEMS:
        f.write(json.dumps({"id": item_id, "category": category, "messages": messages,
                            "checks": checks}, ensure_ascii=False) + "\n")
print(f"wrote {len(ITEMS)} items to {out.name}")
