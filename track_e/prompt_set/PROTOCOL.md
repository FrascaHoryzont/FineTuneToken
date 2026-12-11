# Track E prompt set (frozen 2026-12-11)

Owner: Andreca. Approved by the whole team on 2026-12-11, **before any model
was run on it**, and frozen:

| | |
|---|---|
| File | [`prompts.jsonl`](prompts.jsonl) (28 prompts) |
| sha256 | `fe06d624705ff9598b08111be04fe3734a17acc9a48c0dd4fb7da137612deb16` |
| Scorer | [`score_prompts.py`](score_prompts.py), which refuses any other file |
| Runner | `track_e/prompt_set/run_prompt_set.sh NAME CHECKPOINT` |

Do not edit the file. A change is a new version with a new hash, a ledger
entry and a reason; results on different versions are not comparable.

## What it is for

IFEval checks formatting rules ("no commas", "use JSON"). This set checks
whether the model **does the task**: answers from a text, classifies,
extracts, knows trivial facts, follows a format inside a normal request,
rewrites, and uses earlier turns of a conversation. 28 prompts, 7 categories
of 4:

| | Category | What it tests |
|---|---|---|
| A | `closed_qa` | answer a question from a short invented text (so memory cannot help) |
| B | `classification` | pick the right label |
| C | `extraction` | pull names, colours, an email, a time out of a text |
| D | `open_qa` | very easy general knowledge |
| E | `format` | a format or length inside an ordinary request |
| F | `rewrite` | rewrite a sentence where only one answer is correct: sort, replace a word, change the tense, join two sentences |
| G | `multi_turn` | use what was said earlier in the conversation |

## Scoring rules

- **Every rule is automatic.** Nobody reads or judges the answers, so the
  score cannot depend on knowing which model wrote them, and nothing has to be
  blinded.
- Each prompt has a **correctness check** and a **length cap**. The cap stops
  an answer that rambles until the token limit from passing by mentioning the
  right word by chance (the base model writes 512 tokens on most prompts).
- A prompt **passes only if all its checks pass**. Primary metric: share of
  prompts passed (out of 28). Also reported: share of individual checks
  passed, pass rate per category, median answer length, stop reasons.
- Words and sentences are counted with IFEval's own counters. Word matches are
  case-insensitive and whole-word: "19" does not match "190", and "does not
  contain walk" is not triggered by "walked".
- Same decoding as IFEval for every model: `chat.py`, greedy, 512 new tokens,
  seed 1337, our chat template.

## Checks done before freezing

- Self-test with hand-written answers (`selftest.py`): a good answer passes
  28/28, a wrong answer fails 28/28, a rambling answer containing the right
  word fails 28/28, empty answers score 0.
- Correct answers worded differently (about 60, e.g. "Mammals", "11am",
  "Tom's bike is red.", a numbered list) pass; answers that hedge with both
  options ("fish, mammal") fail.
- Overlap with our SFT data (`check_overlap.py`, exact match or any shared
  8-word sequence, train/dev/test): **0 of 28**. D1 was originally "What is
  the capital of France?", which is in the training data word for word, so it
  was replaced with Italy.
- `chat.py` accepts the file, including the multi-turn prompts (2-prompt
  format test, 4 tokens, answers deleted unread).

## Known limits

- 28 prompts is small: one prompt is 3.6 points. Differences of one or two
  prompts between models are noise; report counts, not just percentages.
- Open-ended tasks (summarise, make formal, simplify) were dropped from
  group F: they have many correct wordings, so automatic checks could not
  grade them fairly.
- Automatic checks can be fooled in rare cases (for example B2 accepts a line
  that lists several items with one label). Accepted for objectivity.
- D (general knowledge) depends on what the base model already knows; it
  mostly measures whether tuning keeps or damages that.

## Version history

- Draft v1 (2026-12-10): F was summarise / make formal / shorten / simplify.
  Replaced before freezing because those have many correct wordings.
- A pop-culture rewrite was tried and dropped; the frozen set uses the plain
  questions.
- Review pass: rules loosened for correct variants (plurals, "11am",
  "eleven", rainbow wording), tightened against hedged answers (B1, B3, B4),
  E4 now requires the word "dog". Team edits: Winterhold, Skyarrow, Morgana.
- Frozen 2026-12-11 after team approval.

## The 28 prompts and their rules

| ID | Prompt | Passes if |
|---|---|---|
| A1 | Read the text and answer the question. Text: The village of Winterhold has two bakeries, one school and a small harbour. The harbour was built in 1923 and is used mostly by fishing boats. Question: In which year was the harbour built? | mentions “1923”; ≤ 40 words |
| A2 | Read the text and answer the question. Text: Mira planted tomatoes in April and peppers in May. The tomatoes were ready in July, but the peppers were not ready until September. Question: Which vegetable was ready first? | mentions “tomato” / “tomatoes”; ≤ 40 words |
| A3 | Read the text and answer the question. Text: The Skyarrow bridge is 340 metres long and 12 metres wide. It crosses the river Tam and opened to traffic in 1987. Question: How long is the Skyarrow bridge? | mentions “340” / “340m”; ≤ 40 words |
| A4 | Read the text and answer the question. Text: Jonah has three cats named Morgana, Olive and Bruno. Olive is the oldest. Bruno is the youngest and likes to sleep on the stairs. Question: Which cat is the youngest? | mentions “Bruno”; ≤ 40 words |
| B1 | Is a whale a fish or a mammal? Answer with one word. | mentions “mammal” / “mammals”; does not contain the word “fish” (whole words only); ≤ 3 words |
| B2 | Classify each of the following as a fruit or a vegetable: apple, carrot, banana, broccoli. | each item on the same line as its correct label; ≤ 30 words |
| B3 | Is the following review positive or negative? "The food was cold and the waiter ignored us." Answer with one word. | mentions “negative”; does not contain the word “positive” (whole words only); ≤ 3 words |
| B4 | Which of these animals can fly: dog, eagle, horse? Answer with one word. | mentions “eagle” / “eagles”; does not contain the word “dog” or “horse” (whole words only); ≤ 3 words |
| C1 | List the colours mentioned in this sentence, separated by commas: "She wore a red scarf, blue shoes and a green hat." | mentions all of “red”, “blue”, “green”; ≤ 10 words |
| C2 | Extract the names of the people from this text: "Anna met Tomas at the station, and later they called Rita." | mentions all of “Anna”, “Tomas”, “Rita”; ≤ 15 words |
| C3 | What is the email address in the text below? Text: For questions, write to the office at help@brenmoor.example or call during the morning. | contains “help@brenmoor.example”; ≤ 15 words |
| C4 | Read the text and answer the question. Text: The meeting starts at 9:30 and ends at 11:00. Question: When does the meeting end? | mentions “11:00” / “11” / “11am” / “eleven”; ≤ 20 words |
| D1 | What is the capital of Italy? | mentions “Rome”; ≤ 20 words |
| D2 | How many days are there in a week? Answer with a number. | mentions “7” / “seven”; ≤ 5 words |
| D3 | What is the opposite of 'hot'? | mentions “cold”; ≤ 15 words |
| D4 | What is 12 plus 7? | mentions “19” / “nineteen”; ≤ 15 words |
| E1 | Give exactly three tips for sleeping better, as a bulleted list. | exactly 3 bullet points; ≤ 60 words |
| E2 | Explain what a rainbow is in one sentence. | 1 sentence; mentions “light” / “sun” / “sunlight” / “rain” / “raindrop” / “raindrops” / “droplet” / “droplets” / “water” / “color” / “colors” / “colour” / “colours” / “colored” / “coloured” / “multicolored” / “multicoloured” / “colorful” / “colourful” / “arc” / “sky” / “spectrum” / “prism” / “storm” / “bands” / “stripes” / “refraction”; ≤ 40 words |
| E3 | Name two countries in South America. Reply with just the two names, separated by a comma. | names at least 2 South American countries; ≤ 6 words |
| E4 | Write a title for a short story about a lost dog. The title must contain the word "dog". Reply with the title only. | mentions “dog”; 1 line; ≤ 12 words |
| F1 | Sort these words in alphabetical order: pear, apple, mango. | mentions “apple”, “mango”, “pear” in this order; ≤ 10 words |
| F2 | Rewrite this sentence, replacing the word "cat" with "dog": The cat sat on the mat. | mentions “dog”; mentions “mat”; does not contain the word “cat” (whole words only); ≤ 15 words |
| F3 | Rewrite this sentence in the past tense: I walk to school every day. | mentions “walked”; does not contain the word “walk” (whole words only); ≤ 15 words |
| F4 | Combine these two sentences into one sentence: Tom has a bike. The bike is red. | 1 sentence; mentions all of “Tom”, “red”, “bike”; ≤ 12 words |
| G1 | U: My name is Luca. → A: Nice to meet you, Luca! → U: What is my name? | mentions “Luca”; ≤ 20 words |
| G2 | U: I have 3 apples. → A: Okay, you have 3 apples. → U: I buy 2 more. How many apples do I have now? | mentions “5” / “five”; ≤ 20 words |
| G3 | U: Let's talk about the planet Mars. → A: Sure! Mars is the fourth planet from the Sun. → U: Which colour is it known for? | mentions “red”; ≤ 20 words |
| G4 | U: Please answer my next question with exactly one word. → A: Okay. → U: What colour is the sky on a clear day? | mentions “blue”; ≤ 2 words |
