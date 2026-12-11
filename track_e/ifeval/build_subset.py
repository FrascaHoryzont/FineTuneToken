"""Build the frozen Track E IFEval subset (rules in track_e/ifeval/PROTOCOL.md).

Deterministic: same inputs give a byte-identical subset file. Every input is
checked against the hash recorded below, so a changed dataset, tokenizer or
SFT split fails loudly instead of silently changing the subset.

    python track_e/ifeval/build_subset.py --download   # fetch IFEval if missing
    python track_e/ifeval/build_subset.py              # (re)build and verify
"""
import argparse, collections, hashlib, json, re, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from sft import load_tokenizer  # noqa: E402
from lm_eval.tasks.ifeval import instructions_util as U  # noqa: E402

HERE = Path(__file__).resolve().parent
SOURCE = {"repo": "google/IFEval", "revision": "966cd89545d6b6acfd7638bc708b98261ca58e84",
          "file": "ifeval_input_data.jsonl",
          "sha256": "6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2"}
INPUTS = {  # path -> expected sha256
    "baselines/validation/tokenizer.json": "78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272",
    "data/train.jsonl": "7ec4a07f1c72a56232f83734f989e61503827ae05402bfd7f84645bc17d0dd63",
    "data/dev.jsonl": "52023742239a99e7d1385d94f5195fe9f933f2b9dcf2a004f4f74df7f56391b3",
    "data/test.jsonl": "291974920f1d2a16654800e1039bdde4aa43e4160873b8b92e405dda4c0bba52",
}
MAX_NEW_TOKENS = 512   # decoding protocol, docs/PROPOSAL_DRAFT.md
NGRAM = 13             # contamination n-gram length


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def norm_words(text):
    return re.sub(r"[^a-z0-9 ]", " ", text.lower()).split()


def ngrams(text, n=NGRAM):
    w = norm_words(text)
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


p = argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--source", type=Path, default=REPO / "data/ifeval" / SOURCE["file"])
p.add_argument("--download", action="store_true", help="Fetch the pinned IFEval file first")
p.add_argument("--out-dir", type=Path, default=HERE)
a = p.parse_args()

if a.download and not a.source.exists():
    from huggingface_hub import hf_hub_download
    hf_hub_download(SOURCE["repo"], SOURCE["file"], repo_type="dataset",
                    revision=SOURCE["revision"], local_dir=a.source.parent)
for path, expected in {str(a.source): SOURCE["sha256"],
                       **{str(REPO / k): v for k, v in INPUTS.items()}}.items():
    got = sha256(path)
    if got != expected:
        raise SystemExit(f"{path}: sha256 {got} != expected {expected}")

rows = [json.loads(line) for line in a.source.read_text(encoding="utf-8").splitlines() if line.strip()]

# Rule 1: "at least N words" that cannot fit in MAX_NEW_TOKENS, using the
# tokenizer's tokens-per-word on the dev reference answers, with IFEval's own
# word counter.
tok = load_tokenizer()
dev_answers = [json.loads(l)["messages"][-1]["content"]
               for l in (REPO / "data/dev.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
dev_tokens = sum(len(tok.encode(t).ids) for t in dev_answers)
dev_words = sum(U.count_words(t) for t in dev_answers)
max_words = MAX_NEW_TOKENS * dev_words / dev_tokens

# Rule 2: prompt text shares any 13-gram with a message of the SFT splits.
seen = set()
for split in ("train", "dev", "test"):
    for line in (REPO / f"data/{split}.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            for m in json.loads(line)["messages"]:
                seen |= ngrams(m["content"])

excluded, kept = {}, []
for r in rows:
    reasons = []
    for iid, kw in zip(r["instruction_id_list"], r["kwargs"]):
        if (iid == "length_constraints:number_words" and kw.get("relation") == "at least"
                and kw["num_words"] > max_words):
            reasons.append(f"needs at least {kw['num_words']} words > {max_words:.1f}")
    shared = len(ngrams(r["prompt"]) & seen)
    if shared:
        reasons.append(f"shares {shared} {NGRAM}-grams with the SFT data")
    if reasons:
        excluded[r["key"]] = reasons
    else:
        kept.append(r)

out = a.out_dir / "ifeval_subset.jsonl"
with out.open("w", encoding="utf-8", newline="\n") as f:
    for r in kept:
        f.write(json.dumps({"id": f"ifeval-{r['key']}", "key": r["key"],
                            "messages": [{"role": "user", "content": r["prompt"]}],
                            "instruction_id_list": r["instruction_id_list"],
                            "kwargs": r["kwargs"]}, ensure_ascii=False) + "\n")

manifest = {
    "source": SOURCE, "inputs_sha256": INPUTS,
    "max_new_tokens": MAX_NEW_TOKENS,
    "dev_tokens_per_word": round(dev_tokens / dev_words, 4),
    "max_words_in_budget": round(max_words, 2),
    "contamination_ngram": NGRAM,
    "prompts_source": len(rows), "prompts_kept": len(kept), "prompts_excluded": len(excluded),
    "instructions_kept": sum(len(r["instruction_id_list"]) for r in kept),
    "instructions_kept_by_type": dict(sorted(collections.Counter(
        i for r in kept for i in r["instruction_id_list"]).items())),
    "excluded": {str(k): v for k, v in sorted(excluded.items())},
    "subset_file": out.name, "subset_sha256": sha256(out),
}
(a.out_dir / "subset_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n",
                                                 encoding="utf-8")
print(f"kept {len(kept)} / {len(rows)} prompts, {manifest['instructions_kept']} instructions; "
      f"excluded {len(excluded)}; max words {max_words:.1f}")
print(f"{out} sha256 {manifest['subset_sha256']}")
