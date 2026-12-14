"""Build the oasst2 train/dev/test files for the Track E mechanism experiment.

Deterministic: downloads the pinned oasst2 file, keeps English conversations
along the volunteers' top-ranked replies, applies quality filters, fits the
2048-token context, removes near-duplicates (inside oasst2 and against Dolly,
with sft.py's own MinHash), drops anything overlapping IFEval or our prompt
set, then splits 90/5/5 with seed 1337 like `sft.py build-data` does for Dolly.

    python track_e/oasst2/build_data.py            # writes data/oasst2/*.jsonl

The output hashes are checked against the frozen values below, so every
machine trains on byte-identical files.
"""
import collections, gzip, hashlib, json, random, re, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import sft  # noqa: E402

REPO_ID, REVISION = "OpenAssistant/oasst2", "179dd21fc55192153d94adb0e0ce8f69e222bf75"
RAW_NAME = "2023-11-05_oasst2_ready.trees.jsonl.gz"
RAW_SHA = "7a886a16ccfc1173c4f00a6897523e3c95b2785a86ee44a18a98f4f2807ee29b"
IFEVAL = {"repo": "google/IFEval", "revision": "966cd89545d6b6acfd7638bc708b98261ca58e84",
          "file": "ifeval_input_data.jsonl",
          "sha256": "6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2"}
DOLLY_SHA = {"train": "7ec4a07f1c72a56232f83734f989e61503827ae05402bfd7f84645bc17d0dd63",
             "dev": "52023742239a99e7d1385d94f5195fe9f933f2b9dcf2a004f4f74df7f56391b3",
             "test": "291974920f1d2a16654800e1039bdde4aa43e4160873b8b92e405dda4c0bba52"}
FROZEN_OUT = {  # frozen 2026-12-14
    "dev": "2a67fd5e0ccecbc078a29163646249c4a1e12bc8fef6a0a49a5b9549d776524c",
    "test": "6383195e8eb2bd9366edbb8fab980b5a9ff6a55d72d1430bf2d697765af08719",
    "train": "cbfb6c4061942797b8df0cea53673c35a04545a6fb7b8bd4bd252a07c78c63bf",
}
FLAGS = ("spam", "lang_mismatch", "pii", "not_appropriate", "hate_speech", "sexual_content")
FLAG_MAX, FAILS_MAX, QUALITY_MIN, TOXICITY_MAX = 0.5, 0.5, 0.3, 0.5
DEV_FRACTION = TEST_FRACTION = 0.05
SEED = 1337
OUT = REPO / "data/oasst2"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fetch(repo, name, revision, sha, target_dir):
    path = Path(target_dir) / name
    if not path.exists():
        from huggingface_hub import hf_hub_download
        hf_hub_download(repo, name, repo_type="dataset", revision=revision, local_dir=target_dir)
    if sha256(path) != sha:
        raise SystemExit(f"{path}: sha256 does not match the pinned file")
    return path


def label(m, name):
    v = (m.get("labels") or {}).get(name)
    return v["value"] if v and v.get("count") else None


def ok(m, role):
    if m.get("role") != role or m.get("deleted") or m.get("review_result") is not True:
        return False
    if m.get("lang") != "en" or m.get("synthetic") or not (m.get("text") or "").strip():
        return False
    if any((label(m, f) or 0) > FLAG_MAX for f in FLAGS):
        return False
    if ((m.get("detoxify") or {}).get("toxicity") or 0) > TOXICITY_MAX:
        return False
    if role == "assistant":
        if (label(m, "fails_task") or 0) > FAILS_MAX:
            return False
        q = label(m, "quality")
        if q is not None and q < QUALITY_MIN:
            return False
    return True


def best_assistant(prompter):
    cands = [r for r in prompter.get("replies") or [] if ok(r, "assistant")]
    if not cands:
        return None
    pool = [r for r in cands if r.get("rank") is not None] or cands
    return min(pool, key=lambda r: (r.get("rank") if r.get("rank") is not None else 99,
                                    -(label(r, "quality") or 0), r["created_date"]))


def best_followup(assistant):
    cands = [r for r in assistant.get("replies") or [] if ok(r, "prompter") and best_assistant(r)]
    return min(cands, key=lambda r: (-(label(r, "quality") or 0), r["created_date"])) if cands else None


def words(s):
    return re.sub(r"[^a-z0-9 ]", " ", s.lower()).split()


def grams(s, n):
    w = words(s)
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def main():
    raw = fetch(REPO_ID, RAW_NAME, REVISION, RAW_SHA, REPO / "data/oasst2/raw")
    ifeval = fetch(IFEVAL["repo"], IFEVAL["file"], IFEVAL["revision"], IFEVAL["sha256"], REPO / "data/ifeval")
    for split, sha in DOLLY_SHA.items():
        if sha256(REPO / f"data/{split}.jsonl") != sha:
            raise SystemExit(f"data/{split}.jsonl is not the Dolly file every run used")
    tok = sft.load_tokenizer()
    stats = collections.Counter()
    records = []
    with gzip.open(raw, "rt", encoding="utf-8") as f:
        for line in f:
            tree = json.loads(line)
            root = tree["prompt"]
            stats["trees"] += 1
            if root.get("lang") != "en":
                continue
            stats["english_roots"] += 1
            if not ok(root, "prompter"):
                continue
            msgs, node = [], root
            while node is not None:
                a = best_assistant(node)
                if a is None:
                    break
                msgs += [{"role": "user", "content": node["text"].strip()},
                         {"role": "assistant", "content": a["text"].strip()}]
                node = best_followup(a)
            while msgs:
                try:
                    sft.render(msgs, tok, max_seq_len=sft.MAX_SEQ_LEN)
                    break
                except sft.ConversationTooLongError:
                    msgs = msgs[:-2]
                except sft.InvalidConversationError:
                    msgs = []
            if msgs:
                records.append({"id": f"oasst2-{tree['message_tree_id']}", "source": "oasst2/en",
                                "messages": msgs})
    stats["extracted"] = len(records)
    inside = sft._duplicate_ids(records, 4, 0.7)
    records = [r for r in records if r["id"] not in inside]
    dolly = [json.loads(l) for s in DOLLY_SHA for l in (REPO / f"data/{s}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    cross = {r["id"] for r in records} & sft._duplicate_ids(dolly + records, 4, 0.7)
    records = [r for r in records if r["id"] not in cross]
    stats["near_duplicates_removed"] = len(inside) + len(cross)
    ife = set().union(*(grams(json.loads(l)["prompt"], 13) for l in ifeval.read_text(encoding="utf-8").splitlines() if l.strip()))
    ours = set().union(*(grams(m["content"], 8)
                         for l in (REPO / "track_e/prompt_set/prompts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
                         for m in json.loads(l)["messages"] if m["role"] == "user"))
    clean = []
    for r in records:
        text = " ".join(m["content"] for m in r["messages"])
        if grams(text, 13) & ife or grams(text, 8) & ours:
            stats["contaminated_removed"] += 1
            continue
        clean.append(r)
    records = sorted(clean, key=lambda r: r["id"])
    random.Random(SEED).shuffle(records)
    n_dev = max(1, round(DEV_FRACTION * len(records)))
    n_test = max(1, round(TEST_FRACTION * len(records)))
    splits = {"dev": records[:n_dev], "test": records[n_dev:n_dev + n_test], "train": records[n_dev + n_test:]}
    OUT.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, rows in splits.items():
        rows.sort(key=lambda r: r["id"])
        path = OUT / f"{name}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        hashes[name] = sha256(path)
        print(f"{path.relative_to(REPO)}: {len(rows):,} conversations, sha256 {hashes[name]}")
    provenance = {"dataset": REPO_ID, "revision": REVISION, "file": RAW_NAME, "file_sha256": RAW_SHA,
                  "licence": "apache-2.0", "human_written": True, "teacher_model": None,
                  "path": "top-1 ranked assistant reply at every turn",
                  "filters": {"flags_max": FLAG_MAX, "fails_task_max": FAILS_MAX, "quality_min": QUALITY_MIN,
                              "toxicity_max": TOXICITY_MAX},
                  "counts": dict(stats), "split_seed": SEED,
                  "split_sizes": {k: len(v) for k, v in splits.items()}, "sha256": hashes}
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    if FROZEN_OUT and hashes != FROZEN_OUT:
        raise SystemExit(f"output differs from the frozen build: {hashes}")
    print("frozen hashes match" if FROZEN_OUT else "no frozen hashes recorded yet")


if __name__ == "__main__":
    main()
