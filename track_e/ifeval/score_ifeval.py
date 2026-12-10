"""Score chat.py outputs on the frozen Track E IFEval subset.

Uses lm-eval's port of the official IFEval checks (`lm_eval.tasks.ifeval`,
pinned in requirements-eval.txt) unchanged. Reports prompt-level and
instruction-level accuracy, strict and loose, separately (docs/TRACKS.md §E);
the primary metric is strict prompt-level. Never prints response text.

    python track_e/ifeval/score_ifeval.py runs/ifeval/base/outputs.jsonl \
        --out runs/ifeval/base/scores.json

Refuses to score if the subset file is not the frozen one, if the outputs do
not cover exactly the frozen prompts, or if decoding differs from the protocol.
"""
import argparse, collections, hashlib, json, random, sys
from pathlib import Path

import langdetect
from lm_eval.tasks.ifeval import utils as ifeval_utils

HERE = Path(__file__).resolve().parent
FROZEN_SUBSET = HERE / "ifeval_subset.jsonl"
FROZEN_SHA256 = "b4fe85bd131ce7ed2d53796307027059e67a65e9f0d0205c71f21d9dd9dbe25a"
PROTOCOL = {"strategy": "greedy", "max_new_tokens": 512}
METRICS = ("prompt_level_strict_acc", "inst_level_strict_acc",
           "prompt_level_loose_acc", "inst_level_loose_acc")


def load_subset(path=FROZEN_SUBSET, expected=FROZEN_SHA256):
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest != expected:
        raise SystemExit(f"{path} sha256 {digest} is not the frozen subset {expected}")
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def score(subset, responses):
    """subset: frozen records; responses: {id: response text}. Returns the report."""
    random.seed(0)                      # only used for unused instruction descriptions
    langdetect.DetectorFactory.seed = 0  # make language:response_language deterministic
    if set(responses) != {r["id"] for r in subset}:
        missing = {r["id"] for r in subset} - set(responses)
        extra = set(responses) - {r["id"] for r in subset}
        raise SystemExit(f"outputs do not match the frozen subset: "
                         f"{len(missing)} missing, {len(extra)} extra")
    per_prompt, by_type = [], collections.defaultdict(lambda: [0, 0, 0])
    for r in subset:
        doc = {"key": r["key"], "instruction_id_list": r["instruction_id_list"],
               "prompt": r["messages"][0]["content"], "kwargs": r["kwargs"]}
        res = ifeval_utils.process_results(doc, [responses[r["id"]]])
        per_prompt.append({"id": r["id"], **res})
        for iid, s, l in zip(r["instruction_id_list"], res["inst_level_strict_acc"],
                             res["inst_level_loose_acc"]):
            by_type[iid][0] += 1; by_type[iid][1] += s; by_type[iid][2] += l
    n = len(per_prompt)
    flat_s = [x for p in per_prompt for x in p["inst_level_strict_acc"]]
    flat_l = [x for p in per_prompt for x in p["inst_level_loose_acc"]]
    return {
        "prompts": n, "instructions": len(flat_s),
        "prompt_level_strict_acc": sum(p["prompt_level_strict_acc"] for p in per_prompt) / n,
        "inst_level_strict_acc": sum(flat_s) / len(flat_s),
        "prompt_level_loose_acc": sum(p["prompt_level_loose_acc"] for p in per_prompt) / n,
        "inst_level_loose_acc": sum(flat_l) / len(flat_l),
        "by_instruction_type": {k: {"n": v[0], "strict": v[1] / v[0], "loose": v[2] / v[0]}
                                for k, v in sorted(by_type.items())},
        "per_prompt": per_prompt,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("outputs", type=Path, help="chat.py --out file")
    p.add_argument("--out", type=Path, default=None, help="Write the full report here")
    a = p.parse_args(argv)

    subset = load_subset()
    frozen = {r["id"]: r for r in subset}
    records = [json.loads(l) for l in a.outputs.read_text(encoding="utf-8").splitlines() if l.strip()]
    for rec in records:
        ref = frozen.get(rec.get("id"))
        if ref is None or rec.get("instruction_id_list") != ref["instruction_id_list"] \
                or rec.get("kwargs") != ref["kwargs"] or rec.get("messages") != ref["messages"]:
            raise SystemExit(f"record {rec.get('id')!r} does not match the frozen subset")
        gen = rec.get("generation", {})
        for key, value in PROTOCOL.items():
            if gen.get(key) != value:
                raise SystemExit(f"record {rec['id']}: decoding {key}={gen.get(key)!r}, "
                                 f"protocol requires {value!r}")
    report = score(subset, {rec["id"]: rec["response"] for rec in records})
    stops = collections.Counter(rec["generation"]["stop_reason"] for rec in records)
    sidecar = a.outputs.with_suffix(a.outputs.suffix + ".meta.json")
    meta = json.loads(sidecar.read_text()) if sidecar.exists() else {}
    report = {"subset_sha256": FROZEN_SHA256, "outputs_file": str(a.outputs),
              "outputs_sha256": hashlib.sha256(a.outputs.read_bytes()).hexdigest(),
              "checkpoint_sha256": records[0]["generation"].get("checkpoint_sha256"),
              "decoding": meta.get("decoding"), "stop_reasons": dict(stops), **report}
    summary = {k: report[k] for k in ("prompts", "instructions", *METRICS)}
    print(json.dumps({**summary, "stop_reasons": dict(stops)}, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
