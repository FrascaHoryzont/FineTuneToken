"""Rebuild every results table of Track E from the committed evidence.

    python track_e/scripts/summarise_results.py > track_e/RESULTS.md

Reads only track_e/evidence/{final_a100,final_3090,extra_3090}. Means are over
seeds 1337/1338/1339. Significance: exact two-sided McNemar on the per-prompt
strict IFEval results (paired by seed); pooling seeds treats them as
independent and is indicative only.
"""
import json, math, statistics as st, sys
from pathlib import Path

EV = Path(__file__).resolve().parents[1] / "evidence"
SEEDS = (1337, 1338, 1339)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def scores(root, name, bench_dir):
    ife = load(root / "eval/ifeval" / name / "scores.json")
    ps = load(root / "eval/prompt_set" / name / "scores.json")
    assert ife["subset_sha256"].startswith("b4fe85bd"), name   # frozen IFEval subset
    assert ps["prompts_sha256"].startswith("fe06d624"), name   # frozen prompt set
    ev = load(bench_dir / "evaluation.json")["results"]
    r = {"ife_ps": 100 * ife["prompt_level_strict_acc"], "ife_is": 100 * ife["inst_level_strict_acc"],
         "ife_pl": 100 * ife["prompt_level_loose_acc"], "ife_il": 100 * ife["inst_level_loose_acc"],
         "stops": ife["stop_reasons"].get("stop_token", 0),
         "ps": round(ps["item_pass_rate"] * ps["items"]),
         "hs": 100 * ev["hellaswag"]["acc_norm,none"], "piqa": 100 * ev["piqa"]["acc,none"],
         "arce": 100 * ev["arc_easy"]["acc,none"], "arcc": 100 * ev["arc_challenge"]["acc_norm,none"],
         "val": load(bench_dir / "validation.json")["loss"],
         "pp": {p["id"]: p["prompt_level_strict_acc"] for p in ife["per_prompt"]}}
    r["bench"] = (r["hs"] + r["piqa"] + r["arce"] + r["arcc"]) / 4
    return r


def final_set(tag):
    root = EV / f"final_{tag}"
    rows = {"base": scores(root, f"base_{tag}", root / f"eval/benchmarks/base_{tag}")}
    for arm in ("response", "all", "ablation"):
        for s in SEEDS:
            n = f"{arm}_s{s}_{tag}"
            r = scores(root, n, root / f"eval/benchmarks/{n}")
            r["dev"] = load(root / f"train/final_{n}/run_meta.json")["final_dev_loss"]
            rows[f"{arm}_s{s}"] = r
    return rows


def mcnemar(b, c):
    n, k = b + c, min(b, c)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def discordant(x, y):
    return sum(x[i] and not y[i] for i in x), sum(y[i] and not x[i] for i in x)


def mean(rows, prefix, key):
    vals = [rows[f"{prefix}_s{s}"][key] for s in SEEDS if key in rows[f"{prefix}_s{s}"]]
    return st.mean(vals) if vals else None


def fmt(v, d=2):
    return "–" if v is None else f"{v:.{d}f}"


COLS = [("ife_ps", "IFEval prompt strict", 2), ("ife_is", "IFEval inst strict", 2),
        ("ife_pl", "IFEval prompt loose", 2), ("ife_il", "IFEval inst loose", 2),
        ("ps", "Prompt set /28", 1), ("hs", "HellaSwag", 2), ("piqa", "PIQA", 2), ("arce", "ARC-E", 2),
        ("arcc", "ARC-C", 2), ("bench", "4-bench avg", 2), ("val", "val_l2 CE", 3),
        ("test", "Dolly test CE", 3), ("stops", "IFEval self-stops /525", 0)]


def table(title, rows, groups):
    print(f"\n### {title}\n")
    print("| Model | " + " | ".join(h for _, h, _ in COLS) + " |")
    print("|---" * (len(COLS) + 1) + "|")
    for label, prefix in groups:
        if prefix == "base":
            vals = [rows["base"].get(k) for k, _, _ in COLS]
        else:
            vals = [mean(rows, prefix, k) for k, _, _ in COLS]
        print(f"| {label} | " + " | ".join(fmt(v, d) for v, (_, _, d) in zip(vals, COLS)) + " |")


def gap_lines(rows, a, b, label):
    print(f"\n**{label}** (per seed, then mean):\n")
    for key, h, d in COLS[:5] + [COLS[10], COLS[11]]:
        ds = [rows[f"{a}_s{s}"][key] - rows[f"{b}_s{s}"][key] for s in SEEDS if key in rows[f"{a}_s{s}"]]
        if ds:
            print(f"- {h}: " + ", ".join(f"{x:+.{max(d, 2)}f}" for x in ds) + f" → mean {st.mean(ds):+.{max(d, 2)}f}")
    tb = tc = 0
    parts = []
    for s in SEEDS:
        bb, cc = discordant(rows[f"{a}_s{s}"]["pp"], rows[f"{b}_s{s}"]["pp"])
        tb += bb; tc += cc
        parts.append(f"seed {s}: {bb} vs {cc}, p={mcnemar(bb, cc):.3f}")
    print(f"- IFEval prompts passed only by {a} vs only by {b}: " + "; ".join(parts)
          + f"; pooled {tb} vs {tc}, p={mcnemar(tb, tc):.3f}")


a100, g3090 = final_set("a100"), final_set("3090")
X = EV / "extra_3090"
for k in ("base",) + tuple(f"{a}_s{s}" for a in ("response", "all", "ablation") for s in SEEDS):
    name = "base" if k == "base" else f"final_{k}_3090"
    g3090[k]["test"] = load(X / f"test_loss/{name}.json")["dev_loss"]
oasst = {"base": dict(g3090["base"])}
oasst["base"]["test_oasst2"] = load(X / "eval/benchmarks/base/test_loss_oasst2.json")["dev_loss"]
for arm in ("response", "all"):
    for s in SEEDS:
        n = f"oasst2_{arm}_s{s}_3090"
        r = scores(X, n, X / f"eval/benchmarks/{n}")
        r["test"] = load(X / f"eval/benchmarks/{n}/test_loss_dolly.json")["dev_loss"]
        r["test_oasst2"] = load(X / f"eval/benchmarks/{n}/test_loss_oasst2.json")["dev_loss"]
        r["dev"] = load(X / f"train/{n}/run_meta.json")["final_dev_loss"]
        oasst[f"{arm}_s{s}"] = r

print("# Track E results (generated by `track_e/scripts/summarise_results.py`; do not edit by hand)")
print("\nAll models: base `final_l3_mix.pt` fine-tuned with LR 5e-5, micro-batch 4 × grad-accum 8,"
      " 2 epochs (Dolly 4,496,442 tokens; oasst2 4,074,558 tokens), seeds 1337/1338/1339, commit"
      " `06e3814` (Dolly) / `612d880` (oasst2). Every model of a set, base included, was evaluated on the"
      " GPU that trained the set. Means over 3 seeds; IFEval on the frozen 525-prompt subset, our frozen"
      " 28-prompt set, greedy decoding, 512 new tokens.")
print("\n## Main comparison on Dolly")
GROUPS = [("Base (no tuning)", "base"), ("response", "response"), ("all", "all"),
          ("ablation (all, supervised-matched)", "ablation")]
table("RTX 3090", g3090, GROUPS)
table("A100 (replica on different hardware)", a100, GROUPS)
print("\n## Paired differences")
for tag, rows in (("RTX 3090", g3090), ("A100", a100)):
    print(f"\n### {tag}")
    gap_lines(rows, "response", "all", "response − all")
    gap_lines(rows, "ablation", "all", "ablation − all")
    gap_lines(rows, "response", "ablation", "response − ablation")
print("\n## Same configuration on two GPUs (RTX 3090 − A100)\n")
print("| Model | IFEval prompt strict | IFEval inst strict | Prompt set | 4-bench avg | val_l2 CE |")
print("|---|---|---|---|---|---|")
for k in a100:
    d = [g3090[k][c] - a100[k][c] for c in ("ife_ps", "ife_is", "ps", "bench", "val")]
    print(f"| {k} | {d[0]:+.2f} | {d[1]:+.2f} | {d[2]:+d} | {d[3]:+.2f} | {d[4]:+.4f} |")
print("\n## Mechanism check: oasst2 (RTX 3090)")
table("oasst2-trained models", oasst, [("Base (no tuning)", "base"), ("response", "response"), ("all", "all")])
print("\nTest loss on the oasst2 test split: base "
      f"{oasst['base']['test_oasst2']:.3f}, response {mean(oasst, 'response', 'test_oasst2'):.3f}, "
      f"all {mean(oasst, 'all', 'test_oasst2'):.3f}.")
gap_lines(oasst, "response", "all", "oasst2: response − all")
print("\nCompare with the Dolly gap on the same GPU (section above, RTX 3090).")
