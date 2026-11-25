"""Plot SFT training and dev curves against consumed tokens.

    python plot_sft_curves.py runs/sft_response_1m
    python plot_sft_curves.py runs/sft_response_1m runs/sft_all_1m --out runs/arms.png

With several run directories the curves are overlaid, which is how the
response-only and all-token arms are compared. The x axis is
`tokens_processed` (non-padding input tokens), the quantity held equal between
arms; `docs/SFT_SPEC.md` §5 explains why that is the budget and
`tokens_supervised` is not.

Writes `losses.png` and `losses.svg` next to the metrics by default.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_run(directory: Path) -> dict[str, Any]:
    path = directory / "metrics.jsonl"
    if not path.is_file():
        raise SystemExit(f"No metrics.jsonl in {directory}")
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    train = [(record["tokens_processed"], record["loss"])
             for record in records if record["event"] == "train"]
    dev = [(record["tokens_processed"], record["dev_loss"])
           for record in records if record["event"] == "dev" and record.get("dev_loss") is not None]
    epochs = [record["tokens_processed"] for record in records if record["event"] == "epoch"]
    start = next((record for record in records if record["event"] == "start"), {})
    meta_path = directory / "run_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    return {
        "name": directory.name,
        "train": train,
        "dev": dev,
        "epochs": epochs,
        "loss_mode": meta.get("args", {}).get("loss_mode") or start.get("loss_mode") or "?",
        "tokens_supervised": meta.get("tokens_supervised"),
        "tokens_processed": meta.get("tokens_processed"),
    }


def plot(runs: Sequence[dict[str, Any]], out: Path, *, title: str | None,
         mark_epochs: bool, logy: bool) -> list[Path]:
    figure, axes = plt.subplots(figsize=(9, 5.5))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for index, run in enumerate(runs):
        color = colors[index % len(colors)]
        label = f"{run['name']} ({run['loss_mode']})"
        if run["train"]:
            x, y = zip(*run["train"])
            axes.plot(x, y, color=color, alpha=0.75, linewidth=1.2,
                      label=f"{label} train")
        if run["dev"]:
            x, y = zip(*run["dev"])
            axes.plot(x, y, color=color, linestyle="--", marker="o", markersize=4,
                      linewidth=1.6, label=f"{label} dev (assistant tokens)")
        if mark_epochs:
            for boundary in run["epochs"]:
                axes.axvline(boundary, color=color, alpha=0.12, linewidth=0.8)

    axes.set_xlabel("tokens_processed (non-padding input tokens)")
    axes.set_ylabel("cross entropy per supervised token (nats)")
    if logy:
        axes.set_yscale("log")
    axes.grid(alpha=0.25)
    axes.legend(fontsize=8)
    if title:
        axes.set_title(title)
    elif len(runs) == 1:
        run = runs[0]
        detail = ""
        if run["tokens_processed"] and run["tokens_supervised"]:
            detail = (f" — {run['tokens_processed']:,} processed, "
                      f"{run['tokens_supervised']:,} supervised")
        axes.set_title(f"SFT: {run['name']}{detail}")
    else:
        axes.set_title("SFT arms: dev loss is always the response mask")

    figure.tight_layout()
    written = []
    for suffix in (".png", ".svg"):
        target = out.with_suffix(suffix)
        target.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(target, dpi=150)
        written.append(target)
    plt.close(figure)
    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="Run directories")
    parser.add_argument("--out", type=Path, default=None,
                        help="Output path without suffix (default: <first run>/losses)")
    parser.add_argument("--title", default=None)
    parser.add_argument("--mark-epochs", action=argparse.BooleanOptionalAction, default=True,
                        help="Faint vertical line at each epoch boundary")
    parser.add_argument("--log-y", action="store_true", help="Logarithmic loss axis")
    args = parser.parse_args(argv)

    runs = [read_run(directory) for directory in args.runs]
    if not any(run["train"] for run in runs):
        raise SystemExit("No training records found; has the run logged anything yet?")
    out = args.out or (args.runs[0] / "losses")
    for path in plot(runs, out, title=args.title, mark_epochs=args.mark_epochs,
                     logy=args.log_y):
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
