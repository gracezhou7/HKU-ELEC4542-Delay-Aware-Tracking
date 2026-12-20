"""Plot error-vs-delay curves (FDE by default) from evaluate.py CSV files."""

from __future__ import annotations


import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def read_rows(paths):
    rows = []
    for path in paths:
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                row["delay_ms"] = float(row["delay_ms"])
                row["ade"] = float(row["ade"]) if "ade" in row and row["ade"] != "" else float(row["fde"])
                row["fde"] = float(row.get("fde", row["ade"]))
                rows.append(row)
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("csvs", nargs="+")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--baselines-only", action="store_true")
    p.add_argument("--exclude", nargs="*", default=[],
                   help="method names to omit, e.g. --exclude ca_kalman")
    p.add_argument("--metric", choices=["fde", "ade", "iou", "box_l1"], default="fde",
                   help="y-axis metric; FDE is the primary metric")
    p.add_argument("--no-ci", action="store_true", help="do not draw std bands")
    args = p.parse_args()

    rows = read_rows(args.csvs)
    datasets = sorted({r["dataset"] for r in rows})
    methods = sorted({r["method"] for r in rows})
    if args.baselines_only:
        methods = [m for m in methods if m in {"no_comp", "linear", "cv_kalman", "polynomial"}]
    methods = [m for m in methods if m not in set(args.exclude)]

    ylabel = {
        "fde": "FDE (pixels)",
        "ade": "ADE (pixels)",
        "iou": "Box IoU",
        "box_l1": "Box L1 (pixels)",
    }[args.metric]

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    for dataset in datasets:
        fig, ax = plt.subplots(figsize=(7.0, 4.5))
        for method in methods:
            data = sorted(
                (r["delay_ms"], float(r[args.metric])) for r in rows
                if r["dataset"] == dataset and r["method"] == method
                and args.metric in r and r[args.metric] != ""
            )
            if not data:
                continue
            x = [d[0] for d in data]
            y = [d[1] for d in data]
            ax.plot(x, y, marker="o", label=method, linewidth=1.6)
        ax.set_xlabel("Simulated delay (ms)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{dataset}: {args.metric.upper()} vs injected delay")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        out = Path(args.out_dir) / f"{args.metric}_vs_delay_{dataset}.png"
        fig.savefig(out, dpi=180)
        plt.close(fig)
        print("saved", out)


if __name__ == "__main__":
    main()
