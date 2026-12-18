"""Plot FDE-vs-delay curves from one or more evaluate.py CSV files."""

from __future__ import annotations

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
                row["fde"] = float(row["fde"])
                row["fde_std"] = float(row.get("fde_std", 0.0))
                rows.append(row)
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("csvs", nargs="+")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--baselines-only", action="store_true")
    p.add_argument("--exclude", nargs="*", default=[],
                   help="method names to omit, e.g. --exclude ca_kalman")
    p.add_argument("--no-ci", action="store_true", help="do not draw std bands")
    args = p.parse_args()

    rows = read_rows(args.csvs)
    datasets = sorted({r["dataset"] for r in rows})
    methods = sorted({r["method"] for r in rows})
    if args.baselines_only:
        methods = [m for m in methods if m in {"no_comp", "linear", "cv_kalman", "polynomial"}]
    methods = [m for m in methods if m not in set(args.exclude)]

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    for dataset in datasets:
        fig, ax = plt.subplots(figsize=(7.0, 4.5))
        for method in methods:
            data = sorted(
                [(r["delay_ms"], r["fde"], r["fde_std"]) for r in rows
                 if r["dataset"] == dataset and r["method"] == method]
            )
            if not data:
                continue
            x = [d[0] for d in data]
            y = [d[1] for d in data]
            e = [d[2] for d in data]
            ax.plot(x, y, marker="o", label=method, linewidth=1.6)
            if not args.no_ci:
                ax.fill_between(x, [a - b for a, b in zip(y, e)],
                                [a + b for a, b in zip(y, e)], alpha=0.12)
        ax.set_xlabel("Delay (ms)")
        ax.set_ylabel("FDE (pixel, mean center error)")
        ax.set_title(f"{dataset}: FDE vs delay")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        out = Path(args.out_dir) / f"fde_vs_delay_{dataset}.png"
        fig.savefig(out, dpi=180)
        plt.close(fig)
        print("saved", out)


if __name__ == "__main__":
    main()
