"""Aggregate eval CSVs for multiple seeds into mean/std FDE tables.

Usage:
    python tools/aggregate_seeds.py --results results
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import re
import statistics
from collections import defaultdict


def read_rows(path):
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            row["delay_ms"] = float(row["delay_ms"])
            row["fde"] = float(row["fde"])
            yield row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="")
    args = p.parse_args()

    groups = defaultdict(list)  # (model,dataset,delay) -> [fde]
    for path in sorted(glob.glob(os.path.join(args.results, "eval_*_seed*.csv"))):
        base = os.path.basename(path)
        m = re.match(r"eval_(lstm|transformer)_seed(\d+)\.csv$", base)
        if not m:
            continue
        model = m.group(1)
        seed = m.group(2)
        for row in read_rows(path):
            if row.get("method") != f"{model}_seed{seed}":
                continue
            groups[(model, row["dataset"], row["delay_ms"])].append(row["fde"])

    out = args.out or os.path.join(args.results, "seed_summary.csv")
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "dataset", "delay_ms", "n_seeds", "mean_fde", "std_fde"])
        for key in sorted(groups):
            vals = groups[key]
            mean = statistics.mean(vals)
            std = statistics.stdev(vals) if len(vals) > 1 else 0.0
            writer.writerow([*key, len(vals), f"{mean:.4f}", f"{std:.4f}"])
            print(f"{key[0]:11s} {key[1]:10s} {key[2]:6.0f} n={len(vals)} mean={mean:.2f} std={std:.2f}")
    print("saved", out)


if __name__ == "__main__":
    main()
