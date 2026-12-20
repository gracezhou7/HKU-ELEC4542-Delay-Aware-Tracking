"""Validation search for learning rate, weight decay, and dropout.

LSTM, Transformer, and PVT++P_M see the same config list and the same number
of epochs in every trial (SEARCH_EPOCHS, equal budget, no early stopping).
The winner is the config with the lowest mean validation FDE. The test split
is not used.
"""

from __future__ import annotations


import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import json
from pathlib import Path

from data.protocol import SEARCH_CONFIGS, SEARCH_EPOCHS
from tools.train import train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Equal-budget validation search")
    parser.add_argument("--root", default="data/raw")
    parser.add_argument("--models", nargs="+", default=["lstm", "transformer", "pvt"])
    parser.add_argument("--epochs", type=int, default=SEARCH_EPOCHS)
    parser.add_argument("--out", default="results/hparam_search.json")
    parser.add_argument("--run-root", default="runs/search")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--load-images", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = {"epochs_per_trial": args.epochs, "configs": list(SEARCH_CONFIGS), "models": {}}
    for model_name in args.models:
        trials = []
        print("=== {} : {} configs x {} epochs ===".format(model_name, len(SEARCH_CONFIGS), args.epochs))
        for index, config in enumerate(SEARCH_CONFIGS):
            output_dir = Path(args.run_root) / model_name / "trial{:02d}".format(index)
            summary = train_model(
                model_name=model_name,
                root=args.root,
                output_dir=str(output_dir),
                epochs=args.epochs,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                lr=config["lr"],
                weight_decay=config["weight_decay"],
                dropout=config["dropout"],
                seed=args.seed,
                early_stop_patience=0,
                allow_missing=args.allow_missing,
                load_images=args.load_images,
                max_batches=args.max_batches,
                device=args.device,
            )
            trials.append(
                {
                    "trial": index,
                    **config,
                    "best_val_fde": summary["best_val_fde"],
                    "best_epoch": summary["best_epoch"],
                    "output_dir": str(output_dir),
                }
            )
            print(
                "trial {:02d} lr={} wd={} drop={} val_FDE {:.4f}".format(
                    index, config["lr"], config["weight_decay"], config["dropout"], summary["best_val_fde"]
                )
            )
        winner = min(trials, key=lambda item: item["best_val_fde"])
        report["models"][model_name] = {"winner": winner, "trials": trials}
        print("winner", model_name, winner)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("saved {}".format(out))


if __name__ == "__main__":
    main()
