"""Pick Kalman process-noise scales on the validation split.

q is the scalar in the analytical discrete white-noise Q. r is fixed.
The selected value is the one with the lowest mean validation FDE (the
primary metric); validation ADE is also recorded for reference. Test
episodes are not loaded.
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

import numpy as np
import torch

from core.baselines import ca_kalman_trajectory, cv_kalman_trajectory, imm_trajectory
from data.datasets import build_eval_loaders
from data.protocol import EVAL_DELAYS_MS, KALMAN_R, TRAJ_STEPS
from data.splits import assert_protocol_splits, discover_splits
from core.metrics import box_center, trajectory_ade, trajectory_fde
from tools.train import choose_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune Kalman q on validation ADE")
    parser.add_argument("--root", default="data/raw")
    parser.add_argument("--out", default="results/kalman_q.json")
    parser.add_argument("--delays", type=float, nargs="+", default=list(EVAL_DELAYS_MS))
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--r", type=float, default=KALMAN_R)
    parser.add_argument("--q-min", type=float, default=1e-1)
    parser.add_argument("--q-max", type=float, default=1e6)
    parser.add_argument("--q-count", type=int, default=8)
    parser.add_argument("--imm-count", type=int, default=5)
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def _prepare(loader, max_batches: int) -> list[dict]:
    prepared = []
    for index, batch in enumerate(loader):
        if max_batches and index >= max_batches:
            break
        datasets = batch["dataset"]
        if isinstance(datasets, str):
            datasets = [datasets] * batch["history_boxes"].shape[0]
        prepared.append(
            {
                "history_boxes": batch["history_boxes"].float(),
                "delay_ms": batch["delay_ms"].float(),
                "fps": batch["fps"].float(),
                "gt": box_center(batch["trajectory_boxes"].float()),
                "dataset": list(datasets),
            }
        )
    return prepared


def _accumulate(pred: torch.Tensor, gt: torch.Tensor, datasets: list[str], pools: dict) -> None:
    metrics = {
        "fde": trajectory_fde(pred, gt).detach(),
        "ade": trajectory_ade(pred, gt).detach(),
    }
    for metric_name, values in metrics.items():
        metric_pools = pools[metric_name]
        metric_pools["all"].append(values.cpu())
        for name in sorted(set(datasets)):
            mask = torch.tensor([item == name for item in datasets], device=values.device)
            metric_pools.setdefault(name, []).append(values[mask].cpu())


def _mean(chunks) -> float:
    if not chunks:
        return float("inf")
    values = torch.cat(chunks)
    if values.numel() == 0:
        return float("inf")
    return float(values.mean())


def _search(cached, predict, grid_points, device) -> list[dict]:
    trials = []
    for point in grid_points:
        label, kwargs = point
        pools = {"fde": {"all": []}, "ade": {"all": []}}
        for batches in cached.values():
            for batch in batches:
                moved = {
                    "history_boxes": batch["history_boxes"].to(device),
                    "delay_ms": batch["delay_ms"].to(device),
                    "fps": batch["fps"].to(device),
                }
                pred = predict(moved, **kwargs)
                _accumulate(pred, batch["gt"].to(device), batch["dataset"], pools)
        record = {
            "label": label,
            "val_fde": _mean(pools["fde"]["all"]),
            "val_ade": _mean(pools["ade"]["all"]),
            **kwargs,
        }
        record["per_dataset_fde"] = {
            key: _mean(value) for key, value in pools["fde"].items() if key != "all"
        }
        record["per_dataset_ade"] = {
            key: _mean(value) for key, value in pools["ade"].items() if key != "all"
        }
        trials.append(record)
        print(
            "  {} val_FDE {:.4f} val_ADE {:.4f}".format(
                label, record["val_fde"], record["val_ade"]
            )
        )
    return trials


def _best(trials: list[dict]) -> dict:
    return min(trials, key=lambda item: (item["val_fde"], item["val_ade"], item["label"]))


def main() -> None:
    args = parse_args()
    device = choose_device(args.device)
    splits = discover_splits(args.root, strict=not args.allow_missing)
    assert_protocol_splits(splits, require_dtb=not args.allow_missing)
    loaders = build_eval_loaders(
        root=args.root,
        delays_ms=tuple(args.delays),
        split="val",
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        strict=not args.allow_missing,
    )
    cached = {float(delay): _prepare(loader, args.max_batches) for delay, loader in loaders.items()}
    del loaders
    print("cached val delays {}".format(sorted(cached)))

    q_grid = np.logspace(np.log10(args.q_min), np.log10(args.q_max), args.q_count)
    imm_grid = np.logspace(np.log10(args.q_min), np.log10(args.q_max), args.imm_count)

    print("CV grid")
    cv_trials = _search(
        cached,
        lambda batch, q: cv_kalman_trajectory(batch, TRAJ_STEPS, q, args.r),
        [("q={:.4g}".format(q), {"q": float(q)}) for q in q_grid],
        device,
    )
    print("CA grid")
    ca_trials = _search(
        cached,
        lambda batch, q: ca_kalman_trajectory(batch, TRAJ_STEPS, q, args.r),
        [("q={:.4g}".format(q), {"q": float(q)}) for q in q_grid],
        device,
    )
    print("IMM grid")
    imm_points = []
    for q_cv in imm_grid:
        for q_ca in imm_grid:
            imm_points.append(
                (
                    "q_cv={:.4g}, q_ca={:.4g}".format(q_cv, q_ca),
                    {"q_cv": float(q_cv), "q_ca": float(q_ca)},
                )
            )
    imm_trials = _search(
        cached,
        lambda batch, q_cv, q_ca: imm_trajectory(batch, TRAJ_STEPS, q_cv, q_ca, args.r),
        imm_points,
        device,
    )

    best_cv = _best(cv_trials)
    best_ca = _best(ca_trials)
    best_imm = _best(imm_trials)

    def dump_trial(trial):
        return {
            "label": trial["label"],
            "val_fde": trial["val_fde"],
            "val_ade": trial["val_ade"],
            **{
                key: value
                for key, value in trial.items()
                if key not in (
                    "label", "val_fde", "val_ade",
                    "per_dataset_fde", "per_dataset_ade",
                )
            },
            "per_dataset_fde": trial["per_dataset_fde"],
            "per_dataset_ade": trial["per_dataset_ade"],
        }

    payload = {
        "r": args.r,
        "selection": "minimum mean validation FDE, pooled over the delay grid",
        "cv_kalman": {
            "q": best_cv["q"],
            "val_fde": best_cv["val_fde"],
            "val_ade": best_cv["val_ade"],
            "per_dataset_fde": best_cv["per_dataset_fde"],
            "per_dataset_ade": best_cv["per_dataset_ade"],
        },
        "ca_kalman": {
            "q": best_ca["q"],
            "val_fde": best_ca["val_fde"],
            "val_ade": best_ca["val_ade"],
            "per_dataset_fde": best_ca["per_dataset_fde"],
            "per_dataset_ade": best_ca["per_dataset_ade"],
        },
        "imm": {
            "q_cv": best_imm["q_cv"],
            "q_ca": best_imm["q_ca"],
            "val_fde": best_imm["val_fde"],
            "val_ade": best_imm["val_ade"],
            "per_dataset_fde": best_imm["per_dataset_fde"],
            "per_dataset_ade": best_imm["per_dataset_ade"],
        },
        "cv_trials": [dump_trial(trial) for trial in cv_trials],
        "ca_trials": [dump_trial(trial) for trial in ca_trials],
        "imm_trials": [dump_trial(trial) for trial in imm_trials],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("saved {}".format(out))
    print(
        "chosen cv q={:.4g} (FDE {:.3f})  ca q={:.4g} (FDE {:.3f})  imm q_cv={:.4g} q_ca={:.4g} (FDE {:.3f})".format(
            best_cv["q"], best_cv["val_fde"], best_ca["q"], best_ca["val_fde"],
            best_imm["q_cv"], best_imm["q_ca"], best_imm["val_fde"],
        )
    )


if __name__ == "__main__":
    main()
