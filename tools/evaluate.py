"""Evaluate every baseline and every trained model on the same episodes.

One pass builds the anchor set at the maximum delay and retargets it to each
injected delay, so observation windows and sample order match across methods.
Kalman q values come from ``tune_kalman.py``. Learned checkpoints are whatever
``train.py`` saved from validation FDE.

Example:
    python tools/evaluate.py --root data/raw --split test --allow-missing \
        --kalman-config results/kalman_q.json \
        --checkpoint checkpoints/lstm.pt checkpoints/transformer.pt checkpoints/pvt.pt \
        --out results/eval_test.csv \
        --per-sample results/per_sample_test.npz
"""

from __future__ import annotations


import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from core.baselines import baseline_forecasts
from data.datasets import build_eval_loaders
from data.protocol import EVAL_DELAYS_MS, HISTORY, KALMAN_R, STRIDE, TRAJ_STEPS
from data.splits import assert_protocol_splits, discover_splits
from core.metrics import (
    box_center,
    box_iou,
    box_l1,
    box_size_error,
    normalized_center_error,
    success_rate,
    trajectory_ade,
    trajectory_fde,
)
from models import build_model, target_boxes_from_motion, trajectory_from_motion
from tools.config import parse_with_config
from tools.train import choose_device, forward_model


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate delay-aware predictors")
    parser.add_argument("--config", default="", help="optional JSON config; CLI options override it")
    parser.add_argument("--root", default="data/raw")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--delays", type=float, nargs="+", default=list(EVAL_DELAYS_MS))
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--history", type=int, default=HISTORY)
    parser.add_argument("--stride", type=int, default=STRIDE)
    parser.add_argument("--checkpoint", nargs="*", default=[])
    parser.add_argument("--kalman-config", default="")
    parser.add_argument("--out", default="results/eval.csv")
    parser.add_argument("--per-sample", default="")
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--require-dtb", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--poly-degree", type=int, default=2)
    parser.add_argument("--kalman-r", type=float, default=KALMAN_R)
    parser.add_argument("--kalman-q", type=float, default=1.0)
    return parse_with_config(parser, argv)


def load_kalman(args) -> dict:
    chosen = {
        "r": args.kalman_r,
        "q_cv": args.kalman_q,
        "q_ca": args.kalman_q,
        "q_imm_cv": args.kalman_q,
        "q_imm_ca": args.kalman_q,
    }
    if not args.kalman_config:
        return chosen
    payload = json.loads(Path(args.kalman_config).read_text(encoding="utf-8"))
    chosen["r"] = float(payload.get("r", chosen["r"]))
    chosen["q_cv"] = float(payload["cv_kalman"]["q"])
    chosen["q_ca"] = float(payload["ca_kalman"]["q"])
    chosen["q_imm_cv"] = float(payload["imm"]["q_cv"])
    chosen["q_imm_ca"] = float(payload["imm"]["q_ca"])
    return chosen


def _names(value, count: int) -> list[str]:
    if isinstance(value, str):
        return [value] * count
    return [str(item) for item in value]


def _move_float(batch: dict, device: torch.device) -> dict:
    moved = {}
    for key, value in batch.items():
        if torch.is_tensor(value) and value.is_floating_point():
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def main() -> None:
    args = parse_args()
    device = choose_device(args.device)
    splits = discover_splits(args.root, strict=not args.allow_missing)
    assert_protocol_splits(splits, require_dtb=args.require_dtb or not args.allow_missing)
    kalman = load_kalman(args)
    print("kalman", {key: round(value, 6) if isinstance(value, float) else value for key, value in kalman.items()})

    models = []
    load_images = False
    for path in args.checkpoint:
        ckpt = torch.load(path, map_location=device, weights_only=False)
        model = build_model(ckpt["model"], **ckpt["model_kwargs"]).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        load_images = load_images or bool(ckpt.get("load_images", False))
        models.append((ckpt["model"], model, bool(ckpt.get("no_delay", False)), path))
        print("loaded {} from {}".format(ckpt["model"], path))

    loaders = build_eval_loaders(
        root=args.root,
        delays_ms=tuple(args.delays),
        split=args.split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        history=args.history,
        stride=args.stride,
        strict=not args.allow_missing,
        load_images=load_images,
    )

    method_names = None
    per_delay = {}
    pooled = defaultdict(lambda: defaultdict(list))

    reference_ids = None
    for delay, loader in loaders.items():
        print("delay {:.0f} ms, batches {}".format(delay, len(loader)))
        ade_chunks = defaultdict(list)
        fde_chunks = defaultdict(list)
        iou_chunks = defaultdict(list)
        box_l1_chunks = defaultdict(list)
        ids = []
        for batch_index, batch in enumerate(loader):
            if args.max_batches and batch_index >= args.max_batches:
                break
            count = batch["history_boxes"].shape[0]
            datasets = _names(batch["dataset"], count)
            sequences = _names(batch["sequence"], count)
            tracks = batch["track_id"].reshape(-1).tolist()
            anchors = batch["anchor_frame"].reshape(-1).tolist()
            ids.extend(zip(datasets, sequences, tracks, anchors))

            device_batch = _move_float(batch, device)
            gt = box_center(device_batch["trajectory_boxes"])
            forecasts, endpoint_boxes = baseline_forecasts(
                device_batch,
                steps=TRAJ_STEPS,
                q_cv=kalman["q_cv"],
                q_ca=kalman["q_ca"],
                q_imm_cv=kalman["q_imm_cv"],
                q_imm_ca=kalman["q_imm_ca"],
                r=kalman["r"],
                poly_degree=args.poly_degree,
            )
            last = device_batch["history_boxes"][:, -1]
            with torch.no_grad():
                for name, model, no_delay, _path in models:
                    pred_motion = forward_model(model, batch, device, no_delay)
                    forecasts[name] = trajectory_from_motion(last, pred_motion, TRAJ_STEPS)
                    endpoint_boxes[name] = target_boxes_from_motion(last, pred_motion)

            if method_names is None:
                method_names = list(forecasts)
            endpoint_gt = gt[:, -1]
            target_boxes = device_batch["target_box"]
            for name, pred in forecasts.items():
                ade = trajectory_ade(pred, gt).detach().cpu()
                fde = trajectory_fde(pred, gt).detach().cpu()
                iou = box_iou(endpoint_boxes[name], target_boxes).detach().cpu()
                size_err = box_size_error(endpoint_boxes[name], target_boxes).detach().cpu()
                l1_box = box_l1(endpoint_boxes[name], target_boxes).detach().cpu()
                ade_chunks[name].append(ade)
                fde_chunks[name].append(fde)
                iou_chunks[name].append(iou)
                box_l1_chunks[name].append(l1_box)
                norm = normalized_center_error(pred[:, -1], endpoint_gt, target_boxes).detach().cpu()
                ok = success_rate(pred[:, -1], endpoint_gt, target_boxes).detach().cpu()
                for dataset_name in sorted(set(datasets)):
                    mask = torch.tensor([item == dataset_name for item in datasets])
                    key = (name, dataset_name, float(delay))
                    pooled[key]["ade"].append(ade[mask])
                    pooled[key]["fde"].append(fde[mask])
                    pooled[key]["norm"].append(norm[mask])
                    pooled[key]["success"].append(ok[mask])
                    pooled[key]["iou"].append(iou[mask])
                    pooled[key]["size_err"].append(size_err[mask])
                    pooled[key]["box_l1"].append(l1_box[mask])

        packed_ids = np.array(ids, dtype=object)
        if reference_ids is None:
            reference_ids = packed_ids
        elif packed_ids.shape != reference_ids.shape or not np.array_equal(packed_ids, reference_ids):
            raise RuntimeError("Evaluation episodes differ across delays; refusing an unpaired comparison")
        per_delay[float(delay)] = {
            name: (
                torch.cat(ade_chunks[name]).numpy(),
                torch.cat(fde_chunks[name]).numpy(),
                torch.cat(iou_chunks[name]).numpy(),
                torch.cat(box_l1_chunks[name]).numpy(),
            )
            for name in method_names
        }

    rows = []
    for (method, dataset, delay), chunks in pooled.items():
        ade = torch.cat(chunks["ade"])
        fde = torch.cat(chunks["fde"])
        norm = torch.cat(chunks["norm"])
        ok = torch.cat(chunks["success"])
        iou = torch.cat(chunks["iou"])
        size_err = torch.cat(chunks["size_err"])
        l1_box = torch.cat(chunks["box_l1"])
        rows.append(
            {
                "method": method,
                "dataset": dataset,
                "delay_ms": delay,
                "n": int(ade.numel()),
                "ade": float(ade.mean()),
                "ade_std": float(ade.std(unbiased=False)) if ade.numel() > 1 else 0.0,
                "fde": float(fde.mean()),
                "fde_std": float(fde.std(unbiased=False)) if fde.numel() > 1 else 0.0,
                "norm_fde": float(norm.mean()),
                "success_0.5diag": float(ok.mean()),
                "iou": float(iou.mean()),
                "width_mae": float(size_err[:, 0].mean()),
                "height_mae": float(size_err[:, 1].mean()),
                "box_l1": float(l1_box.mean()),
            }
        )
    rows.sort(key=lambda row: (row["dataset"], row["delay_ms"], row["method"]))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(f=handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("saved {}".format(out))
    print("{:12s} {:>7s} {:14s} {:>8s} {:>8s} {:>8s}".format("dataset", "delay", "method", "n", "ADE", "FDE"))
    for row in rows:
        print(
            "{:12s} {:7.0f} {:14s} {:8d} {:8.2f} {:8.2f}".format(
                row["dataset"], row["delay_ms"], row["method"], row["n"], row["ade"], row["fde"]
            )
        )

    if args.per_sample:
        delays = [float(item) for item in args.delays]
        ade = np.stack(
            [
                np.stack([per_delay[delay][name][0] for name in method_names], axis=0)
                for delay in delays
            ],
            axis=0,
        )
        fde = np.stack(
            [
                np.stack([per_delay[delay][name][1] for name in method_names], axis=0)
                for delay in delays
            ],
            axis=0,
        )
        iou = np.stack(
            [
                np.stack([per_delay[delay][name][2] for name in method_names], axis=0)
                for delay in delays
            ],
            axis=0,
        )
        box_l1_values = np.stack(
            [
                np.stack([per_delay[delay][name][3] for name in method_names], axis=0)
                for delay in delays
            ],
            axis=0,
        )
        per_path = Path(args.per_sample)
        per_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            per_path,
            delay_ms=np.asarray(delays, dtype=np.float32),
            methods=np.asarray(method_names),
            dataset=reference_ids[:, 0].astype(str),
            sequence=reference_ids[:, 1].astype(str),
            track_id=reference_ids[:, 2].astype(np.int64),
            anchor_frame=reference_ids[:, 3].astype(np.int64),
            ade=ade.astype(np.float32),
            fde=fde.astype(np.float32),
            iou=iou.astype(np.float32),
            box_l1=box_l1_values.astype(np.float32),
        )
        print("saved {} ade shape {}".format(per_path, ade.shape))


if __name__ == "__main__":
    main()
