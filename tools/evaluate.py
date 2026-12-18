"""Evaluate classical baselines and optionally a trained learned model.

The evaluation uses build_eval_loaders(), which shares the same anchors across
all delays and all methods.  Results are written per (method, dataset, delay)
so the report can show DanceTrack / MOT17 / DTB70 separately.

Examples:
    python tools/evaluate.py --config configs/baselines.json
    python tools/evaluate.py --config configs/eval_lstm.json
    python tools/evaluate.py --root data/raw --split test \
        --checkpoint runs/lstm_seed0/best.pt --method-name lstm_seed0 \
        --out results/eval_lstm.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch

from core.baselines import (
    ca_kalman,
    cv_kalman,
    linear_extrapolation,
    no_compensation,
    polynomial_extrapolation,
)
from core.metrics import box_center, center_error, normalized_center_error, success_rate
from data import build_eval_loaders
from models import build_model, target_centers_from_motion
from tools.config import parse_with_config


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate delay-aware tracking baselines/models")
    p.add_argument("--config", default="", help="optional JSON config file; CLI options override it")
    p.add_argument("--root", default="data/raw")
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--delays", type=float, nargs="+", default=[33, 66, 100, 133, 166, 200])
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--history", type=int, default=8)
    p.add_argument("--stride", type=int, default=1,
                   help="evaluation stride; 1 gives more test samples than train stride=8")
    p.add_argument("--checkpoint", default="")
    p.add_argument("--method-name", default="")
    p.add_argument("--no-baselines", action="store_true")
    p.add_argument("--out", default="results/eval.csv")
    p.add_argument("--max-batches", type=int, default=0)
    p.add_argument("--allow-missing", action="store_true")
    p.add_argument("--device", default="auto")
    p.add_argument("--kalman-q", type=float, default=1.0)
    p.add_argument("--kalman-r", type=float, default=0.01)
    p.add_argument("--poly-degree", type=int, default=2)
    return parse_with_config(p, argv)


def choose_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def baseline_functions(args) -> dict:
    funcs = {
        "no_comp": no_compensation,
        "linear": linear_extrapolation,
        "cv_kalman": lambda b: cv_kalman(b, q=args.kalman_q, r=args.kalman_r),
        "ca_kalman": lambda b: ca_kalman(b, q=args.kalman_q, r=args.kalman_r),
        "polynomial": lambda b: polynomial_extrapolation(b, degree=args.poly_degree),
    }
    return funcs


def main() -> None:
    args = parse_args()
    device = choose_device(args.device)
    ckpt = None
    model = None
    model_name = args.method_name
    no_delay = False
    history = args.history
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model = build_model(ckpt["model"], **ckpt["model_kwargs"]).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        no_delay = bool(ckpt.get("no_delay", False))
        history = int(ckpt.get("history", args.history))
        model_name = model_name or f"{ckpt['model']}_seed{ckpt.get('args', {}).get('seed', '?')}"
        print(f"loaded {args.checkpoint}: model={ckpt['model']} history={history} no_delay={no_delay}")

    loaders = build_eval_loaders(
        root=args.root,
        delays_ms=tuple(args.delays),
        split=args.split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        history=history,
        stride=args.stride,
        delay_range_ms=(33.0, 200.0),
        strict=not args.allow_missing,
    )

    # (method, dataset, delay) -> list of per-sample errors
    errors: dict[tuple[str, str, float], list[torch.Tensor]] = defaultdict(list)
    norm_errors: dict[tuple[str, str, float], list[torch.Tensor]] = defaultdict(list)
    success: dict[tuple[str, str, float], list[torch.Tensor]] = defaultdict(list)
    timing = defaultdict(lambda: [0.0, 0])  # method -> [seconds, samples]
    params = {}
    if model is not None:
        params[model_name] = sum(p.numel() for p in model.parameters())

    for delay, loader in loaders.items():
        print(f"delay={delay} ms: {len(loader)} batches")
        for batch_idx, batch in enumerate(loader):
            if args.max_batches and batch_idx >= args.max_batches:
                break
            target_boxes = batch["target_box"].float()
            target_centers = box_center(target_boxes)
            data_sets = batch.get("dataset")
            if data_sets is None:
                data_sets = ["unknown"] * len(target_centers)
            if isinstance(data_sets, str):
                data_sets = [data_sets] * len(target_centers)

            methods = {}
            if not args.no_baselines:
                for method_name, method_fn in baseline_functions(args).items():
                    methods[method_name] = method_fn(batch)

            # Learned model forward.
            if model is not None:
                motion = batch["normalized_motion"].to(device).float()
                intervals = batch["time_intervals"].to(device).float()
                delay_enc = batch["delay_encoding"].to(device).float()
                if no_delay:
                    delay_enc = torch.zeros_like(delay_enc)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad():
                    pred_motion = model(motion, intervals, delay_enc)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                timing[model_name][0] += time.perf_counter() - t0
                timing[model_name][1] += len(pred_motion)
                pred_centers = target_centers_from_motion(
                    batch["history_boxes"][:, -1].to(device).float(), pred_motion
                ).cpu()
                methods[model_name] = pred_centers

            for method, pred_centers in methods.items():
                pred_centers = pred_centers.float().cpu()
                err = center_error(pred_centers, target_centers)
                norm = normalized_center_error(pred_centers, target_centers, target_boxes)
                ok = success_rate(pred_centers, target_centers, target_boxes)
                # group by dataset name for this batch
                for dataset_name in sorted(set(data_sets)):
                    mask = torch.tensor([d == dataset_name for d in data_sets])
                    key = (method, dataset_name, float(delay))
                    if mask.any():
                        errors[key].append(err[mask])
                        norm_errors[key].append(norm[mask])
                        success[key].append(ok[mask])

    rows = []
    for (method, dataset, delay), chunks in errors.items():
        err = torch.cat(chunks)
        nerr = torch.cat(norm_errors[(method, dataset, delay)])
        ok = torch.cat(success[(method, dataset, delay)])
        ms = 0.0
        if method in timing and timing[method][1] > 0:
            ms = timing[method][0] / timing[method][1] * 1000.0
        rows.append({
            "method": method,
            "dataset": dataset,
            "delay_ms": delay,
            "n": int(err.numel()),
            "fde": float(err.mean().item()),
            "fde_std": float(err.std(unbiased=False).item()) if err.numel() > 1 else 0.0,
            "norm_fde": float(nerr.mean().item()),
            "success_0.5diag": float(ok.mean().item()),
            "params": params.get(method, 0),
            "ms_per_sample": ms,
        })

    rows.sort(key=lambda r: (r["dataset"], r["delay_ms"], r["method"]))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved {len(rows)} rows to {out}\n")
    print(f"{'dataset':10s} {'delay':>7s} {'method':15s} {'n':>8s} {'FDE':>9s}")
    for r in rows:
        print(f"{r['dataset']:10s} {r['delay_ms']:7.0f} {r['method']:15s} {r['n']:8d} {r['fde']:9.2f}")


if __name__ == "__main__":
    main()
