"""Train the delay-aware LSTM, Transformer, and PVT++P_M predictors.

All three models use Smooth L1 loss on the 4D relative motion, AdamW, and the
same epoch count. The checkpoint is the epoch with the lowest mean validation
FDE. Validation delays are the shared evaluation grid; the test split is not
read here.

Example:
    python tools/train.py --model lstm --root data/raw --allow-missing
"""

from __future__ import annotations


import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from data.datasets import build_data_loaders, build_eval_loaders
from data.protocol import (
    DELAY_MAX_MS,
    DELAY_MIN_MS,
    EARLY_STOP_PATIENCE,
    EVAL_DELAYS_MS,
    FINAL_EPOCHS,
    HISTORY,
    STRIDE,
    TRAJ_STEPS,
)
from data.splits import assert_protocol_splits, discover_splits
from core.metrics import box_center, trajectory_ade, trajectory_fde
from models import build_model, trajectory_from_motion
from tools.config import parse_with_config


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a delay-aware motion predictor")
    parser.add_argument("--config", default="", help="optional JSON config; CLI options override it")
    parser.add_argument("--model", choices=["lstm", "transformer", "pvt"], default="lstm")
    parser.add_argument("--root", default="data/raw")
    parser.add_argument("--output-dir", default="runs/lstm")
    parser.add_argument("--epochs", type=int, default=FINAL_EPOCHS)
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=EARLY_STOP_PATIENCE,
        help="stop after this many epochs without validation-FDE improvement; 0 disables",
    )
    parser.add_argument(
        "--lr-scheduler",
        choices=["cosine", "none"],
        default="cosine",
        help="per-epoch learning-rate schedule",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--history", type=int, default=HISTORY)
    parser.add_argument("--stride", type=int, default=STRIDE)
    parser.add_argument("--delay-min", type=float, default=DELAY_MIN_MS)
    parser.add_argument("--delay-max", type=float, default=DELAY_MAX_MS)
    parser.add_argument("--val-delays", type=float, nargs="+", default=list(EVAL_DELAYS_MS))
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-delay", action="store_true")
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--require-dtb", action="store_true")
    parser.add_argument("--load-images", action="store_true")
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--device", default="auto")
    return parse_with_config(parser, argv)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def model_kwargs(model_name: str, dropout: float) -> dict:
    """Architecture fixed by the protocol. Dropout is the searched width."""
    if model_name == "lstm":
        return {"hidden_size": 128, "num_layers": 2, "dropout": dropout, "delay_dim": 16}
    if model_name == "transformer":
        return {
            "d_model": 128,
            "nhead": 4,
            "num_layers": 6,
            "dim_feedforward": 512,
            "dropout": dropout,
            "delay_dim": 16,
        }
    if model_name == "pvt":
        return {"dropout": dropout, "delay_dim": 16}
    raise ValueError(model_name)


def forward_model(model, batch: dict, device: torch.device, no_delay: bool) -> torch.Tensor:
    motion = batch["normalized_motion"].to(device, non_blocking=True).float()
    intervals = batch["time_intervals"].to(device, non_blocking=True).float()
    delay = batch["delay_encoding"].to(device, non_blocking=True).float()
    if no_delay:
        delay = torch.zeros_like(delay)
    if getattr(model, "uses_frames", False) and "frames" in batch:
        frames = batch["frames"].to(device, non_blocking=True).float()
        has_visual = batch["has_visual"].to(device, non_blocking=True).float()
        return model(motion, intervals, delay, frames, has_visual)
    return model(motion, intervals, delay)


def _materialize(loader, max_batches: int) -> list:
    batches = []
    for index, batch in enumerate(loader):
        if max_batches and index >= max_batches:
            break
        batches.append(batch)
    return batches


@torch.no_grad()
def evaluate_cached(model, batches, device, no_delay: bool, steps: int) -> dict[str, float]:
    model.eval()
    fde_sum = ade_sum = 0.0
    count = 0
    for batch in batches:
        pred = forward_model(model, batch, device, no_delay)
        last = batch["history_boxes"][:, -1].to(device).float()
        traj = trajectory_from_motion(last, pred, steps)
        gt = box_center(batch["trajectory_boxes"].to(device).float())
        fde = trajectory_fde(traj, gt)
        ade = trajectory_ade(traj, gt)
        fde_sum += float(fde.sum().item())
        ade_sum += float(ade.sum().item())
        count += int(fde.numel())
    return {
        "fde": fde_sum / max(count, 1),
        "ade": ade_sum / max(count, 1),
        "n": count,
    }


def train_model(
    *,
    model_name: str,
    root: str,
    output_dir: str,
    epochs: int,
    batch_size: int = 256,
    num_workers: int = 4,
    history: int = HISTORY,
    stride: int = STRIDE,
    delay_min: float = DELAY_MIN_MS,
    delay_max: float = DELAY_MAX_MS,
    val_delays: tuple | list = EVAL_DELAYS_MS,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    dropout: float = 0.1,
    seed: int = 0,
    early_stop_patience: int = EARLY_STOP_PATIENCE,
    lr_scheduler: str = "cosine",
    no_delay: bool = False,
    allow_missing: bool = False,
    require_dtb: bool = False,
    load_images: bool = False,
    max_batches: int = 0,
    device: str = "auto",
) -> dict:
    """Train for up to ``epochs`` epochs and keep the best val FDE checkpoint."""
    set_seed(seed)
    device_t = choose_device(device)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = discover_splits(root, strict=not allow_missing)
    assert_protocol_splits(splits, require_dtb=require_dtb or not allow_missing)

    train_loader = build_data_loaders(
        root=root,
        batch_size=batch_size,
        num_workers=num_workers,
        history=history,
        stride=stride,
        delay_range_ms=(delay_min, delay_max),
        eval_delay_ms=min(100.0, delay_max),
        seed=4542,
        strict=not allow_missing,
        splits=("train",),
        load_images=load_images,
    )["train"]
    val_loaders = build_eval_loaders(
        root=root,
        delays_ms=tuple(val_delays),
        split="val",
        batch_size=batch_size,
        num_workers=num_workers,
        history=history,
        stride=stride,
        delay_range_ms=(delay_min, delay_max),
        strict=not allow_missing,
        load_images=load_images,
    )
    val_cache = {
        float(delay): _materialize(loader, max_batches)
        for delay, loader in val_loaders.items()
    }
    del val_loaders

    if early_stop_patience < 0:
        raise ValueError("early_stop_patience cannot be negative")
    if lr_scheduler not in ("cosine", "none"):
        raise ValueError("Unknown lr_scheduler {}".format(lr_scheduler))

    kwargs = model_kwargs(model_name, dropout)
    model = build_model(model_name, **kwargs).to(device_t)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = None
    if lr_scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.SmoothL1Loss()
    print(
        "device={} model={} params={} train_batches={} val_delays={}".format(
            device_t,
            model_name,
            sum(p.numel() for p in model.parameters()),
            len(train_loader),
            list(val_cache),
        )
    )

    best = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history_rows = []
    for epoch in range(1, epochs + 1):
        model.train()
        started = time.time()
        running = 0.0
        seen = 0
        for batch_index, batch in enumerate(train_loader):
            if max_batches and batch_index >= max_batches:
                break
            optimizer.zero_grad(set_to_none=True)
            pred = forward_model(model, batch, device_t, no_delay)
            target = batch["target_motion"].to(device_t).float()
            loss = loss_fn(pred, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            running += float(loss.item()) * pred.shape[0]
            seen += pred.shape[0]
        per_delay = {
            str(delay): evaluate_cached(model, batches, device_t, no_delay, TRAJ_STEPS)
            for delay, batches in val_cache.items()
        }
        val_fde = float(np.mean([item["fde"] for item in per_delay.values()]))
        val_ade = float(np.mean([item["ade"] for item in per_delay.values()]))
        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": running / max(seen, 1),
            "val_fde": val_fde,
            "val_ade": val_ade,
            "per_delay": per_delay,
            "seconds": round(time.time() - started, 2),
        }
        history_rows.append(row)
        print(
            "epoch {:03d} | loss {:.5f} | val_FDE {:.3f} | val_ADE {:.3f} | {:.1f}s".format(
                epoch, row["train_loss"], val_fde, val_ade, row["seconds"]
            )
        )
        if val_fde < best:
            best = val_fde
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model": model_name,
                    "model_kwargs": kwargs,
                    "state_dict": model.state_dict(),
                    "history": history,
                    "stride": stride,
                    "delay_min": delay_min,
                    "delay_max": delay_max,
                    "traj_steps": TRAJ_STEPS,
                    "no_delay": no_delay,
                    "load_images": load_images,
                    "epoch": epoch,
                    "val_fde": val_fde,
                    "val_ade": val_ade,
                    "seed": seed,
                },
                out_dir / "best.pt",
            )
            print("  saved {}".format(out_dir / "best.pt"))
        else:
            epochs_without_improvement += 1
        if scheduler is not None:
            scheduler.step()
        if early_stop_patience and epochs_without_improvement >= early_stop_patience:
            print(
                "early stop at epoch {}: no val FDE improvement for {} epochs".format(
                    epoch, early_stop_patience
                )
            )
            break

    summary = {
        "best_val_fde": best,
        "best_epoch": best_epoch,
        "epochs": epochs,
        "epochs_run": len(history_rows),
        "stopped_early": len(history_rows) < epochs,
        "early_stop_patience": early_stop_patience,
        "lr_scheduler": lr_scheduler,
        "history": history_rows,
        "model": model_name,
        "lr": lr,
        "weight_decay": weight_decay,
        "dropout": dropout,
        "seed": seed,
    }
    (out_dir / "history.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("done. best val FDE {:.3f} at epoch {}".format(best, best_epoch))
    return summary


def main() -> None:
    args = parse_args()
    train_model(
        model_name=args.model,
        root=args.root,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        history=args.history,
        stride=args.stride,
        delay_min=args.delay_min,
        delay_max=args.delay_max,
        val_delays=tuple(args.val_delays),
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        seed=args.seed,
        early_stop_patience=args.early_stop_patience,
        lr_scheduler=args.lr_scheduler,
        no_delay=args.no_delay,
        allow_missing=args.allow_missing,
        require_dtb=args.require_dtb,
        load_images=args.load_images,
        max_batches=args.max_batches,
        device=args.device,
    )


if __name__ == "__main__":
    main()
