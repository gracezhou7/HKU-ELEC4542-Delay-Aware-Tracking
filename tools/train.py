"""Train LSTM / Transformer / motion-conv predictors for delay-aware tracking.

Example (from the repository root, with data in data/raw):
    python tools/train.py --config configs/lstm.json
    python tools/train.py --config configs/transformer.json
    python tools/train.py --model lstm --root data/raw --epochs 30 --seed 0

The training target is the 4-D relative target motion from the last observed
box.  Validation uses a fixed delay (default 100 ms) for checkpoint selection;
test evaluation at all delays is done by tools/evaluate.py.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn

from core.metrics import box_center, center_error
from data import build_data_loaders
from models import build_model, make_model_inputs, target_centers_from_motion
from tools.config import parse_with_config


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a delay-aware motion predictor")
    p.add_argument("--config", default="", help="optional JSON config file; CLI options override it")
    p.add_argument("--model", choices=["lstm", "transformer", "conv"], default="lstm")
    p.add_argument("--root", default="data/raw")
    p.add_argument("--output-dir", default="runs/lstm_seed0")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--history", type=int, default=8)
    p.add_argument("--stride", type=int, default=8)
    p.add_argument("--delay-min", type=float, default=33.0)
    p.add_argument("--delay-max", type=float, default=200.0)
    p.add_argument("--val-delay", type=float, default=100.0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--no-delay", action="store_true", help="zero the delay encoding for the no-Δ ablation")
    p.add_argument("--allow-missing", action="store_true", help="skip absent datasets")
    p.add_argument("--max-batches", type=int, default=0, help="debug: stop after this many batches per epoch")
    p.add_argument("--device", default="auto")
    return parse_with_config(p, argv)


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


def model_kwargs(args: argparse.Namespace) -> dict:
    if args.model == "lstm":
        return {
            "hidden_size": args.hidden,
            "num_layers": args.layers,
            "dropout": args.dropout,
            "delay_dim": 16,
        }
    if args.model == "transformer":
        return {
            "d_model": args.hidden,
            "nhead": 4,
            "num_layers": 6,
            "dim_feedforward": 4 * args.hidden,
            "dropout": args.dropout,
            "delay_dim": 16,
        }
    return {"channels": 64, "delay_dim": 16, "dropout": args.dropout}


def forward(model, batch: dict, device: torch.device, no_delay: bool) -> torch.Tensor:
    motion, intervals, delay = make_model_inputs(batch)
    if no_delay:
        delay = torch.zeros_like(delay)
    return model(motion.to(device), intervals.to(device), delay.to(device))


def batch_fde(pred_motion: torch.Tensor, batch: dict, device: torch.device) -> float:
    last = batch["history_boxes"][:, -1].to(device)
    pred_centers = target_centers_from_motion(last, pred_motion)
    target_centers = box_center(batch["target_box"].to(device))
    return float(center_error(pred_centers, target_centers).mean().item())


@torch.no_grad()
def evaluate_val(model, loader, device, no_delay: bool, max_batches: int = 0) -> float:
    model.eval()
    total, count = 0.0, 0
    for batch_idx, batch in enumerate(loader):
        if max_batches and batch_idx >= max_batches:
            break
        pred = forward(model, batch, device, no_delay)
        total += batch_fde(pred, batch, device) * len(pred)
        count += len(pred)
    return total / max(count, 1)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = choose_device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    loaders = build_data_loaders(
        root=args.root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        history=args.history,
        stride=args.stride,
        delay_range_ms=(args.delay_min, args.delay_max),
        eval_delay_ms=args.val_delay,
        strict=not args.allow_missing,
        seed=4542,
    )
    train_loader, val_loader = loaders["train"], loaders["val"]

    kwargs = model_kwargs(args)
    model = build_model(args.model, **kwargs).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.SmoothL1Loss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    print(f"device={device} model={args.model} params={sum(p.numel() for p in model.parameters()):,}")
    print(f"train batches={len(train_loader)} val batches={len(val_loader)}")
    best = float("inf")
    stale = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_start = time.time()
        running_loss, seen = 0.0, 0
        for batch_idx, batch in enumerate(train_loader):
            if args.max_batches and batch_idx >= args.max_batches:
                break
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            pred = forward(model, batch, device, args.no_delay)
            loss = loss_fn(pred, batch["target_motion"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            running_loss += float(loss.item()) * len(pred)
            seen += len(pred)
        scheduler.step()
        train_loss = running_loss / max(seen, 1)
        val_fde = evaluate_val(model, val_loader, device, args.no_delay, args.max_batches)
        entry = {"epoch": epoch, "train_loss": train_loss, "val_fde": val_fde,
                 "seconds": round(time.time() - epoch_start, 2)}
        history.append(entry)
        print(f"epoch {epoch:03d} | train_loss {train_loss:.4f} | val_FDE {val_fde:.3f} px | {entry['seconds']:.1f}s")

        if val_fde < best - 1e-4:
            best = val_fde
            stale = 0
            ckpt = {
                "model": args.model,
                "model_kwargs": kwargs,
                "state_dict": model.state_dict(),
                "history": args.history,
                "delay_min": args.delay_min,
                "delay_max": args.delay_max,
                "no_delay": args.no_delay,
                "epoch": epoch,
                "val_fde": val_fde,
                "args": vars(args),
            }
            torch.save(ckpt, out_dir / "best.pt")
            print(f"  saved best -> {out_dir / 'best.pt'}")
        else:
            stale += 1
            if stale >= args.patience:
                print(f"early stopping at epoch {epoch}")
                break

    with (out_dir / "history.json").open("w") as f:
        json.dump({"args": vars(args), "history": history, "best_val_fde": best}, f, indent=2)
    print(f"done. best val FDE={best:.3f} px; checkpoint={out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
