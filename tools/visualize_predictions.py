"""Generate delay-compensation tracking-style videos for all 9 methods.

The script reuses the project's existing data, model and baseline pipelines:

- ``data.datasets.SequenceWindowDataset`` builds the exact same history window,
  features, delay encoding and interpolated target box as training/evaluation.
- ``tools.visualize_tracking.predict_methods`` reuses ``core.baselines``,
  ``tools.train.forward_model`` and ``models.target_boxes_from_motion``.
- Kalman parameters are loaded from the same ``kalman_q.json`` used by
  ``tools/evaluate.py`` (auto-discovered when ``--kalman-config`` is omitted).

The model inputs only contain bounding boxes up to the anchor (last observed)
frame. Future ground-truth boxes are used only for drawing GT and computing
errors, never as model input.

Usage:
    python tools/visualize_predictions.py --dataset DTB70 --sequence Surfing03 \
        --delay 200 --methods all
    python tools/visualize_predictions.py --dataset DTB70 --sequence Surfing03 \
        --delay 200 --methods lstm transformer pvt

Outputs:
    outputs/visualizations/{dataset}/{sequence}/{delay}ms/
        {method}_{delay}ms.mp4
        comparison_{delay}ms.mp4
        predictions_{delay}ms.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch
from PIL import Image, ImageDraw

from core.baselines import BASELINE_NAMES, baseline_forecasts
from core.metrics import box_center, box_iou, box_l1, center_error
from data.annotations import SequenceAnnotations, SequenceSpec, load_sequence
from data.datasets import SequenceWindowDataset
from data.images import find_frame_file
from data.protocol import HISTORY, KALMAN_R, STRIDE, TRAJ_STEPS
from data.splits import discover_splits
from models import build_model, target_boxes_from_motion
from tools.config import parse_with_config
from tools.evaluate import load_kalman
from tools.train import choose_device, forward_model
from tools.visualize_tracking import (
    GT_COLOR,
    LAST_COLOR,
    TRAIL_COLOR,
    _crop_history_frames,
    _draw_scene,
    _draw_text_panel,
    _font,
    _load_panel,
    _save_gif,
    build_window_inputs,
    predict_methods,
)

Box = Tuple[float, float, float, float]

# The order used for --methods all and for the 3x3 comparison grid.
ALL_METHODS = (
    "no_comp",
    "linear",
    "polynomial",
    "cv_kalman",
    "ca_kalman",
    "imm",
    "lstm",
    "transformer",
    "pvt",
)
MODEL_METHODS = ("lstm", "transformer", "pvt")
BASELINE_METHOD_SET = set(BASELINE_NAMES)
PRED_COLOR = (255, 60, 60)

# Same metadata the evaluation pipeline uses for the delay encoding.
MAX_EVAL_DELAY_MS = 200.0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate per-method and comparison delay-compensation videos"
    )
    parser.add_argument("--config", default="", help="optional JSON config; CLI overrides it")
    parser.add_argument("--root", default="data/raw")
    parser.add_argument(
        "--dataset",
        default="DTB70",
        choices=["DTB70", "DanceTrack", "MOT17"],
    )
    parser.add_argument(
        "--split",
        choices=["train", "val", "test", "any"],
        default="test",
    )
    parser.add_argument(
        "--sequence",
        default="",
        help="sequence name; default picks the first sequence in the requested split",
    )
    parser.add_argument("--track-id", type=int, default=None)
    parser.add_argument(
        "--delay",
        "--delay-ms",
        dest="delay",
        type=float,
        default=200.0,
        help="simulated delay in milliseconds (tested grid: 33 66 100 133 166 200)",
    )
    parser.add_argument("--history", type=int, default=HISTORY)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["all"],
        help="'all' or a subset such as: lstm transformer pvt",
    )
    parser.add_argument("--output-root", default="outputs/visualizations")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument(
        "--kalman-config",
        default="",
        help="path to kalman_q.json; auto-discovered from results when omitted",
    )
    parser.add_argument("--kalman-r", type=float, default=KALMAN_R)
    parser.add_argument("--kalman-q", type=float, default=1.0)
    parser.add_argument("--poly-degree", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--resize-width",
        type=int,
        default=0,
        help="individual video width; 0 preserves original resolution",
    )
    parser.add_argument(
        "--comparison-panel-width",
        type=int,
        default=480,
        help="each panel width in the comparison mosaic; 0 preserves original resolution",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=0.0,
        help="output FPS; default uses the sequence native FPS",
    )
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument(
        "--format",
        choices=["auto", "mp4", "gif"],
        default="auto",
        help="auto uses MP4 when ffmpeg is available, otherwise GIF",
    )
    parser.add_argument("--no-csv", action="store_true")
    parser.add_argument(
        "--use-images",
        action="store_true",
        help="pass history crops to visual models (not needed by the current motion-only checkpoints)",
    )
    parser.add_argument(
        "--skip-individual",
        action="store_true",
        help="only generate the combined comparison video",
    )
    parser.add_argument(
        "--skip-comparison",
        action="store_true",
        help="only generate individual method videos",
    )
    parser.add_argument(
        "--verify",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="verify predictions against the evaluation pipeline before rendering",
    )
    return parse_with_config(parser, argv)


# ---------------------------------------------------------------------------
# Existing project protocol / data helpers
# ---------------------------------------------------------------------------


def _parse_methods(values: Sequence[str]) -> List[str]:
    tokens: List[str] = []
    for value in values:
        tokens.extend(part for part in value.replace(",", " ").split() if part)
    if not tokens:
        tokens = ["all"]
    if "all" in tokens:
        return list(ALL_METHODS)
    unknown = [name for name in tokens if name not in ALL_METHODS]
    if unknown:
        raise SystemExit(
            "Unknown method(s): {}. Available: {}".format(
                ", ".join(unknown), ", ".join(ALL_METHODS)
            )
        )
    requested = set(tokens)
    return [name for name in ALL_METHODS if name in requested]


def _spec_sequence_name(spec: SequenceSpec) -> str:
    if spec.format == "otb" or spec.annotation_path.name.startswith("groundtruth_rect"):
        return spec.annotation_path.parent.name
    return spec.annotation_path.parent.parent.name


def _sequence_dir(spec: SequenceSpec) -> Path:
    if spec.format == "otb" or spec.annotation_path.name.startswith("groundtruth_rect"):
        return spec.annotation_path.parent
    return spec.annotation_path.parent.parent


def find_sequence_spec(
    root: str, dataset: str, sequence: str, split: str
) -> Tuple[str, str, SequenceSpec]:
    splits = discover_splits(Path(root), strict=False)
    target = dataset.lower()
    matched_name = None
    matched_splits = None
    for name, dataset_splits in splits.items():
        if name.lower() == target:
            matched_name = name
            matched_splits = dataset_splits
            break
    if matched_splits is None:
        raise SystemExit(
            "Dataset {!r} was not found under {}. Available: {}".format(
                dataset, root, ", ".join(splits) or "(none)"
            )
        )

    split_order = ["train", "val", "test"] if split == "any" else [split]
    for split_name in split_order:
        specs = matched_splits.get(split_name, {})
        if sequence:
            if sequence in specs:
                return matched_name, split_name, specs[sequence]
            for spec in specs.values():
                if _spec_sequence_name(spec) == sequence:
                    return matched_name, split_name, spec
        elif specs:
            first_name = sorted(specs)[0]
            return matched_name, split_name, specs[first_name]

    available = sorted(
        name
        for split_name, specs in matched_splits.items()
        if split == "any" or split_name == split
        for name in specs
    )
    if sequence:
        raise SystemExit(
            "Sequence {!r} not found in {}/{} (split={}). Available: {}".format(
                sequence, matched_name, dataset, split, ", ".join(available)
            )
        )
    raise SystemExit(
        "No sequences found in {}/{} for split={}".format(matched_name, dataset, split)
    )


def _choose_track(
    sequence: SequenceAnnotations, track_id: Optional[int]
) -> Tuple[int, Dict[int, Box]]:
    tracks: Dict[int, Dict[int, Box]] = {}
    for frame_id, boxes in sequence.frames.items():
        for tid, box in boxes.items():
            tracks.setdefault(int(tid), {})[int(frame_id)] = box
    if not tracks:
        raise SystemExit("Sequence {} contains no valid boxes".format(sequence.name))
    if track_id is not None:
        if track_id not in tracks:
            raise SystemExit(
                "Track {} not found in {} (available: {})".format(
                    track_id, sequence.name, sorted(tracks)
                )
            )
        return int(track_id), tracks[track_id]
    best_id, best_track = max(tracks.items(), key=lambda item: len(item[1]))
    return int(best_id), best_track


def _sequence_with_track(
    sequence: SequenceAnnotations, track_id: int
) -> SequenceAnnotations:
    frames: Dict[int, Dict[int, Box]] = {}
    for frame_id, boxes in sequence.frames.items():
        if track_id in boxes:
            frames[int(frame_id)] = {int(track_id): boxes[track_id]}
    return SequenceAnnotations(
        name=sequence.name,
        fps=sequence.fps,
        frames=frames,
        image_width=sequence.image_width,
        image_height=sequence.image_height,
        dataset=sequence.dataset,
        image_dir=sequence.image_dir,
    )


def window_from_sample(sample: Mapping[str, Any]) -> Dict[str, Any]:
    """Convert a SequenceWindowDataset sample into predict_methods' window."""
    history = sample["history_boxes"].float()
    return {
        "history_frames": [int(v) for v in sample["frame_ids"].tolist()],
        "history_boxes": [
            tuple(float(x) for x in row) for row in history.tolist()
        ],
        "normalized_motion": sample["normalized_motion"].float(),
        "time_intervals": sample["time_intervals"].float(),
        "delay_encoding": sample["delay_encoding"].float(),
        "last_box": history[-1].clone(),
    }


def _center(box: Sequence[float]) -> Tuple[float, float]:
    return (float(box[0]) + float(box[2]) / 2.0, float(box[1]) + float(box[3]) / 2.0)


def _resolve_kalman_config(args: argparse.Namespace, dataset: str, split: str) -> str:
    if args.kalman_config:
        path = Path(args.kalman_config)
        if not path.is_file():
            raise SystemExit("Kalman config not found: {}".format(path))
        return str(path)
    candidates = [
        _REPO_ROOT / "results" / "kalman_q.json",
        _REPO_ROOT / "results" / "visualizations" / dataset / split / "kalman_q.json",
        _REPO_ROOT / "results" / "visualizations" / "DTB70" / "test" / "kalman_q.json",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return ""


def load_kalman_for_args(
    args: argparse.Namespace, dataset: str, split: str
) -> Dict[str, float]:
    config_path = _resolve_kalman_config(args, dataset, split)
    if config_path:
        print("[visualize] kalman config:", config_path)
    else:
        print(
            "[visualize] WARNING: kalman_q.json not found; using fallback "
            "q={} r={}".format(args.kalman_q, args.kalman_r)
        )
    ns = argparse.Namespace(
        kalman_config=config_path,
        kalman_r=args.kalman_r,
        kalman_q=args.kalman_q,
    )
    kalman = load_kalman(ns)
    print(
        "[visualize] kalman parameters:",
        {key: round(value, 6) if isinstance(value, float) else value
         for key, value in kalman.items()},
    )
    return kalman


def _resolve_checkpoint(method: str, checkpoint_dir: str) -> Path:
    base = Path(checkpoint_dir)
    if not base.is_absolute():
        base = _REPO_ROOT / base
    candidates = [
        base / "{}.pt".format(method),
        _REPO_ROOT / "runs" / method / "best.pt",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise SystemExit(
        "Checkpoint for {!r} not found. Checked: {}".format(
            method, ", ".join(str(path) for path in candidates)
        )
    )


def load_methods_for_visualization(
    method_names: Sequence[str],
    checkpoint_dir: str,
    device: torch.device,
    use_images: bool = False,
) -> List[Dict[str, Any]]:
    methods: List[Dict[str, Any]] = []
    for name in method_names:
        if name in BASELINE_METHOD_SET:
            methods.append({"name": name, "kind": "baseline"})
            continue
        path = _resolve_checkpoint(name, checkpoint_dir)
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        model_name = str(checkpoint.get("model", name))
        model = build_model(
            model_name, **checkpoint.get("model_kwargs", {})
        ).to(device)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        methods.append(
            {
                "name": name,
                "kind": "model",
                "model": model,
                "no_delay": bool(checkpoint.get("no_delay", False)),
                "load_images": bool(checkpoint.get("load_images", False)) or use_images,
                "checkpoint": str(path),
                "epoch": checkpoint.get("epoch"),
                "val_fde": checkpoint.get("val_fde"),
            }
        )
        print(
            "[visualize] loaded {} from {} (epoch={}, val_fde={})".format(
                name, path, checkpoint.get("epoch"), checkpoint.get("val_fde")
            )
        )
    return methods


# ---------------------------------------------------------------------------
# Prediction and verification against the evaluation pipeline
# ---------------------------------------------------------------------------


def _make_eval_like_sample(
    sequence: SequenceAnnotations,
    track_id: int,
    delay_ms: float,
    history: int,
    stride: int,
) -> SequenceWindowDataset:
    target_sequence = _sequence_with_track(sequence, track_id)
    return SequenceWindowDataset(
        target_sequence,
        history=history,
        stride=stride,
        delay_ms=float(delay_ms),
        max_delay_ms=max(MAX_EVAL_DELAY_MS, float(delay_ms)),
        load_images=False,
    )


def _prediction_differences(
    methods: Sequence[Dict[str, Any]],
    visual_predictions: Mapping[str, Tuple[Box, float]],
    sample: Mapping[str, Any],
    kalman: Mapping[str, float],
    device: torch.device,
    poly_degree: int,
    window: Optional[Mapping[str, Any]] = None,
    sequence: Optional[SequenceAnnotations] = None,
) -> float:
    """Compare visualizer predictions with the evaluation-style code path."""
    if not methods:
        return 0.0
    history_boxes = sample["history_boxes"].unsqueeze(0).float()
    delay_ms = sample["delay_ms"].reshape(1).float()
    fps = sample["fps"].reshape(1).float()
    base_batch = {
        "history_boxes": history_boxes,
        "delay_ms": delay_ms,
        "fps": fps,
    }
    _, reference_boxes = baseline_forecasts(
        base_batch,
        steps=TRAJ_STEPS,
        q_cv=kalman["q_cv"],
        q_ca=kalman["q_ca"],
        q_imm_cv=kalman["q_imm_cv"],
        q_imm_ca=kalman["q_imm_ca"],
        r=kalman["r"],
        poly_degree=poly_degree,
    )
    model_batch = {
        "normalized_motion": sample["normalized_motion"].unsqueeze(0).float(),
        "time_intervals": sample["time_intervals"].unsqueeze(0).float(),
        "delay_encoding": sample["delay_encoding"].unsqueeze(0).float(),
    }
    last = history_boxes[:, -1].to(device)
    max_diff = 0.0
    with torch.no_grad():
        for method in methods:
            name = method["name"]
            if method["kind"] == "baseline":
                ref = reference_boxes[name][0].detach().cpu().numpy()
            else:
                if (
                    method.get("load_images")
                    and getattr(method["model"], "uses_frames", False)
                    and window is not None
                    and sequence is not None
                ):
                    frames = _crop_history_frames(
                        sequence, window["history_frames"], window["history_boxes"]
                    )
                    if frames is not None:
                        model_batch["frames"] = frames.unsqueeze(0).to(device)
                        model_batch["has_visual"] = torch.tensor(
                            [1.0], dtype=torch.float32, device=device
                        )
                pred_motion = forward_model(
                    method["model"], model_batch, device, method["no_delay"]
                )
                ref = target_boxes_from_motion(last, pred_motion).cpu()[0].numpy()
            visual = np.asarray(visual_predictions[name][0], dtype=np.float32)
            max_diff = max(max_diff, float(np.max(np.abs(visual - ref))))
    return max_diff


def verify_predictions(
    sequence: SequenceAnnotations,
    track: Mapping[int, Box],
    track_id: int,
    delay_ms: float,
    history: int,
    methods: Sequence[Dict[str, Any]],
    kalman: Mapping[str, float],
    device: torch.device,
    poly_degree: int,
) -> Dict[str, float]:
    """Check visualizer features/predictions against evaluation sample path."""
    eval_dataset = _make_eval_like_sample(
        sequence, track_id, delay_ms, history=history, stride=STRIDE
    )
    if len(eval_dataset) == 0:
        raise SystemExit(
            "Verification failed: no evaluation samples for track {} at {} ms".format(
                track_id, delay_ms
            )
        )
    max_feature_diff = 0.0
    max_prediction_diff = 0.0
    max_future_leak_diff = 1.0
    for index in range(len(eval_dataset)):
        sample = eval_dataset[index]
        window = window_from_sample(sample)
        built = build_window_inputs(
            track,
            int(sample["anchor_frame"]),
            history,
            sequence.fps,
            float(delay_ms),
        )
        max_feature_diff = max(
            max_feature_diff,
            float(
                np.max(
                    np.abs(
                        np.asarray(window["history_boxes"], dtype=np.float32)
                        - np.asarray(built["history_boxes"], dtype=np.float32)
                    )
                )
            ),
            float(
                np.max(
                    np.abs(
                        sample["normalized_motion"].numpy()
                        - built["normalized_motion"].numpy()
                    )
                )
            ),
            float(
                np.max(
                    np.abs(
                        sample["time_intervals"].numpy()
                        - built["time_intervals"].numpy()
                    )
                )
            ),
            float(
                np.max(
                    np.abs(
                        sample["delay_encoding"].numpy()
                        - built["delay_encoding"].numpy()
                    )
                )
            ),
        )
        visual_predictions = predict_methods(
            methods,
            window,
            sequence,
            track,
            float(delay_ms),
            dict(kalman),
            device,
            poly_degree,
        )
        max_prediction_diff = max(
            max_prediction_diff,
            _prediction_differences(
                methods,
                visual_predictions,
                sample,
                kalman,
                device,
                poly_degree,
                window=window,
                sequence=sequence,
            ),
        )
        # Future-only label fields must not influence the model inputs.
        mutated = dict(sample)
        mutated["target_box"] = torch.full_like(sample["target_box"], 12345.0)
        mutated["trajectory_boxes"] = torch.full_like(
            sample["trajectory_boxes"], 54321.0
        )
        mutated["target_motion"] = torch.full_like(sample["target_motion"], -999.0)
        mutated_window = window_from_sample(mutated)
        max_future_leak_diff = min(
            max_future_leak_diff,
            float(
                np.max(
                    np.abs(
                        np.asarray(window["history_boxes"], dtype=np.float32)
                        - np.asarray(mutated_window["history_boxes"], dtype=np.float32)
                    )
                )
            ),
        )
    if max_feature_diff > 1e-5:
        raise SystemExit(
            "Verification failed: feature mismatch between visualization and "
            "evaluation dataset (max diff {:.6g})".format(max_feature_diff)
        )
    if max_prediction_diff > 1e-4:
        raise SystemExit(
            "Verification failed: prediction mismatch versus evaluation path "
            "(max diff {:.6g})".format(max_prediction_diff)
        )
    if max_future_leak_diff > 1e-6:
        raise SystemExit(
            "Verification failed: future GT fields changed model inputs"
        )
    print(
        "[verify] {} evaluation samples (stride={}): max feature diff={:.3g}, "
        "max prediction diff={:.3g}, future-GT leak diff={:.3g}".format(
            len(eval_dataset),
            STRIDE,
            max_feature_diff,
            max_prediction_diff,
            max_future_leak_diff,
        )
    )
    return {
        "samples": float(len(eval_dataset)),
        "max_feature_diff": max_feature_diff,
        "max_prediction_diff": max_prediction_diff,
        "max_future_leak_diff": max_future_leak_diff,
    }


def build_records(
    sequence: SequenceAnnotations,
    track: Mapping[int, Box],
    track_id: int,
    delay_ms: float,
    history: int,
    method_names: Sequence[str],
    methods: Sequence[Dict[str, Any]],
    kalman: Mapping[str, float],
    device: torch.device,
    poly_degree: int,
    start_frame: int = 0,
    end_frame: int = 0,
    max_frames: int = 0,
) -> Tuple[List[Dict[str, Any]], int]:
    """Build per-frame records using continuous stride=1 anchors."""
    target_sequence = _sequence_with_track(sequence, track_id)
    dataset = SequenceWindowDataset(
        target_sequence,
        history=history,
        stride=1,
        delay_ms=float(delay_ms),
        max_delay_ms=max(MAX_EVAL_DELAY_MS, float(delay_ms)),
        load_images=False,
    )
    records: List[Dict[str, Any]] = []
    missing_images = 0
    seen_display = set()
    for index in range(len(dataset)):
        sample = dataset[index]
        anchor_frame = int(sample["anchor_frame"])
        display_frame = int(sample["target_frame"])
        if start_frame and display_frame < start_frame:
            continue
        if end_frame and display_frame > end_frame:
            continue
        if display_frame in seen_display:
            continue
        if sequence.image_dir is None:
            missing_images += 1
            continue
        image_path = find_frame_file(sequence.image_dir, display_frame)
        if image_path is None:
            missing_images += 1
            continue
        window = window_from_sample(sample)
        raw_predictions = predict_methods(
            methods,
            window,
            sequence,
            track,
            float(delay_ms),
            dict(kalman),
            device,
            poly_degree,
        )
        target_box = tuple(float(value) for value in sample["target_box"].tolist())
        delayed_box = tuple(
            float(value) for value in sample["history_boxes"][-1].tolist()
        )
        history_boxes = window["history_boxes"]
        history_centers = [_center(box) for box in history_boxes]
        target_tensor = torch.tensor([target_box], dtype=torch.float32)
        target_center = box_center(target_tensor)
        predictions: Dict[str, Tuple[Box, float, float, float]] = {}
        for name in method_names:
            box = tuple(float(value) for value in raw_predictions[name][0])
            box_tensor = torch.tensor([box], dtype=torch.float32)
            error = float(
                center_error(box_center(box_tensor), target_center)[0].item()
            )
            iou = float(box_iou(box_tensor, target_tensor)[0].item())
            l1 = float(box_l1(box_tensor, target_tensor)[0].item())
            predictions[name] = (box, error, iou, l1)
        records.append(
            {
                "dataset": sequence.dataset,
                "sequence": sequence.name,
                "track_id": int(track_id),
                "anchor_frame": anchor_frame,
                "display_frame": display_frame,
                "target_frame_position": float(sample["target_frame_position"]),
                "target_time_ms": float(sample["target_time_ms"]),
                "fps": sequence.fps,
                "image_path": image_path,
                "history_boxes": history_boxes,
                "history_centers": history_centers,
                "delayed_box": delayed_box,
                "target_box": target_box,
                "predictions": predictions,
            }
        )
        seen_display.add(display_frame)
        if max_frames and len(records) >= max_frames:
            break
    return records, missing_images


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _render_individual_frame(
    record: Mapping[str, Any],
    dataset: str,
    sequence_name: str,
    track_id: int,
    method: str,
    delay_ms: float,
    fps: float,
    resize_width: int,
) -> Image.Image:
    base_image, scale = _load_panel(record["image_path"], resize_width)
    box, error, _, _ = record["predictions"][method]
    _draw_scene(
        base_image,
        scale,
        record["history_centers"],
        record["delayed_box"],
        record["target_box"],
        {method: (box, error)},
        {method: PRED_COLOR},
    )
    display_frame = int(record["display_frame"])
    timestamp_s = (display_frame - 1) / float(fps)
    lines = [
        (
            "{} | {} | track {}".format(dataset, sequence_name, track_id),
            (255, 255, 255),
        ),
        (
            "delay {:g} ms | anchor {} | frame {} | t={:.2f}s".format(
                delay_ms, record["anchor_frame"], display_frame, timestamp_s
            ),
            (255, 255, 255),
        ),
        ("Ground Truth (green)", GT_COLOR),
        ("Delayed Box (blue)", LAST_COLOR),
        ("Prediction (red)", PRED_COLOR),
        ("{}: {:.2f} px".format(method, error), PRED_COLOR),
    ]
    return _draw_text_panel(base_image, lines)


def _draw_swatch(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    color: Tuple[int, int, int],
    label: str,
    font: Any,
) -> int:
    size = max(10, font.size if hasattr(font, "size") else 12)
    draw.rectangle([x, y, x + size, y + size], fill=color)
    draw.text((x + size + 5, y - 2), label, fill=(230, 230, 230), font=font)
    return int(x + size + 5 + draw.textlength(label, font=font) + 18)


def _build_comparison_header(
    width: int,
    dataset: str,
    sequence_name: str,
    split: str,
    track_id: int,
    delay_ms: float,
    display_frame: int,
    fps: float,
) -> Image.Image:
    font = _font(max(12, width // 72))
    line_height = max(16, width // 58)
    padding = max(6, width // 160)
    height = max(40, 2 * line_height + 2 * padding + 4)
    header = Image.new("RGB", (width, height), (18, 18, 22))
    draw = ImageDraw.Draw(header)
    timestamp_s = (display_frame - 1) / float(fps)
    title = "{} [{}] | {} | track {} | delay {:g} ms | frame {} | t={:.2f}s".format(
        dataset, split, sequence_name, track_id, delay_ms, display_frame, timestamp_s
    )
    draw.text((padding, padding), title, fill=(255, 255, 255), font=font)
    y = padding + line_height + 2
    x = padding
    for color, label in (
        (GT_COLOR, "Ground Truth"),
        (LAST_COLOR, "Delayed Box"),
        (PRED_COLOR, "Prediction"),
        (TRAIL_COLOR, "History"),
    ):
        x = _draw_swatch(draw, x, y, color, label, font)
    return header


def _draw_method_badge(
    panel: Image.Image,
    name: str,
    error: float,
) -> None:
    """Draw a high-contrast method name badge on top of one comparison panel."""
    font = _font(max(12, panel.width // 24))
    padding_x = max(5, panel.width // 70)
    padding_y = max(3, panel.width // 100)
    text = "{}  {:.2f} px".format(name, error)
    draw = ImageDraw.Draw(panel, "RGBA")
    text_width = draw.textlength(text, font=font)
    text_height = max(14, font.size if hasattr(font, "size") else 14)
    box = [
        padding_x,
        padding_y,
        padding_x + text_width + 2 * padding_x,
        padding_y + text_height + 2 * padding_y,
    ]
    draw.rectangle(box, fill=(0, 0, 0, 190), outline=PRED_COLOR, width=2)
    draw.text(
        (padding_x * 2, padding_y + padding_y // 2),
        text,
        fill=PRED_COLOR,
        font=font,
    )


def _render_comparison_frame(
    record: Mapping[str, Any],
    method_names: Sequence[str],
    dataset: str,
    sequence_name: str,
    split: str,
    track_id: int,
    delay_ms: float,
    fps: float,
    panel_width: int,
) -> Image.Image:
    base_panel, scale = _load_panel(record["image_path"], panel_width)
    panel_height = base_panel.height
    label_height = max(28, panel_height // 8)
    font = _font(max(13, base_panel.width // 24))
    tiles: List[Image.Image] = []
    for name in method_names:
        box, error, _, _ = record["predictions"][name]
        panel = base_panel.copy()
        _draw_scene(
            panel,
            scale,
            record["history_centers"],
            record["delayed_box"],
            record["target_box"],
            {name: (box, error)},
            {name: PRED_COLOR},
        )
        _draw_method_badge(panel, name, error)
        tile = Image.new(
            "RGB", (panel.width, panel.height + label_height), (15, 15, 18)
        )
        tile.paste(panel, (0, 0))
        draw = ImageDraw.Draw(tile)
        text = "{} | center err {:.2f} px".format(name, error)
        draw.text(
            (max(5, panel.width // 60), panel.height + max(3, label_height // 6)),
            text,
            fill=PRED_COLOR,
            font=font,
        )
        draw.rectangle(
            [0, 0, tile.width - 1, tile.height - 1],
            outline=(70, 70, 80),
            width=1,
        )
        tiles.append(tile)
    cols = int(math.ceil(math.sqrt(len(tiles)))) if len(tiles) > 1 else 1
    rows = int(math.ceil(len(tiles) / cols))
    tile_width, tile_height = tiles[0].size
    header = _build_comparison_header(
        tile_width * cols,
        dataset,
        sequence_name,
        split,
        track_id,
        delay_ms,
        int(record["display_frame"]),
        fps,
    )
    bottom_margin = max(8, header.height // 6)
    canvas = Image.new(
        "RGB",
        (tile_width * cols, header.height + rows * tile_height + bottom_margin),
        (10, 10, 12),
    )
    canvas.paste(header, (0, 0))
    for index, tile in enumerate(tiles):
        row, col = divmod(index, cols)
        canvas.paste(tile, (col * tile_width, header.height + row * tile_height))
    return canvas


# ---------------------------------------------------------------------------
# Video writing
# ---------------------------------------------------------------------------


def _find_ffmpeg() -> Optional[str]:
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    try:
        import imageio_ffmpeg  # type: ignore

        candidate = imageio_ffmpeg.get_ffmpeg_exe()
        if candidate and Path(candidate).is_file():
            return candidate
    except Exception:
        pass
    return None


def _ensure_even(image: Image.Image) -> Image.Image:
    width, height = image.size
    if width % 2 == 0 and height % 2 == 0:
        return image
    new_width = width + (width % 2)
    new_height = height + (height % 2)
    padded = Image.new("RGB", (new_width, new_height), (0, 0, 0))
    padded.paste(image.convert("RGB"), (0, 0))
    return padded


class VideoWriter:
    def __init__(
        self,
        path: Path,
        fps: float,
        size: Optional[Tuple[int, int]] = None,
        ffmpeg: Optional[str] = None,
    ) -> None:
        self.path = Path(path)
        self.fps = float(fps)
        self.size = size
        self.ffmpeg = ffmpeg
        self._process: Optional[subprocess.Popen] = None
        self._frames: List[Image.Image] = []
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _start_mp4(self, size: Tuple[int, int]) -> None:
        width, height = size
        command = [
            self.ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "{}x{}".format(width, height),
            "-r",
            str(self.fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(self.path),
        ]
        self._process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def write(self, image: Image.Image) -> None:
        image = _ensure_even(image.convert("RGB"))
        if self.size is None:
            self.size = image.size
        if image.size != self.size:
            image = image.resize(self.size, getattr(Image, "Resampling", Image).BILINEAR)
        if self.path.suffix.lower() == ".mp4":
            if self._process is None:
                if not self.ffmpeg:
                    raise SystemExit(
                        "MP4 writing requires ffmpeg; install ffmpeg or imageio-ffmpeg, "
                        "or use --format gif"
                    )
                self._start_mp4(self.size)
            assert self._process is not None and self._process.stdin is not None
            self._process.stdin.write(image.tobytes())
        else:
            self._frames.append(image.copy())

    def close(self) -> None:
        if self._process is not None:
            assert self._process.stdin is not None
            self._process.stdin.close()
            stderr = (
                self._process.stderr.read().decode("utf-8", errors="replace")
                if self._process.stderr is not None
                else ""
            )
            code = self._process.wait()
            if code != 0:
                raise SystemExit(
                    "ffmpeg failed ({}) for {}: {}".format(code, self.path, stderr[-2000:])
                )
        elif self._frames:
            _save_gif(self._frames, self.path, self.fps)


def _resolve_output_suffix(requested: str, ffmpeg: Optional[str]) -> str:
    if requested == "gif":
        return ".gif"
    if requested == "mp4":
        if not ffmpeg:
            raise SystemExit(
                "MP4 output requires ffmpeg. Install ffmpeg or imageio-ffmpeg "
                "(pip install imageio-ffmpeg), or pass --format gif."
            )
        return ".mp4"
    return ".mp4" if ffmpeg else ".gif"


def write_prediction_csv(
    path: Path,
    records: Sequence[Mapping[str, Any]],
    method_names: Sequence[str],
    delay_ms: float,
    dataset: str,
    sequence_name: str,
    split: str,
    track_id: int,
) -> None:
    fieldnames = [
        "dataset",
        "sequence",
        "split",
        "track_id",
        "method",
        "delay_ms",
        "anchor_frame",
        "display_frame",
        "target_frame_position",
        "target_time_ms",
        "timestamp_s",
        "gt_x",
        "gt_y",
        "gt_w",
        "gt_h",
        "delayed_x",
        "delayed_y",
        "delayed_w",
        "delayed_h",
        "pred_x",
        "pred_y",
        "pred_w",
        "pred_h",
        "center_error",
        "iou",
        "box_l1",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            display_frame = int(record["display_frame"])
            for method_name in method_names:
                box, error, iou, l1 = record["predictions"][method_name]
                writer.writerow(
                    {
                        "dataset": dataset,
                        "sequence": sequence_name,
                        "split": split,
                        "track_id": int(track_id),
                        "method": method_name,
                        "delay_ms": float(delay_ms),
                        "anchor_frame": int(record["anchor_frame"]),
                        "display_frame": display_frame,
                        "target_frame_position": float(record["target_frame_position"]),
                        "target_time_ms": float(record.get("target_time_ms", 0.0)),
                        "timestamp_s": (display_frame - 1) / float(record["fps"]),
                        "gt_x": record["target_box"][0],
                        "gt_y": record["target_box"][1],
                        "gt_w": record["target_box"][2],
                        "gt_h": record["target_box"][3],
                        "delayed_x": record["delayed_box"][0],
                        "delayed_y": record["delayed_box"][1],
                        "delayed_w": record["delayed_box"][2],
                        "delayed_h": record["delayed_box"][3],
                        "pred_x": box[0],
                        "pred_y": box[1],
                        "pred_w": box[2],
                        "pred_h": box[3],
                        "center_error": error,
                        "iou": iou,
                        "box_l1": l1,
                    }
                )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.history < 2:
        raise SystemExit("--history must be at least 2")
    if args.delay <= 0:
        raise SystemExit("--delay must be positive")
    device = choose_device(args.device)
    method_names = _parse_methods(args.methods)
    print(
        "[visualize] dataset={} split={} sequence={!r} delay={:g} ms history={} methods={}".format(
            args.dataset, args.split, args.sequence or "(auto)", args.delay, args.history,
            ", ".join(method_names),
        )
    )

    dataset, split, spec = find_sequence_spec(
        args.root, args.dataset, args.sequence, args.split
    )
    sequence = load_sequence(spec)
    if sequence.image_dir is None or find_frame_file(sequence.image_dir, 1) is None:
        raise SystemExit(
            "Images are missing for {}/{} (expected frame files under {} or {}). "
            "DanceTrack and MOT17 in data/raw currently contain annotations only; "
            "download the sequence images before rendering. DTB70 has images under "
            "<sequence>/img/.".format(
                dataset,
                sequence.name,
                _sequence_dir(spec) / "img",
                _sequence_dir(spec) / "img1",
            )
        )
    track_id, track = _choose_track(sequence, args.track_id)
    print(
        "[visualize] selected {}/{} [{}], track={} (frames={}), fps={:g}".format(
            dataset, sequence.name, split, track_id, len(track), sequence.fps
        )
    )

    kalman = load_kalman_for_args(args, dataset, split)
    methods = load_methods_for_visualization(
        method_names, args.checkpoint_dir, device, use_images=args.use_images
    )
    if args.verify:
        verify_predictions(
            sequence,
            track,
            track_id,
            float(args.delay),
            args.history,
            methods,
            kalman,
            device,
            args.poly_degree,
        )

    records, missing_images = build_records(
        sequence,
        track,
        track_id,
        float(args.delay),
        args.history,
        method_names,
        methods,
        kalman,
        device,
        args.poly_degree,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        max_frames=args.max_frames,
    )
    if not records:
        raise SystemExit(
            "No frames rendered for {}/{} track={} delay={:g} ms "
            "(missing_images={}).".format(
                dataset, sequence.name, track_id, args.delay, missing_images
            )
        )
    print(
        "[visualize] prepared {} frames ({} missing image frames skipped) "
        "x {} methods = {} predictions".format(
            len(records), missing_images, len(method_names),
            len(records) * len(method_names),
        )
    )

    ffmpeg = _find_ffmpeg()
    suffix = _resolve_output_suffix(args.format, ffmpeg)
    if suffix == ".gif" and args.format == "auto":
        print(
            "[visualize] ffmpeg not found; writing GIF instead of MP4 "
            "(install imageio-ffmpeg or ffmpeg for MP4)."
        )
    delay_label = "{:g}ms".format(float(args.delay))
    output_dir = Path(args.output_root) / dataset / sequence.name / delay_label
    output_dir.mkdir(parents=True, exist_ok=True)
    output_fps = args.fps if args.fps > 0 else float(sequence.fps)

    if not args.no_csv:
        csv_path = output_dir / "predictions_{}.csv".format(delay_label)
        write_prediction_csv(
            csv_path,
            records,
            method_names,
            float(args.delay),
            dataset,
            sequence.name,
            split,
            track_id,
        )
        print("[visualize] saved", csv_path)

    if not args.skip_individual:
        for method_name in method_names:
            video_path = output_dir / "{}_{}{}".format(
                method_name, delay_label, suffix
            )
            writer = VideoWriter(video_path, output_fps, ffmpeg=ffmpeg)
            for record in records:
                frame = _render_individual_frame(
                    record,
                    dataset,
                    sequence.name,
                    track_id,
                    method_name,
                    float(args.delay),
                    sequence.fps,
                    args.resize_width,
                )
                writer.write(frame)
            writer.close()
            output_size = writer.size or (0, 0)
            print(
                "[visualize] saved {} ({} frames, {}x{}, fps={:g})".format(
                    video_path, len(records), output_size[0], output_size[1], output_fps
                )
            )

    if not args.skip_comparison and len(method_names) > 0:
        video_path = output_dir / "comparison_{}{}".format(delay_label, suffix)
        writer = VideoWriter(video_path, output_fps, ffmpeg=ffmpeg)
        for record in records:
            frame = _render_comparison_frame(
                record,
                method_names,
                dataset,
                sequence.name,
                split,
                track_id,
                float(args.delay),
                sequence.fps,
                args.comparison_panel_width,
            )
            writer.write(frame)
        writer.close()
        print(
            "[visualize] saved comparison {} ({} frames, {} methods)".format(
                video_path, len(records), len(method_names)
            )
        )


if __name__ == "__main__":
    main()
