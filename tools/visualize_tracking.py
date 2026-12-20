"""Render a tracking-style delay-compensation demo on one raw sequence.

The tool uses ground-truth track IDs and boxes as the observation stream of a
hypothetical tracker: it does not run a detector or an ID-association tracker.
By default it only picks sequences from the requested ``test`` split so the
demo is not selected from training or validation data.

For each frame it draws:

  green  : target GT box at the delayed time (anchor + delay)
  blue   : last observed box at the anchor frame (t - delay)
  red    : predicted box after delay compensation (one color per method)
  yellow : history centers used as model input

``--layout side-by-side`` (default) renders a left panel with the original
frame + GT / last observation and a right panel with the delay-compensated
predictions, plus a bottom per-frame center-error curve. ``--layout overlay``
draws everything in one panel.

Output is MP4 when ``ffmpeg`` is available, otherwise GIF via Pillow. A
sequence directory must contain images (for example DTB70 ``<seq>/img/`` or
DanceTrack ``dancetrack0001/img1/``).
"""

from __future__ import annotations

import argparse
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
from PIL import Image, ImageDraw, ImageFont

from core.baselines import BASELINE_NAMES, baseline_endpoint_boxes
from data.annotations import SequenceAnnotations, SequenceSpec, load_sequence
from data.features import fourier_delay_encoding, normalized_motion, time_interval
from data.images import find_frame_file, load_crop_array
from data.protocol import HISTORY, KALMAN_R, TRAJ_STEPS
from data.splits import discover_splits
from data.windows import box_at_time, build_anchors, delay_to_future_frames
from models import build_model, target_boxes_from_motion
from tools.config import parse_with_config
from tools.evaluate import load_kalman
from tools.train import choose_device, forward_model

Box = Tuple[float, float, float, float]
PRED_COLORS = (
    (255, 60, 60),
    (255, 0, 220),
    (255, 150, 0),
    (0, 210, 220),
    (180, 90, 255),
)
GT_COLOR = (0, 220, 70)
LAST_COLOR = (40, 120, 255)
TRAIL_COLOR = (255, 205, 0)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Delay-compensation tracking-style visualization")
    parser.add_argument("--config", default="", help="optional JSON config; CLI options override it")
    parser.add_argument("--root", default="data/raw")
    parser.add_argument("--dataset", default="DTB70", choices=["DanceTrack", "MOT17", "DTB70"])
    parser.add_argument("--sequence", default="", help="sequence name; default picks one with images in the requested split")
    parser.add_argument("--split", choices=["train", "val", "test", "any"], default="test",
                        help="which split to draw the demo from (default: test; avoids train/val leakage)")
    parser.add_argument("--track-id", type=int, default=None)
    parser.add_argument("--delay-ms", type=float, default=100.0)
    parser.add_argument("--history", type=int, default=HISTORY)
    parser.add_argument("--method", action="append", default=[],
                        help="checkpoint path or baseline name; repeatable")
    parser.add_argument("--kalman-config", default="")
    parser.add_argument("--kalman-r", type=float, default=KALMAN_R)
    parser.add_argument("--kalman-q", type=float, default=1.0)
    parser.add_argument("--poly-degree", type=int, default=2)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0,
                        help="limit rendered frames (0 = all valid anchors)")
    parser.add_argument("--resize-width", type=int, default=640,
                        help="resize output frames to this width (0 = original)")
    parser.add_argument("--fps", type=float, default=0.0,
                        help="output frame rate (default: native sequence fps)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", default="")
    parser.add_argument("--frames-dir", default="")
    parser.add_argument("--layout", choices=["side-by-side", "overlay"], default="side-by-side",
                        help="side-by-side: left GT/observation, right predictions, bottom error curve")
    parser.add_argument("--use-images", action="store_true",
                        help="feed history crops to visual models such as PVT when available")
    return parse_with_config(parser, argv)


def _sequence_dir(spec: SequenceSpec) -> Path:
    if spec.format == "otb" or spec.annotation_path.name.startswith("groundtruth_rect"):
        return spec.annotation_path.parent
    return spec.annotation_path.parent.parent


def _has_images(sequence_dir: Path) -> bool:
    return find_frame_file(sequence_dir, 1) is not None


def find_sequence(
    root: str, dataset: str, sequence: str, split: str
) -> Tuple[str, str, SequenceSpec]:
    splits = discover_splits(Path(root), strict=False)
    target = dataset.lower()
    for ds_name, ds_splits in splits.items():
        if ds_name.lower() != target:
            continue
        for split_name, specs in ds_splits.items():
            if split != "any" and split_name != split:
                continue
            if sequence:
                if sequence in specs:
                    return ds_name, split_name, specs[sequence]
                for spec in specs.values():
                    if spec.annotation_path.parent.name == sequence:
                        return ds_name, split_name, spec
            else:
                for spec in specs.values():
                    if _has_images(_sequence_dir(spec)):
                        return ds_name, split_name, spec
        if sequence:
            raise SystemExit(
                "Sequence {!r} not found in {} splits".format(sequence, ds_name)
            )
        raise SystemExit("No sequence with images found in {}".format(ds_name))
    raise SystemExit("Dataset {!r} not found under {}".format(dataset, root))


def _tracks_by_id(sequence: SequenceAnnotations) -> Dict[int, Dict[int, Box]]:
    tracks: Dict[int, Dict[int, Box]] = {}
    for frame_id, boxes in sequence.frames.items():
        for track_id, box in boxes.items():
            tracks.setdefault(int(track_id), {})[int(frame_id)] = box
    if not tracks:
        raise SystemExit("Sequence {} has no valid boxes".format(sequence.name))
    return tracks


def select_track(
    sequence: SequenceAnnotations, track_id: Optional[int] = None
) -> Tuple[int, Dict[int, Box]]:
    tracks = _tracks_by_id(sequence)
    if track_id is not None:
        if track_id not in tracks:
            raise SystemExit(
                "Track {} not found (available: {})".format(
                    track_id, sorted(tracks)
                )
            )
        return track_id, tracks[track_id]
    chosen = max(tracks.items(), key=lambda item: len(item[1]))
    return chosen


def build_window_inputs(
    track: Mapping[int, Box],
    anchor_frame: int,
    history: int,
    fps: float,
    delay_ms: float,
) -> Dict[str, Any]:
    """Build exactly the features the training dataset provides for one anchor."""
    if history < 2:
        raise ValueError("history must be at least 2 for motion features")
    frames = list(range(anchor_frame - history + 1, anchor_frame + 1))
    boxes = [track[frame] for frame in frames]
    motions = [
        normalized_motion(boxes[i], boxes[i + 1]) for i in range(history - 1)
    ]
    intervals = [
        time_interval(frames[i], frames[i + 1], fps) for i in range(history - 1)
    ]
    max_delay_ms = max(200.0, float(delay_ms))
    delay_encoding = fourier_delay_encoding(delay_ms, max_delay_ms, 8)
    return {
        "history_frames": frames,
        "history_boxes": boxes,
        "normalized_motion": torch.tensor(motions, dtype=torch.float32),
        "time_intervals": torch.tensor(intervals, dtype=torch.float32),
        "delay_encoding": torch.tensor(delay_encoding, dtype=torch.float32),
        "last_box": torch.tensor(boxes[-1], dtype=torch.float32),
    }


def load_methods(
    specs: Sequence[str], device: torch.device, use_images: bool
) -> List[Dict[str, Any]]:
    if not specs:
        default_ckpt = Path("checkpoints/transformer.pt")
        if not default_ckpt.is_file():
            raise SystemExit(
                "No --method given and checkpoints/transformer.pt was not found"
            )
        specs = [str(default_ckpt)]
    methods: List[Dict[str, Any]] = []
    for spec in specs:
        path = Path(spec)
        if path.is_file():
            checkpoint = torch.load(path, map_location=device, weights_only=False)
            model = build_model(
                checkpoint["model"], **checkpoint["model_kwargs"]
            ).to(device)
            model.load_state_dict(checkpoint["state_dict"])
            model.eval()
            methods.append(
                {
                    "name": path.stem,
                    "kind": "model",
                    "model": model,
                    "no_delay": bool(checkpoint.get("no_delay", False)),
                    "load_images": bool(checkpoint.get("load_images", False)) or use_images,
                }
            )
        elif spec in BASELINE_NAMES:
            methods.append({"name": spec, "kind": "baseline"})
        else:
            raise SystemExit(
                "Unknown method {!r}: pass a checkpoint path or one of {}".format(
                    spec, ", ".join(BASELINE_NAMES)
                )
            )
    if not methods:
        raise SystemExit("No methods to visualize")
    return methods


def _crop_history_frames(
    sequence: SequenceAnnotations,
    frame_ids: Sequence[int],
    boxes: Sequence[Box],
) -> Optional[torch.Tensor]:
    image_dir = sequence.image_dir
    if image_dir is None:
        return None
    crops = []
    for frame_id, box in zip(frame_ids, boxes):
        flat = load_crop_array(image_dir, int(frame_id), box, size=64)
        if flat is None:
            return None
        crops.append(flat)
    frames = torch.tensor(crops, dtype=torch.float32).reshape(
        len(frame_ids), 64, 64, 3
    )
    return frames.permute(0, 3, 1, 2).contiguous()


@torch.no_grad()
def predict_methods(
    methods: Sequence[Dict[str, Any]],
    window: Dict[str, Any],
    sequence: SequenceAnnotations,
    track: Mapping[int, Box],
    delay_ms: float,
    kalman: Dict[str, float],
    device: torch.device,
    poly_degree: int,
) -> Dict[str, Tuple[Box, float]]:
    predictions: Dict[str, Tuple[Box, float]] = {}
    base_batch = {
        "history_boxes": torch.tensor(
            [window["history_boxes"]], dtype=torch.float32
        ),
        "delay_ms": torch.tensor([float(delay_ms)], dtype=torch.float32),
        "fps": torch.tensor([float(sequence.fps)], dtype=torch.float32),
    }
    baseline_boxes = None
    for method in methods:
        if method["kind"] == "baseline":
            if baseline_boxes is None:
                baseline_boxes = baseline_endpoint_boxes(
                    base_batch,
                    steps=TRAJ_STEPS,
                    q_cv=kalman["q_cv"],
                    q_ca=kalman["q_ca"],
                    q_imm_cv=kalman["q_imm_cv"],
                    q_imm_ca=kalman["q_imm_ca"],
                    r=kalman["r"],
                    poly_degree=poly_degree,
                )
            box = baseline_boxes[method["name"]][0].detach().cpu().tolist()
            predictions[method["name"]] = (tuple(float(v) for v in box), 0.0)
            continue

        batch = {
            "normalized_motion": window["normalized_motion"].unsqueeze(0),
            "time_intervals": window["time_intervals"].unsqueeze(0),
            "delay_encoding": window["delay_encoding"].unsqueeze(0),
        }
        if method.get("load_images") and getattr(method["model"], "uses_frames", False):
            frames = _crop_history_frames(
                sequence, window["history_frames"], window["history_boxes"]
            )
            if frames is not None:
                batch["frames"] = frames.unsqueeze(0).to(device)
                batch["has_visual"] = torch.tensor([1.0], dtype=torch.float32, device=device)
        pred_motion = forward_model(
            method["model"], batch, device, method["no_delay"]
        )
        last = window["last_box"].unsqueeze(0).to(device)
        pred_box = target_boxes_from_motion(last, pred_motion).cpu()[0]
        predictions[method["name"]] = (
            tuple(float(v) for v in pred_box.tolist()),
            0.0,
        )
    return predictions


def _center(box: Sequence[float]) -> np.ndarray:
    return np.array(
        [box[0] + box[2] / 2.0, box[1] + box[3] / 2.0], dtype=np.float64
    )


def _font(size: int) -> Any:
    try:
        import matplotlib.font_manager as fm

        return ImageFont.truetype(fm.findfont("DejaVu Sans"), size)
    except Exception:
        return ImageFont.load_default()


def _load_panel(image_path: Path, resize_width: int) -> Tuple[Image.Image, float]:
    with Image.open(image_path) as raw:
        orig_width, orig_height = raw.size
        image = raw.convert("RGB")
    if resize_width and image.width > resize_width:
        height = int(round(image.height * resize_width / image.width))
        resample = getattr(Image, "Resampling", Image).LANCZOS
        image = image.resize((resize_width, height), resample)
    scale = image.width / float(orig_width)
    return image, scale


def _draw_scene(
    image: Image.Image,
    scale: float,
    history_centers: Sequence[Sequence[float]],
    last_box: Box,
    target_box: Box,
    predictions: Mapping[str, Tuple[Box, float]],
    method_colors: Mapping[str, Tuple[int, int, int]],
    draw_predictions: bool = True,
    draw_trail: bool = True,
) -> None:
    draw = ImageDraw.Draw(image)
    box_width = max(2, image.width // 320)

    if draw_trail and history_centers:
        trail = [
            (float(p[0]) * scale, float(p[1]) * scale) for p in history_centers
        ]
        if len(trail) > 1:
            draw.line(trail, fill=TRAIL_COLOR, width=max(2, box_width - 1))
        for point in trail:
            radius = max(2, box_width)
            draw.ellipse(
                [
                    point[0] - radius,
                    point[1] - radius,
                    point[0] + radius,
                    point[1] + radius,
                ],
                fill=TRAIL_COLOR,
            )

    def _box_xyxy(box: Sequence[float]) -> List[float]:
        x, y, w, h = (float(v) for v in box)
        return [
            x * scale,
            y * scale,
            (x + w) * scale,
            (y + h) * scale,
        ]

    draw.rectangle(_box_xyxy(last_box), outline=LAST_COLOR, width=box_width)
    draw.rectangle(_box_xyxy(target_box), outline=GT_COLOR, width=box_width + 1)
    if draw_predictions:
        for name, (box, _) in predictions.items():
            draw.rectangle(
                _box_xyxy(box), outline=method_colors[name], width=box_width + 1
            )


def _draw_text_panel(
    image: Image.Image,
    lines: Sequence[Tuple[str, Tuple[int, int, int]]],
) -> Image.Image:
    draw = ImageDraw.Draw(image)
    font = _font(max(13, image.width // 42))
    line_height = max(16, image.width // 38)
    padding = max(6, image.width // 120)
    panel_width = min(
        image.width - 2 * padding,
        max(draw.textlength(text, font=font) for text, _ in lines) + 2 * padding,
    )
    panel_height = line_height * len(lines) + 2 * padding
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay)
    overlay_draw.rectangle(
        [padding, padding, padding + panel_width, padding + panel_height],
        fill=(0, 0, 0, 145),
    )
    composed = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(composed)
    for index, (text, color) in enumerate(lines):
        draw.text(
            (padding * 2, padding * 2 + index * line_height),
            text,
            fill=color,
            font=font,
        )
    return composed


def _overlay_lines(
    dataset: str,
    sequence_name: str,
    track_id: int,
    delay_ms: float,
    anchor_frame: int,
    display_frame: int,
    predictions: Mapping[str, Tuple[Box, float]],
    method_colors: Mapping[str, Tuple[int, int, int]],
) -> List[Tuple[str, Tuple[int, int, int]]]:
    lines: List[Tuple[str, Tuple[int, int, int]]] = [
        (
            "{} | {} | track {}".format(dataset, sequence_name, track_id),
            (255, 255, 255),
        ),
        (
            "delay {:g} ms | anchor {} | frame {}".format(
                delay_ms, anchor_frame, display_frame
            ),
            (255, 255, 255),
        ),
        ("GT target", GT_COLOR),
        ("last observed", LAST_COLOR),
    ]
    for name, (_, error) in predictions.items():
        lines.append(("{}: {:.2f} px".format(name, error), method_colors[name]))
    return lines


def render_frame(
    image_path: Path,
    dataset: str,
    sequence_name: str,
    track_id: int,
    delay_ms: float,
    anchor_frame: int,
    display_frame: int,
    history_centers: Sequence[Sequence[float]],
    last_box: Box,
    target_box: Box,
    predictions: Mapping[str, Tuple[Box, float]],
    method_colors: Mapping[str, Tuple[int, int, int]],
    resize_width: int = 640,
) -> Image.Image:
    image, scale = _load_panel(image_path, resize_width)
    _draw_scene(
        image,
        scale,
        history_centers,
        last_box,
        target_box,
        predictions,
        method_colors,
    )
    lines = _overlay_lines(
        dataset,
        sequence_name,
        track_id,
        delay_ms,
        anchor_frame,
        display_frame,
        predictions,
        method_colors,
    )
    return _draw_text_panel(image, lines)


def _draw_error_curve(
    width: int,
    height: int,
    error_history: Mapping[str, Sequence[float]],
    method_colors: Mapping[str, Tuple[int, int, int]],
) -> Image.Image:
    chart = Image.new("RGB", (width, height), (18, 18, 22))
    draw = ImageDraw.Draw(chart)
    font = _font(max(11, width // 90))
    padding = max(8, width // 160)
    max_value = max(
        [float(v) for values in error_history.values() for v in values] + [1.0]
    )
    left = padding + max(44, width // 26)
    right = width - padding
    top = padding * 2 + max(14, height // 5)
    bottom = height - padding - max(10, height // 8)
    draw.rectangle([left, top, right, bottom], outline=(90, 90, 100), width=1)
    draw.text(
        (left, padding),
        "Center error (px) vs display frame",
        fill=(230, 230, 230),
        font=font,
    )
    draw.text((padding, top), "{:.0f}".format(max_value), fill=(180, 180, 190), font=font)
    draw.text((padding, bottom - 12), "0", fill=(180, 180, 190), font=font)
    max_len = max((len(values) for values in error_history.values()), default=1)
    if max_len <= 1:
        return chart
    for name, values in error_history.items():
        if not values:
            continue
        color = method_colors.get(name, (255, 255, 255))
        points = []
        for index, value in enumerate(values):
            x = left + int(round((right - left) * index / max(max_len - 1, 1)))
            y = bottom - int(round((bottom - top) * min(float(value), max_value) / max_value))
            points.append((x, y))
        if len(points) > 1:
            draw.line(points, fill=color, width=2)
        x, y = points[-1]
        radius = max(2, width // 400)
        draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=color)
        legend_x = left + 8
        legend_y = top + 6 + list(error_history).index(name) * max(14, height // 7)
        draw.rectangle(
            [legend_x, legend_y + 2, legend_x + 10, legend_y + 8], fill=color
        )
        draw.text(
            (legend_x + 14, legend_y),
            "{}: {:.2f}".format(name, values[-1]),
            fill=color,
            font=font,
        )
    return chart


def render_side_by_side_frame(
    image_path: Path,
    dataset: str,
    sequence_name: str,
    track_id: int,
    delay_ms: float,
    anchor_frame: int,
    display_frame: int,
    history_centers: Sequence[Sequence[float]],
    last_box: Box,
    target_box: Box,
    predictions: Mapping[str, Tuple[Box, float]],
    method_colors: Mapping[str, Tuple[int, int, int]],
    error_history: Mapping[str, Sequence[float]],
    resize_width: int = 640,
) -> Image.Image:
    left, scale = _load_panel(image_path, resize_width)
    right = left.copy()
    _draw_scene(
        left,
        scale,
        history_centers,
        last_box,
        target_box,
        predictions,
        method_colors,
        draw_predictions=False,
    )
    _draw_scene(
        right,
        scale,
        history_centers,
        last_box,
        target_box,
        predictions,
        method_colors,
        draw_predictions=True,
    )
    left = _draw_text_panel(
        left,
        [
            (
                "Original + Ground Truth | {} {}".format(dataset, sequence_name),
                (255, 255, 255),
            ),
            (
                "track {} | delay {:g} ms | anchor {} | frame {}".format(
                    track_id, delay_ms, anchor_frame, display_frame
                ),
                (255, 255, 255),
            ),
            ("GT target (green)", GT_COLOR),
            ("last observed (blue)", LAST_COLOR),
            ("history (yellow)", TRAIL_COLOR),
        ],
    )
    right_lines: List[Tuple[str, Tuple[int, int, int]]] = [
        ("Delay-compensated prediction", (255, 255, 255)),
        (
            "track {} | delay {:g} ms | frame {}".format(
                track_id, delay_ms, display_frame
            ),
            (255, 255, 255),
        ),
    ]
    for name, (_, error) in predictions.items():
        right_lines.append(
            ("{}: {:.2f} px".format(name, error), method_colors[name])
        )
    right = _draw_text_panel(right, right_lines)

    panel_width, panel_height = left.size
    chart_height = max(110, panel_height // 3)
    canvas = Image.new("RGB", (panel_width * 2, panel_height + chart_height), (0, 0, 0))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (panel_width, 0))
    draw = ImageDraw.Draw(canvas)
    draw.line(
        [(panel_width, 0), (panel_width, panel_height)],
        fill=(255, 255, 255),
        width=2,
    )
    chart = _draw_error_curve(
        panel_width * 2, chart_height, error_history, method_colors
    )
    canvas.paste(chart, (0, panel_height))
    return canvas


def _save_gif(frames: Sequence[Image.Image], path: Path, fps: float) -> None:
    duration = max(20, int(round(1000.0 / max(fps, 1e-3))))
    frames[0].save(
        path,
        save_all=True,
        append_images=list(frames[1:]),
        duration=duration,
        loop=0,
        optimize=True,
        disposal=2,
    )


def _save_mp4(frames: Sequence[Image.Image], path: Path, fps: float) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit(
            "ffmpeg is not installed; write a .gif with --out or install ffmpeg"
        )
    width, height = frames[0].size
    command = [
        ffmpeg,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "{}x{}".format(width, height),
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    process = subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    )
    assert process.stdin is not None
    for frame in frames:
        process.stdin.write(frame.tobytes())
    process.stdin.close()
    stderr = process.stderr.read().decode("utf-8", errors="replace") if process.stderr else ""
    code = process.wait()
    if code != 0:
        raise SystemExit("ffmpeg failed ({})\n{}".format(code, stderr[-2000:]))


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    device = choose_device(args.device)
    kalman = load_kalman(args)
    dataset, split, spec = find_sequence(
        args.root, args.dataset, args.sequence, args.split
    )
    sequence = load_sequence(spec)
    print(
        "visualizing {}/{} (split={}, fps={:g})".format(
            dataset, sequence.name, split, sequence.fps
        )
    )
    track_id, track = select_track(sequence, args.track_id)
    if sequence.image_dir is None or find_frame_file(sequence.image_dir, 1) is None:
        raise SystemExit(
            "Images are missing for {}/{} under {}. Download the sequence images "
            "(e.g. DanceTrack img1/) before rendering.".format(
                dataset, sequence.name, sequence.image_dir
            )
        )
    if args.history < 2:
        raise SystemExit("--history must be at least 2")
    methods = load_methods(args.method, device, args.use_images)
    method_colors = {}
    for index, method in enumerate(methods):
        name = method["name"]
        method_colors[name] = PRED_COLORS[index % len(PRED_COLORS)]

    delay_ms = float(args.delay_ms)
    max_future = delay_to_future_frames(delay_ms, sequence.fps)
    anchors = build_anchors(
        {track_id: track},
        history=args.history,
        stride=1,
        max_future_frames=max_future,
    )
    if not anchors:
        raise SystemExit(
            "No valid anchors for track {} with history={} and delay={} ms".format(
                track_id, args.history, delay_ms
            )
        )

    output_fps = args.fps if args.fps > 0 else float(sequence.fps)
    frames: List[Image.Image] = []
    last_display = None
    missing_images = 0
    error_history: Dict[str, List[float]] = {m["name"]: [] for m in methods}
    for anchor_frame in [frame for _, frame in anchors]:
        target_time = anchor_frame + delay_ms * sequence.fps / 1000.0
        display_frame = int(round(target_time))
        if args.start_frame and display_frame < args.start_frame:
            continue
        if args.end_frame and display_frame > args.end_frame:
            continue
        if display_frame == last_display:
            continue
        image_path = find_frame_file(sequence.image_dir, display_frame)
        if image_path is None:
            missing_images += 1
            continue
        window = build_window_inputs(
            track, anchor_frame, args.history, sequence.fps, delay_ms
        )
        target_box = box_at_time(track, anchor_frame, delay_ms, sequence.fps)
        raw_predictions = predict_methods(
            methods,
            window,
            sequence,
            track,
            delay_ms,
            kalman,
            device,
            args.poly_degree,
        )
        target_center = _center(target_box)
        predictions: Dict[str, Tuple[Box, float]] = {}
        for name, (box, _) in raw_predictions.items():
            error = float(np.linalg.norm(_center(box) - target_center))
            predictions[name] = (box, error)
            error_history[name].append(error)
        history_centers = [_center(box) for box in window["history_boxes"]]
        if args.layout == "side-by-side":
            frame_image = render_side_by_side_frame(
                image_path=image_path,
                dataset=dataset,
                sequence_name=sequence.name,
                track_id=track_id,
                delay_ms=delay_ms,
                anchor_frame=anchor_frame,
                display_frame=display_frame,
                history_centers=history_centers,
                last_box=window["history_boxes"][-1],
                target_box=target_box,
                predictions=predictions,
                method_colors=method_colors,
                error_history=error_history,
                resize_width=args.resize_width,
            )
        else:
            frame_image = render_frame(
                image_path=image_path,
                dataset=dataset,
                sequence_name=sequence.name,
                track_id=track_id,
                delay_ms=delay_ms,
                anchor_frame=anchor_frame,
                display_frame=display_frame,
                history_centers=history_centers,
                last_box=window["history_boxes"][-1],
                target_box=target_box,
                predictions=predictions,
                method_colors=method_colors,
                resize_width=args.resize_width,
            )
        frames.append(frame_image)
        if args.frames_dir:
            frames_path = Path(args.frames_dir)
            frames_path.mkdir(parents=True, exist_ok=True)
            frame_image.save(
                frames_path / "frame_{:06d}.jpg".format(display_frame), quality=90
            )
        last_display = display_frame
        if args.max_frames and len(frames) >= args.max_frames:
            break

    if not frames:
        raise SystemExit(
            "No frames rendered (missing_images={}, anchors={})".format(
                missing_images, len(anchors)
            )
        )

    if args.out:
        out_path = Path(args.out)
    else:
        label = "_".join(method["name"] for method in methods)
        suffix = ".mp4" if shutil.which("ffmpeg") else ".gif"
        out_path = (
            Path("results") / "visualizations" / dataset / split / sequence.name
            / "{}_{:g}ms{}".format(label, delay_ms, suffix)
        )
    if not out_path.suffix:
        out_path = out_path.with_suffix(".mp4" if shutil.which("ffmpeg") else ".gif")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() == ".gif":
        _save_gif(frames, out_path, output_fps)
    elif out_path.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv"):
        _save_mp4(frames, out_path, output_fps)
    else:
        raise SystemExit("Unsupported output format: {}".format(out_path.suffix))
    print(
        "saved {} frames -> {} ({}/{} [{}], track={}, delay={:g} ms, layout={})".format(
            len(frames), out_path, dataset, sequence.name, split, track_id, delay_ms, args.layout
        )
    )


if __name__ == "__main__":
    main()
