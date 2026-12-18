"""ADE curves, paired block-bootstrap crossover, and the DanceTrack acceleration check.

The crossover test resamples tracks, not windows. Windows that share a track
are one block, so the confidence interval does not treat overlapping history
as independent samples.

The kinematic lag of a constant-velocity forecast under normal acceleration
``a`` is about ``(1/2) a τ²``. A fixed error budget then implies
``τ ∝ a^{-1/2}``, which is a function of ``2/a`` under the square root.
The protocol asks to test ``τ ∝ 2/a`` (log-log slope -1). Both slopes are
reported. A slope is support for that prediction only when its bootstrap
interval contains the predicted value.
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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data.annotations import load_sequence
from data.features import box_center
from data.protocol import HISTORY, SPLIT_SEED
from data.splits import assert_protocol_splits, discover_splits

KALMAN_METHODS = ("cv_kalman", "ca_kalman", "imm")
LEARNED_METHODS = ("pvt", "lstm", "transformer")


def normal_acceleration(centers: np.ndarray, fps: float, smooth: int = 1) -> float:
    """Median normal acceleration in pixels per second squared."""
    if fps <= 0:
        raise ValueError("fps must be positive")
    if smooth < 1 or smooth % 2 == 0:
        raise ValueError("smooth must be a positive odd integer")
    points = np.asarray(centers, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or points.shape[0] < smooth + 3:
        raise ValueError("centers must have shape [T, 2] with T >= smooth + 3")
    if smooth > 1:
        pad = smooth // 2
        kernel = np.ones(smooth) / smooth
        padded = np.pad(points, ((pad, pad), (0, 0)), mode="edge")
        points = np.stack(
            [np.convolve(padded[:, axis], kernel, mode="valid") for axis in range(2)],
            axis=1,
        )
    dt = 1.0 / fps
    velocity = np.diff(points, axis=0) / dt
    acceleration = np.diff(velocity, axis=0) / dt
    velocity_mid = 0.5 * (velocity[1:] + velocity[:-1])
    speed = np.linalg.norm(velocity_mid, axis=1)
    cross = velocity_mid[:, 0] * acceleration[:, 1] - velocity_mid[:, 1] * acceleration[:, 0]
    normal = np.abs(cross) / np.maximum(speed, 1e-6)
    moving = speed > 1.0
    sample = normal[moving] if int(moving.sum()) >= 3 else normal
    return float(np.median(sample))


def _block_groups(block_ids: np.ndarray) -> list[np.ndarray]:
    order = np.argsort(block_ids, kind="mergesort")
    sorted_ids = block_ids[order]
    _, starts = np.unique(sorted_ids, return_index=True)
    bounds = list(starts) + [len(order)]
    return [order[left:right] for left, right in zip(bounds[:-1], bounds[1:])]


def paired_block_bootstrap(
    err_a: np.ndarray,
    err_b: np.ndarray,
    block_ids: np.ndarray,
    n_boot: int = 1000,
    seed: int = SPLIT_SEED,
    alpha: float = 0.05,
) -> dict:
    """95% CI for mean(err_a - err_b), resampling whole blocks with replacement."""
    err_a = np.asarray(err_a, dtype=np.float64)
    err_b = np.asarray(err_b, dtype=np.float64)
    block_ids = np.asarray(block_ids)
    if err_a.shape != err_b.shape or err_a.shape[0] != block_ids.shape[0]:
        raise ValueError("paired errors and block ids must have the same length")
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    groups = _block_groups(block_ids)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    n_groups = len(groups)
    for boot in range(n_boot):
        chosen = rng.integers(0, n_groups, size=n_groups)
        index = np.concatenate([groups[item] for item in chosen])
        diffs[boot] = err_a[index].mean() - err_b[index].mean()
    low, high = np.quantile(diffs, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "mean_diff": float(err_a.mean() - err_b.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "n": int(err_a.size),
        "n_blocks": int(n_groups),
    }


def block_mean_ci(
    values: np.ndarray,
    block_ids: np.ndarray,
    n_boot: int = 1000,
    seed: int = SPLIT_SEED,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Return mean and bootstrap CI of the mean, resampling blocks."""
    values = np.asarray(values, dtype=np.float64)
    groups = _block_groups(np.asarray(block_ids))
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    n_groups = len(groups)
    for boot in range(n_boot):
        chosen = rng.integers(0, n_groups, size=n_groups)
        index = np.concatenate([groups[item] for item in chosen])
        means[boot] = values[index].mean()
    low, high = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(values.mean()), float(low), float(high)


def loglog_fit(x: np.ndarray, y: np.ndarray) -> dict:
    """OLS fit of log y on log x. Slope -1 matches y ∝ 1/x; slope -0.5 matches y ∝ x^{-1/2}."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if np.any(x <= 0) or np.any(y <= 0):
        raise ValueError("log-log fit needs positive x and y")
    log_x = np.log(x)
    log_y = np.log(y)
    x_center = log_x - log_x.mean()
    y_center = log_y - log_y.mean()
    variance = float(np.dot(x_center, x_center))
    if variance == 0.0:
        raise ValueError("log x has no variance")
    slope = float(np.dot(x_center, y_center) / variance)
    intercept = float(log_y.mean() - slope * log_x.mean())
    residual = log_y - (intercept + slope * log_x)
    ss_res = float(np.dot(residual, residual))
    ss_tot = float(np.dot(y_center, y_center))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    corr = float(np.corrcoef(log_x, log_y)[0, 1])
    return {"slope": slope, "intercept": intercept, "r2": r2, "log_corr": corr, "n": int(x.size)}


def slope_bootstrap(x: np.ndarray, y: np.ndarray, n_boot: int = 1000, seed: int = SPLIT_SEED) -> dict:
    fit = loglog_fit(x, y)
    rng = np.random.default_rng(seed)
    slopes = []
    n = x.size
    for _ in range(n_boot):
        index = rng.integers(0, n, size=n)
        try:
            slopes.append(loglog_fit(x[index], y[index])["slope"])
        except ValueError:
            continue
    slopes = np.asarray(slopes, dtype=np.float64)
    fit["ci_low"] = float(np.quantile(slopes, 0.025))
    fit["ci_high"] = float(np.quantile(slopes, 0.975))
    fit["supports_inverse"] = bool(fit["ci_low"] <= -1.0 <= fit["ci_high"])
    fit["supports_inverse_sqrt"] = bool(fit["ci_low"] <= -0.5 <= fit["ci_high"])
    return fit


def interpolate_crossing(delays: np.ndarray, difference: np.ndarray) -> dict:
    """Locate where learned error minus Kalman error crosses from above to below zero."""
    delays = np.asarray(delays, dtype=np.float64)
    difference = np.asarray(difference, dtype=np.float64)
    for index in range(len(delays) - 1):
        left, right = difference[index], difference[index + 1]
        if left > 0.0 and right <= 0.0:
            frac = (0.0 - left) / (right - left)
            return {
                "tau_ms": float(delays[index] + frac * (delays[index + 1] - delays[index])),
                "status": "crossed",
            }
    if np.all(difference <= 0.0):
        return {"tau_ms": float(delays[0]), "status": "left_censored"}
    return {"tau_ms": None, "status": "right_censored"}


def _method_index(methods: np.ndarray) -> dict[str, int]:
    return {str(name): index for index, name in enumerate(methods.tolist())}


def _subset_mask(dataset: np.ndarray, name: str) -> np.ndarray:
    return dataset == name


def crossover_table(payload, n_boot: int, learned, kalman) -> dict:
    delays = payload["delay_ms"].astype(np.float64)
    methods = _method_index(payload["methods"])
    table = {}
    for dataset_name in sorted(set(payload["dataset"].tolist())):
        mask = _subset_mask(payload["dataset"], dataset_name)
        blocks = np.array(
            [
                "{}:{}".format(seq, track)
                for seq, track in zip(payload["sequence"][mask], payload["track_id"][mask])
            ]
        )
        pairs = []
        for learned_name in learned:
            for kalman_name in kalman:
                delay_rows = []
                for delay_index, delay in enumerate(delays):
                    err_l = payload["ade"][delay_index, methods[learned_name]][mask]
                    err_k = payload["ade"][delay_index, methods[kalman_name]][mask]
                    stats = paired_block_bootstrap(err_l, err_k, blocks, n_boot=n_boot)
                    stats["delay_ms"] = float(delay)
                    stats["learned_better"] = bool(stats["ci_high"] < 0.0)
                    delay_rows.append(stats)
                significant = [row["delay_ms"] for row in delay_rows if row["learned_better"]]
                stable = None
                for row in delay_rows:
                    later = [item for item in delay_rows if item["delay_ms"] >= row["delay_ms"]]
                    if row["learned_better"] and all(item["learned_better"] for item in later):
                        stable = row["delay_ms"]
                        break
                pairs.append(
                    {
                        "learned": learned_name,
                        "kalman": kalman_name,
                        "delays": delay_rows,
                        "significant_delays_ms": significant,
                        "crossover_ms": stable,
                        "first_significant_ms": significant[0] if significant else None,
                    }
                )
        table[dataset_name] = pairs
    return table


def _mean_metric(rows, method: str, metric: str) -> float:
    """Match training: sample-weighted error inside each delay, then the mean over delays."""
    buckets: dict[float, list[float]] = {}
    for row in rows:
        if row["method"] != method:
            continue
        delay = float(row["delay_ms"])
        count = float(row["n"])
        buckets.setdefault(delay, [0.0, 0.0])
        buckets[delay][0] += float(row[metric]) * count
        buckets[delay][1] += count
    if not buckets:
        raise KeyError(method)
    return float(np.mean([total / count for total, count in buckets.values()]))


def choose_primary(val_csv: str | None, available: list[str]) -> tuple[str, str]:
    """Pick the learned model and Kalman model with the lowest validation error.

    Selection uses the validation CSV only. Test errors are not consulted.
    """
    learned = [name for name in LEARNED_METHODS if name in available]
    kalman = [name for name in KALMAN_METHODS if name in available]
    if val_csv is None:
        return ("transformer" if "transformer" in learned else learned[0], "cv_kalman")
    with open(val_csv, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    learned_score = {name: _mean_metric(rows, name, "fde") for name in learned}
    kalman_score = {name: _mean_metric(rows, name, "ade") for name in kalman}
    best_learned = min(learned_score, key=learned_score.get)
    best_kalman = min(kalman_score, key=kalman_score.get)
    return best_learned, best_kalman


def _tracklets(frames: dict[int, tuple], min_length: int) -> list[tuple[np.ndarray, np.ndarray]]:
    frame_ids = sorted(frames)
    segments = []
    current = []
    for frame_id in frame_ids:
        if current and frame_id != current[-1] + 1:
            segments.append(current)
            current = []
        current.append(frame_id)
    if current:
        segments.append(current)
    tracklets = []
    for segment in segments:
        if len(segment) < min_length:
            continue
        centers = np.array([box_center(frames[frame_id]) for frame_id in segment], dtype=np.float64)
        tracklets.append((np.asarray(segment, dtype=np.int64), centers))
    return tracklets


def acceleration_study(payload, root: str, learned: str, kalman: str, min_windows: int = 3) -> dict:
    splits = discover_splits(root, strict=False)
    assert_protocol_splits(splits, require_dtb=False)
    if "DanceTrack" not in splits:
        raise FileNotFoundError("DanceTrack is required for the acceleration check")
    methods = _method_index(payload["methods"])
    dance = payload["dataset"] == "DanceTrack"
    delays = payload["delay_ms"].astype(np.float64)
    windows_by_track = defaultdict(list)
    for sample_index in np.flatnonzero(dance):
        key = (str(payload["sequence"][sample_index]), int(payload["track_id"][sample_index]))
        windows_by_track[key].append(int(sample_index))
    rows = []
    for spec in splits["DanceTrack"]["test"].values():
        sequence = load_sequence(spec)
        by_track = defaultdict(dict)
        for frame_id, boxes in sequence.frames.items():
            for track_id, box in boxes.items():
                by_track[track_id][frame_id] = box
        for track_id, frames in by_track.items():
            for segment_index, (frame_ids, centers) in enumerate(_tracklets(frames, min_length=12)):
                try:
                    accel = normal_acceleration(centers, sequence.fps, smooth=5)
                except ValueError:
                    continue
                frame_set = set(int(frame) for frame in frame_ids)
                member = []
                for sample_index in windows_by_track.get((sequence.name, int(track_id)), ()):
                    anchor = int(payload["anchor_frame"][sample_index])
                    if anchor in frame_set and (anchor - HISTORY + 1) in frame_set:
                        member.append(sample_index)
                if len(member) < min_windows:
                    continue
                member = np.asarray(member)
                difference = []
                cv_ade = []
                for delay_index, _delay in enumerate(delays):
                    learned_err = payload["ade"][delay_index, methods[learned]][member]
                    kalman_err = payload["ade"][delay_index, methods[kalman]][member]
                    difference.append(float(learned_err.mean() - kalman_err.mean()))
                    cv_ade.append(float(kalman_err.mean()))
                crossing = interpolate_crossing(delays, np.asarray(difference))
                rows.append(
                    {
                        "sequence": sequence.name,
                        "track_id": int(track_id),
                        "segment": segment_index,
                        "fps": sequence.fps,
                        "normal_acceleration": accel,
                        "n_windows": int(member.size),
                        "tau_ms": crossing["tau_ms"],
                        "tau_status": crossing["status"],
                        "cv_ade": cv_ade,
                        "difference": difference,
                    }
                )
    crossed = [row for row in rows if row["tau_status"] == "crossed" and row["normal_acceleration"] > 1.0]
    fit = None
    kinematic_corr = None
    if len(crossed) >= 5:
        accel = np.array([row["normal_acceleration"] for row in crossed])
        tau_s = np.array([row["tau_ms"] for row in crossed]) / 1000.0
        fit = slope_bootstrap(accel, tau_s)
        fit["pearson_tau_vs_2_over_a"] = float(np.corrcoef(tau_s, 2.0 / accel)[0, 1])
        fit["pearson_tau_vs_sqrt_2_over_a"] = float(np.corrcoef(tau_s, np.sqrt(2.0 / accel))[0, 1])
        predicted = 0.5 * accel[:, None] * (delays[None, :] / 1000.0) ** 2
        observed = np.array([row["cv_ade"] for row in crossed])
        kinematic_corr = float(np.corrcoef(predicted.ravel(), observed.ravel())[0, 1])
    return {
        "learned": learned,
        "kalman": kalman,
        "n_tracklets": len(rows),
        "n_crossed": len(crossed),
        "n_left_censored": sum(row["tau_status"] == "left_censored" for row in rows),
        "n_right_censored": sum(row["tau_status"] == "right_censored" for row in rows),
        "loglog_tau_vs_a": fit,
        "cv_ade_vs_half_a_tau2_pearson": kinematic_corr,
        "tracklets": rows,
        "delays_ms": delays.tolist(),
    }


def plot_ade_curves(payload, out_dir: Path, n_boot: int) -> None:
    delays = payload["delay_ms"].astype(np.float64)
    methods = [str(name) for name in payload["methods"].tolist()]
    for dataset_name in sorted(set(payload["dataset"].tolist())):
        mask = payload["dataset"] == dataset_name
        blocks = np.array(
            [
                "{}:{}".format(seq, track)
                for seq, track in zip(payload["sequence"][mask], payload["track_id"][mask])
            ]
        )
        figure, axis = plt.subplots(figsize=(8.0, 4.8))
        for method_index, method in enumerate(methods):
            means, lows, highs = [], [], []
            for delay_index, _delay in enumerate(delays):
                values = payload["ade"][delay_index, method_index][mask]
                mean, low, high = block_mean_ci(values, blocks, n_boot=n_boot, seed=SPLIT_SEED + method_index)
                means.append(mean)
                lows.append(low)
                highs.append(high)
            axis.plot(delays, means, marker="o", linewidth=1.6, label=method)
            axis.fill_between(delays, lows, highs, alpha=0.12)
        axis.set_xlabel("Simulated delay (ms)")
        axis.set_ylabel("ADE (pixels)")
        axis.set_title("{}: ADE vs injected delay".format(dataset_name))
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=8, ncol=2)
        figure.tight_layout()
        path = out_dir / "ade_vs_delay_{}.png".format(dataset_name)
        figure.savefig(path, dpi=160)
        plt.close(figure)
        print("saved", path)


def plot_acceleration(study: dict, out_dir: Path) -> None:
    crossed = [row for row in study["tracklets"] if row["tau_status"] == "crossed"]
    if len(crossed) < 3:
        print("skip acceleration scatter; only {} interior crossings".format(len(crossed)))
        return
    accel = np.array([row["normal_acceleration"] for row in crossed])
    tau = np.array([row["tau_ms"] for row in crossed])
    figure, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    axes[0].scatter(2.0 / accel, tau, s=18, alpha=0.75)
    axes[0].set_xlabel("2 / a  (s² / px)")
    axes[0].set_ylabel("Crossover delay τ (ms)")
    axes[0].set_title("τ against 2/a")
    axes[0].grid(True, alpha=0.3)
    axes[1].scatter(accel, tau, s=18, alpha=0.75)
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Normal acceleration a (px/s²)")
    axes[1].set_ylabel("τ (ms)")
    fit = study.get("loglog_tau_vs_a") or {}
    if fit:
        grid = np.exp(np.linspace(np.log(accel.min()), np.log(accel.max()), 50))
        # fit is on tau in seconds: log(tau_s) = intercept + slope log a
        tau_s = np.exp(fit["intercept"] + fit["slope"] * np.log(grid))
        axes[1].plot(grid, tau_s * 1000.0, color="black", linewidth=1.5, label="fitted slope {:.2f}".format(fit["slope"]))
        ref = tau_s[0] * (grid / grid[0]) ** (-0.5)
        axes[1].plot(grid, ref * 1000.0, linestyle="--", color="gray", label="slope -1/2")
        axes[1].legend(fontsize=8)
    axes[1].set_title("log τ vs log a")
    axes[1].grid(True, which="both", alpha=0.3)
    figure.tight_layout()
    path = out_dir / "acceleration_tau_DanceTrack.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    print("saved", path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Crossover and acceleration analysis")
    parser.add_argument("--per-sample", default="results/per_sample_test.npz")
    parser.add_argument("--val-csv", default="results/eval_val.csv")
    parser.add_argument("--root", default="data/raw")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--learned", default="")
    parser.add_argument("--kalman", default="cv_kalman")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = np.load(args.per_sample, allow_pickle=False)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    available = [str(name) for name in payload["methods"].tolist()]
    learned = [name for name in LEARNED_METHODS if name in available]
    kalman = [name for name in KALMAN_METHODS if name in available]
    if not learned or not kalman:
        raise RuntimeError("Per-sample file is missing learned or Kalman methods: {}".format(available))
    val_csv = args.val_csv if args.val_csv and Path(args.val_csv).is_file() else None
    primary_learned, primary_kalman = choose_primary(val_csv, available)
    if args.learned:
        primary_learned = args.learned
    accel_kalman = args.kalman
    print("primary learned={} (val)  acceleration reference={}".format(primary_learned, accel_kalman))
    curves_boot = min(args.n_boot, 400)
    plot_ade_curves(payload, out_dir, n_boot=curves_boot)
    table = crossover_table(payload, args.n_boot, learned, kalman)
    study = acceleration_study(payload, args.root, primary_learned, accel_kalman)
    plot_acceleration(study, out_dir)
    # Drop the long per-window vectors from the json written for the scatter;
    # keep the tracklet summary.
    slim_tracklets = []
    for row in study["tracklets"]:
        slim_tracklets.append({key: value for key, value in row.items() if key not in ("cv_ade", "difference")})
    study_out = dict(study)
    study_out["tracklets"] = slim_tracklets
    report = {
        "primary_learned_by_val_fde": primary_learned,
        "primary_kalman_by_val_ade": primary_kalman,
        "acceleration_reference_kalman": accel_kalman,
        "crossover": table,
        "acceleration": study_out,
    }
    path = out_dir / "analysis.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("saved", path)
    for dataset_name, pairs in table.items():
        for pair in pairs:
            if pair["learned"] == primary_learned and pair["kalman"] in (accel_kalman, primary_kalman):
                print(
                    "{} {} vs {} crossover={} first_significant={}".format(
                        dataset_name,
                        pair["learned"],
                        pair["kalman"],
                        pair["crossover_ms"],
                        pair["first_significant_ms"],
                    )
                )


if __name__ == "__main__":
    main()
