"""Plot training curves, hyperparameter search and Kalman q selection figures.

Inputs (auto-discovered when not given explicitly):

- ``runs/**/history.json`` written by ``tools/train.py`` and
  ``tools/tune_hparams.py``: per-epoch ``train_loss``, ``val_fde``, ``val_ade``
  (plus optional ``per_delay``).
- ``hparam_search.json`` written by ``tools/tune_hparams.py``: per-model
  9-trial summaries with ``best_val_fde`` and the winning config.
- ``kalman_q.json`` written by ``tools/tune_kalman.py``: CV / CA / IMM trial
  metric grids and the selected ``q`` values.

Generated figures:

- ``training_curves_<model>.png`` for final ``runs/<model>/history.json``
  (only when those histories exist);
- ``search_curves_<model>.png`` from ``runs/search/<model>/trial*/history.json``;
- ``hparam_search.png``: per-model trial ``best_val_fde`` bars + winner;
- ``kalman_q_selection.png``: CV / CA validation metric vs q and IMM heatmap
  with the selected points marked.

Examples:
    python tools/plot_training.py
    python tools/plot_training.py --runs-dir runs \
        --hparam-file results/hparam_search.json \
        --kalman-file results/kalman_q.json --out-dir results
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODEL_ORDER = ("lstm", "transformer", "pvt")
COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22")


def _discover(name: str, explicit: str = "") -> Optional[Path]:
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise SystemExit("File not found: {}".format(path))
        return path
    candidates = [
        _REPO_ROOT / "results" / name,
        *sorted((_REPO_ROOT / "results" / "visualizations").glob("*/*/" + name)),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _default_out_dir() -> Path:
    for candidate in (
        _REPO_ROOT / "results" / "hparam_search.json",
        _REPO_ROOT / "results" / "kalman_q.json",
        *sorted((_REPO_ROOT / "results" / "visualizations").glob("*/*/hparam_search.json")),
        *sorted((_REPO_ROOT / "results" / "visualizations").glob("*/*/kalman_q.json")),
    ):
        if candidate.is_file():
            return candidate.parent
    return _REPO_ROOT / "results"


def load_histories(runs_dir: Path) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    """Return (final_histories_by_model, search_histories_by_model)."""
    final: Dict[str, Dict[str, Any]] = {}
    search: Dict[str, List[Dict[str, Any]]] = {}
    if not runs_dir.is_dir():
        return final, search
    for path in sorted(runs_dir.rglob("history.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            print("skip unreadable {}: {}".format(path, exc))
            continue
        if not payload.get("history"):
            print("skip empty history {}".format(path))
            continue
        parts = path.relative_to(runs_dir).parts
        if "search" in parts:
            model = payload.get("model") or parts[parts.index("search") + 1]
            trial_dir = path.parent.name
            search.setdefault(model, []).append(
                {"path": path, "trial": trial_dir, "payload": payload}
            )
        else:
            model = payload.get("model") or path.parent.name
            final[model] = {"path": path, "payload": payload}
    for model in search:
        search[model].sort(key=lambda item: item["trial"])
    return final, search


def _history_axis_values(payload: Mapping[str, Any], key: str) -> Tuple[List[int], List[float]]:
    epochs, values = [], []
    for entry in payload.get("history", []):
        if key not in entry or entry[key] is None:
            continue
        epochs.append(int(entry["epoch"]))
        values.append(float(entry[key]))
    return epochs, values


def _plot_training_curves(
    model: str,
    payload: Mapping[str, Any],
    out_path: Path,
    dpi: int = 160,
) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    best_epoch = payload.get("best_epoch")
    best_val_fde = payload.get("best_val_fde")
    series = (
        ("train_loss", "Train loss (Smooth L1)", axes[0]),
        ("val_fde", "Validation FDE (px)", axes[1]),
        ("val_ade", "Validation ADE (px)", axes[2]),
    )
    for key, title, axis in series:
        epochs, values = _history_axis_values(payload, key)
        if not values:
            axis.text(0.5, 0.5, "not logged", ha="center", va="center", transform=axis.transAxes)
            axis.set_title(title)
            continue
        axis.plot(epochs, values, marker="o", linewidth=1.6, color=COLORS[0])
        if key == "val_fde" and best_epoch is not None:
            if int(best_epoch) in epochs:
                index = epochs.index(int(best_epoch))
                axis.scatter(
                    [epochs[index]],
                    [values[index]],
                    color="#d62728",
                    marker="*",
                    s=160,
                    zorder=5,
                    label="best epoch {}{}".format(
                        best_epoch,
                        " ({:.3f} px)".format(best_val_fde)
                        if best_val_fde is not None
                        else "",
                    ),
                )
                axis.axvline(epochs[index], color="#d62728", linestyle=":", alpha=0.5)
                axis.legend(fontsize=8)
        axis.set_xlabel("Epoch")
        axis.set_title(title)
        axis.grid(True, alpha=0.3)
    config = "lr={} wd={} dropout={}".format(
        payload.get("lr"), payload.get("weight_decay"), payload.get("dropout")
    )
    figure.suptitle("{} training curves ({})".format(model, config), y=1.02)
    figure.tight_layout()
    figure.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)
    print("saved", out_path)


def _plot_search_curves(
    model: str,
    trials: Sequence[Mapping[str, Any]],
    winner_trial: Optional[str],
    out_path: Path,
    dpi: int = 160,
) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    for index, trial in enumerate(trials):
        payload = trial["payload"]
        label = trial["trial"]
        color = "#d62728" if winner_trial == label else COLORS[index % len(COLORS)]
        linewidth = 2.4 if winner_trial == label else 1.2
        alpha = 1.0 if winner_trial == label else 0.75
        for key, axis in (
            ("train_loss", axes[0]),
            ("val_fde", axes[1]),
            ("val_ade", axes[2]),
        ):
            epochs, values = _history_axis_values(payload, key)
            if not values:
                continue
            axis.plot(
                epochs,
                values,
                marker="o",
                markersize=3.5,
                linewidth=linewidth,
                color=color,
                alpha=alpha,
                label=label,
            )
    for axis, title in (
        (axes[0], "Train loss (Smooth L1)"),
        (axes[1], "Validation FDE (px)"),
        (axes[2], "Validation ADE (px)"),
    ):
        axis.set_xlabel("Epoch")
        axis.set_title(title)
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=7, ncol=2)
    figure.suptitle(
        "{} search trials ({}{})".format(
            model,
            "{} trials".format(len(trials)),
            ", winner={} in red".format(winner_trial) if winner_trial else "",
        ),
        y=1.02,
    )
    figure.tight_layout()
    figure.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)
    print("saved", out_path)


def _plot_hparam_search(payload: Mapping[str, Any], out_path: Path, dpi: int = 160) -> None:
    models = payload.get("models", {})
    ordered = [name for name in MODEL_ORDER if name in models] + sorted(
        name for name in models if name not in MODEL_ORDER
    )
    if not ordered:
        print("skip hparam search plot: no models in JSON")
        return
    figure, axes = plt.subplots(1, len(ordered), figsize=(5.0 * len(ordered), 4.0), squeeze=False)
    for index, model in enumerate(ordered):
        axis = axes[0][index]
        model_payload = models[model]
        trials = model_payload.get("trials", [])
        if not trials:
            axis.text(0.5, 0.5, "no trials", ha="center", va="center", transform=axis.transAxes)
            axis.set_title(model)
            continue
        names = ["T{}".format(trial.get("trial", i)) for i, trial in enumerate(trials)]
        values = [float(trial.get("best_val_fde", float("nan"))) for trial in trials]
        winner = model_payload.get("winner", {})
        winner_index = winner.get("trial")
        bar_colors = [
            "#d62728" if (winner_index is not None and trial.get("trial") == winner_index)
            else "#4c78a8"
            for trial in trials
        ]
        bars = axis.bar(names, values, color=bar_colors, alpha=0.92)
        for bar, value in zip(bars, values):
            if np.isfinite(value):
                axis.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height(),
                    "{:.2f}".format(value),
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )
        axis.set_title(
            "{} winner T{}: lr={} wd={} dropout={}".format(
                model,
                winner.get("trial"),
                winner.get("lr"),
                winner.get("weight_decay"),
                winner.get("dropout"),
            ),
            fontsize=9,
        )
        axis.set_xlabel("Trial (SEARCH_CONFIGS index)")
        if index == 0:
            axis.set_ylabel("Best validation FDE (px)")
        axis.tick_params(axis="x", labelsize=7)
        axis.grid(True, axis="y", alpha=0.3)
    figure.suptitle(
        "Hyperparameter search ({} configs x {} epochs, red = winner)".format(
            len(payload.get("configs", [])), payload.get("epochs_per_trial", "?")
        ),
        y=1.02,
    )
    figure.tight_layout()
    figure.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)
    print("saved", out_path)


def _trial_metric_key(trials: Sequence[Mapping[str, Any]]) -> str:
    for key in ("val_fde", "val_ade"):
        if any(key in trial for trial in trials):
            return key
    return "val_ade"


def _plot_kalman_q(payload: Mapping[str, Any], out_path: Path, dpi: int = 160) -> None:
    cv_trials = payload.get("cv_trials", [])
    ca_trials = payload.get("ca_trials", [])
    imm_trials = payload.get("imm_trials", [])
    metric_key = _trial_metric_key(list(cv_trials) + list(ca_trials) + list(imm_trials))
    metric_label = "Validation FDE (px)" if metric_key == "val_fde" else "Validation ADE (px)"

    figure, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))

    for axis, trials, chosen, title, chosen_key in (
        (axes[0], cv_trials, payload.get("cv_kalman", {}), "CV Kalman", "q"),
        (axes[1], ca_trials, payload.get("ca_kalman", {}), "CA Kalman", "q"),
    ):
        points = sorted(
            (float(trial["q"]), float(trial[metric_key]))
            for trial in trials
            if "q" in trial and metric_key in trial
        )
        if not points:
            axis.text(0.5, 0.5, "no trials", ha="center", va="center", transform=axis.transAxes)
            axis.set_title(title)
            continue
        q_values = [point[0] for point in points]
        metric_values = [point[1] for point in points]
        axis.semilogx(q_values, metric_values, marker="o", linewidth=1.5, color=COLORS[0])
        selected_q = chosen.get(chosen_key)
        selected_value = chosen.get(metric_key)
        if selected_value is None and selected_q is not None:
            matches = [value for q, value in points if np.isclose(q, float(selected_q))]
            selected_value = matches[0] if matches else None
        if selected_q is not None and selected_value is not None:
            axis.scatter(
                [float(selected_q)],
                [float(selected_value)],
                marker="*",
                s=180,
                color="#d62728",
                zorder=5,
                label="selected q={:.4g} ({:.3f})".format(float(selected_q), float(selected_value)),
            )
            axis.axvline(float(selected_q), color="#d62728", linestyle=":", alpha=0.6)
            axis.legend(fontsize=8)
        if "val_fde" in chosen:
            title += " (selected by val FDE)"
        else:
            title += " (legacy file: selected by val ADE)"
        axis.set_title(title, fontsize=9)
        axis.set_xlabel("Process noise q")
        axis.set_ylabel(metric_label)
        axis.grid(True, which="both", alpha=0.3)

    axis = axes[2]
    if imm_trials and all(key in imm_trials[0] for key in ("q_cv", "q_ca")) and metric_key in imm_trials[0]:
        q_cv_values = sorted({float(trial["q_cv"]) for trial in imm_trials})
        q_ca_values = sorted({float(trial["q_ca"]) for trial in imm_trials})
        grid = np.full((len(q_cv_values), len(q_ca_values)), np.nan)
        for trial in imm_trials:
            row = q_cv_values.index(float(trial["q_cv"]))
            col = q_ca_values.index(float(trial["q_ca"]))
            grid[row, col] = float(trial[metric_key])
        image = axis.imshow(grid, origin="lower", aspect="auto", cmap="viridis")
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label=metric_label)
        axis.set_xticks(range(len(q_ca_values)))
        axis.set_xticklabels(["{:.3g}".format(v) for v in q_ca_values], rotation=45, fontsize=7)
        axis.set_yticks(range(len(q_cv_values)))
        axis.set_yticklabels(["{:.3g}".format(v) for v in q_cv_values], fontsize=7)
        for row in range(len(q_cv_values)):
            for col in range(len(q_ca_values)):
                value = grid[row, col]
                if np.isfinite(value):
                    axis.text(col, row, "{:.2f}".format(value), ha="center", va="center",
                              color="white", fontsize=6.5)
        selected = payload.get("imm", {})
        selected_q_cv = selected.get("q_cv")
        selected_q_ca = selected.get("q_ca")
        if (
            selected_q_cv is not None
            and selected_q_ca is not None
            and float(selected_q_cv) in q_cv_values
            and float(selected_q_ca) in q_ca_values
        ):
            row = q_cv_values.index(float(selected_q_cv))
            col = q_ca_values.index(float(selected_q_ca))
            axis.scatter([col], [row], marker="*", s=220, color="#d62728", zorder=5)
            axis.set_title(
                "IMM (selected q_cv={} q_ca={})".format(selected_q_cv, selected_q_ca),
                fontsize=9,
            )
        else:
            axis.set_title("IMM", fontsize=9)
        axis.set_xlabel("q_ca")
        axis.set_ylabel("q_cv")
    else:
        axis.text(0.5, 0.5, "no IMM trials", ha="center", va="center", transform=axis.transAxes)
        axis.set_title("IMM", fontsize=9)

    figure.suptitle(
        "Kalman q tuning on validation ({}, red star = selected)".format(
            "val_fde" if metric_key == "val_fde" else "val_ade"
        ),
        y=1.03,
    )
    figure.tight_layout()
    figure.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)
    print("saved", out_path)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot training/tuning figures")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--hparam-file", default="")
    parser.add_argument("--kalman-file", default="")
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--dpi", type=int, default=160)
    args = parser.parse_args(argv)
    args.runs_dir = str(Path(args.runs_dir))
    return args


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir) if args.out_dir else _default_out_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    print("out_dir:", out_dir)

    hparam_path = _discover("hparam_search.json", args.hparam_file)
    kalman_path = _discover("kalman_q.json", args.kalman_file)
    hparam_payload = json.loads(hparam_path.read_text(encoding="utf-8")) if hparam_path else None
    kalman_payload = json.loads(kalman_path.read_text(encoding="utf-8")) if kalman_path else None
    print("hparam file:", hparam_path or "(missing)")
    print("kalman file:", kalman_path or "(missing)")

    final_histories, search_histories = load_histories(runs_dir)
    print("final histories:", {k: str(v["path"]) for k, v in final_histories.items()})
    print(
        "search histories:",
        {k: len(v) for k, v in search_histories.items()},
    )

    for model, item in sorted(final_histories.items()):
        _plot_training_curves(
            model,
            item["payload"],
            out_dir / "training_curves_{}.png".format(model),
            dpi=args.dpi,
        )
    if not final_histories:
        print(
            "note: no final runs/<model>/history.json found; only search-trial "
            "curves will be plotted"
        )

    winners: Dict[str, Any] = {}
    if hparam_payload:
        for model, model_payload in hparam_payload.get("models", {}).items():
            winner = model_payload.get("winner", {})
            if winner.get("trial") is not None:
                winners[model] = "trial{:02d}".format(int(winner["trial"]))
        _plot_hparam_search(hparam_payload, out_dir / "hparam_search.png", dpi=args.dpi)

    for model, trials in sorted(search_histories.items()):
        _plot_search_curves(
            model,
            trials,
            winners.get(model),
            out_dir / "search_curves_{}.png".format(model),
            dpi=args.dpi,
        )

    if kalman_payload:
        _plot_kalman_q(kalman_payload, out_dir / "kalman_q_selection.png", dpi=args.dpi)


if __name__ == "__main__":
    main()
