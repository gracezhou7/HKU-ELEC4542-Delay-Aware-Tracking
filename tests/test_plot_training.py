import json
import tempfile
import unittest
from pathlib import Path

from tools.plot_training import main


def _history(model, epochs=3, base=10.0):
    history = []
    for epoch in range(1, epochs + 1):
        history.append(
            {
                "epoch": epoch,
                "train_loss": 0.01 / epoch,
                "val_fde": base - epoch,
                "val_ade": (base - epoch) * 0.6,
                "per_delay": {},
                "seconds": 1.0,
            }
        )
    return {
        "model": model,
        "epochs": epochs,
        "best_epoch": epochs,
        "best_val_fde": base - epochs,
        "lr": 0.001,
        "weight_decay": 1e-4,
        "dropout": 0.1,
        "seed": 0,
        "history": history,
    }


def _write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class PlotTrainingTests(unittest.TestCase):
    def test_generates_curve_and_tuning_figures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = root / "runs"
            _write_json(runs / "lstm" / "history.json", _history("lstm"))
            _write_json(runs / "search" / "lstm" / "trial00" / "history.json", _history("lstm"))
            _write_json(runs / "search" / "lstm" / "trial01" / "history.json", _history("lstm", base=12.0))

            hparam = _write_json(
                root / "hparam_search.json",
                {
                    "epochs_per_trial": 5,
                    "configs": [{"lr": 1e-3}],
                    "models": {
                        "lstm": {
                            "winner": {
                                "trial": 0,
                                "lr": 1e-3,
                                "weight_decay": 1e-4,
                                "dropout": 0.1,
                                "best_val_fde": 7.0,
                                "best_epoch": 3,
                            },
                            "trials": [
                                {"trial": 0, "lr": 1e-3, "weight_decay": 1e-4, "dropout": 0.1,
                                 "best_val_fde": 7.0, "best_epoch": 3},
                                {"trial": 1, "lr": 1e-3, "weight_decay": 1e-4, "dropout": 0.1,
                                 "best_val_fde": 9.0, "best_epoch": 3},
                            ],
                        }
                    },
                },
            )
            kalman = _write_json(
                root / "kalman_q.json",
                {
                    "r": 1.0,
                    "selection": "legacy",
                    "cv_kalman": {"q": 100.0, "val_ade": 2.0},
                    "ca_kalman": {"q": 100.0, "val_ade": 3.0},
                    "imm": {"q_cv": 100.0, "q_ca": 100.0, "val_ade": 2.5},
                    "cv_trials": [
                        {"q": 1.0, "val_ade": 5.0},
                        {"q": 100.0, "val_ade": 2.0},
                    ],
                    "ca_trials": [
                        {"q": 1.0, "val_ade": 6.0},
                        {"q": 100.0, "val_ade": 3.0},
                    ],
                    "imm_trials": [
                        {"q_cv": q_cv, "q_ca": q_ca, "val_ade": 2.0 + q_cv + q_ca}
                        for q_cv in (1.0, 100.0)
                        for q_ca in (1.0, 100.0)
                    ],
                },
            )
            out_dir = root / "out"
            main(
                [
                    "--runs-dir", str(runs),
                    "--hparam-file", str(hparam),
                    "--kalman-file", str(kalman),
                    "--out-dir", str(out_dir),
                ]
            )
            for name in (
                "training_curves_lstm.png",
                "search_curves_lstm.png",
                "hparam_search.png",
                "kalman_q_selection.png",
            ):
                path = out_dir / name
                self.assertTrue(path.is_file(), name)
                self.assertGreater(path.stat().st_size, 1000)

    def test_supports_new_kalman_fde_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kalman = _write_json(
                root / "kalman_q.json",
                {
                    "r": 1.0,
                    "selection": "minimum mean validation FDE",
                    "cv_kalman": {"q": 10.0, "val_fde": 2.5, "val_ade": 1.5},
                    "ca_kalman": {"q": 10.0, "val_fde": 3.5, "val_ade": 2.5},
                    "imm": {"q_cv": 10.0, "q_ca": 10.0, "val_fde": 2.0, "val_ade": 1.2},
                    "cv_trials": [
                        {"q": 1.0, "val_fde": 4.0, "val_ade": 2.0},
                        {"q": 10.0, "val_fde": 2.5, "val_ade": 1.5},
                    ],
                    "ca_trials": [
                        {"q": 1.0, "val_fde": 5.0, "val_ade": 3.0},
                        {"q": 10.0, "val_fde": 3.5, "val_ade": 2.5},
                    ],
                    "imm_trials": [
                        {"q_cv": q_cv, "q_ca": q_ca, "val_fde": 2.0 + 0.1 * q_cv, "val_ade": 1.0}
                        for q_cv in (1.0, 10.0)
                        for q_ca in (1.0, 10.0)
                    ],
                },
            )
            out_dir = root / "out"
            main(
                [
                    "--runs-dir", str(root / "runs"),
                    "--kalman-file", str(kalman),
                    "--out-dir", str(out_dir),
                ]
            )
            path = out_dir / "kalman_q_selection.png"
            self.assertTrue(path.is_file())
            self.assertGreater(path.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
