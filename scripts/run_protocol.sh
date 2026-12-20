#!/usr/bin/env bash
# Full protocol: tune Kalman q, search learned hyperparameters, retrain, evaluate, analyze.
# Delays are injected in code. Datasets present under data/raw are included.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-}"
if [[ -z "${PY}" && -x .venv/bin/python ]]; then
  PY=".venv/bin/python"
fi
PY="${PY:-python3}"
export PYTHONUNBUFFERED=1

"${PY}" -m unittest discover -s tests -q
"${PY}" tools/preprocess.py --root data/raw --allow-missing --output data/processed/preprocess_summary.json
"${PY}" tools/tune_kalman.py --root data/raw --allow-missing --out results/kalman_q.json \
  --q-min 1 --q-max 1e7 --q-count 8 --imm-count 4
"${PY}" tools/tune_hparams.py --root data/raw --allow-missing --out results/hparam_search.json

# Final training uses the validation winner for each model and the same epoch count.
"${PY}" - <<'PY'
import json
import subprocess
import sys
from pathlib import Path

from data.protocol import FINAL_EPOCHS

report = json.loads(Path("results/hparam_search.json").read_text())
epochs = str(FINAL_EPOCHS)
for model, payload in report["models"].items():
    winner = payload["winner"]
    cmd = [
        sys.executable,
        "tools/train.py",
        "--model", model,
        "--root", "data/raw",
        "--allow-missing",
        "--epochs", epochs,
        "--lr", str(winner["lr"]),
        "--weight-decay", str(winner["weight_decay"]),
        "--dropout", str(winner["dropout"]),
        "--output-dir", f"runs/{model}",
        "--seed", "0",
    ]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    Path("checkpoints").mkdir(exist_ok=True)
    source = Path(f"runs/{model}/best.pt")
    target = Path(f"checkpoints/{model}.pt")
    target.write_bytes(source.read_bytes())
PY

"${PY}" tools/evaluate.py --root data/raw --split val --allow-missing \
  --kalman-config results/kalman_q.json \
  --checkpoint checkpoints/lstm.pt checkpoints/transformer.pt checkpoints/pvt.pt \
  --out results/eval_val.csv
"${PY}" tools/evaluate.py --root data/raw --split test --allow-missing \
  --kalman-config results/kalman_q.json \
  --checkpoint checkpoints/lstm.pt checkpoints/transformer.pt checkpoints/pvt.pt \
  --out results/eval_test.csv \
  --per-sample results/per_sample_test.npz
"${PY}" tools/analysis.py --per-sample results/per_sample_test.npz \
  --val-csv results/eval_val.csv --root data/raw --out-dir results
"${PY}" tools/plot.py results/eval_test.csv --out-dir results
"${PY}" tools/plot_training.py --runs-dir runs --out-dir results
