#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python tools/preprocess.py --root data/raw --allow-missing
python tools/evaluate.py --config configs/baselines.json

python tools/train.py --config configs/lstm.json
python tools/evaluate.py --config configs/eval_lstm.json

python tools/train.py --config configs/transformer.json
python tools/evaluate.py --config configs/eval_transformer.json
