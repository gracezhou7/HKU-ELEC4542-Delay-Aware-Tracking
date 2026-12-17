#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python -m data.preprocess --root data/raw --allow-missing
python evaluate.py --root data/raw --split test --out results/eval_baselines.csv

python train.py --model lstm --root data/raw --epochs 30 --seed 0 --output-dir runs/lstm_seed0
python evaluate.py --root data/raw --split test --checkpoint runs/lstm_seed0/best.pt \
  --method-name lstm_seed0 --out results/eval_lstm_seed0.csv

python train.py --model transformer --root data/raw --epochs 30 --seed 0 --output-dir runs/transformer_seed0
python evaluate.py --root data/raw --split test --checkpoint runs/transformer_seed0/best.pt \
  --method-name transformer_seed0 --out results/eval_transformer_seed0.csv
