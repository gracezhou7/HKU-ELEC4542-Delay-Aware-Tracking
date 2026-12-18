# Delay-Aware Visual Tracking

ELEC4542 final project: **Learning Delay-Aware Visual Tracking — Estimating the Present from Delayed Observations**.

This repository contains a data pipeline plus a small, runnable experimental
suite for comparing classical delay compensation with learned motion predictors.

## What is implemented

- MOT and OTB annotation loading with invalid-box filtering
- Video-level train/val/test splits (seed 4542):
  - DanceTrack 40 / 10 / 15
  - MOT17 5 / 1 / 1 (use FRCNN when available)
  - DTB70 50 / 10 / 10
- History windows with continuous-delay target-box interpolation
- Normalized motion, time intervals, relative motion factor, Fourier delay code
- PyTorch `Dataset` / `DataLoader`; training samples random delays in 33–200 ms
- Baselines: No-comp / Linear / CV-Kalman / CA-Kalman / Polynomial
- Models: LSTM / Transformer / small motion-only 1-D Conv baseline
- FDE evaluation per dataset and per delay; optional model checkpoint
- Unit tests for data, baselines, metrics and model shapes

## Data layout

```text
data/raw/
  DanceTrack/
    dancetrack/              # optional extra level; both layouts are accepted
      train/<sequence>/gt/gt.txt
      val/<sequence>/gt/gt.txt
  MOT17/                     # or MOT17Labels/
    train/MOT17-02-FRCNN/{gt/gt.txt,seqinfo.ini}
  DTB70/<sequence>/groundtruth_rect.txt
```

Only annotations and `seqinfo.ini` are needed. Images are optional and are not
used by the models.

Important: DanceTrack's actual `seqinfo.ini` has `frameRate=20` (not 30).  The
code reads the per-sequence frame rate for DanceTrack/MOT17 and uses 30 for
DTB70.  A hard-coded 30 for DanceTrack would make every delay 1.5x too large.

### Annotation-only downloads

DanceTrack's official Hugging Face zips include all images (several GB).  To
fetch only `gt/gt.txt` + `seqinfo.ini` with HTTP range requests:

```bash
pip install remotezip
python scripts/download_dancetrack_annotations.py --out data/raw
```

This creates `data/raw/DanceTrack/dancetrack/{train,val}/<seq>/...` with
40 train and 25 val sequences.

MOT17 labels are a small separate archive:

```bash
wget https://motchallenge.net/data/MOT17Labels.zip
mkdir -p data/raw/MOT17Labels
unzip -q MOT17Labels.zip -d data/raw/MOT17Labels
```

DTB70's archive is downloaded separately; keep only
`<seq>/groundtruth_rect.txt` (images are optional for the model).

## Setup

```bash
./scripts/setup.sh
source .venv/bin/activate
```

The setup script creates `.venv`, installs PyTorch (CUDA 12.8 wheels on Linux),
installs the local package in editable mode, and runs the unit tests.

## Preprocess check

```bash
python -m data.preprocess --root data/raw --allow-missing
```

`--allow-missing` skips datasets that are not downloaded yet. The summary is
written to `data/processed/preprocess_summary.json`.

## Baselines (no training)

```bash
python evaluate.py \
  --root data/raw \
  --split test \
  --delays 33 66 100 133 166 200 \
  --out results/eval_baselines.csv
```

This evaluates No-compensation, Linear extrapolation, CV-Kalman, CA-Kalman,
and Polynomial extrapolation on the same test episodes.  Results are grouped by
`dataset` (DanceTrack / MOT17 / DTB70).

## Train a model

```bash
python train.py --model lstm --root data/raw --epochs 30 --seed 0 \
  --output-dir runs/lstm_seed0

python train.py --model transformer --root data/raw --epochs 30 --seed 0 \
  --output-dir runs/transformer_seed0
```

Use `--allow-missing` if only some datasets are downloaded. Checkpoint
selection uses validation FDE at 100 ms by default.

## Evaluate trained model

```bash
python evaluate.py \
  --root data/raw --split test \
  --checkpoint runs/lstm_seed0/best.pt \
  --method-name lstm_seed0 \
  --out results/eval_lstm_seed0.csv
```

The CSV contains:

```text
method,dataset,delay_ms,n,fde,fde_std,norm_fde,success_0.5diag,params,ms_per_sample
```

## Metrics note

The current dataset returns **one target box** at the requested target time
(anchor + delay), not a multi-step future trajectory.  Therefore we report
**FDE = mean center Euclidean error**.  For a single target point, ADE and FDE
are the same number; we do not claim a multi-step trajectory ADE.

Kalman `Q` and `R` are **tuned on validation** (`--kalman-q`, `--kalman-r`),
not gradient-trained.

## Optional ablations

- No delay input: add `--no-delay` to `train.py`; the delay encoding is zeroed.
- History length: `--history 4/8/16`; use a fixed common anchor set if comparing
  history lengths (the anchor builder otherwise depends on history length).
- Motion-only conv baseline: `--model conv` (approximation of PVT++ motion branch).

## Main files

```text
data/                   # dataset, splits, windows, features, loaders
baselines.py            # classical methods on a batch
models.py               # LSTM / Transformer / motion-conv
metrics.py              # FDE, normalized error, success
train.py                # training loop
evaluate.py             # per-dataset, per-delay evaluation
tests/                  # unit tests
```
