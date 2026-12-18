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

## Project structure

```text
configs/                # Experiment and evaluation JSON configs
core/                   # Classical baselines and evaluation metrics
data/                   # Dataset loaders, splits, windows, features, preprocessing
models/                 # LSTM / Transformer / motion-conv predictors
tools/                  # CLI entry points: preprocess, train, evaluate, plot, ...
scripts/                # Shell setup and experiment runners
tests/                  # Unit tests
results/                # Evaluation CSVs and figures
data/raw/               # External raw data (ignored by Git)
runs/                   # Checkpoints and training logs (ignored by Git)
output/                 # Generated output (ignored by Git)
```

All Python entry points live under `tools/`; the repository root keeps only
project metadata, documentation, and directories.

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
python -m pip install \
  -i https://pypi.tuna.tsinghua.edu.cn/simple \
  --timeout 120 \
  --retries 10 \
  remotezip
python tools/download_dancetrack_annotations.py --out data/raw
```

This creates `data/raw/DanceTrack/dancetrack/{train,val}/<seq>/...` with
40 train and 25 val sequences.

MOT17 labels are a small separate archive:

```bash
wget https://motchallenge.net/data/MOT17Labels.zip
mkdir -p data/raw/MOT17Labels
unzip -q MOT17Labels.zip -d data/raw/MOT17Labels
```

DTB70 is hosted separately on Baidu Netdisk and must be downloaded manually.Therefore, I have already downloaded it and placed these data in the github repo.

## Setup

```bash
./scripts/setup.sh
source .venv/bin/activate
```

The setup script creates `.venv`, installs PyTorch (CUDA 12.8 wheels on Linux),
installs the local package in editable mode, and runs the unit tests.

We use Tsinghua mirror on default. You can also change PYPI_INDEX_URL if you wish to use PyPI mirror.

## Preprocess check

```bash
python tools/preprocess.py --root data/raw --allow-missing
```

`--allow-missing` skips datasets that are not downloaded yet. The summary is
written to `data/processed/preprocess_summary.json`.

## Baselines (no training)

```bash
python tools/evaluate.py --config configs/baselines.json
```

The config can be overridden from the command line:

```bash
python tools/evaluate.py --config configs/baselines.json --out results/eval_baselines.csv
```

This evaluates No-compensation, Linear extrapolation, CV-Kalman, CA-Kalman,
and Polynomial extrapolation on the same test episodes.  Results are grouped by
`dataset` (DanceTrack / MOT17 / DTB70).

## Train a model

```bash
python tools/train.py --config configs/lstm.json
python tools/train.py --config configs/transformer.json
```

Use `--allow-missing` if only some datasets are downloaded. Checkpoint
selection uses validation FDE at 100 ms by default. Config values are defaults;
explicit CLI options override them.

## Evaluate trained model

```bash
python tools/evaluate.py --config configs/eval_lstm.json
python tools/evaluate.py --config configs/eval_transformer.json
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

- No delay input: add `--no-delay` to `tools/train.py`; the delay encoding is zeroed.
- History length: `--history 4/8/16`; use a fixed common anchor set if comparing
  history lengths (the anchor builder otherwise depends on history length).
- Motion-only conv baseline: `--model conv` (approximation of PVT++ motion branch).

## Main files

```text
configs/                # JSON experiment and evaluation configs
core/                   # classical methods and evaluation metrics
data/                   # dataset, splits, windows, features, loaders
models/                 # LSTM / Transformer / motion-conv predictors
tools/                  # CLI entry points (train, evaluate, preprocess, plot)
scripts/                # setup and full-run shell scripts
tests/                  # unit tests
```
