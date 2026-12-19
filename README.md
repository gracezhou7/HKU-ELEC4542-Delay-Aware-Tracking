# Delay-Aware Visual Tracking

ELEC4542 project: estimate the present bounding box from observations that are
late by a software-injected delay. Nothing in this repository measures camera,
bus, or detector latency. Every delay is drawn in code.

## Splits and clocks

| Dataset | Train / val / test | Clock |
| --- | --- | --- |
| DanceTrack | official 40 train; official 25 val → 10 val + 15 test | native `seqinfo.ini` frameRate (20 FPS) |
| MOT17 | 7 public train sequences → 5 / 1 / 1, FRCNN only | native `seqinfo.ini` frameRate (14, 25, or 30) |
| DTB70 | 70 sequences → 50 / 10 / 10 | native 30 FPS (no per-sequence metadata) |

The split shuffle seed is `4542`. Delays are defined in milliseconds and are
converted to frame offsets using each sequence's **native** frame rate, so the
same nominal delay corresponds to the same real elapsed time across datasets:

- **DanceTrack** uses the `frameRate=20` stored in each sequence's `seqinfo.ini`.
- **MOT17** uses each sequence's own `seqinfo.ini` frameRate, including
  MOT17-05 at 14 FPS.
- **DTB70** ships no per-sequence `seqinfo.ini` and is evaluated at its native
  30 FPS.

A frame offset is `delay_ms * native_fps / 1000`; anchor windows are built over
`ceil(max_delay_ms * native_fps / 1000)` future frames.

Invalid boxes are dropped: non-positive size, confidence or visibility of 0,
non-pedestrian MOT classes, and boxes that lie completely outside the frame.

## What is predicted

Each sample is a contiguous history of `k=8` boxes, taken with stride 8.
The anchor is the last observed frame. The target is the ground-truth box at
`anchor + Δ`, with `Δ` in milliseconds. Training draws one `Δ` per episode
with `random.uniform(33, 200)`. Validation and test use the same grid for
every method:

`33, 66, 100, 133, 166, 200` ms.

Anchors are built from the 200 ms horizon, then reused at every shorter delay,
so the competing methods see the same episodes and the same observation windows.

The network input token is `[m_i; Δf_i; e(Δ)]`:

- `m_i` is the center step normalized by the previous box width and height
- `Δf_i` is the time step in seconds
- `e(Δ)` is a 16-D Fourier encoding of the injected delay, concatenated at every step

The training target is the 4-D relative motion from the last observed box to
the target box (normalized center offset and log width/height). The loss is
Smooth L1. The optimizer is AdamW. LSTM, Transformer, and PVT++P_M train for
the same number of epochs. Checkpoints and hyperparameters are chosen only by
mean validation FDE.

## Models

Classical, closed form after `q` is chosen on the validation ADE:

1. No compensation: repeat the last center
2. Linear extrapolation
3. CV Kalman, analytical discrete white-noise `Q(q)`
4. CA Kalman, analytical discrete white-noise `Q(q)`
5. IMM with a CV mode and a CA mode; both `q` values are tuned on validation
6. Quadratic polynomial in time

Learned, same training protocol:

1. Delay-aware LSTM: 2 layers, hidden size 128, delay code on every step
2. Delay-aware Transformer: 6 encoder layers, `d=128`, 4 heads, full-window attention
3. PVT++P_M: 1D conv over the motion tokens, plus a 3D conv on target crops when frame files are present. Without images the visual branch is not applied.

The learned models emit one box at the target time. ADE walks a constant-rate
path from the last observation to that box. Kalman ADE uses the filter's own
dynamics, so a CA or IMM path can bend. FDE is the error at the final time
for every method. Both are Euclidean center errors in pixels.

## Layout

```text
configs/                # JSON defaults for train and evaluate
core/                   # Kalman-family baselines and metrics
data/                   # splits, windows, features, loaders
models/                 # LSTM, Transformer, PVT++P_M
tools/                  # train, evaluate, tune, analysis, plot
scripts/                # setup and the full protocol runner
tests/
results/                # CSVs, figures, bootstrap summary
checkpoints/            # validation-selected weights
data/raw/DanceTrack/dancetrack/{train,val}/<seq>/{gt/gt.txt,seqinfo.ini}
data/raw/MOT17Labels/train/MOT17-xx-FRCNN/{gt/gt.txt,seqinfo.ini}
data/raw/DTB70/<seq>/groundtruth_rect.txt
```

Images are optional for every model except the PVT visual branch. DanceTrack
annotations without the videos:

```bash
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
目前是把所有数据集都放在repo里了，便于实验时保持本地和AudoDL训练时的数据统一，也方便写代码，测试完成后会将两个数据集从repo里移除，减小repo的大小。

## Run

```bash
./scripts/setup.sh
source .venv/bin/activate
./scripts/run_protocol.sh
```

`run_protocol.sh` tunes Kalman `q`, runs the shared hyperparameter budget
(learning rate, weight decay, dropout; 9 configs, 5 epochs, same list for
LSTM, Transformer, and PVT++P_M), retrains each winner for 30 epochs, evaluates
validation and test, and writes:

- `results/kalman_q.json` — validation-chosen process-noise scales
- `results/hparam_search.json` — every trial's validation FDE
- `results/eval_val.csv`, `results/eval_test.csv` — ADE and FDE
- `results/per_sample_test.npz` — paired per-window errors
- `results/analysis.json` — crossover delays and the acceleration fit
- `results/ade_vs_delay_*.png`, `results/acceleration_tau_DanceTrack.png`

The crossover test is a paired block bootstrap over tracks (1000 resamples,
95% interval). A delay counts as the crossover when the learned ADE is lower
than the Kalman ADE and the interval stays below zero at that delay and every
larger delay on the grid.

On DanceTrack test tracklets the script also estimates normal acceleration `a`
and the delay `τ` where the validation-chosen learned model crosses below
CV-Kalman. `τ ∝ 2/a` is a log-log slope of -1. The constant-velocity lag
`(1/2) a τ²` instead predicts a slope of -1/2. The report gives the fitted
slope, its bootstrap interval, and whether either predicted value sits inside
that interval.

## This run

> **Note:** the numbers in this section were produced under the earlier
> protocol that forced DanceTrack to 30 FPS. The pipeline now uses each
> dataset's native frame rate (DanceTrack is 20 FPS from its `seqinfo.ini`),
> so these numbers are historical and must be regenerated with
> `./scripts/run_protocol.sh` before comparing against the new clock.

The numbers below are DanceTrack plus MOT17. DTB70 is in `data/raw` now, but
this training pass did not include it. Seed `4542` put MOT17-05 (14 FPS) in
validation and MOT17-13 (25 FPS) in test. The MOT17 test comparison is that
one sequence.

Validation chose, by sample-weighted FDE averaged over the six delays:

| Model | Learning rate | Weight decay | Dropout | Best epoch | Val FDE (px) |
| --- | --- | --- | --- | --- | --- |
| LSTM | 3e-3 | 1e-5 | 0 | 27 | 14.52 |
| PVT++P_M | 3e-3 | 1e-4 | 0.2 | 26 | 14.61 |
| Transformer | 3e-4 | 1e-4 | 0 | 26 | 14.73 |

Kalman measurement variance `r = 1` px². Validation ADE selected
`q_cv = 1e4`, `q_ca = 1e6`, and IMM `q_cv = q_ca = 4.64e4`.
No image files were used for PVT++P_M, so that checkpoint is the 1D motion
branch only. The 3D visual branch is in the module and covered by a unit test.

Test ADE in pixels. DanceTrack has 16,984 windows (167 tracks). MOT17-13 has
1,306 windows (102 tracks). The same windows and the same injected delay are
used for every method.

| Method | DT 33 | DT 100 | DT 200 | M17 33 | M17 100 | M17 200 |
| --- | --- | --- | --- | --- | --- | --- |
| No compensation | 3.26 | 8.93 | 16.07 | 3.43 | 10.12 | 20.04 |
| Linear | 3.16 | 9.25 | 19.03 | 1.09 | 3.00 | 5.90 |
| Polynomial | 5.26 | 13.43 | 29.69 | 1.46 | 3.29 | 6.82 |
| CV Kalman | 4.00 | 9.17 | 17.35 | 1.08 | 2.39 | 4.49 |
| CA Kalman | 5.79 | 13.01 | 27.94 | 1.28 | 3.02 | 6.68 |
| IMM | 3.26 | 8.88 | 18.11 | 1.12 | 2.65 | 5.14 |
| PVT++P_M | 3.00 | 7.93 | 14.19 | 2.36 | 3.10 | 8.30 |
| LSTM | 2.98 | 7.51 | 13.83 | 2.58 | 3.41 | 5.87 |
| Transformer | 2.93 | 7.78 | 13.85 | 3.62 | 4.77 | 6.19 |

On DanceTrack, LSTM, Transformer, and PVT++P_M are already ahead of CV Kalman,
CA Kalman, and IMM at 33 ms, and the paired track bootstrap keeps that gap at
every larger delay. The critical delay on this grid is therefore 33 ms.
The gap grows with delay. At 200 ms, LSTM ADE is 13.83 px against 17.35 px
for CV Kalman and 18.11 px for IMM.

On MOT17-13 the ordering reverses. CV Kalman has the lowest ADE at every
delay (1.08 px at 33 ms, 4.49 px at 200 ms). No learned model is significantly
better than CV Kalman or IMM anywhere on the grid. LSTM beats CA Kalman at
200 ms only. Pedestrian motion in this sequence is close enough to constant
velocity that the tuned CV filter is the better predictor.

The DanceTrack acceleration check does not support `τ ∝ 2/a`. Of 574 test
tracklets, 378 already favor LSTM over CV Kalman at 33 ms, so their crossover
is left of the grid, and 91 never cross by 200 ms. On the 105 tracklets with
an interior crossing, the log-log slope of `τ` against `a` is -0.12 with a
95% bootstrap interval [-0.27, 0.03] and R² 0.016. That interval contains
neither -1 nor -1/2. CV error does rise with normal acceleration: within each
fixed delay, the correlation of CV ADE with `a` is about 0.80.
