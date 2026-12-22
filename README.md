# Delay-Aware Visual Tracking

This repository is our group project for HKU ELEC4542. We investigat how different motion-prediction approaches compensate for delayed visual tracking. Given a history of bounding boxes and a software-injected delay, we aim to estimate the target's present bounding box. We compare classical model-based methods, including extrapolation and Kalman filtering, with learning-based approaches such as LSTM, Transformer, and PVT++PM's motion branch, evaluating their performance across DanceTrack, MOT17, and DTB70 datasets.

All delays in this project are simulated in software. The repository does not measure or model actual camera, transmission, detector, or hardware latency. Our experiments therefore focus on controlled delay-aware motion prediction rather than end-to-end visual tracking.

## Visual results

Qualitative results on DTB70 **test** sequence `Surfing03` (104 frames, 30 FPS)
comparing all 9 methods: `no_comp`, `linear`, `polynomial`, `cv_kalman`,
`ca_kalman`, `imm`, `lstm`, `transformer`, `pvt`. Every panel shows the same
frame, target track.

Animated 200 ms preview (26 sampled frames):

![Surfing03 200 ms comparison preview](docs/visualizations/comparison_Surfing03_200ms_preview.gif)

Static comparison frames:

100 ms:

![Surfing03 100 ms comparison](docs/visualizations/comparison_Surfing03_100ms.png)

200 ms:

![Surfing03 200 ms comparison](docs/visualizations/comparison_Surfing03_200ms.png)

Full-resolution MP4 videos for individual methods and the 3x3 comparison are
generated locally under
`outputs/visualizations/DTB70

## Training and tuning figures

`tools/plot_training.py` draws figures from the training/tuning JSON logs:

- `runs/**/history.json` -> per-epoch `train_loss`, `val_fde`, `val_ade`;
- `hparam_search.json` -> per-model trial `best_val_fde` bars + winner
  (`lr`, `weight_decay`, `dropout`);
- `kalman_q.json` -> CV/CA validation metric vs `q` and IMM `q_cv x q_ca`
  heatmap with the selected point marked.

```bash
python tools/plot_training.py
# or explicitly:
python tools/plot_training.py \
  --runs-dir runs \
  --hparam-file results/hparam_search.json \
  --kalman-file results/kalman_q.json \
  --out-dir results
```

Generated files:

- `training_curves_<model>.png`: final `runs/<model>/history.json` (plot when
  present);
- `search_curves_<model>.png`: all available search-trial epoch curves with
  the winning trial highlighted;
- `hparam_search.png`: hyperparameter trial comparison and winner;
- `kalman_q_selection.png`: Kalman `q` validation curves and IMM heatmap.

![Hyperparameter search](results/hparam_search.png)

![Kalman q selection](results/kalman_q_selection.png)

![LSTM training curves](results/training_curves_lstm.png)

![Transformer training curves](results/training_curves_transformer.png)

![PVT++P_M training curves](results/training_curves_pvt.png)

![LSTM search curves](results/search_curves_lstm.png)

![Transformer search curves](results/search_curves_transformer.png)

![PVT++P_M search curves](results/search_curves_pvt.png)

## Splits and clocks

| Dataset | Train / val / test | Clock |
| --- | --- | --- |
| DanceTrack | official 40 train; official 25 val → 10 val + 15 test | native `seqinfo.ini` frameRate (20 FPS) |
| MOT17 | 7 public train sequences → 5 / 1 / 1, FRCNN only | native `seqinfo.ini` frameRate (14, 25, or 30) |
| DTB70 | 70 sequences → 50 / 10 / 10 | native 30 FPS (no per-sequence metadata) |

The split shuffle seed is `4542`. Delays are defined in milliseconds and are
converted to frame offsets using each sequence's **native** frame rate, so the
same nominal delay corresponds to the same real elapsed time across datasets.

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
Smooth L1. The optimizer is AdamW with a cosine learning-rate decay over the
run. LSTM, Transformer, and PVT++P_M use the same budgets: hyperparameter
search trains each trial for `SEARCH_EPOCHS = 15` epochs (equal budget, no
early stopping), and final training runs up to `FINAL_EPOCHS = 100` epochs
with early stopping patience `EARLY_STOP_PATIENCE = 20`. Checkpoints and hyperparameters are chosen
only by mean validation FDE.

## Models

Classical, closed form after `q` is chosen on validation FDE:

1. No compensation: repeat the last center and the last width/height
2. Linear extrapolation: constant-velocity centers and constant-velocity `log w`, `log h`
3. CV Kalman, analytical discrete white-noise `Q(q)` on centers; CV filter on `log w`, `log h`
4. CA Kalman, analytical discrete white-noise `Q(q)` on centers; CA filter on `log w`, `log h`
5. IMM with a CV mode and a CA mode; both `q` values are tuned on validation; IMM on `log w`, `log h`
6. Quadratic polynomial in time on centers and on `log w`, `log h`

Learned, same training protocol:

1. Delay-aware LSTM: 2 layers, hidden size 128, delay code on every step
2. Delay-aware Transformer: 6 encoder layers, `d=128`, 4 heads, full-window attention
3. PVT++P_M: 1D conv over the motion tokens, plus a 3D conv on target crops when frame files are present. Without images the visual branch is not applied.

## Model output and evaluation protocol

The learned models emit **one 4-D relative motion vector at the target time**
(normalized center offset `dx, dy` and log size change `log w/w0, log h/h0`).
Reconstructing the endpoint box gives a complete predicted bounding box
`(x, y, w, h)`. They do not predict eight independent future boxes.

Both the ground truth and each method are evaluated on a fixed future grid of
`TRAJ_STEPS = 8` points at fractions `k/8` of the injected delay
(`anchor + Δ·k/8`, `k = 1..8`):

- ground-truth trajectory: GT box interpolated at those eight fractions;
- learned models: the predicted endpoint is expanded into a constant-rate
  center path from the last observed center to the predicted center;
- classical baselines: their own forecast dynamics produce the eight points
  (for example, Kalman paths can bend).

ADE is the mean Euclidean center error over those eight points; FDE is the
center error at the final point (`k = 8`). Thus for learned models ADE is a
trajectory-shaped proxy derived from one endpoint prediction, not evidence of
eight separate multi-step predictions.

### Primary metrics

- **FDE** — endpoint center Euclidean error in pixels.
- **Box IoU** — IoU between the predicted endpoint box and the GT target box.
- **Box L1** — mean absolute coordinate error `|Δx|, |Δy|, |Δw|, |Δh|` in pixels.

### Secondary / diagnostic metrics

- **ADE** — mean center error over the 8-point future grid (endpoint-expanded
  path for learned models).
- **Normalized FDE** — FDE divided by the GT target box diagonal.
- **Success Rate** — fraction with center error ≤ `0.5 ×` GT box diagonal.
- **Width MAE / Height MAE** — absolute width and height errors in pixels.

All methods now predict full endpoint boxes: learned models use their predicted
`log w` / `log h`, and classical baselines extrapolate `log w` / `log h` with
the same family (linear, polynomial, CV/CA/IMM Kalman).

## Layout

```text
configs/                # JSON defaults for train and evaluate
core/                   # Kalman-family baselines and metrics
data/                   # splits, windows, features, loaders
models/                 # LSTM, Transformer, PVT++P_M
tools/                  # train, evaluate, tune, analysis, plot, visualize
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

## Experiment protocol

One-time environment setup:

```bash
./scripts/setup.sh
source .venv/bin/activate
```

Full protocol (runs all stages below; stops on the first failure):

```bash
./scripts/run_protocol.sh
```

### Stages, commands and outputs

Every stage can also be run separately. All commands are run from the
repository root.

| # | Stage | Command (as used by `run_protocol.sh`) | Output |
| --- | --- | --- | --- |
| 1 | Unit tests | `python -m unittest discover -s tests -q` | test exit status |
| 2 | Preprocess / validate data | `python tools/preprocess.py --root data/raw --allow-missing --output data/processed/preprocess_summary.json` | `data/processed/preprocess_summary.json` |
| 3 | Tune Kalman `q` on validation FDE | `python tools/tune_kalman.py --root data/raw --allow-missing --out results/kalman_q.json --q-min 1 --q-max 1e7 --q-count 8 --imm-count 4` | `results/kalman_q.json` |
| 4 | Tune neural hyperparameters on validation (9 configs x 15 epochs) | `python tools/tune_hparams.py --root data/raw --allow-missing --out results/hparam_search.json` | `results/hparam_search.json` (winner per model) |
| 5 | Final training with winners (up to 100 epochs, cosine LR, early stop 20, seed 0) | embedded loop: for each model in `results/hparam_search.json`, run `tools/train.py --model <model> --root data/raw --allow-missing --epochs 100 --lr <winner> --weight-decay <winner> --dropout <winner> --output-dir runs/<model> --seed 0` | `runs/<model>/best.pt`, `runs/<model>/history.json` |
| 6 | Copy final checkpoints | `cp runs/<model>/best.pt checkpoints/<model>.pt` (done by the stage-5 loop) | `checkpoints/{lstm,transformer,pvt}.pt` |
| 7 | Validation evaluation | `python tools/evaluate.py --root data/raw --split val --allow-missing --kalman-config results/kalman_q.json --checkpoint checkpoints/lstm.pt checkpoints/transformer.pt checkpoints/pvt.pt --out results/eval_val.csv` | `results/eval_val.csv` |
| 8 | Test evaluation + per-sample dump | `python tools/evaluate.py --root data/raw --split test --allow-missing --kalman-config results/kalman_q.json --checkpoint checkpoints/lstm.pt checkpoints/transformer.pt checkpoints/pvt.pt --out results/eval_test.csv --per-sample results/per_sample_test.npz` | `results/eval_test.csv`, `results/per_sample_test.npz` |
| 9 | Statistical analysis | `python tools/analysis.py --per-sample results/per_sample_test.npz --val-csv results/eval_val.csv --root data/raw --out-dir results` | `results/analysis.json`, analysis figures |
| 10 | Plot curves | `python tools/plot.py results/eval_test.csv --out-dir results` | `results/fde_vs_delay_*.png` (FDE default; use `--metric ade` for ADE) |
| 11 | Training/tuning figures | `python tools/plot_training.py --runs-dir runs --out-dir results` | `training_curves_<model>.png`, `search_curves_<model>.png`, `hparam_search.png`, `kalman_q_selection.png` |

## All-method prediction videos (`tools/visualize_predictions.py`)

`tools/visualize_predictions.py` generates one video per method plus a combined
comparison video for all nine methods.

### Commands

```bash
# All 9 methods at 200 ms on a DTB70 test sequence
python tools/visualize_predictions.py \
  --dataset DTB70 --sequence Surfing03 --delay 200 --methods all

# Only selected methods (learned models)
python tools/visualize_predictions.py \
  --dataset DTB70 --sequence Surfing03 --delay 200 \
  --methods lstm transformer pvt

# Only selected methods (baseline + model subset)
python tools/visualize_predictions.py \
  --dataset DTB70 --sequence Surfing03 --delay 200 \
  --methods transformer cv_kalman no_comp
```

Output structure:

```text
outputs/visualizations/{dataset}/{sequence}/{delay}ms/
├── <method>_<delay>ms.mp4        # one per method
├── comparison_<delay>ms.mp4      # 3x3 mosaic of all selected methods
└── predictions_<delay>ms.csv     # per-frame predictions/errors/metrics
```


## This run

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
