# Delay-Aware Visual Tracking

ELEC4542 project: estimate the present bounding box from observations that are
late by a software-injected delay. Nothing in this repository measures camera,
bus, or detector latency. Every delay is drawn in code.

## Visual results

Qualitative results on DTB70 **test** sequence `Surfing03` (104 frames, 30 FPS)
comparing all 9 methods: `no_comp`, `linear`, `polynomial`, `cv_kalman`,
`ca_kalman`, `imm`, `lstm`, `transformer`, `pvt`. Every panel shows the same
frame, target track, and injected delay; green = Ground Truth, blue = delayed
box (last observation), red = delay-compensated prediction, yellow = history.
Method names are shown both as a badge on each panel and in the label strip
below it.

Animated 200 ms preview (GIF, 26 sampled frames):

![Surfing03 200 ms comparison preview](docs/visualizations/comparison_Surfing03_200ms_preview.gif)

Static comparison frames (full resolution PNG):

100 ms:

![Surfing03 100 ms comparison](docs/visualizations/comparison_Surfing03_100ms.png)

200 ms:

![Surfing03 200 ms comparison](docs/visualizations/comparison_Surfing03_200ms.png)

Full-resolution MP4 videos for individual methods and the 3x3 comparison are
generated locally under
`outputs/visualizations/DTB70/{Surfing03,Motor1,Zebra}/{100ms,200ms}/` and are
git-ignored (not stored in the repository). For example:

```text
outputs/visualizations/DTB70/Surfing03/200ms/comparison_200ms.mp4
outputs/visualizations/DTB70/Surfing03/200ms/transformer_200ms.mp4
outputs/visualizations/DTB70/Surfing03/200ms/lstm_200ms.mp4
outputs/visualizations/DTB70/Surfing03/100ms/comparison_100ms.mp4
outputs/visualizations/DTB70/Motor1/200ms/comparison_200ms.mp4
outputs/visualizations/DTB70/Zebra/200ms/comparison_200ms.mp4
```

All predictions in these visualizations were verified against the evaluation
pipeline (max feature/prediction diff = 0; FDE matches `eval_test.csv`).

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

When files are not given, `hparam_search.json` and `kalman_q.json` are
auto-discovered under `results/` or `results/visualizations/*/*/`, and figures
are written next to them. Generated files:

- `training_curves_<model>.png`: final `runs/<model>/history.json` (plot when
  present);
- `search_curves_<model>.png`: all available search-trial epoch curves with
  the winning trial highlighted;
- `hparam_search.png`: hyperparameter trial comparison and winner;
- `kalman_q_selection.png`: Kalman `q` validation curves and IMM heatmap.

Search curves cover the 15 epochs per trial (`SEARCH_EPOCHS`); final training
uses up to 100 epochs with cosine LR decay and early stopping (patience 20).

Current snapshot figures (generated from the saved logs, which still come from
the earlier 5-epoch search budget; `runs/<model>/` final histories are not
present locally, so search-trial curves are plotted and
`training_curves_<model>.png` will appear after `scripts/run_protocol.sh`
retrains):

![Hyperparameter search](results/visualizations/DTB70/test/hparam_search.png)

![Kalman q selection](results/visualizations/DTB70/test/kalman_q_selection.png)

![LSTM search curves](results/visualizations/DTB70/test/search_curves_lstm.png)

![Transformer search curves](results/visualizations/DTB70/test/search_curves_transformer.png)

Note: the current `kalman_q.json` was produced by the earlier tuning pass
(selection by validation ADE, so the figure labels it as legacy); a fresh
`tools/tune_kalman.py` run selects by validation FDE and the figure switches
to `val_fde` automatically.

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
Smooth L1. The optimizer is AdamW with a cosine learning-rate decay over the
run. LSTM, Transformer, and PVT++P_M use the same budgets: hyperparameter
search trains each trial for `SEARCH_EPOCHS = 15` epochs (equal budget, no
early stopping), and final training runs up to `FINAL_EPOCHS = 100` epochs
with early stopping patience `EARLY_STOP_PATIENCE = 20` (the best validation
checkpoint seen so far is kept). Checkpoints and hyperparameters are chosen
only by mean validation FDE.

## Models

Classical, closed form after `q` is chosen on validation FDE:

1. No compensation: repeat the last center and the last width/height
2. Linear extrapolation: constant-velocity centers and constant-velocity `log w`, `log h`
3. CV Kalman, analytical discrete white-noise `Q(q)` on centers; CV filter on `log w`, `log h`
4. CA Kalman, analytical discrete white-noise `Q(q)` on centers; CA filter on `log w`, `log h`
5. IMM with a CV mode and a CA mode; both `q` values are tuned on validation; IMM on `log w`, `log h`
6. Quadratic polynomial in time on centers and on `log w`, `log h`

For size channels, pixel-tuned Kalman `q`/`r` are not directly comparable to
log-size units, so `log w` / `log h` filters use fixed scale-matched constants
`KALMAN_SIZE_Q = 1.0` and `KALMAN_SIZE_R = 0.01` (in `data/protocol.py`).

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

Stage 5 details: `run_protocol.sh` reads `results/hparam_search.json`, takes
each model's `winner` (`lr`, `weight_decay`, `dropout`), trains for up to
`FINAL_EPOCHS = 100` epochs with cosine LR decay and early stopping (patience
`EARLY_STOP_PATIENCE = 20`) with seed 0 into `runs/<model>/`, then copies
`runs/<model>/best.pt` to `checkpoints/<model>.pt`. The model loop covers
`lstm`, `transformer`, and `pvt`.

Stage 8 details: `evaluate.py` writes one row per
`(method, dataset, delay_ms)` with columns:

```text
method,dataset,delay_ms,n,ade,ade_std,fde,fde_std,norm_fde,
success_0.5diag,iou,width_mae,height_mae,box_l1
```

`per_sample_test.npz` stores `delay_ms` `[D]`, `methods` `[M]`,
`dataset/sequence/track_id/anchor_frame` `[N]`, and `ade/fde/iou/box_l1`
arrays `[D, M, N]`.

Stage 3 details: `tune_kalman.py` selects `q` by minimum mean validation FDE
and also records validation ADE per trial.

Stage 9 details: the crossover test uses paired block bootstrap over tracks
(1000 resamples, 95% interval); the primary comparison metric is FDE, while
the analysis also reports ADE curves. A delay counts as crossover when learned
error is lower than Kalman error and the interval stays below zero at that
delay and every larger delay on the grid. On DanceTrack test tracklets the script also
estimates normal acceleration `a` and the delay `τ` where the
validation-chosen learned model crosses below CV-Kalman. `τ ∝ 2/a` gives a
log-log slope of -1; `(1/2) a τ²` gives -1/2.

### `--allow-missing` and dataset coverage

`run_protocol.sh` passes `--allow-missing` to stages 2–8. This means "skip a
dataset if its directory is absent", **not** "ignore extra datasets". To
confirm that all three datasets actually participated, inspect the
preprocessing summary:

```bash
python - <<'PY'
import json
p = json.load(open("data/processed/preprocess_summary.json"))
print("datasets:", list(p["datasets"]))
for name, payload in p["datasets"].items():
    print(name, {s: v["totals"]["sequences"] for s, v in payload["splits"].items()})
PY
```

Expected sequence counts are DanceTrack `40 / 10 / 15`, MOT17 `5 / 1 / 1`,
and DTB70 `50 / 10 / 10`. To require complete data instead of skipping
missing datasets, omit `--allow-missing` (strict mode raises an error on any
missing or mis-sized dataset).

## Tracking-style demo video

The final qualitative demo uses **DTB70 test split** sequences, while training
and quantitative evaluation still use all three datasets (DanceTrack, MOT17,
DTB70): train splits for training, val splits for hyper-parameter/Kalman-`q`
selection and checkpoint choice, and test splits for final report tables. The
DTB70 test split is never used for tuning or model selection; videos are only
an illustration, not a replacement for the full test-split metrics.

### DTB70 test-split check

`data/raw/DTB70` contains 10 test-split sequences, each with images under
`<seq>/img/` and annotations in `<seq>/groundtruth_rect.txt`:

| Sequence | GT frames | Images | Missing | FPS |
| --- | ---: | ---: | ---: | ---: |
| Car2 | 74 | 74 | 0 | 30 |
| Car5 | 84 | 84 | 0 | 30 |
| Motor1 | 78 | 78 | 0 | 30 |
| MountainBike5 | 107 | 107 | 0 | 30 |
| RcCar8 | 211 | 211 | 0 | 30 |
| SUP2 | 133 | 133 | 0 | 30 |
| Soccer1 | 613 | 613 | 0 | 30 |
| SpeedCar2 | 308 | 308 | 0 | 30 |
| Surfing03 | 117 | 117 | 0 | 30 |
| Zebra | 177 | 177 | 0 | 30 |

All image files are named `00001.jpg ...`, matching GT lines 1..N (0 missing
images, frame indexes aligned).

### Renderer

`tools/visualize_tracking.py` renders a demo on one raw sequence. It uses the
dataset's GT track IDs and boxes as the observation stream of a hypothetical
tracker — it does **not** run a detector or an ID-association tracker. The
default `--split` is `test` (override with `--split train/val/any` only for
debugging) and the default `--layout` is `side-by-side`:

- **Left panel**: original frame + GT target box + last observed box + history trail.
- **Right panel**: original frame + GT target box + delay-compensated prediction(s).
- **Bottom strip**: per-frame center-error curve (px) for each method.

Colors:

- green: target GT box at the delayed time (`anchor + delay`);
- blue: last observed box at the anchor frame (`t - delay`);
- red / other colors: predicted box after delay compensation (one per method);
- yellow: history centers used as model input.

The overlay shows dataset, sequence, track ID, delay, anchor/display frame,
method name and endpoint center error (px). `--layout overlay` draws the
single-panel view without the error curve.

A sequence directory must contain images (for example DTB70 `<seq>/img/`, or
DanceTrack `dancetrack0001/img1/`). `DanceTrack` annotations in this repo do
not include videos; download the sequence images before rendering them.

```bash
# Recommended: DTB70 test sequence, 100 ms and 200 ms, side-by-side comparison
python tools/visualize_tracking.py \
  --root data/raw --dataset DTB70 --split test --sequence Surfing03 \
  --delay-ms 100 --kalman-config results/kalman_q.json \
  --method checkpoints/transformer.pt \
  --method checkpoints/lstm.pt \
  --method cv_kalman \
  --method no_comp \
  --out results/visualizations/DTB70/test/Surfing03/comparison_100ms.gif

python tools/visualize_tracking.py \
  --root data/raw --dataset DTB70 --split test --sequence Surfing03 \
  --delay-ms 200 --kalman-config results/kalman_q.json \
  --method checkpoints/transformer.pt \
  --method checkpoints/lstm.pt \
  --method cv_kalman \
  --method no_comp \
  --out results/visualizations/DTB70/test/Surfing03/comparison_200ms.gif

# Single-model view is also possible
python tools/visualize_tracking.py \
  --root data/raw --dataset DTB70 --split test --sequence Zebra \
  --delay-ms 100 --method checkpoints/transformer.pt \
  --out results/visualizations/DTB70/test/Zebra/transformer_100ms.gif
```

Local demo files generated from DTB70 test sequences (GIF because `ffmpeg` is
not installed here; `.mp4` is produced when `ffmpeg` is available):

```text
results/visualizations/DTB70/test/Surfing03/comparison_100ms.gif
results/visualizations/DTB70/test/Surfing03/comparison_200ms.gif
results/visualizations/DTB70/test/Zebra/comparison_100ms.gif
results/visualizations/DTB70/test/Zebra/comparison_200ms.gif
results/visualizations/DTB70/test/Soccer1/comparison_100ms.gif
results/visualizations/DTB70/test/Soccer1/comparison_200ms.gif
```

`results/visualizations/` is git-ignored so large GIF/MP4 files are not
committed.

Useful options: `--history 8`, `--start-frame/--end-frame`, `--max-frames`,
`--resize-width`, `--fps`, `--frames-dir`, `--track-id`, `--layout`,
`--split`, and `--kalman-config results/kalman_q.json` for tuned baseline `q`
values. With `--use-images`, visual models such as `checkpoints/pvt.pt`
receive history crops when the sequence images are present. Output format
follows the `--out` suffix (`.gif` uses Pillow; `.mp4` requires `ffmpeg`).

### Quantitative metrics for the DTB70 test split

Videos show only a qualitative slice. Always report the full test-split
numbers from stage 8 of `scripts/run_protocol.sh`, which includes DTB70 test
(10 sequences) alongside DanceTrack and MOT17 test:

```bash
python tools/evaluate.py --root data/raw --split test --allow-missing \
  --kalman-config results/kalman_q.json \
  --checkpoint checkpoints/lstm.pt checkpoints/transformer.pt checkpoints/pvt.pt \
  --out results/eval_test.csv --per-sample results/per_sample_test.npz

# Show the DTB70 test rows (FDE / IoU / Box L1 by method and delay)
python - <<'PY'
import csv
with open("results/eval_test.csv", newline="") as f:
    rows = [r for r in csv.DictReader(f) if r["dataset"] == "DTB70"]
for r in sorted(rows, key=lambda r: (float(r["delay_ms"]), r["method"])):
    print(f'{float(r["delay_ms"]):5.0f} ms  {r["method"]:14s} FDE={float(r["fde"]):7.2f}  IoU={float(r["iou"]):.3f}  BoxL1={float(r["box_l1"]):7.2f}')
PY
```

Note the DTB70 domain difference (aerial, single-target sequences) vs
DanceTrack/MOT17 pedestrians: DTB70 videos illustrate delay compensation on
aerial scenes, while generalisation claims should rely on the full 3-dataset
test metrics, not a single clip.

## All-method prediction videos (`tools/visualize_predictions.py`)

`tools/visualize_predictions.py` generates one video per method plus a combined
comparison video for all nine methods:

- baselines: `no_comp`, `linear`, `polynomial`, `cv_kalman`, `ca_kalman`, `imm`
- learned models: `lstm`, `transformer`, `pvt`

The visualization reuses the existing evaluation pipeline instead of
reimplementing prediction formulas:

- `data.datasets.SequenceWindowDataset` builds the same history windows,
  normalized motion, time intervals, delay encoding and interpolated target
  box as training/evaluation.
- `tools.visualize_tracking.predict_methods` calls the same
  `core.baselines.baseline_forecasts` / `models.target_boxes_from_motion` /
  `tools.train.forward_model` paths as `tools/evaluate.py`.
- `kalman_q.json` is auto-discovered (first `results/kalman_q.json`, then
  `results/visualizations/{dataset}/{split}/kalman_q.json`, then the DTB70 test
  copy) so baseline `q` values match the evaluation results.
- checkpoints are loaded from `checkpoints/{method}.pt` (falling back to
  `runs/{method}/best.pt`), placed in `eval()` mode and run under
  `torch.no_grad()`.

### Render and verification

For each frame the video shows:

- **green**: Ground Truth bounding box at the delayed time (`anchor + delay`);
- **blue**: delayed observation box (last observed box at the anchor frame);
- **red**: predicted box after delay compensation (same red across all methods);
- **yellow**: history centers used as model input;
- text: dataset, sequence, split, track ID, delay, anchor/display frame,
  timestamp, method name and endpoint center error.

The individual videos preserve the original image resolution and native FPS by
default (`--resize-width 0`, `--fps 0`). The combined comparison video is a
3x3 mosaic (one panel per method) with a shared header/legend; each panel is
scaled to `--comparison-panel-width` (default 480) and can be set to 0 to keep
the original resolution. Every comparison panel carries a high-contrast method
badge (name + center error) in its top-left corner, in addition to the label
strip below the panel, so all 9 methods — including `lstm`, `transformer`, and
`pvt` in the last row — remain clearly labelled.

Every run verifies before rendering (`--verify` is on by default; disable with
`--no-verify`):

1. visualization features match `SequenceWindowDataset` / evaluation features;
2. visualizer predictions match the evaluation-style prediction path
   (`max prediction diff = 0` on the tested DTB70 sample);
3. changing future GT fields (`target_box`, `trajectory_boxes`,
   `target_motion`) does not change model inputs (no future-GT leakage).

The prediction loop only receives history boxes up to the anchor frame; future
GT boxes are used only for drawing GT and computing error/IoU/Box L1.

### Data availability

Current local data:

- **DTB70**: all 10 test sequences have images under `<seq>/img/` and matching
  `groundtruth_rect.txt` (0 missing frames).
- **DanceTrack** and **MOT17**: current `data/raw` contains annotations only
  (no `img/` / `img1/` frames). The script stops with a clear message telling
  which image directory is missing; download the frames before rendering these
  datasets. It never fabricates frames or annotations.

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

Example generated for DTB70 test (`Surfing03`, 200 ms, all 9 methods, 104
frames, original 1280x720 at 30 FPS):

```text
outputs/visualizations/DTB70/Surfing03/200ms/
├── no_comp_200ms.mp4
├── linear_200ms.mp4
├── polynomial_200ms.mp4
├── cv_kalman_200ms.mp4
├── ca_kalman_200ms.mp4
├── imm_200ms.mp4
├── lstm_200ms.mp4
├── transformer_200ms.mp4
├── pvt_200ms.mp4
├── comparison_200ms.mp4
└── predictions_200ms.csv
```

MP4 encoding uses system `ffmpeg` or the `imageio-ffmpeg` pip package
(`pip install imageio-ffmpeg`); without either, `--format auto` writes GIF and
`--format mp4` reports an error.

Useful options: `--delay 33|66|100|133|166|200`, `--history 8`, `--split test`,
`--track-id`, `--start-frame/--end-frame`, `--max-frames`,
`--resize-width`, `--comparison-panel-width`, `--fps`, `--format mp4|gif`,
`--no-csv`, `--skip-individual`, `--skip-comparison`, and
`--checkpoint-dir`. This is a qualitative demonstration using GT track IDs and
motion-only checkpoints; it is not an end-to-end detector/tracker.

Validation result for DTB70 test 200 ms (224 evaluation samples, all 9
methods): visualizer FDE matched `results/visualizations/DTB70/test/eval_test.csv`
to within `1e-4` px for every method.

## This run

> **Note:** the numbers in this section were produced under the earlier
> protocol that forced DanceTrack to 30 FPS, before endpoint box metrics
> (IoU, Box L1, width/height MAE) were added, and while baseline size
> extrapolation was not modelled. The pipeline now uses each dataset's
> native frame rate (DanceTrack is 20 FPS from its `seqinfo.ini`) and predicts
> full boxes for every method, so these numbers are historical and must be
> regenerated with `./scripts/run_protocol.sh` before comparing.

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
