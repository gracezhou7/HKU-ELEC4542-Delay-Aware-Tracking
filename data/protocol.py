"""Shared protocol constants for the delay-tracking experiments.

Every delay in this project is sampled in software and injected into the
dataloader. These values are not measurements of camera, network, or detector
latency.

Every dataset uses its native frame rate as the delay clock, so a delay in
milliseconds always maps to the same elapsed time:
  - DanceTrack and MOT17 read frameRate from each sequence's seqinfo.ini
    (DanceTrack is 20 FPS; MOT17 mixes 14, 25, and 30 FPS).
  - DTB70 has no per-sequence seqinfo.ini and is natively 30 FPS.
"""

HISTORY = 8
STRIDE = 8
DELAY_MIN_MS = 33.0
DELAY_MAX_MS = 200.0
# Identical grid for validation tuning, test evaluation, and the ADE curves.
EVAL_DELAYS_MS = (33.0, 66.0, 100.0, 133.0, 166.0, 200.0)
# DTB70 ships no per-sequence metadata; its native rate is 30 FPS.
DTB_FPS = 30.0
TRAJ_STEPS = 8
SPLIT_SEED = 4542
FOURIER_FREQUENCIES = 8
# Measurement variance in pixels^2. Process-noise scale q is what gets tuned.
KALMAN_R = 1.0
# Size channels are filtered in log-size units, so pixel-tuned q/r cannot be
# reused directly. Fixed scale-matched constants are used for log w and log h.
KALMAN_SIZE_Q = 1.0
KALMAN_SIZE_R = 0.01
FINAL_EPOCHS = 100
# Early stopping for final training: stop after this many epochs without a
# validation-FDE improvement. The best checkpoint seen so far is kept.
EARLY_STOP_PATIENCE = 20
# Same trial list and the same epoch count for every learned model.
SEARCH_EPOCHS = 15
SEARCH_CONFIGS = (
    {"lr": 1e-3, "weight_decay": 1e-4, "dropout": 0.1},
    {"lr": 1e-3, "weight_decay": 1e-5, "dropout": 0.0},
    {"lr": 1e-3, "weight_decay": 1e-3, "dropout": 0.2},
    {"lr": 3e-4, "weight_decay": 1e-4, "dropout": 0.0},
    {"lr": 3e-4, "weight_decay": 0.0, "dropout": 0.1},
    {"lr": 3e-4, "weight_decay": 1e-3, "dropout": 0.2},
    {"lr": 1e-4, "weight_decay": 1e-4, "dropout": 0.1},
    {"lr": 3e-3, "weight_decay": 1e-5, "dropout": 0.0},
    {"lr": 3e-3, "weight_decay": 1e-4, "dropout": 0.2},
)


def trajectory_fractions(steps: int = TRAJ_STEPS) -> tuple:
    """Fractions k/steps for k=1..steps. The last fraction is exactly 1.

    Dataset targets and baseline forecasts both use this grid, so ADE compares
    positions at the same future times and FDE is the error at fraction 1.
    """
    if steps < 1:
        raise ValueError("steps must be at least 1")
    return tuple(step / float(steps) for step in range(1, steps + 1))
