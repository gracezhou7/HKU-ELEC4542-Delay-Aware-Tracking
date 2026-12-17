"""Classical delay-compensation baselines operating on a DataLoader batch.

All functions take a batch dictionary from data.datasets and return predicted
center points [B, 2] in pixels at the exact target time (anchor + delay).
They use only observations up to the anchor (t - delay), so they are directly
comparable with LSTM/Transformer predictions.
"""

from __future__ import annotations

import numpy as np
import torch

from data.features import box_center as _box_center_tuple


def batch_centers(batch: dict) -> torch.Tensor:
    """History box centers [B, H, 2] and target center [B, 2]."""
    boxes = batch["history_boxes"].float()
    centers = torch.stack(
        [boxes[..., 0] + boxes[..., 2] / 2.0, boxes[..., 1] + boxes[..., 3] / 2.0],
        dim=-1,
    )
    return centers


def target_center(batch: dict) -> torch.Tensor:
    return _box_center_tensor(batch["target_box"].float())


def _box_center_tensor(boxes: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        [boxes[..., 0] + boxes[..., 2] / 2.0, boxes[..., 1] + boxes[..., 3] / 2.0],
        dim=-1,
    )


def no_compensation(batch: dict) -> torch.Tensor:
    """Return the last observed center: the naive tracking baseline."""
    return batch_centers(batch)[:, -1]


def linear_extrapolation(batch: dict) -> torch.Tensor:
    """Constant-velocity extrapolation from the last two observed centers."""
    centers = batch_centers(batch)
    fps = batch["fps"].float()
    dt = 1.0 / fps
    velocity = (centers[:, -1] - centers[:, -2]) / dt[:, None]
    target_dt = batch["delay_ms"].float() / 1000.0
    return centers[:, -1] + velocity * target_dt[:, None]


def polynomial_extrapolation(batch: dict, degree: int = 2) -> torch.Tensor:
    """Fit a polynomial to recent centers (time relative to anchor) and extrapolate."""
    centers = batch_centers(batch).detach().cpu().numpy()
    fps = batch["fps"].detach().cpu().numpy()
    delay_s = batch["delay_ms"].detach().cpu().numpy() / 1000.0
    n, h, _ = centers.shape
    t_hist = (np.arange(h, dtype=np.float32) - (h - 1))[None, :] / fps[:, None]
    pred = np.empty((n, 2), dtype=np.float32)
    for i in range(n):
        for axis in range(2):
            # A tiny ridge term makes the fit stable for short/strange tracks.
            try:
                coef = np.polyfit(t_hist[i], centers[i, :, axis], deg=degree)
                pred[i, axis] = np.polyval(coef, delay_s[i])
            except (ValueError, np.linalg.LinAlgError):
                pred[i, axis] = centers[i, -1, axis]
    return torch.from_numpy(pred).to(batch["history_boxes"].device)


def cv_kalman(
    batch: dict,
    q: float = 1.0,
    r: float = 0.01,
) -> torch.Tensor:
    """Batched constant-velocity Kalman filter.

    State per sample is [cx, cy, vx, vy].  The filter is updated only with the
    history observations (up to the anchor), then predicted forward by the
    exact requested delay in seconds.  q/r must be tuned on validation; they
    are noise covariances, not learned parameters.
    """
    obs = batch_centers(batch)                 # [B, H, 2]
    fps = batch["fps"].float()
    dt = (1.0 / fps).to(obs.device)             # [B]
    target_tau = (batch["delay_ms"].float() / 1000.0).to(obs.device)  # [B]
    n, h, _ = obs.shape

    eye4 = torch.eye(4, device=obs.device, dtype=obs.dtype).unsqueeze(0).repeat(n, 1, 1)
    # Initial state from the first two observations.
    v0 = (obs[:, 1] - obs[:, 0]) / dt[:, None]
    state = torch.cat([obs[:, 0], v0], dim=-1)  # [B, 4]
    P = eye4 * 10.0

    # Process-noise matrix for a continuous white-noise acceleration model.
    G = torch.zeros(n, 4, 2, device=obs.device, dtype=obs.dtype)
    G[:, 0, 0] = dt * dt / 2.0
    G[:, 1, 1] = dt * dt / 2.0
    G[:, 2, 0] = dt
    G[:, 3, 1] = dt
    Q = q * (G @ G.transpose(-1, -2))
    R = r * torch.eye(2, device=obs.device, dtype=obs.dtype).unsqueeze(0).repeat(n, 1, 1)

    Hmat = torch.zeros(n, 2, 4, device=obs.device, dtype=obs.dtype)
    Hmat[:, 0, 0] = 1.0
    Hmat[:, 1, 1] = 1.0

    F = eye4.clone()
    F[:, 0, 2] = dt
    F[:, 1, 3] = dt

    for t in range(1, h):
        state = (F @ state.unsqueeze(-1)).squeeze(-1)
        P = F @ P @ F.transpose(-1, -2) + Q
        z = obs[:, t]
        innovation = z - (Hmat @ state.unsqueeze(-1)).squeeze(-1)
        S = Hmat @ P @ Hmat.transpose(-1, -2) + R
        K = P @ Hmat.transpose(-1, -2) @ torch.linalg.inv(S)
        state = state + (K @ innovation.unsqueeze(-1)).squeeze(-1)
        P = (eye4 - K @ Hmat) @ P

    # Exact constant-velocity prediction to the requested target time.
    # The prediction is added to the last filtered position; no future
    # observation is used.
    return state[:, :2] + state[:, 2:] * target_tau[:, None]


def ca_kalman(
    batch: dict,
    q: float = 1.0,
    r: float = 0.01,
) -> torch.Tensor:
    """Batched constant-acceleration Kalman filter.

    State is [cx, cy, vx, vy, ax, ay].  It is the CA counterpart of
    cv_kalman().  Like CV, Q/R are validation-tuned noise covariances.
    """
    obs = batch_centers(batch)                 # [B, H, 2]
    fps = batch["fps"].float()
    dt = (1.0 / fps).to(obs.device)
    target_tau = (batch["delay_ms"].float() / 1000.0).to(obs.device)
    n, h, _ = obs.shape

    eye6 = torch.eye(6, device=obs.device, dtype=obs.dtype).unsqueeze(0).repeat(n, 1, 1)

    # Initial state from the first three observations.
    v0 = (obs[:, 1] - obs[:, 0]) / dt[:, None]
    a0 = (obs[:, 2] - 2.0 * obs[:, 1] + obs[:, 0]) / (dt[:, None] ** 2)
    state = torch.cat([obs[:, 0], v0, a0], dim=-1)  # [B, 6]
    P = eye6 * 10.0

    F = eye6.clone()
    F[:, 0, 2] = dt
    F[:, 0, 4] = 0.5 * dt * dt
    F[:, 1, 3] = dt
    F[:, 1, 5] = 0.5 * dt * dt
    F[:, 2, 4] = dt
    F[:, 3, 5] = dt

    G = torch.zeros(n, 6, 2, device=obs.device, dtype=obs.dtype)
    G[:, 0, 0] = dt ** 3 / 6.0
    G[:, 1, 1] = dt ** 3 / 6.0
    G[:, 2, 0] = dt ** 2 / 2.0
    G[:, 3, 1] = dt ** 2 / 2.0
    G[:, 4, 0] = dt
    G[:, 5, 1] = dt
    Q = q * (G @ G.transpose(-1, -2))
    R = r * torch.eye(2, device=obs.device, dtype=obs.dtype).unsqueeze(0).repeat(n, 1, 1)

    Hmat = torch.zeros(n, 2, 6, device=obs.device, dtype=obs.dtype)
    Hmat[:, 0, 0] = 1.0
    Hmat[:, 1, 1] = 1.0

    for t in range(1, h):
        state = (F @ state.unsqueeze(-1)).squeeze(-1)
        P = F @ P @ F.transpose(-1, -2) + Q
        z = obs[:, t]
        innovation = z - (Hmat @ state.unsqueeze(-1)).squeeze(-1)
        S = Hmat @ P @ Hmat.transpose(-1, -2) + R
        K = P @ Hmat.transpose(-1, -2) @ torch.linalg.inv(S)
        state = state + (K @ innovation.unsqueeze(-1)).squeeze(-1)
        P = (eye6 - K @ Hmat) @ P

    # Constant-acceleration prediction to the exact target time.
    return (
        state[:, 0:2]
        + state[:, 2:4] * target_tau[:, None]
        + 0.5 * state[:, 4:6] * (target_tau[:, None] ** 2)
    )
