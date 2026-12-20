"""Classical delay compensation on one dataloader batch.

Predictions use only the history window. The simulated delay is read from the
batch; it is not a hardware measurement. Kalman process noise uses the
standard discrete white-noise formulas. The scalar spectral density q is
selected on the validation split. The measurement variance r stays fixed.

Each trajectory has ``steps`` positions at fractions k/steps of the delay,
k = 1..steps. The last position is the target time, which is the FDE instant.
ADE averages the Euclidean error over those positions.

Baselines predict full bounding boxes: center motion follows the classical
model, and log(width) / log(height) are extrapolated by the same family
(linear, polynomial, or CV/CA/IMM Kalman filters).
"""

from __future__ import annotations

import math

import numpy as np
import torch

from data.protocol import KALMAN_SIZE_Q, KALMAN_SIZE_R

BASELINE_NAMES = (
    "no_comp",
    "linear",
    "polynomial",
    "cv_kalman",
    "ca_kalman",
    "imm",
)


def batch_centers(batch: dict) -> torch.Tensor:
    """History box centers, shape [B, H, 2]."""
    boxes = batch["history_boxes"].float()
    return torch.stack(
        (boxes[..., 0] + boxes[..., 2] / 2.0, boxes[..., 1] + boxes[..., 3] / 2.0),
        dim=-1,
    )


def target_center(batch: dict) -> torch.Tensor:
    boxes = batch["target_box"].float()
    return torch.stack(
        (boxes[..., 0] + boxes[..., 2] / 2.0, boxes[..., 1] + boxes[..., 3] / 2.0),
        dim=-1,
    )


def batch_log_sizes(batch: dict) -> torch.Tensor:
    """History log(width) and log(height), shape [B, H, 2]."""
    boxes = batch["history_boxes"].float()
    widths = boxes[..., 2].clamp_min(1e-3)
    heights = boxes[..., 3].clamp_min(1e-3)
    return torch.stack((torch.log(widths), torch.log(heights)), dim=-1)


def _delay_seconds(batch: dict) -> torch.Tensor:
    return batch["delay_ms"].float().reshape(-1) / 1000.0


def trajectory_times(delay_s: torch.Tensor, steps: int) -> torch.Tensor:
    """Future times in seconds, shape [B, steps], ending at ``delay_s``."""
    if steps < 1:
        raise ValueError("steps must be at least 1")
    fractions = torch.arange(1, steps + 1, device=delay_s.device, dtype=delay_s.dtype) / steps
    return delay_s.reshape(-1, 1) * fractions.reshape(1, -1)


def _frame_dt(batch: dict) -> torch.Tensor:
    fps = batch["fps"].float().reshape(-1)
    if torch.any(fps <= 0):
        raise ValueError("fps must be positive")
    return 1.0 / fps


def no_compensation(batch: dict) -> torch.Tensor:
    """Last observed center. The delay is ignored."""
    return batch_centers(batch)[:, -1]


def no_comp_trajectory(batch: dict, steps: int) -> torch.Tensor:
    last = no_compensation(batch)
    return last[:, None, :].expand(-1, steps, -1).clone()


def linear_extrapolation(batch: dict) -> torch.Tensor:
    """Constant-velocity extrapolation from the last two observed centers."""
    return linear_trajectory(batch, steps=1)[:, -1]


def linear_trajectory(batch: dict, steps: int) -> torch.Tensor:
    centers = batch_centers(batch)
    dt = _frame_dt(batch)
    velocity = (centers[:, -1] - centers[:, -2]) / dt[:, None]
    tau = trajectory_times(batch["delay_ms"].float() / 1000.0, steps)
    return centers[:, -1][:, None, :] + velocity[:, None, :] * tau[:, :, None]


def polynomial_extrapolation(batch: dict, degree: int = 2) -> torch.Tensor:
    return polynomial_trajectory(batch, steps=1, degree=degree)[:, -1]


def _poly_forecast(series: np.ndarray, fps: np.ndarray, tau: np.ndarray, degree: int) -> np.ndarray:
    n, h, channels = series.shape
    steps = tau.shape[1]
    pred = np.empty((n, steps, channels), dtype=np.float32)
    for i in range(n):
        t_hist = (np.arange(h, dtype=np.float64) - (h - 1)) / fps[i]
        for axis in range(channels):
            try:
                coef = np.polyfit(t_hist, series[i, :, axis], deg=degree)
                pred[i, :, axis] = np.polyval(coef, tau[i])
            except (ValueError, np.linalg.LinAlgError):
                pred[i, :, axis] = series[i, -1, axis]
    return pred


def polynomial_trajectory(batch: dict, steps: int, degree: int = 2) -> torch.Tensor:
    """Least-squares polynomial in time, extrapolated over the delay."""
    centers = batch_centers(batch).detach().cpu().numpy()
    fps = batch["fps"].detach().cpu().numpy().reshape(-1)
    tau = trajectory_times(batch["delay_ms"].float() / 1000.0, steps).detach().cpu().numpy()
    pred = _poly_forecast(centers, fps, tau, degree)
    return torch.from_numpy(pred).to(device=batch["history_boxes"].device, dtype=torch.float32)


def polynomial_log_size(batch: dict, degree: int = 2) -> torch.Tensor:
    """Polynomial extrapolation of log(width) and log(height)."""
    log_sizes = batch_log_sizes(batch).detach().cpu().numpy()
    fps = batch["fps"].detach().cpu().numpy().reshape(-1)
    delay_s = _delay_seconds(batch).detach().cpu().numpy().reshape(-1, 1)
    pred = _poly_forecast(log_sizes, fps, delay_s, degree)[:, -1, :]
    return torch.from_numpy(pred).to(
        device=batch["history_boxes"].device, dtype=torch.float32
    )


def no_comp_log_size(batch: dict) -> torch.Tensor:
    return batch_log_sizes(batch)[:, -1]


def linear_log_size(batch: dict) -> torch.Tensor:
    """Constant-velocity extrapolation of log(width) and log(height)."""
    log_sizes = batch_log_sizes(batch)
    dt = _frame_dt(batch).to(log_sizes.device)
    velocity = (log_sizes[:, -1] - log_sizes[:, -2]) / dt[:, None]
    delay_s = _delay_seconds(batch).to(log_sizes.device)
    return log_sizes[:, -1] + velocity * delay_s[:, None]


def cv_process_noise(dt: torch.Tensor, q: float) -> torch.Tensor:
    """Discrete CWNA process noise for state [x, y, vx, vy].

    q is the power spectral density of white acceleration noise. The 2x2
    block per axis is q * [[dt^3/3, dt^2/2], [dt^2/2, dt]].
    """
    if q < 0:
        raise ValueError("q must be non-negative")
    dt = dt.reshape(-1)
    dt2 = dt * dt
    dt3 = dt2 * dt
    q_pp = q * dt3 / 3.0
    q_pv = q * dt2 / 2.0
    q_vv = q * dt
    zeros = torch.zeros_like(dt)
    # Rows are [x, y, vx, vy].
    rows = [
        (q_pp, zeros, q_pv, zeros),
        (zeros, q_pp, zeros, q_pv),
        (q_pv, zeros, q_vv, zeros),
        (zeros, q_pv, zeros, q_vv),
    ]
    return torch.stack([torch.stack(row, dim=-1) for row in rows], dim=-2)


def ca_process_noise(dt: torch.Tensor, q: float) -> torch.Tensor:
    """Discrete CWPA process noise for state [x, y, vx, vy, ax, ay].

    q is the power spectral density of white jerk. The 3x3 block per axis is
    q * [[dt^5/20, dt^4/8, dt^3/6],
         [dt^4/8,  dt^3/3, dt^2/2],
         [dt^3/6,  dt^2/2, dt]].
    """
    if q < 0:
        raise ValueError("q must be non-negative")
    dt = dt.reshape(-1)
    dt2 = dt * dt
    dt3 = dt2 * dt
    dt4 = dt3 * dt
    dt5 = dt4 * dt
    q_pp = q * dt5 / 20.0
    q_pv = q * dt4 / 8.0
    q_pa = q * dt3 / 6.0
    q_vv = q * dt3 / 3.0
    q_va = q * dt2 / 2.0
    q_aa = q * dt
    zeros = torch.zeros_like(dt)
    # Order: x, y, vx, vy, ax, ay. x uses (0, 2, 4), y uses (1, 3, 5).
    entries = {
        (0, 0): q_pp, (0, 2): q_pv, (0, 4): q_pa,
        (2, 0): q_pv, (2, 2): q_vv, (2, 4): q_va,
        (4, 0): q_pa, (4, 2): q_va, (4, 4): q_aa,
        (1, 1): q_pp, (1, 3): q_pv, (1, 5): q_pa,
        (3, 1): q_pv, (3, 3): q_vv, (3, 5): q_va,
        (5, 1): q_pa, (5, 3): q_va, (5, 5): q_aa,
    }
    rows = []
    for row in range(6):
        cols = []
        for col in range(6):
            cols.append(entries.get((row, col), zeros))
        rows.append(torch.stack(cols, dim=-1))
    return torch.stack(rows, dim=-2)


def _eye(batch: int, dim: int, ref: torch.Tensor) -> torch.Tensor:
    return torch.eye(dim, device=ref.device, dtype=ref.dtype).expand(batch, dim, dim).clone()


def _measurement(dim: int, ref: torch.Tensor) -> torch.Tensor:
    batch = ref.shape[0]
    H = torch.zeros(batch, 2, dim, device=ref.device, dtype=ref.dtype)
    H[:, 0, 0] = 1.0
    H[:, 1, 1] = 1.0
    return H


def _measurement_noise(batch: int, r: float, ref: torch.Tensor) -> torch.Tensor:
    R = torch.zeros(batch, 2, 2, device=ref.device, dtype=ref.dtype)
    R[:, 0, 0] = r
    R[:, 1, 1] = r
    return R


def _kalman_update(state, P, F, Q, H, R, z):
    """One linear Kalman predict+update. ``state`` is [B, D]."""
    state = (F @ state.unsqueeze(-1)).squeeze(-1)
    P = F @ P @ F.transpose(-1, -2) + Q
    innovation = z - (H @ state.unsqueeze(-1)).squeeze(-1)
    S = H @ P @ H.transpose(-1, -2) + R
    S = 0.5 * (S + S.transpose(-1, -2))
    S = S + torch.eye(2, device=S.device, dtype=S.dtype).expand_as(S) * 1e-6
    # K = P H^T S^{-1}. solve(S, M) with M = (P H^T)^T because S is symmetric.
    PHt = P @ H.transpose(-1, -2)
    K = torch.linalg.solve(S, PHt.transpose(-1, -2)).transpose(-1, -2)
    state = state + (K @ innovation.unsqueeze(-1)).squeeze(-1)
    eye = torch.eye(state.shape[-1], device=state.device, dtype=state.dtype)
    P = (eye - K @ H) @ P
    P = 0.5 * (P + P.transpose(-1, -2))
    P = P + eye * 1e-8
    return state, P, innovation, S


def _cv_transition(dt: torch.Tensor) -> torch.Tensor:
    F = _eye(dt.shape[0], 4, dt)
    F[:, 0, 2] = dt
    F[:, 1, 3] = dt
    return F


def _ca_transition(dt: torch.Tensor) -> torch.Tensor:
    F = _eye(dt.shape[0], 6, dt)
    dt2 = dt * dt
    F[:, 0, 2] = dt
    F[:, 0, 4] = 0.5 * dt2
    F[:, 1, 3] = dt
    F[:, 1, 5] = 0.5 * dt2
    F[:, 2, 4] = dt
    F[:, 3, 5] = dt
    return F


def _cv_filter(obs: torch.Tensor, dt: torch.Tensor, q: float, r: float) -> torch.Tensor:
    """Run the CV filter over a 2-channel observation series [B, H, 2]."""
    n, h, _ = obs.shape
    velocity = (obs[:, 1] - obs[:, 0]) / dt[:, None]
    state = torch.cat((obs[:, 0], velocity), dim=-1)
    P = _eye(n, 4, obs)
    P[:, 0, 0] = 100.0
    P[:, 1, 1] = 100.0
    P[:, 2, 2] = 1.0e3
    P[:, 3, 3] = 1.0e3
    F = _cv_transition(dt)
    Q = cv_process_noise(dt, q)
    H = _measurement(4, obs)
    R = _measurement_noise(n, r, obs)
    for t in range(1, h):
        state, P, _, _ = _kalman_update(state, P, F, Q, H, R, obs[:, t])
    return state


def _run_cv(batch: dict, q: float, r: float):
    obs = batch_centers(batch)
    dt = _frame_dt(batch).to(obs.device)
    return _cv_filter(obs, dt, q, r)


def _cv_at(state: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    """``tau`` is [B] or [B, S]. Returns [B, 2] or [B, S, 2]."""
    if tau.dim() == 1:
        return state[:, 0:2] + state[:, 2:4] * tau[:, None]
    return state[:, None, 0:2] + state[:, None, 2:4] * tau[:, :, None]


def cv_kalman(batch: dict, q: float = 1.0, r: float = 1.0) -> torch.Tensor:
    """Constant-velocity Kalman endpoint at the injected delay."""
    state = _run_cv(batch, q, r)
    delay_s = batch["delay_ms"].float().reshape(-1) / 1000.0
    return _cv_at(state, delay_s.to(state.device))


def cv_kalman_trajectory(batch: dict, steps: int, q: float, r: float) -> torch.Tensor:
    state = _run_cv(batch, q, r)
    tau = trajectory_times(batch["delay_ms"].float() / 1000.0, steps).to(state.device)
    return _cv_at(state, tau)


def _ca_filter(obs: torch.Tensor, dt: torch.Tensor, q: float, r: float) -> torch.Tensor:
    """Run the CA filter over a 2-channel observation series [B, H, 2]."""
    n, h, _ = obs.shape
    velocity = (obs[:, 1] - obs[:, 0]) / dt[:, None]
    if h >= 3:
        accel = (obs[:, 2] - 2.0 * obs[:, 1] + obs[:, 0]) / dt[:, None].square()
    else:
        accel = torch.zeros_like(obs[:, 0])
    state = torch.cat((obs[:, 0], velocity, accel), dim=-1)
    P = _eye(n, 6, obs) * 100.0
    P[:, 2:6, 2:6] = torch.eye(4, device=obs.device, dtype=obs.dtype) * 1.0e3
    F = _ca_transition(dt)
    Q = ca_process_noise(dt, q)
    H = _measurement(6, obs)
    R = _measurement_noise(n, r, obs)
    for t in range(1, h):
        state, P, _, _ = _kalman_update(state, P, F, Q, H, R, obs[:, t])
    return state


def _run_ca(batch: dict, q: float, r: float):
    obs = batch_centers(batch)
    dt = _frame_dt(batch).to(obs.device)
    return _ca_filter(obs, dt, q, r)


def _ca_at(state: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    if tau.dim() == 1:
        step = tau[:, None]
        return state[:, 0:2] + state[:, 2:4] * step + 0.5 * state[:, 4:6] * step.square()
    step = tau[:, :, None]
    return (
        state[:, None, 0:2]
        + state[:, None, 2:4] * step
        + 0.5 * state[:, None, 4:6] * step.square()
    )


def ca_kalman(batch: dict, q: float = 1.0, r: float = 1.0) -> torch.Tensor:
    """Constant-acceleration Kalman endpoint at the injected delay."""
    state = _run_ca(batch, q, r)
    delay_s = batch["delay_ms"].float().reshape(-1) / 1000.0
    return _ca_at(state, delay_s.to(state.device))


def ca_kalman_trajectory(batch: dict, steps: int, q: float, r: float) -> torch.Tensor:
    state = _run_ca(batch, q, r)
    tau = trajectory_times(batch["delay_ms"].float() / 1000.0, steps).to(state.device)
    return _ca_at(state, tau)


def _imm_transition_cv(dt: torch.Tensor) -> torch.Tensor:
    """CV dynamics inside the shared 6D IMM state. Acceleration is zeroed."""
    F = _eye(dt.shape[0], 6, dt)
    F[:, 0, 2] = dt
    F[:, 1, 3] = dt
    F[:, 4, 4] = 0.0
    F[:, 5, 5] = 0.0
    return F


def _imm_q_cv(dt: torch.Tensor, q: float) -> torch.Tensor:
    """CV process noise embedded in the 6D state [x, y, vx, vy, ax, ay]."""
    Q = torch.zeros(dt.shape[0], 6, 6, device=dt.device, dtype=dt.dtype)
    Q[:, 0:4, 0:4] = cv_process_noise(dt, q)
    # Keep the acceleration block from collapsing during the CV update.
    Q[:, 4, 4] = 1e-4
    Q[:, 5, 5] = 1e-4
    return Q


def _gaussian_loglik(innovation: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
    sign, logdet = torch.linalg.slogdet(S)
    del sign
    solved = torch.linalg.solve(S, innovation.unsqueeze(-1)).squeeze(-1)
    quad = (innovation * solved).sum(dim=-1)
    return -0.5 * (innovation.shape[-1] * math.log(2.0 * math.pi) + logdet + quad)


def _imm_filter(
    obs: torch.Tensor,
    dt: torch.Tensor,
    q_cv: float,
    q_ca: float,
    r: float,
    stay: float = 0.95,
):
    """Two-model IMM over a 2-channel observation series [B, H, 2]."""
    if not 0.0 < stay < 1.0:
        raise ValueError("stay probability must lie in (0, 1)")
    n, h, _ = obs.shape
    velocity = (obs[:, 1] - obs[:, 0]) / dt[:, None]
    if h >= 3:
        accel = (obs[:, 2] - 2.0 * obs[:, 1] + obs[:, 0]) / dt[:, None].square()
    else:
        accel = torch.zeros_like(obs[:, 0])
    cv_state = torch.cat((obs[:, 0], velocity, torch.zeros_like(velocity)), dim=-1)
    ca_state = torch.cat((obs[:, 0], velocity, accel), dim=-1)
    states = torch.stack((cv_state, ca_state), dim=1)
    P = _eye(n, 6, obs).unsqueeze(1).repeat(1, 2, 1, 1) * 100.0
    P[:, :, 2:, 2:] = torch.eye(4, device=obs.device, dtype=obs.dtype) * 1.0e3

    log_mu = torch.full((n, 2), -math.log(2.0), device=obs.device, dtype=obs.dtype)
    log_stay = math.log(stay)
    log_switch = math.log(1.0 - stay)
    log_trans = torch.tensor(
        [[log_stay, log_switch], [log_switch, log_stay]],
        device=obs.device,
        dtype=obs.dtype,
    )
    F = torch.stack((_imm_transition_cv(dt), _ca_transition(dt)), dim=1)
    Q = torch.stack((_imm_q_cv(dt, q_cv), ca_process_noise(dt, q_ca)), dim=1)
    H = _measurement(6, obs)
    R = _measurement_noise(n, r, obs)

    for t in range(1, h):
        log_joint = log_mu[:, :, None] + log_trans[None, :, :]
        log_c = torch.logsumexp(log_joint, dim=1)
        weights = torch.exp(log_joint - log_c[:, None, :])
        mixed = torch.einsum("bij,bid->bjd", weights, states)
        diff = states[:, :, None, :] - mixed[:, None, :, :]
        outer = diff.unsqueeze(-1) * diff.unsqueeze(-2)
        mixed_P = torch.einsum(
            "bij,bijde->bjde",
            weights,
            P[:, :, None, :, :] + outer,
        )
        log_lik = []
        updated_states = []
        updated_P = []
        for mode in range(2):
            state, cov, innovation, S = _kalman_update(
                mixed[:, mode], mixed_P[:, mode], F[:, mode], Q[:, mode], H, R, obs[:, t]
            )
            updated_states.append(state)
            updated_P.append(cov)
            log_lik.append(_gaussian_loglik(innovation, S))
        states = torch.stack(updated_states, dim=1)
        P = torch.stack(updated_P, dim=1)
        log_mu = torch.stack(log_lik, dim=1) + log_c
        log_mu = log_mu - torch.logsumexp(log_mu, dim=-1, keepdim=True)
    mu = torch.exp(log_mu)
    return states, mu


def _run_imm(batch: dict, q_cv: float, q_ca: float, r: float, stay: float = 0.95):
    """Two-model IMM. Mode 0 is CV, mode 1 is CA, both in a 6D state."""
    obs = batch_centers(batch)
    dt = _frame_dt(batch).to(obs.device)
    return _imm_filter(obs, dt, q_cv, q_ca, r, stay)


def _imm_at(states: torch.Tensor, mu: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    cv = _cv_at(states[:, 0], tau)
    # CV state is 6D here; _cv_at only reads position and velocity.
    ca = _ca_at(states[:, 1], tau)
    if tau.dim() == 1:
        return mu[:, 0:1] * cv + mu[:, 1:2] * ca
    return mu[:, None, 0:1] * cv + mu[:, None, 1:2] * ca


def imm_kalman(
    batch: dict,
    q_cv: float = 1.0,
    q_ca: float = 1.0,
    r: float = 1.0,
    stay: float = 0.95,
) -> torch.Tensor:
    """Interacting CV+CA filter endpoint at the injected delay."""
    states, mu = _run_imm(batch, q_cv, q_ca, r, stay)
    delay_s = batch["delay_ms"].float().reshape(-1) / 1000.0
    return _imm_at(states, mu, delay_s.to(states.device))


def imm_trajectory(
    batch: dict,
    steps: int,
    q_cv: float,
    q_ca: float,
    r: float,
    stay: float = 0.95,
) -> torch.Tensor:
    states, mu = _run_imm(batch, q_cv, q_ca, r, stay)
    tau = trajectory_times(batch["delay_ms"].float() / 1000.0, steps).to(states.device)
    return _imm_at(states, mu, tau)


def _boxes_from_center_and_log_size(
    centers: torch.Tensor,
    pred_log_sizes: torch.Tensor,
    last_boxes: torch.Tensor,
) -> torch.Tensor:
    """Rebuild xywh endpoint boxes from predicted centers and log sizes."""
    last_log = torch.log(last_boxes[:, 2:4].clamp_min(1e-3))
    relative = (pred_log_sizes - last_log).clamp(-5.0, 5.0)
    widths = last_boxes[:, 2].clamp_min(1e-3) * torch.exp(relative[:, 0])
    heights = last_boxes[:, 3].clamp_min(1e-3) * torch.exp(relative[:, 1])
    return torch.stack(
        [
            centers[:, 0] - widths / 2.0,
            centers[:, 1] - heights / 2.0,
            widths,
            heights,
        ],
        dim=-1,
    )


def _cv_log_size_endpoint(
    batch: dict, q: float = KALMAN_SIZE_Q, r: float = KALMAN_SIZE_R
) -> torch.Tensor:
    log_sizes = batch_log_sizes(batch)
    dt = _frame_dt(batch).to(log_sizes.device)
    state = _cv_filter(log_sizes, dt, q, r)
    delay_s = _delay_seconds(batch).to(state.device)
    return _cv_at(state, delay_s)


def _ca_log_size_endpoint(
    batch: dict, q: float = KALMAN_SIZE_Q, r: float = KALMAN_SIZE_R
) -> torch.Tensor:
    log_sizes = batch_log_sizes(batch)
    dt = _frame_dt(batch).to(log_sizes.device)
    state = _ca_filter(log_sizes, dt, q, r)
    delay_s = _delay_seconds(batch).to(state.device)
    return _ca_at(state, delay_s)


def _imm_log_size_endpoint(
    batch: dict,
    q_cv: float = KALMAN_SIZE_Q,
    q_ca: float = KALMAN_SIZE_Q,
    r: float = KALMAN_SIZE_R,
) -> torch.Tensor:
    log_sizes = batch_log_sizes(batch)
    dt = _frame_dt(batch).to(log_sizes.device)
    states, mu = _imm_filter(log_sizes, dt, q_cv, q_ca, r)
    delay_s = _delay_seconds(batch).to(states.device)
    return _imm_at(states, mu, delay_s)


def baseline_forecasts(
    batch: dict,
    steps: int,
    q_cv: float,
    q_ca: float,
    q_imm_cv: float,
    q_imm_ca: float,
    r: float,
    poly_degree: int = 2,
    size_q: float = KALMAN_SIZE_Q,
    size_r: float = KALMAN_SIZE_R,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Center trajectories [B, steps, 2] and endpoint boxes [B, 4] per baseline.

    Baselines now predict complete boxes: centers come from the original
    motion model, while width and height are extrapolated in log-size space by
    the corresponding method (linear, polynomial, CV/CA/IMM Kalman).
    """
    trajectories = {
        "no_comp": no_comp_trajectory(batch, steps),
        "linear": linear_trajectory(batch, steps),
        "polynomial": polynomial_trajectory(batch, steps, poly_degree),
        "cv_kalman": cv_kalman_trajectory(batch, steps, q_cv, r),
        "ca_kalman": ca_kalman_trajectory(batch, steps, q_ca, r),
        "imm": imm_trajectory(batch, steps, q_imm_cv, q_imm_ca, r),
    }
    last_boxes = batch["history_boxes"].float()[:, -1]
    log_size_endpoints = {
        "no_comp": no_comp_log_size(batch),
        "linear": linear_log_size(batch),
        "polynomial": polynomial_log_size(batch, poly_degree),
        "cv_kalman": _cv_log_size_endpoint(batch, size_q, size_r),
        "ca_kalman": _ca_log_size_endpoint(batch, size_q, size_r),
        "imm": _imm_log_size_endpoint(batch, size_q, size_q, size_r),
    }
    boxes = {
        name: _boxes_from_center_and_log_size(
            trajectory[:, -1], log_size_endpoints[name], last_boxes
        )
        for name, trajectory in trajectories.items()
    }
    return trajectories, boxes


def baseline_trajectories(
    batch: dict,
    steps: int,
    q_cv: float,
    q_ca: float,
    q_imm_cv: float,
    q_imm_ca: float,
    r: float,
    poly_degree: int = 2,
) -> dict[str, torch.Tensor]:
    """Every classical method's center trajectory. Each tensor is [B, steps, 2]."""
    trajectories, _ = baseline_forecasts(
        batch, steps, q_cv, q_ca, q_imm_cv, q_imm_ca, r, poly_degree
    )
    return trajectories


def baseline_endpoint_boxes(
    batch: dict,
    steps: int,
    q_cv: float,
    q_ca: float,
    q_imm_cv: float,
    q_imm_ca: float,
    r: float,
    poly_degree: int = 2,
) -> dict[str, torch.Tensor]:
    """Every classical method's predicted endpoint box. Each tensor is [B, 4]."""
    _, boxes = baseline_forecasts(
        batch, steps, q_cv, q_ca, q_imm_cv, q_imm_ca, r, poly_degree
    )
    return boxes
