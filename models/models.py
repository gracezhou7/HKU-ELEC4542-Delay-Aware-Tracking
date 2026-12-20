"""Learned delay-aware motion predictors.

The repository's data pipeline returns normalized history motion
[B, T, 2], time intervals [B, T], a 16-D Fourier delay encoding [B, 16],
and a 4-D target_motion [B, 4] relative to the last observed box.

The models below predict target_motion.  They never see future boxes or
future frames.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def make_model_inputs(batch: dict) -> tuple[torch.Tensor, ...]:
    """Return the three common model inputs from a DataLoader batch."""
    return (
        batch["normalized_motion"].float(),
        batch["time_intervals"].float(),
        batch["delay_encoding"].float(),
    )


def _tokens(
    normalized_motion: torch.Tensor,
    time_intervals: torch.Tensor,
    delay_encoding: torch.Tensor,
) -> torch.Tensor:
    """[B, T, 2] + [B, T, 1] + [B, T, 16] -> [B, T, 19]."""
    b, t, _ = normalized_motion.shape
    delay = delay_encoding.unsqueeze(1).expand(b, t, -1)
    return torch.cat(
        [normalized_motion, time_intervals.unsqueeze(-1), delay], dim=-1
    )


class LSTMPredictor(nn.Module):
    """2-layer LSTM over concatenated per-step motion, time gap and delay code."""

    def __init__(
        self,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
        delay_dim: int = 16,
    ) -> None:
        super().__init__()
        input_dim = 2 + 1 + delay_dim
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 4),
        )

    def forward(
        self,
        normalized_motion: torch.Tensor,
        time_intervals: torch.Tensor,
        delay_encoding: torch.Tensor,
    ) -> torch.Tensor:
        x = _tokens(normalized_motion, time_intervals, delay_encoding)
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


class PositionalEncoding(nn.Module):
    """Learned positional embedding for short fixed-length windows."""

    def __init__(self, dim: int, max_len: int = 64) -> None:
        super().__init__()
        self.table = nn.Parameter(torch.zeros(1, max_len, dim))
        nn.init.normal_(self.table, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.table[:, : x.size(1)]


class TransformerPredictor(nn.Module):
    """6-layer encoder with causal self-attention and a delay token per step."""

    def __init__(
        self,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 6,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        delay_dim: int = 16,
        max_len: int = 64,
    ) -> None:
        super().__init__()
        input_dim = 2 + 1 + delay_dim
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos = PositionalEncoding(d_model, max_len=max_len)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 4)

    def forward(
        self,
        normalized_motion: torch.Tensor,
        time_intervals: torch.Tensor,
        delay_encoding: torch.Tensor,
    ) -> torch.Tensor:
        x = _tokens(normalized_motion, time_intervals, delay_encoding)
        x = self.pos(self.input_proj(x))
        # Full encoder attention: the last token can use every history step,
        # which is the global window the delay-aware Transformer is built for.
        out = self.encoder(x)
        return self.head(self.norm(out[:, -1]))


class MotionConvPredictor(nn.Module):
    """Lightweight 1-D convolutional motion-only baseline.

    This is a small, transparent approximation of the PVT++ motion branch:
    it uses several 1-D convolutions over the motion sequence and then adds
    the delay encoding.  It is *not* a full PVT++ tracker reproduction.
    """

    def __init__(
        self,
        channels: int = 64,
        delay_dim: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(2, channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(
            nn.Linear(channels + delay_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 4),
        )

    def forward(
        self,
        normalized_motion: torch.Tensor,
        time_intervals: torch.Tensor,
        delay_encoding: torch.Tensor,
    ) -> torch.Tensor:
        # Conv1d wants [B, channels, T].
        x = normalized_motion.transpose(1, 2)
        h = self.conv(x).squeeze(-1)
        return self.head(torch.cat([h, delay_encoding], dim=-1))


class PVTPPPredictor(nn.Module):
    """PVT++ motion baseline: 1D-conv motion branch and 3D-conv visual branch.

    The motion branch reads the same per-step token as the LSTM and
    Transformer, ``[m_i; Δf_i; e(Δ)]``. The visual branch reads a stack of
    target crops ``[B, T, 3, H, W]`` when frames are available. With
    ``frames is None`` the visual vector is zero and that branch is not
    applied, so a motion-only run does not pretend to have seen pixels.
    """

    uses_frames = True

    def __init__(
        self,
        motion_channels: int = 64,
        visual_channels: int = 32,
        delay_dim: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        token_dim = 2 + 1 + delay_dim
        self.visual_channels = visual_channels
        self.motion = nn.Sequential(
            nn.Conv1d(token_dim, motion_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(motion_channels, motion_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.visual = nn.Sequential(
            nn.Conv3d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 2, 2)),
            nn.Conv3d(16, visual_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d(1),
        )
        self.head = nn.Sequential(
            nn.Linear(motion_channels + visual_channels + delay_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 4),
        )

    def forward(
        self,
        normalized_motion: torch.Tensor,
        time_intervals: torch.Tensor,
        delay_encoding: torch.Tensor,
        frames: torch.Tensor | None = None,
        has_visual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tokens = _tokens(normalized_motion, time_intervals, delay_encoding)
        motion_feat = self.motion(tokens.transpose(1, 2)).squeeze(-1)
        if frames is None:
            visual_feat = motion_feat.new_zeros(motion_feat.shape[0], self.visual_channels)
        else:
            if frames.dim() != 5:
                raise ValueError("frames must have shape [B, T, 3, H, W]")
            visual_feat = self.visual(frames.permute(0, 2, 1, 3, 4).contiguous()).flatten(1)
            if has_visual is not None:
                visual_feat = visual_feat * has_visual.reshape(-1, 1).to(visual_feat.dtype)
        fused = torch.cat((motion_feat, visual_feat, delay_encoding), dim=-1)
        return self.head(fused)


def trajectory_from_motion(
    last_boxes: torch.Tensor,
    target_motion: torch.Tensor,
    steps: int,
) -> torch.Tensor:
    """Straight center path from the last observation to the predicted box.

    The learned models emit one 4D relative-motion vector at the target time.
    The path used for ADE moves the center at a constant rate over the delay.
    The last point is the FDE position.
    """
    if steps < 1:
        raise ValueError("steps must be at least 1")
    last_center = target_centers_from_motion(last_boxes, torch.zeros_like(target_motion))
    pred_center = target_centers_from_motion(last_boxes, target_motion)
    fractions = torch.arange(
        1, steps + 1, device=last_boxes.device, dtype=last_boxes.dtype
    ) / steps
    delta = pred_center - last_center
    return last_center[:, None, :] + delta[:, None, :] * fractions[None, :, None]


def target_boxes_from_motion(
    last_boxes: torch.Tensor, target_motion: torch.Tensor
) -> torch.Tensor:
    """Reconstruct predicted xywh boxes from the 4-D relative motion."""
    center = target_centers_from_motion(last_boxes, target_motion)
    log_scale = target_motion[:, 2:4].clamp(-5.0, 5.0)
    widths = last_boxes[:, 2].clamp_min(1e-3) * torch.exp(log_scale[:, 0])
    heights = last_boxes[:, 3].clamp_min(1e-3) * torch.exp(log_scale[:, 1])
    return torch.stack(
        [
            center[:, 0] - widths / 2.0,
            center[:, 1] - heights / 2.0,
            widths,
            heights,
        ],
        dim=-1,
    )


def build_model(name: str, **kwargs):
    name = name.lower()
    if name == "lstm":
        return LSTMPredictor(**kwargs)
    if name == "transformer":
        return TransformerPredictor(**kwargs)
    if name in ("conv", "p_m", "pm", "motionconv"):
        # Remove architecture-specific kwargs that MotionConvPredictor does not use.
        allowed = {"channels", "delay_dim", "dropout"}
        return MotionConvPredictor(**{k: v for k, v in kwargs.items() if k in allowed})
    if name in ("pvt", "pvtpp", "pvt++p_m", "pvtpp_pm"):
        allowed = {"motion_channels", "visual_channels", "delay_dim", "dropout"}
        return PVTPPPredictor(**{k: v for k, v in kwargs.items() if k in allowed})
    raise ValueError(f"Unknown model: {name}")


def target_centers_from_motion(
    last_boxes: torch.Tensor, target_motion: torch.Tensor
) -> torch.Tensor:
    """Reconstruct predicted centers from the 4-D relative motion."""
    last_cx = last_boxes[:, 0] + last_boxes[:, 2] / 2.0
    last_cy = last_boxes[:, 1] + last_boxes[:, 3] / 2.0
    pred_cx = last_cx + target_motion[:, 0] * last_boxes[:, 2]
    pred_cy = last_cy + target_motion[:, 1] * last_boxes[:, 3]
    return torch.stack([pred_cx, pred_cy], dim=-1)
