"""Evaluation metrics for delay-aware target prediction.

Center errors are Euclidean distances in pixels. ``trajectory_ade`` averages
that distance along a predicted path. ``trajectory_fde`` is the error at the
final timestamp. A one-step forecast still has an ADE: the path is the
constant-rate line from the last observation to the predicted box.
"""

from __future__ import annotations

import torch


def box_center(boxes: torch.Tensor) -> torch.Tensor:
    """Convert xywh boxes (..., 4) to center points (..., 2)."""
    return torch.stack(
        [boxes[..., 0] + boxes[..., 2] / 2.0, boxes[..., 1] + boxes[..., 3] / 2.0],
        dim=-1,
    )


def center_error(pred_centers: torch.Tensor, target_centers: torch.Tensor) -> torch.Tensor:
    """Euclidean center error per sample, in pixels."""
    return torch.linalg.norm(pred_centers - target_centers, dim=-1)


def trajectory_ade(pred_traj: torch.Tensor, gt_traj: torch.Tensor) -> torch.Tensor:
    """Mean Euclidean error along a predicted trajectory. Both are [B, S, 2]."""
    return center_error(pred_traj, gt_traj).mean(dim=-1)


def trajectory_fde(pred_traj: torch.Tensor, gt_traj: torch.Tensor) -> torch.Tensor:
    """Euclidean error at the final timestamp. Trajectories are [B, S, 2]."""
    return center_error(pred_traj[:, -1], gt_traj[:, -1])


def mean_center_error(pred_centers: torch.Tensor, target_centers: torch.Tensor) -> torch.Tensor:
    """FDE / mean Euclidean center error over a batch."""
    return center_error(pred_centers, target_centers).mean()


def normalized_center_error(
    pred_centers: torch.Tensor,
    target_centers: torch.Tensor,
    target_boxes: torch.Tensor,
) -> torch.Tensor:
    """Center error divided by the target box diagonal."""
    diagonal = torch.sqrt(target_boxes[..., 2] ** 2 + target_boxes[..., 3] ** 2)
    diagonal = diagonal.clamp_min(1.0)
    return center_error(pred_centers, target_centers) / diagonal


def success_rate(
    pred_centers: torch.Tensor,
    target_centers: torch.Tensor,
    target_boxes: torch.Tensor,
    threshold_scale: float = 0.5,
) -> torch.Tensor:
    """Fraction of predictions whose error is below threshold_scale * box diagonal."""
    diagonal = torch.sqrt(target_boxes[..., 2] ** 2 + target_boxes[..., 3] ** 2).clamp_min(1.0)
    return (center_error(pred_centers, target_centers) <= threshold_scale * diagonal).float()


def summarize_errors(
    pred_centers: torch.Tensor,
    target_centers: torch.Tensor,
    target_boxes: torch.Tensor,
) -> dict[str, float]:
    """Return the small set of metrics written to the result CSVs."""
    err = center_error(pred_centers, target_centers)
    return {
        "n": int(err.numel()),
        "fde": float(err.mean().item()),
        "fde_std": float(err.std(unbiased=False).item()) if err.numel() > 1 else 0.0,
        "norm_fde": float(normalized_center_error(pred_centers, target_centers, target_boxes).mean().item()),
        "success_0.5diag": float(success_rate(pred_centers, target_centers, target_boxes).mean().item()),
    }
