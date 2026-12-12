"""V2 masked trajectory plus signed-consequence-summary supervision.

Summary targets are derived from the same half-second interval-mean trajectory
as the prediction head. Original high-rate consequences remain evaluation
truth; no unsupported high-rate crossing is invented by this training loss.
Signed margins are matched to true margins, including negative true margins.
The loss never rewards forcing every predicted trial to satisfy a requirement.
"""
from __future__ import annotations

from collections.abc import Sequence
import math

import torch
from torch.nn import functional as F

from src.trajectory.losses import masked_channel_error_totals, masked_channel_mse
from .model import physical_from_normalized


__all__ = ["compute_losses"]

HORIZON = 240
DT_PROCESS_SECONDS = 0.5
SUMMARY_NAMES = ("level_lower_margin_pp", "level_upper_margin_pp",
                 "pressure_upper_margin_kpa", "outlet_quantity_margin_kmol")
DEFAULT_SUMMARY_SCALES = (2.0, 2.0, 10.0, 3.0)


def _weight(value: float, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    try:
        result = float(value)
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError(f"{name} must be a real finite value") from error
    if not math.isfinite(result) or result < 0 or (positive and result == 0):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return result


def _physical(
    normalized: torch.Tensor,
    supplied: torch.Tensor | None,
    mask: torch.Tensor,
    y_mean: Sequence[float] | torch.Tensor,
    y_scale: Sequence[float] | torch.Tensor,
    *,
    name: str,
) -> torch.Tensor:
    if supplied is None:
        result = physical_from_normalized(normalized, y_mean, y_scale)
    else:
        if (not isinstance(supplied, torch.Tensor) or not torch.is_floating_point(supplied)
            or supplied.shape != normalized.shape or supplied.device != normalized.device):
            raise ValueError(f"{name} must be a floating Tensor with the prediction shape and device")
        result = supplied.to(dtype=torch.float64)
    if not bool(torch.isfinite(result[mask]).all()):
        raise ValueError(f"A valid {name} cell contains NaN or Inf")
    # Sanitize before minima, maxima or integration. Inactive summaries are
    # masked below; their arbitrary arithmetic fills are never supervision.
    return torch.where(mask, result, torch.zeros_like(result))


def _summaries(values: torch.Tensor) -> torch.Tensor:
    level = values[..., 0]
    quantity = values[..., 2].sum(dim=1) * (DT_PROCESS_SECONDS / 3600.0)
    return torch.stack((level.amin(dim=1) - 42.0,
                        46.0 - level.amax(dim=1),
                        3000.0 - values[..., 1].amax(dim=1),
                        quantity - 3.0), dim=1)


def compute_losses(
    pred_norm: torch.Tensor,
    target_norm: torch.Tensor,
    mask: torch.Tensor,
    y_mean: Sequence[float] | torch.Tensor,
    y_scale: Sequence[float] | torch.Tensor,
    lambda_summary: float,
    summary_scales: Sequence[float] | torch.Tensor = DEFAULT_SUMMARY_SCALES,
    channel_weights: Sequence[float] | torch.Tensor = (1 / 3, 1 / 3, 1 / 3),
    beta: float = 1.0,
    *,
    pred_physical: torch.Tensor | None = None,
    target_physical: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Return differentiable losses and additive diagnostics for epoch logs.

    ``summary_loss_sum`` and ``summary_valid_count`` have four components; sum
    those over batches before deriving epoch component means. Each available
    requirement has equal optimization weight. These scales and lambda are
    optimization choices, not risk grades or physical acceptance tolerances.

    A summary is supervised only when all240 target bins of its channel are
    known. Incomplete channels retain pointwise trajectory supervision, but no
    duration/peak/quantity is inferred across their unknown support.
    """
    if not isinstance(pred_norm, torch.Tensor) or pred_norm.ndim != 3 or tuple(pred_norm.shape[1:]) != (HORIZON, 3):
        raise ValueError("V2 losses require [batch,240,3] predictions")
    lam = _weight(lambda_summary, "lambda_summary")
    smooth_beta = _weight(beta, "beta", positive=True)
    # The V1 loss validates target/mask shape, devices, finite valid cells and
    # empty effective batches. This preserves the lambda=0 reference exactly.
    trajectory = masked_channel_mse(pred_norm, target_norm, mask, channel_weights)
    totals = masked_channel_error_totals(pred_norm, target_norm, mask)
    valid = mask.to(dtype=torch.bool)
    p = _physical(pred_norm, pred_physical, valid, y_mean, y_scale, name="pred_physical")
    t = _physical(target_norm, target_physical, valid, y_mean, y_scale, name="target_physical").detach()
    predicted_summary, target_summary = _summaries(p), _summaries(t)
    complete_channel = valid.all(dim=1)
    summary_mask = torch.stack((complete_channel[:, 0], complete_channel[:, 0],
                                complete_channel[:, 1], complete_channel[:, 2]), dim=1)
    try:
        scales = torch.as_tensor(summary_scales, dtype=torch.float64, device=pred_norm.device).detach()
    except (TypeError, ValueError, RuntimeError) as error:
        raise ValueError("summary_scales must contain four positive finite values") from error
    if scales.shape != (4,) or not bool(torch.isfinite(scales).all()) or not bool((scales > 0).all()):
        raise ValueError("summary_scales must contain four positive finite values")
    delta = (predicted_summary - target_summary) / scales
    if not bool(torch.isfinite(delta).all()):
        raise FloatingPointError("Consequence summary overflow; inspect output and unit scales")
    element_loss = F.smooth_l1_loss(delta, torch.zeros_like(delta), reduction="none", beta=smooth_beta)
    safe_loss = torch.where(summary_mask, element_loss, torch.zeros_like(element_loss))
    counts = summary_mask.sum(dim=0)
    sums = safe_loss.sum(dim=0)
    components = sums / counts.clamp_min(1).to(dtype=sums.dtype)
    active = counts > 0
    if bool(active.any()):
        summary = components[active].mean()
    else:
        # Connected zero supports diagnostics/backward in incomplete batches.
        summary = sums.sum()
    total = trajectory if lam == 0.0 else trajectory + lam * summary
    if not bool(torch.isfinite(total)):
        raise FloatingPointError("Nonfinite combined loss")
    return {
        "total": total,
        "trajectory": trajectory,
        "summary": summary,
        "summary_components": components,
        "summary_loss_sum": sums,
        "summary_valid_count": counts,
        "summary_mask": summary_mask,
        "summary_prediction": torch.where(summary_mask, predicted_summary, torch.zeros_like(predicted_summary)),
        "summary_target": torch.where(summary_mask, target_summary, torch.zeros_like(target_summary)),
        "summary_normalized_absolute_error_sum": torch.where(summary_mask, delta.abs(), torch.zeros_like(delta)).sum(dim=0),
        "trajectory_squared_error_sum": totals["squared_error_sum"],
        "trajectory_absolute_error_sum": totals["absolute_error_sum"],
        "trajectory_valid_count": totals["valid_count"],
    }
