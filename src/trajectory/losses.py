"""Mask-aware trajectory losses and additive statistics for epoch aggregation.

The mask means observed/usable target, not random reconstruction masking.
Masked fills may be NaN/Inf: sanitize them before arithmetic so they cannot
contaminate the loss or its prediction gradients.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch


__all__ = ["masked_channel_mse", "masked_channel_error_totals"]


def _checked_values(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not all(isinstance(value, torch.Tensor) for value in (pred, target, mask)):
        raise TypeError("pred, target and mask must all be torch.Tensor objects")
    if pred.ndim < 2 or pred.shape != target.shape or pred.shape != mask.shape:
        raise ValueError("pred, target and mask must have identical [..., channels] shape with at least two dimensions")
    if pred.shape[-1] <= 0 or pred.numel() == 0:
        raise ValueError("A nonempty prediction/target shape is required")
    if not torch.is_floating_point(pred) or not torch.is_floating_point(target):
        raise TypeError("pred and target must be floating-point tensors")
    if target.device != pred.device or mask.device != pred.device:
        raise ValueError("pred, target and mask must be on the same device")
    if pred.dtype != target.dtype:
        raise ValueError("pred and target must have the same dtype")
    if mask.is_complex() or not bool(((mask == 0) | (mask == 1)).all().item()):
        raise ValueError("mask must contain only binary0/1 or boolean values")
    valid = mask.to(dtype=torch.bool)
    if not bool(valid.any().item()):
        raise ValueError("No valid target cells: skip this batch explicitly rather than optimize an empty loss")
    if not bool(torch.isfinite(target[valid]).all().item()):
        raise ValueError("A valid target cell contains NaN or Inf")
    if not bool(torch.isfinite(pred[valid]).all().item()):
        raise ValueError("A valid prediction cell contains NaN or Inf")
    safe_pred = torch.where(valid, pred, torch.zeros_like(pred))
    safe_target = torch.where(valid, target, torch.zeros_like(target))
    return safe_pred, safe_target, valid


def masked_channel_error_totals(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Return additive per-channel SSE, absolute error and valid cell counts.

    Sum these totals across batches *before* computing an epoch mean. This
    avoids weighting a short final batch as heavily as a full batch. Returned
    tensors remain connected to the prediction graph; detach for log storage.
    """
    safe_pred, safe_target, valid = _checked_values(pred, target, mask)
    dims = tuple(range(pred.ndim - 1))
    difference = safe_pred - safe_target
    squared_sum = difference.square().sum(dim=dims)
    absolute_sum = difference.abs().sum(dim=dims)
    if not bool(torch.isfinite(squared_sum).all().item()):
        raise ValueError("Squared error overflow; inspect scaling and prediction magnitude")
    return {
        "squared_error_sum": squared_sum,
        "absolute_error_sum": absolute_sum,
        "valid_count": valid.sum(dim=dims),
    }


def masked_channel_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    channel_weights: Sequence[float] | torch.Tensor = (1 / 3, 1 / 3, 1 / 3),
) -> torch.Tensor:
    """Weighted mean of each observed channel's valid-element mean error.

    Weights are numerical optimization weights, not risk-severity weights.
    Channels without usable targets or with zero weight are excluded, then
    remaining weights are normalized. An entirely empty effective loss raises.
    """
    totals = masked_channel_error_totals(pred, target, mask)
    try:
        weights = torch.as_tensor(channel_weights, dtype=pred.dtype, device=pred.device).detach()
    except (ValueError, TypeError, RuntimeError) as error:
        raise ValueError("channel_weights must be a one-dimensional numeric sequence") from error
    if weights.ndim != 1 or weights.shape[0] != pred.shape[-1]:
        raise ValueError(f"channel_weights must contain exactly {pred.shape[-1]} values")
    if not bool(torch.isfinite(weights).all().item()) or bool((weights < 0).any().item()):
        raise ValueError("channel_weights must be finite and nonnegative")
    observed = (totals["valid_count"] > 0) & (weights > 0)
    if not bool(observed.any().item()):
        raise ValueError("No observed target channel has positive weight")
    means = totals["squared_error_sum"] / totals["valid_count"].clamp_min(1).to(dtype=pred.dtype)
    return (means[observed] * weights[observed]).sum() / weights[observed].sum()
