"""V2 trajectory model with a nonnegative flow output in physical units.

The trainable architecture and the two-input whitelist are identical to V1.
Only the output parameterization changes: the third raw head value becomes a
physical outlet flow through Softplus, then is normalized for trajectory loss.
Direct physical outputs must be archived: an FP32 normalized round trip can
introduce small cancellation errors near zero even though the actual flow
parameterization is nonnegative. No prediction is clipped here.
"""
from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import torch
from torch.nn import functional as F

from src.trajectory.model import TrajectoryModel as _V1TrajectoryModel


__all__ = ["TrajectoryModel", "physical_from_normalized"]


def _scale_vectors(
    values: torch.Tensor,
    y_mean: Sequence[float] | torch.Tensor,
    y_scale: Sequence[float] | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate saved engineering-unit scalers without fitting any statistics."""
    if not isinstance(values, torch.Tensor) or not torch.is_floating_point(values):
        raise TypeError("values must be a floating-point Tensor")
    if values.ndim < 1 or values.shape[-1] != 3:
        raise ValueError("Three target channels are required")
    try:
        mean = torch.as_tensor(y_mean, dtype=torch.float64, device=values.device).detach()
        scale = torch.as_tensor(y_scale, dtype=torch.float64, device=values.device).detach()
    except (ValueError, TypeError, RuntimeError) as error:
        raise ValueError("y_mean and y_scale must each contain three finite numbers") from error
    if mean.shape != (3,) or scale.shape != (3,):
        raise ValueError("y_mean and y_scale must each contain exactly three values")
    if not bool(torch.isfinite(mean).all()) or not bool(torch.isfinite(scale).all()):
        raise ValueError("Target scalers must be finite")
    if not bool((scale > 0).all()):
        raise ValueError("Every target scale must be positive")
    return mean, scale


def physical_from_normalized(
    values: torch.Tensor,
    y_mean: Sequence[float] | torch.Tensor,
    y_scale: Sequence[float] | torch.Tensor,
) -> torch.Tensor:
    """Decode normalized values in FP64, without clipping or output constraints.

    This helper is useful for targets and numerical diagnostics. Archive the
    direct physical tensor returned by ``forward_with_physical`` for model
    predictions; decoding its FP32 normalized counterpart is not bitwise equal.
    """
    mean, scale = _scale_vectors(values, y_mean, y_scale)
    return values.to(dtype=torch.float64) * scale + mean


class TrajectoryModel(_V1TrajectoryModel):
    """Same GRU/fusion/head size as V1; flow is nonnegative in physical space."""

    def __init__(
        self,
        variant: str = "history_action_semantics",
        input_size: int = 88,
        hidden_size: int = 32,
        sequence_length: int = 11,
        horizon: int = 240,
        channels: int = 3,
        *,
        y_mean: Sequence[float],
        y_scale: Sequence[float],
        flow_scale: float = 100.0,
    ) -> None:
        if channels != 3:
            raise ValueError("V2 physical parameterization requires level, pressure and flow")
        super().__init__(variant, input_size, hidden_size, sequence_length, horizon, channels)
        mean, scale = _scale_vectors(torch.empty(3), y_mean, y_scale)
        if isinstance(flow_scale, bool):
            raise ValueError("flow_scale must be a positive finite engineering scale")
        try:
            flow_value = float(flow_scale)
        except (ValueError, TypeError, OverflowError) as error:
            raise ValueError("flow_scale must be a positive finite engineering scale") from error
        if not math.isfinite(flow_value) or flow_value <= 0:
            raise ValueError("flow_scale must be a positive finite engineering scale")
        self.register_buffer("y_mean", mean.clone())
        self.register_buffer("y_scale", scale.clone())
        self.register_buffer("flow_scale", torch.tensor(flow_value, dtype=torch.float64))

    def config(self) -> dict[str, Any]:
        """All constructor values, including unchanged saved target scalers."""
        result = super().config()
        result.update(
            y_mean=self.y_mean.detach().cpu().tolist(),
            y_scale=self.y_scale.detach().cpu().tolist(),
            flow_scale=float(self.flow_scale.detach().cpu()),
        )
        return result

    def forward_with_physical(
        self,
        GRU_input: torch.Tensor,
        fusion_side_input: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One forward pass returns normalized FP32 and direct physical FP64.

        Level and pressure retain V1's linear normalized head. Outlet flow uses
        an unbounded-above physical Softplus; no task requirement is imposed as
        an output limit. In particular, real task violations remain expressible.
        """
        raw = super().forward(GRU_input, fusion_side_input)
        physical_lp = raw[..., :2].to(dtype=torch.float64) * self.y_scale[:2] + self.y_mean[:2]
        physical_flow = self.flow_scale * F.softplus(raw[..., 2:3].to(dtype=torch.float64))
        physical = torch.cat((physical_lp, physical_flow), dim=-1)
        normalized_flow = ((physical_flow - self.y_mean[2]) / self.y_scale[2]).to(dtype=raw.dtype)
        normalized = torch.cat((raw[..., :2], normalized_flow), dim=-1)
        return normalized, physical

    def forward(
        self,
        GRU_input: torch.Tensor,
        fusion_side_input: torch.Tensor,
    ) -> torch.Tensor:
        return self.forward_with_physical(GRU_input, fusion_side_input)[0]

    def predict_physical(
        self,
        GRU_input: torch.Tensor,
        fusion_side_input: torch.Tensor,
    ) -> torch.Tensor:
        return self.forward_with_physical(GRU_input, fusion_side_input)[1]
