"""Single-direction GRU model for offline, direct multi-horizon prediction.

The two arguments are the complete model-input whitelist. Targets, outcomes,
future measurements and entire dataset dictionaries are never accepted here.
"""
from __future__ import annotations

from typing import Any

import torch
from torch import nn


__all__ = ["TrajectoryModel"]


class TrajectoryModel(nn.Module):
    """Encode the shared history/current snapshot and predict all future bins.

    ``history_action`` uses side values ``[a, a_mask]`` (four columns).
    ``history_action_semantics`` adds ``[s, s_mask]`` (ten columns total).
    The caller supplies already normalized values and their quality features.
    Output is in the same normalized coordinates as the training target.
    """

    VARIANTS = {"history_action": 4, "history_action_semantics": 10}

    def __init__(
        self,
        variant: str = "history_action_semantics",
        input_size: int = 88,
        hidden_size: int = 32,
        sequence_length: int = 11,
        horizon: int = 240,
        channels: int = 3,
    ) -> None:
        super().__init__()
        if variant not in self.VARIANTS:
            raise ValueError(f"Unknown model variant {variant!r}; choose {sorted(self.VARIANTS)}")
        for name, value in {
            "input_size": input_size,
            "hidden_size": hidden_size,
            "sequence_length": sequence_length,
            "horizon": horizon,
            "channels": channels,
        }.items():
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self.variant = variant
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.sequence_length = sequence_length
        self.horizon = horizon
        self.channels = channels
        self.fusion_side_size = self.VARIANTS[variant]
        self.fusion_input_size = hidden_size + self.fusion_side_size
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
            dropout=0.0,
        )
        self.fusion = nn.Sequential(
            nn.Linear(self.fusion_input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
        )
        self.head = nn.Linear(32, horizon * channels)

    def config(self) -> dict[str, Any]:
        """Return constructor arguments, suitable for checkpoint reconstruction."""
        return {
            "variant": self.variant,
            "input_size": self.input_size,
            "hidden_size": self.hidden_size,
            "sequence_length": self.sequence_length,
            "horizon": self.horizon,
            "channels": self.channels,
        }

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def forward(
        self,
        GRU_input: torch.Tensor,
        fusion_side_input: torch.Tensor,
    ) -> torch.Tensor:
        """Predict ``[batch, horizon, channels]`` from explicitly named inputs."""
        if not isinstance(GRU_input, torch.Tensor) or not isinstance(fusion_side_input, torch.Tensor):
            raise TypeError("Model inputs must be two torch.Tensor objects, never a dataset dictionary")
        if GRU_input.ndim != 3:
            raise ValueError("GRU_input must have shape [batch, sequence_length, input_size]")
        batch = GRU_input.shape[0]
        if batch <= 0 or tuple(GRU_input.shape[1:]) != (self.sequence_length, self.input_size):
            raise ValueError(
                f"GRU_input must have nonempty shape [batch,{self.sequence_length},{self.input_size}], "
                f"got {tuple(GRU_input.shape)}"
            )
        if tuple(fusion_side_input.shape) != (batch, self.fusion_side_size):
            raise ValueError(
                f"fusion_side_input for {self.variant!r} must have shape "
                f"[{batch},{self.fusion_side_size}], got {tuple(fusion_side_input.shape)}"
            )
        parameter = next(self.parameters())
        for name, value in (("GRU_input", GRU_input), ("fusion_side_input", fusion_side_input)):
            if not torch.is_floating_point(value):
                raise TypeError(f"{name} must contain floating-point normalized features")
            if value.device != parameter.device:
                raise ValueError(f"{name} device {value.device} differs from model device {parameter.device}")
            if value.dtype != parameter.dtype:
                raise ValueError(f"{name} dtype {value.dtype} differs from model dtype {parameter.dtype}")
            if not bool(torch.isfinite(value).all().item()):
                raise ValueError(f"{name} contains nonfinite model-input values")
        _, state = self.gru(GRU_input)
        fused = torch.cat((state[-1], fusion_side_input), dim=-1)
        return self.head(self.fusion(fused)).reshape(batch, self.horizon, self.channels)
