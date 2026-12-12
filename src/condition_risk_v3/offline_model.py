"""Training-ready M0--M3 models for the frozen, target-aware offline dataset.

Only this module adds a common residual/nonnegative-output interpretation to
the previously construction-only networks.  No fit, optimizer, network access
or artifact writes occur on import or construction.  CCI remains external.
"""
from __future__ import annotations

import copy
from dataclasses import asdict

import torch
from torch import nn
from torch.nn import functional as F

from .models import (
    ModelConfig, M0CurrentMLP, M1HistoryGRU, M2FlatEngineeringGRU,
    M3GraphEngineeringGRU, build_capacity_matched_models,
    count_trainable_parameters, GraphEngineeringEncoder,
)
from src.trajectory_v2.losses import compute_losses


TARGET_MEAN = (0.0, 0.0, 0.0)
TARGET_SCALE = (100.0, 3200.0, 500.0)
ACTION_SIZE = 9
HISTORY_SIZE = 88
MODEL_SCHEMA = "offline-condition-trajectory-model-v1"
OUTPUT_TRANSFORM = {
    "schema": "common-current-anchored-trajectory-v1",
    "level_pressure_residual_scale": 0.02,
    "flow_floor_normalized": 1e-6,
    "level_pressure": "current normalized value + 0.02 * head output",
    "flow": "softplus(inverse_softplus(max(current normalized flow,1e-6)) + head output)",
    "safety_boundary_clipping": False,
    "score_head": False,
}

_CLASSES = {"M0": M0CurrentMLP, "M1": M1HistoryGRU,
            "M2": M2FlatEngineeringGRU, "M3": M3GraphEngineeringGRU}


class OfflineGraphEngineeringEncoder(GraphEngineeringEncoder):
    """Ignore train-union nodes absent from this historical graph version."""
    def forward(self, k):
        present = k.get("node_present")
        if present is None:
            present = torch.ones_like(k["node_values"][..., 0])
        if present.shape != k["node_values"].shape[:2] or not bool(((present == 0) | (present == 1)).all()):
            raise ValueError("node_present must be a binary [batch,nodes] mask")
        present = present.to(dtype=k["node_values"].dtype).unsqueeze(-1)
        if not bool((present.sum(dim=1) > 0).all()):
            raise ValueError("each graph needs at least one observed structural node")
        # An edge cannot carry a message through a node absent in this version.
        edge_mask = []
        for b in range(present.shape[0]):
            source, target = k["edge_index"][b]
            edge_mask.append(present[b, source, 0] * present[b, target, 0])
        edge_mask = torch.stack(edge_mask)
        attrs = k["edge_attr"].clone()
        attrs[..., 0] = attrs[..., 0] * edge_mask
        active_k = dict(k, edge_attr=attrs)
        h = F.relu(self.node_projection(self.nodes(k))) * present
        for layer in self.layers:
            h = layer(h, active_k) * present
        target_mask = k["node_values"][:, :, 8:9] * present
        target = (h * target_mask).sum(1) / target_mask.sum(1).clamp_min(1)
        mean = (h * present).sum(1) / present.sum(1).clamp_min(1)
        pooled = 0.5 * (mean + target)
        return self.output(torch.cat((pooled, self.side(k["side_values"])), dim=-1))


def physical_from_offline(prediction: torch.Tensor) -> torch.Tensor:
    """Decode only fixed engineering scales; no split-fitted statistics."""
    if prediction.ndim != 3 or tuple(prediction.shape[1:]) != (240, 3):
        raise ValueError("offline prediction must have [batch,240,3] shape")
    return prediction * prediction.new_tensor(TARGET_SCALE)


class OfflineTrajectoryModel(nn.Module):
    """Common output transform, with the same trainable capacity in each arm.

    Current roles are the original 22-column role order: liquid level at2,
    pressure at3, and product/outlet flow at4.  Their current masks must be
    present.  Future observations, labels and scores are never read here.
    The flow floor is a numerical positive floor, not a physical safety rule.
    """
    def __init__(self, backbone: nn.Module):
        super().__init__()
        if backbone.dims["input_size"] != HISTORY_SIZE or backbone.dims["action_size"] != ACTION_SIZE:
            raise ValueError("new models require 88 history columns and target-aware action[9]")
        if isinstance(backbone, M3GraphEngineeringGRU):
            encoder = OfflineGraphEngineeringEncoder(backbone.dims, backbone.config)
            encoder.load_state_dict(backbone.engineering_encoder.state_dict())
            backbone.engineering_encoder = encoder
        self.backbone = backbone
        self.variant = backbone.variant
        self.dims = dict(backbone.dims)
        self.config = backbone.config
        self.loss_contract = copy.deepcopy(backbone.loss_contract)
        self.loss_contract.update({"implementation": "offline_model.compute_offline_losses",
                                   "output_transform": copy.deepcopy(OUTPUT_TRANSFORM),
                                   "target_mean": list(TARGET_MEAN),
                                   "target_scale": list(TARGET_SCALE)})

    def forward(self, batch):
        history, current, action = batch["history"], batch["current"], batch["action"]
        if history.ndim != 3 or history.shape[-1] != HISTORY_SIZE or history.shape[1] < 1:
            raise ValueError("history must have [batch,time,88] shape")
        if current.shape != (history.shape[0], HISTORY_SIZE) or action.shape != (history.shape[0], ACTION_SIZE):
            raise ValueError("current/action batch shape does not match history")
        if not torch.equal(current, history[:, -1]):
            raise ValueError("current must be the last predecision history row")
        if not bool(torch.isfinite(history).all()) or not bool(torch.isfinite(action).all()):
            raise ValueError("history/action must be finite after masking")
        if not bool((current[:, 24:27] == 1).all()):
            raise ValueError("current liquid level, pressure and outlet flow must be observed")
        if bool((current[:, 4] < 0).any()):
            raise ValueError("current observed outlet flow cannot be negative")
        raw = self.backbone(batch)
        anchor = current[:, 2:5].unsqueeze(1)
        level_pressure = anchor[..., :2] + OUTPUT_TRANSFORM["level_pressure_residual_scale"] * raw[..., :2]
        flow = anchor[..., 2].clamp_min(OUTPUT_TRANSFORM["flow_floor_normalized"])
        # z + log(-expm1(-z)) is stable inverse softplus for z>0.
        flow_latent = flow + torch.log(-torch.expm1(-flow))
        flow_output = F.softplus(flow_latent + raw[..., 2])
        output = torch.cat((level_pressure, flow_output.unsqueeze(-1)), dim=-1)
        if not bool(torch.isfinite(output).all()):
            raise FloatingPointError("nonfinite offline trajectory output")
        return output


def build_offline_models(sample_inputs, config=None):
    """Return all comparison arms and a serializable audit/reload contract."""
    if config is None:
        config = ModelConfig()
    elif isinstance(config, dict):
        config = ModelConfig(**config)
    if not isinstance(config, ModelConfig):
        raise TypeError("config must be ModelConfig or its field dictionary")
    backbones, audit = build_capacity_matched_models(sample_inputs, config)
    arms = {name: OfflineTrajectoryModel(backbone) for name, backbone in backbones.items()}
    metadata = {
        "schema": MODEL_SCHEMA,
        "target_mean": list(TARGET_MEAN), "target_scale": list(TARGET_SCALE),
        "output_transform": copy.deepcopy(OUTPUT_TRANSFORM),
        "arms": {name: {"dims": copy.deepcopy(model.dims), "config": asdict(model.config),
                        "parameter_count": count_trainable_parameters(model)} for name, model in arms.items()},
    }
    audit = copy.deepcopy(audit)
    audit.update({"scope": "construction and capacity only; no performance claim",
                  "training_executed": False, "model_metadata": metadata,
                  "output_transform": copy.deepcopy(OUTPUT_TRANSFORM)})
    return arms, audit


def rebuild_offline_model(metadata, variant="M3"):
    """Recreate architecture for loading an explicitly supplied state_dict.

    The caller must verify checkpoint/data provenance and load the state; this
    function does not deserialize executable files or touch the filesystem.
    """
    if metadata.get("schema") != MODEL_SCHEMA or metadata.get("output_transform") != OUTPUT_TRANSFORM:
        raise ValueError("unsupported or modified offline model contract")
    if metadata.get("target_mean") != list(TARGET_MEAN) or metadata.get("target_scale") != list(TARGET_SCALE):
        raise ValueError("offline model target units/scaling changed")
    if variant not in _CLASSES or variant not in metadata.get("arms", {}):
        raise ValueError("variant must name a saved M0/M1/M2/M3 arm")
    arm = metadata["arms"][variant]
    model = OfflineTrajectoryModel(_CLASSES[variant](arm["dims"], ModelConfig(**arm["config"])))
    if count_trainable_parameters(model) != arm["parameter_count"]:
        raise ValueError("reloaded model parameter count differs from saved contract")
    return model


def compute_offline_losses(prediction, batch, lambda_summary=1.0,
                           channel_weights=(1 / 3, 1 / 3, 1 / 3),
                           summary_scales=(2.0, 2.0, 10.0, 3.0)):
    """Same masked dual loss for every arm; masks never imply satisfaction.

    Summary supervision is derived from half-second means.  Native high-rate
    violations/CCI are separate evaluation truth, not inputs to this loss.
    """
    return compute_losses(prediction, batch["future"], batch["future_mask"],
                          TARGET_MEAN, TARGET_SCALE, lambda_summary,
                          summary_scales=summary_scales, channel_weights=channel_weights)
