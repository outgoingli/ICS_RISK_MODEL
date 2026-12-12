"""Check the portable full M3 model without fitting or held-out prediction.

The script uses a small TRAIN-only batch for autograd checks. It creates no
optimizer, performs no parameter update and writes no model checkpoint. CUDA
mode is strict: an unavailable or failing GPU never falls back to CPU.
"""
from __future__ import annotations

import os

# Configure deterministic CUDA linear algebra before any torch import/init.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import platform
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import numpy as np
import torch

from src.condition_risk_v3.models import ModelConfig, count_trainable_parameters
from src.condition_risk_v3.offline_data import OfflineModelData, collate_model_rows
from src.condition_risk_v3.offline_model import (
    build_offline_models, compute_offline_losses, rebuild_offline_model,
)
from src.condition_risk_v3.offline_runner import (
    resolve_config, verify_inputs, code_fingerprints, move, network_inputs, seed_all,
)


def _write_report(path, report):
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _gradient_audit(model):
    """Require finite gradients and a nonzero active gradient in each branch."""
    prefixes = {
        "GRU": "backbone.history_encoder.",
        "R_GCN": "backbone.engineering_encoder.layers.",
        "prediction_head": "backbone.head.",
    }
    result = {}
    for label, prefix in prefixes.items():
        parameters = [(name, parameter) for name, parameter in model.named_parameters()
                      if name.startswith(prefix) and parameter.requires_grad]
        if not parameters:
            raise ValueError("missing expected trainable branch: " + label)
        gradients = [(name, parameter.grad) for name, parameter in parameters
                     if parameter.grad is not None]
        if not gradients:
            raise ValueError("autograd did not reach branch: " + label)
        if not all(bool(torch.isfinite(gradient).all()) for _, gradient in gradients):
            raise FloatingPointError("nonfinite gradient in branch: " + label)
        active = sum(bool(torch.count_nonzero(gradient)) for _, gradient in gradients)
        if active == 0:
            raise ValueError("all gradients are zero in branch: " + label)
        result[label] = {
            "parameters_with_gradient": len(gradients),
            "parameters_with_nonzero_gradient": active,
            "all_existing_gradients_finite": True,
        }
    # Reject nonfinite gradients anywhere, including graph node/side encoders.
    for name, parameter in model.named_parameters():
        if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all()):
            raise FloatingPointError("nonfinite gradient: " + name)
    return result


def _unchanged_state(model, before):
    after = model.state_dict()
    return set(after) == set(before) and all(
        torch.equal(before[name], after[name].detach().cpu()) for name in before
    )


def run_acceptance(config_path, device="cuda", output=None, batch_size=2):
    """Return a JSON-compatible acceptance report; write success/failure if asked.

    CPU mode is for a local portable-layout check and can never set
    ``gpu_verified``. No model performance is estimated from random weights.
    """
    if output is not None and Path(output).exists():
        raise FileExistsError("preserve the existing acceptance report: " + str(output))
    report = {
        "schema": "portable-full-model-acceptance-v1",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "config": str(Path(config_path).resolve()),
        "requested_device": device,
        "status": "running",
        "gpu_verified": False,
        "training_executed": False,
        "optimizer_created": False,
        "parameters_updated": False,
        "collection_executed": False,
        "validation_predictions_executed": False,
        "test_predictions_executed": False,
        "checkpoint_written": False,
        "performance_metrics": None,
        "scope": "full-model deployment/autograd checks with random weights; not training results",
    }
    try:
        if device not in ("cuda", "cpu"):
            raise ValueError("device must be exactly cuda or cpu")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        cfg = resolve_config(config_path)
        if cfg["variant"] != "M3":
            raise ValueError("this acceptance verifies the complete M3 GRU/R-GCN model")
        before_inputs = verify_inputs(cfg)
        report["input_fingerprints"] = before_inputs
        report["code_fingerprints"] = code_fingerprints()
        report["environment"] = {
            "python": sys.version,
            "python_executable": sys.executable,
            "platform": platform.platform(),
            "numpy": str(np.__version__),
            "torch": str(torch.__version__),
            "torch_cuda_build": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "cuda_available": torch.cuda.is_available(),
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "reference_server_stack": "Python3.12 / NumPy2.1.2 / PyTorch2.7.1+cu128",
        }
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; no CPU fallback")
        selected_device = torch.device(device)
        report["actual_device"] = str(selected_device)
        if device == "cuda":
            report["environment"].update({
                "gpu_name": torch.cuda.get_device_name(0),
                "gpu_compute_capability": list(torch.cuda.get_device_capability(0)),
                "compiled_gpu_architectures": torch.cuda.get_arch_list(),
            })
        data_kwargs = {}
        if cfg.get("engineering_manifest") is not None:
            data_kwargs = {
                "engineering_manifest": cfg["engineering_manifest"],
                "engineering_manifest_sha256": cfg.get("engineering_manifest_sha256"),
            }
        data = OfflineModelData(cfg["dataset_dir"], history_seconds=cfg["history_seconds"], **data_kwargs)
        # All held-out schemas are checked against the training-frozen layout;
        # no held-out forward pass or label-driven layout adaptation occurs.
        data.load_split("validation")
        data.load_split("test")
        rows = data.load_split("train")[:batch_size]
        if not rows:
            raise ValueError("no training rows for model deployment check")
        seed_all(cfg["training"]["seed"], cfg["training"])
        models, audit = build_offline_models(data.sample_inputs, ModelConfig(**cfg["model"]))
        model = models["M3"].to(selected_device)
        batch = move(collate_model_rows(rows), selected_device)
        expected_shape = (len(rows), 240, 3)
        report["input_shapes"] = {key: list(batch[key].shape) for key in ("history", "current", "action")}
        report["sample_trial_ids"] = data.trial_ids["train"][:len(rows)]
        report["data_audit"] = data.audit
        report["model_audit"] = audit
        report["parameter_count"] = count_trainable_parameters(model)
        before_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        model.train()
        model.zero_grad(set_to_none=True)
        prediction = model(network_inputs(batch))
        if tuple(prediction.shape) != expected_shape or not bool(torch.isfinite(prediction).all()):
            raise ValueError("invalid complete-model prediction shape or values")
        losses = compute_offline_losses(prediction, batch, lambda_summary=cfg["training"]["lambda_summary"])
        if not bool(torch.isfinite(losses["total"])):
            raise FloatingPointError("nonfinite full-model dual loss")
        losses["total"].backward()
        if device == "cuda":
            torch.cuda.synchronize()
        report["gradient_checks"] = _gradient_audit(model)
        report["autograd_backward_executed"] = True
        report["prediction_shape"] = list(prediction.shape)
        report["finite_dual_loss"] = True
        if not _unchanged_state(model, before_state):
            raise AssertionError("model parameter/buffer state changed during no-update check")
        model.eval()
        with torch.no_grad():
            first = model(network_inputs(batch))
            repeat = model(network_inputs(batch))
        if not torch.equal(first, repeat):
            raise AssertionError("deterministic complete-model inference was not bitwise repeatable")
        # Serialize state in memory only. There is no model checkpoint file.
        memory = io.BytesIO()
        torch.save(before_state, memory)
        memory.seek(0)
        rebuilt = rebuild_offline_model(audit["model_metadata"], "M3").to(selected_device).eval()
        rebuilt.load_state_dict(torch.load(memory, map_location="cpu", weights_only=True))
        with torch.no_grad():
            loaded_prediction = rebuilt(network_inputs(batch))
        if device == "cuda":
            torch.cuda.synchronize()
        reload_error = float((first - loaded_prediction).abs().max().detach().cpu())
        if not torch.equal(first, loaded_prediction):
            raise AssertionError("in-memory reload changed complete-model predictions")
        if not _unchanged_state(model, before_state):
            raise AssertionError("model state changed during reload checks")
        if verify_inputs(cfg) != before_inputs:
            raise AssertionError("original dataset or per-trial engineering facts changed")
        report.update({
            "status": "passed",
            "gpu_verified": device == "cuda",
            "deterministic_repeat_bitwise_equal": True,
            "reload_bitwise_equal": True,
            "reload_max_absolute_error": reload_error,
            "model_parameters_and_buffers_unchanged": True,
            "input_fingerprints_unchanged": True,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "cpu_scope_note": "CPU check does not verify CUDA" if device == "cpu" else None,
        })
    except Exception as exc:
        report.update({"status": "failed", "gpu_verified": False,
                       "error_type": type(exc).__name__, "error": str(exc),
                       "finished_utc": datetime.now(timezone.utc).isoformat()})
        _write_report(output, report)
        raise
    _write_report(output, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT / "configs/condition_risk_v3_linux_cuda.json")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    output = args.output or PROJECT / "outputs" / ("linux_model_acceptance_" +
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + ".json")
    report = run_acceptance(args.config, args.device, output, args.batch_size)
    print(json.dumps({"status": report["status"], "device": report["actual_device"],
                      "gpu_verified": report["gpu_verified"], "training_executed": False,
                      "parameters_updated": False, "report": str(output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
