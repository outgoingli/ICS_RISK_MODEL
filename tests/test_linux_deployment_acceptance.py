"""Fixture-only checks for deployment acceptance; no optimizer or real fitting."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

from tools import accept_linux_deployment as acceptance
from src.condition_risk_v3.engineering import build_common_facts
from src.condition_risk_v3.models import prepare_model_inputs
from test_condition_risk_v3_engineering import fixture


def synthetic_data():
    facts = build_common_facts(*fixture(), policy={"normalization": {"default": {"scale": 100}}})
    history = torch.zeros(61, 88)
    history[:, 2:5] = torch.tensor([0.44, 0.84, 0.18])
    history[:, 22:44] = 1
    history[:, 66:88] = 1
    prepared = prepare_model_inputs(facts, history)
    row = {key: prepared[key][0] for key in ("history", "current", "action")}
    row["K"] = {key: value[0] for key, value in prepared["K"].items()}
    row["future"] = history[-1, 2:5].expand(240, 3).clone()
    row["future_mask"] = torch.ones(240, 3)

    class FixtureData:
        instances = []
        def __init__(self, directory, history_seconds, **kwargs):
            self.directory, self.kwargs = directory, kwargs
            self.sample_inputs = prepared
            self.audit = {"fixture_only": True}
            self.trial_ids = {split: ["SYNTHETIC_" + split] for split in ("train", "validation", "test")}
            self.loaded = []
            self.__class__.instances.append(self)
        def load_split(self, name):
            self.loaded.append(name)
            return [row]
    return FixtureData


class LinuxAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.old_threads = torch.get_num_threads()
        self.old_deterministic = torch.are_deterministic_algorithms_enabled()
        torch.set_num_threads(1)
        self.config = json.loads((ROOT / "configs/condition_risk_v3_offline.json").read_text("utf-8"))
        self.config["training"]["cpu_threads"] = 1
        self.config["dataset_dir"] = "SYNTHETIC_ONLY"
        self.config["engineering_manifest"] = "fixture-map.json"
        self.config["engineering_manifest_sha256"] = "fixture-sha"

    def tearDown(self):
        torch.set_num_threads(self.old_threads)
        torch.use_deterministic_algorithms(self.old_deterministic)

    def test_cpu_complete_model_backward_reload_and_no_optimizer(self):
        data = synthetic_data()
        with mock.patch.object(acceptance, "resolve_config", return_value=self.config), \
             mock.patch.object(acceptance, "verify_inputs", return_value={"fixture": "unchanged"}), \
             mock.patch.object(acceptance, "code_fingerprints", return_value={"source": "fixed"}), \
             mock.patch.object(acceptance, "OfflineModelData", data), \
             mock.patch("torch.optim.AdamW", side_effect=AssertionError("optimizer forbidden")), \
             tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            report = acceptance.run_acceptance("synthetic-config.json", device="cpu", output=output)
            self.assertEqual(report["status"], "passed")
            self.assertFalse(report["gpu_verified"])
            self.assertFalse(report["training_executed"])
            self.assertFalse(report["optimizer_created"])
            self.assertFalse(report["parameters_updated"])
            self.assertFalse(report["test_predictions_executed"])
            self.assertTrue(report["autograd_backward_executed"])
            self.assertTrue(report["model_parameters_and_buffers_unchanged"])
            self.assertEqual(report["prediction_shape"], [1, 240, 3])
            self.assertEqual(report["reload_max_absolute_error"], 0)
            self.assertEqual(set(report["gradient_checks"]), {"GRU", "R_GCN", "prediction_head"})
            self.assertEqual(data.instances[0].kwargs["engineering_manifest"], "fixture-map.json")
            self.assertEqual(data.instances[0].loaded, ["validation", "test", "train"])
            self.assertEqual(json.loads(output.read_text("utf-8"))["status"], "passed")

    def test_cuda_unavailable_fails_without_cpu_fallback(self):
        with mock.patch.object(acceptance, "resolve_config", return_value=self.config), \
             mock.patch.object(acceptance, "verify_inputs", return_value={}), \
             mock.patch.object(acceptance, "code_fingerprints", return_value={}), \
             mock.patch("torch.cuda.is_available", return_value=False), \
             mock.patch.object(acceptance, "OfflineModelData") as data, \
             tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "failure.json"
            with self.assertRaisesRegex(RuntimeError, "no CPU fallback"):
                acceptance.run_acceptance("synthetic-config", device="cuda", output=output)
            data.assert_not_called()
            report = json.loads(output.read_text("utf-8"))
            self.assertEqual(report["status"], "failed")
            self.assertFalse(report["gpu_verified"])

    def test_existing_report_is_preserved_before_any_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "previous.json"
            output.write_text("previous", encoding="utf-8")
            with mock.patch.object(acceptance, "resolve_config") as read:
                with self.assertRaises(FileExistsError):
                    acceptance.run_acceptance("not-read", output=output)
                read.assert_not_called()
            self.assertEqual(output.read_text("utf-8"), "previous")

    def test_changed_original_input_fingerprint_fails_acceptance(self):
        data = synthetic_data()
        with mock.patch.object(acceptance, "resolve_config", return_value=self.config), \
             mock.patch.object(acceptance, "verify_inputs", side_effect=[{"fixture": "before"}, {"fixture": "after"}]), \
             mock.patch.object(acceptance, "code_fingerprints", return_value={}), \
             mock.patch.object(acceptance, "OfflineModelData", data):
            with self.assertRaisesRegex(AssertionError, "engineering facts changed"):
                acceptance.run_acceptance("synthetic-config", device="cpu")

    def test_non_m3_configuration_cannot_pass_graph_acceptance(self):
        config = copy.deepcopy(self.config)
        config["variant"] = "M1"
        with mock.patch.object(acceptance, "resolve_config", return_value=config):
            with self.assertRaisesRegex(ValueError, "complete M3"):
                acceptance.run_acceptance("synthetic-config", device="cpu")


if __name__ == "__main__":
    unittest.main()
