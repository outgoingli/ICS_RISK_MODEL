"""Synthetic forward/backward contracts only; no optimizer or real-data fit."""
from __future__ import annotations

import copy
import io
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

import torch

from src.condition_risk_v3.engineering import build_common_facts
from src.condition_risk_v3.models import prepare_model_inputs
from src.condition_risk_v3.offline_model import (
    build_offline_models, rebuild_offline_model, compute_offline_losses,
    physical_from_offline, OUTPUT_TRANSFORM,
)
from test_condition_risk_v3_engineering import fixture


class OfflineModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def setUp(self):
        torch.manual_seed(11)
        facts = build_common_facts(*fixture(), policy={"normalization": {"default": {"scale": 100}}})
        history = torch.zeros(11, 88)
        history[:, 2:5] = torch.tensor([0.448, 2690 / 3200, 0.18])
        history[:, 22:44] = 1
        history[:, 66:88] = 1
        self.batch = prepare_model_inputs(facts, history)
        self.batch["K"]["node_present"] = torch.ones_like(self.batch["K"]["node_values"][..., 0])
        self.batch["future"] = history[-1, 2:5].repeat(1, 240, 1)
        self.batch["future_mask"] = torch.ones(1, 240, 3)
        self.models, self.audit = build_offline_models(self.batch)

    def test_all_arms_output_shape_units_and_nonnegative_flow(self):
        for model in self.models.values():
            with torch.no_grad():
                output = model(self.batch)
            self.assertEqual(tuple(output.shape), (1, 240, 3))
            self.assertTrue(bool(torch.isfinite(output).all()))
            self.assertTrue(bool((output[..., 2] >= 0).all()))
            self.assertTrue(torch.allclose(physical_from_offline(output)[..., 0], output[..., 0] * 100))
        self.assertLessEqual(self.audit["relative_difference"], 0.10)
        self.assertFalse(self.audit["training_executed"])

    def test_zero_head_recovers_current_state_without_safety_clipping(self):
        model = self.models["M3"]
        with torch.no_grad():
            last = model.backbone.head.layers[-1]
            last.weight.zero_(); last.bias.zero_()
            output = model(self.batch)
        self.assertTrue(torch.allclose(output, self.batch["future"], atol=1e-7))
        high = copy.deepcopy(self.batch)
        high["history"][:, -1, 2] = 0.461
        high["current"] = high["history"][:, -1]
        with torch.no_grad():
            output = physical_from_offline(model(high))
        self.assertTrue(bool((output[..., 0] > 46).all()))
        self.assertFalse(OUTPUT_TRANSFORM["safety_boundary_clipping"])

    def test_dual_loss_backward_reaches_history_graph_request_and_head(self):
        model = self.models["M3"]
        losses = compute_offline_losses(model(self.batch), self.batch)
        losses["total"].backward()
        for name in ("backbone.history_encoder.weight_ih_l0",
                     "backbone.engineering_encoder.layers.0.relation_weight",
                     "backbone.head.layers.0.weight", "backbone.head.layers.2.weight"):
            grad = dict(model.named_parameters())[name].grad
            self.assertIsNotNone(grad, name)
            self.assertGreater(float(grad.abs().sum()), 0, name)
        # Candidate request is consumed by the common fusion head.
        changed = dict(self.batch, action=self.batch["action"].clone())
        changed["action"][:, 1] += 0.1
        with torch.no_grad():
            self.assertFalse(torch.equal(model(changed), model(self.batch)))

    def test_masked_targets_and_scores_cannot_change_training_loss(self):
        batch = copy.deepcopy(self.batch)
        batch["future_mask"][:, :15, 0] = 0
        output = self.models["M3"](batch)
        a = compute_offline_losses(output, batch)
        batch["future"][:, :15, 0] = float("nan")
        batch["cci_components"] = torch.full((1, 3), 100.0)
        batch["constraint_labels"] = torch.ones(1, 4)
        b = compute_offline_losses(output, batch)
        self.assertTrue(torch.equal(a["total"], b["total"]))
        self.assertEqual(a["summary_mask"].tolist(), [[False, False, True, True]])
        no_future = {k: v for k, v in batch.items() if k not in ("future", "future_mask", "cci_components", "constraint_labels")}
        with torch.no_grad():
            self.assertTrue(torch.equal(self.models["M3"](batch), self.models["M3"](no_future)))

    def test_absent_nodes_do_not_send_bias_messages_or_affect_pooling(self):
        encoder = self.models["M3"].backbone.engineering_encoder
        original = {k: v.clone() for k, v in self.batch["K"].items()}
        original["node_present"][:, 0] = 0
        changed = {k: v.clone() for k, v in original.items()}
        changed["node_values"][:, 0, :] = 999
        changed["node_type"][:, 0] = 0
        changed["node_unit"][:, 0] = 0
        changed["node_role"][:, 0] = 0
        with torch.no_grad():
            self.assertTrue(torch.equal(encoder(original), encoder(changed)))
        invalid = dict(original, node_present=torch.zeros_like(original["node_present"]))
        with self.assertRaises(ValueError):
            encoder(invalid)

    def test_rebuild_and_weights_only_reload_are_bitwise_identical(self):
        metadata = json.loads(json.dumps(self.audit["model_metadata"]))
        for variant in ("M1", "M2", "M3"):
            original = self.models[variant].eval()
            blob = io.BytesIO()
            torch.save(original.state_dict(), blob)
            blob.seek(0)
            clone = rebuild_offline_model(metadata, variant).eval()
            clone.load_state_dict(torch.load(blob, weights_only=True))
            with torch.no_grad():
                self.assertTrue(torch.equal(original(self.batch), clone(self.batch)), variant)
        metadata["target_scale"][0] = 1
        with self.assertRaises(ValueError):
            rebuild_offline_model(metadata)

    def test_reject_old_action_shape_and_unknown_current_anchor(self):
        bad = dict(self.batch, action=self.batch["action"][:, :2])
        with self.assertRaises(ValueError):
            self.models["M3"](bad)
        bad = copy.deepcopy(self.batch)
        bad["history"][:, -1, 24] = 0
        bad["current"] = bad["history"][:, -1]
        with self.assertRaises(ValueError):
            self.models["M3"](bad)


if __name__ == "__main__":
    unittest.main()
