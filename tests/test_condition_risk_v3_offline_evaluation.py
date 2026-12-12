"""Offline known answers; these arrays are test fixtures, not collected trials."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.condition_risk_v3.offline_evaluation import (
    CONSTRAINTS, PHYSICAL_SCALES, evaluate_predictions, predicted_consequences,
)


def fixture_trajectory(*, episodic=False, dtype=np.float64):
    """Synthetic half-second interval means covering exactly [0,120)."""
    physical = np.tile([44., 2999., 84. if episodic else 90.], (240, 1))
    if episodic:
        physical[40:52, 0] = 46.4  # [20,26), six seconds
        physical[140:146, 1] = 3000.  # [70,73), three seconds, zero excess
    else:
        physical[:120, 0] = 42.
        physical[120:, 0] = 46.
    return (physical / np.asarray(PHYSICAL_SCALES)).astype(dtype)


def archived_fixture(trial_id="fixture", *, violated=False):
    """Hand-written native-rate outcomes, independent of evaluator functions."""
    constraints = {}
    for name in CONSTRAINTS[:3]:
        constraints[name] = {
            "known": True, "violated": bool(violated and name == "level_upper"),
            "observed_violated": bool(violated and name == "level_upper"),
            "duration_seconds": 21.448995000101 if violated and name == "level_upper" else 0.,
            "peak_excess": .025798112387143 if violated and name == "level_upper" else 0.,
            "first_observed_violation_seconds": 24.759472037561 if violated and name == "level_upper" else None,
        }
    constraints["F4_conditional"] = {"known": True, "violated": False, "quantity_kmol": 3.}
    return {
        "trial_id": trial_id,
        "violation_label": [0, int(violated), 0, 0], "violation_known_mask": [1, 1, 1, 1],
        "constraints_original": constraints,
        "scores_original": {
            "components": {"level": 17.874162500084164 if violated else 0., "pressure": 0., "F4_conditional": 0.},
            "confirmed_component_max": 17.874162500084164 if violated else 0.,
            "confirmed_components_complete": True,
            "full_task_score": None,
        },
    }


class OfflineEvaluationTests(unittest.TestCase):
    def test_endpoint_complete_window_and_quantity_known_answer(self):
        y = fixture_trajectory()
        result = evaluate_predictions(y[None], y[None], np.ones((1, 240, 3)))
        estimate = result["per_trial"][0]["prediction"]
        for name in CONSTRAINTS[:3]:
            self.assertFalse(estimate["constraints"][name]["violated"])
            self.assertEqual(estimate["constraints"][name]["duration_seconds"], 0.)
        self.assertEqual(estimate["constraints"]["F4_conditional"]["quantity_kmol"], 3.)
        self.assertEqual(estimate["constraints"]["F4_conditional"]["mean_flow_kmol_h"], 90.)
        self.assertEqual(estimate["scores"]["components"], {"level": 0., "pressure": 0., "F4_conditional": 0.})
        self.assertIsNone(estimate["scores"]["full_task_score"])
        self.assertFalse(result["contract"]["formal_delivery_known"])

    def test_float32_endpoint_decoding_does_not_manufacture_violation(self):
        y = fixture_trajectory(dtype=np.float32)
        result = evaluate_predictions(y[None], y[None], np.ones((1, 240, 3)))
        constraints = result["per_trial"][0]["prediction"]["constraints"]
        self.assertFalse(constraints["level_lower"]["violated"])
        self.assertFalse(constraints["level_upper"]["violated"])
        self.assertEqual(constraints["F4_conditional"]["quantity_kmol"], 3.)

    def test_episodic_duration_peak_first_bin_and_hour_to_quantity(self):
        y = fixture_trajectory(episodic=True)
        result = evaluate_predictions(y[None], y[None], np.ones((1, 240, 3)))
        outcome = result["per_trial"][0]["prediction"]
        level = outcome["constraints"]["level_upper"]
        pressure = outcome["constraints"]["pressure"]
        flow = outcome["constraints"]["F4_conditional"]
        self.assertEqual(level["first_violation_interval_seconds"], [20., 20.5])
        self.assertEqual(level["duration_seconds"], 6.)
        self.assertAlmostEqual(level["peak_excess"], .4)
        self.assertEqual(pressure["first_violation_interval_seconds"], [70., 70.5])
        self.assertEqual(pressure["duration_seconds"], 3.)
        self.assertTrue(pressure["violated"])
        self.assertEqual(pressure["peak_excess"], 0.)
        self.assertAlmostEqual(flow["quantity_kmol"], 2.8)
        self.assertAlmostEqual(flow["shortfall_kmol"], .2)
        self.assertEqual(outcome["scores"]["components"]["level"], 5.)
        self.assertEqual(outcome["scores"]["components"]["pressure"], 2.5)
        self.assertAlmostEqual(outcome["scores"]["components"]["F4_conditional"], 100 / 15)

    def test_missing_liquid_flow_preserves_observed_event_not_whole_integral(self):
        y = fixture_trajectory(episodic=True)
        mask = np.ones((1, 240, 3))
        mask[0, 60:70, 0] = 0
        mask[0, 60:70, 2] = 0
        y[60:70, [0, 2]] = np.nan
        result = evaluate_predictions(y[None], y[None], mask)
        outcome = result["per_trial"][0]["prediction"]
        liquid = outcome["constraints"]["level_upper"]
        self.assertTrue(liquid["violated"])
        self.assertEqual(liquid["observed_supported_duration_seconds"], 6.)
        self.assertIsNone(liquid["duration_seconds"])
        self.assertIsNone(liquid["peak_excess"])
        self.assertIsNone(outcome["constraints"]["F4_conditional"]["quantity_kmol"])
        self.assertIsNone(outcome["scores"]["components"]["F4_conditional"])
        self.assertEqual(outcome["constraints"]["pressure"]["duration_seconds"], 3.)
        self.assertEqual(outcome["scores"]["confirmed_component_max"], 2.5)
        self.assertFalse(outcome["scores"]["confirmed_components_complete"])
        self.assertIsNone(outcome["scores"]["conditional_index"])
        json.dumps(result, allow_nan=False)

    def test_native_rate_violation_is_not_overwritten_by_safe_target_mean(self):
        y = np.tile([.44, 2999 / 3200, .18], (1, 240, 1))
        raw = archived_fixture(violated=True)
        before = deepcopy(raw)
        result = evaluate_predictions(y, y, np.ones_like(y), raw_labels=[raw], trial_ids=["fixture"])
        row = result["per_trial"][0]
        self.assertTrue(row["constraint_comparison"]["level_upper"]["missed_violation"])
        self.assertEqual(result["violation_detection"]["level_upper"]["false_negative"], 1)
        self.assertEqual(result["violation_detection"]["level_upper"]["recall"], 0.)
        self.assertAlmostEqual(row["score_comparison"]["level"]["absolute_error"], 17.874162500084164)
        self.assertEqual(raw, before)
        self.assertEqual(row["trajectory"]["level"]["mae"], 0.)
        json.dumps(result, allow_nan=False)

    def test_no_positive_recall_is_unknown_not_perfect(self):
        y = fixture_trajectory()[None]
        result = evaluate_predictions(y, y, np.ones_like(y), raw_labels=[archived_fixture()], trial_ids=["fixture"])
        detection = result["violation_detection"]["level_upper"]
        self.assertIsNone(detection["recall"])
        self.assertEqual(detection["true_negative"], 1)
        self.assertIn("insufficient_evidence", detection["recall_status"])

    def test_unknown_raw_score_fill_zero_does_not_become_true_zero(self):
        y = fixture_trajectory()[None]
        raw = archived_fixture()
        raw["violation_label"] = [-1] * 4
        raw["violation_known_mask"] = [0] * 4
        for c in raw["constraints_original"].values():
            c["known"] = False
            c["violated"] = None
        result = evaluate_predictions(y, y, np.ones_like(y), raw_labels=[raw], trial_ids=["fixture"])
        self.assertEqual(result["cci_errors"]["level"]["paired_trials"], 0)
        self.assertIsNone(result["per_trial"][0]["constraint_comparison"]["level_upper"]["missed_violation"])
        self.assertEqual(result["violation_detection"]["level_upper"]["unknown_truth_count"], 1)

    def test_archived_records_join_by_identity_not_file_order(self):
        y = np.repeat(fixture_trajectory()[None], 2, axis=0)
        result = evaluate_predictions(y, y, np.ones_like(y), trial_ids=["normal", "risk"],
                                      raw_labels=[archived_fixture("risk", violated=True), archived_fixture("normal")])
        self.assertFalse(result["per_trial"][0]["physical_any"]["raw_violated"])
        self.assertTrue(result["per_trial"][1]["physical_any"]["raw_violated"])
        with self.assertRaises(ValueError):
            evaluate_predictions(y, y, np.ones_like(y), trial_ids=["normal", "absent"], raw_labels=[archived_fixture("normal")])
        with self.assertRaises(ValueError):
            evaluate_predictions(y, y, np.ones_like(y), trial_ids=["normal", "normal"])

    def test_persistence_uses_same_support_as_model(self):
        target = np.tile([.44, 2800 / 3200, .18], (1, 240, 1))
        pred = target.copy(); pred[..., 0] += .01
        current = np.zeros((1, 88), dtype=np.float64)
        current[:, [2, 3, 4]] = [.46, 2800 / 3200, .18]
        current[:, 22:44] = 1
        result = evaluate_predictions(pred, target, np.ones_like(target), current_normalized=current)
        persistence = result["persistence"]
        self.assertAlmostEqual(persistence["channels"]["level"]["mae"], 2.)
        self.assertAlmostEqual(persistence["model_on_same_cells"]["level"]["mae"], 1.)
        self.assertAlmostEqual(persistence["mae_relative_improvement"]["level"], .5)
        self.assertIsNone(persistence["mae_relative_improvement"]["pressure"])
        current[:, 24] = 0  # liquid current value is unknown
        result = evaluate_predictions(pred, target, np.ones_like(target), current_normalized=current)
        self.assertEqual(result["persistence"]["channels"]["level"]["valid_cells"], 0)

    def test_masks_remove_placeholders_from_errors(self):
        target = fixture_trajectory()[None]
        pred = target.copy(); pred[:, 0, 0] = 999.
        mask = np.ones_like(target); mask[:, 0, 0] = 0
        result = evaluate_predictions(pred, target, mask)
        self.assertEqual(result["trajectory"]["level"]["mae"], 0.)
        self.assertEqual(result["trajectory"]["level"]["valid_cells"], 239)
        self.assertIsNone(result["per_trial"][0]["prediction"]["constraints"]["level_upper"]["violated"])

    def test_reject_invalid_shape_mask_and_known_nonfinite(self):
        y = fixture_trajectory()[None]
        with self.assertRaises(ValueError):
            evaluate_predictions(y[:, :239], y[:, :239], np.ones_like(y[:, :239]))
        with self.assertRaises(ValueError):
            evaluate_predictions(y, y, np.ones_like(y) * 2)
        bad = y.copy(); bad[:, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            evaluate_predictions(bad, y, np.ones_like(y))

    def test_direct_physical_evaluation_does_not_guess_missing_coverage(self):
        physical = np.tile([44., 2999., 90.], (240, 1))
        mask = np.ones_like(physical); mask[:5, 2] = 0
        result = predicted_consequences(physical, mask)
        self.assertIsNone(result["constraints"]["F4_conditional"]["shortfall_kmol"])
        self.assertEqual(result["scores"]["components"]["level"], 0.)
        self.assertIsNone(result["scores"]["full_task_score"])

    def test_F4_conditional_max_is_not_compared_to_physical_only_archive(self):
        y = fixture_trajectory()[None]
        y[..., 2] = 45. / 500.  # Q=1.5, F4score=50; physical score=0.
        raw = archived_fixture()
        raw["constraints_original"]["F4_conditional"].update(violated=True, quantity_kmol=1.5)
        raw["scores_original"]["components"]["F4_conditional"] = 50.
        raw["scores_original"]["F4_conditional_index"] = 50.
        raw["violation_label"][3] = 1
        before = deepcopy(raw)
        result = evaluate_predictions(y, y, np.ones_like(y), raw_labels=[raw], trial_ids=["fixture"])
        row = result["per_trial"][0]
        self.assertEqual(row["prediction"]["scores"]["confirmed_component_max"], 0.)
        self.assertAlmostEqual(row["prediction"]["scores"]["conditional_index"], 50.)
        self.assertAlmostEqual(row["raw_scoped_scores"]["conditional_index"], 50.)
        self.assertAlmostEqual(row["score_comparison"]["conditional_index"]["absolute_error"], 0.)
        self.assertEqual(result["cci_errors"]["physical_index"]["mae"], 0.)
        self.assertEqual(raw, before)

    def test_conditional_index_keeps_physical_component_when_it_dominates_F4(self):
        y = np.tile([.44, 2999 / 3200, 81. / 500.], (1, 240, 1))
        y[:, :120, 0] = .47  # sixty seconds liquid violation =>50 points.
        raw = archived_fixture(violated=True)
        raw["constraints_original"]["level_upper"]["duration_seconds"] = 60.
        raw["scores_original"]["components"]["level"] = 50.
        raw["scores_original"]["confirmed_component_max"] = 50.
        raw["constraints_original"]["F4_conditional"].update(violated=True, quantity_kmol=2.7)
        raw["scores_original"]["components"]["F4_conditional"] = 10.
        raw["scores_original"]["F4_conditional_index"] = 10.
        raw["violation_label"][3] = 1
        result = evaluate_predictions(y, y, np.ones_like(y), raw_labels=[raw], trial_ids=["fixture"])
        row = result["per_trial"][0]
        self.assertAlmostEqual(row["prediction"]["scores"]["components"]["F4_conditional"], 10.)
        self.assertEqual(row["prediction"]["scores"]["confirmed_component_max"], 50.)
        self.assertEqual(row["raw_scoped_scores"]["conditional_index"], 50.)
        self.assertEqual(row["score_comparison"]["conditional_index"]["absolute_error"], 0.)

    def test_unknown_flow_keeps_complete_physical_index_but_not_conditional_total(self):
        y = fixture_trajectory()[None]
        mask = np.ones_like(y); mask[:, :4, 2] = 0
        raw = archived_fixture()
        raw["constraints_original"]["F4_conditional"].update(known=False, violated=None)
        raw["violation_label"][3] = -1
        raw["violation_known_mask"][3] = 0
        # The legacy score's zero placeholder must not establish satisfaction.
        result = evaluate_predictions(y, y, mask, raw_labels=[raw], trial_ids=["fixture"])
        row = result["per_trial"][0]
        for scope in (row["prediction"]["scores"], row["raw_scoped_scores"]):
            self.assertTrue(scope["confirmed_components_complete"])
            self.assertEqual(scope["confirmed_component_max"], 0.)
            self.assertFalse(scope["conditional_components_complete"])
            self.assertIsNone(scope["conditional_index"])
        self.assertEqual(result["cci_errors"]["physical_index"]["paired_trials"], 1)
        self.assertEqual(result["cci_errors"]["conditional_index"]["paired_trials"], 0)
        self.assertIsNone(row["prediction"]["scores"]["full_task_score"])

    def test_raw_window_and_component_masks_override_zero_filled_scores(self):
        y = fixture_trajectory()[None]
        for field, value in (("whole_window_known_mask", [1, 1, 1, 0]),
                             ("score_components_mask", [1, 1, 0])):
            raw = archived_fixture()
            raw[field] = value
            result = evaluate_predictions(y, y, np.ones_like(y), raw_labels=[raw], trial_ids=["fixture"])
            self.assertEqual(result["cci_errors"]["F4_conditional"]["paired_trials"], 0)
            self.assertEqual(result["cci_errors"]["conditional_index"]["paired_trials"], 0)
            self.assertEqual(result["cci_errors"]["physical_index"]["paired_trials"], 1)

    def test_missing_component_score_and_observed_event_do_not_make_complete_total(self):
        y = fixture_trajectory()[None]
        raw = archived_fixture(violated=True)
        raw["constraints_original"]["level_upper"]["known"] = False
        raw["scores_original"]["components"]["level"] = 0.  # unknown fill.
        result = evaluate_predictions(y, y, np.ones_like(y), raw_labels=[raw], trial_ids=["fixture"])
        self.assertTrue(result["per_trial"][0]["constraint_comparison"]["level_upper"]["missed_violation"])
        self.assertEqual(result["cci_errors"]["level"]["paired_trials"], 0)
        self.assertEqual(result["cci_errors"]["physical_index"]["paired_trials"], 0)
        self.assertEqual(result["cci_errors"]["conditional_index"]["paired_trials"], 0)
        raw = archived_fixture()
        del raw["scores_original"]["components"]["pressure"]
        result = evaluate_predictions(y, y, np.ones_like(y), raw_labels=[raw], trial_ids=["fixture"])
        self.assertIsNone(result["per_trial"][0]["raw_scoped_scores"]["conditional_index"])


if __name__ == "__main__":
    unittest.main()
