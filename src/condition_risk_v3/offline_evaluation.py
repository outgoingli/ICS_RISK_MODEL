"""Offline trajectory evaluation and unchanged CCI v0.1 post-processing.

Predictions are half-second interval means.  Their crossings are explicitly
bin-resolved estimates, not high-rate measurements.  Archived native-rate
consequences are accepted separately and never reconstructed from target means.
No model fitting, collection, or artifact mutation occurs in this module.
"""
from __future__ import annotations

from copy import deepcopy
import math
from typing import Any

import numpy as np


HORIZON = 240
DT_SECONDS = 0.5
WINDOW_SECONDS = 120.0
PHYSICAL_SCALES = (100.0, 3200.0, 500.0)
CHANNELS = ("level", "pressure", "outlet_flow")
UNITS = ("percentage_points", "kPa", "kmol/h")
CONSTRAINTS = ("level_lower", "level_upper", "pressure", "F4_conditional")
SCORE_COMPONENTS = ("level", "pressure", "F4_conditional")
SCORE_SCOPE_VERSION = "physical-and-F4-conditional-v2"


def _scoped_scores(components):
    """Keep the physical index distinct from the conditional F4 sensitivity.

    Partial maxima describe only known components; a full conditional index
    requires all three components. Formal task delivery remains unconfirmed.
    This is a scope repair, with exactly the same frozen CCI component formulas.
    """
    physical = [components[name] for name in ("level", "pressure") if components[name] is not None]
    conditional = [components[name] for name in SCORE_COMPONENTS if components[name] is not None]
    physical_complete = len(physical) == 2
    conditional_complete = len(conditional) == 3
    return {
        "policy_version": "0.1", "components": components,
        "confirmed_component_max": max(physical) if physical else None,
        "confirmed_components_complete": physical_complete,
        "confirmed_component_scope": ["level", "pressure"],
        "conditional_known_component_max": max(conditional) if conditional else None,
        "conditional_components_complete": conditional_complete,
        "conditional_index": max(conditional) if conditional_complete else None,
        "conditional_index_scope": list(SCORE_COMPONENTS),
        "conditional_index_status": "complete" if conditional_complete else ("partial" if conditional else "unknown"),
        "full_task_score": None, "full_task_score_status": "unknown",
        "formal_delivery_reason": "formal_delivery_metering_boundary_unconfirmed",
        "probability_calibrated": False, "formula_changed": False,
        "score_scope_version": SCORE_SCOPE_VERSION,
    }


def _raw_scoped_scores(raw):
    """Read archived components under their own complete-window evidence.

    The historical ``confirmed_component_max`` is physical-only. Never use it
    as an L/P/F4 total or turn an unknown archived zero fill into a true zero.
    Event-known masks do not establish whole-window duration/integral support.
    """
    raw = raw or {}
    native = raw.get("constraints_original", {})
    available = [bool(native.get(name, {}).get("known")) for name in CONSTRAINTS]
    window_mask = raw.get("whole_window_known_mask")
    if window_mask is not None:
        if len(window_mask) != 4 or any(value not in (0, 1, False, True) for value in window_mask):
            raise ValueError("archived whole-window masks must follow the four-constraint contract")
        available = [known and bool(flag) for known, flag in zip(available, window_mask)]
    known = {"level": available[0] and available[1],
             "pressure": available[2], "F4_conditional": available[3]}
    component_mask = raw.get("score_components_mask")
    if component_mask is not None:
        if len(component_mask) != 3 or any(value not in (0, 1, False, True) for value in component_mask):
            raise ValueError("archived component masks must follow level/pressure/F4 order")
        known = {name: known[name] and bool(component_mask[i]) for i, name in enumerate(SCORE_COMPONENTS)}
    values = raw.get("scores_original", {}).get("components", {})
    components = {name: _number(values.get(name)) if known[name] else None for name in SCORE_COMPONENTS}
    return _scoped_scores(components)


def _numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _number(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _decode(value):
    """Decode in the native floating dtype, accumulate diagnostics in float64.

    Promoting an encoded float32 endpoint .42 to float64 *before* decoding
    creates an artificial 41.9999987% endpoint violation. Native decoding
    preserves the network's physical output precision; comparisons stay strict.
    """
    value = _numpy(value)
    if value.dtype.kind != "f":
        raise ValueError("normalized trajectories must have floating dtype")
    dtype = value.dtype if value.dtype.itemsize >= 4 else np.dtype("float32")
    return (value.astype(dtype) * np.asarray(PHYSICAL_SCALES, dtype=dtype)).astype(np.float64)


def _mask(value, shape, name):
    array = _numpy(value)
    if array.shape != shape or not np.isin(array, [0, 1]).all():
        raise ValueError(name + " must have the trajectory shape and binary values")
    return array.astype(bool)


def _metrics(pred, target, valid):
    output = {}
    for channel, name in enumerate(CHANNELS):
        difference = pred[..., channel][valid[..., channel]] - target[..., channel][valid[..., channel]]
        count = int(difference.size)
        output[name] = {
            "unit": UNITS[channel], "valid_cells": count,
            "mae": float(np.abs(difference).mean()) if count else None,
            "rmse": float(np.sqrt(np.square(difference).mean())) if count else None,
        }
    return output


def _physical_constraint(values, valid, channel, boundary, *, upper, inclusive=False):
    x = values[:, channel]
    supported = valid[:, channel]
    if upper:
        crossed = x >= boundary if inclusive else x > boundary
        excess = x - boundary
        margin = boundary - x
    else:
        crossed = x < boundary
        excess = boundary - x
        margin = x - boundary
    crossed &= supported
    complete = bool(supported.all())
    indices = np.flatnonzero(crossed)
    observed = bool(indices.size)
    first = int(indices[0]) if observed else None
    observed_duration = float(crossed.sum()) * DT_SECONDS
    observed_peak = max(0.0, float(excess[crossed].max())) if observed else 0.0
    return {
        "known": complete,
        "violated": True if observed else (False if complete else None),
        "observed_violated": observed,
        "duration_seconds": observed_duration if complete else None,
        "observed_supported_duration_seconds": observed_duration,
        "peak_excess": observed_peak if complete else None,
        "observed_peak_excess": observed_peak,
        "minimum_margin": float(margin[supported].min()) if complete else None,
        "first_violation_seconds": first * DT_SECONDS if first is not None else None,
        "first_violation_interval_seconds": [first * DT_SECONDS, (first + 1) * DT_SECONDS] if first is not None else None,
        "unit": "kPa" if channel == 1 else "percentage_points",
        "status": "violated" if observed else ("satisfied" if complete else "unknown"),
        "reason": None if complete else "incomplete_observational_support_for_full_window_comparison",
        "timing_resolution_seconds": DT_SECONDS,
        "timing_convention": "first violating predicted interval [start,end); no within-bin crossing inferred",
    }


def predicted_consequences(prediction_physical, support_mask):
    """Score one [240,3] physical trajectory on the observed comparison scope."""
    y = np.asarray(prediction_physical, dtype=np.float64)
    if y.shape != (HORIZON, 3):
        raise ValueError("one physical prediction must have shape [240,3]")
    valid = _mask(support_mask, y.shape, "support_mask")
    if not np.isfinite(y[valid]).all():
        raise ValueError("supported physical prediction contains NaN or Inf")
    constraints = {
        "level_lower": _physical_constraint(y, valid, 0, 42.0, upper=False),
        "level_upper": _physical_constraint(y, valid, 0, 46.0, upper=True),
        "pressure": _physical_constraint(y, valid, 1, 3000.0, upper=True, inclusive=True),
    }
    flow_complete = bool(valid[:, 2].all())
    quantity = float(y[:, 2].sum() * DT_SECONDS / 3600.0) if flow_complete else None
    shortfall = max(3.0 - quantity, 0.0) if quantity is not None else None
    quantity_violated = quantity < 3.0 if quantity is not None else None
    constraints["F4_conditional"] = {
        "known": flow_complete, "violated": quantity_violated,
        "quantity_kmol": quantity, "shortfall_kmol": shortfall,
        "mean_flow_kmol_h": float(y[:, 2].mean()) if flow_complete else None,
        "minimum_margin": quantity - 3.0 if quantity is not None else None,
        "unit": "kmol", "conditional": True,
        "status": "unknown" if quantity is None else ("violated" if quantity_violated else "satisfied"),
        "reason": None if flow_complete else "incomplete_flow_support_no_whole_window_integral",
    }
    # Liquid lower/upper violations are disjoint; their union duration is the
    # unchanged liquid-duration component of CCI v0.1.
    liquid_complete = constraints["level_lower"]["known"] and constraints["level_upper"]["known"]
    liquid_duration = (constraints["level_lower"]["duration_seconds"] + constraints["level_upper"]["duration_seconds"]) if liquid_complete else None
    pressure_duration = constraints["pressure"]["duration_seconds"]
    components = {
        "level": 100.0 * liquid_duration / WINDOW_SECONDS if liquid_duration is not None else None,
        "pressure": 100.0 * pressure_duration / WINDOW_SECONDS if pressure_duration is not None else None,
        "F4_conditional": 100.0 * min(max(shortfall / 3.0, 0.0), 1.0) if shortfall is not None else None,
    }
    scores = _scoped_scores(components)
    return {"constraints": constraints, "scores": scores}


def _event_truth(raw, name, index):
    labels, masks = raw.get("violation_label"), raw.get("violation_known_mask")
    if labels is not None and masks is not None:
        if len(labels) != 4 or len(masks) != 4:
            raise ValueError("archived event labels/masks must follow the four-constraint contract")
        if masks[index]:
            if labels[index] not in (0, 1):
                raise ValueError("known archived event label must be 0 or 1")
            return bool(labels[index])
        return None
    constraint = raw.get("constraints_original", {}).get(name, {})
    if constraint.get("observed_violated") is True:
        return True
    if constraint.get("known") and isinstance(constraint.get("violated"), bool):
        return constraint["violated"]
    return None


def _union_event(values):
    if any(x is True for x in values):
        return True
    return False if all(x is False for x in values) else None


def _confusion(pairs):
    tp = fn = fp = tn = unknown_truth = unknown_prediction = 0
    known_positives = known_negatives = 0
    for truth, prediction in pairs:
        if truth is None:
            unknown_truth += 1
            continue
        known_positives += int(truth)
        known_negatives += int(not truth)
        if prediction is None:
            unknown_prediction += 1
            continue
        if truth and prediction:
            tp += 1
        elif truth:
            fn += 1
        elif prediction:
            fp += 1
        else:
            tn += 1
    positives = tp + fn
    negatives = tn + fp
    return {"true_positive": tp, "false_negative": fn, "false_positive": fp, "true_negative": tn,
            "positive_support": positives, "negative_support": negatives,
            "raw_known_positive_count": known_positives, "raw_known_negative_count": known_negatives,
            "unknown_truth_count": unknown_truth, "unknown_prediction_count": unknown_prediction,
            "recall": tp / positives if positives else None,
            "precision": tp / (tp + fp) if tp + fp else None,
            "false_positive_rate": fp / negatives if negatives else None,
            "recall_status": "evaluated" if positives else "insufficient_evidence_no_evaluable_positive_trials",
            "metric_scope": "constraint violation detection, not trajectory accuracy"}


def _boolean_error(truth, prediction, *, false_alarm=False):
    if truth is None or prediction is None:
        return None
    return not truth and prediction if false_alarm else truth and not prediction


def _error(prediction, truth):
    p, t = _number(prediction), _number(truth)
    return {"signed_error": p - t, "absolute_error": abs(p - t)} if p is not None and t is not None else {
        "signed_error": None, "absolute_error": None}


def _aggregate_errors(rows):
    values = [r["signed_error"] for r in rows if r["signed_error"] is not None]
    return {"paired_trials": len(values), "bias": float(np.mean(values)) if values else None,
            "mae": float(np.mean(np.abs(values))) if values else None,
            "rmse": float(np.sqrt(np.mean(np.square(values)))) if values else None}


def _join_raw(raw_labels, ids):
    if raw_labels is None:
        return [None] * len(ids)
    rows = list(raw_labels.values()) if isinstance(raw_labels, dict) else list(raw_labels)
    indexed = {}
    for row in rows:
        trial_id = row.get("trial_id")
        if not isinstance(trial_id, str) or trial_id in indexed:
            raise ValueError("archived labels must have unique string trial_id values")
        indexed[trial_id] = row
    missing = set(ids) - set(indexed)
    if missing:
        raise ValueError("archived raw labels missing trial IDs: " + ", ".join(sorted(missing)))
    return [indexed[x] for x in ids]


def _current_baseline(current_normalized, current_mask, batch):
    if current_normalized is None:
        return None, None
    current = _numpy(current_normalized)
    if current.ndim != 2 or current.shape[0] != batch or current.shape[1] not in (3, 22, 88):
        raise ValueError("current_normalized must be [B,3], [B,22], or packed [B,88]")
    width = current.shape[1]
    if current_mask is None:
        mask = current[:, 22:44] if width == 88 else np.ones_like(current)
    else:
        mask = _numpy(current_mask)
        if mask.shape != current.shape and not (width == 88 and mask.shape == (batch, 22)):
            raise ValueError("current_mask must match current values, or the 22 packed value columns")
    selected = slice(None) if width == 3 else [2, 3, 4]
    values = current[:, selected]
    selected_mask = mask[:, selected]
    valid = _mask(selected_mask, values.shape, "current_mask")
    if not np.isfinite(values[valid]).all():
        raise ValueError("a known current baseline value is nonfinite")
    physical = _decode(values)
    return np.repeat(physical[:, None, :], HORIZON, axis=1), np.repeat(valid[:, None, :], HORIZON, axis=1)


def evaluate_predictions(pred_norm, target_norm, target_mask, *, current_normalized=None,
                         current_mask=None, raw_labels=None, trial_ids=None) -> dict[str, Any]:
    """Evaluate immutable predictions, returning only JSON-compatible values.

    ``raw_labels`` is an iterable/dict of complete archived records containing
    ``trial_id``, ``constraints_original`` and ``scores_original``. It is joined
    by ID, never assumed to have batch order. Without it, native-rate outcome
    comparisons are unavailable rather than inferred from interval-mean Y.
    ``current_normalized`` optionally supplies a persistence baseline, either
    the 3 channels, the 22 roles, or the complete packed 88-column final row.
    """
    p, t = _numpy(pred_norm), _numpy(target_norm)
    if p.ndim != 3 or p.shape[1:] != (HORIZON, 3) or p.shape != t.shape or not p.shape[0]:
        raise ValueError("predictions and targets require equal nonempty [B,240,3] shape")
    valid = _mask(target_mask, p.shape, "target_mask")
    if not np.isfinite(p[valid]).all() or not np.isfinite(t[valid]).all():
        raise ValueError("known prediction/target cells contain NaN or Inf")
    ids = [str(x) for x in trial_ids] if trial_ids is not None else [str(i) for i in range(len(p))]
    if len(ids) != len(p) or len(set(ids)) != len(ids):
        raise ValueError("trial_ids must uniquely align with predictions")
    if raw_labels is not None and trial_ids is None:
        raise ValueError("trial_ids are required when comparing archived native-rate labels")
    raw = _join_raw(raw_labels, ids)
    physical_p, physical_t = _decode(p), _decode(t)
    trajectory = _metrics(physical_p, physical_t, valid)
    baseline, baseline_valid = _current_baseline(current_normalized, current_mask, len(p))
    persistence = None
    if baseline is not None:
        shared = valid & baseline_valid
        persistence = {"baseline": "hold_last_predecision_value", "channels": _metrics(baseline, physical_t, shared),
                       "model_on_same_cells": _metrics(physical_p, physical_t, shared), "mae_relative_improvement": {}}
        for name in CHANNELS:
            base_mae = persistence["channels"][name]["mae"]
            model_mae = persistence["model_on_same_cells"][name]["mae"]
            persistence["mae_relative_improvement"][name] = 1 - model_mae / base_mae if base_mae and model_mae is not None else None
    pairs = {x: [] for x in (*CONSTRAINTS, "physical_any", "conditional_any")}
    per_trial = []
    for index, trial_id in enumerate(ids):
        outcome = predicted_consequences(physical_p[index], valid[index])
        row = {"trial_id": trial_id, "trajectory": _metrics(physical_p[index:index + 1], physical_t[index:index + 1], valid[index:index + 1]),
               "prediction": outcome, "raw_truth_available": raw[index] is not None,
               "raw_constraints": deepcopy(raw[index].get("constraints_original", {})) if raw[index] else None,
               "raw_scores": deepcopy(raw[index].get("scores_original", {})) if raw[index] else None,
               "constraint_comparison": {}, "score_comparison": {}}
        truth_events, predicted_events = [], []
        for ci, name in enumerate(CONSTRAINTS):
            truth = _event_truth(raw[index], name, ci) if raw[index] else None
            predicted = outcome["constraints"][name]["violated"]
            truth_events.append(truth); predicted_events.append(predicted)
            pairs[name].append((truth, predicted))
            native = raw[index].get("constraints_original", {}).get(name, {}) if raw[index] else {}
            estimate = outcome["constraints"][name]
            comparison = {"raw_violated": truth, "predicted_violated": predicted,
                          "missed_violation": _boolean_error(truth, predicted),
                          "false_alarm": _boolean_error(truth, predicted, false_alarm=True),
                          "prediction_unknown": predicted is None}
            if name != "F4_conditional":
                native_complete = bool(native.get("known"))
                comparison["duration_seconds_error"] = _error(estimate["duration_seconds"], native.get("duration_seconds") if native_complete else None)
                comparison["peak_excess_error"] = _error(estimate["peak_excess"], native.get("peak_excess") if native_complete else None)
                raw_first = native.get("first_observed_violation_seconds", native.get("first_violation_seconds"))
                comparison["first_violation_seconds_error"] = _error(estimate["first_violation_seconds"], raw_first) if truth is True and predicted is True else _error(None, None)
                comparison["first_time_error_convention"] = "predicted first interval start minus archived native-rate first crossing"
            else:
                comparison["quantity_kmol_error"] = _error(estimate["quantity_kmol"], native.get("quantity_kmol") if native.get("known") else None)
            row["constraint_comparison"][name] = comparison
        for name, count in (("physical_any", 3), ("conditional_any", 4)):
            truth, predicted = _union_event(truth_events[:count]), _union_event(predicted_events[:count])
            pairs[name].append((truth, predicted))
            row[name] = {"raw_violated": truth, "predicted_violated": predicted,
                         "missed_violation": _boolean_error(truth, predicted)}
        scoped_truth = _raw_scoped_scores(raw[index])
        row["raw_scoped_scores"] = scoped_truth
        for name in SCORE_COMPONENTS:
            row["score_comparison"][name] = _error(outcome["scores"]["components"][name], scoped_truth["components"][name])
        predicted_physical = outcome["scores"]["confirmed_component_max"] if outcome["scores"]["confirmed_components_complete"] else None
        truth_physical = scoped_truth["confirmed_component_max"] if scoped_truth["confirmed_components_complete"] else None
        row["score_comparison"]["physical_index"] = _error(predicted_physical, truth_physical)
        row["score_comparison"]["conditional_index"] = _error(outcome["scores"]["conditional_index"], scoped_truth["conditional_index"])
        per_trial.append(row)
    summary_errors = {}
    for name in CONSTRAINTS:
        quantities = ("quantity_kmol_error",) if name == "F4_conditional" else ("duration_seconds_error", "peak_excess_error", "first_violation_seconds_error")
        summary_errors[name] = {quantity: _aggregate_errors([row["constraint_comparison"][name][quantity] for row in per_trial]) for quantity in quantities}
    return {
        "schema": "offline-condition-risk-evaluation-v1", "trial_count": len(p),
        "trajectory": trajectory, "persistence": persistence,
        "consequence_errors_against_archived_native_rate": summary_errors,
        "cci_errors": {name: _aggregate_errors([row["score_comparison"][name] for row in per_trial]) for name in (*SCORE_COMPONENTS, "physical_index", "conditional_index")},
        "violation_detection": {name: _confusion(values) for name, values in pairs.items()},
        "per_trial": per_trial,
        "contract": {"physical_scales": list(PHYSICAL_SCALES), "forecast_shape": [240, 3],
                     "bin_seconds": DT_SECONDS, "window_seconds": WINDOW_SECONDS,
                     "decode_precision": "native floating dtype multiplication; float64 metric accumulation; strict boundaries, no tolerance",
                     "prediction_consequences": "interval-mean, bin-resolved estimates; short within-bin violations may be missed",
                     "truth_consequences": "archived native-rate evidence only; never inferred from target interval means",
                     "full_task_score_known": False, "formal_delivery_known": False,
                     "F4_is_conditional": True, "probability_calibrated": False,
                     "formula_version": "CCI v0.1 unchanged",
                     "score_scope_version": SCORE_SCOPE_VERSION,
                     "confirmed_physical_index_scope": ["level", "pressure"],
                     "conditional_index_scope": list(SCORE_COMPONENTS),
                     "score_comparison_truth": "same-scope archived components gated by complete native-window evidence; unknown components remain unknown",
                     "scope_repair": "separate physical-only confirmed maximum from L/P/F4 conditional maximum"},
    }
