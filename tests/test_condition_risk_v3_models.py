"""CPU synthetic forward checks only: no fit, optimizer, real-data inference."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from src.condition_risk_v3.engineering import build_common_facts, EngineeringFactError, InformationEquivalenceError
    from src.condition_risk_v3.models import (
        prepare_model_inputs, ModelConfig, M0CurrentMLP, M1HistoryGRU,
        M2FlatEngineeringGRU, M3GraphEngineeringGRU,
        FlatEngineeringEncoder, GraphEngineeringEncoder, RelationAwareLayer,
        build_capacity_matched_models, audit_model_pair, count_trainable_parameters,
    )
    from test_condition_risk_v3_engineering import fixture


@unittest.skipIf(torch is None, 'PyTorch is not installed in this interpreter; use existing torchenv, do not install')
class ModelConstructionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def setUp(self):
        torch.manual_seed(11)
        self.facts = build_common_facts(*fixture(), policy={'normalization': {'default': {'scale': 100}}})
        self.history = torch.arange(5 * 6, dtype=torch.float32).reshape(5, 6) / 30
        self.batch = prepare_model_inputs(self.facts, self.history)
        self.models, self.report = build_capacity_matched_models(self.batch)
        for model in self.models.values():
            model.eval()

    def test_all_four_actual_networks_produce_same_trajectory_shape(self):
        expected = {'M0': M0CurrentMLP, 'M1': M1HistoryGRU, 'M2': M2FlatEngineeringGRU, 'M3': M3GraphEngineeringGRU}
        with torch.no_grad():
            for name, model in self.models.items():
                self.assertIsInstance(model, expected[name])
                y = model(self.batch)
                self.assertEqual(tuple(y.shape), (1, 240, 3))
                self.assertTrue(bool(torch.isfinite(y).all()))
                self.assertEqual(y.device.type, 'cpu')
        self.assertFalse(self.report['training_executed'])

    def test_matched_pair_counts_real_parameters_and_shared_backbone_head(self):
        m2, m3 = self.models['M2'], self.models['M3']
        report = audit_model_pair(m2, m3)
        self.assertTrue(report['equivalent'])
        self.assertLessEqual(report['relative_difference'], .10)
        self.assertEqual(report['M2_parameters'], sum(p.numel() for p in m2.parameters() if p.requires_grad))
        self.assertEqual(report['M3_parameters'], count_trainable_parameters(m3))
        self.assertFalse(report['padding_parameters_added'])
        self.assertEqual(m2.loss_contract, m3.loss_contract)
        for key in m2.history_encoder.state_dict():
            self.assertTrue(torch.equal(m2.history_encoder.state_dict()[key], m3.history_encoder.state_dict()[key]))
        self.assertNotEqual(next(m2.history_encoder.parameters()).data_ptr(), next(m3.history_encoder.parameters()).data_ptr())

    def test_same_k_object_reaches_flat_and_graph_models_without_mutation(self):
        captured = {}
        def capture(name):
            return lambda module, args: captured.update({name: args[0]})
        hooks = [self.models[name].engineering_encoder.register_forward_pre_hook(capture(name)) for name in ('M2', 'M3')]
        before = {key: value.clone() for key, value in self.batch['K'].items()}
        with torch.no_grad():
            self.models['M2'](self.batch); self.models['M3'](self.batch)
        for hook in hooks:
            hook.remove()
        self.assertIs(captured['M2'], captured['M3'])
        for key in before:
            self.assertTrue(torch.equal(before[key], self.batch['K'][key]), key)

    def test_flat_arm_has_no_message_passing_module(self):
        self.assertIsInstance(self.models['M2'].engineering_encoder, FlatEngineeringEncoder)
        self.assertFalse(any(isinstance(m, RelationAwareLayer) for m in self.models['M2'].modules()))
        self.assertIsInstance(self.models['M3'].engineering_encoder, GraphEngineeringEncoder)

    def test_m0_is_invariant_to_earlier_history_while_m1_reads_it(self):
        alternate = dict(self.batch, history=self.batch['history'].clone())
        alternate['history'][:, :-1] += 3
        with torch.no_grad():
            self.assertTrue(torch.equal(self.models['M0'](self.batch), self.models['M0'](alternate)))
            self.assertFalse(torch.allclose(self.models['M1'](self.batch), self.models['M1'](alternate)))
        self.assertFalse(hasattr(self.models['M0'], 'history_encoder'))

    def test_relation_and_direction_controls_change_inputs_for_both_arms(self):
        original = self.batch['K']
        changed = {key: value.clone() for key, value in original.items()}
        changed['edge_index'][:, :, 0] = changed['edge_index'][:, [1, 0], 0]
        changed['edge_type'][:, 0] = (changed['edge_type'][:, 0] + 1) % len(self.batch['encoding_spec']['relation_types'])
        with torch.no_grad():
            for name in ('M2', 'M3'):
                encoder = self.models[name].engineering_encoder
                self.assertFalse(torch.allclose(encoder(original), encoder(changed)), name)

    def test_request_constraints_and_conditions_are_not_dropped(self):
        graph, rows, request, cutoff = fixture()
        request['value'] = 45
        graph['nodes'][-1]['constraint_requirement']['max'] = 45.9
        graph['edges'][2]['conditions'] = {'node': 'cond'}
        altered = build_common_facts(graph, rows, request, cutoff, {'normalization': {'default': {'scale': 100}}})
        prepared = prepare_model_inputs(altered, self.history, encoding_spec=self.batch['encoding_spec'])
        self.assertFalse(torch.equal(prepared['K']['side_values'], self.batch['K']['side_values']))
        self.assertFalse(torch.equal(prepared['action'], self.batch['action']))
        self.assertEqual(prepared['K']['node_values'].shape[-1], 10)
        self.assertEqual(prepared['K']['edge_attr'].shape[-1], 3)
        with torch.no_grad():
            for name in ('M2', 'M3'):
                self.assertFalse(torch.allclose(self.models[name](prepared), self.models[name](self.batch)))

    def test_edge_condition_payload_and_known_mask_reach_both_arms(self):
        graph, rows, request, cutoff = fixture()
        graph['edges'][2]['conditions'] = {'node': 'run'}
        graph['edges'][3]['known'] = True
        changed = build_common_facts(graph, rows, request, cutoff, {'normalization': {'default': {'scale': 100}}})
        prepared = prepare_model_inputs(changed, self.history, encoding_spec=self.batch['encoding_spec'])
        self.assertFalse(torch.equal(prepared['K']['edge_attr'], self.batch['K']['edge_attr']))
        self.assertFalse(torch.equal(prepared['K']['side_values'], self.batch['K']['side_values']))
        with torch.no_grad():
            for name in ('M2', 'M3'):
                self.assertFalse(torch.allclose(self.models[name](prepared), self.models[name](self.batch)))

    def test_unknown_zero_and_actual_zero_keep_distinct_numeric_masks(self):
        graph, rows, request, cutoff = fixture()
        rows[6]['valid'] = False
        facts = build_common_facts(graph, rows, request, cutoff)
        prepared = prepare_model_inputs(facts, self.history)
        ids = prepared['encoding_spec']['node_ids']
        unknown = prepared['K']['node_values'][0, ids.index('gc')]
        zero = prepared['K']['node_values'][0, ids.index('gf')]
        self.assertEqual(unknown[0].item(), zero[0].item())
        self.assertEqual((unknown[1].item(), zero[1].item()), (0, 1))

    def test_history_masks_remove_nan_and_are_explicit_columns(self):
        history = self.history.clone(); history[0, 0] = float('nan')
        mask = torch.ones_like(history, dtype=torch.bool); mask[0, 0] = False
        prepared = prepare_model_inputs(self.facts, history, history_mask=mask, history_age=torch.zeros_like(history))
        self.assertEqual(prepared['history'].shape[-1], 18)
        self.assertEqual(prepared['history'][0, 0, 0].item(), 0)
        self.assertEqual(prepared['history'][0, 0, 6].item(), 0)
        with self.assertRaises(EngineeringFactError):
            prepare_model_inputs(self.facts, history)

    def test_batch_of_two_trials_reuses_frozen_common_layout(self):
        graph, rows, request, cutoff = fixture()
        request.update(target_id='PressureSP', value=2710, unit='kPa')
        other = build_common_facts(graph, rows, request, cutoff, {'normalization': {'default': {'scale': 100}}})
        prepared = prepare_model_inputs([self.facts, other], torch.stack([self.history, self.history]), encoding_spec=self.batch['encoding_spec'])
        with torch.no_grad():
            for model in self.models.values():
                self.assertEqual(tuple(model(prepared).shape), (2, 240, 3))

    def test_unknown_future_label_field_is_rejected_before_tensors(self):
        bad = copy.deepcopy(self.facts)
        bad['features']['future_targets'] = [46.9] * 240
        with self.assertRaises(EngineeringFactError):
            prepare_model_inputs(bad, self.history)

    def test_parameter_mismatch_or_wrong_head_is_an_audit_failure(self):
        incompatible = ModelConfig(flat_hidden=200)
        m2 = M2FlatEngineeringGRU(self.models['M3'].dims, incompatible)
        with self.assertRaises(InformationEquivalenceError):
            audit_model_pair(m2, self.models['M3'])
        narrow = ModelConfig(history_hidden=16)
        other = M3GraphEngineeringGRU(self.models['M3'].dims, narrow)
        self.assertFalse(audit_model_pair(self.models['M2'], other, raise_on_error=False)['equivalent'])

    def test_factory_fails_when_real_flat_width_limit_prevents_capacity_match(self):
        with self.assertRaises(InformationEquivalenceError):
            build_capacity_matched_models(self.batch, maximum_flat_hidden=1, relative_tolerance=.00001)

    def test_both_allowed_graph_depth_and_width_options_construct(self):
        for width, depth in ((32, 2), (64, 1), (64, 2)):
            models, report = build_capacity_matched_models(self.batch, ModelConfig(engineering_width=width, graph_depth=depth))
            self.assertLessEqual(report['relative_difference'], .1)
            with torch.no_grad():
                self.assertEqual(tuple(models['M3'](self.batch).shape), (1, 240, 3))

    def test_310_node_790_edge_synthetic_scale_has_real_capacity_match(self):
        graph, rows, request, cutoff = fixture()
        for i in range(len(graph['nodes']), 310):
            graph['nodes'].append({'id': 'synthetic_property_' + str(i), 'type': 'ProcessProperty'})
        graph['edges'] = [{'id': 'synthetic_edge_' + str(i), 'source': graph['nodes'][i % 310]['id'],
                           'target': graph['nodes'][(i + 1) % 310]['id'], 'type': 'SYNTHETIC_REL_' + str(i % 22)} for i in range(790)]
        facts = build_common_facts(graph, rows, request, cutoff)
        batch = prepare_model_inputs(facts, torch.zeros(11, 22))
        models, report = build_capacity_matched_models(batch)
        self.assertLessEqual(report['relative_difference'], .10)
        with torch.no_grad():
            for name in ('M2', 'M3'):
                self.assertEqual(tuple(models[name](batch).shape), (1, 240, 3))


if __name__ == '__main__':
    unittest.main()
