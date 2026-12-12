"""Analytic offline fixtures; no collection, network, or training."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import unittest
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.condition_risk_v3.engineering import (
    EngineeringFactError, InformationEquivalenceError, build_common_facts,
    export_equivalent_views, make_m2_view, make_m3_view,
    audit_information_equivalence, pack_node_features, audit_comparison_contract,
    make_relation_control,
)


def fixture():
    definitions = [('lsp', 'original_LevelSP', 'percent', 44), ('level', 'level', 'percent', 44.8),
                   ('psp', 'pressure_setpoint', 'kPa', 2700), ('pressure', 'pressure', 'kPa', 2690),
                   ('pc', 'product_command', 'percent', 30), ('pf', 'product_feedback', 'percent', 27),
                   ('gc', 'purge_command', 'percent', 0), ('gf', 'purge_feedback', 'percent', 0),
                   ('run', 'RUN', 'boolean', 1)]
    graph = {'graph_version': 'synthetic-engineering-v1',
             'availability': {'scope': 'explicit synthetic shared topology'},
             'nodes': [{'id': key, 'type': 'Variable', 'role': role, 'unit': unit}
                       for key, role, unit, value in definitions] + [
                           {'id': 'rule', 'type': 'ControlRule'},
                           {'id': 'point:single_plc:LevelSP', 'type': 'Point', 'unit': 'percent'},
                           {'id': 'cond', 'type': 'Condition', 'condition': {'operator': 'eq', 'variable': 'run', 'value': 1}},
                           {'id': 'constraint:level', 'type': 'Constraint', 'constraint_requirement': {'min': 42, 'max': 46, 'inclusive': True, 'unit': 'percent'}}],
             'edges': [
                 {'id': 'e1', 'source': 'point:single_plc:LevelSP', 'target': 'lsp', 'type': 'MAPS_TO'},
                 {'id': 'e2', 'source': 'rule', 'target': 'lsp', 'type': 'HAS_INPUT_VARIABLE'},
                 {'id': 'e3', 'source': 'rule', 'target': 'pc', 'type': 'HAS_OUTPUT_VARIABLE', 'conditions': {'node': 'cond'}},
                 {'id': 'e4', 'source': 'rule', 'target': 'cond', 'type': 'HAS_CONDITION', 'known': False}]}
    rows = [{'role': role, 'value': value, 'raw': value, 'unit': unit, 'valid': True,
             'reply_utc': '2026-12-09T00:00:09.900000+00:00', 'process_seconds': 99.9,
             'source_ref': 'E:/synthetic-only/raw.jsonl:7', 'trial_id': 'DO_NOT_INPUT_TRIAL', 'run_id': 'DO_NOT_INPUT_RUN'}
            for key, role, unit, value in definitions]
    request = {'target_id': 'LevelSP', 'is_request': True, 'value': 44.5,
               'original_value': 999, 'unit': 'percent', 'future_targets': [99, 99]}
    cutoff = {'utc': '2026-12-09T00:00:10+00:00', 'process_seconds': 100}
    return graph, rows, request, cutoff


class EngineeringFactsTests(unittest.TestCase):
    def facts(self, policy=None):
        return build_common_facts(*fixture(), policy=policy)

    def test_actual_setpoint_and_candidate_errors_have_distinct_operands(self):
        facts = self.facts()
        self.assertAlmostEqual(facts['features']['semantics']['actual_setpoint_error']['value'], -.8)
        self.assertAlmostEqual(facts['features']['semantics']['candidate_minus_feedback']['value'], -.3)
        self.assertEqual(facts['features']['request']['original_value'], 44)
        self.assertEqual(facts['manifest']['request_original_value_supplied'], 999)
        self.assertEqual(facts['features']['semantics']['valve_command_minus_feedback']['value'], 3)

    def test_provenance_and_future_fields_do_not_enter_features(self):
        facts = self.facts()
        blob = json.dumps(facts['features'])
        for forbidden in ('DO_NOT_INPUT', 'source_ref', 'raw.jsonl', '2026-12-09', 'future_targets', 'graph_version', 'run_id', 'trial_id'):
            self.assertNotIn(forbidden, blob)
        self.assertIn('source_ref', json.dumps(facts['manifest']))

    def test_future_reply_does_not_replace_earlier_qualified_value(self):
        graph, rows, request, cutoff = fixture()
        future = dict(rows[1], value=123456, reply_utc='2026-12-09T00:00:10.1+00:00', process_seconds=100.1)
        facts = build_common_facts(graph, rows + [future], request, cutoff)
        level = next(n for n in facts['features']['nodes'] if n['role'] == 'level')
        self.assertEqual(level['value'], 44.8)
        self.assertEqual(len(facts['manifest']['excluded_rows']), 1)
        self.assertNotIn('123456', json.dumps(facts))

    def test_equal_cutoff_and_future_process_clock_are_excluded(self):
        for update in ({'reply_utc': '2026-12-09T00:00:10+00:00'}, {'process_seconds': 100.01}):
            graph, rows, request, cutoff = fixture()
            rows[1].update(update)
            facts = build_common_facts(graph, rows, request, cutoff)
            self.assertIsNone(next(n for n in facts['features']['nodes'] if n['role'] == 'level')['value'])
            self.assertFalse(facts['features']['semantics']['candidate_minus_feedback']['valid'])

    def test_no_timestamp_or_stale_reply_is_unknown_not_current(self):
        for no_time in (True, False):
            graph, rows, request, cutoff = fixture()
            if no_time:
                rows[1].pop('reply_utc'); rows[1].pop('process_seconds')
            else:
                rows[1]['reply_utc'] = '2026-12-09T00:00:01+00:00'
            facts = build_common_facts(graph, rows, request, cutoff, {'max_age_seconds': .25})
            level = next(n for n in facts['features']['nodes'] if n['role'] == 'level')
            self.assertFalse(level['valid'])

    def test_plc_process_value_timestamp_does_not_replace_missing_reply_completion(self):
        graph, rows, request, cutoff = fixture()
        rows[1].pop('reply_utc')
        facts = build_common_facts(graph, rows, request, cutoff)
        self.assertFalse(next(n for n in facts['features']['nodes'] if n['id'] == 'level')['valid'])

    def test_real_zero_and_missing_zero_have_different_masks(self):
        graph, rows, request, cutoff = fixture()
        rows[6]['valid'] = False
        facts = build_common_facts(graph, rows, request, cutoff)
        packed = pack_node_features(facts)
        gc, gf = [packed['values'][packed['node_ids'].index(k)] for k in ('gc', 'gf')]
        self.assertEqual(gc[0], gf[0])
        self.assertEqual(gc[1], 0)
        self.assertEqual(gf[1], 1)
        self.assertIsNone(next(n for n in facts['features']['nodes'] if n['id'] == 'gc')['value'])

    def test_nonfinite_values_are_masked_and_never_turned_into_physical_zero(self):
        graph, rows, request, cutoff = fixture()
        rows[1]['value'] = float('nan')
        facts = build_common_facts(graph, rows, request, cutoff)
        self.assertIsNone(next(n for n in facts['features']['nodes'] if n['id'] == 'level')['value'])
        json.dumps(facts['features'], allow_nan=False)

    def test_reference_has_no_candidate_but_actual_error_is_retained(self):
        graph, rows, request, cutoff = fixture()
        request['is_request'] = False
        facts = build_common_facts(graph, rows, request, cutoff)
        self.assertIsNone(facts['features']['request']['value'])
        self.assertFalse(facts['features']['semantics']['candidate_minus_feedback']['valid'])
        self.assertTrue(facts['features']['semantics']['actual_setpoint_error']['valid'])

    def test_pressure_request_uses_pressure_loop_and_kpa(self):
        graph, rows, request, cutoff = fixture()
        request.update(target_id='PressureSP', value=2710, unit='kPa')
        facts = build_common_facts(graph, rows, request, cutoff)
        self.assertEqual(facts['features']['semantics']['actual_setpoint_error']['value'], 10)
        self.assertEqual(facts['features']['semantics']['candidate_minus_feedback']['value'], 20)
        self.assertEqual(facts['features']['semantics']['valve_command_minus_feedback']['value'], 0)
        self.assertEqual(len(facts['features']['nodes']), len(graph['nodes']))
        self.assertTrue(next(n for n in facts['features']['nodes'] if n['id'] == 'psp')['is_target'])

    def test_units_do_not_silently_change_or_convert(self):
        graph, rows, request, cutoff = fixture()
        rows[1]['unit'] = 'bar'
        with self.assertRaises(EngineeringFactError):
            build_common_facts(graph, rows, request, cutoff)
        rows[1]['unit'] = '%'
        self.assertEqual(next(n for n in build_common_facts(graph, rows, request, cutoff)['features']['nodes'] if n['id'] == 'level')['unit'], 'percent')

    def test_normalization_is_declared_and_shared_with_request(self):
        facts = self.facts({'normalization': {'lsp': {'offset': 44, 'scale': 2}}})
        sp = next(n for n in facts['features']['nodes'] if n['id'] == 'lsp')
        self.assertEqual(sp['normalized_value'], 0)
        self.assertEqual(facts['features']['request']['normalized_value'], .25)
        self.assertAlmostEqual(facts['features']['semantics']['actual_setpoint_error']['value'], -.8)

    def test_explicit_unknown_condition_and_edge_are_preserved(self):
        graph, rows, request, cutoff = fixture()
        next(n for n in graph['nodes'] if n['id'] == 'cond').pop('condition')
        facts = build_common_facts(graph, rows, request, cutoff)
        condition = next(n for n in facts['features']['nodes'] if n['id'] == 'cond')
        self.assertFalse(condition['condition_known'])
        self.assertFalse(condition['control_known'])
        self.assertFalse(next(e for e in facts['features']['edges'] if e['id'] == 'e4')['known'])

    def test_graph_integer_indices_and_type_vocab_are_supported(self):
        graph, rows, request, cutoff = fixture()
        graph['node_types'] = ['Variable', 'ControlRule', 'Point', 'Condition', 'Constraint']
        graph['relation_types'] = sorted({e['type'] for e in graph['edges']})
        index = {n['id']: i + 100 for i, n in enumerate(graph['nodes'])}
        for n in graph['nodes']:
            n['index'] = index[n['id']]; n['type_id'] = graph['node_types'].index(n.pop('type'))
        for e in graph['edges']:
            e['source'] = index[e['source']]; e['target'] = index[e['target']]
            e['type_id'] = graph['relation_types'].index(e.pop('type'))
        self.assertTrue(audit_information_equivalence(*export_equivalent_views(build_common_facts(graph, rows, request, cutoff)))['equivalent'])

    def test_existing_inverse_edges_and_string_availability_are_preserved(self):
        graph, rows, request, cutoff = fixture()
        graph.pop('availability'); graph['source_graph_availability'] = 'synthetic original and inverse relations'
        graph['edges'].append({'id': 'e1_inverse', 'source': 'lsp', 'target': 'point:single_plc:LevelSP', 'type': 'INV_MAPS_TO', 'is_inverse': True})
        facts = build_common_facts(graph, rows, request, cutoff)
        self.assertEqual(facts['manifest']['original_edge_count'], 4)
        self.assertEqual(facts['manifest']['inverse_edge_count'], 1)
        self.assertTrue(audit_information_equivalence(*export_equivalent_views(facts))['equivalent'])


class InformationParityTests(unittest.TestCase):
    def setUp(self):
        self.facts = build_common_facts(*fixture())
        self.left, self.right = export_equivalent_views(self.facts)

    def reject(self):
        self.assertFalse(audit_information_equivalence(self.left, self.right, raise_on_error=False)['equivalent'])
        with self.assertRaises(InformationEquivalenceError):
            audit_information_equivalence(self.left, self.right)

    def test_sparse_formats_are_equivalent_and_numeric_inputs_match(self):
        self.assertEqual(len(self.left['edge_triplets']), 4)
        self.assertEqual(len(self.right['edge_index']), 2)
        self.assertNotIn('adjacency', self.right)
        self.assertEqual(pack_node_features(self.left), pack_node_features(self.right))
        self.assertEqual(make_m2_view(self.facts), self.left)
        self.assertEqual(make_m3_view(self.facts), self.right)

    def test_missing_edge_is_detected_even_with_identical_claimed_hash(self):
        for v in (self.left, self.right):
            v['manifest']['features_sha256'] = 'SAME_UNTRUSTED_HASH'
        self.right['edge_index'][0].pop(); self.right['edge_index'][1].pop()
        self.right['edge_type'].pop(); self.right['edge_attributes'].pop()
        self.reject()

    def test_reverse_edge_is_detected(self):
        a, b = self.right['edge_index']
        a[0], b[0] = b[0], a[0]
        self.reject()

    def test_missing_condition_or_known_mask_is_rejected(self):
        for field in ('conditions', 'known'):
            left, right = export_equivalent_views(self.facts)
            right['edge_attributes'][0].pop(field)
            self.assertFalse(audit_information_equivalence(left, right, raise_on_error=False)['equivalent'])

    def test_changed_condition_is_detected(self):
        item = next(a for a in self.right['edge_attributes'] if a['id'] == 'e3')
        item['conditions'] = {'node': 'another-condition'}
        self.reject()

    def test_injected_future_field_is_rejected_even_when_both_arms_have_it(self):
        for view in (self.left, self.right):
            view['node_table'][0]['future_value'] = 1
        self.reject()

    def test_injected_top_level_label_is_rejected(self):
        self.right['future_targets'] = [46.5] * 240
        self.reject()

    def test_unused_relation_and_nested_label_cannot_hide_equal_hash_information(self):
        self.right['relation_types'].append('UNUSED_RELATION')
        self.reject()
        self.left, self.right = export_equivalent_views(self.facts)
        for view in (self.left, self.right):
            view['constraints'][0]['requirements']['Y_true'] = [46.9] * 240
        self.reject()

    def test_unit_change_is_detected(self):
        self.right['node_table'][0]['unit'] = 'bar'
        self.reject()

    def test_actual_normalization_is_validated_not_just_compared(self):
        for view in (self.left, self.right):
            node = next(n for n in view['node_table'] if n['id'] == 'level')
            node['normalized_value'] = 999
        self.reject()

    def test_semantics_cannot_swap_candidate_and_actual_setpoint(self):
        for view in (self.left, self.right):
            view['semantics']['actual_setpoint_error'] = copy.deepcopy(view['semantics']['candidate_minus_feedback'])
        self.reject()

    def test_missing_constraint_and_graph_scope_mismatch_are_detected(self):
        self.right['constraints'].pop()
        self.reject()
        self.right = make_m3_view(self.facts)
        self.right['manifest']['scope'] = 'another engineering graph'
        self.reject()

    def test_reordering_nodes_and_edges_with_correct_indices_keeps_information(self):
        previous = self.right['node_table']
        self.right['node_table'] = list(reversed(previous))
        new_index = {n['id']: i for i, n in enumerate(self.right['node_table'])}
        self.right['edge_index'] = [[new_index[previous[i]['id']] for i in row] for row in self.right['edge_index']]
        for key in ('edge_index',):
            self.right[key] = [list(reversed(row)) for row in self.right[key]]
        self.right['edge_type'].reverse(); self.right['edge_attributes'].reverse()
        self.assertTrue(audit_information_equivalence(self.left, self.right)['equivalent'])

    def test_metadata_is_not_a_feature_or_a_substitute_for_comparison(self):
        self.right['manifest']['source_ref'] = 'E:/new-manifest-only/reference.json'
        self.assertTrue(audit_information_equivalence(self.left, self.right)['equivalent'])
        self.right['node_table'][0]['source_ref'] = 'E:/leak/reference.json'
        self.reject()


class ComparisonContractTests(unittest.TestCase):
    def manifests(self):
        template = {'history_encoder': {'type': 'GRU', 'width': 64}, 'prediction_head': {'width': 720},
                    'loss': {'trajectory': 1, 'summary': 1}, 'splits': ['grouped-f1'], 'seeds': [11, 23, 47],
                    'evaluation_contract': 'frozen-evaluation-v1', 'output_contract': [240, 3],
                    'search_budget': {'trials': 4}, 'trainable_parameters': 1000}
        return {k: dict(copy.deepcopy(template), inputs=v) for k, v in {
            'M0': ['current', 'action'], 'M1': ['history', 'action'],
            'M2': ['history', 'action', 'flat_engineering'], 'M3': ['history', 'action', 'graph_engineering']}.items()}

    def test_exact_capacity_boundary_and_controls_pass(self):
        models = self.manifests(); models['M0']['trainable_parameters'] = 900; models['M3']['trainable_parameters'] = 1100
        self.assertTrue(audit_comparison_contract(models)['equivalent'])

    def test_over_capacity_and_different_seed_split_or_loss_fail(self):
        for field, value in [('trainable_parameters', 1101), ('seeds', [99]), ('splits', ['test-used-for-selection']), ('loss', {'summary': 7})]:
            models = self.manifests(); models['M3'][field] = value
            self.assertFalse(audit_comparison_contract(models, raise_on_error=False)['equivalent'])

    def test_old_s3_alone_does_not_qualify_as_m2_information_parity(self):
        models = self.manifests(); models['M2']['inputs'] = ['history', 'action', 'old_s3']
        with self.assertRaises(InformationEquivalenceError):
            audit_comparison_contract(models)

    def test_baselines_do_not_claim_neural_capacity_or_loss_equivalence(self):
        models = self.manifests()
        models['M0'].update(history_encoder=None, trainable_parameters=12, loss='current_only_baseline')
        models['M1']['trainable_parameters'] = 35
        models['XGB'] = {'splits': ['grouped-f1'], 'seeds': [11, 23, 47],
                         'evaluation_contract': 'frozen-evaluation-v1', 'output_contract': [240, 3]}
        result = audit_comparison_contract(models)
        self.assertEqual(result['capacity_control_scope'], ['M2', 'M3'])

    def test_declared_m1_shared_backbone_is_checked_when_claimed(self):
        models = self.manifests()
        models['M1'].update(shared_history_backbone=True, history_encoder={'different': True})
        self.assertFalse(audit_comparison_contract(models, raise_on_error=False)['equivalent'])


class RelationControlTests(unittest.TestCase):
    def setUp(self):
        self.facts = build_common_facts(*fixture())

    def test_seeded_shuffle_preserves_counts_nodes_and_all_nonrelation_facts(self):
        before = copy.deepcopy(self.facts)
        control = make_relation_control(self.facts)
        self.assertEqual(control, make_relation_control(self.facts, seed=11))
        self.assertEqual(self.facts, before)
        for key in ('nodes', 'request', 'constraints', 'semantics'):
            self.assertEqual(control['features'][key], self.facts['features'][key])
        self.assertEqual(Counter(e['relation'] for e in control['features']['edges']), Counter(e['relation'] for e in self.facts['features']['edges']))
        for a, b in zip(control['features']['edges'], self.facts['features']['edges']):
            self.assertEqual({k:v for k,v in a.items() if k != 'relation'}, {k:v for k,v in b.items() if k != 'relation'})
        self.assertTrue(control['manifest']['ablation']['not_real_engineering_facts'])
        self.assertGreater(control['manifest']['ablation']['changed_edges'], 0)
        self.assertTrue(audit_information_equivalence(*export_equivalent_views(control))['equivalent'])

    def test_remove_edges_exports_empty_sparse_edges_to_both_views(self):
        control = make_relation_control(self.facts, 'remove_edges')
        left, right = export_equivalent_views(control)
        self.assertEqual(left['edge_triplets'], [])
        self.assertEqual(right['edge_index'], [[], []])
        self.assertEqual(right['edge_type'], [])
        self.assertEqual(right['relation_types'], [])
        self.assertEqual(control['features']['nodes'], self.facts['features']['nodes'])
        self.assertEqual(control['features']['semantics'], self.facts['features']['semantics'])
        self.assertEqual(control['manifest']['ablation']['exported_edge_count'], 0)

    def test_provenance_and_labels_in_metadata_do_not_select_permutation(self):
        other = copy.deepcopy(self.facts)
        other['manifest'].update(trial_id='another-trial', run_id='another-run', labels={'future': 999})
        self.assertEqual(make_relation_control(other)['features'], make_relation_control(self.facts)['features'])
        self.assertFalse(make_relation_control(other)['manifest']['ablation']['selection_uses_labels_or_source_identities'])

    def test_one_control_cannot_silently_be_compared_as_original_engineering_facts(self):
        original = make_m2_view(self.facts)
        changed = make_m3_view(make_relation_control(self.facts))
        self.assertFalse(audit_information_equivalence(original, changed, raise_on_error=False)['equivalent'])

    def test_invalid_mode_and_nonexplicit_seed_are_rejected(self):
        with self.assertRaises(EngineeringFactError):
            make_relation_control(self.facts, 'choose_by_risk_labels')
        with self.assertRaises(EngineeringFactError):
            make_relation_control(self.facts, seed='trial-id')


if __name__ == '__main__':
    unittest.main()
