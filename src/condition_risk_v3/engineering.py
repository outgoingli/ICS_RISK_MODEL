"""Shared, predecision engineering information for the M2/M3 comparison.

Canonical values are null + masks when unknown. ``pack_node_features`` is the
only numeric packing boundary and fills unknowns with zero plus separate masks.
M2 uses sparse named triples; M3 uses indexed directed edges. Neither export
adds a graph embedding, a dense adjacency matrix, labels, or future values.
Everything in ``manifest`` is audit metadata, never a model feature.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import random
from datetime import datetime


FACT_SCHEMA = 'common-engineering-facts-v1'
VIEW_SCHEMA = 'common-engineering-view-v1'
NODE_KEYS = {'id', 'type', 'role', 'value', 'valid', 'age_seconds', 'age_valid',
             'age_basis', 'unit', 'unit_known', 'control_known', 'is_target',
             'condition', 'condition_known', 'normalization', 'normalized_value', 'normalized_valid'}
EDGE_KEYS = {'id', 'source', 'relation', 'target', 'known', 'conditions', 'is_inverse'}
SHARED_KEYS = {'request', 'constraints', 'semantics'}
VIEW_KEYS = {'schema', 'view', 'node_table', 'relation_types', 'edge_attributes', 'manifest', *SHARED_KEYS}
PROHIBITED = {'trial', 'trial_id', 'run_id', 'batch_id', 'source_ref', 'source_path',
              'source_hash', 'sha256', 'path', 'utc', 'cutoff', 'graph_version',
              'labels', 'outcomes', 'future_targets', 'targets', 'Y', 'predictions', 'cci'}
TARGETS = {
    'LevelSP': {'setpoint_role': 'original_LevelSP', 'feedback_role': 'level',
                'valve_command_role': 'product_command', 'valve_feedback_role': 'product_feedback'},
    'PressureSP': {'setpoint_role': 'pressure_setpoint', 'feedback_role': 'pressure',
                   'valve_command_role': 'purge_command', 'valve_feedback_role': 'purge_feedback'},
}
UNIT_ALIASES = {'%': 'percent', 'percentage': 'percent', 'pct': 'percent',
                'kpa': 'kPa', 'bool': 'boolean', 'kmol / h': 'kmol/h'}
CONSTRAINT_KEYS = {'min', 'max', 'lower', 'upper', 'minimum', 'maximum', 'minimum_kmol',
                   'inclusive', 'lower_inclusive', 'upper_inclusive', 'strict', 'operator',
                   'unit', 'role', 'variable', 'property', 'kind', 'layer', 'known',
                   'condition', 'conditions', 'enabled', 'metering_boundary',
                   'delivery_boundary_confirmed', 'required_kmol', 'normalizer', 'weight'}


class EngineeringFactError(ValueError):
    """Malformed or temporally unsafe feature facts."""


class InformationEquivalenceError(EngineeringFactError):
    def __init__(self, report):
        self.report = report
        super().__init__('Engineering information differs: ' + '; '.join(
            str(v.get('path', v.get('reason'))) for v in report['differences'][:8]))


def _finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def _utc(value):
    if value is None:
        return None
    result = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    if result.tzinfo is None:
        raise EngineeringFactError('UTC availability timestamps must carry a timezone')
    return result.timestamp()


def _unit(value):
    return UNIT_ALIASES.get(str(value).lower(), str(value)) if value is not None else None


def _safe_feature(value, path='features'):
    """Reject labels/lineage even if somebody gives both views the same bad hash."""
    if isinstance(value, dict):
        for key, child in value.items():
            if not isinstance(key, str):
                raise EngineeringFactError(path + ': feature keys must be strings')
            if (key in PROHIBITED or 'future' in key.lower() or key.lower().endswith('_utc') or
                    key.lower().startswith(('y_', 'label', 'outcome', 'prediction'))):
                raise EngineeringFactError(path + '.' + key + ': prohibited feature field')
            _safe_feature(child, path + '.' + key)
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _safe_feature(child, path + '[' + str(index) + ']')
    elif isinstance(value, str):
        if (re.match(r'^[A-Za-z]:[\\/]', value) or '://' in value or
                re.match(r'^\d{4}-\d\d-\d\d[T ]', value) or
                value.startswith(('/home/', '/Users/', '/tmp/', 'trial:', 'run:'))):
            raise EngineeringFactError(path + ': lineage/path/time string cannot be a feature')
    elif value is not None and not isinstance(value, (bool, int, float)):
        raise EngineeringFactError(path + ': unsupported feature type')
    elif isinstance(value, float) and not math.isfinite(value):
        raise EngineeringFactError(path + ': nonfinite feature')


def _norm(spec=None):
    spec = spec or {}
    if spec.get('method', 'affine') != 'affine':
        raise EngineeringFactError('only explicit affine normalization is supported')
    known = spec.get('known', True)
    if not isinstance(known, bool):
        raise EngineeringFactError('normalization.known must be boolean')
    offset, scale = spec.get('offset', 0.0), spec.get('scale', 1.0)
    if not _finite(offset) or not _finite(scale) or scale <= 0:
        raise EngineeringFactError('normalization needs finite offset and positive scale')
    return {'method': 'affine', 'offset': float(offset), 'scale': float(scale), 'known': known}


def _normalized(value, valid, normalization):
    known = valid and normalization['known']
    return ((value - normalization['offset']) / normalization['scale'] if known else None), known


def _availability(row, cutoff, max_age):
    try:
        wall = _utc(row.get('reply_utc', row.get('reply_completed_utc')))
        limit = _utc(cutoff.get('utc'))
    except (ValueError, TypeError) as exc:
        return False, None, None, 'invalid_timestamp: ' + str(exc), None
    process, p_limit = row.get('process_seconds'), cutoff.get('process_seconds')
    comparable = False
    if limit is not None and wall is None:
        return False, None, None, 'reply_completion_missing_for_wall_cutoff', None
    if wall is not None and limit is not None:
        comparable = True
        if wall >= limit:
            return False, None, None, 'reply_not_strictly_before_cutoff', wall
    if _finite(process) and _finite(p_limit):
        comparable = True
        if process > p_limit:
            return False, None, None, 'process_time_after_cutoff', wall
        if limit is None and process == p_limit:
            return False, None, None, 'process_only_availability_not_strictly_before_cutoff', None
    if not comparable:
        return False, None, None, 'availability_timestamp_not_verifiable', wall
    if wall is not None and limit is not None:
        age, basis, order = limit - wall, 'wall_seconds', wall
    else:
        age, basis, order = p_limit - process, 'process_seconds', process
    if max_age is not None and age > max_age:
        return False, age, basis, 'stale_at_cutoff', order
    return True, age, basis, None, order


def build_common_facts(graph, role_snapshot, request, cutoff, policy=None):
    """Build both arms' sole engineering fact source from time-qualified inputs.

    ``policy`` may be the full condition_risk_v3 policy. Optional engineering
    overrides: ``normalization`` keyed by node id/role/default, ``constraints``
    keyed by constraint node id, ``target_bindings`` keyed by target id, and
    ``max_age_seconds``. No fitted transform is inferred from this sample.
    Snapshot rows may contain provenance, but it is kept only in the manifest.
    Future rows are excluded before selecting the newest eligible reading.
    """
    policy = policy or {}
    settings = policy.get('engineering', policy)
    max_age = settings.get('max_age_seconds', policy.get('quality', {}).get('maximum_reply_age_wall_seconds'))
    if max_age is not None and (not _finite(max_age) or max_age < 0):
        raise EngineeringFactError('max_age_seconds must be finite and nonnegative')
    if not isinstance(cutoff, dict) or not (_finite(cutoff.get('process_seconds')) or cutoff.get('utc')):
        raise EngineeringFactError('cutoff needs a process clock or timezone-qualified UTC')
    _utc(cutoff.get('utc'))
    raw_nodes = graph.get('nodes', [])
    raw_nodes = [dict(value, id=key) for key, value in raw_nodes.items()] if isinstance(raw_nodes, dict) else list(raw_nodes)
    ids = [str(n.get('id', n.get('node_id', ''))) for n in raw_nodes]
    if not ids or any(not item for item in ids) or len(set(ids)) != len(ids):
        raise EngineeringFactError('graph needs unique, nonempty node ids')
    index_to_id = {n.get('index', i): ids[i] for i, n in enumerate(raw_nodes)}
    static = dict(zip(ids, raw_nodes))
    by_role = {n['role']: node_id for node_id, n in static.items() if n.get('role')}
    target_id = request.get('target_id')
    binding = {**TARGETS.get(target_id, {}), **settings.get('target_bindings', {}).get(target_id, {})}
    chosen, exclusions, provenance = {}, [], []
    for row in role_snapshot:
        if not isinstance(row, dict):
            raise EngineeringFactError('snapshot rows must be objects')
        role = row.get('role')
        node_id = row.get('node_id') or by_role.get(role)
        if node_id not in static:
            exclusions.append({'role': role, 'reason': 'role_node_not_in_selected_graph'})
            continue
        available, age, basis, reason, order = _availability(row, cutoff, max_age)
        if not available:
            exclusions.append({'role': role, 'node_id': node_id, 'reason': reason})
            continue
        if node_id not in chosen or order > chosen[node_id][0]:
            chosen[node_id] = (order, row, age, basis)
    nodes = []
    normalization = settings.get('normalization', {})
    constraints = []
    for node_id in sorted(ids):
        src = static[node_id]
        node_type = src.get('type', src.get('node_type'))
        if node_type is None:
            vocab = graph.get('node_types', [])
            node_type = vocab[src['type_id']] if isinstance(src.get('type_id'), int) and 0 <= src['type_id'] < len(vocab) else 'Unknown'
        role = src.get('role')
        selected = chosen.get(node_id)
        row, age, age_basis = (selected[1], selected[2], selected[3]) if selected else ({}, None, None)
        observed_unit, static_unit = _unit(row.get('unit')), _unit(src.get('unit'))
        if observed_unit and static_unit and observed_unit != static_unit:
            raise EngineeringFactError(node_id + ': observed unit disagrees with engineering unit')
        unit = observed_unit or static_unit
        valid = row.get('valid') is True and _finite(row.get('value'))
        norm = _norm(normalization.get(node_id, normalization.get(role, normalization.get('default'))))
        val = float(row['value']) if valid else None
        normalized, normalized_valid = _normalized(val, valid, norm)
        condition = src.get('condition', src.get('condition_expression'))
        node = {'id': node_id, 'type': str(node_type), 'role': role, 'value': val,
                'valid': valid, 'age_seconds': age, 'age_valid': age is not None, 'age_basis': age_basis,
                'unit': unit, 'unit_known': unit is not None,
                'control_known': src.get('control_known', node_type != 'Unknown' and (node_type != 'Condition' or condition is not None)),
                'is_target': role == binding.get('setpoint_role') or node_id == 'point:single_plc:' + str(target_id),
                'condition': copy.deepcopy(condition), 'condition_known': condition is not None,
                'normalization': norm, 'normalized_value': normalized, 'normalized_valid': normalized_valid}
        nodes.append(node)
        if selected:
            provenance.append({'node_id': node_id, 'role': role, 'source_ref': row.get('source_ref', row.get('raw_line')),
                               'reply_utc': row.get('reply_utc', row.get('reply_completed_utc')),
                               'process_seconds': row.get('process_seconds')})
        requirement = src.get('constraint_requirement')
        override = settings.get('constraints', {}).get(node_id)
        if requirement is not None or override is not None or node_type == 'Constraint':
            req = {key: copy.deepcopy(value) for key, value in (requirement or {}).items() if key in CONSTRAINT_KEYS}
            req.update({key: copy.deepcopy(value) for key, value in (override or {}).items() if key in CONSTRAINT_KEYS})
            constraints.append({'id': node_id, 'known': bool(req) and req.get('known', True), 'requirements': req})
    edges = []
    for i, edge in enumerate(graph.get('edges', graph.get('relations', []))):
        source, target = edge.get('source'), edge.get('target')
        source = index_to_id.get(source) if isinstance(source, int) else source
        target = index_to_id.get(target) if isinstance(target, int) else target
        relation = edge.get('type', edge.get('relation'))
        if relation is None:
            vocab = graph.get('relation_types', [])
            relation = vocab[edge['type_id']] if isinstance(edge.get('type_id'), int) and 0 <= edge['type_id'] < len(vocab) else None
        if source not in static or target not in static or not isinstance(relation, str):
            raise EngineeringFactError('edge references an unknown node/relation')
        edges.append({'id': str(edge.get('id', 'edge:' + str(i))), 'source': source, 'relation': relation,
                      'target': target, 'known': edge.get('known', edge.get('known_mask', True)),
                      'is_inverse': edge.get('is_inverse', False),
                      'conditions': copy.deepcopy(edge.get('conditions', edge.get('condition')))})
    edges.sort(key=lambda e: (e['source'], e['relation'], e['target'], e['id']))
    roles = {n['role']: n for n in nodes if n['role']}
    sp, pv = roles.get(binding.get('setpoint_role')), roles.get(binding.get('feedback_role'))
    is_request = request.get('is_request')
    if not isinstance(is_request, bool):
        raise EngineeringFactError('request.is_request must be boolean')
    req_unit = _unit(request.get('unit'))
    if req_unit and pv and pv['unit_known'] and req_unit != pv['unit']:
        raise EngineeringFactError('request and feedback units disagree')
    req_value = request.get('value', request.get('requested_value')) if is_request else None
    req_valid = is_request and _finite(req_value)
    req_norm = _norm(settings.get('request_normalization', sp['normalization'] if sp else normalization.get('default')))
    req_normalized, req_normalized_valid = _normalized(req_value, req_valid, req_norm)
    req = {'target_id': target_id, 'is_request': is_request, 'value': float(req_value) if req_valid else None,
           'valid': req_valid, 'unit': req_unit, 'unit_known': req_unit is not None,
           'original_value': sp['value'] if sp else None, 'original_valid': bool(sp and sp['valid']),
           'normalization': req_norm, 'normalized_value': req_normalized, 'normalized_valid': req_normalized_valid}
    def diff(left, right, value_left=None, valid_left=None, fallback_left='request.value'):
        known = (left['valid'] if left else valid_left is True) and bool(right and right['valid'])
        left_value = left['value'] if left else value_left
        unit = right['unit'] if right else req_unit
        left_unit = left['unit'] if left else req_unit
        known = bool(known and unit is not None and left_unit == unit)
        return {'value': left_value - right['value'] if known else None, 'valid': known,
                'unit': 'percentage_points' if unit == 'percent' else unit,
                'operands': [left['id'] if left else fallback_left, right['id'] if right else binding.get('feedback_role')]}
    semantics = {'actual_setpoint_error': diff(sp, pv, fallback_left=binding.get('setpoint_role', 'unknown_setpoint')),
                 'candidate_minus_feedback': diff(None, pv, req['value'], req['valid']),
                 'valve_command_minus_feedback': diff(roles.get(binding.get('valve_command_role')), roles.get(binding.get('valve_feedback_role')), fallback_left=binding.get('valve_command_role', 'unknown_command'))}
    run = roles.get('RUN')
    run_known = bool(run and run['valid'] and run['value'] in (0, 1))
    semantics['not_run'] = {'value': 1.0 - run['value'] if run_known else None, 'valid': run_known,
                            'unit': 'indicator', 'operands': [run['id'] if run else 'RUN']}
    features = {'nodes': nodes, 'edges': edges, 'request': req, 'constraints': constraints, 'semantics': semantics}
    _validate_features(features)
    availability = graph.get('availability', graph.get('source_graph_availability'))
    source_scope = availability.get('scope', 'provided_engineering_graph') if isinstance(availability, dict) else (availability or 'provided_engineering_graph')
    manifest = {'graph_version': graph.get('graph_version'),
                'scope': settings.get('scope', source_scope),
                'cutoff': copy.deepcopy(cutoff), 'selected_sources': provenance, 'excluded_rows': exclusions,
                'request_original_value_supplied': request.get('original_value'),
                'request_original_value_policy': 'actual setpoint feature comes from qualified PLC node; supplied nominal retained only as metadata',
                'raw_graph_node_count': len(nodes), 'raw_graph_edge_count': len(edges),
                'original_edge_count': sum(not e['is_inverse'] for e in edges),
                'inverse_edge_count': sum(e['is_inverse'] for e in edges),
                'normalization_provenance': copy.deepcopy(settings.get('normalization_provenance')),
                'features_sha256': _digest(features), 'outcomes_used_as_features': False}
    return {'schema': FACT_SCHEMA, 'features': features, 'manifest': manifest}


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()).hexdigest()


def _validate_features(features):
    if set(features) != {'nodes', 'edges', *SHARED_KEYS}:
        raise EngineeringFactError('unexpected or missing common feature fields')
    _safe_feature(features)
    ids = []
    for node in features['nodes']:
        if set(node) != NODE_KEYS:
            raise EngineeringFactError('node schema differs: ' + str(set(node) ^ NODE_KEYS))
        ids.append(node['id'])
        for key in ('valid', 'age_valid', 'unit_known', 'control_known', 'is_target', 'condition_known', 'normalized_valid'):
            if not isinstance(node[key], bool):
                raise EngineeringFactError(node['id'] + '.' + key + ': mask must be boolean')
        _check_value(node, 'value', 'valid')
        _check_value(node, 'age_seconds', 'age_valid')
        if node['age_valid'] and node['age_seconds'] < 0:
            raise EngineeringFactError('negative source age')
        if node['unit_known'] != (node['unit'] is not None) or node['condition_known'] != (node['condition'] is not None):
            raise EngineeringFactError('unit/condition known-mask mismatch')
        _check_norm(node)
    if len(set(ids)) != len(ids):
        raise EngineeringFactError('duplicate node id')
    for edge in features['edges']:
        if set(edge) != EDGE_KEYS or edge['source'] not in ids or edge['target'] not in ids or not isinstance(edge['known'], bool) or not isinstance(edge['is_inverse'], bool):
            raise EngineeringFactError('invalid edge schema/node/known mask')
    if len({e['id'] for e in features['edges']}) != len(features['edges']):
        raise EngineeringFactError('duplicate edge id would make condition binding ambiguous')
    request = features['request']
    allowed_request = {'target_id', 'is_request', 'value', 'valid', 'unit', 'unit_known', 'original_value', 'original_valid', 'normalization', 'normalized_value', 'normalized_valid'}
    if set(request) != allowed_request:
        raise EngineeringFactError('request schema differs')
    _check_value(request, 'value', 'valid')
    _check_value(request, 'original_value', 'original_valid')
    _check_norm(request)
    if not request['is_request'] and (request['valid'] or request['value'] is not None):
        raise EngineeringFactError('reference cannot have a candidate value')
    if not isinstance(request['is_request'], bool) or request['unit_known'] != (request['unit'] is not None):
        raise EngineeringFactError('request flag/unit mask mismatch')
    for constraint in features['constraints']:
        if set(constraint) != {'id', 'known', 'requirements'} or not isinstance(constraint['known'], bool) or not isinstance(constraint['requirements'], dict):
            raise EngineeringFactError('constraint schema/known mask differs')
        if not set(constraint['requirements']).issubset(CONSTRAINT_KEYS):
            raise EngineeringFactError('constraint requirements contain undeclared feature fields')
    if set(features['semantics']) != {'actual_setpoint_error', 'candidate_minus_feedback', 'valve_command_minus_feedback', 'not_run'}:
        raise EngineeringFactError('derived semantic fields missing/different')
    lookup = {n['id']: n for n in features['nodes']}
    lookup['request.value'] = request
    for name, semantic in features['semantics'].items():
        if set(semantic) != {'value', 'valid', 'unit', 'operands'}:
            raise EngineeringFactError('semantic schema differs: ' + name)
        _check_value(semantic, 'value', 'valid')
        operands = semantic['operands']
        if not isinstance(operands, list) or len(operands) != (1 if name == 'not_run' else 2):
            raise EngineeringFactError('invalid semantic operands')
        if name == 'actual_setpoint_error' and operands[0] == 'request.value':
            raise EngineeringFactError('actual setpoint error cannot use the candidate')
        if name == 'candidate_minus_feedback' and operands[0] != 'request.value':
            raise EngineeringFactError('candidate error must use the candidate')
        values = [lookup.get(item) for item in operands]
        known = all(v and v['valid'] for v in values)
        expected = None
        if name == 'not_run':
            known = bool(known and values[0]['value'] in (0, 1))
            expected = 1.0 - values[0]['value'] if known else None
        else:
            known = bool(known and values[0]['unit'] is not None and values[0]['unit'] == values[1]['unit'])
            expected = values[0]['value'] - values[1]['value'] if known else None
        if semantic['valid'] != known or (known and not math.isclose(semantic['value'], expected, rel_tol=1e-12, abs_tol=1e-12)):
            raise EngineeringFactError('derived semantics disagree with their actual operands: ' + name)


def _check_value(obj, value_key, mask_key):
    if not isinstance(obj[mask_key], bool) or (obj[mask_key] and not _finite(obj[value_key])) or (not obj[mask_key] and obj[value_key] is not None):
        raise EngineeringFactError(value_key + ': known finite value or unknown null required')


def _check_norm(obj):
    spec = obj['normalization']
    if set(spec) != {'method', 'offset', 'scale', 'known'} or spec['method'] != 'affine' or _norm(spec) != spec:
        raise EngineeringFactError('normalization schema differs')
    expected, valid = _normalized(obj['value'], obj['valid'], spec)
    _check_value(obj, 'normalized_value', 'normalized_valid')
    if valid != obj['normalized_valid'] or (valid and not math.isclose(expected, obj['normalized_value'], rel_tol=1e-12, abs_tol=1e-12)):
        raise EngineeringFactError('actual normalized value disagrees with value/offset/scale')


def make_m2_view(facts):
    features = facts['features']
    _validate_features(features)
    return {'schema': VIEW_SCHEMA, 'view': 'M2', 'node_table': copy.deepcopy(features['nodes']),
            'relation_types': sorted({e['relation'] for e in features['edges']}),
            'edge_triplets': [[e['source'], e['relation'], e['target']] for e in features['edges']],
            'edge_attributes': [{k: copy.deepcopy(v) for k, v in e.items() if k not in {'source', 'relation', 'target'}} for e in features['edges']],
            **{key: copy.deepcopy(features[key]) for key in SHARED_KEYS}, 'manifest': copy.deepcopy(facts['manifest'])}


def make_m3_view(facts):
    result = make_m2_view(facts)
    result['view'] = 'M3'
    indices = {n['id']: i for i, n in enumerate(result['node_table'])}
    triples = result.pop('edge_triplets')
    result['edge_index'] = [[indices[t[0]] for t in triples], [indices[t[2]] for t in triples]]
    result['edge_type'] = [result['relation_types'].index(t[1]) for t in triples]
    return result


def export_equivalent_views(facts):
    """Return (M2, M3), rejecting any representation loss before export."""
    left, right = make_m2_view(facts), make_m3_view(facts)
    audit_information_equivalence(left, right)
    return left, right


def make_relation_control(facts, mode='shuffle_relations', seed=11):
    """Create an explicit offline ablation, never a new engineering assertion.

    Only edge relation labels are permuted, or all edges are removed. Values,
    masks, nodes, request, constraints and semantics are bit-for-bit preserved.
    The seed never depends on sample identities, labels or outcomes. Export
    this returned fact object to BOTH M2 and M3. Edge removal creates an E=0
    layout, so it requires its own frozen numeric layout/model construction.
    """
    if mode not in {'shuffle_relations', 'remove_edges'}:
        raise EngineeringFactError('unknown relation control mode')
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise EngineeringFactError('relation control seed must be an explicit integer')
    _validate_features(facts['features'])
    result = copy.deepcopy(facts)
    before = facts['features']['edges']
    base_digest = _digest(facts['features'])
    repaired_identity = False
    if mode == 'shuffle_relations':
        relations = [e['relation'] for e in before]
        random.Random(seed).shuffle(relations)
        # A tiny graph can draw the identity permutation. Repair that case
        # without looking at outcomes/identities so it is an actual control.
        if relations == [e['relation'] for e in before] and len(set(relations)) > 1:
            relations = relations[1:] + relations[:1]
            repaired_identity = True
        for edge, relation in zip(result['features']['edges'], relations):
            edge['relation'] = relation
        changed = sum(a['relation'] != b['relation'] for a, b in zip(before, result['features']['edges']))
    else:
        result['features']['edges'] = []
        changed = len(before)
    _validate_features(result['features'])
    result['manifest']['features_sha256'] = _digest(result['features'])
    result['manifest']['scope'] = str(facts['manifest'].get('scope', 'provided_engineering_graph')) + '; offline_relation_control:' + mode
    result['manifest']['ablation'] = {
        'mode': mode, 'seed': seed, 'synthetic_control': True,
        'not_real_engineering_facts': True, 'not_new_collection': True,
        'source_features_sha256': base_digest,
        'control_features_sha256': result['manifest']['features_sha256'],
        'original_edge_count': len(before), 'exported_edge_count': len(result['features']['edges']),
        'changed_edges': changed, 'node_values_changed': False,
        'request_constraints_semantics_changed': False,
        'selection_uses_labels_or_source_identities': False,
        'relation_counts_preserved': mode == 'shuffle_relations',
        'permutation_algorithm': 'local seeded random shuffle; identity draw rotates once when multiple relation types exist',
        'identity_permutation_repaired': repaired_identity,
        'both_M2_and_M3_must_use_this_same_control': True,
    }
    return result


def _decode(view):
    expected = VIEW_KEYS | ({'edge_triplets'} if view.get('view') == 'M2' else {'edge_index', 'edge_type'})
    if view.get('view') not in {'M2', 'M3'} or view.get('schema') != VIEW_SCHEMA or set(view) != expected:
        raise EngineeringFactError('unexpected/missing view feature fields or schema')
    nodes, attrs, vocab = view['node_table'], view['edge_attributes'], view['relation_types']
    if len(set(vocab)) != len(vocab):
        raise EngineeringFactError('duplicate relation vocabulary')
    if view['view'] == 'M2':
        triples = view['edge_triplets']
    else:
        index, types = view['edge_index'], view['edge_type']
        if len(index) != 2 or len(index[0]) != len(index[1]) or len(index[0]) != len(types):
            raise EngineeringFactError('ragged edge_index/type')
        triples = []
        for source, target, rel in zip(index[0], index[1], types):
            if any(not isinstance(i, int) or isinstance(i, bool) for i in (source, target, rel)) or not (0 <= source < len(nodes) and 0 <= target < len(nodes) and 0 <= rel < len(vocab)):
                raise EngineeringFactError('edge index outside node/relation vocabulary')
            triples.append([nodes[source]['id'], vocab[rel], nodes[target]['id']])
    if len(attrs) != len(triples) or any(len(t) != 3 for t in triples):
        raise EngineeringFactError('edge attributes/triples differ in length')
    edges = []
    for triple, attr in zip(triples, attrs):
        if set(attr) != {'id', 'known', 'conditions', 'is_inverse'} or triple[1] not in vocab:
            raise EngineeringFactError('edge known/condition attributes missing or invalid relation')
        edges.append({'source': triple[0], 'relation': triple[1], 'target': triple[2], **copy.deepcopy(attr)})
    if set(vocab) != {e['relation'] for e in edges}:
        raise EngineeringFactError('unused/missing relation vocabulary can carry unequal information')
    features = {'nodes': copy.deepcopy(nodes), 'edges': edges, **{k: copy.deepcopy(view[k]) for k in SHARED_KEYS}}
    _validate_features(features)
    features['nodes'].sort(key=lambda n: n['id'])
    features['edges'].sort(key=lambda e: json.dumps(e, sort_keys=True))
    features['constraints'].sort(key=lambda c: json.dumps(c, sort_keys=True))
    return features


def _differences(left, right, path='features'):
    result = []
    if type(left) is not type(right):
        return [{'path': path, 'reason': 'type mismatch', 'left': left, 'right': right}]
    if isinstance(left, dict):
        for key in sorted(set(left) | set(right)):
            if key not in left or key not in right:
                result.append({'path': path + '.' + key, 'reason': 'field missing in one arm'})
            else:
                result.extend(_differences(left[key], right[key], path + '.' + key))
    elif isinstance(left, list):
        if len(left) != len(right):
            result.append({'path': path, 'reason': 'length mismatch', 'left': len(left), 'right': len(right)})
        for i, (a, b) in enumerate(zip(left, right)):
            result.extend(_differences(a, b, path + '[' + str(i) + ']'))
    elif left != right:
        result.append({'path': path, 'reason': 'value mismatch', 'left': left, 'right': right})
    return result


def audit_information_equivalence(left, right, *, raise_on_error=True):
    """Compare actual decoded information; claimed hashes are never sufficient."""
    differences, decoded = [], []
    for side, view in [('left', left), ('right', right)]:
        try:
            decoded.append(_decode(view))
        except (EngineeringFactError, KeyError, TypeError, ValueError, IndexError) as exc:
            differences.append({'path': side, 'reason': str(exc)})
            decoded.append(None)
    if all(v is not None for v in decoded):
        differences.extend(_differences(*decoded))
        for key in ('graph_version', 'scope'):
            if left.get('manifest', {}).get(key) != right.get('manifest', {}).get(key):
                differences.append({'path': 'manifest.' + key, 'reason': 'engineering version/scope mismatch'})
    report = {'equivalent': not differences, 'differences': differences,
              'compared_actual_fields_not_claimed_hashes': True,
              'dense_adjacency_used': False,
              'node_count': len(decoded[0]['nodes']) if decoded[0] else None,
              'edge_count': len(decoded[0]['edges']) if decoded[0] else None}
    if differences and raise_on_error:
        raise InformationEquivalenceError(report)
    return report


def pack_node_features(view_or_facts, unknown_fill=0.0):
    """Zero + independent masks for numeric network inputs; no audit metadata."""
    if unknown_fill != 0:
        raise EngineeringFactError('frozen unknown_numeric_fill is zero')
    features = view_or_facts.get('features')
    if features is None:
        features = _decode(view_or_facts)
    _validate_features(features)
    columns = ['value', 'valid', 'normalized_value', 'normalized_valid', 'age_seconds',
               'age_valid', 'unit_known', 'control_known', 'is_target', 'condition_known']
    nodes = features['nodes']
    types = sorted({n['type'] for n in nodes})
    units = sorted({n['unit'] for n in nodes if n['unit'] is not None})
    return {'node_ids': [n['id'] for n in nodes], 'columns': columns,
            'values': [[float(n[k]) if n[k] is not None else 0.0 for k in columns] for n in nodes],
            'node_types': types, 'node_type_index': [types.index(n['type']) for n in nodes],
            'units': units, 'unit_index': [units.index(n['unit']) if n['unit_known'] else -1 for n in nodes]}


def audit_comparison_contract(manifests, *, relative_tolerance=0.10, raise_on_error=True):
    """Validate declared M0–M3 comparison controls, without training anything."""
    differences = []
    if not _finite(relative_tolerance) or not 0 <= relative_tolerance <= .10:
        differences.append({'path': 'relative_tolerance', 'reason': 'cannot relax frozen ±10% capacity control'})
    required_inputs = {'M0': ['current', 'action'], 'M1': ['history', 'action'],
                       'M2': ['history', 'action', 'flat_engineering'],
                       'M3': ['history', 'action', 'graph_engineering']}
    if not set(required_inputs).issubset(manifests):
        differences.append({'path': 'models', 'reason': 'M0/M1/M2/M3 manifests required'})
    anchor = manifests.get('M2', {})
    common = ['history_encoder', 'prediction_head', 'loss', 'splits', 'seeds', 'search_budget', 'evaluation_contract', 'output_contract']
    base = anchor.get('trainable_parameters')
    for name, spec in manifests.items():
        if name in required_inputs and spec.get('inputs') != required_inputs[name]:
            differences.append({'path': name + '.inputs', 'reason': 'model input contract mismatch'})
        count = spec.get('trainable_parameters')
        if name in {'M2', 'M3'} and (not isinstance(base, int) or base <= 0 or not isinstance(count, int) or count <= 0 or abs(count - base) / base > relative_tolerance + 1e-12):
            differences.append({'path': name + '.trainable_parameters', 'reason': 'outside declared M2 ±10% capacity control'})
        controlled = common if name in {'M2', 'M3'} else ['splits', 'seeds', 'evaluation_contract', 'output_contract']
        for key in controlled:
            if key not in spec or key not in anchor or spec[key] != anchor[key]:
                differences.append({'path': name + '.' + key, 'reason': 'common comparison control missing/different'})
        if name == 'M1' and spec.get('shared_history_backbone') is True and spec.get('history_encoder') != anchor.get('history_encoder'):
            differences.append({'path': name + '.history_encoder', 'reason': 'declared shared history backbone differs'})
    result = {'equivalent': not differences, 'differences': differences,
              'relative_tolerance': relative_tolerance, 'reference_model': 'M2',
              'capacity_control_scope': ['M2', 'M3'],
              'baseline_scope': 'M0/M1/other baselines share splits, seeds, evaluation/output contracts; their capacity/loss/history encoders are not declared equivalent',
              'scope': 'manifest contract only; does not prove execution or a trained result'}
    if differences and raise_on_error:
        raise InformationEquivalenceError(result)
    return result
