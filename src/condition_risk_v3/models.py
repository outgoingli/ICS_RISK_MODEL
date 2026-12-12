"""Construction and synthetic-forward contracts for M0–M3; no training loop.

Outputs are normalized trajectories [B,240,3], decoded/scored externally using
the same frozen target scaling, task rules, and loss implementation for all
arms. Graph identifiers map to fixed engineering positions/categorical codes;
timestamps, provenance, graph versions and labels never enter tensors.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .engineering import (
    EngineeringFactError, InformationEquivalenceError, export_equivalent_views,
    audit_information_equivalence, pack_node_features,
)


LOSS_CONTRACT = {'scope': 'one shared external trajectory/consequence loss for all neural arms',
                 'implementation': 'not executed by this construction module',
                 'target_space': 'normalized_trajectory', 'output_shape': [240, 3],
                 'unknown_targets': 'excluded by independent target masks, never filled as satisfied'}


def _leaves(value, path=''):
    if isinstance(value, dict):
        for key in sorted(value):
            yield from _leaves(value[key], path + '/' + str(key))
    elif isinstance(value, list):
        for i, child in enumerate(value):
            yield from _leaves(child, path + '/' + str(i))
    else:
        yield path, value


def _side_facts(facts):
    f = facts['features']
    return {'request': f['request'], 'constraints': f['constraints'], 'semantics': f['semantics'],
            'node_static': {n['id']: {'role': n['role'], 'normalization': n['normalization'],
                                    'condition': n['condition']} for n in f['nodes']},
            'edge_conditions': {e['id']: e['conditions'] for e in f['edges']}}


def _encoding_spec(facts):
    packed = pack_node_features(facts)
    strings = {value for _, value in _leaves(facts['features']) if isinstance(value, str)}
    strings.update(['LevelSP', 'PressureSP', 'kPa', 'percent', 'percentage_points', 'indicator', 'request.value'])
    roles = sorted({n['role'] for n in facts['features']['nodes'] if n['role'] is not None})
    return {'schema': 'common-k-numeric-layout-v1', 'node_ids': packed['node_ids'],
            'node_types': packed['node_types'], 'units': packed['units'], 'roles': roles,
            'relation_types': sorted({e['relation'] for e in facts['features']['edges']}),
            'edge_ids': [e['id'] for e in facts['features']['edges']],
            'side_paths': [path for path, _ in _leaves(_side_facts(facts))],
            'categorical_values': sorted(strings), 'unknown_numeric_fill': 0,
            'scope': 'freeze this layout before validation/test; no value-dependent fitted statistics'}


def _encode_one(facts, spec):
    left, right = export_equivalent_views(facts)
    audit = audit_information_equivalence(left, right)
    f = facts['features']
    packed = pack_node_features(facts)
    if packed['node_ids'] != spec['node_ids'] or [e['id'] for e in f['edges']] != spec['edge_ids']:
        raise EngineeringFactError('fixed M2/M3 node/edge layout changed; select one shared graph scope')
    leaves = list(_leaves(_side_facts(facts)))
    if [p for p, _ in leaves] != spec['side_paths']:
        raise EngineeringFactError('request/constraint/condition/semantic layout changed after freeze')
    strings = {v: i + 1 for i, v in enumerate(spec['categorical_values'])}
    side = []
    for path, value in leaves:
        if value is None:
            side.extend([0.0, 0.0, 0.0])
        elif isinstance(value, (int, float, bool)):
            if not math.isfinite(value):
                raise EngineeringFactError(path + ': nonfinite common K value')
            side.extend([float(value), 1.0, 0.0])
        elif isinstance(value, str) and value in strings:
            side.extend([0.0, 1.0, strings[value] / max(1, len(strings))])
        else:
            raise EngineeringFactError(path + ': categorical value outside the frozen engineering vocabulary')
    nodes = f['nodes']
    indices = {n['id']: i for i, n in enumerate(nodes)}
    def cat(value, values):
        if value is None:
            return 0
        if value not in values:
            raise EngineeringFactError('engineering categorical value changed after freeze')
        return values.index(value) + 1
    k = {'node_values': packed['values'],
         'node_type': [cat(n['type'], spec['node_types']) for n in nodes],
         'node_unit': [cat(n['unit'], spec['units']) for n in nodes],
         'node_role': [cat(n['role'], spec['roles']) for n in nodes],
         'edge_index': [[indices[e['source']] for e in f['edges']], [indices[e['target']] for e in f['edges']]],
         'edge_type': [spec['relation_types'].index(e['relation']) for e in f['edges']],
         'edge_attr': [[float(e['known']), float(e['is_inverse']), float(e['conditions'] is not None)] for e in f['edges']],
         'side_values': side}
    req = f['request']
    original_normalized_valid = req['original_valid'] and req['normalization']['known']
    original = ((req['original_value'] - req['normalization']['offset']) / req['normalization']['scale']) if original_normalized_valid else 0.0
    action = [float(req['is_request']), req['normalized_value'] if req['normalized_valid'] else 0.0,
              float(req['normalized_valid']), original, float(original_normalized_valid),
              float(req['target_id'] == 'LevelSP'), float(req['target_id'] == 'PressureSP'),
              float(req['unit'] == 'percent'), float(req['unit'] == 'kPa')]
    return k, action, audit


def prepare_model_inputs(facts, history, *, encoding_spec=None, history_mask=None, history_age=None):
    """Prepare one common K tensor bundle for both models, without file I/O.

    ``history`` is [T,F] or [B,T,F] already cut at the independent data adapter's
    predecision boundary. Optional value masks/age arrays are appended as model
    columns. This function does not infer a process clock from row counts.
    For a batch of different trials pass a list of common fact objects and a
    frozen encoding_spec. It must use one common static engineering layout.
    """
    rows = facts if isinstance(facts, list) else [facts]
    if not rows:
        raise EngineeringFactError('at least one common fact object required')
    spec = copy.deepcopy(encoding_spec or _encoding_spec(rows[0]))
    encoded = [_encode_one(row, spec) for row in rows]
    x = torch.as_tensor(history, dtype=torch.float32, device='cpu')
    if x.ndim == 2:
        x = x.unsqueeze(0)
    if x.ndim != 3 or x.shape[0] != len(rows) or x.shape[1] < 1:
        raise EngineeringFactError('history must be [batch,time,features] and align with fact objects')
    parts = []
    if history_mask is not None:
        mask = torch.as_tensor(history_mask, dtype=torch.bool, device='cpu')
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        if mask.shape != x.shape:
            raise EngineeringFactError('history masks must match the value tensor')
        if not bool(torch.isfinite(x[mask]).all()):
            raise EngineeringFactError('a known history value is nonfinite')
        parts = [torch.where(mask, x, 0.0), mask.float()]
    else:
        if not bool(torch.isfinite(x).all()):
            raise EngineeringFactError('history without masks must be entirely finite')
        parts = [x]
    if history_age is not None:
        age = torch.as_tensor(history_age, dtype=torch.float32, device='cpu')
        if age.ndim == 2:
            age = age.unsqueeze(0)
        if age.shape != x.shape or not bool(torch.isfinite(age).all()) or bool((age < 0).any()):
            raise EngineeringFactError('history age needs a same-shaped finite nonnegative tensor')
        parts.append(age)
    x = torch.cat(parts, dim=-1)
    k = {}
    for key in encoded[0][0]:
        dtype = torch.long if key in {'node_type', 'node_unit', 'node_role', 'edge_index', 'edge_type'} else torch.float32
        k[key] = torch.tensor([item[0][key] for item in encoded], dtype=dtype)
    if k['edge_attr'].numel() == 0:
        k['edge_attr'] = k['edge_attr'].reshape(len(rows), 0, 3)
    return {'history': x, 'current': x[:, -1],
            'action': torch.tensor([item[1] for item in encoded], dtype=torch.float32), 'K': k,
            'encoding_spec': spec, 'parity_audits': [item[2] for item in encoded]}


@dataclass(frozen=True)
class ModelConfig:
    history_hidden: int = 64
    head_hidden: int = 64
    engineering_width: int = 32
    graph_depth: int = 1
    flat_hidden: int = 32
    horizon: int = 240
    channels: int = 3

    def __post_init__(self):
        if self.engineering_width not in (32, 64) or self.graph_depth not in (1, 2):
            raise ValueError('frozen options: engineering width 32/64, graph depth 1/2')
        if self.horizon != 240 or self.channels != 3 or min(self.history_hidden, self.head_hidden, self.flat_hidden) <= 0:
            raise ValueError('positive widths and the common [240,3] head are required')


def _dimensions(batch):
    k, spec = batch['K'], batch['encoding_spec']
    return {'input_size': batch['history'].shape[-1], 'action_size': batch['action'].shape[-1],
            'nodes': k['node_values'].shape[1], 'edges': k['edge_type'].shape[1],
            'node_types': len(spec['node_types']) + 1, 'units': len(spec['units']) + 1,
            'roles': len(spec['roles']) + 1, 'relations': max(1, len(spec['relation_types'])),
            'side_size': k['side_values'].shape[-1]}


class _NodeInputs(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.type_embedding = nn.Embedding(dims['node_types'], 8, padding_idx=0)
        self.unit_embedding = nn.Embedding(dims['units'], 4, padding_idx=0)
        self.role_embedding = nn.Embedding(dims['roles'], 8, padding_idx=0)
        self.width = 30

    def forward(self, k):
        return torch.cat([k['node_values'], self.type_embedding(k['node_type']),
                          self.unit_embedding(k['node_unit']), self.role_embedding(k['node_role'])], -1)


class FlatEngineeringEncoder(nn.Module):
    """Fixed-order sparse-triple flattening; no message passing."""
    def __init__(self, dims, config):
        super().__init__()
        self.nodes = _NodeInputs(dims)
        self.relations = nn.Embedding(dims['relations'], 4)
        self.node_count = dims['nodes']
        self.input_width = dims['nodes'] * 30 + dims['edges'] * (2 + 4 + 3) + dims['side_size']
        self.mlp = nn.Sequential(nn.Linear(self.input_width, config.flat_hidden), nn.ReLU(),
                                 nn.Linear(config.flat_hidden, config.engineering_width))

    def forward(self, k):
        # Source/target columns remain directed. Known/condition/inverse flags,
        # relation IDs, unit/type/role IDs and all side facts are all consumed.
        node = self.nodes(k).flatten(1)
        endpoints = k['edge_index'].transpose(1, 2).to(node.dtype) / max(1, self.node_count - 1)
        edge = torch.cat([endpoints, self.relations(k['edge_type']), k['edge_attr']], -1).flatten(1)
        return self.mlp(torch.cat([node, edge, k['side_values']], -1))


class RelationAwareLayer(nn.Module):
    """Directed relation-specific messages, aggregate with torch.index_add_."""
    def __init__(self, width, relations):
        super().__init__()
        self.relation_weight = nn.Parameter(torch.empty(relations, width, width))
        nn.init.xavier_uniform_(self.relation_weight)
        self.self_map = nn.Linear(width, width)
        self.edge_map = nn.Linear(3, width, bias=False)
        self.norm = nn.LayerNorm(width)

    def forward(self, h, k):
        outputs = []
        for b in range(h.shape[0]):
            source, target = k['edge_index'][b]
            messages = torch.bmm(h[b, source].unsqueeze(1), self.relation_weight[k['edge_type'][b]]).squeeze(1)
            messages = (messages + self.edge_map(k['edge_attr'][b])) * k['edge_attr'][b, :, :1]
            total = torch.zeros_like(h[b]); total.index_add_(0, target, messages)
            degree = h.new_zeros(h.shape[1], 1); degree.index_add_(0, target, k['edge_attr'][b, :, :1])
            outputs.append(F.relu(self.norm(self.self_map(h[b]) + total / degree.clamp_min(1))))
        return torch.stack(outputs)


class GraphEngineeringEncoder(nn.Module):
    def __init__(self, dims, config):
        super().__init__()
        w = config.engineering_width
        self.nodes = _NodeInputs(dims)
        self.node_projection = nn.Linear(self.nodes.width, w)
        self.layers = nn.ModuleList(RelationAwareLayer(w, dims['relations']) for _ in range(config.graph_depth))
        self.side = nn.Sequential(nn.Linear(dims['side_size'], w), nn.ReLU(), nn.Linear(w, w))
        self.output = nn.Linear(w * 2, w)

    def forward(self, k):
        h = F.relu(self.node_projection(self.nodes(k)))
        for layer in self.layers:
            h = layer(h, k)
        # Target-focused pooling complements whole-engineering context. The
        # request marker is an input feature, never a post-adoption target.
        target_mask = k['node_values'][:, :, 8:9]
        target = (h * target_mask).sum(1) / target_mask.sum(1).clamp_min(1)
        pooled = .5 * (h.mean(1) + target)
        return self.output(torch.cat([pooled, self.side(k['side_values'])], -1))


class TrajectoryHead(nn.Module):
    def __init__(self, input_size, config):
        super().__init__()
        self.horizon, self.channels = config.horizon, config.channels
        self.layers = nn.Sequential(nn.Linear(input_size, config.head_hidden), nn.ReLU(),
                                    nn.Linear(config.head_hidden, config.horizon * config.channels))

    def forward(self, x):
        return self.layers(x).reshape(x.shape[0], self.horizon, self.channels)


class _TrajectoryArm(nn.Module):
    variant = None

    def __init__(self, dims, config):
        super().__init__()
        self.dims, self.config = dict(dims), config
        self.head = TrajectoryHead(config.history_hidden + dims['action_size'] + config.engineering_width, config)
        self.loss_contract = copy.deepcopy(LOSS_CONTRACT)

    def forward(self, batch):
        context = self.encode_context(batch)
        if hasattr(self, 'engineering_encoder'):
            knowledge = self.engineering_encoder(batch['K'])
        else:
            knowledge = context.new_zeros(context.shape[0], self.config.engineering_width)
        return self.head(torch.cat([context, batch['action'], knowledge], -1))


class M0CurrentMLP(_TrajectoryArm):
    variant = 'M0'

    def __init__(self, dims, config=ModelConfig()):
        super().__init__(dims, config)
        self.current_encoder = nn.Sequential(nn.Linear(dims['input_size'], config.history_hidden), nn.ReLU(),
                                             nn.Linear(config.history_hidden, config.history_hidden))

    def encode_context(self, batch):
        return self.current_encoder(batch['current'])


class M1HistoryGRU(_TrajectoryArm):
    variant = 'M1'

    def __init__(self, dims, config=ModelConfig()):
        super().__init__(dims, config)
        self.history_encoder = nn.GRU(dims['input_size'], config.history_hidden, batch_first=True)

    def encode_context(self, batch):
        return self.history_encoder(batch['history'])[1][-1]


class M2FlatEngineeringGRU(M1HistoryGRU):
    variant = 'M2'

    def __init__(self, dims, config=ModelConfig()):
        super().__init__(dims, config)
        self.engineering_encoder = FlatEngineeringEncoder(dims, config)


class M3GraphEngineeringGRU(M1HistoryGRU):
    variant = 'M3'

    def __init__(self, dims, config=ModelConfig()):
        super().__init__(dims, config)
        self.engineering_encoder = GraphEngineeringEncoder(dims, config)


def count_trainable_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _architecture(module):
    return {'definition': repr(module),
            'parameter_shapes': [(name, tuple(param.shape)) for name, param in module.named_parameters()]}


def audit_model_pair(m2, m3, *, relative_tolerance=.10, raise_on_error=True):
    differences = []
    if not math.isfinite(relative_tolerance) or not 0 <= relative_tolerance <= .10:
        differences.append({'path': 'relative_tolerance', 'reason': 'cannot relax frozen ±10% capacity control'})
    if not isinstance(m2, M2FlatEngineeringGRU) or not isinstance(m3, M3GraphEngineeringGRU):
        differences.append({'path': 'model_types', 'reason': 'M2 and M3 instances required'})
    else:
        for name in ('history_encoder', 'head'):
            if _architecture(getattr(m2, name)) != _architecture(getattr(m3, name)):
                differences.append({'path': name, 'reason': 'actual backbone/head parameter shapes differ'})
        if m2.loss_contract != m3.loss_contract or m2.dims != m3.dims:
            differences.append({'path': 'loss_or_input_dimensions', 'reason': 'actual loss/input contracts differ'})
    left, right = count_trainable_parameters(m2), count_trainable_parameters(m3)
    delta = abs(left - right) / left if left else float('inf')
    if delta > relative_tolerance + 1e-12:
        differences.append({'path': 'trainable_parameters', 'reason': 'actual M2/M3 counts exceed allowed relative difference'})
    report = {'equivalent': not differences, 'differences': differences, 'scope': 'M2/M3 actual construction only; not training performance',
              'M2_parameters': left, 'M3_parameters': right, 'relative_difference': delta,
              'relative_tolerance': relative_tolerance, 'padding_parameters_added': False}
    if differences and raise_on_error:
        raise InformationEquivalenceError(report)
    return report


def build_capacity_matched_models(sample_inputs, config=ModelConfig(), *, relative_tolerance=.10, maximum_flat_hidden=1024):
    """Construct real active networks; fail if an M2 bottleneck cannot match M3.

    Only the flat MLP's active hidden width is selected analytically. No dummy
    trainable vectors, frozen fake counts, optimizer steps, or data fitting.
    """
    if not isinstance(maximum_flat_hidden, int) or isinstance(maximum_flat_hidden, bool) or maximum_flat_hidden < 1:
        raise ValueError('maximum_flat_hidden must be a positive integer')
    if not math.isfinite(relative_tolerance) or not 0 <= relative_tolerance <= .10:
        raise ValueError('construction tolerance may not relax the frozen maximum of 10%')
    dims = _dimensions(sample_inputs)
    m3 = M3GraphEngineeringGRU(dims, config)
    one_config = ModelConfig(**{**config.__dict__, 'flat_hidden': 1})
    one = M2FlatEngineeringGRU(dims, one_config)
    coefficient = one.engineering_encoder.input_width + 1 + config.engineering_width
    fixed = count_trainable_parameters(one) - coefficient
    target_width = (count_trainable_parameters(m3) - fixed) / coefficient
    candidates = sorted({max(1, min(maximum_flat_hidden, int(v))) for v in (math.floor(target_width), math.ceil(target_width))})
    models = [M2FlatEngineeringGRU(dims, ModelConfig(**{**config.__dict__, 'flat_hidden': width})) for width in candidates]
    m2 = min(models, key=lambda model: abs(count_trainable_parameters(model) - count_trainable_parameters(m3)) / count_trainable_parameters(model))
    report = audit_model_pair(m2, m3, relative_tolerance=relative_tolerance)
    arms = {'M0': M0CurrentMLP(dims, config), 'M1': M1HistoryGRU(dims, config), 'M2': m2, 'M3': m3}
    # Equal initial common components, stored in separate tensors. Subsequent
    # independent training is outside this module; weights are not tied.
    for name in ('M1', 'M2'):
        arms[name].history_encoder.load_state_dict(m3.history_encoder.state_dict())
    for name in ('M0', 'M1', 'M2'):
        arms[name].head.load_state_dict(m3.head.state_dict())
    m2.engineering_encoder.nodes.load_state_dict(m3.engineering_encoder.nodes.state_dict())
    report.update(flat_hidden=m2.config.flat_hidden, parameter_counts={name: count_trainable_parameters(model) for name, model in arms.items()},
                  graph_width=config.engineering_width, graph_depth=config.graph_depth,
                  common_initial_history_head_state=True, weights_tied=False,
                  output_space='normalized_trajectory', output_shape=[240, 3], training_executed=False)
    return arms, report
