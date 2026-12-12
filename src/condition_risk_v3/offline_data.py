"""Read-only adapter for the frozen, grouped offline data and engineering facts.

The numeric layout is fitted to TRAINING ENGINEERING SCHEMA only, never to
outcomes or validation/test values. Absent historical nodes/edges are masked;
newer observations or relations are never copied back into an older trial.
"""
from __future__ import annotations

import copy
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from tools.offline_annotated_dataset_loader import OfflineRiskDataset, FILES
from .engineering import (EngineeringFactError, export_equivalent_views,
                          audit_information_equivalence)
from .portable_paths import EngineeringFactsResolver


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _leaves(value, path=''):
    if isinstance(value, dict):
        for key in sorted(value):
            yield from _leaves(value[key], path + '/' + str(key))
    elif isinstance(value, list):
        for i, child in enumerate(value):
            yield from _leaves(child, path + '/' + str(i))
    else:
        yield path, value


def _side(features):
    return {'request': features['request'], 'constraints': features['constraints'],
            'semantics': features['semantics'],
            'node_static': {n['id']: {'role': n['role'], 'normalization': n['normalization'],
                                    'condition': n['condition']} for n in features['nodes']},
            'edge_conditions': {e['id']: e['conditions'] for e in features['edges']}}


def _edge_key(edge):
    return (edge['source'], edge['relation'], edge['target'], edge['id'])


def _signed_log(value):
    value = float(value)
    if not math.isfinite(value):
        raise EngineeringFactError('nonfinite engineering numeric feature')
    return math.copysign(math.log1p(abs(value)), value)


def freeze_engineering_layout(training_facts):
    """Union only observed training schemas; no imputation of graph content."""
    if not training_facts:
        raise EngineeringFactError('training engineering facts cannot be empty')
    nodes, edges, types, units, roles, relations, paths, strings = (set() for _ in range(8))
    for facts in training_facts:
        left, right = export_equivalent_views(facts)
        audit_information_equivalence(left, right)
        f = facts['features']
        for node in f['nodes']:
            nodes.add(node['id']); types.add(node['type'])
            if node['unit'] is not None: units.add(node['unit'])
            if node['role'] is not None: roles.add(node['role'])
        for edge in f['edges']:
            edges.add(_edge_key(edge)); relations.add(edge['relation'])
        side = dict(_leaves(_side(f)))
        paths.update(side)
        strings.update(v for v in side.values() if isinstance(v, str))
    return {'schema': 'train-only-masked-engineering-layout-v1',
            'node_ids': sorted(nodes), 'edge_keys': [list(x) for x in sorted(edges)],
            'node_types': sorted(types), 'units': sorted(units), 'roles': sorted(roles),
            'relation_types': sorted(relations), 'side_paths': sorted(paths),
            'categorical_values': sorted(strings), 'fit_partition': 'train',
            'numeric_transform': {'raw_node_value': 'signed_log1p',
                                  'normalized_node_value': 'original_fixed_engineering_scale',
                                  'age_seconds': 'log1p', 'side_numeric': 'signed_log1p'},
            'absent_node_policy': 'zero features, categorical padding, node_present=0',
            'absent_edge_policy': 'known=0; no messages; frozen endpoints are layout metadata',
            'unseen_schema_policy': 'fail; do not extend using validation/test'}


def encode_engineering(facts, spec):
    """Encode the same actual facts for flat and graph arms, with availability."""
    left, right = export_equivalent_views(facts)
    parity = audit_information_equivalence(left, right)
    f = facts['features']
    node_map = {n['id']: n for n in f['nodes']}
    edge_map = {_edge_key(e): e for e in f['edges']}
    side = dict(_leaves(_side(f)))
    if set(node_map) - set(spec['node_ids']):
        raise EngineeringFactError('unseen node outside frozen training layout')
    if set(edge_map) - {tuple(x) for x in spec['edge_keys']}:
        raise EngineeringFactError('unseen relation/edge outside frozen training layout')
    if set(side) - set(spec['side_paths']):
        raise EngineeringFactError('unseen engineering side path outside frozen training layout')
    def cat(value, vocabulary):
        if value is None: return 0
        if value not in vocabulary:
            raise EngineeringFactError('unseen engineering category outside frozen training layout')
        return vocabulary.index(value) + 1
    nv, nt, nu, nr, present = [], [], [], [], []
    for node_id in spec['node_ids']:
        node = node_map.get(node_id)
        if node is None:
            nv.append([0.] * 10); nt.append(0); nu.append(0); nr.append(0); present.append(0.)
            continue
        # Ten columns retain the original model contract, with fixed invertible
        # transforms on the unscaled raw-value and reply-age columns.
        columns = ['value','valid','normalized_value','normalized_valid','age_seconds',
                   'age_valid','unit_known','control_known','is_target','condition_known']
        values = [float(node[k]) if node[k] is not None else 0. for k in columns]
        values[0] = _signed_log(values[0]); values[4] = math.log1p(values[4])
        nv.append(values); nt.append(cat(node['type'], spec['node_types']))
        nu.append(cat(node['unit'], spec['units'])); nr.append(cat(node['role'], spec['roles'])); present.append(1.)
    indices = {n: i for i, n in enumerate(spec['node_ids'])}
    endpoint, relation, attr = [[], []], [], []
    for key in spec['edge_keys']:
        source, rel, target, _ = key
        edge = edge_map.get(tuple(key))
        endpoint[0].append(indices[source]); endpoint[1].append(indices[target])
        relation.append(spec['relation_types'].index(rel))
        attr.append([float(edge['known']), float(edge['is_inverse']), float(edge['conditions'] is not None)]
                    if edge is not None else [0.,0.,0.])
    sv = []
    for path in spec['side_paths']:
        value = side.get(path)
        if value is None: sv.extend([0.,0.,0.])
        elif isinstance(value, (int,float,bool)): sv.extend([_signed_log(value),1.,0.])
        elif isinstance(value, str):
            sv.extend([0.,1.,cat(value, spec['categorical_values']) / max(1,len(spec['categorical_values']))])
        else: raise EngineeringFactError('unsupported engineering side value')
    tensor = lambda x, dtype=torch.float32: torch.tensor(x, dtype=dtype)
    k = {'node_values': tensor(nv), 'node_type': tensor(nt,torch.long),
         'node_unit': tensor(nu,torch.long), 'node_role': tensor(nr,torch.long),
         'node_present': tensor(present), 'edge_index': tensor(endpoint,torch.long),
         'edge_type': tensor(relation,torch.long), 'edge_attr': tensor(attr).reshape(-1,3),
         'side_values': tensor(sv)}
    return k, parity


def collate_model_rows(rows):
    """Stack tensor dictionaries; audit metadata is intentionally not included."""
    if not rows: raise ValueError('cannot collate an empty batch')
    def stack(values):
        if isinstance(values[0],dict):
            return {key: stack([v[key] for v in values]) for key in values[0]}
        return torch.stack(values)
    return stack(rows)


class OfflineModelData:
    def __init__(self, directory, history_seconds=30, *, verify_published_hashes=True,
                 encoding_spec=None, engineering_manifest=None, engineering_manifest_sha256=None):
        self.directory = Path(directory).resolve()
        self.facts_resolver = EngineeringFactsResolver(self.directory, engineering_manifest,
                                                       engineering_manifest_sha256)
        self.history_seconds = history_seconds
        if history_seconds not in (5,30,120): raise ValueError('history must be 5,30,120')
        self.manifest = _read(self.directory/'训练验证测试划分.json')
        self.partitions = self.manifest['primary']['partitions']
        self.trial_ids = {s: list(self.partitions[s]['trial_ids']) for s in FILES}
        self.groups = {s: list(self.partitions[s]['group_ids']) for s in FILES}
        for left in FILES:
            for right in FILES:
                if left >= right: continue
                if set(self.trial_ids[left]) & set(self.trial_ids[right]) or set(self.groups[left]) & set(self.groups[right]):
                    raise ValueError('trial/group leakage between partitions')
        self.file_hashes = {}
        required = ['训练验证测试划分.json','原始试次索引_只读副本.jsonl', *FILES.values()]
        published = _read(self.directory/'发布文件校验.json')['artifacts_sha256'] if verify_published_hashes else {}
        for name in required:
            actual = _sha(self.directory/name); self.file_hashes[name] = actual
            if verify_published_hashes and published.get(name) != actual:
                raise ValueError('frozen published dataset hash mismatch: ' + name)
        source_rows = [json.loads(line) for line in (self.directory/'原始试次索引_只读副本.jsonl').read_text('utf-8').splitlines() if line.strip()]
        self.source_by_id = {r['trial_id']:r for r in source_rows}
        if len(self.source_by_id) != len(source_rows): raise ValueError('duplicate source trial IDs')
        self.metadata, self._data, self._facts = {}, {}, {}
        training_facts = self._read_facts('train')
        self.encoding_spec = copy.deepcopy(encoding_spec or freeze_engineering_layout(training_facts))
        self.audit = {'schema':'offline-new-model-data-audit-v1','split_counts':{s:len(v) for s,v in self.trial_ids.items()},
                      'data_hashes':self.file_hashes,'encoding_fit_partition':'train',
                      'graph_nodes':len(self.encoding_spec['node_ids']), 'graph_edges':len(self.encoding_spec['edge_keys']),
                      'formal_prospective_test':False,'training_executed':False,
                      'graph_scope':'retrospective engineering facts; original per-trial versions retained',
                      'split_checks':{}, 'engineering_facts_sha256':{},
                      'engineering_manifest': str(self.facts_resolver.manifest_path) if self.facts_resolver.manifest_path else None,
                      'engineering_manifest_sha256': self.facts_resolver.manifest_sha256}
        self.load_split('train')
        self.sample_inputs = collate_model_rows(self._data['train'][:1])
        self.sample_inputs['encoding_spec'] = self.encoding_spec

    def _read_facts(self, split):
        if split in self._facts: return self._facts[split]
        result, metadata = [], []
        for tid in self.trial_ids[split]:
            row = copy.deepcopy(self.source_by_id[tid])
            path = self.facts_resolver.resolve(row)
            facts = _read(path)
            if facts.get('manifest',{}).get('outcomes_used_as_features') is not False:
                raise EngineeringFactError('engineering facts do not attest exclusion of future outcomes')
            digest = hashlib.sha256(json.dumps(facts['features'],sort_keys=True,ensure_ascii=False,
                                  allow_nan=False,separators=(',',':')).encode()).hexdigest()
            if facts['manifest'].get('features_sha256') != digest:
                raise EngineeringFactError('archived engineering feature digest mismatch')
            cutoff = facts['manifest']['cutoff']
            if not math.isclose(cutoff['process_seconds'],row['t0_process_seconds'],abs_tol=1e-6,rel_tol=0):
                raise EngineeringFactError('engineering cutoff does not match independent request boundary')
            utc = datetime.fromisoformat(str(cutoff['utc']).replace('Z','+00:00'))
            if utc != datetime.fromisoformat(row['input_cutoff_utc'].replace('Z','+00:00')):
                raise EngineeringFactError('engineering UTC cutoff mismatch')
            for selected in facts['manifest'].get('selected_sources',[]):
                if (selected.get('reply_utc') and datetime.fromisoformat(selected['reply_utc'].replace('Z','+00:00')) > utc) or selected.get('process_seconds',cutoff['process_seconds']) > cutoff['process_seconds'] + 1e-9:
                    raise EngineeringFactError('future reply selected as engineering input')
            row['engineering_facts_path'] = str(path); row['engineering_facts_sha256'] = _sha(path)
            row['engineering_graph_version'] = facts['manifest']['graph_version']
            metadata.append(row); result.append(facts)
        self.metadata[split] = metadata; self._facts[split] = result
        return result

    def load_split(self, split):
        if split not in FILES: raise ValueError('split must be train/validation/test')
        if split in self._data: return self._data[split]
        base = OfflineRiskDataset(self.directory, split, self.history_seconds)
        if base.trial_ids != self.trial_ids[split]: raise ValueError('NPZ row order differs from frozen split')
        groups = base.arrays['safe_lineage_group_ids'].tolist()
        if set(groups) != set(self.groups[split]): raise ValueError('NPZ groups differ from frozen split')
        facts = self._read_facts(split)
        rows = []
        for i, fact in enumerate(facts):
            sample = base[i]
            if not np.isfinite(sample['history']).all() or not np.isfinite(sample['action']).all():
                raise ValueError('nonfinite known model input')
            req = fact['features']['request']; norm = req['normalization']
            expected = np.asarray([req['is_request'], req['normalized_value'] or 0.,req['normalized_valid'],
                                   ((req['original_value']-norm['offset'])/norm['scale']) if req['original_valid'] and norm['known'] else 0.,
                                   req['original_valid'] and norm['known'],req['target_id']=='LevelSP',
                                   req['target_id']=='PressureSP',req['unit']=='percent',req['unit']=='kPa'],dtype=np.float32)
            if not np.allclose(sample['action'],expected,rtol=1e-6,atol=1e-7):
                raise EngineeringFactError('frozen target-aware action and engineering request disagree')
            k, parity = encode_engineering(fact,self.encoding_spec)
            item = {name:torch.as_tensor(value) for name,value in sample.items()}
            item['current'] = item['history'][-1]; item['K'] = k
            rows.append(item)
            self.metadata[split][i]['safe_lineage_group_id'] = groups[i]
            self.metadata[split][i]['source_row_index'] = int(base.arrays['source_row_indices'][i])
        self._data[split] = rows
        self.audit['split_checks'][split] = {'rows':len(rows),'exact_manifest_order':True,
                                            'action_graph_agreement':True,'M2_M3_information_equivalent':True,
                                            'absent_node_slots':int(sum((r['K']['node_present']==0).sum().item() for r in rows)),
                                            'absent_or_unknown_edge_slots':int(sum((r['K']['edge_attr'][:,0]==0).sum().item() for r in rows))}
        self.audit['engineering_facts_sha256'].update({r['trial_id']:r['engineering_facts_sha256'] for r in self.metadata[split]})
        return rows
