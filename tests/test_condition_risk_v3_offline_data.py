"""Data/schema tests only; never fit a model or open a lab connection."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(Path(__file__).parent))
import torch
from src.condition_risk_v3.engineering import build_common_facts, EngineeringFactError
from src.condition_risk_v3.offline_data import (OfflineModelData, freeze_engineering_layout,
                                              encode_engineering, collate_model_rows)
from test_condition_risk_v3_engineering import fixture


def portable_engineering_kwargs(config_path):
    """Use package-local path mapping when a Linux deployment config exists.

    A present but malformed config must fail rather than silently falling back
    to the archived Windows paths. Absence keeps the original local test path.
    """
    path = Path(config_path)
    if not path.exists():
        return {}
    config = json.loads(path.read_text(encoding='utf-8-sig'))
    relative = config['engineering_manifest']
    fingerprint = config['engineering_manifest_sha256']
    if not isinstance(relative, str) or not relative or not isinstance(fingerprint, str) or len(fingerprint) != 64:
        raise ValueError('Linux test config must pin its engineering manifest')
    return {'engineering_manifest': (path.parent / relative).resolve(),
            'engineering_manifest_sha256': fingerprint}


class FrozenEngineeringAdapterTests(unittest.TestCase):
    def setUp(self):
        self.facts = build_common_facts(*fixture(), policy={'normalization':{'default':{'scale':100}}})
        self.spec = freeze_engineering_layout([self.facts])

    def test_portable_test_config_uses_relative_pinned_mapping(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / 'configs' / 'linux.json'
            config_path.parent.mkdir()
            self.assertEqual(portable_engineering_kwargs(config_path), {})
            config_path.write_text(json.dumps({'engineering_manifest': '../portable/facts.json',
                                               'engineering_manifest_sha256': 'a' * 64}), encoding='utf-8')
            kwargs = portable_engineering_kwargs(config_path)
            self.assertEqual(kwargs['engineering_manifest'], (root / 'portable' / 'facts.json').resolve())
            self.assertEqual(kwargs['engineering_manifest_sha256'], 'a' * 64)

    def test_present_but_incomplete_portable_test_config_never_falls_back(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / 'linux.json'
            config_path.write_text('{}', encoding='utf-8')
            with self.assertRaises(KeyError):
                portable_engineering_kwargs(config_path)

    def test_layout_is_train_schema_only_and_numeric_values_do_not_fit_it(self):
        changed = copy.deepcopy(self.facts)
        changed['features']['request']['value'] = 44.75
        changed['features']['request']['normalized_value'] = .4475
        sem = changed['features']['semantics']['candidate_minus_feedback']
        lookup = {n['id']:n for n in changed['features']['nodes']}
        sem['value'] = 44.75 - lookup[sem['operands'][1]]['value']
        self.assertEqual(self.spec,freeze_engineering_layout([changed]))
        self.assertEqual(self.spec['fit_partition'],'train')

    def test_missing_historical_node_and_edge_are_masked_not_backfilled(self):
        newer = copy.deepcopy(self.facts)
        node = copy.deepcopy(newer['features']['nodes'][0]); node['id']='extra_static_node'
        newer['features']['nodes'].append(node)
        edge = copy.deepcopy(newer['features']['edges'][0])
        edge.update(id='extra_edge',source=node['id'])
        newer['features']['edges'].append(edge)
        spec = freeze_engineering_layout([self.facts,newer])
        old,parity = encode_engineering(self.facts,spec)
        new,_ = encode_engineering(newer,spec)
        ni = spec['node_ids'].index(node['id'])
        ei = next(i for i,x in enumerate(spec['edge_keys']) if x[-1]=='extra_edge')
        self.assertEqual(old['node_present'][ni].item(),0)
        self.assertTrue(torch.equal(old['node_values'][ni],torch.zeros(10)))
        self.assertEqual(old['edge_attr'][ei,0].item(),0)
        self.assertEqual(new['node_present'][ni].item(),1)
        self.assertTrue(parity['equivalent'])

    def test_unseen_test_node_does_not_extend_frozen_schema(self):
        changed = copy.deepcopy(self.facts)
        node=copy.deepcopy(changed['features']['nodes'][0]);node['id']='test_only_node'
        changed['features']['nodes'].append(node)
        with self.assertRaisesRegex(EngineeringFactError,'unseen node'):
            encode_engineering(changed,self.spec)

    def test_unseen_edge_is_rejected(self):
        changed=copy.deepcopy(self.facts)
        edge=copy.deepcopy(changed['features']['edges'][0]);edge['id']='new_test_edge'
        changed['features']['edges'].append(edge)
        with self.assertRaisesRegex(EngineeringFactError,'unseen relation/edge'):
            encode_engineering(changed,self.spec)

    def test_label_or_future_feature_is_rejected(self):
        changed=copy.deepcopy(self.facts);changed['features']['future_score']=100
        with self.assertRaises(EngineeringFactError):encode_engineering(changed,self.spec)

    def test_fixed_log_transform_is_finite_and_preserves_zero_masks(self):
        k,_=encode_engineering(self.facts,self.spec)
        self.assertTrue(torch.isfinite(k['node_values']).all())
        self.assertTrue(torch.isfinite(k['side_values']).all())
        self.assertEqual(k['node_values'].shape[-1],10)
        self.assertEqual(k['node_present'].sum().item(),len(self.spec['node_ids']))

    def test_collator_has_only_tensor_features(self):
        k,_=encode_engineering(self.facts,self.spec)
        batch=collate_model_rows([{'history':torch.zeros(11,88),'K':k}]*2)
        self.assertEqual(tuple(batch['K']['node_values'].shape),(2,len(self.spec['node_ids']),10))
        self.assertEqual(tuple(batch['history'].shape),(2,11,88))


REAL=ROOT/'DATA'/'离线标注与分组数据集_v1_20261211'
@unittest.skipUnless((REAL/'发布文件校验.json').exists(),'local frozen archived dataset unavailable')
class FrozenRealDataAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        kwargs = portable_engineering_kwargs(ROOT/'configs'/'condition_risk_v3_linux_cuda.json')
        cls.data = OfflineModelData(REAL, history_seconds=30, **kwargs)

    def test_all_frozen_rows_and_groups_load_without_dropping(self):
        for name,n in [('train',21),('validation',6),('test',5)]:
            rows=self.data.load_split(name)
            self.assertEqual(len(rows),n)
            self.assertEqual(tuple(rows[0]['history'].shape),(61,88))
            self.assertEqual(tuple(rows[0]['future'].shape),(240,3))
            self.assertEqual(tuple(rows[0]['action'].shape),(9,))
            self.assertTrue(self.data.audit['split_checks'][name]['exact_manifest_order'])
        self.assertFalse(self.data.audit['formal_prospective_test'])

    def test_training_layout_is_shared_without_adding_validation_schema(self):
        before=copy.deepcopy(self.data.encoding_spec)
        self.data.load_split('validation');self.data.load_split('test')
        self.assertEqual(before,self.data.encoding_spec)
        self.assertEqual(len(before['node_ids']),310)
        self.assertEqual(len(before['edge_keys']),1579)

    def test_pressure_and_level_actions_have_separate_target_and_scale(self):
        rows=self.data.load_split('train')
        pressure=[r for r in rows if r['action'][6].item()==1]
        level=[r for r in rows if r['action'][5].item()==1]
        self.assertEqual(len(pressure),4);self.assertEqual(len(level),17)
        self.assertTrue(all(.8<r['action'][3].item()<.9 for r in pressure))
        self.assertTrue(all(.4<r['action'][3].item()<.5 for r in level))


if __name__=='__main__':unittest.main()
