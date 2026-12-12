"""Training protocol tests on synthetic objects; no real-data optimizer runs."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.condition_risk_v3 import offline_runner as runner


class RunnerProtocolTests(unittest.TestCase):
    def test_default_command_is_check_and_cannot_call_training_or_test(self):
        with mock.patch.object(runner, 'resolve_config', return_value={}), \
             mock.patch.object(runner, 'check', return_value=Path('synthetic-report')) as check, \
             mock.patch.object(runner, 'train') as train, \
             mock.patch.object(runner, 'test') as test:
            runner.main([])
        check.assert_called_once()
        train.assert_not_called()
        test.assert_not_called()

    def test_config_requires_offline_only_and_explicit_selection_metric(self):
        config = json.loads(runner.DEFAULT_CONFIG.read_text('utf-8'))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'
            for field in ('collection_enabled', 'automatic_test_after_training'):
                invalid = copy.deepcopy(config)
                invalid[field] = True
                path.write_text(json.dumps(invalid), encoding='utf-8')
                with self.assertRaises(ValueError): runner.resolve_config(path)
            invalid = copy.deepcopy(config)
            invalid['training']['selection_metric'] = 'test_accuracy'
            path.write_text(json.dumps(invalid), encoding='utf-8')
            with self.assertRaises(ValueError): runner.resolve_config(path)

    def test_release_fingerprint_guard_detects_modified_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact, policy = root / 'data.bin', root / 'cci.json'
            artifact.write_bytes(b'original')
            policy.write_text('{}', encoding='utf-8')
            release = root / '发布文件校验.json'
            runner.write_json(release, {'artifacts_sha256': {'data.bin': runner.sha256(artifact)}})
            config = {'dataset_dir': str(root), 'dataset_release_sha256': runner.sha256(release),
                      'cci_policy': str(policy), 'cci_policy_sha256': runner.sha256(policy)}
            runner.verify_release(config)
            artifact.write_bytes(b'modified')
            with self.assertRaisesRegex(ValueError, 'fingerprint mismatch'):
                runner.verify_release(config)

    def test_epoch_statistics_are_cell_weighted_and_batch_partition_invariant(self):
        def stats(squared, count, summary, n):
            return {key: torch.tensor(value, dtype=torch.float64) for key, value in {
                'trajectory_squared_error_sum': squared, 'trajectory_valid_count': count,
                'summary_loss_sum': summary, 'summary_valid_count': n}.items()}
        first = stats([1, 4, 9], [1, 2, 3], [2, 0, 3, 0], [1, 0, 1, 0])
        second = stats([9, 2, 1], [3, 1, 1], [4, 0, 1, 0], [2, 0, 1, 0])
        split, whole = runner.EpochTotals(), runner.EpochTotals()
        split.add(first); split.add(second)
        whole.add({key: first[key] + second[key] for key in first})
        self.assertEqual(split.result(1), whole.result(1))
        expected_traj = np.mean([10 / 4, 6 / 3, 10 / 4])
        expected_summary = np.mean([6 / 3, 4 / 2])
        self.assertAlmostEqual(split.result(1)['total'], expected_traj + expected_summary)

    def test_external_graph_bytes_are_locked_including_test_without_loading_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fact_dir = root / 'external-test-graph'
            fact_dir.mkdir()
            fact_path = fact_dir / '共同工程事实.json'
            fact_path.write_text('{"original":true}', encoding='utf-8')
            parts = {'train': {'trial_ids': []}, 'validation': {'trial_ids': []},
                     'test': {'trial_ids': ['held-out']}}
            runner.write_json(root / '训练验证测试划分.json', {'primary': {'partitions': parts}})
            (root / '原始试次索引_只读副本.jsonl').write_text(json.dumps(
                {'trial_id': 'held-out', 'review_directory': str(fact_dir)}), encoding='utf-8')
            with mock.patch.object(runner, 'verify_release', return_value={}):
                before = runner.verify_inputs({'dataset_dir': str(root)})
                fact_path.write_text('{"original":false}', encoding='utf-8')
                after = runner.verify_inputs({'dataset_dir': str(root)})
            self.assertIn(str(fact_path.resolve()), before)
            self.assertNotEqual(before, after)

    def test_saved_physical_predictions_keep_native_endpoint_precision(self):
        normalized = torch.zeros(1, 240, 3, dtype=torch.float32)
        normalized[..., 0] = 0.42
        physical = runner.physical_from_offline(normalized).numpy()
        self.assertEqual(physical.dtype, np.dtype('float32'))
        self.assertTrue(np.all(physical[..., 0] == 42.0))

    def test_only_predecision_inputs_reach_model(self):
        batch = {name: object() for name in ('history', 'current', 'action', 'K', 'future',
                 'future_mask', 'trial_ids', 'constraint_labels', 'cci_components')}
        self.assertEqual(set(runner.network_inputs(batch)), {'history', 'current', 'action', 'K'})

    def test_validation_does_not_update_weights_or_enable_gradients(self):
        class SyntheticModel(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.weight = torch.nn.Parameter(torch.ones(1)); self.grad_modes = []
            def forward(self, batch):
                self.grad_modes.append(torch.is_grad_enabled())
                return self.weight.expand(batch['history'].shape[0], 240, 3) * 0.1
        model = SyntheticModel()
        sample = {'history': torch.zeros(3, 88), 'current': torch.zeros(88),
                  'action': torch.zeros(9), 'K': {}, 'future': torch.zeros(240, 3),
                  'future_mask': torch.ones(240, 3)}
        before = model.weight.detach().clone()
        result = runner.epoch_pass(model, [sample, sample],
                 {'batch_size': 1, 'lambda_summary': 1.0}, torch.device('cpu'))
        self.assertTrue(torch.equal(before, model.weight))
        self.assertIsNone(model.weight.grad)
        self.assertEqual(model.grad_modes, [False, False])
        self.assertFalse(model.training)
        self.assertTrue(np.isfinite(result['total']))

    def test_checkpoint_selection_only_accepts_finite_validation_improvement(self):
        self.assertTrue(runner.improved(0.8, 1.0, 0.001))
        self.assertFalse(runner.improved(1.1, 1.0, 0.001))
        self.assertFalse(runner.improved(0.9999, 1.0, 0.001))
        self.assertFalse(runner.improved(float('nan'), 1.0, 0.001))

    def test_test_rejects_changed_checkpoint_before_loading_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / '最佳验证模型.pt').write_bytes(b'not-a-checkpoint')
            runner.write_json(root / '冻结配置.json', {})
            runner.write_json(root / '模型锁定.json', {'checkpoint_sha256': 'wrong',
                              'config_sha256': runner.sha256(root / '冻结配置.json')})
            with mock.patch.object(runner, 'OfflineModelData') as data:
                with self.assertRaisesRegex(ValueError, 'locked model'):
                    runner.test(root)
                data.assert_not_called()

    def test_complete_protocol_on_fixture_only_locks_and_tests_saved_best_model(self):
        """Two tiny synthetic epochs in Temp; never loads the real dataset."""
        from src.condition_risk_v3.engineering import build_common_facts
        from src.condition_risk_v3.models import prepare_model_inputs
        from test_condition_risk_v3_engineering import fixture
        facts = build_common_facts(*fixture(), policy={'normalization': {'default': {'scale': 100}}})
        history = torch.zeros(3, 88)
        history[:, 2:5] = torch.tensor([0.44, 0.84, 0.18])
        history[:, 22:44] = 1
        history[:, 66:88] = 1
        prepared = prepare_model_inputs(facts, history)
        sample = {key: prepared[key][0] for key in ('history', 'current', 'action')}
        sample['K'] = {key: value[0] for key, value in prepared['K'].items()}
        sample['future'] = torch.tensor([0.44, 0.84, 0.18]).expand(240, 3).clone()
        sample['future_mask'] = torch.ones(240, 3)

        class FixtureData:
            def __init__(self, *args, **kwargs):
                self.sample_inputs = prepared
                self.encoding_spec = prepared['encoding_spec']
                self.audit = {'fixture_only': True}
                self.trial_ids = {split: ['SYNTHETIC_' + split] for split in ('train', 'validation', 'test')}
            def load_split(self, split):
                loaded_splits.append(split)
                return [sample]

        with tempfile.TemporaryDirectory() as directory:
            config = runner.resolve_config(runner.DEFAULT_CONFIG)
            config['output_root'] = directory
            config['dataset_dir'] = 'FIXTURE_ONLY_NEVER_REAL_DATA'
            config['training'].update(epochs=2, minimum_epochs=1, patience=1, cpu_threads=1)
            loaded_splits = []
            with mock.patch.object(runner, 'OfflineModelData', FixtureData), \
                 mock.patch.object(runner, 'verify_inputs', return_value={'synthetic': 'fixed'}), \
                 mock.patch.object(runner, 'code_fingerprints', return_value={'synthetic-code': 'fixed'}), \
                 mock.patch.object(runner, 'labels_for', side_effect=lambda directory, ids: [
                     {'trial_id': tid, 'constraints_original': {}, 'scores_original': {}} for tid in ids]):
                output = runner.train(config)
                self.assertNotIn('test', loaded_splits)
                self.assertTrue((output / '模型锁定.json').exists())
                self.assertFalse((output / '测试集评价').exists())
                test_output = runner.test(output)
                self.assertIn('test', loaded_splits)
                self.assertTrue((test_output / '评价结果.json').exists())
                self.assertTrue((test_output / '预测轨迹.npz').exists())
                with self.assertRaises(FileExistsError): runner.test(output)
                saved = runner.read_json(test_output / '评价结果.json')
                self.assertFalse(saved['formal_prospective_test'])


if __name__ == '__main__':
    unittest.main()
