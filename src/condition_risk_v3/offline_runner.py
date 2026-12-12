"""Offline-only graph/time-series check, training and locked-checkpoint test.

Default command is ``check``: no optimizer, no fitting, no held-out prediction.
Training and final testing are separate explicit commands. This module has no
network/PLC/collector dependency. Original datasets and policies are read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import random
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch

from .models import ModelConfig
from .offline_data import OfflineModelData, collate_model_rows
from .offline_model import (build_offline_models, compute_offline_losses,
                            rebuild_offline_model, physical_from_offline)
from .offline_evaluation import evaluate_predictions
from .portable_paths import EngineeringFactsResolver

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT / 'configs' / 'condition_risk_v3_offline.json'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')


def resolve_config(path):
    path = Path(path).resolve()
    config = read_json(path)
    if config.get('schema') != 'condition-risk-offline-training-v1':
        raise ValueError('unsupported offline training configuration')
    if config.get('variant') not in ('M0', 'M1', 'M2', 'M3'):
        raise ValueError('variant must be M0/M1/M2/M3')
    if config.get('collection_enabled') is not False or config.get('automatic_test_after_training') is not False:
        raise ValueError('collection and automatic test must remain disabled')
    for name in ('dataset_dir', 'output_root', 'check_output_root', 'cci_policy'):
        config[name] = str((path.parent / config[name]).resolve())
    if config.get('engineering_manifest') is not None:
        config['engineering_manifest'] = str((path.parent / config['engineering_manifest']).resolve())
        pin = config.get('engineering_manifest_sha256')
        if not isinstance(pin, str) or len(pin) != 64 or any(c not in '0123456789abcdef' for c in pin):
            raise ValueError('portable engineering manifest requires a frozen SHA256')
    elif config.get('engineering_manifest_sha256') is not None:
        raise ValueError('engineering manifest fingerprint has no manifest path')
    training = config['training']
    for name in ('epochs', 'batch_size', 'cpu_threads', 'patience', 'minimum_epochs'):
        if type(training[name]) is not int or training[name] < 1:
            raise ValueError(f'{name} must be a positive integer')
    if training['minimum_epochs'] > training['epochs']:
        raise ValueError('minimum_epochs exceeds epoch budget')
    for name in ('learning_rate', 'gradient_clip_norm'):
        if not math.isfinite(training[name]) or training[name] <= 0:
            raise ValueError(f'{name} must be finite and positive')
    for name in ('weight_decay', 'lambda_summary', 'minimum_improvement'):
        if not math.isfinite(training[name]) or training[name] < 0:
            raise ValueError(f'{name} must be finite and nonnegative')
    if training['selection_metric'] != 'validation_total_loss':
        raise ValueError('freeze validation_total_loss before training')
    ModelConfig(**config['model'])
    return config


def verify_release(config):
    directory = Path(config['dataset_dir'])
    release_path = directory / '发布文件校验.json'
    if sha256(release_path) != config['dataset_release_sha256']:
        raise ValueError('dataset release manifest fingerprint changed')
    release = read_json(release_path)
    records = {str(release_path): sha256(release_path)}
    for filename, expected in release['artifacts_sha256'].items():
        path = (directory / filename).resolve()
        if not path.is_relative_to(directory.resolve()):
            raise ValueError('release artifact escapes dataset directory')
        actual = sha256(path)
        if actual != expected:
            raise ValueError(f'dataset artifact fingerprint mismatch: {filename}')
        records[str(path)] = actual
    policy = Path(config['cci_policy'])
    if sha256(policy) != config['cci_policy_sha256']:
        raise ValueError('frozen CCI policy fingerprint changed')
    records[str(policy)] = sha256(policy)
    return records


def verify_inputs(config):
    """Freeze external per-trial graph files too, including held-out schemas.

    Hashing held-out bytes does not predict held-out trajectories or fit the
    graph vocabulary. Their fixed paths are already in the released index.
    """
    records = dict(verify_release(config))
    directory = Path(config['dataset_dir'])
    partitions = read_json(directory / '训练验证测试划分.json')['primary']['partitions']
    source = [json.loads(line) for line in (directory / '原始试次索引_只读副本.jsonl').read_text(
              encoding='utf-8-sig').splitlines() if line.strip()]
    mapping = {row['trial_id']: row for row in source}
    if len(mapping) != len(source):
        raise ValueError('duplicate source trial ID')
    resolver = EngineeringFactsResolver(directory, config.get('engineering_manifest'),
                                        config.get('engineering_manifest_sha256'))
    if resolver.manifest_path is not None:
        records[str(resolver.manifest_path)] = resolver.manifest_sha256
    for split in ('train', 'validation', 'test'):
        for trial_id in partitions[split]['trial_ids']:
            fact_path = resolver.resolve(mapping[trial_id])
            records[str(fact_path)] = sha256(fact_path)
    return records


def code_fingerprints():
    paths = sorted((PROJECT / 'src' / 'condition_risk_v3').glob('*.py'))
    paths += [PROJECT / 'tools' / 'offline_annotated_dataset_loader.py',
              PROJECT / 'src' / 'trajectory_v2' / 'losses.py',
              PROJECT / 'src' / 'trajectory_v2' / 'model.py',
              PROJECT / 'src' / 'trajectory' / 'model.py',
              PROJECT / 'src' / 'trajectory' / 'losses.py']
    return {str(path): sha256(path) for path in paths}


def seed_all(seed, training):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(training['cpu_threads'])
    torch.use_deterministic_algorithms(training.get('deterministic', True))


def data_for_config(config, **kwargs):
    options = {}
    if config.get('engineering_manifest') is not None:
        options.update(engineering_manifest=config['engineering_manifest'],
                       engineering_manifest_sha256=config['engineering_manifest_sha256'])
    return OfflineModelData(config['dataset_dir'], history_seconds=config['history_seconds'], **options, **kwargs)


def move(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: move(child, device) for key, child in value.items()}
    return value


def network_inputs(batch):
    # Future labels, IDs, split codes and original scores never reach forward.
    return {key: batch[key] for key in ('history', 'current', 'action', 'K')}


class EpochTotals:
    """Aggregate sufficient statistics, independent of batch partitioning."""
    def __init__(self):
        self.squared = np.zeros(3, dtype=np.float64)
        self.count = np.zeros(3, dtype=np.float64)
        self.summary = np.zeros(4, dtype=np.float64)
        self.summary_count = np.zeros(4, dtype=np.float64)

    def add(self, losses):
        def array(key):
            return losses[key].detach().cpu().numpy().astype(np.float64)
        self.squared += array('trajectory_squared_error_sum')
        self.count += array('trajectory_valid_count')
        self.summary += array('summary_loss_sum')
        self.summary_count += array('summary_valid_count')

    def result(self, weight):
        valid = self.count > 0
        if not valid.any():
            raise ValueError('no valid trajectory supervision in partition')
        trajectory = float(np.mean(self.squared[valid] / self.count[valid]))
        summary_valid = self.summary_count > 0
        summary = float(np.mean(self.summary[summary_valid] / self.summary_count[summary_valid])) if summary_valid.any() else 0.0
        return {'total': trajectory + weight * summary, 'trajectory': trajectory,
                'summary': summary, 'valid_cells': self.count.astype(int).tolist(),
                'summary_valid_samples': self.summary_count.astype(int).tolist()}


def epoch_pass(model, rows, config, device, *, optimizer=None, generator=None):
    training = optimizer is not None
    model.train(training)
    order = torch.randperm(len(rows), generator=generator).tolist() if training else list(range(len(rows)))
    totals = EpochTotals()
    size = config['batch_size']
    with torch.set_grad_enabled(training):
        for start in range(0, len(rows), size):
            batch = move(collate_model_rows([rows[i] for i in order[start:start + size]]), device)
            prediction = model(network_inputs(batch))
            losses = compute_offline_losses(prediction, batch, lambda_summary=config['lambda_summary'])
            if training:
                optimizer.zero_grad(set_to_none=True)
                losses['total'].backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip_norm'], error_if_nonfinite=True)
                if not bool(torch.isfinite(norm)):
                    raise FloatingPointError('nonfinite gradient')
                optimizer.step()
            totals.add(losses)
    return totals.result(config['lambda_summary'])


def improved(value, best, minimum_improvement):
    return math.isfinite(value) and value < best - minimum_improvement


def predict(model, rows, device, batch_size):
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            batch = move(collate_model_rows(rows[start:start + batch_size]), device)
            outputs.append(model(network_inputs(batch)).cpu().numpy())
    return np.concatenate(outputs)


def labels_for(directory, trial_ids):
    path = Path(directory) / '逐条样本后果标注.jsonl'
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    mapping = {row['trial_id']: row for row in rows}
    if len(mapping) != len(rows):
        raise ValueError('duplicate raw label trial ID')
    return [mapping[trial_id] for trial_id in trial_ids]


def evaluate_split(model, rows, data, split, config, device, output):
    pred = predict(model, rows, device, config['training']['batch_size'])
    batch = collate_model_rows(rows)
    ids = data.trial_ids[split]
    report = evaluate_predictions(pred, batch['future'].numpy(), batch['future_mask'].numpy(),
                                  current_normalized=batch['current'][:, :22].numpy(),
                                  current_mask=batch['current'][:, 22:44].numpy(),
                                  raw_labels=labels_for(config['dataset_dir'], ids), trial_ids=ids)
    report['evaluation_scope'] = config['evaluation_scope']
    report['formal_prospective_test'] = False
    report['model_variant'] = config['variant']
    physical = physical_from_offline(torch.as_tensor(pred)).numpy()
    np.savez_compressed(output / '预测轨迹.npz', trial_ids=np.asarray(ids),
                        prediction_normalized=pred, prediction_physical=physical,
                        target_normalized=batch['future'].numpy(), target_mask=batch['future_mask'].numpy())
    write_json(output / '评价结果.json', report)
    return report


def check(config):
    inputs_before = verify_inputs(config)
    data = data_for_config(config)
    # Validate held-out schemas against the TRAIN-only frozen layout without
    # predicting held-out trajectories or using outcomes to change the layout.
    data.load_split('validation')
    data.load_split('test')
    seed_all(config['training']['seed'], config['training'])
    models, audit = build_offline_models(data.sample_inputs, ModelConfig(**config['model']))
    model = models[config['variant']].cpu().eval()
    # Read-only schema checks may cover all partitions; predictions only use train.
    rows = data.load_split('train')[:2]
    batch = collate_model_rows(rows)
    with torch.no_grad():
        prediction = model(network_inputs(batch))
        losses = compute_offline_losses(prediction, batch, lambda_summary=config['training']['lambda_summary'])
    if tuple(prediction.shape) != (len(rows), 240, 3) or not bool(torch.isfinite(prediction).all()):
        raise ValueError('invalid new-model forward output')
    # In-memory checkpoint round trip only; never publish untrained weights as trained.
    memory = io.BytesIO()
    torch.save(model.state_dict(), memory)
    memory.seek(0)
    rebuilt = rebuild_offline_model(audit['model_metadata'], config['variant']).eval()
    rebuilt.load_state_dict(torch.load(memory, map_location='cpu', weights_only=True))
    with torch.no_grad():
        reloaded = rebuilt(network_inputs(batch))
    reload_error = float((prediction - reloaded).abs().max())
    if reload_error != 0:
        raise ValueError('checkpoint round trip changed predictions')
    if verify_inputs(config) != inputs_before:
        raise ValueError('read-only input fingerprint changed during check')
    output = Path(config['check_output_root']) / stamp()
    output.mkdir(parents=True, exist_ok=False)
    report = {'schema': 'offline-new-model-integration-check-v1', 'checked_utc': datetime.now(timezone.utc).isoformat(),
              'training_executed': False, 'optimizer_created': False, 'collection_executed': False,
              'test_predictions_executed': False, 'data_audit': data.audit, 'model_audit': audit,
              'variant': config['variant'], 'history_shape': list(batch['history'].shape),
              'action_shape': list(batch['action'].shape), 'prediction_shape': list(prediction.shape),
              'finite_loss': bool(torch.isfinite(losses['total'])), 'reload_max_error': reload_error,
              'performance_metrics': None, 'note': 'Untrained train-split forward is an interface check, not model performance.',
              'input_fingerprints': inputs_before, 'code_fingerprints': code_fingerprints()}
    write_json(output / '接入验收.json', report)
    write_json(output / '冻结配置.json', config)
    print(json.dumps({'mode': 'check', 'report': str(output / '接入验收.json'),
                      'training_executed': False, 'test_predictions_executed': False}, ensure_ascii=False))
    return output


def train(config):
    fingerprints = verify_inputs(config)
    data = data_for_config(config)
    settings = config['training']
    seed_all(settings['seed'], settings)
    models, audit = build_offline_models(data.sample_inputs, ModelConfig(**config['model']))
    device = torch.device(settings['device'])
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('requested CUDA is unavailable; no silent device fallback')
    model = models[config['variant']].to(device)
    # Test rows are not used in this function; no test predictions or scores.
    train_rows, validation_rows = data.load_split('train'), data.load_split('validation')
    output = Path(config['output_root']) / f"{config['variant']}_seed{settings['seed']}_{stamp()}"
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / '冻结配置.json', config)
    write_json(output / '数据与模型审计.json', {'data': data.audit, 'model': audit, 'fingerprints': fingerprints})
    write_json(output / '输入编码布局.json', data.encoding_spec)
    status = {'training_executed': True, 'state': 'running', 'test_evaluated': False,
              'collection_executed': False, 'evaluation_scope': config['evaluation_scope']}
    write_json(output / '运行状态.json', status)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['learning_rate'], weight_decay=settings['weight_decay'])
    generator = torch.Generator().manual_seed(settings['seed'])
    best, best_epoch, wait = math.inf, 0, 0
    try:
        with (output / '训练与验证曲线.jsonl').open('x', encoding='utf-8') as log:
            for epoch in range(1, settings['epochs'] + 1):
                training_metrics = epoch_pass(model, train_rows, settings, device, optimizer=optimizer, generator=generator)
                validation_metrics = epoch_pass(model, validation_rows, settings, device)
                score = validation_metrics['total']
                if not math.isfinite(score):
                    raise FloatingPointError('nonfinite validation selection metric')
                if improved(score, best, settings['minimum_improvement']):
                    best, best_epoch, wait = score, epoch, 0
                    torch.save({'schema': 'condition-risk-checkpoint-v1', 'variant': config['variant'],
                                'epoch': epoch, 'validation_loss': score, 'config': config,
                                'model_metadata': audit['model_metadata'], 'encoding_spec': data.encoding_spec,
                                'model_state': {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
                                'input_fingerprints': fingerprints, 'code_fingerprints': code_fingerprints()},
                               output / '最佳验证模型.pt')
                else:
                    wait += 1
                line = {'epoch': epoch, 'train': training_metrics, 'validation': validation_metrics,
                        'best_epoch': best_epoch, 'test_evaluated': False}
                log.write(json.dumps(line, ensure_ascii=False, allow_nan=False) + '\n')
                log.flush()
                print(json.dumps({'epoch': epoch, 'train_loss': training_metrics['total'],
                                  'validation_loss': score, 'best_epoch': best_epoch}), flush=True)
                if epoch >= settings['minimum_epochs'] and wait >= settings['patience']:
                    break
        checkpoint = torch.load(output / '最佳验证模型.pt', map_location='cpu', weights_only=True)
        model.load_state_dict(checkpoint['model_state'])
        validation_output = output / '验证集评价'
        validation_output.mkdir()
        evaluate_split(model, validation_rows, data, 'validation', config, device, validation_output)
        if verify_inputs(config) != fingerprints:
            raise ValueError('input dataset/policy changed while training')
        lock = {'schema': 'locked-model-for-posthoc-test-v1', 'best_epoch': best_epoch,
                'best_validation_loss': best, 'epochs_executed': epoch,
                'checkpoint_sha256': sha256(output / '最佳验证模型.pt'),
                'config_sha256': sha256(output / '冻结配置.json'),
                'test_evaluated': False, 'formal_prospective_test': False,
                'instruction': 'Use test subcommand; do not tune this model against its test results.'}
        write_json(output / '模型锁定.json', lock)
        status.update(state='complete', best_epoch=best_epoch, epochs_executed=epoch)
    except BaseException as error:
        status.update(state='failed', error_type=type(error).__name__, error=str(error))
        raise
    finally:
        write_json(output / '运行状态.json', status)
    return output


def test(run_dir):
    directory = Path(run_dir).resolve()
    lock = read_json(directory / '模型锁定.json')
    checkpoint_path = directory / '最佳验证模型.pt'
    if sha256(checkpoint_path) != lock['checkpoint_sha256'] or sha256(directory / '冻结配置.json') != lock['config_sha256']:
        raise ValueError('locked model or configuration changed')
    output = directory / '测试集评价'
    if output.exists():
        raise FileExistsError('test report already exists; preserve the first locked evaluation')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    config = read_json(directory / '冻结配置.json')
    if config != checkpoint['config']:
        raise ValueError('checkpoint/config mismatch')
    if verify_inputs(config) != checkpoint['input_fingerprints']:
        raise ValueError('frozen input fingerprints changed')
    if code_fingerprints() != checkpoint['code_fingerprints']:
        raise ValueError('model/data/loss code changed since lock; audit before evaluating')
    data = data_for_config(config, encoding_spec=checkpoint['encoding_spec'])
    if data.encoding_spec != checkpoint['encoding_spec']:
        raise ValueError('frozen graph layout changed')
    model = rebuild_offline_model(checkpoint['model_metadata'], checkpoint['variant'])
    model.load_state_dict(checkpoint['model_state'])
    output.mkdir()
    evaluate_split(model, data.load_split('test'), data, 'test', config, torch.device('cpu'), output)
    write_json(output / '锁定模型与评价范围.json', {**lock, 'test_evaluated': True,
               'checkpoint_path': str(checkpoint_path), 'evaluation_scope': config['evaluation_scope'],
               'warning': 'Posthoc development holdout; no liquid/pressure violation positives in this test split.'})
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', nargs='?', default='check', choices=('check', 'train', 'test'))
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args(argv)
    if args.mode == 'test':
        if args.run_dir is None:
            parser.error('test requires --run-dir of a locked completed run')
        output = test(args.run_dir)
    else:
        config = resolve_config(args.config)
        output = check(config) if args.mode == 'check' else train(config)
    print(str(output))


if __name__ == '__main__':
    main()
