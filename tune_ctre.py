from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import torch
import yaml
from run_baselines import FINAL_SEEDS, _clf_splits, _reg_splits, _safe_stratified_holdout, is_timeseries, load_high_dim, load_regression_large, load_sklearn_hparam, save_or_validate_splits
from run_ctre_all import SCHEMA_FILES, build_cfg, run_ablation_fold, run_ctre_fold
PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_KEYS = {'token_dim', 'n_heads', 'n_layers', 'mask_ratio', 'lambda_con', 'group_size', 'grouping_eta', 'lambda_reuse', 'n_members', 'use_group_reencoding', 'use_class_balanced_loss'}
FALLBACKS = {'pretrain_epochs': 60, 'ensemble_base_epochs': 50, 'lr_pretrain': 0.001, 'lr_base': 0.001, 'batch_size': 64, 'encode_batch_size': 256, 'base_learner_hidden': 128}

@dataclass(frozen=True)
class Budget:
    name: str
    n_members: int
    pretrain_epochs: int
    base_epochs: int

def _datasets_from_yaml(schema: str, cfg: dict) -> dict:
    if schema == 'sklearn_hparam':
        return {k: v for k, v in cfg.items() if isinstance(v, dict) and 'meta' in v}
    return cfg.get('datasets', {})

def load_experiment(schema: str, dataset: str):
    cfg_path = PROJECT_ROOT / SCHEMA_FILES[schema]
    with open(cfg_path, encoding='utf-8') as fh:
        yaml_cfg = yaml.safe_load(fh)
    datasets = _datasets_from_yaml(schema, yaml_cfg)
    if dataset not in datasets:
        raise KeyError(f"Dataset '{dataset}' is not present in {cfg_path}")
    ds_cfg = datasets[dataset]
    if schema == 'sklearn_hparam':
        loaded = load_sklearn_hparam(dataset, ds_cfg)
    elif schema == 'classification_high_dim':
        loaded = load_high_dim(dataset, ds_cfg)
    else:
        loaded = load_regression_large(dataset, ds_cfg)
    X, y, task, pp_cfg, split_cfg = loaded
    defaults = yaml_cfg.get('model_defaults', {})
    recommended = ds_cfg.get('recommended', {})
    overrides = ds_cfg.get('overrides', {})
    effective = {**FALLBACKS, **defaults, **recommended, **overrides}
    return (X, y, task, pp_cfg, split_cfg, ds_cfg, defaults, recommended, overrides, effective)

def make_outer_splits(X, y, task: str, split_cfg: dict, pp_cfg: dict, n_folds: int):
    seeds = list(FINAL_SEEDS[:n_folds])
    if task == 'classification':
        splits = _clf_splits(y, split_cfg, seeds)
    else:
        splits = _reg_splits(X, y, split_cfg, seeds, pp_cfg)
        if is_timeseries(split_cfg):
            splits = splits * n_folds
    if len(splits) < n_folds:
        raise ValueError(f'Only {len(splits)} splits available for {n_folds} folds')
    return (splits[:n_folds], seeds)

def make_tuning_indices(y: np.ndarray, first_split, task: str, tune_fraction: float, seed: int=42, pp_cfg: dict | None=None):
    tr0, weight_val, outer_test = first_split
    tr0 = np.asarray(tr0, dtype=np.int64)
    if task == 'classification':
        train_core, tune_val = _safe_stratified_holdout(tr0, y, tune_fraction, seed)
    elif pp_cfg is not None and '_group_ids' in pp_cfg:
        from sklearn.model_selection import GroupShuffleSplit
        groups = np.asarray(pp_cfg['_group_ids'])
        splitter = GroupShuffleSplit(n_splits=1, test_size=tune_fraction, random_state=seed)
        core_local, tune_local = next(splitter.split(np.zeros(len(tr0)), y[tr0], groups=groups[tr0]))
        train_core, tune_val = (tr0[core_local], tr0[tune_local])
    else:
        from sklearn.model_selection import ShuffleSplit
        splitter = ShuffleSplit(1, test_size=tune_fraction, random_state=seed)
        core_local, tune_local = next(splitter.split(np.zeros(len(tr0))))
        train_core, tune_val = (tr0[core_local], tr0[tune_local])
    weight_val = np.asarray(weight_val, dtype=np.int64)
    outer_test = np.asarray(outer_test, dtype=np.int64)
    sets = [set(train_core), set(weight_val), set(tune_val), set(outer_test)]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            if sets[i].intersection(sets[j]):
                raise ValueError('Tuning partitions overlap')
    if pp_cfg is not None and '_group_ids' in pp_cfg:
        groups = np.asarray(pp_cfg['_group_ids'])
        group_sets = [set(groups[idx]) for idx in (train_core, weight_val, tune_val, outer_test)]
        for i in range(len(group_sets)):
            for j in range(i + 1, len(group_sets)):
                if group_sets[i].intersection(group_sets[j]):
                    raise ValueError('Tuning partitions have group leakage')
    return (np.asarray(train_core, dtype=np.int64), weight_val, np.asarray(tune_val, dtype=np.int64), outer_test)

def token_head_choices(dataset: str) -> list[str]:
    if dataset == 'california_housing':
        return ['2x1', '4x1', '8x2']
    if dataset == 'ames_housing':
        return ['2x1', '4x1', '8x2', '16x4']
    if dataset == 'mercedes_benz':
        return ['2x1', '4x1', '6x2', '8x2']
    if dataset == 'bluebook_bulldozers':
        return ['2x1', '4x1', '6x2', '8x2']
    if dataset == 'caterpillar_tube_pricing':
        return ['2x1', '4x1', '6x2', '8x2']
    if dataset == 'bank_marketing':
        return ['2x1', '4x1', '8x2']
    if dataset == 'internet_advertisements':
        return ['2x1', '4x1', '6x2', '8x2']
    if dataset in ('kddcup09_churn', 'aps_failure', 'allstate_claims_severity'):
        return ['2x1', '4x1', '6x2', '8x2', '16x4']
    if dataset == 'fabert':
        return ['2x1', '4x1', '6x2', '8x2']
    if dataset == 'gas_sensor_drift':
        return ['2x1', '4x1', '6x2', '8x2', '16x4']
    return ['2x1', '4x1', '6x2', '8x2', '16x4']

def expand_params(raw: dict[str, Any]) -> dict[str, Any]:
    out = dict(raw)
    label = str(out.pop('token_head'))
    token_dim, n_heads = (int(v) for v in label.split('x', 1))
    if token_dim % n_heads:
        raise ValueError(f'token_dim={token_dim} not divisible by n_heads={n_heads}')
    out['token_dim'] = token_dim
    out['n_heads'] = n_heads
    return out

def suggest_params(trial, dataset: str, task: str, d: int) -> dict[str, Any]:
    if dataset == 'california_housing':
        group_sizes = [2, 4]
    elif dataset == 'ames_housing':
        group_sizes = [q for q in (4, 8, 12, 16) if q <= d]
    elif dataset == 'mercedes_benz':
        group_sizes = [q for q in (4, 8, 16, 32) if q <= d]
    elif dataset == 'bluebook_bulldozers':
        group_sizes = [q for q in (4, 8, 12, 16) if q <= d]
    elif dataset == 'caterpillar_tube_pricing':
        group_sizes = [q for q in (4, 8, 12, 16) if q <= d]
    elif dataset == 'bank_marketing':
        group_sizes = [q for q in (2, 4, 8) if q <= d]
    elif dataset == 'blogfeedback':
        group_sizes = [q for q in (8, 16, 24, 32) if q <= d]
    elif dataset == 'internet_advertisements':
        group_sizes = [q for q in (16, 24, 32, 48) if q <= d]
    elif dataset in ('kddcup09_churn', 'aps_failure', 'allstate_claims_severity'):
        group_sizes = [q for q in (8, 16, 24, 32) if q <= d]
    elif dataset == 'fabert':
        group_sizes = [q for q in (16, 24, 32, 48) if q <= d]
    elif dataset == 'gas_sensor_drift':
        group_sizes = [q for q in (4, 8, 16, 24) if q <= d]
    elif dataset == 'superconductivity':
        group_sizes = [q for q in (4, 8, 16, 24) if q <= d]
    else:
        group_sizes = [q for q in (16, 24, 32) if q <= d]
    if not group_sizes:
        group_sizes = list(range(1, max(2, d + 1)))
    raw = {'token_head': trial.suggest_categorical('token_head', token_head_choices(dataset)), 'n_layers': trial.suggest_categorical('n_layers', [1, 2, 3] if dataset == 'california_housing' else [1, 2]), 'mask_ratio': trial.suggest_categorical('mask_ratio', [0.15, 0.3, 0.45]), 'lambda_con': trial.suggest_categorical('lambda_con', [0.1, 0.5, 1.0]), 'group_size': trial.suggest_categorical('group_size', group_sizes), 'grouping_eta': trial.suggest_categorical('grouping_eta', [0.1, 0.3, 0.5]), 'lambda_reuse': trial.suggest_categorical('lambda_reuse', [0.3, 0.5, 0.7]), 'lr_pretrain': trial.suggest_categorical('lr_pretrain', [0.0005, 0.001, 0.003]), 'lr_base': trial.suggest_categorical('lr_base', [0.0005, 0.001, 0.003]), 'base_learner_hidden': trial.suggest_categorical('base_learner_hidden', [64, 128, 256])}
    return expand_params(raw)

def config_id(params: dict[str, Any]) -> str:
    payload = json.dumps(params, sort_keys=True, separators=(',', ':'))
    return hashlib.sha1(payload.encode('utf-8')).hexdigest()[:12]

def selection_id(params: dict[str, Any], budget: Budget) -> str:
    return config_id({'params': params, 'budget': {'n_members': budget.n_members, 'pretrain_epochs': budget.pretrain_epochs, 'ensemble_base_epochs': budget.base_epochs}})

def _metric_name(task: str) -> str:
    return 'balanced_accuracy' if task == 'classification' else 'normalized_rmse'

def _is_better(task: str, left: float, right: float) -> bool:
    return left > right if task == 'classification' else left < right

def _sort_records(task: str, records: list[dict]) -> list[dict]:
    valid = [r for r in records if not r.get('error') and math.isfinite(float(r['metric']))]
    return sorted(valid, key=lambda r: float(r['metric']), reverse=task == 'classification')

def _atomic_yaml(data: Any, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    with open(tmp, 'w', encoding='utf-8') as fh:
        yaml.safe_dump(data, fh, sort_keys=False, allow_unicode=True)
    os.replace(tmp, path)

def _save_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    keys = sorted({k for row in rows for k in row})
    tmp = path.with_suffix(path.suffix + '.tmp')
    with open(tmp, 'w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=keys, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)

def _candidate_cfg(defaults: dict, recommended: dict, overrides: dict, candidate: dict, budget: Budget, d: int, n_classes: int, task: str):
    model_overrides = {k: v for k, v in candidate.items() if k in MODEL_KEYS}
    model_overrides.update({'n_members': budget.n_members, 'use_group_reencoding': True})
    cfg = build_cfg(defaults, {**recommended, **overrides, **model_overrides}, d, [], n_classes, task)
    params = {**FALLBACKS, **defaults, **recommended, **overrides, **candidate, 'pretrain_epochs': budget.pretrain_epochs, 'ensemble_base_epochs': budget.base_epochs}
    return (cfg, params)

def evaluate_candidate(candidate: dict, budget: Budget, context: dict, indices, device: torch.device, seed: int=42):
    X, y = (context['X'], context['y'])
    task, pp_cfg = (context['task'], context['pp_cfg'])
    n_classes = context['n_classes']
    cfg, params = _candidate_cfg(context['defaults'], context['recommended'], context['overrides'], candidate, budget, X.shape[1], n_classes, task)
    train_core, weight_val, tune_val = indices
    t0 = time.time()
    try:
        result = run_ctre_fold(X, y, train_core, weight_val, tune_val, pp_cfg, task, n_classes, cfg, params, device, seed, collect_members=False)
        metric = float(result['ens'][_metric_name(task)])
        return {'config_id': config_id(candidate), 'metric': metric, 'elapsed_s': time.time() - t0, 'params': candidate, 'error': ''}
    except Exception as exc:
        traceback.print_exc()
        return {'config_id': config_id(candidate), 'metric': float('nan'), 'elapsed_s': time.time() - t0, 'params': candidate, 'error': str(exc)[:500]}
    finally:
        if device.type == 'cuda':
            torch.cuda.empty_cache()

def run_stage_candidates(stage: str, candidates: list[dict], budget: Budget, context: dict, indices, device: torch.device, out_dir: Path) -> list[dict]:
    state_path = out_dir / f'{stage}.yaml'
    records: list[dict] = []
    if state_path.exists():
        with open(state_path, encoding='utf-8') as fh:
            loaded = yaml.safe_load(fh) or []
        if isinstance(loaded, list):
            records = loaded
        print(f'[{stage}] resume: loaded {len(records)} saved candidates', flush=True)
    for i, candidate in enumerate(candidates, 1):
        cid = config_id(candidate)
        saved = next((r for r in records if r.get('config_id') == cid and (not r.get('error')) and math.isfinite(float(r.get('metric', float('nan'))))), None)
        if saved is not None:
            print(f"[{stage} {i}/{len(candidates)}] resume skip id={cid}  metric={float(saved['metric']):.6f}", flush=True)
            continue
        print(f'\n[{stage} {i}/{len(candidates)}] id={config_id(candidate)} budget={budget}  params={candidate}', flush=True)
        row = evaluate_candidate(candidate, budget, context, indices, device)
        records = [r for r in records if r.get('config_id') != cid]
        records.append(row)
        status = f"metric={row['metric']:.6f}" if not row['error'] else f"FAILED: {row['error']}"
        print(f"[{stage} {i}/{len(candidates)}] {status}  elapsed={row['elapsed_s']:.1f}s", flush=True)
        _atomic_yaml(records, state_path)
        flat = [{'config_id': r['config_id'], 'metric': r['metric'], 'elapsed_s': r['elapsed_s'], 'error': r['error'], 'params': json.dumps(r['params'], sort_keys=True)} for r in records]
        _save_csv(flat, out_dir / f'{stage}.csv')
    return records

def _unique_top_from_study(study, task: str, count: int) -> list[dict]:
    import optuna
    trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None and math.isfinite(float(t.value))]
    trials.sort(key=lambda t: float(t.value), reverse=task == 'classification')
    out, seen = ([], set())
    for trial in trials:
        candidate = dict(trial.user_attrs['expanded_params'])
        cid = config_id(candidate)
        if cid in seen:
            continue
        seen.add(cid)
        out.append(candidate)
        if len(out) == count:
            break
    return out

def save_best_yaml(path: Path, schema: str, dataset: str, task: str, best_record: dict, effective: dict, budget: Budget, split_sizes: dict, selection_stage: str) -> None:
    selected = dict(best_record['params'])
    full_effective = {**effective, **selected, 'n_members': budget.n_members, 'pretrain_epochs': budget.pretrain_epochs, 'ensemble_base_epochs': budget.base_epochs, 'use_group_reencoding': True}
    payload = {'schema': schema, 'dataset': dataset, 'task': task, 'selection_metric': _metric_name(task), 'selection_value': float(best_record['metric']), 'selection_stage': selection_stage, 'selection_budget': {'n_members': budget.n_members, 'pretrain_epochs': budget.pretrain_epochs, 'ensemble_base_epochs': budget.base_epochs}, 'split_sizes': split_sizes, 'selected_overrides': selected, 'full_effective_config': full_effective}
    _atomic_yaml(payload, path)

def final_evaluation(best: dict, full_budget: Budget, context: dict, splits, seeds, device: torch.device, out_dir: Path) -> dict:
    task = context['task']
    cfg, params = _candidate_cfg(context['defaults'], context['recommended'], context['overrides'], best, full_budget, context['X'].shape[1], context['n_classes'], task)
    selected_id = selection_id(best, full_budget)
    folds_path = out_dir / 'ctre_tuned_folds.csv'
    rows: list[dict] = []
    if folds_path.exists():
        with open(folds_path, newline='', encoding='utf-8') as fh:
            rows = list(csv.DictReader(fh))
        print(f'[final tuned CTRE] resume: loaded {len(rows)} saved folds', flush=True)
    for i, ((tr, val, te), seed) in enumerate(zip(splits, seeds), 1):
        saved = next((r for r in rows if str(r.get('fold')) == str(i) and str(r.get('seed')) == str(seed) and (r.get('selection_id') == selected_id) and (not r.get('error')) and (r.get(_metric_name(task)) not in (None, ''))), None)
        if saved is not None:
            print(f'[final tuned CTRE {i}/{len(splits)}] resume skip  {_metric_name(task)}={float(saved[_metric_name(task)]):.6f}', flush=True)
            continue
        print(f'\n[final tuned CTRE {i}/{len(splits)}] seed={seed}', flush=True)
        t0 = time.time()
        try:
            result = run_ctre_fold(context['X'], context['y'], tr, val, te, context['pp_cfg'], task, context['n_classes'], cfg, params, device, seed, collect_members=True)
            row = {'fold': i, 'seed': seed, 'selection_id': selected_id, **result['ens']}
            rows = [r for r in rows if not (str(r.get('fold')) == str(i) and str(r.get('seed')) == str(seed))]
            rows.append(row)
            print(f'[final tuned CTRE {i}/{len(splits)}] {_metric_name(task)}={row[_metric_name(task)]:.6f}  elapsed={time.time() - t0:.1f}s', flush=True)
        except Exception as exc:
            traceback.print_exc()
            rows = [r for r in rows if not (str(r.get('fold')) == str(i) and str(r.get('seed')) == str(seed))]
            rows.append({'fold': i, 'seed': seed, 'selection_id': selected_id, 'error': str(exc)[:500]})
        _save_csv(rows, folds_path)
    ok = [r for r in rows if not r.get('error')]
    if not ok:
        raise RuntimeError('All final tuned CTRE folds failed')

    def numeric_keys_for(row: dict) -> set[str]:
        keys = set()
        for key, value in row.items():
            if key in {'fold', 'seed', 'error'} or value in (None, ''):
                continue
            try:
                float(value)
                keys.add(key)
            except (TypeError, ValueError):
                pass
        return keys
    numeric_keys = sorted(set.intersection(*[numeric_keys_for(row) for row in ok]))
    summary = {'n_successful_folds': len(ok), 'n_requested_folds': len(splits)}
    for key in numeric_keys:
        values = np.asarray([float(row[key]) for row in ok])
        summary[f'{key}_mean'] = float(values.mean())
        summary[f'{key}_std'] = float(values.std())
    _atomic_yaml(summary, out_dir / 'ctre_tuned_summary.yaml')
    return summary

def tuned_ablation_evaluation(best: dict, full_budget: Budget, context: dict, splits, seeds, device: torch.device, out_dir: Path) -> None:
    task = context['task']
    cfg, params = _candidate_cfg(context['defaults'], context['recommended'], context['overrides'], best, full_budget, context['X'].shape[1], context['n_classes'], task)
    selected_id = selection_id(best, full_budget)
    ablation_path = out_dir / 'ctre_tuned_ablation_folds.csv'
    rows: list[dict] = []
    if ablation_path.exists():
        with open(ablation_path, newline='', encoding='utf-8') as fh:
            rows = list(csv.DictReader(fh))
        print(f'[tuned ablation] resume: loaded {len(rows)} saved rows', flush=True)
    variants = ['mlp', 'raw_rot', 'ctr_single', 'no_group_reencoding']
    display_metric = 'balanced_accuracy' if task == 'classification' else 'rmse'
    for variant in variants:
        print(f'\n[tuned ablation: {variant}]', flush=True)
        for fold, ((tr, val, te), seed) in enumerate(zip(splits, seeds), 1):
            saved = next((r for r in rows if r.get('variant') == variant and str(r.get('fold')) == str(fold) and (str(r.get('seed')) == str(seed)) and (r.get('selection_id') == selected_id) and (not r.get('error')) and (r.get(display_metric) not in (None, ''))), None)
            if saved is not None:
                print(f'  fold {fold}/{len(splits)} resume skip  {display_metric}={float(saved[display_metric]):.6f}', flush=True)
                continue
            t0 = time.time()
            try:
                metrics = run_ablation_fold(variant, context['X'], context['y'], tr, val, te, context['pp_cfg'], task, context['n_classes'], cfg, params, device, seed)
                row = {'variant': variant, 'fold': fold, 'seed': seed, 'selection_id': selected_id, 'reused_final_evaluation': False, 'elapsed_s': time.time() - t0, **metrics}
                print(f'  fold {fold}/{len(splits)}  {display_metric}={row[display_metric]:.6f}', flush=True)
            except Exception as exc:
                traceback.print_exc()
                row = {'variant': variant, 'fold': fold, 'seed': seed, 'selection_id': selected_id, 'reused_final_evaluation': False, 'error': str(exc)[:500]}
            rows = [r for r in rows if not (r.get('variant') == variant and str(r.get('fold')) == str(fold) and (str(r.get('seed')) == str(seed)))]
            rows.append(row)
            _save_csv(rows, ablation_path)
            if device.type == 'cuda':
                torch.cuda.empty_cache()
    final_path = out_dir / 'ctre_tuned_folds.csv'
    if not final_path.exists():
        raise FileNotFoundError('Final CTRE folds are required before running full-experiment ablations')
    rows = [r for r in rows if r.get('variant') != 'full_ctre']
    with open(final_path, newline='', encoding='utf-8') as fh:
        for saved in csv.DictReader(fh):
            row: dict[str, Any] = {'variant': 'full_ctre', 'fold': int(saved['fold']), 'seed': int(saved['seed']), 'reused_final_evaluation': True}
            for key, value in saved.items():
                if key in {'fold', 'seed'} or value in (None, ''):
                    continue
                if key == 'error':
                    row[key] = value
                else:
                    try:
                        row[key] = float(value)
                    except ValueError:
                        row[key] = value
            rows.append(row)
    _save_csv(rows, ablation_path)
    summary_rows = []
    for variant in variants + ['full_ctre']:
        valid = [r for r in rows if r.get('variant') == variant and (not r.get('error'))]
        values = [float(r[display_metric]) for r in valid if display_metric in r]
        if values:
            summary_rows.append({'variant': variant, 'metric': display_metric, 'mean': float(np.mean(values)), 'std': float(np.std(values)), 'n_folds': len(values), 'full_ctre_reused': variant == 'full_ctre'})
    _save_csv(summary_rows, out_dir / 'ctre_tuned_ablation_summary.csv')

def run_shared_baselines(args, out_dir: Path) -> None:
    cmd = [sys.executable, '-u', str(PROJECT_ROOT / 'run_baselines.py'), '--config', args.config, '--dataset', args.dataset, '--n-folds', str(args.n_folds), '--max-tune-seconds', str(args.baseline_max_tune_seconds), '--output-dir', str(out_dir), '--split-file', str(out_dir / 'outer_test_splits.npz'), '--device', args.device, '--resume']
    print('\n[full experiment] baselines on shared outer folds', flush=True)
    print('  ' + subprocess.list2cmdline(cmd), flush=True)
    completed = subprocess.run(cmd, cwd=PROJECT_ROOT)
    if completed.returncode:
        raise RuntimeError(f'Baseline stage failed with exit code {completed.returncode}')

def parse_args():
    parser = argparse.ArgumentParser(description='Standalone three-stage Optuna tuning + final CTRE evaluation')
    parser.add_argument('--config', choices=list(SCHEMA_FILES), required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--n-trials', type=int, default=20)
    parser.add_argument('--stage2-top', type=int, default=5)
    parser.add_argument('--stage3-top', type=int, default=2)
    parser.add_argument('--n-folds', type=int, default=5)
    parser.add_argument('--tune-timeout', type=float, default=0, help='Optional stage-1 seconds; 0 completes all trials')
    parser.add_argument('--tune-val-fraction', type=float, default=0.1)
    parser.add_argument('--output-dir', default=None)
    parser.add_argument('--best-config', default=None, help='Skip tuning and evaluate an existing best_ctre_config.yaml')
    parser.add_argument('--skip-final', action='store_true')
    parser.add_argument('--full-experiment', action='store_true', help='After tuning/final CTRE evaluation, run all baselines on the same outer folds')
    parser.add_argument('--run-ablations', action='store_true', help='Additionally run tuned CTRE ablations (disabled by default)')
    parser.add_argument('--baseline-max-tune-seconds', type=float, default=300, help='Per-baseline tuning budget used by --full-experiment')
    parser.add_argument('--skip-baselines', action='store_true', help='With --full-experiment, do not rerun unchanged baselines')
    parser.add_argument('--quick', action='store_true', help='Smoke test: 2 trials, 1 epoch, 1 final fold')
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    os.chdir(PROJECT_ROOT)
    if args.device.startswith('cuda') and (not torch.cuda.is_available()):
        raise RuntimeError('CUDA was requested but torch.cuda.is_available() is False')
    device = torch.device(args.device)
    if not 0 < args.tune_val_fraction < 0.5:
        raise ValueError('--tune-val-fraction must be between 0 and 0.5')
    stamp = datetime.now().strftime('%Y%m%d_%H%M')
    out_dir = Path(args.output_dir) if args.output_dir else PROJECT_ROOT / 'results' / f'ctre_tuning_{args.dataset}_{stamp}'
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'Output directory: {out_dir.resolve()}')
    print(f'Device: {device}')
    loaded = load_experiment(args.config, args.dataset)
    X, y, task, pp_cfg, split_cfg, ds_cfg, defaults, recommended, overrides, effective = loaded
    n_classes = int(np.max(y)) + 1 if task == 'classification' else 1
    n_folds = 1 if args.quick else args.n_folds
    splits, seeds = make_outer_splits(X, y, task, split_cfg, pp_cfg, n_folds)
    save_or_validate_splits(splits, out_dir / 'outer_test_splits.npz', len(y))
    train_core, weight_val, tune_val, outer_test = make_tuning_indices(y, splits[0], task, args.tune_val_fraction, pp_cfg=pp_cfg)
    tuning_indices = (train_core, weight_val, tune_val)
    split_sizes = {'train_core': len(train_core), 'member_weight_validation': len(weight_val), 'hyperparameter_validation': len(tune_val), 'outer_test_untouched_during_tuning': len(outer_test)}
    print(f'Task={task}  n={len(y)}  d={X.shape[1]}  splits={split_sizes}')
    context = {'X': X, 'y': y, 'task': task, 'pp_cfg': pp_cfg, 'n_classes': n_classes, 'defaults': defaults, 'recommended': recommended, 'overrides': overrides}
    full_budget = Budget('full', int(effective.get('n_members', 8)), int(effective['pretrain_epochs']), int(effective['ensemble_base_epochs']))
    if args.quick:
        args.n_trials = 2
        args.stage2_top = args.stage3_top = 1
        low_budget = mid_budget = Budget('quick', 2, 1, 1)
        full_budget = Budget('quick_full', 2, 1, 1)
    else:
        low_budget = Budget('screen', 3, 15, 15)
        mid_budget = Budget('refine', 5, 30, 30)
    if args.best_config:
        source_path = Path(args.best_config).resolve()
        if not source_path.exists():
            raise FileNotFoundError(f'Best CTRE config not found: {source_path}')
        with open(source_path, encoding='utf-8') as fh:
            saved_best = yaml.safe_load(fh)
        if saved_best.get('schema') != args.config:
            raise ValueError(f"Best config schema is {saved_best.get('schema')!r}, expected {args.config!r}")
        if saved_best.get('dataset') != args.dataset:
            raise ValueError(f"Best config dataset is {saved_best.get('dataset')!r}, expected {args.dataset!r}")
        best = dict(saved_best.get('selected_overrides', {}))
        saved_budget = saved_best.get('selection_budget', {})
        selected_budget = Budget('selected', int(saved_budget.get('n_members', effective.get('n_members', 8))), int(saved_budget.get('pretrain_epochs', effective['pretrain_epochs'])), int(saved_budget.get('ensemble_base_epochs', effective['ensemble_base_epochs'])))
        if not best:
            raise ValueError(f'No selected_overrides found in {source_path}')
        evaluation_copy = dict(saved_best)
        evaluation_copy['evaluation_source_best_config'] = str(source_path)
        evaluation_copy['evaluation_n_folds'] = len(splits)
        evaluation_copy['evaluation_split_sizes_first_fold'] = split_sizes
        _atomic_yaml(evaluation_copy, out_dir / 'best_ctre_config.yaml')
        print('\nEVALUATION-ONLY: skipping all tuning stages', flush=True)
        print(f'  source best config: {source_path}', flush=True)
        print(f'  selected budget: {selected_budget}', flush=True)
        print(f'  best params: {best}', flush=True)
        if args.skip_final:
            if args.full_experiment:
                raise ValueError('--full-experiment cannot be combined with --skip-final')
            print(f'\nAll evaluation outputs: {out_dir.resolve()}')
            return
        summary = final_evaluation(best, selected_budget, context, splits, seeds, device, out_dir)
        print('\nFINAL TUNED CTRE SUMMARY')
        for key, value in summary.items():
            print(f'  {key}: {value}')
        if args.full_experiment:
            if args.run_ablations:
                tuned_ablation_evaluation(best, selected_budget, context, splits, seeds, device, out_dir)
            if not args.skip_baselines:
                run_shared_baselines(args, out_dir)
        print(f'\nAll evaluation outputs: {out_dir.resolve()}')
        return
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    db_path = (out_dir / 'optuna_stage1.sqlite3').resolve()
    storage = f'sqlite:///{db_path.as_posix()}'
    direction = 'maximize' if task == 'classification' else 'minimize'
    study = optuna.create_study(study_name=f'ctre_{args.config}_{args.dataset}_stage1', direction=direction, sampler=optuna.samplers.TPESampler(seed=0), storage=storage, load_if_exists=True)
    completed = sum((t.state == optuna.trial.TrialState.COMPLETE for t in study.trials))
    remaining = max(0, args.n_trials - completed)

    def objective(trial):
        candidate = suggest_params(trial, args.dataset, task, X.shape[1])
        trial.set_user_attr('expanded_params', candidate)
        print(f'\n[stage1 trial {trial.number + 1}/{args.n_trials}] params={candidate}', flush=True)
        row = evaluate_candidate(candidate, low_budget, context, tuning_indices, device)
        trial.set_user_attr('elapsed_s', row['elapsed_s'])
        if row['error']:
            trial.set_user_attr('error', row['error'])
            raise optuna.TrialPruned(row['error'])
        print(f"[stage1 trial {trial.number + 1}/{args.n_trials}] {_metric_name(task)}={row['metric']:.6f}  elapsed={row['elapsed_s']:.1f}s", flush=True)
        return row['metric']
    if remaining:
        study.optimize(objective, n_trials=remaining, timeout=args.tune_timeout or None, gc_after_trial=True)
    study.trials_dataframe().to_csv(out_dir / 'stage1_optuna_trials.csv', index=False)
    candidates2 = _unique_top_from_study(study, task, min(args.stage2_top, args.n_trials))
    if not candidates2:
        raise RuntimeError('No successful stage-1 CTRE configuration')
    records2 = run_stage_candidates('stage2_refine', candidates2, mid_budget, context, tuning_indices, device, out_dir)
    top2 = _sort_records(task, records2)[:args.stage3_top]
    if not top2:
        raise RuntimeError('No successful stage-2 CTRE configuration')
    candidates3 = [r['params'] for r in top2]
    records3 = run_stage_candidates('stage3_full', candidates3, full_budget, context, tuning_indices, device, out_dir)
    ranked3 = _sort_records(task, records3)
    if not ranked3:
        raise RuntimeError('No successful full-fidelity CTRE configuration')
    all_stage_records = []
    for trial in study.trials:
        if trial.value is None or not math.isfinite(float(trial.value)) or 'expanded_params' not in trial.user_attrs or (trial.state.name != 'COMPLETE'):
            continue
        all_stage_records.append({'stage': 'stage1_screen', 'metric': float(trial.value), 'params': dict(trial.user_attrs['expanded_params']), 'budget': low_budget, 'error': ''})
    for stage_name, stage_records, stage_budget in (('stage2_refine', records2, mid_budget), ('stage3_full', records3, full_budget)):
        for record in _sort_records(task, stage_records):
            all_stage_records.append({'stage': stage_name, 'metric': float(record['metric']), 'params': dict(record['params']), 'budget': stage_budget, 'error': ''})
    ranked_all = _sort_records(task, all_stage_records)
    if not ranked_all:
        raise RuntimeError('No successful CTRE configuration in any tuning stage')
    best_record = ranked_all[0]
    selected_budget = best_record['budget']
    selection_stage = str(best_record['stage'])
    best = dict(best_record['params'])
    comparison_rows = [{'stage': record['stage'], 'metric': record['metric'], 'config_id': config_id(record['params']), 'n_members': record['budget'].n_members, 'pretrain_epochs': record['budget'].pretrain_epochs, 'ensemble_base_epochs': record['budget'].base_epochs, 'params': json.dumps(record['params'], sort_keys=True), 'selected': record is best_record} for record in ranked_all]
    _save_csv(comparison_rows, out_dir / 'all_stage_candidates.csv')
    save_best_yaml(out_dir / 'best_ctre_config.yaml', args.config, args.dataset, task, best_record, effective, selected_budget, split_sizes, selection_stage)
    print(f"\nBEST CTRE ACROSS ALL STAGES: {_metric_name(task)}={best_record['metric']:.6f}  stage={selection_stage}  budget={selected_budget}")
    print(f'BEST PARAMS: {best}')
    print(f"Saved: {out_dir / 'best_ctre_config.yaml'}")
    if args.full_experiment and args.skip_final:
        raise ValueError('--full-experiment cannot be combined with --skip-final')
    if not args.skip_final:
        summary = final_evaluation(best, selected_budget, context, splits, seeds, device, out_dir)
        print('\nFINAL TUNED CTRE SUMMARY')
        for key, value in summary.items():
            print(f'  {key}: {value}')
    if args.full_experiment:
        if args.run_ablations:
            tuned_ablation_evaluation(best, selected_budget, context, splits, seeds, device, out_dir)
        if not args.skip_baselines:
            run_shared_baselines(args, out_dir)
    print(f'\nAll tuning outputs: {out_dir.resolve()}')
if __name__ == '__main__':
    main()
