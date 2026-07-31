from __future__ import annotations
import argparse
import csv
import dataclasses
import math
import os
import sys
import time
import traceback
import warnings
from pathlib import Path
from typing import Optional
CPU_THREADS = max(1, min(int(os.environ.get('CTRE_CPU_THREADS', '24')), os.cpu_count() or 1))
for _thread_env in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_thread_env, str(CPU_THREADS))
GPU_ENABLED = os.environ.get('CTRE_USE_GPU', '1').strip().lower() not in {'0', 'false', 'no', 'off'}
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss, mean_absolute_error, mean_squared_error, r2_score
from ctre import CTRE, CTREConfig
from train import pretrain, make_loader, unpack_batch
from run_baselines import load_sklearn_hparam, load_high_dim, load_regression_large, fold_pp, fold_pp_mixed, is_timeseries, TorchMLP, _clf_splits, _reg_splits, save_or_validate_splits, FINAL_SEEDS as SEEDS_10
torch.set_num_threads(CPU_THREADS)
try:
    torch.set_num_interop_threads(min(4, CPU_THREADS))
except RuntimeError:
    pass
warnings.filterwarnings('ignore')
N_FOLDS = 5
SCHEMA_FILES = {'sklearn_hparam': 'configs/sklearn_hparam.yaml', 'classification_high_dim': 'configs/classification_high_dim.yaml', 'regression_large_real': 'configs/regression_large_real.yaml'}

def build_cfg(defaults: dict, overrides: dict, n_num: int, cat_cards: list[int], n_classes: int, task: str, grouping_eta_override: float=None) -> CTREConfig:
    p = {**defaults, **overrides}
    eta = grouping_eta_override if grouping_eta_override is not None else p.get('grouping_eta', 0.3)
    return CTREConfig(num_numerical=n_num, cat_cardinalities=cat_cards, token_dim=p.get('token_dim', 32), n_heads=p.get('n_heads', 4), n_layers=p.get('n_layers', 2), ffn_factor=p.get('ffn_factor', 2.0), dropout=p.get('dropout', 0.1), attn_dropout=p.get('attn_dropout', 0.0), task=task, n_classes=n_classes, use_class_balanced_loss=p.get('use_class_balanced_loss', False), mask_ratio=p.get('mask_ratio', 0.3), lambda_con=p.get('lambda_con', 0.5), n_members=p.get('n_members', 8), group_size=p.get('group_size', 3), pca_variance_threshold=p.get('pca_variance_threshold', 1.0), pca_min_components=p.get('pca_min_components', 1), grouping_eta=eta, grouping_tau=p.get('grouping_tau', 1.0), lambda_reuse=p.get('lambda_reuse', 0.5), use_val_weights=p.get('use_val_weights', True), ensemble_temperature=p.get('ensemble_temperature', 1.0), use_group_reencoding=p.get('use_group_reencoding', False))

@torch.no_grad()
def get_per_member_preds(model: CTRE, xn_t, xc_t, device, batch_size=256):
    n = xn_t.shape[0] if xn_t is not None else xc_t.shape[0]
    has_num = xn_t is not None
    has_cat = xc_t is not None
    y_dummy = torch.zeros(n, dtype=torch.long)
    loader = make_loader(xn_t, xc_t, y_dummy, batch_size, shuffle=False)
    chunks = []
    for batch in loader:
        xn, xc, _ = unpack_batch(batch, has_num, has_cat)
        xn = xn.to(device) if xn is not None else None
        xc = xc.to(device) if xc is not None else None
        chunks.append(model.predict_per_member(xn, xc).cpu())
    return torch.cat(chunks, dim=1)

def _pairwise_clf_diversity(hard_BN: np.ndarray, y_true: np.ndarray):
    B = hard_BN.shape[0]
    dis_v, df_v, q_v = ([], [], [])
    for i in range(B):
        for j in range(i + 1, B):
            pi, pj = (hard_BN[i], hard_BN[j])
            dis = float((pi != pj).mean())
            both_w = (pi != y_true) & (pj != y_true)
            df = float(both_w.mean())
            N11 = int(((pi == y_true) & (pj == y_true)).sum())
            N00 = int(((pi != y_true) & (pj != y_true)).sum())
            N10 = int(((pi == y_true) & (pj != y_true)).sum())
            N01 = int(((pi != y_true) & (pj == y_true)).sum())
            denom = N11 * N00 + N10 * N01
            q = float((N11 * N00 - N10 * N01) / denom) if denom > 0 else 0.0
            dis_v.append(dis)
            df_v.append(df)
            q_v.append(q)
    return (float(np.mean(dis_v)), float(np.mean(df_v)), float(np.mean(q_v)))

def _reg_diversity(preds_BN: np.ndarray, y_true: np.ndarray):
    B = preds_BN.shape[0]
    mean_pred = preds_BN.mean(axis=0)
    pred_div = float(preds_BN.var(axis=0).mean())
    residuals = preds_BN - y_true[None, :]
    corr_mat = np.corrcoef(residuals)
    mask = ~np.eye(B, dtype=bool)
    resid_corr = float(corr_mat[mask].mean())
    ambiguity = float(((preds_BN - mean_pred[None, :]) ** 2).mean())
    return (pred_div, resid_corr, ambiguity)

@torch.no_grad()
def ctre_predict(model: CTRE, xn_t, xc_t, device, batch_size=256):
    n = xn_t.shape[0] if xn_t is not None else xc_t.shape[0]
    has_num = xn_t is not None
    has_cat = xc_t is not None
    y_dummy = torch.zeros(n, dtype=torch.long)
    loader = make_loader(xn_t, xc_t, y_dummy, batch_size, shuffle=False)
    outs = []
    for batch in loader:
        xn, xc, _ = unpack_batch(batch, has_num, has_cat)
        xn = xn.to(device) if xn is not None else None
        xc = xc.to(device) if xc is not None else None
        out = model(xn, xc)
        outs.append(out.cpu())
    return torch.cat(outs, dim=0)

def run_ctre_fold(X_raw: np.ndarray, y: np.ndarray, tr: np.ndarray, val: np.ndarray, te: np.ndarray, pp_cfg: dict, task: str, n_classes: int, cfg: CTREConfig, params: dict, device: torch.device, seed: int, collect_members: bool=True) -> dict:
    torch.manual_seed(seed)
    t0 = time.time()
    Xn_tr, Xc_tr, ytr, Xn_val, Xc_val, yval, Xn_te, Xc_te, yte, target_stats, cat_cards = fold_pp_mixed(X_raw, y, tr, val, te, pp_cfg, task)
    n_num = 0 if Xn_tr is None else Xn_tr.shape[1]
    cfg = dataclasses.replace(cfg, num_numerical=n_num, cat_cardinalities=cat_cards)

    def _tensor(X, dtype):
        return None if X is None else torch.tensor(X, dtype=dtype)
    xn_tr = _tensor(Xn_tr, torch.float32)
    xc_tr = _tensor(Xc_tr, torch.long)
    xn_val = _tensor(Xn_val, torch.float32)
    xc_val = _tensor(Xc_val, torch.long)
    xn_te = _tensor(Xn_te, torch.float32)
    xc_te = _tensor(Xc_te, torch.long)
    y_tr = torch.tensor(ytr)
    y_val = torch.tensor(yval)
    bs = params.get('batch_size', 64)
    enc_bs = params.get('encode_batch_size', 256)
    model = CTRE(cfg).to(device)
    print(f'    [CTRE] initialize tokenizer/encoder (numerical={n_num}, categorical={len(cat_cards)})', flush=True)
    model.fit(xn_tr.to(device) if xn_tr is not None else None)
    print('    [CTRE] self-supervised pretraining', flush=True)
    pretrain(model, xn_tr.to(device) if xn_tr is not None else None, xc_tr.to(device) if xc_tr is not None else None, epochs=params['pretrain_epochs'], lr=params['lr_pretrain'], batch_size=bs, device=device, verbose=True)
    print('    [CTRE] build contextual rotation ensemble', flush=True)
    model.build_ensemble(xn_tr.to(device) if xn_tr is not None else None, xc_tr.to(device) if xc_tr is not None else None, y_tr.to(device), val_x_num=xn_val.to(device) if xn_val is not None else None, val_x_cat=xc_val.to(device) if xc_val is not None else None, val_y=y_val.to(device), encode_batch_size=enc_bs, base_learner_hidden=params.get('base_learner_hidden', 128), base_learner_epochs=params['ensemble_base_epochs'], base_learner_lr=params['lr_base'], base_learner_batch=params.get('base_learner_batch', 0), verbose=True)
    xn_te_dev = xn_te.to(device) if xn_te is not None else None
    xc_te_dev = xc_te.to(device) if xc_te is not None else None
    print('    [CTRE] inference and metrics', flush=True)
    out_ens = ctre_predict(model, xn_te_dev, xc_te_dev, device, bs)
    if task == 'classification':
        probs_ens = out_ens.float().numpy()
        preds_ens = probs_ens.argmax(1)
        yte_int = yte.astype(int)
        labels = list(range(n_classes))
        ens_metrics = {'accuracy': float(accuracy_score(yte_int, preds_ens)), 'balanced_accuracy': float(balanced_accuracy_score(yte_int, preds_ens)), 'macro_f1': float(f1_score(yte_int, preds_ens, average='macro', labels=labels, zero_division=0))}
    else:
        preds_ens_np = out_ens.numpy()
        mse = float(mean_squared_error(yte, preds_ens_np))
        norm_rmse = math.sqrt(mse)
        norm_mae = float(mean_absolute_error(yte, preds_ens_np))
        target_scale = float(target_stats['std'])
        target_mean = float(target_stats['mean'])
        ens_metrics = {'rmse': norm_rmse * target_scale, 'mae': norm_mae * target_scale, 'normalized_rmse': norm_rmse, 'normalized_mae': norm_mae, 'r2': float(r2_score(yte, preds_ens_np))}
        if pp_cfg.get('report_rounded_prediction_rmse', False):
            preds_orig = preds_ens_np * target_scale + target_mean
            yte_orig = yte * target_scale + target_mean
            rounded_preds = np.maximum(0.0, np.rint(preds_orig))
            ens_metrics['rmse_rounded'] = float(math.sqrt(mean_squared_error(yte_orig, rounded_preds)))
        probs_ens = None
        preds_ens = preds_ens_np
    member_metrics = {}
    if collect_members and cfg.n_members > 1:
        pm = get_per_member_preds(model, xn_te_dev, xc_te_dev, device, bs)
        if task == 'classification':
            probs_BN = pm.numpy()
            hard_BN = probs_BN.argmax(axis=-1)
            member_acc = np.array([accuracy_score(yte.astype(int), hard_BN[b]) for b in range(cfg.n_members)])
            member_metrics['member_accs_raw'] = member_acc.tolist()
            member_metrics['mean_member_acc'] = float(member_acc.mean())
            member_metrics['std_member_acc'] = float(member_acc.std())
            member_metrics['best_member_acc'] = float(member_acc.max())
            member_metrics['ens_acc'] = ens_metrics['accuracy']
            member_metrics['gain_acc'] = ens_metrics['accuracy'] - float(member_acc.mean())
            dis, df, q = _pairwise_clf_diversity(hard_BN, yte.astype(int))
            member_metrics.update({'disagreement': dis, 'double_fault': df, 'q_statistic': q})
            member_metrics['probs_BN'] = probs_BN
            member_metrics['hard_BN'] = hard_BN
        else:
            preds_BN = pm.numpy()
            target_scale = float(target_stats['std'])
            target_mean = float(target_stats['mean'])
            preds_BN_orig = preds_BN * target_scale + target_mean
            yte_orig = yte * target_scale + target_mean
            rmse_per = np.array([math.sqrt(mean_squared_error(yte_orig, preds_BN_orig[b])) for b in range(cfg.n_members)])
            member_metrics['member_rmses_raw'] = rmse_per.tolist()
            member_metrics['mean_member_rmse'] = float(rmse_per.mean())
            member_metrics['std_member_rmse'] = float(rmse_per.std())
            member_metrics['best_member_rmse'] = float(rmse_per.min())
            member_metrics['ens_rmse'] = ens_metrics['rmse']
            member_metrics['gain_rmse'] = float(rmse_per.mean()) - ens_metrics['rmse']
            pd_, rc, amb = _reg_diversity(preds_BN_orig, yte_orig)
            member_metrics.update({'pred_diversity': pd_, 'residual_correlation': rc, 'ambiguity': amb})
            member_metrics['preds_BN'] = preds_BN_orig
    ens_metrics['time_s'] = time.time() - t0
    return {'ens': ens_metrics, 'members': member_metrics}

def _make_ablation_cfg(base_cfg: CTREConfig, variant: str, n_num: int, cat_cards: list[int]) -> CTREConfig:
    valid = {'raw_rot', 'ctr_single', 'no_group_reencoding', 'full_ctre'}
    if variant not in valid:
        raise ValueError(f'Unknown CTRE ablation variant: {variant}')
    eta = 1.0 if variant == 'raw_rot' else base_cfg.grouping_eta
    n_members = 1 if variant in ('raw_rot', 'ctr_single') else base_cfg.n_members
    group_reencoding = False if variant == 'no_group_reencoding' else base_cfg.use_group_reencoding
    return dataclasses.replace(base_cfg, n_members=n_members, grouping_eta=eta, use_group_reencoding=group_reencoding, num_numerical=n_num, cat_cardinalities=cat_cards)

def run_ablation_fold(variant: str, X_raw: np.ndarray, y: np.ndarray, tr: np.ndarray, val: np.ndarray, te: np.ndarray, pp_cfg: dict, task: str, n_classes: int, base_cfg: CTREConfig, params: dict, device: torch.device, seed: int) -> dict:
    torch.manual_seed(seed)
    if variant == 'mlp':
        Xtr, ytr, Xval, yval, Xte, yte, target_stats = fold_pp(X_raw, y, tr, val, te, pp_cfg, task, return_target_stats=True)
        m = TorchMLP(task, n_classes, hidden=(256, 128), dropout=0.1, lr=0.001, seed=seed, class_weighted=base_cfg.use_class_balanced_loss)
        m.fit(Xtr, ytr, Xval, yval)
        if task == 'classification':
            pred = m.predict(Xte).astype(int)
            yt = yte.astype(int)
            return {'accuracy': float(accuracy_score(yt, pred)), 'balanced_accuracy': float(balanced_accuracy_score(yt, pred)), 'macro_f1': float(f1_score(yt, pred, average='macro', labels=list(range(n_classes)), zero_division=0))}
        else:
            pred = m.predict(Xte)
            mse = float(mean_squared_error(yte, pred))
            return {'rmse': math.sqrt(mse) * float(target_stats['std']), 'normalized_rmse': math.sqrt(mse)}
    Xn_tr, Xc_tr, ytr, Xn_val, Xc_val, yval, Xn_te, Xc_te, yte, target_stats, cat_cards = fold_pp_mixed(X_raw, y, tr, val, te, pp_cfg, task)
    n_num = 0 if Xn_tr is None else Xn_tr.shape[1]
    cfg = _make_ablation_cfg(base_cfg, variant, n_num, cat_cards)

    def _tensor(X, dtype):
        return None if X is None else torch.tensor(X, dtype=dtype)
    xn_tr = _tensor(Xn_tr, torch.float32)
    xc_tr = _tensor(Xc_tr, torch.long)
    xn_val = _tensor(Xn_val, torch.float32)
    xc_val = _tensor(Xc_val, torch.long)
    xn_te = _tensor(Xn_te, torch.float32)
    xc_te = _tensor(Xc_te, torch.long)
    y_tr = torch.tensor(ytr)
    y_val = torch.tensor(yval)
    bs = params.get('batch_size', 64)
    enc_bs = params.get('encode_batch_size', 256)
    model = CTRE(cfg).to(device)
    print(f'    [{variant}] initialize tokenizer/encoder (numerical={n_num}, categorical={len(cat_cards)})', flush=True)
    model.fit(xn_tr.to(device) if xn_tr is not None else None)
    print(f'    [{variant}] self-supervised pretraining', flush=True)
    pretrain(model, xn_tr.to(device) if xn_tr is not None else None, xc_tr.to(device) if xc_tr is not None else None, epochs=params['pretrain_epochs'], lr=params['lr_pretrain'], batch_size=bs, device=device, verbose=True)
    print(f'    [{variant}] build ensemble', flush=True)
    model.build_ensemble(xn_tr.to(device) if xn_tr is not None else None, xc_tr.to(device) if xc_tr is not None else None, y_tr.to(device), val_x_num=xn_val.to(device) if xn_val is not None else None, val_x_cat=xc_val.to(device) if xc_val is not None else None, val_y=y_val.to(device), encode_batch_size=enc_bs, base_learner_hidden=params.get('base_learner_hidden', 128), base_learner_epochs=params['ensemble_base_epochs'], base_learner_lr=params['lr_base'], base_learner_batch=params.get('base_learner_batch', 0), verbose=True)
    print(f'    [{variant}] inference', flush=True)
    out = ctre_predict(model, xn_te.to(device) if xn_te is not None else None, xc_te.to(device) if xc_te is not None else None, device, bs)
    if task == 'classification':
        probs = out.float().numpy()
        preds = probs.argmax(1)
        yt = yte.astype(int)
        return {'accuracy': float(accuracy_score(yt, preds)), 'balanced_accuracy': float(balanced_accuracy_score(yt, preds)), 'macro_f1': float(f1_score(yt, preds, average='macro', labels=list(range(n_classes)), zero_division=0))}
    else:
        preds = out.numpy()
        mse = float(mean_squared_error(yte, preds))
        return {'rmse': math.sqrt(mse) * float(target_stats['std']), 'normalized_rmse': math.sqrt(mse)}

def run_dataset(name: str, ds_cfg: dict, schema: str, model_defaults: dict, eval_cfg: dict, device: torch.device, n_folds: int, run_ablation: bool, output_dir: Optional[Path]=None) -> dict:
    print(f"\n{'=' * 65}")
    print(f'  [{schema}] {name}')
    print(f"{'=' * 65}")
    if schema == 'sklearn_hparam':
        X, y, task, pp_cfg, split_cfg = load_sklearn_hparam(name, ds_cfg)
    elif schema == 'classification_high_dim':
        X, y, task, pp_cfg, split_cfg = load_high_dim(name, ds_cfg)
    else:
        X, y, task, pp_cfg, split_cfg = load_regression_large(name, ds_cfg)
    n_classes = int(y.max()) + 1 if task == 'classification' else 1
    ts = is_timeseries(split_cfg)
    d = X.shape[1]
    print(f'  n={len(X)}  d={d}  task={task}' + (f'  n_classes={n_classes}' if task == 'classification' else '') + ('  [timeseries]' if ts else ''))
    print(f'  Runtime: device={device}  CPU threads={CPU_THREADS}', flush=True)
    overrides = ds_cfg.get('overrides', {})
    recommended = ds_cfg.get('recommended', {})
    FALLBACKS = {'pretrain_epochs': 60, 'ensemble_base_epochs': 50, 'lr_pretrain': 0.001, 'lr_base': 0.001, 'batch_size': 64, 'encode_batch_size': 256}
    params = {**FALLBACKS, **model_defaults, **recommended, **overrides}
    seeds = list(SEEDS_10[:n_folds])
    if task == 'classification':
        splits = _clf_splits(y, split_cfg, seeds)
    else:
        splits = _reg_splits(X, y, split_cfg, seeds, pp_cfg)
        if ts:
            splits = [splits[0]] * n_folds
    if len(splits) < n_folds:
        raise ValueError(f'Only {len(splits)} splits available for {n_folds} folds')
    splits = splits[:n_folds]
    if output_dir is not None:
        save_or_validate_splits(splits, output_dir / f'splits_{schema}_{name}.npz', len(y))
    effective_overrides = {**recommended, **overrides}
    base_cfg = build_cfg(model_defaults, effective_overrides, d, [], n_classes, task)
    fold_results, member_folds, div_folds = ([], [], [])
    npz_probs_all, npz_preds_all = ([], [])
    for fold_i, (tr, val, te) in enumerate(splits):
        seed = seeds[fold_i]
        print(f'\n  fold {fold_i + 1:>2}/{n_folds}  tr={len(tr)}  val={len(val)}  te={len(te)}', end='  ', flush=True)
        try:
            res = run_ctre_fold(X, y, tr, val, te, pp_cfg, task, n_classes, base_cfg, params, device, seed, collect_members=True)
            ens = res['ens']
            mem = res['members']
            print('  '.join((f'{k}={v:.4f}' for k, v in ens.items() if isinstance(v, float) and k != 'time_s')) + f"  ({ens['time_s']:.0f}s)")
            fold_results.append(ens)
            if mem:
                probs_raw = mem.pop('probs_BN', None)
                preds_raw = mem.pop('preds_BN', None)
                hard_raw = mem.pop('hard_BN', None)
                member_folds.append({k: v for k, v in mem.items() if not isinstance(v, (list, np.ndarray))})
                div_row = {k: mem[k] for k in ('disagreement', 'double_fault', 'q_statistic', 'pred_diversity', 'residual_correlation', 'ambiguity') if k in mem}
                div_folds.append(div_row)
                if probs_raw is not None:
                    npz_probs_all.append(probs_raw)
                if preds_raw is not None:
                    npz_preds_all.append(preds_raw)
                if hard_raw is not None:
                    npz_preds_all.append(hard_raw.astype(float))
        except Exception as e:
            print(f'FAILED: {e}')
            traceback.print_exc()
    ablation_results: dict[str, list] = {}
    if run_ablation:
        ablation_variants = ['mlp', 'raw_rot', 'ctr_single', 'no_group_reencoding', 'full_ctre']
        for variant in ablation_variants:
            vrows = []
            print(f'\n  ablation [{variant}]', end='  ', flush=True)
            for fold_i, (tr, val, te) in enumerate(splits):
                seed = seeds[fold_i]
                try:
                    r = run_ablation_fold(variant, X, y, tr, val, te, pp_cfg, task, n_classes, base_cfg, params, device, seed)
                    vrows.append(r)
                    key = 'accuracy' if task == 'classification' else 'rmse'
                    print(f'{r[key]:.4f}', end=' ', flush=True)
                except Exception as e:
                    print(f'ERR({e})', end=' ', flush=True)
            print()
            ablation_results[variant] = vrows

    def _mean_std(rows, keys):
        out = {}
        for k in keys:
            vs = [r[k] for r in rows if k in r and isinstance(r[k], float)]
            if vs:
                out[f'{k}_mean'] = float(np.mean(vs))
                out[f'{k}_std'] = float(np.std(vs))
        return out
    ens_keys = ['accuracy', 'balanced_accuracy', 'macro_f1'] if task == 'classification' else ['rmse', 'mae', 'normalized_rmse', 'normalized_mae', 'r2']
    ens_summary = _mean_std(fold_results, ens_keys)
    mem_keys = ['mean_member_acc', 'std_member_acc', 'best_member_acc', 'ens_acc', 'gain_acc'] if task == 'classification' else ['mean_member_rmse', 'std_member_rmse', 'best_member_rmse', 'ens_rmse', 'gain_rmse']
    mem_summary = _mean_std(member_folds, mem_keys)
    div_keys = ['disagreement', 'double_fault', 'q_statistic'] if task == 'classification' else ['pred_diversity', 'residual_correlation', 'ambiguity']
    div_summary = _mean_std(div_folds, div_keys)
    abl_summary: dict = {}
    for variant, rows in ablation_results.items():
        key = 'accuracy' if task == 'classification' else 'rmse'
        vs = [r[key] for r in rows if key in r]
        if vs:
            abl_summary[f'{variant}_{key}_mean'] = float(np.mean(vs))
            abl_summary[f'{variant}_{key}_std'] = float(np.std(vs))
    print(f'\n  Summary ({n_folds} folds):')
    for k, v in ens_summary.items():
        print(f'    {k:<30s} = {v:.4f}')
    if mem_summary:
        print('  Member stats:')
        for k, v in mem_summary.items():
            print(f'    {k:<30s} = {v:.4f}')
    if div_summary:
        print('  Diversity:')
        for k, v in div_summary.items():
            print(f'    {k:<30s} = {v:.4f}')
    return {'name': name, 'schema': schema, 'task': task, 'ens_folds': fold_results, 'ens_summary': ens_summary, 'mem_folds': member_folds, 'mem_summary': mem_summary, 'div_folds': div_folds, 'div_summary': div_summary, 'abl_summary': abl_summary, 'npz_probs': npz_probs_all, 'npz_preds': npz_preds_all}

def _save_csv(rows: list[dict], path: Path):
    if not rows:
        return
    keys = sorted({k for r in rows for k in r})
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    print(f'  Saved: {path}')

def save_all_results(all_ds_results: list[dict], schema: str, out: Path=None):
    if out is None:
        out = Path('results')
    out.mkdir(parents=True, exist_ok=True)
    t1_rows = []
    for dr in all_ds_results:
        row = {'dataset': dr['name'], 'task': dr['task']}
        row.update(dr['ens_summary'])
        t1_rows.append(row)
    _save_csv(t1_rows, out / f'ctre_{schema}.csv')
    t2_rows = []
    for dr in all_ds_results:
        if dr['mem_summary']:
            row = {'dataset': dr['name'], 'task': dr['task']}
            row.update(dr['mem_summary'])
            t2_rows.append(row)
    _save_csv(t2_rows, out / f'ctre_members_{schema}.csv')
    t3_rows = []
    for dr in all_ds_results:
        if dr['div_summary']:
            row = {'dataset': dr['name'], 'task': dr['task']}
            row.update(dr['div_summary'])
            mem = dr['mem_summary']
            if 'gain_acc_mean' in mem:
                row['ens_gain'] = mem['gain_acc_mean']
            if 'gain_rmse_mean' in mem:
                row['ens_gain'] = mem['gain_rmse_mean']
            t3_rows.append(row)
    _save_csv(t3_rows, out / f'ctre_diversity_{schema}.csv')
    abl_rows = []
    for dr in all_ds_results:
        if dr['abl_summary']:
            row = {'dataset': dr['name'], 'task': dr['task']}
            row.update(dr['abl_summary'])
            abl_rows.append(row)
    if abl_rows:
        _save_csv(abl_rows, out / f'ctre_ablation_{schema}.csv')
    raw_rows = []
    for dr in all_ds_results:
        for fold_i, ens_r in enumerate(dr['ens_folds']):
            row = {'dataset': dr['name'], 'schema': schema, 'task': dr['task'], 'fold': fold_i}
            row.update({k: v for k, v in ens_r.items() if isinstance(v, float)})
            raw_rows.append(row)
    _save_csv(raw_rows, out / f'ctre_raw_folds_{schema}.csv')
    for dr in all_ds_results:
        if dr['npz_probs'] or dr['npz_preds']:
            npz_path = out / f"ctre_per_member_raw_{schema}_{dr['name']}.npz"
            npz_data = {}
            if dr['npz_probs']:
                npz_data['probs_folds'] = np.stack(dr['npz_probs'])
            if dr['npz_preds']:
                npz_data['preds_folds'] = np.stack(dr['npz_preds'])
            np.savez_compressed(npz_path, **npz_data)
            print(f'  Saved: {npz_path}')

def main():
    parser = argparse.ArgumentParser(description='Run CTRE on all benchmark datasets (5-fold CV)', formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', choices=list(SCHEMA_FILES), default=None, help='Limit to one config (default: all three)')
    parser.add_argument('--dataset', type=str, default=None, help='Limit to one dataset name')
    parser.add_argument('--n-folds', type=int, default=N_FOLDS, help=f'Number of CV folds (default {N_FOLDS})')
    parser.add_argument('--ablation', action='store_true', help='Also run ablation variants')
    parser.add_argument('--device', type=str, default=None, help='torch device (default: cuda if available)')
    parser.add_argument('--output-dir', type=str, default=None, help='Directory to write results (default: results/)')
    args = parser.parse_args()
    dev_str = args.device or ('cuda' if GPU_ENABLED and torch.cuda.is_available() else 'cpu')
    device = torch.device(dev_str)
    print(f'Device: {device}')
    out_dir = Path(args.output_dir) if args.output_dir else Path('results')
    out_dir.mkdir(parents=True, exist_ok=True)
    configs = [args.config] if args.config else list(SCHEMA_FILES.keys())
    for schema in configs:
        cfg_path = Path(SCHEMA_FILES[schema])
        if not cfg_path.exists():
            print(f'Config not found: {cfg_path}')
            continue
        with open(cfg_path) as fh:
            yaml_cfg = yaml.safe_load(fh)
        model_defaults = yaml_cfg.get('model_defaults', {})
        eval_cfg = yaml_cfg.get('evaluation', {})
        if schema == 'sklearn_hparam':
            datasets_cfg = {k: v for k, v in yaml_cfg.items() if isinstance(v, dict) and 'meta' in v}
        else:
            datasets_cfg = yaml_cfg.get('datasets', {})
        targets = [args.dataset] if args.dataset else list(datasets_cfg.keys())
        print(f"\n{'#' * 65}")
        print(f'  Config: {schema}  |  Datasets: {targets}')
        print(f"{'#' * 65}")
        all_ds: list[dict] = []
        for name in targets:
            if name not in datasets_cfg:
                print(f"Warning: '{name}' not in config.")
                continue
            try:
                dr = run_dataset(name, datasets_cfg[name], schema, model_defaults, eval_cfg, device, args.n_folds, args.ablation, out_dir)
                all_ds.append(dr)
            except Exception as e:
                print(f'\nFATAL on {name}: {e}')
                traceback.print_exc()
        if all_ds:
            save_all_results(all_ds, schema, out_dir)
    print('\nAll done.')
if __name__ == '__main__':
    main()
