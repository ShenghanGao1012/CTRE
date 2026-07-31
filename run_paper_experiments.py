from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path
EXPERIMENTS = {'ct_slice_localization': ('regression_large_real', 5, False), 'blogfeedback': ('regression_large_real', 5, False), 'ames_housing': ('regression_large_real', 5, True), 'california_housing': ('regression_large_real', 10, False), 'superconductivity': ('regression_large_real', 3, True), 'isolet': ('classification_high_dim', 10, False), 'har_smartphone': ('classification_high_dim', 5, True), 'internet_advertisements': ('classification_high_dim', 3, False), 'kddcup09_churn': ('classification_high_dim', 3, False), 'aps_failure': ('classification_high_dim', 5, False), 'gas_sensor_drift': ('classification_high_dim', 5, False)}

def execute(command):
    print(' '.join((str(value) for value in command)), flush=True)
    subprocess.run(command, check=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=list(EXPERIMENTS))
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--n-trials', type=int, default=20)
    parser.add_argument('--stage2-top', type=int, default=5)
    parser.add_argument('--stage3-top', type=int, default=2)
    parser.add_argument('--baseline-max-tune-seconds', type=float, default=300)
    parser.add_argument('--results-dir', default='results')
    parser.add_argument('--skip-download', action='store_true')
    parser.add_argument('--skip-baselines', action='store_true')
    parser.add_argument('--skip-ablations', action='store_true')
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--list', action='store_true')
    args = parser.parse_args()
    if args.list:
        for name, (schema, folds, ablation) in EXPERIMENTS.items():
            print(f'{name}: config={schema} folds={folds} ablation={ablation}')
        return
    datasets = [args.dataset] if args.dataset else list(EXPERIMENTS)
    root = Path(args.results_dir)
    if args.quick:
        root = root / 'smoke'
    for dataset in datasets:
        schema, folds, ablation = EXPERIMENTS[dataset]
        if not args.skip_download:
            execute([sys.executable, '-u', 'download_paper_datasets.py', '--dataset', dataset])
        command = [sys.executable, '-u', 'tune_ctre.py', '--config', schema, '--dataset', dataset, '--device', args.device, '--n-trials', str(args.n_trials), '--stage2-top', str(args.stage2_top), '--stage3-top', str(args.stage3_top), '--n-folds', str(folds), '--full-experiment', '--baseline-max-tune-seconds', str(args.baseline_max_tune_seconds), '--output-dir', str(root / dataset)]
        if ablation and (not args.skip_ablations):
            command.append('--run-ablations')
        if args.skip_baselines:
            command.append('--skip-baselines')
        if args.quick:
            command.append('--quick')
        execute(command)
if __name__ == '__main__':
    main()
