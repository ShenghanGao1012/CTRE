from __future__ import annotations
import argparse
from pathlib import Path
import yaml
from run_baselines import load_high_dim, load_regression_large
EXPERIMENTS = {'ct_slice_localization': 'regression_large_real', 'blogfeedback': 'regression_large_real', 'ames_housing': 'regression_large_real', 'california_housing': 'regression_large_real', 'superconductivity': 'regression_large_real', 'isolet': 'classification_high_dim', 'har_smartphone': 'classification_high_dim', 'internet_advertisements': 'classification_high_dim', 'kddcup09_churn': 'classification_high_dim', 'aps_failure': 'classification_high_dim', 'gas_sensor_drift': 'classification_high_dim'}

def load(dataset):
    schema = EXPERIMENTS[dataset]
    path = Path('configs') / f'{schema}.yaml'
    config = yaml.safe_load(path.read_text(encoding='utf-8'))
    dataset_config = config['datasets'][dataset]
    if schema == 'classification_high_dim':
        return load_high_dim(dataset, dataset_config)
    return load_regression_large(dataset, dataset_config)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=list(EXPERIMENTS))
    parser.add_argument('--list', action='store_true')
    args = parser.parse_args()
    if args.list:
        print('\n'.join(EXPERIMENTS))
        return
    datasets = [args.dataset] if args.dataset else list(EXPERIMENTS)
    failures = []
    for dataset in datasets:
        try:
            X, y, task, _, _ = load(dataset)
            print(f'{dataset}: task={task} n={len(y)} d={X.shape[1]}')
        except Exception as error:
            failures.append((dataset, str(error)))
            print(f'{dataset}: failed: {error}')
    if failures:
        raise SystemExit(1)
if __name__ == '__main__':
    main()
