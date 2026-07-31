from __future__ import annotations
import argparse
import ast
import copy
import csv
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Callable, Optional
CPU_THREADS = max(1, min(int(os.environ.get('CTRE_CPU_THREADS', '24')), os.cpu_count() or 1))
for _thread_env in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_thread_env, str(CPU_THREADS))
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
torch.set_num_threads(CPU_THREADS)
try:
    torch.set_num_interop_threads(min(4, CPU_THREADS))
except RuntimeError:
    pass
GPU_ENABLED = torch.cuda.is_available() and os.environ.get('CTRE_USE_GPU', '1').strip().lower() not in {'0', 'false', 'no', 'off'}
warnings.filterwarnings('ignore')
RANDOM_TRIALS = 12
OPTUNA_TRIALS = 20
FINAL_SEEDS = [42, 52, 62, 72, 82, 92, 102, 112, 122, 132]
MAX_TUNE_SEC = 300

def _try(module: str):
    try:
        import importlib
        return importlib.import_module(module)
    except ImportError:
        return None

def _sincos(arr, period):
    return (np.sin(2 * math.pi * arr / period), np.cos(2 * math.pi * arr / period))

def make_datetime_features(df, col: str, specs: list[str]) -> np.ndarray:
    import pandas as pd
    dt = pd.to_datetime(df[col], infer_datetime_format=True, errors='coerce')
    cols = []
    for s in specs:
        if 'hour' in s:
            a, b = _sincos(dt.dt.hour.values.astype(float), 24)
        elif 'weekday' in s:
            a, b = _sincos(dt.dt.dayofweek.values.astype(float), 7)
        elif 'month' in s:
            a, b = _sincos((dt.dt.month.values - 1).astype(float), 12)
        elif 'day_of_year' in s:
            a, b = _sincos((dt.dt.dayofyear.values - 1).astype(float), 365)
        elif s == 'year':
            cols.append(dt.dt.year.values.astype(float))
            continue
        else:
            continue
        cols.append(a if s.endswith('sin') else b)
    return np.stack(cols, axis=1) if cols else np.empty((len(df), 0))

def _normalise_col_name(name: str) -> str:
    return ''.join((ch for ch in str(name).lower() if ch.isalnum()))

def _resolve_column(columns, requested: str) -> Optional[str]:
    if requested in columns:
        return requested
    wanted = _normalise_col_name(requested)
    matches = [c for c in columns if _normalise_col_name(c) == wanted]
    if len(matches) == 1:
        return matches[0]
    return None

def _cache_numeric_dataset(name: str, X: np.ndarray, y: np.ndarray) -> None:
    local_dir = Path('data') / name
    local_dir.mkdir(parents=True, exist_ok=True)
    features_path = local_dir / 'features.parquet'
    targets_path = local_dir / 'targets.parquet'
    features_tmp = local_dir / 'features.tmp.parquet'
    targets_tmp = local_dir / 'targets.tmp.parquet'
    pd.DataFrame(X).to_parquet(features_tmp, index=False)
    pd.DataFrame({'target': np.asarray(y).ravel()}).to_parquet(targets_tmp, index=False)
    os.replace(features_tmp, features_path)
    os.replace(targets_tmp, targets_path)

def _load_cached_numeric_dataset(name: str):
    cache_names = [name]
    if name == 'california_housing':
        cache_names.append('california_housing_sklearn')
    for cache_name in cache_names:
        local_dir = Path('data') / cache_name
        features_path = local_dir / 'features.parquet'
        targets_path = local_dir / 'targets.parquet'
        if features_path.exists() and targets_path.exists():
            X = pd.read_parquet(features_path).to_numpy()
            y = pd.read_parquet(targets_path).to_numpy().ravel()
            print(f'  [data] using local cache: {local_dir}')
            return (X, y)
        npz_path = local_dir / 'dataset.npz'
        if npz_path.exists():
            with np.load(npz_path, allow_pickle=False) as cached:
                X = cached['X'].copy()
                y = cached['y'].copy()
            print(f'  [data] using local cache: {npz_path}')
            return (X, y)
    return None

def _load_or_fetch_uci(name: str, dataset_id: int):
    local_dir = Path('data') / name
    features_path = local_dir / 'features.parquet'
    targets_path = local_dir / 'targets.parquet'
    if features_path.exists() and targets_path.exists():
        print(f'  [data] using local cache: {local_dir}')
        return (pd.read_parquet(features_path), pd.read_parquet(targets_path))
    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError:
        raise ImportError('pip install ucimlrepo')
    print(f'  [data] downloading UCI dataset {dataset_id} -> {local_dir}')
    uci = fetch_ucirepo(id=int(dataset_id))
    X_df = uci.data.features.copy()
    y_df = uci.data.targets.copy()
    if isinstance(y_df, pd.Series):
        y_df = y_df.to_frame()
    local_dir.mkdir(parents=True, exist_ok=True)
    features_tmp = local_dir / 'features.tmp.parquet'
    targets_tmp = local_dir / 'targets.tmp.parquet'
    X_df.to_parquet(features_tmp, index=False)
    y_df.to_parquet(targets_tmp, index=False)
    os.replace(features_tmp, features_path)
    os.replace(targets_tmp, targets_path)
    print(f'  [data] cached locally: {local_dir}')
    return (X_df, y_df)

def _load_or_fetch_gas_sensor_drift(name: str, url: str):
    import urllib.request
    import zipfile
    local_dir = Path('data') / name
    features_path = local_dir / 'features.parquet'
    targets_path = local_dir / 'targets.parquet'
    batches_path = local_dir / 'batch_ids.parquet'
    if features_path.exists() and targets_path.exists():
        X_cached = pd.read_parquet(features_path)
        y_cached = pd.read_parquet(targets_path)
        labels = np.asarray(y_cached).ravel()
        numeric = all((pd.api.types.is_numeric_dtype(dtype) for dtype in X_cached.dtypes))
        if X_cached.shape == (13910, 128) and numeric and (len(np.unique(labels)) == 6):
            print(f'  [data] using local cache: {local_dir}')
            return (X_cached, y_cached)
        print('  [data] rebuilding invalid Gas Sensor Drift cache from official batch files')
    local_dir.mkdir(parents=True, exist_ok=True)
    archive_path = local_dir / 'official_source.zip'
    if not archive_path.exists():
        archive_tmp = local_dir / 'official_source.download.tmp'
        print(f'  [data] downloading UCI Gas Sensor Drift -> {local_dir}')
        urllib.request.urlretrieve(url, archive_tmp)
        os.replace(archive_tmp, archive_path)
    rows: list[np.ndarray] = []
    labels: list[int] = []
    batches: list[int] = []
    with zipfile.ZipFile(archive_path) as zf:
        entries = []
        for info in zf.infolist():
            stem = Path(info.filename).stem.lower()
            if stem.startswith('batch') and stem[5:].isdigit():
                entries.append((int(stem[5:]), info))
        entries.sort(key=lambda item: item[0])
        if [batch for batch, _ in entries] != list(range(1, 11)):
            raise ValueError('Gas Sensor Drift archive must contain batch1..batch10')
        for batch, info in entries:
            with zf.open(info) as fh:
                for line_no, raw in enumerate(fh, 1):
                    text = raw.decode('utf-8').strip()
                    if not text:
                        continue
                    tokens = text.split()
                    class_and_concentration = tokens[0].split(';', 1)
                    if len(class_and_concentration) != 2:
                        raise ValueError(f'Malformed label in {info.filename}:{line_no}')
                    label = int(class_and_concentration[0])
                    row = np.empty(128, dtype=np.float32)
                    seen = np.zeros(128, dtype=bool)
                    for token in tokens[1:]:
                        index_text, value_text = token.split(':', 1)
                        index = int(index_text) - 1
                        if index < 0 or index >= 128:
                            raise ValueError(f'Feature index out of range in {info.filename}:{line_no}')
                        row[index] = float(value_text)
                        seen[index] = True
                    if not seen.all():
                        raise ValueError(f'Missing sparse features in {info.filename}:{line_no}')
                    rows.append(row)
                    labels.append(label)
                    batches.append(batch)
    X_df = pd.DataFrame(np.vstack(rows), columns=[f'Feature{i}' for i in range(1, 129)])
    y_df = pd.DataFrame({'class': np.asarray(labels, dtype=np.int16)})
    batch_df = pd.DataFrame({'batch': np.asarray(batches, dtype=np.int8)})
    if X_df.shape != (13910, 128) or sorted(y_df['class'].unique()) != list(range(1, 7)):
        raise ValueError(f"Unexpected Gas Sensor Drift schema: X={X_df.shape}, classes={sorted(y_df['class'].unique())}")
    features_tmp = local_dir / 'features.tmp.parquet'
    targets_tmp = local_dir / 'targets.tmp.parquet'
    batches_tmp = local_dir / 'batch_ids.tmp.parquet'
    X_df.to_parquet(features_tmp, index=False)
    y_df.to_parquet(targets_tmp, index=False)
    batch_df.to_parquet(batches_tmp, index=False)
    os.replace(features_tmp, features_path)
    os.replace(targets_tmp, targets_path)
    os.replace(batches_tmp, batches_path)
    print(f'  [data] cached locally: {local_dir}')
    return (X_df, y_df)

def _load_or_fetch_openml(name: str, dataset_name: str | None=None, version: int | None=None, data_id: int | None=None):
    local_dir = Path('data') / name
    features_path = local_dir / 'features.parquet'
    targets_path = local_dir / 'targets.parquet'
    if features_path.exists() and targets_path.exists():
        print(f'  [data] using local cache: {local_dir}')
        return (pd.read_parquet(features_path), pd.read_parquet(targets_path))
    from sklearn.datasets import fetch_openml
    dataset_label = f'id={data_id}' if data_id is not None else repr(dataset_name)
    print(f'  [data] downloading OpenML dataset {dataset_label} -> {local_dir}')
    kwargs = {'as_frame': True}
    if data_id is not None:
        kwargs['data_id'] = int(data_id)
    else:
        if not dataset_name:
            raise ValueError('OpenML source requires data_id or dataset_name')
        kwargs['name'] = dataset_name
        if version is not None:
            kwargs['version'] = int(version)
    try:
        bunch = fetch_openml(parser='auto', **kwargs)
    except TypeError:
        bunch = fetch_openml(**kwargs)
    X_df = bunch.data.copy()
    y_obj = bunch.target
    y_df = y_obj.to_frame() if isinstance(y_obj, pd.Series) else pd.DataFrame(y_obj)
    local_dir.mkdir(parents=True, exist_ok=True)
    features_tmp = local_dir / 'features.tmp.parquet'
    targets_tmp = local_dir / 'targets.tmp.parquet'
    X_df.to_parquet(features_tmp, index=False)
    y_df.to_parquet(targets_tmp, index=False)
    os.replace(features_tmp, features_path)
    os.replace(targets_tmp, targets_path)
    print(f'  [data] cached locally: {local_dir}')
    return (X_df, y_df)

def _load_or_fetch_openml_parquet(name: str, url: str, target_column: str):
    import io
    import json
    import urllib.request
    local_dir = Path('data') / name
    features_path = local_dir / 'features.parquet'
    targets_path = local_dir / 'targets.parquet'
    metadata_path = local_dir / 'metadata.json'
    if features_path.exists() and targets_path.exists():
        if not metadata_path.exists():
            metadata_path.write_text(json.dumps({'source': 'openml_parquet', 'data_url': url, 'task': 'classification', 'target_column': target_column}, indent=2), encoding='utf-8')
        print(f'  [data] using local cache: {local_dir}')
        return (pd.read_parquet(features_path), pd.read_parquet(targets_path))
    print(f'  [data] downloading OpenML parquet -> {local_dir}', flush=True)
    with urllib.request.urlopen(url, timeout=180) as response:
        frame = pd.read_parquet(io.BytesIO(response.read()))
    if target_column not in frame.columns:
        raise ValueError(f'OpenML parquet is missing target column {target_column!r}')
    y_df = frame[[target_column]].copy()
    X_df = frame.drop(columns=[target_column])
    local_dir.mkdir(parents=True, exist_ok=True)
    X_df.to_parquet(features_path, index=False)
    y_df.to_parquet(targets_path, index=False)
    metadata_path.write_text(json.dumps({'source': 'openml_parquet', 'data_url': url, 'task': 'classification', 'target_column': target_column}, indent=2), encoding='utf-8')
    print(f'  [data] cached locally: {local_dir}', flush=True)
    return (X_df, y_df)

def _load_or_fetch_bluebook(name: str, url: str, sample_size: int=22000, sample_seed: int=20260724):
    import io
    import urllib.request
    import zipfile
    import pandas as pd
    local_dir = Path('data') / name
    features_path = local_dir / 'features.parquet'
    targets_path = local_dir / 'targets.parquet'
    if features_path.exists() and targets_path.exists():
        print(f'  [data] using local cache: {local_dir}')
        return (pd.read_parquet(features_path), pd.read_parquet(targets_path))
    print(f'  [data] downloading Blue Book archive -> {local_dir}', flush=True)
    with urllib.request.urlopen(url, timeout=300) as response:
        archive = response.read()
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        members = [m for m in zf.namelist() if Path(m).name.lower() == 'trainandvalid.csv']
        if len(members) != 1:
            raise ValueError(f'Expected one TrainAndValid.csv in Blue Book archive, got {members}')
        with zf.open(members[0]) as fh:
            frame = pd.read_csv(fh, low_memory=False)
    if 'SalePrice' not in frame.columns:
        raise ValueError('Blue Book target SalePrice is missing')
    if len(frame) < sample_size:
        raise ValueError(f'Blue Book source has {len(frame)} rows; need {sample_size}')
    sampled = frame.sample(n=sample_size, random_state=sample_seed).reset_index(drop=True)
    y_df = sampled[['SalePrice']].copy()
    X_df = sampled.drop(columns=['SalePrice'])
    local_dir.mkdir(parents=True, exist_ok=True)
    features_tmp = local_dir / 'features.tmp.parquet'
    targets_tmp = local_dir / 'targets.tmp.parquet'
    X_df.to_parquet(features_tmp, index=False)
    y_df.to_parquet(targets_tmp, index=False)
    os.replace(features_tmp, features_path)
    os.replace(targets_tmp, targets_path)
    print(f'  [data] cached deterministic sample: {local_dir}  X={X_df.shape} y={y_df.shape}', flush=True)
    return (X_df, y_df)

def _load_or_fetch_caterpillar(name: str, base_url: str, training_pool_size: int=15000, outer_test_size: int=1500, sample_seed: int=20260724):
    import json
    import urllib.request
    import pandas as pd
    local_dir = Path('data') / name
    raw_dir = local_dir / 'raw'
    features_path = local_dir / 'features.parquet'
    targets_path = local_dir / 'targets.parquet'
    metadata_path = local_dir / 'sample_metadata.json'
    if features_path.exists() and targets_path.exists() and metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
        if metadata.get('cache_mode') == 'full_joined_source_v2':
            print(f'  [data] using local cache: {local_dir}')
            return (pd.read_parquet(features_path), pd.read_parquet(targets_path))
    files = ['train_set.csv', 'tube.csv', 'bill_of_materials.csv', 'specs.csv', 'components.csv']
    raw_dir.mkdir(parents=True, exist_ok=True)
    for filename in files:
        destination = raw_dir / filename
        if destination.exists():
            continue
        print(f'  [data] downloading Caterpillar {filename}', flush=True)
        tmp = destination.with_suffix(destination.suffix + '.tmp')
        urllib.request.urlretrieve(f"{base_url.rstrip('/')}/{filename}", tmp)
        os.replace(tmp, destination)
    train = pd.read_csv(raw_dir / 'train_set.csv', low_memory=False)
    tube = pd.read_csv(raw_dir / 'tube.csv', low_memory=False)
    bill = pd.read_csv(raw_dir / 'bill_of_materials.csv', low_memory=False)
    specs = pd.read_csv(raw_dir / 'specs.csv', low_memory=False)
    components = pd.read_csv(raw_dir / 'components.csv', low_memory=False)
    required = {'tube_assembly_id', 'cost'}
    if not required.issubset(train.columns):
        raise ValueError(f'Caterpillar train_set is missing {required - set(train.columns)}')
    frame = train.merge(tube, on='tube_assembly_id', how='left', validate='many_to_one')
    frame = frame.merge(bill, on='tube_assembly_id', how='left', validate='many_to_one')
    frame = frame.merge(specs, on='tube_assembly_id', how='left', validate='many_to_one')
    component_type = components.set_index('component_id')['component_type_id']
    for slot in range(1, 9):
        component_col = f'component_id_{slot}'
        if component_col in frame.columns:
            frame[f'component_type_id_{slot}'] = frame[component_col].map(component_type)
    requested_size = int(training_pool_size) + int(outer_test_size)
    if len(frame) < requested_size:
        raise ValueError(f'Caterpillar source has {len(frame)} rows; need {requested_size}')
    y_df = frame[['cost']].copy()
    X_df = frame.drop(columns=['cost'])
    local_dir.mkdir(parents=True, exist_ok=True)
    features_tmp = local_dir / 'features.tmp.parquet'
    targets_tmp = local_dir / 'targets.tmp.parquet'
    X_df.to_parquet(features_tmp, index=False)
    y_df.to_parquet(targets_tmp, index=False)
    os.replace(features_tmp, features_path)
    os.replace(targets_tmp, targets_path)
    metadata = {'cache_mode': 'full_joined_source_v2', 'sample_seed': int(sample_seed), 'training_pool_size': int(training_pool_size), 'outer_test_size': int(outer_test_size), 'source_base_url': base_url, 'source_rows': len(frame), 'cached_feature_columns_including_group_key': X_df.shape[1]}
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'  [data] cached joined Caterpillar source: {local_dir}  X={X_df.shape} y={y_df.shape}', flush=True)
    return (X_df, y_df)

def _load_or_fetch_har_official(name: str, url: str):
    import io
    import json
    import urllib.request
    import zipfile
    local_dir = Path('data') / name
    features_path = local_dir / 'features.parquet'
    targets_path = local_dir / 'targets.parquet'
    split_meta_path = local_dir / 'official_split.json'
    if features_path.exists() and targets_path.exists() and split_meta_path.exists():
        print(f'  [data] using local cache: {local_dir}')
        meta = json.loads(split_meta_path.read_text(encoding='utf-8'))
        return (pd.read_parquet(features_path), pd.read_parquet(targets_path), meta)
    print(f'  [data] downloading official UCI HAR archive -> {local_dir}')
    with urllib.request.urlopen(url, timeout=180) as response:
        archive = response.read()
    with zipfile.ZipFile(io.BytesIO(archive)) as outer:
        names = outer.namelist()
        inner_names = [n for n in names if n.lower().endswith('uci har dataset.zip')]
        if inner_names:
            inner_bytes = outer.read(inner_names[0])
            dataset_zip = zipfile.ZipFile(io.BytesIO(inner_bytes))
        else:
            dataset_zip = outer
        with dataset_zip as zf:
            members = zf.namelist()

            def unique_suffix(suffix: str) -> str:
                matches = [n for n in members if n.replace('\\', '/').endswith(suffix)]
                if len(matches) != 1:
                    raise ValueError(f'Expected one HAR member ending in {suffix!r}, got {matches}')
                return matches[0]

            def load_txt(suffix: str, dtype):
                with zf.open(unique_suffix(suffix)) as fh:
                    return np.loadtxt(fh, dtype=dtype)
            X_train = load_txt('train/X_train.txt', np.float32)
            y_train = load_txt('train/y_train.txt', np.int64).reshape(-1)
            X_test = load_txt('test/X_test.txt', np.float32)
            y_test = load_txt('test/y_test.txt', np.int64).reshape(-1)
    if X_train.shape != (7352, 561) or X_test.shape != (2947, 561):
        raise ValueError(f'Unexpected HAR shapes: train={X_train.shape}, test={X_test.shape}')
    X_df = pd.DataFrame(np.vstack([X_train, X_test]), columns=[f'f{i:03d}' for i in range(1, 562)])
    y_df = pd.DataFrame({'activity': np.concatenate([y_train, y_test])})
    meta = {'official_train_size': 7352, 'official_test_size': 2947, 'n_samples': 10299, 'n_features': 561}
    local_dir.mkdir(parents=True, exist_ok=True)
    features_tmp = local_dir / 'features.tmp.parquet'
    targets_tmp = local_dir / 'targets.tmp.parquet'
    meta_tmp = local_dir / 'official_split.tmp.json'
    X_df.to_parquet(features_tmp, index=False)
    y_df.to_parquet(targets_tmp, index=False)
    meta_tmp.write_text(json.dumps(meta, indent=2), encoding='utf-8')
    os.replace(features_tmp, features_path)
    os.replace(targets_tmp, targets_path)
    os.replace(meta_tmp, split_meta_path)
    print(f'  [data] cached locally: {local_dir}')
    return (X_df, y_df, meta)

def _load_or_fetch_internet_ads(name: str, url: str):
    import io
    import urllib.request
    import zipfile
    local_dir = Path('data') / name
    features_path = local_dir / 'features.parquet'
    targets_path = local_dir / 'targets.parquet'
    if features_path.exists() and targets_path.exists():
        print(f'  [data] using local cache: {local_dir}')
        return (pd.read_parquet(features_path), pd.read_parquet(targets_path))
    print(f'  [data] downloading official UCI Internet Ads archive -> {local_dir}')
    with urllib.request.urlopen(url, timeout=120) as response:
        archive = response.read()
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        with zf.open('ad.data') as fh:
            frame = pd.read_csv(fh, header=None, na_values=['?', ' ?', '? '], skipinitialspace=True, low_memory=False)
    if frame.shape != (3279, 1559):
        raise ValueError(f'Unexpected Internet Ads shape {frame.shape}; expected (3279, 1559)')
    X_df = frame.iloc[:, :1558].apply(pd.to_numeric, errors='coerce')
    X_df.columns = [f'f{i:04d}' for i in range(1, 1559)]
    y_df = frame.iloc[:, 1558].astype(str).str.strip().rename('class').to_frame()
    local_dir.mkdir(parents=True, exist_ok=True)
    features_tmp = local_dir / 'features.tmp.parquet'
    targets_tmp = local_dir / 'targets.tmp.parquet'
    X_df.to_parquet(features_tmp, index=False)
    y_df.to_parquet(targets_tmp, index=False)
    os.replace(features_tmp, features_path)
    os.replace(targets_tmp, targets_path)
    print(f'  [data] cached locally: {local_dir}')
    return (X_df, y_df)

def _load_or_fetch_aps_official(name: str, url: str):
    import io
    import json
    import urllib.request
    import zipfile
    local_dir = Path('data') / name
    features_path = local_dir / 'features.parquet'
    targets_path = local_dir / 'targets.parquet'
    split_meta_path = local_dir / 'official_split.json'
    metadata_path = local_dir / 'metadata.json'
    if features_path.exists() and targets_path.exists() and split_meta_path.exists():
        if not metadata_path.exists():
            metadata_path.write_text(json.dumps({'source': 'uci_official_archive', 'uci_id': 421, 'task': 'classification', 'official_split': True}, indent=2), encoding='utf-8')
        print(f'  [data] using local cache: {local_dir}')
        meta = json.loads(split_meta_path.read_text(encoding='utf-8'))
        return (pd.read_parquet(features_path), pd.read_parquet(targets_path), meta)
    print(f'  [data] downloading official UCI APS Failure archive -> {local_dir}', flush=True)
    with urllib.request.urlopen(url, timeout=300) as response:
        archive = response.read()
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        csv_members = {Path(member).name.lower(): member for member in zf.namelist() if member.lower().endswith('.csv')}

        def read_split(filename: str) -> pd.DataFrame:
            member = csv_members.get(filename)
            if member is None:
                raise FileNotFoundError(f'{filename} not found in APS Failure archive')
            with zf.open(member) as fh:
                return pd.read_csv(fh, skiprows=20, na_values=['na'], low_memory=False)
        train = read_split('aps_failure_training_set.csv')
        test = read_split('aps_failure_test_set.csv')
    expected_columns = list(train.columns)
    if expected_columns != list(test.columns) or expected_columns[0] != 'class':
        raise ValueError('Unexpected APS Failure CSV schema')
    train_size, test_size = (len(train), len(test))
    if (train_size, test_size) != (60000, 16000):
        raise ValueError(f'Unexpected APS split sizes: train={train_size}, test={test_size}')
    combined = pd.concat([train, test], axis=0, ignore_index=True)
    y_df = combined[['class']].copy()
    X_df = combined.drop(columns=['class'])
    meta = {'official_train_size': train_size, 'official_test_size': test_size, 'train_class_counts': {str(k): int(v) for k, v in train['class'].value_counts(dropna=False).items()}, 'test_class_counts': {str(k): int(v) for k, v in test['class'].value_counts(dropna=False).items()}}
    local_dir.mkdir(parents=True, exist_ok=True)
    X_df.to_parquet(features_path, index=False)
    y_df.to_parquet(targets_path, index=False)
    split_meta_path.write_text(json.dumps(meta, indent=2), encoding='utf-8')
    metadata_path.write_text(json.dumps({'source': 'uci_official_archive', 'uci_id': 421, 'task': 'classification', 'official_split': True}, indent=2), encoding='utf-8')
    print(f'  [data] cached locally: {local_dir}', flush=True)
    return (X_df, y_df, meta)

def _load_or_fetch_blogfeedback(name: str, url: str):
    import io
    import json
    import tempfile
    import urllib.request
    import zipfile
    local_dir = Path('data') / name
    features_path = local_dir / 'features.parquet'
    targets_path = local_dir / 'targets.parquet'
    split_meta_path = local_dir / 'official_temporal_blocks.json'
    if features_path.exists() and targets_path.exists() and split_meta_path.exists():
        print(f'  [data] using local cache: {local_dir}')
        meta = json.loads(split_meta_path.read_text(encoding='utf-8'))
        return (pd.read_parquet(features_path), pd.read_parquet(targets_path), meta)
    print(f'  [data] downloading UCI BlogFeedback -> {local_dir}')
    with urllib.request.urlopen(url, timeout=120) as response:
        archive = response.read()
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        names = zf.namelist()
        train_names = [n for n in names if Path(n).name == 'blogData_train.csv']
        test_names = sorted((n for n in names if Path(n).name.startswith('blogData_test-') and n.lower().endswith('.csv')))
        if len(train_names) != 1 or len(test_names) != 60:
            raise ValueError(f'Unexpected BlogFeedback archive layout: expected one training file and 60 test files, got {len(train_names)} and {len(test_names)}')

        def read_frame(member: str) -> pd.DataFrame:
            with zf.open(member) as fh:
                frame = pd.read_csv(fh, header=None, dtype=np.float32)
            if frame.shape[1] != 281:
                raise ValueError(f'{member} has {frame.shape[1]} columns; expected 280 features + target')
            return frame
        train_frame = read_frame(train_names[0])
        test_file_groups = np.array_split(np.asarray(test_names, dtype=object), 5)
        test_frames = []
        group_sizes = []
        group_files = []
        for file_group in test_file_groups:
            block = pd.concat([read_frame(str(n)) for n in file_group], ignore_index=True)
            test_frames.append(block)
            group_sizes.append(int(len(block)))
            group_files.append([Path(str(n)).name for n in file_group])
    full = pd.concat([train_frame, *test_frames], ignore_index=True)
    columns = [f'f{i:03d}' for i in range(1, 281)]
    X_df = full.iloc[:, :280].copy()
    X_df.columns = columns
    y_df = full.iloc[:, 280].rename('comments_next_24h').to_frame()
    meta = {'official_train_size': int(len(train_frame)), 'official_test_group_sizes': group_sizes, 'official_test_group_files': group_files, 'n_samples': int(len(full)), 'n_features': 280}
    local_dir.mkdir(parents=True, exist_ok=True)
    features_tmp = local_dir / 'features.tmp.parquet'
    targets_tmp = local_dir / 'targets.tmp.parquet'
    meta_tmp = local_dir / 'official_temporal_blocks.tmp.json'
    X_df.to_parquet(features_tmp, index=False)
    y_df.to_parquet(targets_tmp, index=False)
    meta_tmp.write_text(json.dumps(meta, indent=2), encoding='utf-8')
    os.replace(features_tmp, features_path)
    os.replace(targets_tmp, targets_path)
    os.replace(meta_tmp, split_meta_path)
    print(f'  [data] cached locally: {local_dir}')
    return (X_df, y_df, meta)

def _load_or_fetch_ct_slice(name: str, url: str):
    import io
    import urllib.request
    import zipfile
    local_dir = Path('data') / name
    features_path = local_dir / 'features.parquet'
    targets_path = local_dir / 'targets.parquet'
    if features_path.exists() and targets_path.exists():
        print(f'  [data] using local cache: {local_dir}')
        return (pd.read_parquet(features_path), pd.read_parquet(targets_path))
    print(f'  [data] downloading UCI CT Slice Localization -> {local_dir}')
    with urllib.request.urlopen(url, timeout=180) as response:
        archive = response.read()
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        csv_names = [member for member in zf.namelist() if Path(member).name.lower() == 'slice_localization_data.csv']
        if len(csv_names) != 1:
            raise ValueError('Unexpected CT Slice archive layout: expected exactly one slice_localization_data.csv')
        with zf.open(csv_names[0]) as fh:
            frame = pd.read_csv(fh)
    if frame.shape != (53500, 386):
        raise ValueError(f'Unexpected CT Slice shape {frame.shape}; expected (53500, 386)')
    patient_col = _resolve_column(frame.columns, 'patientId')
    target_col = _resolve_column(frame.columns, 'reference')
    if patient_col is None or target_col is None:
        raise ValueError('CT Slice data must contain patientId and reference columns')
    X_df = frame.drop(columns=[target_col])
    y_df = frame[[target_col]].rename(columns={target_col: 'reference'})
    local_dir.mkdir(parents=True, exist_ok=True)
    features_tmp = local_dir / 'features.tmp.parquet'
    targets_tmp = local_dir / 'targets.tmp.parquet'
    X_df.to_parquet(features_tmp, index=False)
    y_df.to_parquet(targets_tmp, index=False)
    os.replace(features_tmp, features_path)
    os.replace(targets_tmp, targets_path)
    print(f'  [data] cached locally: {local_dir}')
    return (X_df, y_df)

def load_sklearn_hparam(name: str, ds_cfg: dict):
    meta = ds_cfg.get('meta', {})
    task = meta.get('task', 'classification')
    cached = _load_cached_numeric_dataset(name)
    if cached is None:
        lns = {}
        exec(compile(meta.get('load', ''), '<string>', 'exec'), lns)
        X = np.asarray(lns['X'], dtype=np.float32)
        y = np.asarray(lns['y'])
        _cache_numeric_dataset(name, X, y)
        print(f"  [data] cached locally: {Path('data') / name}")
    else:
        X, y = cached
    return (X, y, task, {}, {})

def load_high_dim(name: str, ds_cfg: dict):
    import pandas as pd
    from sklearn.preprocessing import LabelEncoder
    src, pp_cfg, split_cfg = (ds_cfg.get(k, {}) for k in ('source', 'preprocessing', 'split'))
    if src.get('provider') == 'uci_gas_sensor_drift_official':
        X_df, y_df = _load_or_fetch_gas_sensor_drift(name, src['download_url'])
    elif src.get('provider') == 'uci_har_official':
        X_df, y_df, official_meta = _load_or_fetch_har_official(name, src['download_url'])
        expected_train = int(split_cfg.get('official_train_size', 0))
        expected_test = int(split_cfg.get('official_test_size', 0))
        if expected_train != int(official_meta['official_train_size']) or expected_test != int(official_meta['official_test_size']):
            raise ValueError('HAR official split metadata disagrees with YAML')
    elif src.get('provider') == 'uci_aps_official':
        X_df, y_df, official_meta = _load_or_fetch_aps_official(name, src['download_url'])
        expected_train = int(split_cfg.get('official_train_size', 0))
        expected_test = int(split_cfg.get('official_test_size', 0))
        if expected_train != int(official_meta['official_train_size']) or expected_test != int(official_meta['official_test_size']):
            raise ValueError('APS official split metadata disagrees with YAML')
    elif src.get('provider') == 'openml_parquet':
        X_df, y_df = _load_or_fetch_openml_parquet(name, src['parquet_url'], src['target_column'])
    elif src.get('provider') == 'uci_internet_ads':
        X_df, y_df = _load_or_fetch_internet_ads(name, src['download_url'])
    elif src.get('provider') == 'openml':
        X_df, y_df = _load_or_fetch_openml(name, src.get('dataset_name'), src.get('version'), src.get('data_id'))
    else:
        X_df, y_df = _load_or_fetch_uci(name, src['dataset_id'])
    for col in pp_cfg.get('drop', []):
        if col in X_df.columns:
            X_df.drop(columns=[col], inplace=True)
    y_raw = y_df.values if hasattr(y_df, 'values') else np.asarray(y_df)
    if y_raw.ndim == 2 and y_raw.shape[1] > 1:
        y = y_raw.astype(float).argmax(axis=1).astype(np.int64)
    else:
        y = y_raw.ravel()
    valid = ~pd.isna(y)
    if not valid.all():
        X_df = X_df.loc[valid].reset_index(drop=True)
        y = y[valid]
    target_delimiter = pp_cfg.get('target_prefix_delimiter')
    if target_delimiter:
        y = np.asarray([str(v).split(str(target_delimiter), 1)[0].strip() for v in y])
    remap = pp_cfg.get('remap_labels', {})
    if remap:
        ri = {int(k): int(v) for k, v in remap.items()}
        y = np.array([ri.get(int(v), int(v)) for v in y])
    y = LabelEncoder().fit_transform(y).astype(np.int64)
    return (X_df.reset_index(drop=True), y, 'classification', pp_cfg, split_cfg)

def load_regression_large(name: str, ds_cfg: dict):
    from sklearn.preprocessing import LabelEncoder
    src, pp_cfg, split_cfg = (ds_cfg.get(k, {}) for k in ('source', 'preprocessing', 'split'))
    if src.get('provider') == 'sklearn':
        cached = _load_cached_numeric_dataset(name)
        if cached is None:
            parts = src['loader'].rsplit('.', 1)
            import importlib
            fn = getattr(importlib.import_module(parts[0]), parts[1])
            X_sk, y_sk = fn(return_X_y=True)
            _cache_numeric_dataset(name, np.asarray(X_sk, np.float32), np.asarray(y_sk, np.float32))
            print(f"  [data] cached locally: {Path('data') / name}")
        else:
            X_sk, y_sk = cached
        return (np.asarray(X_sk, np.float32), np.asarray(y_sk, np.float32), 'regression', pp_cfg, split_cfg)
    if src.get('provider') == 'uci_blogfeedback':
        df, y_src, temporal_meta = _load_or_fetch_blogfeedback(name, src['download_url'])
        pp_cfg['_official_train_size'] = int(temporal_meta['official_train_size'])
        pp_cfg['_official_test_group_sizes'] = [int(v) for v in temporal_meta['official_test_group_sizes']]
    elif src.get('provider') == 'uci_ct_slice':
        df, y_src = _load_or_fetch_ct_slice(name, src['download_url'])
    elif src.get('provider') == 'openml':
        df, y_src = _load_or_fetch_openml(name, src.get('dataset_name'), src.get('version'), src.get('data_id'))
    elif src.get('provider') == 'bluebook_hf':
        df, y_src = _load_or_fetch_bluebook(name, src['url'], int(ds_cfg.get('shape', {}).get('cached_random_sample', 22000)))
    elif src.get('provider') == 'caterpillar_github':
        df, y_src = _load_or_fetch_caterpillar(name, src['base_url'], int(split_cfg.get('training_pool_size', 15000)), int(split_cfg.get('outer_test_size', 1500)), int(split_cfg.get('sample_seed', 20260724)))
    else:
        df, y_src = _load_or_fetch_uci(name, src['dataset_id'])
    group_col = split_cfg.get('group_column')
    actual_group_col = _resolve_column(df.columns, group_col) if group_col else None
    if actual_group_col:
        pp_cfg['_group_ids'] = df[actual_group_col].astype(str).to_numpy()
    if split_cfg.get('method') == 'official_chronological':
        for yc in ('Year', 'year'):
            if yc in df.columns:
                pp_cfg['_year_col_vals'] = df[yc].values.astype(int)
                break
    dt_col, dt_specs = (pp_cfg.get('datetime_column'), pp_cfg.get('datetime_features', []))
    dt_extra = None
    actual_dt_col = _resolve_column(df.columns, dt_col) if dt_col else None
    if actual_dt_col:
        dt_extra = make_datetime_features(df, actual_dt_col, dt_specs)
        df.drop(columns=[actual_dt_col], inplace=True)
    for requested in pp_cfg.get('exclude_from_features', []):
        actual = _resolve_column(df.columns, requested)
        if actual:
            df.drop(columns=[actual], inplace=True)
    if dt_extra is not None and dt_extra.size:
        for j in range(dt_extra.shape[1]):
            df[f'__datetime_{j}'] = dt_extra[:, j].astype(np.float32)
    target_col = ds_cfg.get('target')
    actual_target = _resolve_column(y_src.columns, target_col) if target_col and hasattr(y_src, 'columns') else None
    if actual_target:
        y = y_src[actual_target].values.astype(np.float32)
    else:
        y_arr = np.asarray(y_src)
        if y_arr.ndim == 2 and y_arr.shape[1] != 1:
            raise ValueError(f"Target '{target_col}' did not uniquely match columns {list(getattr(y_src, 'columns', []))}")
        y = y_arr.ravel().astype(np.float32)
    return (df.reset_index(drop=True), y, 'regression', pp_cfg, split_cfg)
from sklearn.model_selection import StratifiedShuffleSplit, RepeatedStratifiedKFold, ShuffleSplit

def _assert_split_integrity(tr, val, te, n: int) -> None:
    tr = np.asarray(tr, dtype=np.int64)
    val = np.asarray(val, dtype=np.int64)
    te = np.asarray(te, dtype=np.int64)
    for name, idx in (('train', tr), ('validation', val), ('test', te)):
        if idx.ndim != 1 or len(np.unique(idx)) != len(idx):
            raise ValueError(f'{name} indices must be a unique 1-D array')
        if len(idx) and (idx.min() < 0 or idx.max() >= n):
            raise ValueError(f'{name} indices are outside [0, {n})')
    if np.intersect1d(tr, val).size or np.intersect1d(tr, te).size or np.intersect1d(val, te).size:
        raise ValueError('train/validation/test indices overlap')

def _validated_splits(splits, n: int):
    out = []
    for tr, val, te in splits:
        _assert_split_integrity(tr, val, te, n)
        out.append((np.asarray(tr, dtype=np.int64), np.asarray(val, dtype=np.int64), np.asarray(te, dtype=np.int64)))
    return out

def _safe_stratified_holdout(indices, y, test_size: float, seed: int):
    indices = np.asarray(indices, dtype=np.int64)
    labels = np.asarray(y)[indices]
    classes, counts = np.unique(labels, return_counts=True)
    protected_classes = set(classes[counts < 2].tolist())
    protected_mask = np.array([v in protected_classes for v in labels])
    protected = indices[protected_mask]
    eligible = indices[~protected_mask]
    eligible_y = np.asarray(y)[eligible]
    if len(eligible) < 2:
        raise ValueError('Not enough non-singleton samples to create a holdout')
    try:
        splitter = StratifiedShuffleSplit(1, test_size=test_size, random_state=int(seed))
        tr_local, te_local = next(splitter.split(np.zeros(len(eligible)), eligible_y))
    except ValueError:
        splitter = ShuffleSplit(1, test_size=test_size, random_state=int(seed))
        tr_local, te_local = next(splitter.split(np.zeros(len(eligible))))
    return (np.concatenate([protected, eligible[tr_local]]), eligible[te_local])

def _clf_splits(y, split_cfg: dict, seeds: list[int]):
    n = len(y)
    method = split_cfg.get('method', 'repeated_stratified_holdout')
    if method == 'repeated_stratified_kfold':
        out = []
        seed0 = int(seeds[0]) if seeds else 42
        n_splits = int(split_cfg.get('n_splits', 5))
        n_repeats = int(split_cfg.get('n_repeats', 2))
        _, class_counts = np.unique(y, return_counts=True)
        if int(class_counts.min()) < n_splits:
            for fold_i in range(n_splits * n_repeats):
                fold_seed = seed0 + fold_i
                tv, te = _safe_stratified_holdout(np.arange(n), y, 1.0 / n_splits, fold_seed)
                tr, val = _safe_stratified_holdout(tv, y, 0.15, fold_seed)
                out.append((tr, val, te))
            return _validated_splits(out, n)
        rkf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed0)
        for fold_i, (tv, te) in enumerate(rkf.split(np.zeros(n), y)):
            inner_seed = int(seeds[fold_i % len(seeds)]) if seeds else seed0 + fold_i
            tr, val = _safe_stratified_holdout(tv, y, 0.15, inner_seed)
            out.append((tr, val, te))
        return _validated_splits(out, n)
    if method in ('official', 'preserve_uci_train_validation'):
        train_size = split_cfg.get('official_train_size')
        test_size = split_cfg.get('official_test_size')
        if train_size is None or test_size is None:
            raise ValueError(f"Split method '{method}' requires official_train_size and official_test_size; random fallback is forbidden.")
        train_size, test_size = (int(train_size), int(test_size))
        if train_size + test_size != n:
            raise ValueError(f'Official split sizes {train_size}+{test_size} do not match n={n}')
        official_train = np.arange(train_size, dtype=np.int64)
        official_test = np.arange(train_size, n, dtype=np.int64)
        val_frac = split_cfg.get('inner_validation_fraction', split_cfg.get('validation_fraction_from_train', 0.1))
        out = []
        for seed in seeds:
            tr, val = _safe_stratified_holdout(official_train, y, val_frac, int(seed))
            out.append((tr, val, official_test))
        return _validated_splits(out, n)
    test_sz = split_cfg.get('test_size', 0.2)
    val_sz = split_cfg.get('validation_size_from_remaining', split_cfg.get('inner_validation_fraction', 0.15))
    out = []
    for seed in seeds:
        tv, te = _safe_stratified_holdout(np.arange(n), y, test_sz, int(seed))
        tr, val = _safe_stratified_holdout(tv, y, val_sz, int(seed))
        out.append((tr, val, te))
    return _validated_splits(out, n)

def _reg_splits(X, y, split_cfg: dict, seeds: list[int], pp_cfg: dict):
    n, method = (len(y), split_cfg.get('method', 'repeated_random_holdout'))
    if method == 'repeated_group_holdout':
        from sklearn.model_selection import GroupShuffleSplit
        groups = np.asarray(pp_cfg.get('_group_ids', []))
        if len(groups) != n:
            raise ValueError('Repeated group holdout is missing aligned group IDs')
        test_fraction = float(split_cfg.get('test_fraction', 0.2))
        val_fraction = float(split_cfg.get('validation_fraction_from_remaining', 0.15))
        out = []
        for seed in seeds:
            outer = GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=int(seed))
            train_val, te = next(outer.split(np.zeros(n), y, groups=groups))
            inner = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=int(seed))
            tr_rel, val_rel = next(inner.split(np.zeros(len(train_val)), y[train_val], groups=groups[train_val]))
            tr, val = (train_val[tr_rel], train_val[val_rel])
            if set(groups[tr]).intersection(groups[val]):
                raise ValueError('Group leakage between train and validation')
            if set(groups[train_val]).intersection(groups[te]):
                raise ValueError('Group leakage between training pool and test')
            out.append((tr, val, te))
        return _validated_splits(out, n)
    if method == 'fixed_group_sample':
        from sklearn.model_selection import GroupShuffleSplit
        pool_size = int(split_cfg.get('training_pool_size', 15000))
        test_size = int(split_cfg.get('outer_test_size', 1500))
        if n < pool_size + test_size:
            raise ValueError(f'Fixed group sample needs at least {pool_size + test_size}, got {n}')
        groups = np.asarray(pp_cfg.get('_group_ids', []))
        if len(groups) != n:
            raise ValueError('Fixed group sample is missing aligned group IDs')
        val_fraction = float(split_cfg.get('validation_fraction_from_training_pool', 0.15))
        out = []
        group_counts = pd.Series(groups).value_counts()
        for fold, seed in enumerate(seeds):
            rng = np.random.default_rng(int(split_cfg.get('sample_seed', 20260724)) + int(seed))
            unique_groups = np.unique(groups)
            rng.shuffle(unique_groups)
            test_groups, candidate_count = ([], 0)
            for group in unique_groups:
                test_groups.append(group)
                candidate_count += int(group_counts[group])
                if candidate_count >= test_size:
                    break
            test_mask = np.isin(groups, np.asarray(test_groups, dtype=object))
            test_candidates = np.flatnonzero(test_mask)
            te = rng.choice(test_candidates, size=test_size, replace=False)
            pool_candidates = np.flatnonzero(~test_mask)
            if len(pool_candidates) < pool_size:
                raise ValueError('Not enough group-disjoint rows for fixed training pool')
            pool = rng.choice(pool_candidates, size=pool_size, replace=False)
            splitter = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=int(seed))
            tr_rel, val_rel = next(splitter.split(pool, groups=groups[pool]))
            tr, val = (pool[tr_rel], pool[val_rel])
            if set(groups[tr]).intersection(set(groups[val])):
                raise ValueError('Group leakage between train and validation')
            if set(groups[pool]).intersection(set(groups[te])):
                raise ValueError('Group leakage between training pool and outer test')
            out.append((tr, val, te))
        return _validated_splits(out, n)
    if method == 'fixed_random_sample':
        pool_size = int(split_cfg.get('training_pool_size', 20000))
        test_size = int(split_cfg.get('outer_test_size', 2000))
        if n != pool_size + test_size:
            raise ValueError(f'Fixed sample expects n={pool_size + test_size}, got {n}')
        val_fraction = float(split_cfg.get('validation_fraction_from_training_pool', 0.15))
        n_val = int(round(pool_size * val_fraction))
        if n_val <= 0 or n_val >= pool_size:
            raise ValueError('Invalid fixed-sample validation fraction')
        out = []
        for seed in seeds:
            rng = np.random.default_rng(int(seed))
            perm = rng.permutation(n)
            pool, te = (perm[:pool_size], perm[pool_size:pool_size + test_size])
            val, tr = (pool[:n_val], pool[n_val:])
            out.append((tr, val, te))
        return _validated_splits(out, n)
    if method == 'official_temporal_blocks':
        train_size = int(pp_cfg.get('_official_train_size', 0))
        group_sizes = [int(v) for v in pp_cfg.get('_official_test_group_sizes', [])]
        expected_blocks = int(split_cfg.get('n_test_blocks', 5))
        if train_size <= 0 or len(group_sizes) != expected_blocks:
            raise ValueError('Official temporal split metadata is missing or inconsistent')
        if train_size + sum(group_sizes) != n:
            raise ValueError(f'Official BlogFeedback split sizes do not match n={n}')
        val_fraction = float(split_cfg.get('validation_fraction_from_train', 0.15))
        val_start = int(train_size * (1.0 - val_fraction))
        tr = np.arange(0, val_start, dtype=np.int64)
        val = np.arange(val_start, train_size, dtype=np.int64)
        out = []
        start = train_size
        for size in group_sizes:
            te = np.arange(start, start + size, dtype=np.int64)
            out.append((tr, val, te))
            start += size
        return _validated_splits(out, n)
    if method == 'chronological':
        tr_f, val_f = (split_cfg.get('train_fraction', 0.7), split_cfg.get('validation_fraction', 0.15))
        i1, i2 = (int(n * tr_f), int(n * (tr_f + val_f)))
        return _validated_splits([(np.arange(0, i1), np.arange(i1, i2), np.arange(i2, n))], n)
    if method == 'official_chronological':
        yrs = pp_cfg.get('_year_col_vals')
        if yrs is None:
            i1, i2 = (int(n * 0.7), int(n * 0.85))
            return _validated_splits([(np.arange(0, i1), np.arange(i1, i2), np.arange(i2, n))], n)
        tr_yrs = split_cfg.get('train_years', [2011, 2012, 2013])
        val_yrs = split_cfg.get('validation_years', [2014])
        te_yrs = split_cfg.get('test_years', [2015])
        return _validated_splits([(np.where(np.isin(yrs, tr_yrs))[0], np.where(np.isin(yrs, val_yrs))[0], np.where(np.isin(yrs, te_yrs))[0])], n)
    from sklearn.model_selection import ShuffleSplit
    tr_f = split_cfg.get('train_fraction', 0.65)
    val_f = split_cfg.get('validation_fraction', 0.15)
    te_f = 1.0 - tr_f - val_f
    out = []
    for seed in seeds:
        ss = ShuffleSplit(1, test_size=te_f, random_state=seed)
        tv, te = next(ss.split(np.zeros(n)))
        sv = ShuffleSplit(1, test_size=val_f / (1.0 - te_f), random_state=seed)
        trl, val = next(sv.split(np.zeros(len(tv))))
        out.append((tv[trl], tv[val], te))
    return _validated_splits(out, n)

def save_or_validate_splits(splits, path: Path, n_samples: int) -> None:
    splits = _validated_splits(splits, n_samples)
    payload = {'n_samples': np.asarray([n_samples], dtype=np.int64), 'n_splits': np.asarray([len(splits)], dtype=np.int64)}
    for i, (tr, val, te) in enumerate(splits):
        payload[f'train_{i}'] = tr
        payload[f'validation_{i}'] = val
        payload[f'test_{i}'] = te
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with np.load(path, allow_pickle=False) as old:
            if set(old.files) != set(payload):
                raise ValueError(f'Stored split schema differs: {path}')
            for key, value in payload.items():
                if not np.array_equal(old[key], value):
                    raise ValueError(f"Stored split '{key}' differs: {path}")
        return
    np.savez_compressed(path, **payload)

def validate_split_prefix(splits, path: Path, n_samples: int) -> None:
    splits = _validated_splits(splits, n_samples)
    if not path.exists():
        raise FileNotFoundError(f'Explicit split file does not exist: {path}')
    with np.load(path, allow_pickle=False) as stored:
        if int(stored['n_samples'][0]) != n_samples:
            raise ValueError(f'Stored sample count differs: {path}')
        available = int(stored['n_splits'][0])
        if available < len(splits):
            raise ValueError(f'Stored split file has {available} folds; {len(splits)} requested: {path}')
        for i, (tr, val, te) in enumerate(splits):
            for label, value in (('train', tr), ('validation', val), ('test', te)):
                key = f'{label}_{i}'
                if key not in stored or not np.array_equal(stored[key], value):
                    raise ValueError(f"Generated fold {i + 1} differs from stored '{key}': {path}")

def load_split_prefix(path: Path, n_samples: int, n_folds: int):
    if not path.exists():
        raise FileNotFoundError(path)
    loaded = []
    with np.load(path, allow_pickle=False) as stored:
        if int(stored['n_samples'][0]) != n_samples:
            raise ValueError(f'Stored sample count differs: {path}')
        available = int(stored['n_splits'][0])
        if available < n_folds:
            raise ValueError(f'Stored split file has {available} folds; {n_folds} requested')
        for i in range(n_folds):
            loaded.append((np.asarray(stored[f'train_{i}'], dtype=np.int64), np.asarray(stored[f'validation_{i}'], dtype=np.int64), np.asarray(stored[f'test_{i}'], dtype=np.int64)))
    return _validated_splits(loaded, n_samples)

def is_timeseries(split_cfg: dict) -> bool:
    return split_cfg.get('method', '') in ('chronological', 'official_chronological')

def _fold_numeric_matrix(X_raw, tr, pp_cfg: dict) -> np.ndarray:
    try:
        import pandas as pd
        is_frame = isinstance(X_raw, pd.DataFrame)
    except ImportError:
        is_frame = False
    if not is_frame:
        return np.asarray(X_raw, dtype=np.float64).copy()
    frame = X_raw.reset_index(drop=True)
    explicit = {_normalise_col_name(c) for c in pp_cfg.get('categorical_features', [])}
    encoded = []
    for col in frame.columns:
        series = frame[col]
        is_cat = str(series.dtype) in ('object', 'category', 'string') or _normalise_col_name(col) in explicit
        if is_cat:
            values = series.astype(object).where(series.notna(), '__MISSING__').astype(str).to_numpy()
            train_values = values[np.asarray(tr, dtype=np.int64)]
            categories = sorted(set(train_values.tolist()))
            mapping = {value: i for i, value in enumerate(categories)}
            unknown_index = len(mapping)
            arr = np.fromiter((mapping.get(v, unknown_index) for v in values), dtype=np.float64, count=len(values))
        else:
            arr = pd.to_numeric(series, errors='coerce').to_numpy(dtype=np.float64)
        encoded.append(arr)
    return np.column_stack(encoded) if encoded else np.empty((len(frame), 0))

def fold_pp(X_raw, y, tr, val, te, pp_cfg: dict, task: str, return_target_stats: bool=False):
    _assert_split_integrity(tr, val, te, len(y))
    X = _fold_numeric_matrix(X_raw, tr, pp_cfg)
    train_all_missing = np.isnan(X[np.asarray(tr)]).all(axis=0)
    if train_all_missing.any():
        X = X[:, ~train_all_missing]
    if np.isnan(X).any():
        med = np.nanmedian(X[np.asarray(tr)], axis=0)
        if np.isnan(med).any():
            raise ValueError('Training-only median is undefined after all-missing removal')
        X = np.where(np.isnan(X), med[None, :], X)
    if pp_cfg.get('remove_constant_features', False):
        keep = X[np.asarray(tr)].std(axis=0) > 0
        X = X[:, keep]
    if X.shape[1] == 0:
        raise ValueError('No usable features remain after train-only preprocessing')
    mu = X[np.asarray(tr)].mean(0)
    sig = X[np.asarray(tr)].std(0)
    sig = np.where(sig > 0, sig, 1.0)
    X = ((X - mu) / sig).astype(np.float32)
    y_tr, y_val, y_te = (y[tr], y[val], y[te])
    target_stats = None
    if task == 'regression':
        ym, ys = (float(y_tr.mean()), float(y_tr.std()) + 1e-08)
        y_tr = ((y_tr - ym) / ys).astype(np.float32)
        y_val = ((y_val - ym) / ys).astype(np.float32)
        y_te = ((y_te - ym) / ys).astype(np.float32)
        target_stats = {'mean': ym, 'std': ys}
    result = (X[tr], y_tr, X[val], y_val, X[te], y_te)
    return result + (target_stats,) if return_target_stats else result

def fold_pp_mixed(X_raw, y, tr, val, te, pp_cfg: dict, task: str):
    _assert_split_integrity(tr, val, te, len(y))
    tr = np.asarray(tr, dtype=np.int64)
    val = np.asarray(val, dtype=np.int64)
    te = np.asarray(te, dtype=np.int64)
    try:
        import pandas as pd
        is_frame = isinstance(X_raw, pd.DataFrame)
    except ImportError:
        is_frame = False
    if not is_frame:
        processed = fold_pp(X_raw, y, tr, val, te, pp_cfg, task, return_target_stats=True)
        xtr, ytr, xval, yval, xte, yte, target_stats = processed
        return (xtr, None, ytr, xval, None, yval, xte, None, yte, target_stats, [])
    frame = X_raw.reset_index(drop=True)
    explicit = {_normalise_col_name(c) for c in pp_cfg.get('categorical_features', [])}
    numerical_columns, categorical_columns = ([], [])
    for col in frame.columns:
        series = frame[col]
        is_cat = str(series.dtype) in ('object', 'category', 'string') or _normalise_col_name(col) in explicit
        (categorical_columns if is_cat else numerical_columns).append(col)
    numerical_arrays = []
    for col in numerical_columns:
        arr = pd.to_numeric(frame[col], errors='coerce').to_numpy(dtype=np.float64)
        train_values = arr[tr]
        if np.isnan(train_values).all():
            continue
        median = float(np.nanmedian(train_values))
        arr = np.where(np.isnan(arr), median, arr)
        if pp_cfg.get('remove_constant_features', False) and float(np.std(arr[tr])) == 0.0:
            continue
        numerical_arrays.append(arr.astype(np.float32))
    categorical_arrays, cardinalities = ([], [])
    for col in categorical_columns:
        series = frame[col]
        values = series.astype(object).where(series.notna(), '__MISSING__').astype(str).to_numpy()
        train_values = values[tr]
        categories = sorted(set(train_values.tolist()))
        if pp_cfg.get('remove_constant_features', False) and len(categories) <= 1:
            continue
        mapping = {value: i for i, value in enumerate(categories)}
        unknown_index = len(mapping)
        encoded = np.fromiter((mapping.get(value, unknown_index) for value in values), dtype=np.int64, count=len(values))
        categorical_arrays.append(encoded)
        cardinalities.append(len(mapping) + 1)
    x_num = np.column_stack(numerical_arrays).astype(np.float64) if numerical_arrays else None
    if x_num is not None:
        mean = x_num[tr].mean(axis=0)
        std = x_num[tr].std(axis=0)
        std = np.where(std > 0, std, 1.0)
        x_num = ((x_num - mean) / std).astype(np.float32)
    x_cat = np.column_stack(categorical_arrays).astype(np.int64) if categorical_arrays else None
    if x_num is None and x_cat is None:
        raise ValueError('No usable mixed features remain after preprocessing')
    y_tr, y_val, y_te = (y[tr], y[val], y[te])
    target_stats = None
    if task == 'regression':
        ym, ys = (float(y_tr.mean()), float(y_tr.std()) + 1e-08)
        y_tr = ((y_tr - ym) / ys).astype(np.float32)
        y_val = ((y_val - ym) / ys).astype(np.float32)
        y_te = ((y_te - ym) / ys).astype(np.float32)
        target_stats = {'mean': ym, 'std': ys}

    def take(matrix, indices):
        return matrix[indices] if matrix is not None else None
    return (take(x_num, tr), take(x_cat, tr), y_tr, take(x_num, val), take(x_cat, val), y_val, take(x_num, te), take(x_cat, te), y_te, target_stats, cardinalities)
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss, mean_absolute_error, mean_squared_error, r2_score

def _val_score(model, X_val, y_val, task: str) -> float:
    if task == 'classification':
        pred = model.predict(X_val).astype(int)
        return float(balanced_accuracy_score(y_val.astype(int), pred))
    pred = model.predict(X_val)
    return -float(math.sqrt(mean_squared_error(y_val, pred)))

def clf_metrics(y_true, y_pred, y_proba) -> dict:
    n_cls = y_proba.shape[1]
    labs = list(range(n_cls))
    return {'balanced_accuracy': float(balanced_accuracy_score(y_true, y_pred)), 'macro_f1': float(f1_score(y_true, y_pred, average='macro', labels=labs, zero_division=0)), 'accuracy': float(accuracy_score(y_true, y_pred)), 'weighted_f1': float(f1_score(y_true, y_pred, average='weighted', labels=labs, zero_division=0)), 'log_loss': float(log_loss(y_true, y_proba, labels=labs))}

def reg_metrics(y_true, y_pred, target_stats: Optional[dict]=None) -> dict:
    norm_mse = float(mean_squared_error(y_true, y_pred))
    norm_mae = float(mean_absolute_error(y_true, y_pred))
    result = {'normalized_rmse': math.sqrt(norm_mse), 'normalized_mae': norm_mae, 'r2': float(r2_score(y_true, y_pred))}
    if target_stats is None:
        result.update({'rmse': result['normalized_rmse'], 'mae': norm_mae})
    else:
        scale = float(target_stats['std'])
        result.update({'rmse': result['normalized_rmse'] * scale, 'mae': norm_mae * scale})
    return result

class _TorchBase:

    def __init__(self, task, n_classes, hidden=(256, 128), dropout=0.1, lr=0.001, epochs=150, batch=256, patience=20, seed=0, class_weighted=False):
        self.task, self.n_classes = (task, n_classes)
        self.hidden, self.dropout = (hidden, dropout)
        self.lr, self.epochs, self.batch, self.patience, self.seed = (lr, epochs, batch, patience, seed)
        self.dev = 'cuda' if GPU_ENABLED else 'cpu'
        self.model_ = None
        self.class_weighted = bool(class_weighted)
        self.class_weights_ = None

    def _build(self, d) -> nn.Module:
        raise NotImplementedError

    def _out(self):
        return self.n_classes if self.task == 'classification' else 1

    def _loss(self, o, y):
        return nn.functional.cross_entropy(o, y.long(), weight=self.class_weights_) if self.task == 'classification' else nn.functional.mse_loss(o.squeeze(-1), y.float())

    def fit(self, Xtr, ytr, Xval=None, yval=None):
        torch.manual_seed(self.seed)
        if self.task == 'classification' and self.class_weighted:
            y_np = np.asarray(ytr, dtype=np.int64)
            counts = np.bincount(y_np, minlength=self.n_classes).astype(np.float32)
            if np.any(counts == 0):
                raise ValueError('Every class must occur in the training fold')
            weights = len(y_np) / (self.n_classes * counts)
            self.class_weights_ = torch.tensor(weights, dtype=torch.float32, device=self.dev)
        net = self._build(Xtr.shape[1]).to(self.dev)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=0.0001)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs)
        Xt = torch.tensor(Xtr, dtype=torch.float32)
        yt = torch.tensor(ytr)
        Xv = torch.tensor(Xval, dtype=torch.float32).to(self.dev) if Xval is not None else None
        yv = torch.tensor(yval).to(self.dev) if yval is not None else None
        best, ep0, sd0 = (float('inf'), 0, None)
        n = len(Xt)
        for ep in range(1, self.epochs + 1):
            net.train()
            idx = torch.randperm(n)
            for i in range(0, n, self.batch):
                mb = idx[i:i + self.batch]
                loss = self._loss(net(Xt[mb].to(self.dev)), yt[mb].to(self.dev))
                opt.zero_grad()
                loss.backward()
                opt.step()
            sch.step()
            if Xv is not None:
                net.eval()
                with torch.no_grad():
                    vl = self._loss(net(Xv), yv).item()
                if vl < best:
                    best, ep0 = (vl, ep)
                    sd0 = {k: v.cpu().clone() for k, v in net.state_dict().items()}
                elif ep - ep0 > self.patience:
                    break
        if sd0:
            net.load_state_dict(sd0)
        self.model_ = net.eval()
        return self

    @torch.no_grad()
    def _fwd(self, X):
        Xt = torch.tensor(X, dtype=torch.float32)
        out = []
        for i in range(0, len(Xt), self.batch):
            out.append(self.model_(Xt[i:i + self.batch].to(self.dev)).cpu())
        return torch.cat(out).numpy()

    def predict_proba(self, X):
        logits = self._fwd(X)
        return torch.softmax(torch.tensor(logits), -1).numpy()

    def predict(self, X):
        if self.task == 'classification':
            return self.predict_proba(X).argmax(1)
        return self._fwd(X).squeeze(-1)

class TorchMLP(_TorchBase):

    def _build(self, d):
        layers = []
        p = d
        for h in self.hidden:
            layers += [nn.Linear(p, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(self.dropout)]
            p = h
        layers.append(nn.Linear(p, self._out()))
        return nn.Sequential(*layers)

class TorchResNet(_TorchBase):

    class _Blk(nn.Module):

        def __init__(self, h, drop):
            super().__init__()
            self.net = nn.Sequential(nn.BatchNorm1d(h), nn.GELU(), nn.Linear(h, h), nn.Dropout(drop), nn.Linear(h, h))

        def forward(self, x):
            return x + self.net(x)

    def _build(self, d):
        h = self.hidden[0]
        blks: list[nn.Module] = [nn.Linear(d, h)]
        for _ in self.hidden:
            blks.append(self._Blk(h, self.dropout))
        blks += [nn.BatchNorm1d(h), nn.GELU(), nn.Linear(h, self._out())]
        return nn.Sequential(*blks)

def _fit_score(model, Xtr, ytr, Xval, yval, task) -> float:
    try:
        if getattr(model, 'requires_validation', False):
            model.fit(Xtr, ytr, Xval, yval)
        else:
            model.fit(Xtr, ytr)
        return _val_score(model, Xval, yval, task)
    except Exception:
        return -float('inf')

def tune_grid(factory: Callable, param_grid: dict, Xtr, ytr, Xval, yval, task, max_seconds: float=MAX_TUNE_SEC) -> dict:
    import itertools
    keys = list(param_grid.keys())
    values = list(param_grid.values())
    best_s, best_p = (-float('inf'), {})
    t0 = time.time()
    combos = list(itertools.product(*values))
    for trial_i, combo in enumerate(combos, 1):
        if time.time() - t0 > max_seconds:
            print(f'    [tune] time limit reached before candidate {trial_i}/{len(combos)}', flush=True)
            break
        params = dict(zip(keys, combo))
        trial_t0 = time.time()
        print(f'    [tune {trial_i:>2}/{len(combos)}] start  params={params}', flush=True)
        s = _fit_score(factory(**params), Xtr, ytr, Xval, yval, task)
        if s > best_s:
            best_s, best_p = (s, params)
        print(f'    [tune {trial_i:>2}/{len(combos)}] done   score={s:.6f}  best={best_s:.6f}  trial={time.time() - trial_t0:.1f}s  total={time.time() - t0:.1f}s', flush=True)
    return best_p

def tune_random(factory: Callable, param_space: dict, n_trials: int, Xtr, ytr, Xval, yval, task, max_seconds: float=MAX_TUNE_SEC) -> dict:
    rng = np.random.RandomState(0)
    best_s, best_p = (-float('inf'), {})
    t0 = time.time()
    for trial_i in range(1, n_trials + 1):
        if time.time() - t0 > max_seconds:
            print(f'    [tune] time limit reached before candidate {trial_i}/{n_trials}', flush=True)
            break
        params = {}
        for k, spec in param_space.items():
            if isinstance(spec, list):
                params[k] = rng.choice(spec)
            elif isinstance(spec, tuple) and spec[0] == 'log':
                params[k] = float(np.exp(rng.uniform(math.log(spec[1]), math.log(spec[2]))))
            else:
                params[k] = rng.uniform(*spec)
        trial_t0 = time.time()
        print(f'    [tune {trial_i:>2}/{n_trials}] start  params={params}', flush=True)
        s = _fit_score(factory(**params), Xtr, ytr, Xval, yval, task)
        if s > best_s:
            best_s, best_p = (s, params)
        print(f'    [tune {trial_i:>2}/{n_trials}] done   score={s:.6f}  best={best_s:.6f}  trial={time.time() - trial_t0:.1f}s  total={time.time() - t0:.1f}s', flush=True)
    return best_p

def tune_optuna(factory: Callable, suggest_fn: Callable, n_trials: int, Xtr, ytr, Xval, yval, task, max_seconds: float=MAX_TUNE_SEC) -> dict:
    optuna = _try('optuna')
    if optuna is None:
        raise ImportError('pip install optuna')
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t0 = time.time()
    best_so_far = -float('inf')

    def objective(trial):
        nonlocal best_so_far
        params = suggest_fn(trial, task)
        trial_i = trial.number + 1
        trial_t0 = time.time()
        print(f'    [tune {trial_i:>2}/{n_trials}] start  params={params}', flush=True)
        m = None
        try:
            m = factory(**params)
            if isinstance(m, _TorchBase) or getattr(m, 'requires_validation', False):
                m.fit(Xtr, ytr, Xval, yval)
            else:
                m.fit(Xtr, ytr)
            score = _val_score(m, Xval, yval, task)
            best_so_far = max(best_so_far, score)
            print(f'    [tune {trial_i:>2}/{n_trials}] done   score={score:.6f}  best={best_so_far:.6f}  trial={time.time() - trial_t0:.1f}s  total={time.time() - t0:.1f}s', flush=True)
            return score
        finally:
            m = None
            if GPU_ENABLED:
                torch.cuda.empty_cache()
    direction = 'maximize'
    study = optuna.create_study(direction=direction, sampler=optuna.samplers.TPESampler(seed=0))
    study.optimize(objective, n_trials=n_trials, timeout=max_seconds, show_progress_bar=False)
    return study.best_params

def _lr_factory(task):
    from sklearn.linear_model import LogisticRegression, Ridge
    if task == 'classification':

        def f(C=1.0):
            return LogisticRegression(C=C, max_iter=2000, solver='lbfgs')
    else:

        def f(alpha=1.0):
            return Ridge(alpha=alpha)
    return f

def _rf_factory(task):
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    Cls = RandomForestClassifier if task == 'classification' else RandomForestRegressor

    def f(n_estimators=300, max_depth=None, min_samples_leaf=1):
        return Cls(n_estimators=int(n_estimators), max_depth=max_depth, min_samples_leaf=int(min_samples_leaf), n_jobs=CPU_THREADS, random_state=0)
    return f

def _et_factory(task):
    from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
    Cls = ExtraTreesClassifier if task == 'classification' else ExtraTreesRegressor

    def f(n_estimators=300, max_depth=None, min_samples_leaf=1):
        return Cls(n_estimators=int(n_estimators), max_depth=max_depth, min_samples_leaf=int(min_samples_leaf), n_jobs=CPU_THREADS, random_state=0)
    return f

def _hgb_factory(task):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    Cls = HistGradientBoostingClassifier if task == 'classification' else HistGradientBoostingRegressor

    def f(learning_rate=0.1, max_depth=None, min_samples_leaf=20, l2_regularization=0.0):
        return Cls(learning_rate=learning_rate, max_depth=max_depth, min_samples_leaf=int(min_samples_leaf), l2_regularization=l2_regularization, random_state=0)
    return f

def _xgb_factory(task):
    xgb = _try('xgboost')
    if xgb is None:
        return None
    Cls = xgb.XGBClassifier if task == 'classification' else xgb.XGBRegressor
    obj = 'binary:logistic' if task == 'classification' else 'reg:squarederror'

    def f(n_estimators=500, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, min_child_weight=1):
        return Cls(n_estimators=int(n_estimators), learning_rate=learning_rate, max_depth=int(max_depth), subsample=subsample, colsample_bytree=colsample_bytree, min_child_weight=int(min_child_weight), objective=obj, eval_metric='logloss' if task == 'classification' else 'rmse', use_label_encoder=False, verbosity=0, random_state=0, n_jobs=CPU_THREADS, tree_method='hist', device='cuda' if GPU_ENABLED else 'cpu')
    return f

def _lgbm_factory(task):
    if GPU_ENABLED:
        lgbm_appdata = (Path('data') / 'appdata_cache').resolve()
        lgbm_appdata.mkdir(parents=True, exist_ok=True)
        os.environ['APPDATA'] = str(lgbm_appdata)
    lgbm = _try('lightgbm')
    if lgbm is None:
        return None
    Cls = lgbm.LGBMClassifier if task == 'classification' else lgbm.LGBMRegressor

    def f(n_estimators=500, learning_rate=0.05, num_leaves=63, min_child_samples=20, subsample=0.8):
        return Cls(n_estimators=int(n_estimators), learning_rate=learning_rate, num_leaves=int(num_leaves), min_child_samples=int(min_child_samples), subsample=subsample, random_state=0, verbose=-1, n_jobs=CPU_THREADS, device_type='gpu' if GPU_ENABLED else 'cpu')
    return f

def _cb_factory(task):
    cb = _try('catboost')
    if cb is None:
        return None
    Cls = cb.CatBoostClassifier if task == 'classification' else cb.CatBoostRegressor

    def f(iterations=500, learning_rate=0.05, depth=6):
        kwargs = dict(iterations=int(iterations), learning_rate=learning_rate, depth=int(depth), random_seed=0, verbose=0, thread_count=CPU_THREADS, task_type='GPU' if GPU_ENABLED else 'CPU')
        if GPU_ENABLED:
            kwargs['devices'] = '0'
        return Cls(**kwargs)
    return f

def _mlp_factory(task, n_classes):

    def f(hidden_dim=256, n_layers=2, dropout=0.1, lr=0.001, seed=0):
        h = tuple([int(hidden_dim)] * int(n_layers))
        return TorchMLP(task, n_classes, hidden=h, dropout=dropout, lr=lr, seed=seed)
    return f

def _resnet_factory(task, n_classes):

    def f(hidden_dim=256, n_layers=2, dropout=0.1, lr=0.001, seed=0):
        h = tuple([int(hidden_dim)] * int(n_layers))
        return TorchResNet(task, n_classes, hidden=h, dropout=dropout, lr=lr, seed=seed)
    return f

def _rf_space():
    return {'n_estimators': [100, 200, 300, 500], 'max_depth': [None, 5, 10, 20], 'min_samples_leaf': [1, 2, 4, 8]}

def _xgb_suggest(trial, task):
    return {'n_estimators': trial.suggest_int('n_estimators', 100, 1000), 'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True), 'max_depth': trial.suggest_int('max_depth', 3, 9), 'subsample': trial.suggest_float('subsample', 0.5, 1.0), 'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0), 'min_child_weight': trial.suggest_int('min_child_weight', 1, 10)}

def _lgbm_suggest(trial, task):
    return {'n_estimators': trial.suggest_int('n_estimators', 100, 1000), 'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True), 'num_leaves': trial.suggest_int('num_leaves', 15, 255), 'min_child_samples': trial.suggest_int('min_child_samples', 5, 100), 'subsample': trial.suggest_float('subsample', 0.5, 1.0)}

def _cb_suggest(trial, task):
    return {'iterations': trial.suggest_int('iterations', 100, 1000), 'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True), 'depth': trial.suggest_int('depth', 3, 10)}

def _mlp_suggest(trial, task):
    return {'hidden_dim': trial.suggest_categorical('hidden_dim', [64, 128, 256, 512]), 'n_layers': trial.suggest_int('n_layers', 1, 3), 'dropout': trial.suggest_float('dropout', 0.0, 0.4), 'lr': trial.suggest_float('lr', 0.0001, 0.003, log=True)}

def _hgb_suggest(trial, task):
    return {'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True), 'max_depth': trial.suggest_categorical('max_depth', [None, 5, 10, 20]), 'min_samples_leaf': trial.suggest_int('min_samples_leaf', 10, 100), 'l2_regularization': trial.suggest_float('l2_regularization', 0.0001, 10.0, log=True)}

def build_baseline_defs(task: str, n_classes: int) -> dict:
    defs = {}
    lr_grid = {'C': [0.01, 0.1, 1.0, 10.0, 100.0]} if task == 'classification' else {'alpha': [0.01, 0.1, 1.0, 10.0, 100.0]}
    defs['logistic' if task == 'classification' else 'ridge'] = ('grid', _lr_factory(task), lr_grid)
    defs['rf'] = ('random', _rf_factory(task), _rf_space())
    defs['et'] = ('random', _et_factory(task), _rf_space())
    defs['hgb'] = ('optuna', _hgb_factory(task), _hgb_suggest)
    f = _xgb_factory(task)
    if f:
        defs['xgb'] = ('optuna', f, _xgb_suggest)
    f = _lgbm_factory(task)
    if f:
        defs['lgbm'] = ('optuna', f, _lgbm_suggest)
    f = _cb_factory(task)
    if f:
        defs['catboost'] = ('optuna', f, _cb_suggest)
    defs['mlp'] = ('optuna', _mlp_factory(task, n_classes), _mlp_suggest)
    defs['resnet'] = ('optuna', _resnet_factory(task, n_classes), _mlp_suggest)
    from modern_baselines import grande_available, make_grande_factory, make_tabm_factory, suggest_grande, suggest_tabm, tabm_available
    if tabm_available():
        defs['tabm'] = ('optuna', make_tabm_factory(task, n_classes, GPU_ENABLED), suggest_tabm)
    if grande_available():
        defs['grande'] = ('optuna', make_grande_factory(task, n_classes, GPU_ENABLED), suggest_grande)
    if task == 'classification':
        rf_mod = _try('rotation_forest')
        if rf_mod and hasattr(rf_mod, 'RotationForestClassifier'):
            Cls = rf_mod.RotationForestClassifier

            def rot_factory(n_estimators=10):
                return Cls(n_estimators=n_estimators, random_state=0)
            defs['rot_forest'] = ('grid', rot_factory, {'n_estimators': [5, 10, 15, 20]})
    return defs

def tune_one(name: str, strategy: str, factory, space_or_suggest, Xtr, ytr, Xval, yval, task: str, max_seconds: float=MAX_TUNE_SEC) -> dict:
    t0 = time.time()
    try:
        if strategy == 'grid':
            best = tune_grid(factory, space_or_suggest, Xtr, ytr, Xval, yval, task, max_seconds)
        elif strategy == 'random':
            best = tune_random(factory, space_or_suggest, RANDOM_TRIALS, Xtr, ytr, Xval, yval, task, max_seconds)
        else:
            best = tune_optuna(factory, space_or_suggest, OPTUNA_TRIALS, Xtr, ytr, Xval, yval, task, max_seconds)
    except Exception as e:
        print(f'      [{name}] tuning failed: {e}')
        best = {}
    print(f'      [{name}] tuned in {time.time() - t0:.0f}s  best={best}')
    return best

def final_eval(name: str, factory, best_params: dict, X_raw, y, splits, pp_cfg: dict, task: str, timeseries: bool, seeds: list[int], existing_rows: Optional[list[dict]]=None, row_context: Optional[dict]=None, checkpoint_callback: Optional[Callable]=None) -> list[dict]:
    rows = list(existing_rows or [])
    row_context = dict(row_context or {})
    successful = {int(r['seed']): r for r in rows if r.get('seed') not in (None, '') and (not r.get('error')) and (task == 'classification' and r.get('balanced_accuracy') not in (None, '') or (task == 'regression' and r.get('rmse') not in (None, '')))}
    ref_tr, ref_val, ref_te = splits[0]
    for i, seed in enumerate(seeds):
        if int(seed) in successful:
            print(f'    [final {i + 1:>2}/{len(seeds)}] resume skip  seed={seed} already saved', flush=True)
            continue
        if timeseries:
            tr, val, te = (ref_tr, ref_val, ref_te)
        else:
            tr, val, te = splits[i] if i < len(splits) else splits[0]
        fold_t0 = time.time()
        print(f'    [final {i + 1:>2}/{len(seeds)}] start  seed={seed}', flush=True)
        Xtr, ytr, Xval, yval, Xte, yte, target_stats = fold_pp(X_raw, y, tr, val, te, pp_cfg, task, return_target_stats=True)
        params = dict(best_params)
        if 'seed' in factory.__code__.co_varnames:
            params['seed'] = seed
        m = None
        try:
            m = factory(**params)
            if isinstance(m, _TorchBase) or getattr(m, 'requires_validation', False):
                if hasattr(m, 'seed'):
                    m.seed = seed
                m.fit(Xtr, ytr, Xval, yval)
            else:
                m.fit(Xtr, ytr)
        except Exception as e:
            row = {'baseline': name, 'seed': seed, 'error': str(e)[:120], **row_context}
            rows = [r for r in rows if str(r.get('seed')) != str(seed)]
            rows.append(row)
            if checkpoint_callback:
                checkpoint_callback(rows)
            print(f'    [final {i + 1:>2}/{len(seeds)}] failed after {time.time() - fold_t0:.1f}s: {e}', flush=True)
            m = None
            if GPU_ENABLED:
                torch.cuda.empty_cache()
            continue
        try:
            if task == 'classification':
                proba = m.predict_proba(Xte) if hasattr(m, 'predict_proba') else None
                pred = m.predict(Xte).astype(int)
                if proba is None:
                    nc = len(np.unique(ytr.astype(int)))
                    proba = np.zeros((len(pred), nc))
                    proba[np.arange(len(pred)), pred] = 1.0
                ms = clf_metrics(yte.astype(int), pred, proba)
            else:
                ms = reg_metrics(yte, m.predict(Xte), target_stats)
            ms.update({'baseline': name, 'seed': seed, 'task': task})
            ms.update(row_context)
            rows = [r for r in rows if str(r.get('seed')) != str(seed)]
            rows.append(ms)
            if checkpoint_callback:
                checkpoint_callback(rows)
            metric = f"bacc={ms['balanced_accuracy']:.6f}" if task == 'classification' else f"rmse={ms['rmse']:.6f}"
            print(f'    [final {i + 1:>2}/{len(seeds)}] done   {metric}  elapsed={time.time() - fold_t0:.1f}s', flush=True)
        except Exception as e:
            row = {'baseline': name, 'seed': seed, 'error': str(e)[:120], **row_context}
            rows = [r for r in rows if str(r.get('seed')) != str(seed)]
            rows.append(row)
            if checkpoint_callback:
                checkpoint_callback(rows)
            print(f'    [final {i + 1:>2}/{len(seeds)}] metric failed: {e}', flush=True)
        finally:
            m = None
            if GPU_ENABLED:
                torch.cuda.empty_cache()
    return rows

def run_dataset(name: str, ds_cfg: dict, schema: str, model_defaults: dict, eval_cfg: dict, baselines_filter: Optional[list[str]], seeds: list[int], max_tune_sec: float=MAX_TUNE_SEC, split_path: Optional[Path]=None, existing_rows: Optional[list[dict]]=None, checkpoint_path: Optional[Path]=None) -> list[dict]:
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
    print(f'  n={len(X)}  d={X.shape[1]}  task={task}' + (f'  n_classes={n_classes}' if task == 'classification' else '') + ('  [timeseries]' if ts else ''))
    print(f'  CPU parallelism: {CPU_THREADS} physical-core workers', flush=True)
    print('  Accelerators: ' + ('CUDA (Torch/CTRE, TabM, GRANDE, XGBoost, CatBoost; LightGBM OpenCL GPU)' if GPU_ENABLED else 'CPU only (CTRE_USE_GPU disabled or CUDA unavailable)'), flush=True)
    if split_path is not None and split_path.exists():
        splits = load_split_prefix(split_path, len(y), len(seeds))
        print(f'  [splits] loaded existing first {len(seeds)} folds: {split_path}')
    else:
        if task == 'classification':
            splits = _clf_splits(y, split_cfg, seeds)
        else:
            splits = _reg_splits(X, y, split_cfg, seeds, pp_cfg)
            if ts:
                splits = splits * len(seeds)
        if len(splits) < len(seeds):
            raise ValueError(f'Only {len(splits)} splits available for {len(seeds)} seeds')
        splits = splits[:len(seeds)]
        if split_path is not None:
            save_or_validate_splits(splits, split_path, len(y))
    tr0, val0, te0 = splits[0]
    Xtr0, ytr0, Xval0, yval0, _, _ = fold_pp(X, y, tr0, val0, te0, pp_cfg, task)
    defs = build_baseline_defs(task, n_classes)
    if baselines_filter:
        requested_names = list(dict.fromkeys(baselines_filter))
        unavailable = [name for name in requested_names if name not in defs]
        if unavailable:
            hints = []
            if 'tabm' in unavailable:
                hints.append('TabM: pip install tabm==0.0.3 rtdl_num_embeddings==0.0.12')
            if 'grande' in unavailable:
                hints.append('GRANDE: verify vendored source and install category-encoders==2.9.0')
            suffix = '; ' + ' | '.join(hints) if hints else ''
            raise RuntimeError('Requested baselines are unknown or unavailable: ' + ', '.join(unavailable) + suffix)
        defs = {k: defs[k] for k in requested_names}
    print(f'  Baselines: {list(defs.keys())}')
    stored_rows = list(existing_rows or [])
    all_rows: list[dict] = [r for r in stored_rows if r.get('dataset') == name and r.get('schema') == schema]

    def checkpoint_model(bl_name: str, model_rows: list[dict]) -> None:
        nonlocal stored_rows, all_rows
        stored_rows = [r for r in stored_rows if not (r.get('dataset') == name and r.get('schema') == schema and (r.get('baseline') == bl_name))] + model_rows
        all_rows = [r for r in all_rows if r.get('baseline') != bl_name] + model_rows
        if checkpoint_path is not None:
            save_csv(stored_rows, checkpoint_path)
    for bl_name, (strategy, factory, space_or_suggest) in defs.items():
        print(f'\n  --- {bl_name} ({strategy}, max={max_tune_sec:.0f}s, pid={os.getpid()}) ---', flush=True)
        prior = [r for r in all_rows if r.get('baseline') == bl_name]
        successful_seeds = {int(r['seed']) for r in prior if r.get('seed') not in (None, '') and (not r.get('error'))}
        if all((int(seed) in successful_seeds for seed in seeds)):
            print(f'      [{bl_name}] resume skip: all {len(seeds)} folds saved', flush=True)
            continue
        best_params = None
        for saved in prior:
            value = saved.get('best_params')
            if value not in (None, ''):
                try:
                    best_params = ast.literal_eval(str(value))
                    break
                except (ValueError, SyntaxError):
                    pass
        if best_params is None:
            best_params = tune_one(bl_name, strategy, factory, space_or_suggest, Xtr0, ytr0, Xval0, yval0, task, max_tune_sec)
        else:
            print(f'      [{bl_name}] resume best={best_params}', flush=True)
        best_params = {key: value.item() if isinstance(value, np.generic) else value for key, value in best_params.items()}
        rows = final_eval(bl_name, factory, best_params, X, y, splits, pp_cfg, task, ts, seeds, existing_rows=prior, row_context={'dataset': name, 'schema': schema, 'best_params': str(best_params)}, checkpoint_callback=lambda current, b=bl_name: checkpoint_model(b, current))
        ok = [r for r in rows if not r.get('error')]
        if ok:
            if task == 'classification':
                ba = np.mean([r['balanced_accuracy'] for r in ok])
                f1 = np.mean([r['macro_f1'] for r in ok])
                ba_s = np.std([r['balanced_accuracy'] for r in ok])
                print(f'    bacc={ba:.4f}+-{ba_s:.4f}  macro_f1={f1:.4f}  ({len(ok)}/{len(seeds)} seeds ok)')
            else:
                rm = np.mean([r['rmse'] for r in ok])
                rm_s = np.std([r['rmse'] for r in ok])
                r2 = np.mean([r['r2'] for r in ok])
                print(f'    rmse={rm:.4f}+-{rm_s:.4f}  r2={r2:.4f}  ({len(ok)}/{len(seeds)} seeds ok)')
        checkpoint_model(bl_name, rows)
    return all_rows

def save_csv(rows: list[dict], path: Path):
    if not rows:
        return
    keys = sorted({k for r in rows for k in r})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with open(tmp, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)
    print(f'\nSaved: {path}')
SCHEMA_FILES = {'sklearn_hparam': 'configs/sklearn_hparam.yaml', 'classification_high_dim': 'configs/classification_high_dim.yaml', 'regression_large_real': 'configs/regression_large_real.yaml'}

def main():
    global GPU_ENABLED
    parser = argparse.ArgumentParser(description='Baseline runner with tuning (§4 rules)', formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True, choices=list(SCHEMA_FILES))
    parser.add_argument('--dataset', type=str, default=None)
    parser.add_argument('--baselines', type=str, nargs='+', default=None)
    parser.add_argument('--seeds', type=int, nargs='+', default=None, help='Override seeds for data splits')
    parser.add_argument('--n-folds', type=int, default=5, help='Number of shared evaluation splits (default: 5)')
    parser.add_argument('--max-tune-seconds', type=float, default=MAX_TUNE_SEC, help='Max seconds per model per dataset for tuning (default 300)')
    parser.add_argument('--output-dir', type=str, default=None, help='Directory to write results (default: results/)')
    parser.add_argument('--split-file', type=str, default=None, help='For one dataset, load/reuse an existing split NPZ')
    parser.add_argument('--device', choices=('auto', 'cuda', 'cpu'), default='auto', help="Execution device for GPU-capable baselines; 'cuda' fails instead of silently falling back")
    parser.add_argument('--list-baselines', action='store_true')
    parser.add_argument('--resume', action='store_true', help='Continue missing algorithms/folds in the existing CSV')
    args = parser.parse_args()
    if args.device == 'cuda':
        if not torch.cuda.is_available():
            parser.error('--device cuda requested, but PyTorch cannot access CUDA')
        GPU_ENABLED = True
    elif args.device == 'cpu':
        GPU_ENABLED = False
    if args.list_baselines:
        print('Available baselines (auto-detected):')
        print('  always:   logistic/ridge  rf  et  hgb  mlp  resnet')
        print('  optional: xgb   (pip install xgboost)')
        print('  optional: lgbm  (pip install lightgbm)')
        print('  optional: catboost  (pip install catboost)')
        print('  optional: tabm  (pip install tabm==0.0.3)')
        print('  vendored: grande  (official PyTorch source, MIT license)')
        print('  optional: rot_forest  (pip install ./baseline_repositories/rotation-forest-python-1.0.0.tar.gz)')
        print('  tuning:   optuna required for modern/deep/boosting baselines')
        return
    cfg_path = Path(SCHEMA_FILES[args.config])
    if not cfg_path.exists():
        sys.exit(f'Config not found: {cfg_path}')
    with open(cfg_path) as fh:
        yaml_cfg = yaml.safe_load(fh)
    model_defaults = yaml_cfg.get('model_defaults', {})
    eval_cfg = yaml_cfg.get('evaluation', {})
    if args.config == 'sklearn_hparam':
        datasets_cfg = {k: v for k, v in yaml_cfg.items() if isinstance(v, dict) and 'meta' in v}
    else:
        datasets_cfg = yaml_cfg.get('datasets', {})
    configured_seeds = list(args.seeds or eval_cfg.get('seeds', FINAL_SEEDS))
    requested = args.n_folds
    seed_pool = []
    for seed in configured_seeds + FINAL_SEEDS:
        if seed not in seed_pool:
            seed_pool.append(int(seed))
    while len(seed_pool) < requested:
        seed_pool.append(seed_pool[-1] + 10)
    seeds = seed_pool[:requested]
    targets = [args.dataset] if args.dataset else list(datasets_cfg.keys())
    if args.split_file and len(targets) != 1:
        parser.error('--split-file requires exactly one --dataset')
    out_dir = Path(args.output_dir) if args.output_dir else Path('results')
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / f'baselines_{args.config}.csv'
    all_rows: list[dict] = []
    if args.resume and results_path.exists():
        with open(results_path, newline='', encoding='utf-8') as fh:
            all_rows = list(csv.DictReader(fh))
        print(f'  [resume] loaded {len(all_rows)} saved baseline rows: {results_path}', flush=True)
    for name in targets:
        if name not in datasets_cfg:
            print(f"Warning: '{name}' not in config.")
            continue
        try:
            rows = run_dataset(name, datasets_cfg[name], args.config, model_defaults, eval_cfg, args.baselines, seeds, args.max_tune_seconds, Path(args.split_file) if args.split_file else out_dir / f'splits_{args.config}_{name}.npz', existing_rows=all_rows, checkpoint_path=results_path)
            all_rows = [r for r in all_rows if not (r.get('dataset') == name and r.get('schema') == args.config)] + rows
        except Exception as e:
            import traceback
            print(f'\nFATAL on {name}: {e}')
            traceback.print_exc()
    save_csv(all_rows, results_path)
    if len(targets) > 1 and all_rows:
        print('\n' + '=' * 65)
        print('  Global Summary  (mean over 5 seeds)')
        print('=' * 65)
        for bl in sorted({r['baseline'] for r in all_rows}):
            clf_r = [r for r in all_rows if r['baseline'] == bl and r.get('task') == 'classification' and (not r.get('error'))]
            reg_r = [r for r in all_rows if r['baseline'] == bl and r.get('task') == 'regression' and (not r.get('error'))]
            parts = []
            if clf_r:
                ba = np.mean([r['balanced_accuracy'] for r in clf_r])
                parts.append(f'bacc={ba:.4f}')
            if reg_r:
                rm = np.mean([r['rmse'] for r in reg_r])
                parts.append(f'rmse={rm:.4f}')
            print(f'  {bl:14s}  ' + '  '.join(parts) + f'  ({len(clf_r) + len(reg_r)} folds)')
if __name__ == '__main__':
    main()
