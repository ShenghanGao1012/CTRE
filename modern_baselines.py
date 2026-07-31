from __future__ import annotations
import importlib.util
import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
PROJECT_ROOT = Path(__file__).resolve().parent
GRANDE_ROOT = PROJECT_ROOT / 'baseline_repositories' / 'GRANDE-official-07f7278'
MAX_GRANDE_EPOCHS = 100

def tabm_available() -> bool:
    return importlib.util.find_spec('tabm') is not None

def grande_available() -> bool:
    return (GRANDE_ROOT / 'GRANDE' / 'GRANDE.py').exists() and importlib.util.find_spec('category_encoders') is not None

class TabMEstimator:
    requires_validation = True

    def __init__(self, task: str, n_classes: int, d_block: int=256, n_blocks: int=3, dropout: float=0.1, lr: float=0.002, d_embedding: int=16, k: int=32, weight_decay: float=0.0003, n_bins: int=48, epochs: int=200, batch_size: int=256, patience: int=16, seed: int=0, use_gpu: bool=True) -> None:
        self.task = task
        self.n_classes = int(n_classes)
        self.d_block = int(d_block)
        self.n_blocks = int(n_blocks)
        self.dropout = float(dropout)
        self.lr = float(lr)
        self.d_embedding = int(d_embedding)
        self.k = int(k)
        self.weight_decay = float(weight_decay)
        self.n_bins = int(n_bins)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.patience = int(patience)
        self.seed = int(seed)
        self.device = torch.device('cuda' if use_gpu and torch.cuda.is_available() else 'cpu')
        self.model_ = None

    def _ensemble_outputs(self, x: torch.Tensor) -> torch.Tensor:
        outputs = []
        self.model_.eval()
        with torch.inference_mode():
            for start in range(0, len(x), max(self.batch_size, 512)):
                outputs.append(self.model_(x[start:start + max(self.batch_size, 512)].to(self.device), None).float().cpu())
        return torch.cat(outputs)

    def _validation_loss(self, x_val: torch.Tensor, y_val: torch.Tensor) -> float:
        output = self._ensemble_outputs(x_val)
        if self.task == 'classification':
            probabilities = output.softmax(dim=-1).mean(dim=1).clamp_min(1e-12)
            return float(F.nll_loss(probabilities.log(), y_val.long()).item())
        prediction = output.squeeze(-1).mean(dim=1)
        return float(F.mse_loss(prediction, y_val.float()).item())

    def fit(self, Xtr, ytr, Xval=None, yval=None):
        if Xval is None or yval is None:
            raise ValueError('TabM requires an explicit validation split')
        if not tabm_available():
            raise ImportError('Install the official package with: pip install tabm==0.0.3')
        import rtdl_num_embeddings
        from tabm import TabM
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        x_train = torch.as_tensor(np.asarray(Xtr), dtype=torch.float32)
        x_val = torch.as_tensor(np.asarray(Xval), dtype=torch.float32)
        y_train = torch.as_tensor(np.asarray(ytr))
        y_val_t = torch.as_tensor(np.asarray(yval))
        bins = rtdl_num_embeddings.compute_bins(x_train, n_bins=self.n_bins)
        embeddings = rtdl_num_embeddings.PiecewiseLinearEmbeddings(bins=bins, d_embedding=self.d_embedding, activation=False, version='B')
        d_out = self.n_classes if self.task == 'classification' else 1
        model = TabM.make(n_num_features=x_train.shape[1], d_out=d_out, num_embeddings=embeddings, d_block=self.d_block, n_blocks=self.n_blocks, dropout=self.dropout, k=self.k, arch_type='tabm').to(self.device)
        self.model_ = model
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        best_loss = math.inf
        best_epoch = 0
        best_state = None
        n = len(x_train)
        for epoch in range(1, self.epochs + 1):
            model.train()
            permutation = torch.randperm(n)
            for start in range(0, n, self.batch_size):
                index = permutation[start:start + self.batch_size]
                xb = x_train[index].to(self.device)
                yb = y_train[index].to(self.device)
                output = model(xb, None).float()
                if self.task == 'classification':
                    loss = F.cross_entropy(output.flatten(0, 1), yb.long().repeat_interleave(model.k))
                else:
                    prediction = output.squeeze(-1).flatten(0, 1)
                    target = yb.float().repeat_interleave(model.k)
                    loss = F.mse_loss(prediction, target)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            val_loss = self._validation_loss(x_val, y_val_t)
            improved = val_loss < best_loss - 1e-07
            if improved:
                best_loss = val_loss
                best_epoch = epoch
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            if epoch == 1 or epoch % max(1, self.epochs // 10) == 0 or (improved and epoch <= 5):
                print(f'        [TabM epoch {epoch:>3}/{self.epochs}] val_loss={val_loss:.6f} best={best_loss:.6f}', flush=True)
            if epoch - best_epoch > self.patience:
                print(f'        [TabM] early stop at epoch {epoch}; best_epoch={best_epoch}', flush=True)
                break
        if best_state is None:
            raise RuntimeError('TabM training did not produce a finite checkpoint')
        model.load_state_dict(best_state)
        self.model_ = model.eval()
        return self

    def predict_proba(self, X):
        if self.task != 'classification':
            raise AttributeError('predict_proba is only defined for classification')
        x = torch.as_tensor(np.asarray(X), dtype=torch.float32)
        output = self._ensemble_outputs(x)
        return output.softmax(dim=-1).mean(dim=1).numpy()

    def predict(self, X):
        if self.task == 'classification':
            return self.predict_proba(X).argmax(axis=1)
        x = torch.as_tensor(np.asarray(X), dtype=torch.float32)
        return self._ensemble_outputs(x).squeeze(-1).mean(dim=1).numpy()

def _load_grande_class():
    if not grande_available():
        raise ImportError('Vendored GRANDE source or category-encoders dependency is missing')
    root = str(GRANDE_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    from GRANDE import GRANDE
    return GRANDE

class GRANDEEstimator:
    requires_validation = True

    def __init__(self, task: str, n_classes: int, depth: int=5, n_estimators: int=512, learning_rate_weights: float=0.001, learning_rate_index: float=0.01, dropout: float=0.2, selected_variables: float=0.8, epochs: int=MAX_GRANDE_EPOCHS, batch_size: int=256, patience: int=50, seed: int=0, use_gpu: bool=True) -> None:
        self.task = task
        self.n_classes = int(n_classes)
        self.depth = int(depth)
        self.n_estimators = int(n_estimators)
        self.learning_rate_weights = float(learning_rate_weights)
        self.learning_rate_index = float(learning_rate_index)
        self.dropout = float(dropout)
        self.selected_variables = float(selected_variables)
        self.epochs = min(int(epochs), MAX_GRANDE_EPOCHS)
        self.batch_size = int(batch_size)
        self.patience = int(patience)
        self.seed = int(seed)
        self.use_gpu = bool(use_gpu)
        self.model_ = None

    @staticmethod
    def _frame(X) -> pd.DataFrame:
        array = np.asarray(X, dtype=np.float32)
        return pd.DataFrame(array, columns=[f'f{i}' for i in range(array.shape[1])])

    def fit(self, Xtr, ytr, Xval=None, yval=None):
        if Xval is None or yval is None:
            raise ValueError('GRANDE requires an explicit validation split')
        if self.use_gpu and (not torch.cuda.is_available()):
            raise RuntimeError('GRANDE CUDA run requested but CUDA is unavailable')
        GRANDE = _load_grande_class()
        problem_type = 'regression' if self.task == 'regression' else 'binary' if self.n_classes == 2 else 'multiclass'
        params = {'depth': self.depth, 'n_estimators': self.n_estimators, 'learning_rate_weights': self.learning_rate_weights, 'learning_rate_index': self.learning_rate_index, 'learning_rate_values': 0.05, 'learning_rate_leaf': 0.05, 'learning_rate_embedding': 0.02, 'use_multi_estimator_lr': False, 'temperature': 0.0, 'use_category_embeddings': False, 'embedding_dim_cat': 8, 'use_numeric_embeddings': False, 'embedding_dim_num': 8, 'embedding_threshold': 1, 'loo_cardinality': 10, 'attach_preprocessed_data': False, 'dropout': self.dropout, 'selected_variables': self.selected_variables, 'data_subset_fraction': 1.0, 'bootstrap': False, 'missing_values': False, 'optimizer': 'adam', 'cosine_decay_restarts': False, 'reduce_on_plateau_scheduler': True, 'label_smoothing': 0.0, 'use_class_weights': False, 'focal_loss': False, 'swa': False, 'es_metric': True, 'epochs': self.epochs, 'batch_size': self.batch_size, 'early_stopping_epochs': self.patience, 'use_freq_enc': False, 'use_robust_scale_smoothing': False, 'problem_type': problem_type, 'random_seed': self.seed, 'verbose': 1, 'compile_model': False}
        model = GRANDE(params=params)
        model.fit(X=self._frame(Xtr), y=pd.Series(np.asarray(ytr)), X_val=self._frame(Xval), y_val=pd.Series(np.asarray(yval)))
        self.model_ = model
        return self

    def predict_proba(self, X):
        if self.task != 'classification':
            raise AttributeError('predict_proba is only defined for classification')
        return np.asarray(self.model_.predict_proba(self._frame(X)))

    def predict(self, X):
        if self.task == 'classification':
            return self.predict_proba(X).argmax(axis=1)
        return np.asarray(self.model_.predict(self._frame(X))).reshape(-1)

def make_tabm_factory(task: str, n_classes: int, use_gpu: bool):

    def factory(d_block=256, n_blocks=3, dropout=0.1, lr=0.002, d_embedding=16, seed=0):
        return TabMEstimator(task, n_classes, d_block=d_block, n_blocks=n_blocks, dropout=dropout, lr=lr, d_embedding=d_embedding, seed=seed, use_gpu=use_gpu)
    return factory

def make_grande_factory(task: str, n_classes: int, use_gpu: bool):

    def factory(depth=5, n_estimators=512, learning_rate_weights=0.001, learning_rate_index=0.01, dropout=0.2, selected_variables=0.8, seed=0):
        return GRANDEEstimator(task, n_classes, depth=depth, n_estimators=n_estimators, learning_rate_weights=learning_rate_weights, learning_rate_index=learning_rate_index, dropout=dropout, selected_variables=selected_variables, seed=seed, use_gpu=use_gpu)
    return factory

def suggest_tabm(trial, task):
    return {'d_block': trial.suggest_categorical('d_block', [128, 256, 512]), 'n_blocks': trial.suggest_int('n_blocks', 2, 4), 'dropout': trial.suggest_float('dropout', 0.0, 0.3), 'lr': trial.suggest_float('lr', 0.0003, 0.003, log=True), 'd_embedding': trial.suggest_categorical('d_embedding', [8, 16])}

def suggest_grande(trial, task):
    return {'depth': trial.suggest_int('depth', 4, 6), 'n_estimators': trial.suggest_categorical('n_estimators', [256, 512, 1024]), 'learning_rate_weights': trial.suggest_float('learning_rate_weights', 0.0003, 0.003, log=True), 'learning_rate_index': trial.suggest_float('learning_rate_index', 0.003, 0.03, log=True), 'dropout': trial.suggest_float('dropout', 0.0, 0.3), 'selected_variables': trial.suggest_float('selected_variables', 0.5, 1.0)}
