from __future__ import annotations
import argparse
import time
from typing import Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from ctre import CTRE, CTREConfig

def make_loader(x_num: Optional[torch.Tensor], x_cat: Optional[torch.Tensor], y: torch.Tensor, batch_size: int, shuffle: bool=True) -> DataLoader:
    parts = [t for t in [x_num, x_cat, y] if t is not None]
    ds = TensorDataset(*parts)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)

def unpack_batch(batch: list[torch.Tensor], has_num: bool, has_cat: bool) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
    idx = 0
    x_num = batch[idx] if has_num else None
    if has_num:
        idx += 1
    x_cat = batch[idx] if has_cat else None
    if has_cat:
        idx += 1
    y = batch[idx]
    return (x_num, x_cat, y)

def pretrain(model: CTRE, x_num: Optional[torch.Tensor], x_cat: Optional[torch.Tensor], epochs: int=50, lr: float=0.001, batch_size: int=256, device: torch.device=torch.device('cpu'), verbose: bool=True) -> list[float]:
    cfg = model.cfg
    has_num = x_num is not None
    has_cat = x_cat is not None
    n = (x_num if has_num else x_cat).shape[0]
    y_dummy = torch.zeros(n)
    loader = make_loader(x_num, x_cat, y_dummy, batch_size, shuffle=True)
    params = list(model.tokenizer.parameters()) + list(model.encoder.parameters()) + list(model.decoder.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    losses: list[float] = []
    for epoch in range(1, epochs + 1):
        model.train()
        total, n_b = (0.0, 0)
        for batch in loader:
            xn, xc, _ = unpack_batch(batch, has_num, has_cat)
            xn = xn.to(device) if xn is not None else None
            xc = xc.to(device) if xc is not None else None
            opt.zero_grad(set_to_none=True)
            l_mfm, l_con = model.pretrain_step(xn, xc)
            loss = l_mfm + cfg.lambda_con * l_con
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            total += loss.item()
            n_b += 1
        sched.step()
        avg = total / max(n_b, 1)
        losses.append(avg)
        if verbose and (epoch % max(1, epochs // 10) == 0 or epoch == 1):
            print(f'  [Pretrain] epoch {epoch:>4}/{epochs}  loss={avg:.4f}')
    return losses

@torch.no_grad()
def evaluate(model: CTRE, x_num: Optional[torch.Tensor], x_cat: Optional[torch.Tensor], y: torch.Tensor, batch_size: int=512, device: torch.device=torch.device('cpu')) -> dict[str, float]:
    model.eval()
    cfg = model.cfg
    has_num = x_num is not None
    has_cat = x_cat is not None
    loader = make_loader(x_num, x_cat, y, batch_size, shuffle=False)
    all_pred: list[torch.Tensor] = []
    all_y: list[torch.Tensor] = []
    for batch in loader:
        xn, xc, yb = unpack_batch(batch, has_num, has_cat)
        xn = xn.to(device) if xn is not None else None
        xc = xc.to(device) if xc is not None else None
        if cfg.task == 'classification':
            preds = model.predict_class(xn, xc)
        else:
            preds = model.forward(xn, xc)
        all_pred.append(preds.cpu())
        all_y.append(yb.cpu())
    preds_all = torch.cat(all_pred)
    y_all = torch.cat(all_y)
    if cfg.task == 'classification':
        acc = (preds_all == y_all.long()).float().mean().item()
        return {'accuracy': acc}
    else:
        rmse = ((preds_all - y_all.float()) ** 2).mean().sqrt().item()
        return {'rmse': rmse}

def train_ctre(cfg: CTREConfig, x_num_train: Optional[torch.Tensor], x_cat_train: Optional[torch.Tensor], y_train: torch.Tensor, x_num_val: Optional[torch.Tensor]=None, x_cat_val: Optional[torch.Tensor]=None, y_val: Optional[torch.Tensor]=None, x_num_test: Optional[torch.Tensor]=None, x_cat_test: Optional[torch.Tensor]=None, y_test: Optional[torch.Tensor]=None, pretrain_epochs: int=100, ensemble_base_epochs: int=50, lr_pretrain: float=0.001, lr_base: float=0.001, batch_size: int=256, device: Optional[torch.device]=None, verbose: bool=True) -> CTRE:
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CTRE(cfg).to(device)

    def to_dev(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        return t.to(device) if t is not None else None
    xn_tr = to_dev(x_num_train)
    xc_tr = to_dev(x_cat_train)
    y_tr = y_train.to(device)
    xn_val = to_dev(x_num_val)
    xc_val = to_dev(x_cat_val)
    y_v = y_val.to(device) if y_val is not None else None
    if verbose:
        n_params = sum((p.numel() for p in model.parameters()))
        print(f'\nCTRE  params={n_params:,}  device={device}')
        print('=' * 60)
    if verbose:
        print('Step 1: Fitting standardization statistics')
    model.fit(xn_tr)
    if verbose:
        print('Step 2: Self-supervised pretraining (MFM + consistency)')
    t0 = time.time()
    pretrain(model, xn_tr, xc_tr, pretrain_epochs, lr_pretrain, batch_size, device, verbose)
    if verbose:
        print(f'  Done in {time.time() - t0:.1f}s')
    if verbose:
        print('Step 3: Building Contextual Rotation Forest')
    t0 = time.time()
    model.build_ensemble(xn_tr, xc_tr, y_tr, val_x_num=xn_val, val_x_cat=xc_val, val_y=y_v, base_learner_epochs=ensemble_base_epochs, base_learner_lr=lr_base)
    if verbose:
        print(f'  Done in {time.time() - t0:.1f}s')
        w = model.ensemble_weights
        if w is not None:
            print(f'  Ensemble weights: {w.cpu().numpy().round(3)}')
    if y_test is not None:
        xn_te = to_dev(x_num_test)
        xc_te = to_dev(x_cat_test)
        y_te = y_test.to(device)
        metrics = evaluate(model, xn_te, xc_te, y_te, batch_size, device)
        if verbose:
            kv = '  '.join((f'{k}={v:.4f}' for k, v in metrics.items()))
            print(f'Test  {kv}')
    return model

def demo_classification() -> None:
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    print('\n=== Classification Demo ===')
    X, y = make_classification(n_samples=2000, n_features=20, n_informative=10, n_redundant=5, random_state=42)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    X_tr, X_val, y_tr, y_val = train_test_split(X_tr, y_tr, test_size=0.15, random_state=42)
    to_t = lambda a: torch.tensor(a, dtype=torch.float32)
    cfg = CTREConfig(num_numerical=20, cat_cardinalities=[], token_dim=64, n_heads=4, n_layers=3, task='classification', n_classes=2, mask_ratio=0.3, lambda_con=0.5, n_members=8, group_size=4, pca_variance_threshold=1.0, grouping_eta=0.3, grouping_tau=1.0, lambda_reuse=0.5, use_val_weights=True)
    train_ctre(cfg, x_num_train=to_t(X_tr), x_cat_train=None, y_train=torch.tensor(y_tr), x_num_val=to_t(X_val), x_cat_val=None, y_val=torch.tensor(y_val), x_num_test=to_t(X_te), x_cat_test=None, y_test=torch.tensor(y_te), pretrain_epochs=50, ensemble_base_epochs=50)

def demo_regression() -> None:
    from sklearn.datasets import make_regression
    from sklearn.model_selection import train_test_split
    print('\n=== Regression Demo ===')
    X, y = make_regression(n_samples=2000, n_features=20, n_informative=10, random_state=42)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    X_tr, X_val, y_tr, y_val = train_test_split(X_tr, y_tr, test_size=0.15, random_state=42)
    y_mean, y_std = (y_tr.mean(), y_tr.std() + 1e-08)
    y_tr = (y_tr - y_mean) / y_std
    y_val = (y_val - y_mean) / y_std
    y_te = (y_te - y_mean) / y_std
    to_t = lambda a: torch.tensor(a, dtype=torch.float32)
    cfg = CTREConfig(num_numerical=20, cat_cardinalities=[], token_dim=64, n_heads=4, n_layers=3, task='regression', n_classes=1, mask_ratio=0.3, lambda_con=0.5, n_members=8, group_size=4, pca_variance_threshold=1.0, grouping_eta=0.3, grouping_tau=1.0, lambda_reuse=0.5, use_val_weights=True)
    train_ctre(cfg, x_num_train=to_t(X_tr), x_cat_train=None, y_train=to_t(y_tr), x_num_val=to_t(X_val), x_cat_val=None, y_val=to_t(y_val), x_num_test=to_t(X_te), x_cat_test=None, y_test=to_t(y_te), pretrain_epochs=50, ensemble_base_epochs=50)
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=['classification', 'regression', 'both'], default='both')
    args = parser.parse_args()
    if args.task in ('classification', 'both'):
        demo_classification()
    if args.task in ('regression', 'both'):
        demo_regression()
