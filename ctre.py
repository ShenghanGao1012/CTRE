from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Literal, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

@dataclass
class CTREConfig:
    num_numerical: int = 0
    cat_cardinalities: list[int] = field(default_factory=list)
    token_dim: int = 64
    n_heads: int = 4
    n_layers: int = 3
    ffn_factor: float = 4.0
    dropout: float = 0.1
    attn_dropout: float = 0.0
    task: Literal['classification', 'regression'] = 'classification'
    n_classes: int = 2
    use_class_balanced_loss: bool = False
    mask_ratio: float = 0.3
    lambda_con: float = 0.5
    n_members: int = 10
    group_size: int = 3
    pca_variance_threshold: float = 1.0
    pca_min_components: int = 1
    grouping_eta: float = 0.3
    grouping_tau: float = 1.0
    lambda_reuse: float = 0.5
    use_val_weights: bool = True
    ensemble_temperature: float = 1.0
    use_group_reencoding: bool = False

    @property
    def n_features(self) -> int:
        return self.num_numerical + len(self.cat_cardinalities)

class NumericalTokenizer(nn.Module):

    def __init__(self, n_features: int, token_dim: int) -> None:
        super().__init__()
        self.register_buffer('feature_mean', torch.zeros(n_features))
        self.register_buffer('feature_std', torch.ones(n_features))
        self.weight = nn.Parameter(torch.empty(n_features, token_dim))
        self.bias = nn.Parameter(torch.zeros(n_features, token_dim))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    @torch.no_grad()
    def fit(self, x: Tensor) -> 'NumericalTokenizer':
        mean = x.mean(0)
        if x.shape[0] >= 2:
            std = x.std(0, unbiased=True)
        else:
            std = torch.zeros_like(mean)
        self.feature_mean.copy_(mean)
        self.feature_std.copy_(std.clamp(min=1e-06))
        return self

    def forward(self, x: Tensor) -> Tensor:
        x_std = (x - self.feature_mean) / (self.feature_std + 1e-06)
        return x_std.unsqueeze(-1) * self.weight + self.bias

class CategoricalTokenizer(nn.Module):

    def __init__(self, cardinalities: list[int], token_dim: int) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList([nn.Embedding(c, token_dim) for c in cardinalities])

    def forward(self, x: Tensor) -> Tensor:
        return torch.stack([emb(x[:, j]) for j, emb in enumerate(self.embeddings)], dim=1)

class FeatureTokenizer(nn.Module):

    def __init__(self, cfg: CTREConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d, h = (cfg.n_features, cfg.token_dim)
        self.num_tok: Optional[NumericalTokenizer] = NumericalTokenizer(cfg.num_numerical, h) if cfg.num_numerical > 0 else None
        self.cat_tok: Optional[CategoricalTokenizer] = CategoricalTokenizer(cfg.cat_cardinalities, h) if cfg.cat_cardinalities else None
        self.col_embedding = nn.Parameter(torch.empty(d, h))
        self.mask_embedding = nn.Parameter(torch.empty(d, h))
        nn.init.normal_(self.col_embedding, std=0.02)
        nn.init.normal_(self.mask_embedding, std=0.02)

    def fit(self, x_num: Optional[Tensor]) -> 'FeatureTokenizer':
        if self.num_tok is not None and x_num is not None:
            self.num_tok.fit(x_num)
        return self

    def forward(self, x_num: Optional[Tensor], x_cat: Optional[Tensor], mask: Optional[Tensor]=None) -> Tensor:
        parts: list[Tensor] = []
        if self.num_tok is not None and x_num is not None:
            parts.append(self.num_tok(x_num))
        if self.cat_tok is not None and x_cat is not None:
            parts.append(self.cat_tok(x_cat))
        tokens = torch.cat(parts, dim=1) + self.col_embedding
        if mask is not None:
            m_plus_e = (self.mask_embedding + self.col_embedding).unsqueeze(0).expand_as(tokens)
            tokens = torch.where(mask.unsqueeze(-1), m_plus_e, tokens)
        return tokens

class TransformerBlock(nn.Module):

    def __init__(self, token_dim: int, n_heads: int, ffn_factor: float, dropout: float, attn_dropout: float) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(token_dim, n_heads, dropout=attn_dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(token_dim)
        ffn_dim = int(token_dim * ffn_factor)
        self.ffn = nn.Sequential(nn.Linear(token_dim, ffn_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn_dim, token_dim))
        self.norm2 = nn.LayerNorm(token_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor, return_attn: bool=False) -> Tensor | tuple[Tensor, Tensor]:
        attn_out, attn_w = self.attn(x, x, x, need_weights=return_attn, average_attn_weights=not return_attn)
        x = self.norm1(x + self.drop(attn_out))
        x = self.norm2(x + self.drop(self.ffn(x)))
        if return_attn:
            return (x, attn_w)
        return x

class TransformerEncoder(nn.Module):

    def __init__(self, cfg: CTREConfig) -> None:
        super().__init__()
        self.layers = nn.ModuleList([TransformerBlock(cfg.token_dim, cfg.n_heads, cfg.ffn_factor, cfg.dropout, cfg.attn_dropout) for _ in range(cfg.n_layers)])

    def forward(self, tokens: Tensor, return_attn: bool=False) -> Tensor | tuple[Tensor, list[Tensor]]:
        attn_list: list[Tensor] = []
        for layer in self.layers:
            if return_attn:
                tokens, attn_w = layer(tokens, return_attn=True)
                attn_list.append(attn_w)
            else:
                tokens = layer(tokens)
        return (tokens, attn_list) if return_attn else tokens

class FeatureDecoder(nn.Module):

    def __init__(self, cfg: CTREConfig) -> None:
        super().__init__()
        self.cfg = cfg
        h = cfg.token_dim
        if cfg.num_numerical > 0:
            self.num_a = nn.Parameter(torch.empty(cfg.num_numerical, h))
            self.num_c = nn.Parameter(torch.zeros(cfg.num_numerical))
            nn.init.kaiming_uniform_(self.num_a, a=math.sqrt(5))
        else:
            self.num_a = self.num_c = None
        self.cat_heads: Optional[nn.ModuleList] = nn.ModuleList([nn.Linear(h, c) for c in cfg.cat_cardinalities]) if cfg.cat_cardinalities else None

    def forward(self, H_tilde: Tensor) -> tuple[Optional[Tensor], Optional[list[Tensor]]]:
        n_num = self.cfg.num_numerical
        x_num_hat: Optional[Tensor] = None
        if self.num_a is not None:
            x_num_hat = (H_tilde[:, :n_num, :] * self.num_a).sum(-1) + self.num_c
        x_cat_logits: Optional[list[Tensor]] = None
        if self.cat_heads is not None:
            cat_tok = H_tilde[:, n_num:, :]
            x_cat_logits = [head(cat_tok[:, j, :]) for j, head in enumerate(self.cat_heads)]
        return (x_num_hat, x_cat_logits)

def masked_reconstruction_loss(x_num: Optional[Tensor], x_cat: Optional[Tensor], x_num_hat: Optional[Tensor], x_cat_logits: Optional[list[Tensor]], mask: Tensor, n_num: int, device: torch.device) -> Tensor:
    B = mask.shape[0]
    total = torch.tensor(0.0, device=device)
    if x_num is not None and x_num_hat is not None:
        mask_num = mask[:, :n_num]
        if mask_num.any():
            per_pos = F.huber_loss(x_num_hat, x_num, reduction='none')
            total = total + per_pos[mask_num].sum()
    if x_cat is not None and x_cat_logits is not None:
        for j, logits in enumerate(x_cat_logits):
            mask_j = mask[:, n_num + j]
            if mask_j.any():
                per_pos = F.cross_entropy(logits, x_cat[:, j], reduction='none')
                total = total + per_pos[mask_j].sum()
    return total / B

class GroupPCA(nn.Module):

    def __init__(self, input_dim: int, variance_threshold: float=1.0, min_components: int=1) -> None:
        super().__init__()
        self.variance_threshold = variance_threshold
        self.min_components = min_components
        self.register_buffer('mean_', torch.zeros(input_dim))
        self.register_buffer('components_', torch.eye(1, input_dim))
        self.register_buffer('_n_comp', torch.tensor(1))

    @property
    def n_components(self) -> int:
        return int(self._n_comp.item())

    @torch.no_grad()
    def fit(self, U: Tensor) -> 'GroupPCA':
        n, d_in = U.shape
        mean = U.mean(0)
        U_c = U - mean
        _, S, Vh = torch.linalg.svd(U_c, full_matrices=False)
        n_svd = Vh.shape[0]
        if self.variance_threshold >= 1.0:
            if n_svd < d_in:
                extra = d_in - n_svd
                R = torch.randn(extra, d_in, device=U.device, dtype=U.dtype)
                R = R - R @ Vh.T @ Vh
                Q, _ = torch.linalg.qr(R.T)
                extra_Vh = Q.T
                norms = extra_Vh.norm(dim=1, keepdim=True).clamp(min=1e-10)
                Vh = torch.cat([Vh, extra_Vh / norms], dim=0)
            n_comp = d_in
        else:
            ev = S ** 2
            cumvar = ev.cumsum(0) / (ev.sum() + 1e-10)
            n_comp = max(self.min_components, int((cumvar < self.variance_threshold).sum().item()) + 1)
            n_comp = min(n_comp, n_svd)
        self.mean_ = mean
        self.components_ = Vh[:n_comp]
        self._n_comp = torch.tensor(n_comp, device=U.device)
        return self

    def transform(self, U: Tensor) -> Tensor:
        return (U - self.mean_) @ self.components_.T

    def forward(self, U: Tensor) -> Tensor:
        return self.transform(U)

def _kaiming_bound(fan_in: int, a: float=math.sqrt(5)) -> float:
    std = math.sqrt(2.0 / (fan_in * (1 + a ** 2)))
    return math.sqrt(3.0) * std

class BatchedBaseLearners(nn.Module):

    def __init__(self, n_members: int, input_dims: list[int], output_dim: int, hidden_dim: int=128, dropout: float=0.1) -> None:
        super().__init__()
        B = n_members
        m = max(input_dims)
        h = hidden_dim
        h2 = hidden_dim // 2
        self.B, self.output_dim = (B, output_dim)
        self.input_dims = input_dims
        self.max_input_dim = m
        self.W1 = nn.Parameter(torch.empty(B, m, h))
        self.b1 = nn.Parameter(torch.zeros(B, 1, h))
        self.W2 = nn.Parameter(torch.empty(B, h, h2))
        self.b2 = nn.Parameter(torch.zeros(B, 1, h2))
        self.W3 = nn.Parameter(torch.empty(B, h2, output_dim))
        self.b3 = nn.Parameter(torch.zeros(B, 1, output_dim))
        self.ln1_w = nn.Parameter(torch.ones(B, 1, h))
        self.ln1_b = nn.Parameter(torch.zeros(B, 1, h))
        self.drop = nn.Dropout(dropout)
        for b, d_b in enumerate(input_dims):
            bound_b = _kaiming_bound(d_b)
            nn.init.uniform_(self.W1[b, :d_b, :], -bound_b, bound_b)
            if d_b < m:
                nn.init.zeros_(self.W1[b, d_b:, :])
        nn.init.uniform_(self.W2, -_kaiming_bound(h), _kaiming_bound(h))
        nn.init.uniform_(self.W3, -_kaiming_bound(h2), _kaiming_bound(h2))
        self.register_buffer('pad_mask', torch.stack([torch.cat([torch.ones(d, dtype=torch.bool), torch.zeros(m - d, dtype=torch.bool)]) for d in input_dims]))
        self.register_buffer('_hidden_dim', torch.tensor(hidden_dim))

    @staticmethod
    def _layer_norm(x: Tensor, w: Tensor, b: Tensor) -> Tensor:
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, keepdim=True, unbiased=False)
        return (x - mean) / (var + 1e-05).sqrt() * w + b

    def forward(self, z: Tensor) -> Tensor:
        z = z * self.pad_mask.unsqueeze(1).to(dtype=z.dtype)
        h = torch.bmm(z, self.W1) + self.b1
        h = self._layer_norm(h, self.ln1_w, self.ln1_b)
        h = F.gelu(h)
        h = self.drop(h)
        h = torch.bmm(h, self.W2) + self.b2
        h = F.gelu(h)
        return torch.bmm(h, self.W3) + self.b3

def _build_partition(W_b: Tensor, d: int, q: int, eta: float, tau: float, device: torch.device) -> list[list[int]]:
    unassigned = list(range(d))
    groups: list[list[int]] = []
    while unassigned:
        ai = torch.randint(len(unassigned), (1,), device=device).item()
        anchor = unassigned[ai]
        G = [anchor]
        unassigned.remove(anchor)
        while len(G) < q and unassigned:
            G_t = torch.tensor(G, device=device, dtype=torch.long)
            cand_t = torch.tensor(unassigned, device=device, dtype=torch.long)
            n_c = len(unassigned)
            affinities = W_b[G_t][:, cand_t].mean(0)
            uniform = torch.ones(n_c, device=device) / n_c
            guided = torch.softmax(affinities / tau, dim=0)
            prob = eta * uniform + (1 - eta) * guided
            ci = torch.multinomial(prob, 1).item()
            chosen = unassigned[ci]
            G.append(chosen)
            unassigned.remove(chosen)
        groups.append(sorted(G))
    return groups

class CTRE(nn.Module):

    def __init__(self, cfg: CTREConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tokenizer = FeatureTokenizer(cfg)
        self.encoder = TransformerEncoder(cfg)
        self.decoder = FeatureDecoder(cfg)
        d, B = (cfg.n_features, cfg.n_members)
        self.pca_modules: nn.ModuleList = nn.ModuleList()
        self.register_buffer('_affinity_W', torch.zeros(d, d))
        self.register_buffer('_ens_weights', torch.ones(B) / B)
        self.register_buffer('_group_data', torch.full((B, 1, 1), -1, dtype=torch.long))
        self.register_buffer('_n_groups', torch.zeros(B, dtype=torch.long))
        self.register_buffer('_built', torch.tensor(False))
        self.batched_learners: Optional[BatchedBaseLearners] = None
        self.groups_per_member: list[list[list[int]]] = []
        self.pcas_per_member: list[list[GroupPCA]] = []
        self.output_dim = cfg.n_classes if cfg.task == 'classification' else 1

    @property
    def ensemble_weights(self) -> Tensor:
        return self._ens_weights

    @property
    def affinity_W(self) -> Tensor:
        return self._affinity_W

    @property
    def _ensemble_built(self) -> bool:
        return bool(self._built.item())

    def fit(self, x_num: Optional[Tensor]) -> 'CTRE':
        self.tokenizer.fit(x_num)
        return self

    def encode(self, x_num: Optional[Tensor], x_cat: Optional[Tensor], mask: Optional[Tensor]=None, return_attn: bool=False) -> Tensor | tuple[Tensor, list[Tensor]]:
        tokens = self.tokenizer(x_num, x_cat, mask)
        return self.encoder(tokens, return_attn=return_attn)

    def pretrain_step(self, x_num: Optional[Tensor], x_cat: Optional[Tensor]) -> tuple[Tensor, Tensor]:
        B_batch = (x_num if x_num is not None else x_cat).shape[0]
        d = self.cfg.n_features
        device = next(self.parameters()).device

        def rnd_mask() -> Tensor:
            n_mask = max(1, int(d * self.cfg.mask_ratio))
            m = torch.zeros(B_batch, d, dtype=torch.bool, device=device)
            for i in range(B_batch):
                m[i, torch.randperm(d, device=device)[:n_mask]] = True
            return m
        mask_a = rnd_mask()
        mask_b = rnd_mask()
        H_a = self.encode(x_num, x_cat, mask_a)
        x_num_hat, x_cat_logits = self.decoder(H_a)
        loss_mfm = masked_reconstruction_loss(x_num, x_cat, x_num_hat, x_cat_logits, mask_a, self.cfg.num_numerical, device)
        H_b = self.encode(x_num, x_cat, mask_b)
        s_a = H_a.mean(dim=1)
        s_b = H_b.mean(dim=1)
        loss_con = (1 - F.cosine_similarity(s_a, s_b, dim=-1)).mean()
        return (loss_mfm, loss_con)

    @torch.no_grad()
    def compute_affinity_matrix(self, x_num: Optional[Tensor], x_cat: Optional[Tensor], batch_size: int=512) -> Tensor:
        self.eval()
        device = next(self.parameters()).device
        d = self.cfg.n_features
        L, M = (self.cfg.n_layers, self.cfg.n_heads)
        n_total = (x_num if x_num is not None else x_cat).shape[0]
        A_sum = torch.zeros(d, d, device=device)
        count = 0
        for start in range(0, n_total, batch_size):
            sl = slice(start, start + batch_size)
            xn = x_num[sl] if x_num is not None else None
            xc = x_cat[sl] if x_cat is not None else None
            bs = (xn if xn is not None else xc).shape[0]
            _, attn_list = self.encode(xn, xc, return_attn=True)
            for attn_w in attn_list:
                A_sum += attn_w.sum(0).sum(0)
            count += bs
        A_bar = A_sum / (count * L * M)
        return 0.5 * (A_bar + A_bar.T)

    def build_ensemble(self, x_num: Optional[Tensor], x_cat: Optional[Tensor], y: Tensor, val_x_num: Optional[Tensor]=None, val_x_cat: Optional[Tensor]=None, val_y: Optional[Tensor]=None, encode_batch_size: int=512, base_learner_hidden: int=128, base_learner_epochs: int=50, base_learner_lr: float=0.001, base_learner_batch: int=0, verbose: bool=False) -> None:
        device = next(self.parameters()).device
        cfg = self.cfg
        d, q = (cfg.n_features, cfg.group_size)
        B_mem = cfg.n_members
        class_weights: Optional[Tensor] = None
        if cfg.task == 'classification' and cfg.use_class_balanced_loss:
            counts = torch.bincount(y.long(), minlength=cfg.n_classes).float()
            if torch.any(counts == 0):
                raise ValueError('Every configured class must occur in the training fold when using class-balanced loss')
            class_weights = y.numel() / (cfg.n_classes * counts)
            class_weights = class_weights.to(device=device)
            if verbose:
                weights_text = ', '.join((f'{v:.4f}' for v in class_weights.detach().cpu().tolist()))
                print(f'    [Ensemble] train-only class weights: [{weights_text}]', flush=True)
        if verbose:
            print('    [Ensemble] affinity matrix', flush=True)
        W = self.compute_affinity_matrix(x_num, x_cat, batch_size=encode_batch_size)
        if verbose:
            print('    [Ensemble] encode train/validation', flush=True)
        n = (x_num if x_num is not None else x_cat).shape[0]
        H_train = self._encode_all(x_num, x_cat, n, encode_batch_size, device)
        H_val: Optional[Tensor] = None
        if val_x_num is not None or val_x_cat is not None:
            n_val = (val_x_num if val_x_num is not None else val_x_cat).shape[0]
            H_val = self._encode_all(val_x_num, val_x_cat, n_val, encode_batch_size, device)
        co_group_freq = torch.zeros(d, d, device=device)
        all_groups: list[list[list[int]]] = []
        all_member_pcas: list[list[GroupPCA]] = []
        z_train_per_member: list[Tensor] = []
        z_val_per_member: list[Tensor] = []
        for b in range(B_mem):
            if verbose:
                print(f'    [Ensemble] member {b + 1:>2}/{B_mem}: grouping + PCA', flush=True)
            W_b = W - cfg.lambda_reuse * co_group_freq / b if b > 0 else W.clone()
            groups = _build_partition(W_b, d, q, cfg.grouping_eta, cfg.grouping_tau, device)
            all_groups.append(groups)
            for grp in groups:
                if len(grp) > 1:
                    g_t = torch.tensor(grp, device=device, dtype=torch.long)
                    jj, kk = torch.meshgrid(g_t, g_t, indexing='ij')
                    diff_mask = jj != kk
                    co_group_freq[jj[diff_mask], kk[diff_mask]] += 1
            member_pcas: list[GroupPCA] = []
            z_b_tr_parts: list[Tensor] = []
            z_b_val_parts: list[Tensor] = []
            for grp in groups:
                grp_t = torch.tensor(grp, device=device, dtype=torch.long)
                U_train = self._group_U(H_train, grp_t, x_num, x_cat, n, cfg)
                pca = GroupPCA(U_train.shape[1], cfg.pca_variance_threshold, cfg.pca_min_components).to(device)
                pca.fit(U_train)
                member_pcas.append(pca)
                with torch.no_grad():
                    z_b_tr_parts.append(pca(U_train))
                    if H_val is not None:
                        U_val = self._group_U(H_val, grp_t, val_x_num, val_x_cat, n_val, cfg)
                        z_b_val_parts.append(pca(U_val))
            all_member_pcas.append(member_pcas)
            z_train_per_member.append(torch.cat(z_b_tr_parts, dim=1))
            if z_b_val_parts:
                z_val_per_member.append(torch.cat(z_b_val_parts, dim=1))
        input_dims = [z.shape[1] for z in z_train_per_member]
        max_dim = max(input_dims)

        def pad_stack(lst: list[Tensor]) -> Tensor:
            return torch.stack([F.pad(z, (0, max_dim - z.shape[1])) for z in lst])
        z_tr_b = pad_stack(z_train_per_member).detach()
        z_val_b = pad_stack(z_val_per_member).detach() if z_val_per_member else None
        self.batched_learners = BatchedBaseLearners(B_mem, input_dims, self.output_dim, base_learner_hidden).to(device)
        if verbose:
            print(f'    [Ensemble] train {B_mem} batched base learners', flush=True)
        self._train_batched(self.batched_learners, z_tr_b, y, base_learner_epochs, base_learner_lr, base_learner_batch, class_weights=class_weights, verbose=verbose)
        if cfg.use_val_weights and z_val_b is not None and (val_y is not None):
            with torch.no_grad():
                self.batched_learners.eval()
                logits_all = self.batched_learners(z_val_b)
                val_losses = torch.stack([F.cross_entropy(logits_all[b], val_y.long(), weight=class_weights) if cfg.task == 'classification' else F.mse_loss(logits_all[b].squeeze(-1), val_y.float()) for b in range(B_mem)])
            ens_w = F.softmax(-val_losses / cfg.ensemble_temperature, dim=0)
        else:
            ens_w = torch.full((B_mem,), 1.0 / B_mem, device=device)
        if verbose:
            print('    [Ensemble] weights ready', flush=True)
        self.eval()
        self.pca_modules = nn.ModuleList([nn.ModuleList(mp) for mp in all_member_pcas])
        max_K = max((len(g) for g in all_groups))
        max_q = max((len(grp) for gs in all_groups for grp in gs))
        gd = torch.full((B_mem, max_K, max_q), -1, dtype=torch.long, device=device)
        for b, gs in enumerate(all_groups):
            for k, grp in enumerate(gs):
                gd[b, k, :len(grp)] = torch.tensor(grp, dtype=torch.long, device=device)
        self.register_buffer('_group_data', gd)
        self.register_buffer('_n_groups', torch.tensor([len(g) for g in all_groups], dtype=torch.long, device=device))
        self._affinity_W.copy_(W)
        self._ens_weights.copy_(ens_w)
        self._built.fill_(True)
        self._rebuild_python_state()

    @torch.no_grad()
    def _encode_all(self, x_num: Optional[Tensor], x_cat: Optional[Tensor], n: int, batch_size: int, device: torch.device) -> Tensor:
        out: list[Tensor] = []
        for start in range(0, n, batch_size):
            sl = slice(start, start + batch_size)
            xn = x_num[sl] if x_num is not None else None
            xc = x_cat[sl] if x_cat is not None else None
            out.append(self.encode(xn, xc))
        return torch.cat(out, dim=0)

    def _group_U(self, H: Tensor, grp_t: Tensor, x_num: Optional[Tensor], x_cat: Optional[Tensor], n: int, cfg: CTREConfig) -> Tensor:
        if cfg.use_group_reencoding:
            T0_grp = self.tokenizer(x_num, x_cat)[:, grp_t, :]
            with torch.no_grad():
                H_grp = self.encoder(T0_grp)
            return H_grp.reshape(n, -1)
        return H[:, grp_t, :].reshape(n, -1)

    def _rebuild_python_state(self) -> None:
        B_mem = self.cfg.n_members
        self.groups_per_member = []
        for b in range(B_mem):
            n_k = int(self._n_groups[b].item())
            gs: list[list[int]] = []
            for k in range(n_k):
                grp = [int(self._group_data[b, k, j].item()) for j in range(self._group_data.shape[2]) if self._group_data[b, k, j].item() != -1]
                gs.append(grp)
            self.groups_per_member.append(gs)
        if len(self.pca_modules) == B_mem:
            self.pcas_per_member = [list(self.pca_modules[b]) for b in range(B_mem)]

    def load_state_dict(self, state_dict, strict: bool=True, assign: bool=False):
        cfg = self.cfg
        gd = state_dict.get('_group_data')
        ng = state_dict.get('_n_groups')
        try:
            _model_dev = next(self.parameters()).device
        except StopIteration:
            _model_dev = torch.device('cpu')
        if gd is not None:
            self.register_buffer('_group_data', torch.zeros(gd.shape, dtype=gd.dtype, device=_model_dev))
        if ng is not None:
            self.register_buffer('_n_groups', torch.zeros(ng.shape, dtype=ng.dtype, device=_model_dev))
        if gd is not None and ng is not None:
            pca_list: list[nn.ModuleList] = []
            B_mem = cfg.n_members
            for b in range(B_mem):
                n_k = int(ng[b].item())
                member_list: list[GroupPCA] = []
                for k in range(n_k):
                    grp = [int(gd[b, k, j].item()) for j in range(gd.shape[2]) if gd[b, k, j].item() != -1]
                    input_dim = len(grp) * cfg.token_dim
                    comp_key = f'pca_modules.{b}.{k}.components_'
                    ncomp_key = f'pca_modules.{b}.{k}._n_comp'
                    pca = GroupPCA(input_dim, cfg.pca_variance_threshold, cfg.pca_min_components)
                    if comp_key in state_dict:
                        n_comp = state_dict[comp_key].shape[0]
                        pca.components_ = torch.zeros(n_comp, input_dim)
                    if ncomp_key in state_dict:
                        pca._n_comp = state_dict[ncomp_key].clone()
                    member_list.append(pca)
                pca_list.append(nn.ModuleList(member_list))
            self.pca_modules = nn.ModuleList(pca_list)
        bl_w1 = state_dict.get('batched_learners.W1')
        bl_w3 = state_dict.get('batched_learners.W3')
        bl_pad = state_dict.get('batched_learners.pad_mask')
        bl_hd = state_dict.get('batched_learners._hidden_dim')
        if bl_w1 is not None and bl_w3 is not None:
            B_save, _max_dim, _hidden = bl_w1.shape
            _, _h2, _output_dim = bl_w3.shape
            hidden_dim = int(bl_hd.item()) if bl_hd is not None else _hidden
            input_dims = [int(row.sum().item()) for row in bl_pad] if bl_pad is not None else [_max_dim] * B_save
            self.batched_learners = BatchedBaseLearners(B_save, input_dims, _output_dim, hidden_dim=hidden_dim)
        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        try:
            model_device = next(self.tokenizer.parameters()).device
            if len(self.pca_modules) > 0:
                self.pca_modules.to(model_device)
            if self.batched_learners is not None:
                self.batched_learners.to(model_device)
                self.batched_learners.eval()
        except StopIteration:
            pass
        if self._built.item():
            self._rebuild_python_state()
            self.eval()
        return result

    def _train_batched(self, learners: BatchedBaseLearners, z: Tensor, y: Tensor, epochs: int, lr: float, batch_size: int, class_weights: Optional[Tensor]=None, verbose: bool=False) -> None:
        B_mem, n, _ = z.shape
        learners.train()
        opt = torch.optim.Adam(learners.parameters(), lr=lr)
        y_B = y.unsqueeze(0).expand(B_mem, -1)
        use_mini = batch_size > 0 and batch_size < n
        for epoch in range(1, epochs + 1):
            if use_mini:
                idx = torch.randperm(n, device=z.device)
                for s in range(0, n, batch_size):
                    bi = idx[s:s + batch_size]
                    self._step(learners, opt, z[:, bi, :], y_B[:, bi], class_weights)
            else:
                self._step(learners, opt, z, y_B, class_weights)
            if verbose and (epoch == 1 or epoch % max(1, epochs // 10) == 0 or epoch == epochs):
                print(f'    [Base learners] epoch {epoch:>4}/{epochs}', flush=True)
        learners.eval()

    def _step(self, learners: BatchedBaseLearners, opt: torch.optim.Optimizer, z_b: Tensor, y_b: Tensor, class_weights: Optional[Tensor]=None) -> None:
        opt.zero_grad(set_to_none=True)
        logits = learners(z_b)
        if self.cfg.task == 'classification':
            loss = F.cross_entropy(logits.reshape(-1, self.cfg.n_classes), y_b.reshape(-1).long(), weight=class_weights)
        else:
            loss = F.mse_loss(logits.squeeze(-1), y_b.float())
        loss.backward()
        opt.step()

    def _collect_z(self, x_num: Optional[Tensor], x_cat: Optional[Tensor]) -> Tensor:
        if not self._ensemble_built:
            raise RuntimeError('Call build_ensemble() before inference.')
        H = self.encode(x_num, x_cat)
        n = H.shape[0]
        max_dim = self.batched_learners.max_input_dim
        z_list: list[Tensor] = []
        for b in range(self.cfg.n_members):
            parts: list[Tensor] = []
            for g_idx, grp in enumerate(self.groups_per_member[b]):
                grp_t = torch.tensor(grp, device=H.device, dtype=torch.long)
                U = self._group_U(H, grp_t, x_num, x_cat, n, self.cfg)
                parts.append(self.pca_modules[b][g_idx](U))
            z_b = torch.cat(parts, dim=1)
            z_list.append(F.pad(z_b, (0, max_dim - z_b.shape[1])))
        return torch.stack(z_list)

    def forward(self, x_num: Optional[Tensor], x_cat: Optional[Tensor]) -> Tensor:
        with torch.no_grad():
            z_batched = self._collect_z(x_num, x_cat)
            logits_all = self.batched_learners(z_batched)
        w = self._ens_weights
        if self.cfg.task == 'classification':
            probs = F.softmax(logits_all, dim=-1)
            return (w[:, None, None] * probs).sum(0)
        else:
            return (w[:, None] * logits_all.squeeze(-1)).sum(0)

    def predict_class(self, x_num: Optional[Tensor], x_cat: Optional[Tensor]) -> Tensor:
        return self.forward(x_num, x_cat).argmax(dim=-1)

    def predict_per_member(self, x_num: Optional[Tensor], x_cat: Optional[Tensor]) -> Tensor:
        with torch.no_grad():
            z_batched = self._collect_z(x_num, x_cat)
            logits_all = self.batched_learners(z_batched)
            if self.cfg.task == 'classification':
                return F.softmax(logits_all, dim=-1)
            else:
                return logits_all.squeeze(-1)

    def transform_per_member(self, x_num: Optional[Tensor], x_cat: Optional[Tensor]) -> Tensor:
        with torch.no_grad():
            return self._collect_z(x_num, x_cat)
