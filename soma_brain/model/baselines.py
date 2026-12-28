"""Controlled Head-to-Head Baselines for Fair Scientific Evaluation against SOMA-Brain v16:
  1. `TRIBETransformerBaseline`: Matched `<= 5,000,000`-param plain Pre-Norm RoPE Transformer sharing
     the exact same `MultimodalSensoryEncoder`, `BiophysicalHRFBank`, and `AnatomicalSubjectReadout`.
  2. `PerParcelBandedRidge`: Fast closed-form SVD/Cholesky Ridge Regression with contiguous K-Fold CV
     selecting optimal per-parcel regularization `alpha_p` (zero sklearn dependency, GPU/CPU capable).
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ExperimentConfig
from ..core.hrf import BiophysicalHRFBank
from ..core.primitives import RMSNorm, SwiGLU, apply_rope, build_rope_cache, merge_heads, repeat_kv, split_heads
from ..encoders.modality_fusion import MultimodalSensoryEncoder
from .soma_brain import AnatomicalSubjectReadout, BrainCarryState, BrainForwardOutput


class StandardTransformerBlock(nn.Module):
    """Plain Pre-Norm GQA RoPE Causal Transformer block (TRIBE-style baseline, no SOMA mechanisms)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        mlp_hidden: int,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = d_model // n_heads
        self.kv_dim = n_kv_heads * self.head_dim
        self.split_sizes = [d_model, self.kv_dim, self.kv_dim]
        self.dropout = float(dropout)

        self.attn_norm = RMSNorm(d_model)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.qkv = nn.Linear(d_model, sum(self.split_sizes), bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(self.dropout)

        self.ffn_norm = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, mlp_hidden, act="silu", dropout=self.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q, k, v = self.qkv(self.attn_norm(x)).split(self.split_sizes, dim=-1)
        q = apply_rope(self.q_norm(split_heads(q, self.n_heads)), cos, sin)
        k = apply_rope(self.k_norm(split_heads(k, self.n_kv_heads)), cos, sin)
        k, v = repeat_kv(k, split_heads(v, self.n_kv_heads), self.n_heads)
        drop_p = self.dropout if self.training else 0.0
        if attn_mask is not None:
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop_p, is_causal=False)
        else:
            attn = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, is_causal=True)
        x = x + self.drop(self.o_proj(merge_heads(attn)))
        return x + self.drop(self.ffn(self.ffn_norm(x)))


class TRIBETransformerBaseline(nn.Module):
    """Matched <=5M Plain Transformer Brain Encoder sharing identical sensory, HRF, and readout layers."""

    def __init__(self, cfg: ExperimentConfig) -> None:
        super().__init__()
        self.cfg = cfg
        m = cfg.model
        d = m.d_model
        self.sensory_encoder = MultimodalSensoryEncoder(
            feat_cfg=cfg.features,
            d_model=d,
            dropout=m.dropout,
            modality_dropout=m.modality_dropout,
        )
        self.layers = nn.ModuleList(
            [
                StandardTransformerBlock(
                    d_model=d,
                    n_heads=m.n_heads,
                    n_kv_heads=m.n_kv_heads,
                    mlp_hidden=m.mlp_hidden,
                    dropout=m.dropout,
                )
                for _ in range(m.n_layers)
            ]
        )
        self.out_norm = RMSNorm(d)
        self.hrf_bank = BiophysicalHRFBank(
            d_in=d,
            sub_steps_per_tr=cfg.data.sub_steps_per_tr,
            tr=cfg.data.tr,
            n_lags_ticks=m.hrf_lags_ticks,
            n_basis=m.hrf_basis_k,
            future_ticks=m.hrf_future_ticks,
        )
        self.readout = AnatomicalSubjectReadout(
            d_in=d,
            n_parcels=cfg.data.n_parcels,
            n_subjects=len(cfg.data.subjects),
            lora_rank=m.subject_lora_rank,
            dropout=m.dropout,
        )

    def init_carry(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> BrainCarryState:
        empty = torch.zeros((batch_size, 1, 1), device=device, dtype=dtype)
        tail = torch.zeros(
            (batch_size, max(0, self.hrf_bank.n_lags_ticks - 1), self.cfg.model.d_model),
            device=device,
            dtype=dtype,
        )
        return BrainCarryState(cells=empty, edges=empty.unsqueeze(-1), hrf_tail=tail)

    def forward(
        self,
        streams: Dict[str, torch.Tensor],
        subject_idx: torch.Tensor,
        carry: Optional[BrainCarryState] = None,
        present_mask: Optional[Dict[str, torch.Tensor]] = None,
        return_aux: bool = False,
    ) -> BrainForwardOutput:
        h, _ = self.sensory_encoder(streams, present_mask=present_mask)
        bsz, seq_len, _ = h.shape
        device, dtype = h.device, h.dtype
        if carry is None:
            carry = self.init_carry(bsz, device=device, dtype=dtype)
        cos, sin = build_rope_cache(
            seq_len, self.layers[0].head_dim, device=device, dtype=dtype, base=self.cfg.model.rope_base
        )
        w_fut = max(0, int(self.cfg.model.future_lookahead_ticks))
        attn_mask = None
        if w_fut > 0:
            idx = torch.arange(seq_len, device=device)
            attn_mask = ((idx[None, :] - idx[:, None]) <= w_fut)[None, None]
        for layer in self.layers:
            h = layer(h, cos=cos, sin=sin, attn_mask=attn_mask)
        h = self.out_norm(h)
        h_bold, new_tail = self.hrf_bank(h, prev_tail=carry.hrf_tail)
        fmri_pred = self.readout(h_bold, subject_idx)
        return BrainForwardOutput(
            fmri_pred=fmri_pred,
            carry=BrainCarryState(cells=carry.cells, edges=carry.edges, hrf_tail=new_tail),
            aux_next_motor=None,
            aux_next_vis=None,
            aux_next_lowlevel=None,
            vis_target=None,
            dynamic_fc=None,
        )

    def param_budget_report(self) -> Dict[str, int]:
        def _cnt(mod: nn.Module) -> int:
            return sum(p.numel() for p in mod.parameters() if p.requires_grad)

        report = {
            "sensory_encoder": _cnt(self.sensory_encoder),
            "transformer_blocks": _cnt(self.layers) + _cnt(self.out_norm),
            "biophysical_hrf": _cnt(self.hrf_bank),
            "anatomical_readout": _cnt(self.readout),
        }
        report["total_trainable"] = sum(report.values())
        return report


def build_lagged_design_matrix(
    x_tr: np.ndarray,
    hrf_delay_trs: int = 3,
    stimulus_window_trs: int = 4,
    excluded_start_trs: int = 6,
) -> np.ndarray:
    """Build exact Algonauts-baseline lagged stimulus matrix `(N_valid, W * F)` for one recording."""
    n_trs, n_feat = x_tr.shape
    rows = []
    for s in range(excluded_start_trs, n_trs):
        idx_end = s - hrf_delay_trs + 1
        idx_start = idx_end - stimulus_window_trs
        if idx_start < 0:
            # Pad leading window cleanly if excluded_start_trs < hrf_delay + window - 1
            pad = np.zeros((-idx_start, n_feat), dtype=np.float32)
            chunk = np.concatenate([pad, x_tr[0:max(0, idx_end)]], axis=0)
        else:
            chunk = x_tr[idx_start:idx_end]
        rows.append(chunk.reshape(-1))
    if not rows:
        return np.zeros((0, stimulus_window_trs * n_feat), dtype=np.float32)
    return np.asarray(rows, dtype=np.float32)


def build_lagged_design_matrix_full(
    x_tr: np.ndarray,
    hrf_delay_trs: int = 3,
    stimulus_window_trs: int = 4,
) -> np.ndarray:
    """Build lagged matrix for ALL `n_trs` rows (first TRs replicate initial window like official test code)."""
    n_trs, n_feat = x_tr.shape
    rows = []
    min_valid = hrf_delay_trs + stimulus_window_trs - 1
    for s in range(n_trs):
        if s < min_valid:
            idx_start = 0
            idx_end = min(stimulus_window_trs, n_trs)
        else:
            idx_end = s - hrf_delay_trs + 1
            idx_start = idx_end - stimulus_window_trs
        chunk = x_tr[idx_start:idx_end]
        if chunk.shape[0] < stimulus_window_trs:
            pad = np.zeros((stimulus_window_trs - chunk.shape[0], n_feat), dtype=np.float32)
            chunk = np.concatenate([chunk, pad], axis=0)
        rows.append(chunk.reshape(-1))
    return np.asarray(rows, dtype=np.float32)


class PerParcelBandedRidge:
    """Exact SVD-based Ridge regression with per-parcel contiguous K-Fold CV alpha selection."""

    def __init__(
        self,
        alphas: Iterable[float] = (1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0),
        n_folds: int = 5,
        per_parcel_alpha: bool = True,
    ) -> None:
        self.alphas = np.asarray(list(alphas), dtype=np.float64)
        self.n_folds = int(n_folds)
        self.per_parcel_alpha = bool(per_parcel_alpha)
        self.x_mean_: Optional[np.ndarray] = None
        self.x_std_: Optional[np.ndarray] = None
        self.y_mean_: Optional[np.ndarray] = None
        self.coef_: Optional[np.ndarray] = None      # (F, P)
        self.best_alphas_: Optional[np.ndarray] = None

    @staticmethod
    def _pearson_cols(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        yt = y_true - y_true.mean(axis=0, keepdims=True)
        yp = y_pred - y_pred.mean(axis=0, keepdims=True)
        num = (yt * yp).sum(axis=0)
        den = np.sqrt((yt * yt).sum(axis=0) * (yp * yp).sum(axis=0)).clip(min=1e-12)
        return num / den

    def _svd_solve_multi_alpha(
        self, x_tr: np.ndarray, y_tr: np.ndarray, x_val: np.ndarray
    ) -> np.ndarray:
        """Compute validation predictions `(A, N_val, P)` for ALL alphas via ONE thin SVD!"""
        # Thin SVD: X = U S Vt
        u, s, vt = np.linalg.svd(x_tr, full_matrices=False)
        uty = u.T @ y_tr                  # (R, P)
        x_val_v = x_val @ vt.T            # (N_val, R)
        s2 = s * s
        preds = np.empty((len(self.alphas), x_val.shape[0], y_tr.shape[1]), dtype=np.float64)
        for ai, alpha in enumerate(self.alphas):
            filt = s / (s2 + alpha)       # (R,)
            preds[ai] = (x_val_v * filt[None, :]) @ uty
        return preds

    def fit(self, x: np.ndarray, y: np.ndarray) -> "PerParcelBandedRidge":
        x64 = np.asarray(x, dtype=np.float64)
        y64 = np.asarray(y, dtype=np.float64)
        n_samples, n_feat = x64.shape
        n_parcels = y64.shape[1]

        self.x_mean_ = x64.mean(axis=0, keepdims=True)
        self.x_std_ = x64.std(axis=0, keepdims=True)
        self.x_std_[self.x_std_ < 1e-6] = 1.0
        self.y_mean_ = y64.mean(axis=0, keepdims=True)

        xn = (x64 - self.x_mean_) / self.x_std_
        yn = y64 - self.y_mean_

        # Contiguous K-fold CV (zero temporal leakage across fold boundaries)
        fold_edges = np.linspace(0, n_samples, self.n_folds + 1, dtype=int)
        cv_scores = np.zeros((len(self.alphas), n_parcels), dtype=np.float64)
        for k in range(self.n_folds):
            s0, s1 = fold_edges[k], fold_edges[k + 1]
            val_mask = np.zeros(n_samples, dtype=bool)
            val_mask[s0:s1] = True
            tr_mask = ~val_mask
            if tr_mask.sum() < 2 or val_mask.sum() < 2:
                continue
            preds = self._svd_solve_multi_alpha(xn[tr_mask], yn[tr_mask], xn[val_mask])
            for ai in range(len(self.alphas)):
                cv_scores[ai] += self._pearson_cols(yn[val_mask], preds[ai])
        cv_scores /= max(self.n_folds, 1)

        if self.per_parcel_alpha:
            best_idx = np.argmax(cv_scores, axis=0)  # (P,)
        else:
            best_global = int(np.argmax(cv_scores.mean(axis=1)))
            best_idx = np.full(n_parcels, best_global, dtype=int)
        self.best_alphas_ = self.alphas[best_idx]

        # Final fit on all training samples via ONE thin SVD!
        u, s, vt = np.linalg.svd(xn, full_matrices=False)
        uty = u.T @ yn  # (R, P)
        s2 = s * s
        coef = np.empty((n_feat, n_parcels), dtype=np.float64)
        for ai, alpha in enumerate(self.alphas):
            cols = np.where(best_idx == ai)[0]
            if cols.size == 0:
                continue
            filt = s / (s2 + alpha)
            coef[:, cols] = vt.T @ (filt[:, None] * uty[:, cols])
        self.coef_ = coef.astype(np.float32)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        assert self.coef_ is not None and self.x_mean_ is not None and self.x_std_ is not None and self.y_mean_ is not None
        xn = (np.asarray(x, dtype=np.float64) - self.x_mean_) / self.x_std_
        return (xn @ self.coef_.astype(np.float64) + self.y_mean_).astype(np.float32)
