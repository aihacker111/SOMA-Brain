"""Bio-aligned composite loss for SOMA-Brain v16:
  1. Direct masked parcel-wise Pearson Correlation Loss (`1 - mean_r`) matching Codabench scoring.
  2. Masked MSE Loss for stable amplitude calibration.
  3. Dynamic Functional Connectivity Loss (`L_FC`) matching inter-parcel covariance structure to train 3-WL E_t.
  4. Neural-Time Efference Copy Self-Supervision (`L_efference`) predicting next motor/visual/surprise ticks.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from ..model.soma_brain import BrainForwardOutput


def masked_pearson_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable `1 - mean_r` computed over valid TRs `(B, T, P)` along time per sample & parcel."""
    m = valid_mask.float().unsqueeze(-1)              # (B, T, 1)
    denom_t = m.sum(dim=1, keepdim=True).clamp(min=2.0)

    pf = pred.float() * m
    tf = target.float() * m
    p_mean = pf.sum(dim=1, keepdim=True) / denom_t
    t_mean = tf.sum(dim=1, keepdim=True) / denom_t

    pc = (pf - p_mean) * m
    tc = (tf - t_mean) * m
    num = (pc * tc).sum(dim=1)                        # (B, P)
    den = torch.sqrt(pc.pow(2).sum(dim=1).clamp(min=eps) * tc.pow(2).sum(dim=1).clamp(min=eps))
    r = (num / den).clamp(-1.0, 1.0)                  # (B, P)

    # Ignore chunks that have too few valid TRs (< 4)
    sample_ok = (valid_mask.sum(dim=1) >= 4).float().unsqueeze(-1)  # (B, 1)
    denom_s = sample_ok.sum().clamp(min=1.0) * r.shape[-1]
    mean_r = (r * sample_ok).sum() / denom_s
    return 1.0 - mean_r, mean_r.detach()


def masked_mse_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    m = valid_mask.float().unsqueeze(-1)
    diff2 = (pred.float() - target.float()).pow(2) * m
    return diff2.sum() / (m.sum().clamp(min=1.0) * pred.shape[-1])


def functional_connectivity_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    n_groups: int = 48,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Match coarse-grained parcel-network correlation matrices `(B, G, G)` between predicted & real BOLD.

    Pools the 1,134 parcels into `G` contiguous anatomical groups (preserving Schaefer Yeo-7 / Tian /
    Nettekoven locality) so the functional connectivity matrix is compact `(B, 48, 48)` and low-variance!
    """
    bsz, t_len, n_p = pred.shape
    g = min(int(n_groups), n_p)
    # Contiguous average pooling across parcels -> (B, T, G)
    p_grp = F.adaptive_avg_pool1d(pred.float().reshape(bsz * t_len, 1, n_p), g).reshape(bsz, t_len, g)
    t_grp = F.adaptive_avg_pool1d(target.float().reshape(bsz * t_len, 1, n_p), g).reshape(bsz, t_len, g)

    m = valid_mask.float().unsqueeze(-1)
    denom_t = m.sum(dim=1, keepdim=True).clamp(min=2.0)

    def _corr_mat(x: torch.Tensor) -> torch.Tensor:
        xm = x * m
        mu = xm.sum(dim=1, keepdim=True) / denom_t
        xc = (xm - mu) * m
        norm = torch.sqrt(xc.pow(2).sum(dim=1, keepdim=True).clamp(min=eps))
        xn = xc / norm                                # (B, T, G)
        return torch.bmm(xn.transpose(1, 2), xn)      # (B, G, G)

    c_pred = _corr_mat(p_grp)
    c_true = _corr_mat(t_grp)
    return F.smooth_l1_loss(c_pred, c_true)


def efference_copy_loss(
    out: BrainForwardOutput,
    streams: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """Neural-time next-step self-supervised prediction loss (zero external labels!)."""
    terms = []
    if out.aux_next_motor is not None and "motor" in streams:
        tgt_m = streams["motor"][:, 1:, :].to(out.aux_next_motor.device).float()
        terms.append(F.smooth_l1_loss(out.aux_next_motor.float(), tgt_m))
    if out.aux_next_lowlevel is not None and "lowlevel" in streams:
        tgt_l = streams["lowlevel"][:, 1:, :].to(out.aux_next_lowlevel.device).float()
        terms.append(F.smooth_l1_loss(out.aux_next_lowlevel.float(), tgt_l))
    if out.aux_next_vis is not None and out.vis_target is not None:
        # Cosine similarity predicting next compressed visual state (scale-invariant across OOD games!)
        cos = F.cosine_similarity(out.aux_next_vis.float(), out.vis_target.float(), dim=-1)
        terms.append((1.0 - cos).mean())
    if not terms:
        return out.fmri_pred.new_zeros((), dtype=torch.float32)
    return sum(terms) / float(len(terms))


def subject_concat_pearson_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    subject_idx: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable `1 - mean_r` concatenating all valid TRs per subject across the batch.

    Matches Codabench's exact scoring formula (all recordings of a subject concatenated BEFORE computing
    parcel-wise Pearson r), penalizing between-recording mean/scale drift!
    """
    pf = pred.float()
    tf = target.float()
    sub_rs = []
    for s_val in torch.unique(subject_idx):
        sel = subject_idx == s_val
        vm = valid_mask[sel]  # (B_s, T)
        p_s = pf[sel][vm]     # (N_valid, P)
        t_s = tf[sel][vm]     # (N_valid, P)
        if p_s.shape[0] < 6:
            continue
        pc = p_s - p_s.mean(dim=0, keepdim=True)
        tc = t_s - t_s.mean(dim=0, keepdim=True)
        num = (pc * tc).sum(dim=0)
        den = torch.sqrt(pc.pow(2).sum(dim=0).clamp(min=eps) * tc.pow(2).sum(dim=0).clamp(min=eps))
        sub_rs.append((num / den).clamp(-1.0, 1.0).mean())
    if not sub_rs:
        return masked_pearson_loss(pred, target, valid_mask, eps=eps)
    mean_r = torch.stack(sub_rs).mean()
    return 1.0 - mean_r, mean_r.detach()


def compute_total_loss(
    out: BrainForwardOutput,
    fmri_target: torch.Tensor,
    valid_mask: torch.Tensor,
    streams: Dict[str, torch.Tensor],
    subject_idx: Optional[torch.Tensor] = None,
    w_pearson: float = 1.0,
    w_mse: float = 0.20,
    w_fc: float = 0.10,
    w_eff: float = 0.15,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    l_p_chunk, r_chunk = masked_pearson_loss(out.fmri_pred, fmri_target, valid_mask)
    if subject_idx is not None:
        l_p_sub, r_sub = subject_concat_pearson_loss(out.fmri_pred, fmri_target, valid_mask, subject_idx)
        l_p = 0.5 * l_p_chunk + 0.5 * l_p_sub
        mean_r = 0.5 * r_chunk + 0.5 * r_sub
    else:
        l_p, mean_r = l_p_chunk, r_chunk
    l_m = masked_mse_loss(out.fmri_pred, fmri_target, valid_mask) if w_mse > 0.0 else l_p.new_zeros(())
    l_fc = functional_connectivity_loss(out.fmri_pred, fmri_target, valid_mask) if w_fc > 0.0 else l_p.new_zeros(())
    l_eff = efference_copy_loss(out, streams) if w_eff > 0.0 else l_p.new_zeros(())

    total = w_pearson * l_p + w_mse * l_m + w_fc * l_fc + w_eff * l_eff
    metrics = {
        "loss": float(total.detach().item()),
        "pearson_r": float(mean_r.item()),
        "mse": float(l_m.detach().item()),
        "fc_loss": float(l_fc.detach().item()),
        "eff_loss": float(l_eff.detach().item()),
    }
    return total, metrics
