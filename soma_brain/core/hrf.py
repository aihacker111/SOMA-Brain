"""Biophysical Causal Multi-Lag Double-Gamma HRF Filter Bank (Neural Time -> fMRI BOLD Time).

Separates real-time neural cognition (~2.01 Hz, 3 ticks / TR) from slow vascular blood-oxygenation
physics (HRF peak ~5-6s, undershoot ~12-16s):
  - Initializes an exact SPM/Glover canonical double-gamma HRF + its temporal derivative (shift)
    + its dispersion derivative (width) sampled at `dt = TR / sub_steps_per_tr`.
  - Convolves strictly CAUSALLY over neural time (zero future leakage!).
  - Learns per-channel hemodynamic weights (matching vascular heterogeneity across visual/motor/PFC/
    subcortical/cerebellar territories) and samples at exact TR boundaries via `stride = sub_steps_per_tr`.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gamma_pdf(t: torch.Tensor, shape: float, scale: float) -> torch.Tensor:
    """Stable gamma PDF evaluated on non-negative times `t` (in seconds)."""
    t_safe = t.clamp(min=1e-6)
    log_norm = shape * math.log(scale) + math.lgamma(shape)
    log_p = (shape - 1.0) * torch.log(t_safe) - (t_safe / scale) - log_norm
    pdf = torch.exp(log_p)
    return torch.where(t > 0.0, pdf, torch.zeros_like(pdf))


def canonical_hrf_basis(
    n_lags: int = 36,
    dt: float = 1.49 / 3.0,
    n_basis: int = 3,
    peak_delay: float = 6.0,
    undershoot_delay: float = 16.0,
    peak_disp: float = 1.0,
    undershoot_disp: float = 1.0,
    ratio: float = 1.0 / 6.0,
) -> torch.Tensor:
    """Build `(n_basis, n_lags)` canonical SPM double-gamma HRF basis ordered oldest->newest for Conv1d.

    For strictly causal `F.conv1d(F.pad(x, (n_lags - 1, 0)), weight)`, kernel index `-1` is lag `0`
    and index `0` is lag `n_lags - 1` (`~17.9 s` in the past).
    """
    t = torch.arange(n_lags, dtype=torch.float32) * float(dt)

    def _hrf(time_vec: torch.Tensor, p_del: float = peak_delay, p_disp: float = peak_disp) -> torch.Tensor:
        h = _gamma_pdf(time_vec, p_del / p_disp, p_disp) - ratio * _gamma_pdf(
            time_vec, undershoot_delay / undershoot_disp, undershoot_disp
        )
        return h / h.abs().sum().clamp(min=1e-6)

    h0 = _hrf(t)
    basis = [h0]
    if n_basis >= 2:
        # Temporal derivative (controls peak latency +/- 1s across brain regions)
        eps_t = 0.5
        dh_dt = (_hrf(t, p_del=peak_delay + eps_t) - _hrf(t, p_del=peak_delay - eps_t)) / (2.0 * eps_t)
        dh_dt = dh_dt / dh_dt.abs().sum().clamp(min=1e-6)
        basis.append(dh_dt)
    if n_basis >= 3:
        # Dispersion derivative (controls HRF width across cortex vs cerebellum/subcortex)
        eps_d = 0.15
        dh_dd = (_hrf(t, p_disp=peak_disp + eps_d) - _hrf(t, p_disp=peak_disp - eps_d)) / (2.0 * eps_d)
        dh_dd = dh_dd / dh_dd.abs().sum().clamp(min=1e-6)
        basis.append(dh_dd)
    while len(basis) < n_basis:
        # Additional lagged Gaussian bumps for very slow/fast custom basis if requested
        center = float(len(basis)) * 3.0
        bump = torch.exp(-0.5 * ((t - center) / 2.0).pow(2))
        basis.append(bump / bump.sum().clamp(min=1e-6))

    # Flip so index -1 corresponds to lag 0 (present tick) and index 0 corresponds to oldest lag
    return torch.stack(basis, dim=0).flip(dims=[-1]).contiguous()


class BiophysicalHRFBank(nn.Module):
    """Strictly causal depthwise Biophysical HRF filter bank mapping `(B, L_ticks, D) -> (B, T_trs, D)`."""

    def __init__(
        self,
        d_in: int,
        sub_steps_per_tr: int = 3,
        tr: float = 1.49,
        n_lags_ticks: int = 36,
        n_basis: int = 3,
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.sub_steps_per_tr = int(sub_steps_per_tr)
        self.tr = float(tr)
        self.n_lags_ticks = int(n_lags_ticks)
        self.n_basis = int(n_basis)

        dt = self.tr / float(self.sub_steps_per_tr)
        basis = canonical_hrf_basis(n_lags=self.n_lags_ticks, dt=dt, n_basis=self.n_basis)
        self.register_buffer("hrf_basis", basis, persistent=True)  # (K_b, n_lags)

        # Per-channel combination of canonical + temporal-deriv + dispersion-deriv (init to pure canonical HRF!)
        init_w = torch.zeros(self.d_in, self.n_basis)
        init_w[:, 0] = 1.0
        self.basis_weights = nn.Parameter(init_w)
        # Small learnable fine-grained residual tap (zero-initialized -> exact canonical HRF at step 0!)
        self.residual_kernel = nn.Parameter(torch.zeros(self.d_in, self.n_lags_ticks))
        self.residual_scale = nn.Parameter(torch.tensor(-2.5))  # sigmoid(-2.5) ≈ 0.076 bounded residual

    def effective_kernels(self) -> torch.Tensor:
        """Return `(D, 1, n_lags)` strictly causal HRF kernels."""
        base_k = self.basis_weights @ self.hrf_basis  # (D, n_lags)
        res_w = 0.25 * torch.sigmoid(self.residual_scale)
        return (base_k + res_w * self.residual_kernel).unsqueeze(1)

    def forward(
        self,
        x_neural: torch.Tensor,
        prev_tail: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convolve neural trajectory `(B, L, D)` into TR-aligned BOLD `(B, T, D)`.

        Args:
          x_neural:  `(B, L, D)` neural-time latents where `L = T * sub_steps_per_tr`.
          prev_tail: optional `(B, n_lags - 1, D)` tail from preceding chunk for seamless continuous runs.

        Returns:
          `(h_bold, new_tail)` where `h_bold` has shape `(B, T, D)` and `new_tail` has shape `(B, n_lags - 1, D)`.
        """
        bsz, seq_len, dim = x_neural.shape
        r = self.sub_steps_per_tr
        if seq_len % r != 0:
            raise ValueError(f"Expected neural sequence length divisible by sub_steps_per_tr={r}, got {seq_len}")
        pad_len = self.n_lags_ticks - 1
        if prev_tail is not None:
            x_cat = torch.cat([prev_tail.to(device=x_neural.device, dtype=x_neural.dtype), x_neural], dim=1)
            if x_cat.shape[1] < seq_len + pad_len:
                need = seq_len + pad_len - x_cat.shape[1]
                x_cat = torch.cat([x_neural.new_zeros(bsz, need, dim), x_cat], dim=1)
            else:
                x_cat = x_cat[:, -(seq_len + pad_len) :, :]
        else:
            x_cat = torch.cat([x_neural.new_zeros(bsz, pad_len, dim), x_neural], dim=1)

        new_tail = x_cat[:, -pad_len:, :].detach() if pad_len > 0 else x_neural[:, :0, :].detach()

        # Depthwise causal convolution over time (evaluated in fp32 for numeric stability under bf16 AMP)
        kernels = self.effective_kernels().to(device=x_neural.device, dtype=torch.float32)
        y_ticks = F.conv1d(x_cat.transpose(1, 2).float(), kernels, groups=dim)  # (B, D, L)
        # Sample at end of each TR window (`r-1, 2r-1, ...`) -> strictly causal TR alignment!
        y_tr = y_ticks[:, :, (r - 1) :: r].transpose(1, 2).to(x_neural.dtype)  # (B, T, D)
        return y_tr, new_tail
