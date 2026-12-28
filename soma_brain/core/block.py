"""Unified Living-Graph Cortical Block for SOMA-Brain v16.

Implements ONE shared dense cortical layer powering BOTH:
  1. `forward_timeline`: Fast Sensory-Motor Timeline (L ticks at ~2 Hz) jointly attending to:
       - Causal past sensory-motor ticks (RoPE + FoX multi-halflife exponential forgetting gate)
       - Living Active Brain Cells (`K` slots weighted by physical log-mass `log m_k`, `tau = inf`, position-invariant)
  2. `forward_cells`: Flat-Async Multi-Timescale Active Brain Cells jointly attending to:
       - Peer Brain Cells modulated by 3-WL Living Synapses `E_t` (Diff-Attn bias + Signed Synaptic Conductance)
       - Current Fast Sensory-Motor Timeline evidence

Every attention operation preserves exact Theorem 1 Zero-Shock Split & Theorem 2 Merge under physical cell mass `m_k`.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .primitives import (
    RMSNorm,
    SwiGLU,
    apply_rope,
    compute_fox_log_bias,
    merge_heads,
    repeat_kv,
    sdpa_with_additive_bias,
    split_heads,
)


class BrainLivingGraphBlock(nn.Module):
    """SOMA-LMG v16 LivingGraphBlock with Diff-Attn, FoX Multi-Halflife Decay, Qwen G1 Gate & 3-WL Synapses."""

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        n_kv_heads: int = 4,
        mlp_hidden: int = 640,
        ffn_act: str = "silu",
        use_diff_attn: bool = True,
        use_attn_gate: bool = True,
        attn_gate_rank: int = 32,
        use_fox: bool = True,
        fox_min_halflife: float = 1.5,
        fox_max_halflife: float = 120.0,
        future_lookahead_ticks: int = 8,
        use_living_synapses: bool = True,
        synapse_dim: int = 16,
        dropout: float = 0.10,
        layer_idx: int = 0,
    ) -> None:
        super().__init__()
        if d_model % n_heads or n_heads % n_kv_heads:
            raise ValueError("d_model must be divisible by n_heads, and n_heads by n_kv_heads")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = self.d_model // self.n_heads
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.split_sizes = [self.d_model, self.kv_dim, self.kv_dim]
        self.use_diff_attn = bool(use_diff_attn)
        self.use_attn_gate = bool(use_attn_gate)
        self.use_fox = bool(use_fox)
        self.future_lookahead_ticks = max(0, int(future_lookahead_ticks))
        self.use_living_synapses = bool(use_living_synapses)
        self.synapse_dim = int(synapse_dim)
        self.dropout = float(max(0.0, dropout))
        self.layer_idx = int(layer_idx)

        if self.use_diff_attn and self.head_dim % 4 != 0:
            raise ValueError(f"use_diff_attn=True requires head_dim divisible by 4, got {self.head_dim}")
        self.qk_dim = (self.head_dim // 2) if self.use_diff_attn else self.head_dim

        # Learnable residual branch scales (stable deep-loop recursion)
        rs_init = math.log(math.expm1(0.70))
        self.raw_attn_scale = nn.Parameter(torch.tensor(rs_init))
        self.raw_ffn_scale = nn.Parameter(torch.tensor(rs_init))

        # Shared QKV + output projections
        self.attn_pre_norm = RMSNorm(d_model)
        self.q_norm = RMSNorm(self.qk_dim)
        self.k_norm = RMSNorm(self.qk_dim)
        self.qkv_proj = nn.Linear(d_model, sum(self.split_sizes), bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_post_norm = RMSNorm(d_model)
        self.res_drop = nn.Dropout(self.dropout) if self.dropout > 0.0 else nn.Identity()

        # Excitatory-Inhibitory Differential Attention (A+ - lambda * A- + SubLN)
        if self.use_diff_attn:
            self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * float(self.layer_idx))
            self.lambda_q1 = nn.Parameter(torch.randn(n_heads, self.qk_dim) * 0.1)
            self.lambda_k1 = nn.Parameter(torch.randn(n_heads, self.qk_dim) * 0.1)
            self.lambda_q2 = nn.Parameter(torch.randn(n_heads, self.qk_dim) * 0.1)
            self.lambda_k2 = nn.Parameter(torch.randn(n_heads, self.qk_dim) * 0.1)
            self.diff_norm = RMSNorm(self.head_dim)
        else:
            self.lambda_init = 0.0
            self.lambda_q1 = None
            self.lambda_k1 = None
            self.lambda_q2 = None
            self.lambda_k2 = None
            self.diff_norm = None

        # Qwen G1 Low-Rank Sigmoid Attention Output Gate
        if self.use_attn_gate:
            r = int(attn_gate_rank)
            self.attn_gate_down = nn.Linear(d_model, r, bias=False)
            self.attn_gate_up = nn.Linear(r, d_model, bias=True)
            nn.init.normal_(self.attn_gate_down.weight, std=0.02)
            nn.init.zeros_(self.attn_gate_up.weight)
            nn.init.constant_(self.attn_gate_up.bias, 1.0)
        else:
            self.attn_gate_down = None
            self.attn_gate_up = None

        # FoX Multi-Halflife Exponential Forgetting Gate (heads span fast sensory 0.75s -> slow PFC 60s!)
        if self.use_fox:
            self.fox_proj = nn.Linear(d_model, n_heads, bias=True)
            nn.init.zeros_(self.fox_proj.weight)
            halflives = torch.logspace(
                math.log10(max(fox_min_halflife, 0.5)),
                math.log10(max(fox_max_halflife, fox_min_halflife + 1.0)),
                steps=n_heads,
            )
            retain = torch.pow(2.0, -1.0 / halflives).clamp(1e-4, 1.0 - 1e-4)
            self.fox_proj.bias.data.copy_(torch.log(retain / (1.0 - retain)))
            if self.future_lookahead_ticks > 0:
                # Short-horizon anticipatory readiness-potential decay (halflives 0.75 -> 3.5 ticks ≈ 0.4-1.8s)
                self.fox_future_proj: Optional[nn.Linear] = nn.Linear(d_model, n_heads, bias=True)
                nn.init.zeros_(self.fox_future_proj.weight)
                fut_hl = torch.logspace(math.log10(0.75), math.log10(3.5), steps=n_heads)
                fut_ret = torch.pow(2.0, -1.0 / fut_hl).clamp(1e-4, 1.0 - 1e-4)
                self.fox_future_proj.bias.data.copy_(torch.log(fut_ret / (1.0 - fut_ret)))
            else:
                self.fox_future_proj = None
        else:
            self.fox_proj = None
            self.fox_future_proj = None

        # 3-WL Living Synapse Readout (Cell-to-Cell Attention Bias + Signed Synaptic Conductance!)
        if self.use_living_synapses:
            self.syn_norm = RMSNorm(synapse_dim)
            bias_ch = (2 * n_heads) if self.use_diff_attn else n_heads
            self.syn_to_bias = nn.Linear(synapse_dim, bias_ch, bias=False)
            self.syn_to_cond = nn.Linear(synapse_dim, n_heads, bias=False)
            nn.init.zeros_(self.syn_to_bias.weight)
            nn.init.zeros_(self.syn_to_cond.weight)
            self.raw_syn_scale = nn.Parameter(torch.full((n_heads,), math.log(math.expm1(0.25))))
        else:
            self.syn_norm = None
            self.syn_to_bias = None
            self.syn_to_cond = None
            self.raw_syn_scale = None

        # FFN branch
        self.ffn_pre_norm = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, mlp_hidden, act=ffn_act, dropout=self.dropout)
        self.ffn_post_norm = RMSNorm(d_model)

    def _diff_lambda(self, dtype: torch.dtype) -> torch.Tensor:
        assert (
            self.lambda_q1 is not None
            and self.lambda_k1 is not None
            and self.lambda_q2 is not None
            and self.lambda_k2 is not None
        )
        lam1 = torch.exp((self.lambda_q1.float() * self.lambda_k1.float()).sum(dim=-1))
        lam2 = torch.exp((self.lambda_q2.float() * self.lambda_k2.float()).sum(dim=-1))
        return (lam1 - lam2 + self.lambda_init).clamp(-1.0, 2.0).view(1, self.n_heads, 1, 1).to(dtype)

    def _project_qkv(
        self, x_norm: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q, k, v = self.qkv_proj(x_norm).split(self.split_sizes, dim=-1)
        q = split_heads(q, self.n_heads)
        k = split_heads(k, self.n_kv_heads)
        v = split_heads(v, self.n_kv_heads)
        return q, k, v

    def _apply_diff_or_std_attn(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        bias_1: Optional[torch.Tensor],
        bias_2: Optional[torch.Tensor] = None,
        rope_q: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        rope_k: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        n_fast_k: int = 0,
    ) -> torch.Tensor:
        """Compute either Excitatory-Inhibitory Diff-Attention or standard SDPA.

        RoPE (when provided) is applied ONLY to the first `n_fast_k` Fast Timeline keys so Living Brain
        Cells remain strictly position-invariant (`tau = inf`).
        """
        drop_p = self.dropout if self.training else 0.0
        if not self.use_diff_attn:
            qn = self.q_norm(q)
            kn = self.k_norm(k)
            if rope_q is not None:
                qn = apply_rope(qn, rope_q[0], rope_q[1])
            if rope_k is not None and n_fast_k > 0:
                k_fast = apply_rope(kn[:, :, :n_fast_k], rope_k[0], rope_k[1])
                kn = torch.cat([k_fast, kn[:, :, n_fast_k:]], dim=2) if n_fast_k < kn.shape[2] else k_fast
            return sdpa_with_additive_bias(qn, kn, v, attn_bias=bias_1, dropout_p=drop_p)

        q1, q2 = q.chunk(2, dim=-1)
        k1, k2 = k.chunk(2, dim=-1)
        q1, q2 = self.q_norm(q1), self.q_norm(q2)
        k1, k2 = self.k_norm(k1), self.k_norm(k2)
        if rope_q is not None:
            q1 = apply_rope(q1, rope_q[0], rope_q[1])
            q2 = apply_rope(q2, rope_q[0], rope_q[1])
        if rope_k is not None and n_fast_k > 0:
            k1_f = apply_rope(k1[:, :, :n_fast_k], rope_k[0], rope_k[1])
            k2_f = apply_rope(k2[:, :, :n_fast_k], rope_k[0], rope_k[1])
            if n_fast_k < k1.shape[2]:
                k1 = torch.cat([k1_f, k1[:, :, n_fast_k:]], dim=2)
                k2 = torch.cat([k2_f, k2[:, :, n_fast_k:]], dim=2)
            else:
                k1, k2 = k1_f, k2_f

        a_pos = sdpa_with_additive_bias(q1, k1, v, attn_bias=bias_1, dropout_p=drop_p)
        a_neg = sdpa_with_additive_bias(q2, k2, v, attn_bias=(bias_1 if bias_2 is None else bias_2), dropout_p=drop_p)
        lam = self._diff_lambda(a_pos.dtype)
        assert self.diff_norm is not None
        return self.diff_norm(a_pos - lam * a_neg) * (1.0 - self.lambda_init)

    def _finish_block(self, x: torch.Tensor, x_norm: torch.Tensor, attn_out: torch.Tensor) -> torch.Tensor:
        merged = merge_heads(attn_out)
        if self.attn_gate_down is not None and self.attn_gate_up is not None:
            gate = torch.sigmoid(self.attn_gate_up(self.attn_gate_down(x_norm)))
            merged = merged * gate
        attn_scale = F.softplus(self.raw_attn_scale).to(x.dtype)
        x = x + attn_scale * self.res_drop(self.attn_post_norm(self.o_proj(merged)))
        ffn_scale = F.softplus(self.raw_ffn_scale).to(x.dtype)
        return x + ffn_scale * self.res_drop(self.ffn_post_norm(self.ffn(self.ffn_pre_norm(x))))

    def forward_timeline(
        self,
        h_fast: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cells: Optional[torch.Tensor] = None,
        cell_log_mass: Optional[torch.Tensor] = None,
        cell_alive: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Update Fast Sensory-Motor Timeline `(B, L, D)` via 1-Graph Unified Attention over `[Fast | Living Cells]`.

        Returns `(h_fast_out, k_fast, v_fast)` so Living Cells can attend to the projected sensory-motor stream.
        """
        bsz, seq_len, _ = h_fast.shape
        x_norm = self.attn_pre_norm(h_fast)
        q_f, k_f, v_f = self._project_qkv(x_norm)

        # Asymmetric Bidirectional FoX cumulative log-retention over Fast Timeline
        if self.fox_proj is not None:
            log_ret = F.logsigmoid(self.fox_proj(x_norm).float()).transpose(1, 2)  # (B, H, L)
            g_f = log_ret.cumsum(dim=-1)
            g_fut = (
                F.logsigmoid(self.fox_future_proj(x_norm).float()).transpose(1, 2).cumsum(dim=-1)
                if self.fox_future_proj is not None
                else None
            )
            fast_bias = compute_fox_log_bias(
                g_f,
                g_f,
                causal=True,
                g_fut=g_fut,
                future_lookahead_ticks=self.future_lookahead_ticks,
            )
        else:
            idx = torch.arange(seq_len, device=h_fast.device)
            allow_fut = self.future_lookahead_ticks
            mask_out = ((idx[None, :] - idx[:, None]) > allow_fut)[None, None]
            fast_bias = torch.zeros((bsz, self.n_heads, seq_len, seq_len), device=h_fast.device, dtype=torch.float32)
            fast_bias = fast_bias.masked_fill(mask_out, float("-inf"))

        # Concatenate Living Active Brain Cells onto KV (exact Log-Mass-Decay attention, tau=inf!)
        if cells is not None and cell_log_mass is not None and cell_alive is not None:
            c_norm = self.attn_pre_norm(cells)
            _, k_c, v_c = self._project_qkv(c_norm)
            k_all = torch.cat([k_f, k_c], dim=2)
            v_all = torch.cat([v_f, v_c], dim=2)
            cell_bias = torch.where(
                cell_alive,
                cell_log_mass.float(),
                torch.full_like(cell_log_mass.float(), float("-inf")),
            )  # (B_or_1, K)
            cell_bias = cell_bias[:, None, None, :].expand(bsz, self.n_heads, seq_len, cells.shape[1])
            total_bias = torch.cat([fast_bias, cell_bias], dim=-1)
        else:
            k_all, v_all, total_bias = k_f, v_f, fast_bias

        attn_out = self._apply_diff_or_std_attn(
            q_f,
            k_all,
            v_all,
            bias_1=total_bias,
            rope_q=(cos, sin),
            rope_k=(cos, sin),
            n_fast_k=seq_len,
        )
        return self._finish_block(h_fast, x_norm, attn_out), k_f, v_f

    def forward_cells(
        self,
        cells: torch.Tensor,
        cell_log_mass: torch.Tensor,
        cell_alive: torch.Tensor,
        k_fast: torch.Tensor,
        v_fast: torch.Tensor,
        edges: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Update Flat-Async Active Brain Cells `(B, K, D)` over `[Peer Cells (3-WL Synapses) | Fast Timeline]`."""
        bsz, n_cells, _ = cells.shape
        seq_len = k_fast.shape[2]
        x_norm = self.attn_pre_norm(cells)
        q_c, k_c, v_c = self._project_qkv(x_norm)

        # Peer cell log-mass bias (Theorem 1 exact invariance under split!)
        mass_bias = torch.where(
            cell_alive,
            cell_log_mass.float(),
            torch.full_like(cell_log_mass.float(), float("-inf")),
        )  # (B_or_1, K)
        peer_bias_1 = mass_bias[:, None, None, :].expand(bsz, self.n_heads, n_cells, n_cells)
        peer_bias_2 = peer_bias_1

        # Add 3-WL Living Synapse pairwise attention bias
        cond_delta: Optional[torch.Tensor] = None
        if self.use_living_synapses and edges is not None and self.syn_norm is not None:
            assert self.syn_to_bias is not None and self.syn_to_cond is not None and self.raw_syn_scale is not None
            e_n = self.syn_norm(edges)
            sb = self.syn_to_bias(e_n).float().permute(0, 3, 1, 2)  # (B, bias_ch, K, K)
            if self.use_diff_attn:
                sb1, sb2 = sb.chunk(2, dim=1)
                peer_bias_1 = peer_bias_1 + sb1
                peer_bias_2 = peer_bias_2 + sb2
            else:
                peer_bias_1 = peer_bias_1 + sb
                peer_bias_2 = peer_bias_1

            # Signed Synaptic Conductance (mass-conserving non-softmax E/I channel!)
            phys_m = torch.where(
                cell_alive,
                torch.exp(cell_log_mass.float().clamp(-20.0, 20.0)),
                torch.zeros_like(cell_log_mass.float()),
            )  # (B_or_1, K)
            inv_sqrt_m = phys_m.sum(dim=-1).clamp(min=1.0).rsqrt().view(-1, 1, 1, 1)
            cond = torch.tanh(self.syn_to_cond(e_n).float()).permute(0, 3, 1, 2)  # (B, H, K, K)
            scale = F.softplus(self.raw_syn_scale.float()).clamp(max=2.0).view(1, self.n_heads, 1, 1)
            cond_w = (scale * cond * phys_m[:, None, None, :] * inv_sqrt_m).to(v_c.dtype)
            _, v_c_rep = repeat_kv(k_c, v_c, self.n_heads)
            cond_delta = torch.matmul(cond_w, v_c_rep)  # (B, H, K, head_dim)

        # Fast Timeline evidence keys (no positional decay needed — cells aggregate whole chunk!)
        fast_zero_bias = torch.zeros((bsz, self.n_heads, n_cells, seq_len), device=cells.device, dtype=torch.float32)
        bias_1 = torch.cat([peer_bias_1, fast_zero_bias], dim=-1)
        bias_2 = torch.cat([peer_bias_2, fast_zero_bias], dim=-1) if self.use_diff_attn else None

        k_all = torch.cat([k_c, k_fast], dim=2)
        v_all = torch.cat([v_c, v_fast], dim=2)

        attn_out = self._apply_diff_or_std_attn(q_c, k_all, v_all, bias_1=bias_1, bias_2=bias_2)
        if cond_delta is not None:
            attn_out = attn_out + cond_delta.to(attn_out.dtype)
        return self._finish_block(cells, x_norm, attn_out)
