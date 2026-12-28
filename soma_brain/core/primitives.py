"""Core SOMA-LMG v16 neural primitives: RMSNorm, SwiGLU, RoPE, FoX Decay & GQA helpers."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def unit_rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (unit_rms(x.float(), self.eps) * self.weight.float()).to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden: int, act: str = "silu", dropout: float = 0.0) -> None:
        super().__init__()
        if act not in ("silu", "relu2"):
            raise ValueError(f"Unsupported SwiGLU act={act!r}")
        self.act = act
        self.w1 = nn.Linear(d_model, hidden, bias=False)
        self.w3 = nn.Linear(d_model, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.relu(self.w1(x)).square() if self.act == "relu2" else F.silu(self.w1(x))
        return self.w2(self.drop(gate * self.w3(x)))


def split_heads(x: torch.Tensor, n_heads: int) -> torch.Tensor:
    return x.reshape(x.shape[0], x.shape[1], n_heads, -1).transpose(1, 2)


def merge_heads(x: torch.Tensor) -> torch.Tensor:
    return x.transpose(1, 2).flatten(2)


def repeat_kv(k: torch.Tensor, v: torch.Tensor, n_heads: int) -> Tuple[torch.Tensor, torch.Tensor]:
    rep = n_heads // k.shape[1]
    if rep > 1:
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    return k, v


def build_rope_cache(
    seq_len: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    base: float = 10000.0,
    offset: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(half, device=device, dtype=torch.float32) / max(half, 1)))
    pos = torch.arange(offset, offset + seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return freqs.cos().to(dtype)[None, None], freqs.sin().to(dtype)[None, None]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def compute_fox_log_bias(
    g_q: torch.Tensor,
    g_k: torch.Tensor,
    causal: bool = True,
    q_offset: int = 0,
    g_fut: Optional[torch.Tensor] = None,
    future_lookahead_ticks: int = 0,
) -> torch.Tensor:
    """Compute FoX exponential forgetting log-bias `(B, H, T_q, T_k)` clamped to `[-60, 0]`.

    Supports both:
      - Strictly causal past memory (`future_lookahead_ticks == 0`).
      - Asymmetric Bidirectional FoX (`future_lookahead_ticks > 0`): long-horizon causal memory up to 60s
        on `k_pos <= q_pos` PLUS fast bounded anticipatory readiness-potential lookahead (`0 < k - q <= W_fut`)
        with zero distant-future leakage (`k - q > W_fut -> -inf`).
    """
    t_q, t_k = g_q.shape[-1], g_k.shape[-1]
    q_pos = torch.arange(q_offset, q_offset + t_q, device=g_q.device).unsqueeze(1)
    k_pos = torch.arange(t_k, device=g_q.device).unsqueeze(0)
    delta = k_pos - q_pos  # > 0 means future key

    past_diff = (g_q.float().unsqueeze(-1) - g_k.float().unsqueeze(-2)).clamp(min=-60.0, max=0.0)
    if not causal:
        return past_diff

    w_fut = max(0, int(future_lookahead_ticks))
    if w_fut == 0:
        return past_diff.masked_fill((delta > 0)[None, None], float("-inf"))

    # Future anticipatory decay: since g_fut is non-increasing cumsum <= 0, (g_fut[k] - g_fut[q]) <= 0 for k > q!
    g_f = g_k.float() if g_fut is None else g_fut.float()
    fut_diff = (g_f.unsqueeze(-2) - g_f.unsqueeze(-1)).clamp(min=-60.0, max=0.0)
    bias = torch.where((delta <= 0)[None, None], past_diff, fut_diff)
    return bias.masked_fill((delta > w_fut)[None, None], float("-inf"))


def sdpa_with_additive_bias(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_bias: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    k_rep, v_rep = repeat_kv(k, v, q.shape[1])
    if attn_bias is not None and attn_bias.dtype != q.dtype:
        attn_bias = attn_bias.to(q.dtype)
    return F.scaled_dot_product_attention(
        q, k_rep, v_rep, attn_mask=attn_bias, dropout_p=dropout_p, is_causal=False
    )
