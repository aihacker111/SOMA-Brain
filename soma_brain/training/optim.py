"""Hybrid Muon + AdamW optimizer for SOMA-Brain v16 (with in-place Morphogenesis moment reset)."""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn

_NEVER_MUON = (
    "cell_bank",
    "synapse_field",
    "hrf_bank",
    "readout.sub_",
    "readout.shared_head",
    "readout.hrf_",
    "cell_feedback_scale",
    "efference_aux",
    "missing_tokens",
    "lambda_q1",
    "lambda_k1",
    "lambda_q2",
    "lambda_k2",
    "fox_proj",
    "fox_future_proj",
    "syn_to_bias",
    "syn_to_cond",
    "raw_syn_scale",
)
_NO_DECAY = (
    "bias",
    "norm",
    "scale",
    "missing_tokens",
    "cell_seed",
    "cell_log_mass",
    "cell_leak_logit",
    "cell_anchor_gate",
    "cell_synapse_init",
    "topo_anchor_gate",
    "syn_leak_logit",
    "basis_weights",
    "residual_kernel",
    "residual_scale",
    "hrf_parcel_weights",
    "cell_feedback_scale",
    "sub_film_",
    "sub_bias",
    "lambda_q1",
    "lambda_k1",
    "lambda_q2",
    "lambda_k2",
    "raw_attn_scale",
    "raw_ffn_scale",
    "raw_syn_scale",
)


def _orthogonalize(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Quintic Newton-Schulz orthogonalization for Nesterov Muon."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.to(torch.bfloat16) if g.is_cuda and torch.cuda.is_bf16_supported() else g.float()
    tall = x.shape[1] > x.shape[2]
    if tall:
        x = x.mT
    x = x / x.flatten(1).norm(dim=1).clamp_min(1e-7)[:, None, None]
    for _ in range(steps):
        gram = x @ x.mT
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    return (x.mT if tall else x).to(g.dtype)


class HybridMuonAdamW(torch.optim.Optimizer):
    """Nesterov Muon (Moonlight RMS 0.2 scaling) on 2D cortex matrices; AdamW on all other parameters."""

    def __init__(
        self,
        groups: List[Dict[str, Any]],
        lr: float,
        momentum: float = 0.95,
        ns_steps: int = 5,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
    ) -> None:
        defaults = dict(
            lr=lr,
            is_muon=False,
            lr_scale=1.0,
            weight_decay=0.0,
            momentum=momentum,
            ns_steps=ns_steps,
            betas=betas,
            eps=eps,
        )
        super().__init__(groups, defaults)
        self.set_lr(lr)

    def set_lr(self, base_lr: float) -> None:
        for g in self.param_groups:
            g["lr"] = base_lr * g["lr_scale"]

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            params = [p for p in group["params"] if p.grad is not None]
            if params:
                (self._muon if group["is_muon"] else self._adamw)(group, params)
        return loss

    def _muon(self, group: Dict[str, Any], params: List[torch.Tensor]) -> None:
        by_shape: Dict[torch.Size, List[torch.Tensor]] = {}
        for p in params:
            by_shape.setdefault(p.shape, []).append(p)
        lr, mu = group["lr"], group["momentum"]
        for shape, ps in by_shape.items():
            for p in ps:
                self.state[p].setdefault("momentum", torch.zeros_like(p))
            bufs = [self.state[p]["momentum"] for p in ps]
            grads = [p.grad for p in ps]
            torch._foreach_mul_(bufs, mu)
            torch._foreach_add_(bufs, grads)
            updates = torch.stack(torch._foreach_add(grads, bufs, alpha=mu))
            dirs = list(_orthogonalize(updates, group["ns_steps"]).unbind(0))
            scale = 0.2 * math.sqrt(max(shape))
            torch._foreach_mul_(ps, 1.0 - lr * group["weight_decay"])
            torch._foreach_add_(ps, dirs, alpha=-lr * scale)

    def _adamw(self, group: Dict[str, Any], params: List[torch.Tensor]) -> None:
        by_step: Dict[int, List[torch.Tensor]] = {}
        for p in params:
            st = self.state[p]
            if not st:
                st.update(step=0, exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p))
            st["step"] += 1
            by_step.setdefault(st["step"], []).append(p)
        lr, (b1, b2) = group["lr"], group["betas"]
        for step, ps in by_step.items():
            grads = [p.grad for p in ps]
            m = [self.state[p]["exp_avg"] for p in ps]
            v = [self.state[p]["exp_avg_sq"] for p in ps]
            torch._foreach_lerp_(m, grads, 1.0 - b1)
            torch._foreach_mul_(v, b2)
            torch._foreach_addcmul_(v, grads, grads, value=1.0 - b2)
            denom = torch._foreach_sqrt(v)
            torch._foreach_div_(denom, math.sqrt(1.0 - b2**step))
            torch._foreach_add_(denom, group["eps"])
            torch._foreach_mul_(ps, 1.0 - lr * group["weight_decay"])
            torch._foreach_addcdiv_(ps, m, denom, value=-lr / (1.0 - b1**step))


def build_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float = 0.15,
    use_muon: bool = True,
    muon_scale: float = 1.0,
) -> HybridMuonAdamW:
    groups: Dict[Tuple[bool, float, float], List[nn.Parameter]] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_2d = p.ndim == 2 and min(p.shape) >= 16
        is_muon = bool(use_muon) and is_2d and not any(tok in name for tok in _NEVER_MUON)
        no_decay = p.ndim < 2 or any(tok in name for tok in _NO_DECAY)
        decay = 0.0 if no_decay else float(weight_decay)
        scale = float(muon_scale) if is_muon else 1.0
        groups.setdefault((is_muon, scale, decay), []).append(p)
    param_groups = [
        {"params": ps, "is_muon": is_muon, "lr_scale": scale, "weight_decay": decay}
        for (is_muon, scale, decay), ps in groups.items()
    ]
    return HybridMuonAdamW(param_groups, lr=lr)


@torch.no_grad()
def reset_cell_moments(optimizer: HybridMuonAdamW, model: nn.Module, slots: Iterable[int]) -> None:
    """Zero AdamW momentum strictly on newly born daughter cell slots after Pareto Mitosis."""
    slot_list = list(slots)
    if not slot_list:
        return
    bank = getattr(model, "cell_bank", None)
    if bank is None:
        return
    for p in bank.parameters():
        st = optimizer.state.get(p)
        if not st or p.ndim == 0 or p.shape[0] <= max(slot_list):
            continue
        for key in ("exp_avg", "exp_avg_sq", "momentum"):
            buf = st.get(key)
            if isinstance(buf, torch.Tensor) and buf.shape == p.shape:
                buf[slot_list] = 0.0


class ModelEMA:
    """Exponential Moving Average of model weights (critical for OOD generalization)."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.shadow: Dict[str, torch.Tensor] = {}
        self.backup: Dict[str, torch.Tensor] = {}
        for k, v in model.state_dict().items():
            if v.is_floating_point():
                self.shadow[k] = v.detach().clone()

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)

    @torch.no_grad()
    def sync_prefix(self, model: nn.Module, prefix: str) -> None:
        """Sync shadow tensors matching `prefix` after in-place Morphogenesis without resetting other layers."""
        for k, v in model.state_dict().items():
            if k.startswith(prefix) and k in self.shadow:
                self.shadow[k].copy_(v.detach())

    @torch.no_grad()
    def apply_to(self, model: nn.Module) -> None:
        self.backup = {}
        sd = model.state_dict()
        for k, v in self.shadow.items():
            if k in sd:
                self.backup[k] = sd[k].detach().clone()
                sd[k].copy_(v)

    @torch.no_grad()
    def restore(self, model: nn.Module) -> None:
        if not self.backup:
            return
        sd = model.state_dict()
        for k, v in self.backup.items():
            if k in sd:
                sd[k].copy_(v)
        self.backup = {}
