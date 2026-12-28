"""Flat-Async Multi-Timescale Active Brain Cell Bank + Theorem 1 Zero-Shock Pareto Mitosis.

Implements SOMA-LMG v15.1/v16's collective flat cell population:
  - Fixed-pool `K_max` cell slots (`K_init` alive initially) so parameter count NEVER grows past the 5M cap.
  - Heterogeneous asynchronous timescales `tau_k`: ~75% fast reflex cells (visual/motor/cerebellar timescales)
    and ~25% slow deep-think cells (frontoparietal/DMN/subcortical value timescales).
  - Exact Theorem 1 Zero-Shock Split (`pareto_mitosis`): splits the highest-stress cell `p -> (p, c)` by
    cloning state, halving physical mass (`log_mass -= ln(2)` on both `p` and `c`), and cloning synaptic
    connectivity rows/columns identically -> 0.000000 forward perturbation!
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn


class FlatAsyncBrainCellBank(nn.Module):
    """Fixed-pool Flat-Async Multi-Timescale Brain Cells with exact Theorem 1 Zero-Shock Mitosis."""

    def __init__(
        self,
        d_model: int = 256,
        n_cells_init: int = 12,
        n_cells_max: int = 32,
        slow_cell_frac: float = 0.25,
    ) -> None:
        super().__init__()
        if n_cells_init < 1 or n_cells_init > n_cells_max:
            raise ValueError(f"Invalid cell counts: init={n_cells_init}, max={n_cells_max}")
        self.d_model = int(d_model)
        self.n_cells_init = int(n_cells_init)
        self.n_cells_max = int(n_cells_max)
        self.slow_cell_frac = float(slow_cell_frac)

        # Learnable initial resting state per functional brain cell
        self.cell_seed = nn.Parameter(torch.randn(n_cells_max, d_model) * (1.0 / math.sqrt(d_model)))
        # Physical log-mass (Theorem 1 Split: log_mass -= ln(2) on parent & child!)
        self.cell_log_mass = nn.Parameter(torch.zeros(n_cells_max))
        # Asynchronous leaky integration rate alpha_k = sigmoid(cell_leak_logit)
        # Fast cells (~75%): alpha in [0.45, 0.85] (fast reflex/sensory); Slow cells (~25%): alpha in [0.05, 0.22] (deep-think PFC)
        leak_init = torch.empty(n_cells_max)
        n_slow = max(1, int(round(n_cells_max * self.slow_cell_frac)))
        # Interleave initial slow cells inside the first `n_cells_init` slots so step-0 already has fast + slow!
        n_slow_init = max(1, int(round(n_cells_init * self.slow_cell_frac)))
        fast_logits = torch.linspace(0.0, 1.7, n_cells_max)
        slow_logits = torch.linspace(-2.9, -1.3, n_cells_max)
        is_slow = torch.zeros(n_cells_max, dtype=torch.bool)
        is_slow[:n_slow_init] = True
        if n_slow > n_slow_init:
            rem = min(n_slow - n_slow_init, n_cells_max - n_cells_init)
            is_slow[n_cells_init : n_cells_init + rem] = True
        for i in range(n_cells_max):
            leak_init[i] = slow_logits[i] if is_slow[i] else fast_logits[i]
        self.cell_leak_logit = nn.Parameter(leak_init)
        self.cell_anchor_gate = nn.Parameter(torch.full((n_cells_max, 1), -1.5))

        # Alive slot mask & online Pareto stress tracker (buffers, saved in checkpoint)
        alive = torch.zeros(n_cells_max, dtype=torch.bool)
        alive[:n_cells_init] = True
        self.register_buffer("alive_mask", alive, persistent=True)
        self.register_buffer("is_slow_slot", is_slow, persistent=True)
        self.register_buffer("stress_ema", torch.zeros(n_cells_max, dtype=torch.float32), persistent=True)
        self.register_buffer("grad_dir_ema", torch.zeros(n_cells_max, d_model, dtype=torch.float32), persistent=True)
        self.register_buffer("stress_steps", torch.zeros((), dtype=torch.long), persistent=True)

    @property
    def num_alive(self) -> int:
        return int(self.alive_mask.sum().item())

    def initial_cells(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Return `(B, K_max, D)` resting cell states (dead slots strictly zeroed)."""
        seeds = self.cell_seed.to(device=device, dtype=dtype)
        seeds = seeds * self.alive_mask.to(device=device, dtype=dtype).unsqueeze(-1)
        return seeds.unsqueeze(0).expand(batch_size, -1, -1).contiguous()

    def physical_mass(self) -> torch.Tensor:
        """Return `(1, K_max)` physical mass `m_k = exp(log_mass_k)` (`0.0` on dead slots)."""
        m = torch.exp(self.cell_log_mass.float().clamp(-20.0, 20.0))
        return torch.where(self.alive_mask, m, torch.zeros_like(m)).unsqueeze(0)

    def leaky_update(self, prev_cells: torch.Tensor, cand_cells: torch.Tensor) -> torch.Tensor:
        """Apply per-cell asynchronous leaky integration + resting anchor (dead slots remain 0)."""
        dtype = cand_cells.dtype
        alpha = torch.sigmoid(self.cell_leak_logit.float()).view(1, self.n_cells_max, 1).to(dtype)
        anchor = (0.15 * torch.sigmoid(self.cell_anchor_gate.float())).view(1, self.n_cells_max, 1).to(dtype)
        seed = self.cell_seed.to(dtype).unsqueeze(0)
        updated = (1.0 - alpha) * prev_cells + alpha * cand_cells + anchor * (seed - prev_cells)
        alive = self.alive_mask.to(dtype).view(1, self.n_cells_max, 1)
        return updated * alive

    @torch.no_grad()
    def record_stress(self, decay: float = 0.92) -> None:
        """Accumulate per-cell gradient conflict (Pareto stress) from `cell_seed.grad`."""
        g = self.cell_seed.grad
        if g is None:
            return
        g_f = g.detach().float()
        g_norm = g_f.norm(dim=-1)  # (K_max,)
        g_unit = g_f / g_norm.clamp(min=1e-8).unsqueeze(-1)
        ema_norm = self.grad_dir_ema.norm(dim=-1).clamp(min=1e-8)
        cos_sim = (g_unit * (self.grad_dir_ema / ema_norm.unsqueeze(-1))).sum(dim=-1).clamp(-1.0, 1.0)
        # High stress = large gradient magnitude WITH opposing gradient direction across batches!
        conflict = torch.where(self.stress_steps > 2, 0.5 * (1.0 - cos_sim), torch.ones_like(cos_sim))
        instant_stress = g_norm * (0.25 + 0.75 * conflict)
        self.stress_ema.mul_(decay).add_(instant_stress * (1.0 - decay))
        self.grad_dir_ema.mul_(decay).add_(g_unit * (1.0 - decay))
        self.stress_steps.add_(1)

    @torch.no_grad()
    def pareto_mitosis(
        self,
        max_splits: int = 1,
        eps_noise: float = 0.0,
        parent_idx: Optional[int] = None,
    ) -> List[Dict[str, float]]:
        """Execute Theorem 1 Zero-Shock Pareto Mitosis `p -> (p, c)` on highest-stress alive cell(s).

        When `eps_noise == 0.0`, splitting `p -> (p, c)` alters the network output by EXACTLY `0.0`!
        Returns list of split event metadata dicts (including `child_slot` for optimizer moment reset).
        """
        events: List[Dict[str, float]] = []
        for _ in range(int(max_splits)):
            dead_slots = torch.nonzero(~self.alive_mask, as_tuple=False).flatten()
            if dead_slots.numel() == 0:
                break
            child = int(dead_slots[0].item())
            if parent_idx is not None:
                parent = int(parent_idx)
                if not bool(self.alive_mask[parent].item()):
                    break
                parent_idx = None  # Only force first split if explicitly passed
            else:
                alive_idx = torch.nonzero(self.alive_mask, as_tuple=False).flatten()
                scores = self.stress_ema[alive_idx]
                parent = int(alive_idx[int(torch.argmax(scores).item())].item())

            # Exact Theorem 1 Conservation: clone state, split physical mass 50/50 (log_mass -= ln(2))
            self.cell_seed.data[child].copy_(self.cell_seed.data[parent])
            if eps_noise > 0.0:
                # Zero-sum symmetric perturbation keeps first-order weighted sum strictly unchanged!
                delta = torch.randn_like(self.cell_seed.data[parent]) * float(eps_noise)
                self.cell_seed.data[parent].add_(delta)
                self.cell_seed.data[child].sub_(delta)

            half_log_m = self.cell_log_mass.data[parent] - math.log(2.0)
            self.cell_log_mass.data[parent].copy_(half_log_m)
            self.cell_log_mass.data[child].copy_(half_log_m)
            self.cell_leak_logit.data[child].copy_(self.cell_leak_logit.data[parent])
            self.cell_anchor_gate.data[child].copy_(self.cell_anchor_gate.data[parent])

            self.alive_mask[child] = True
            self.is_slow_slot[child] = self.is_slow_slot[parent]
            p_stress = float(self.stress_ema[parent].item())
            # Reset stress on parent & child so the same cell doesn't split endlessly
            self.stress_ema[parent] = 0.0
            self.stress_ema[child] = 0.0
            self.grad_dir_ema[child].zero_()

            events.append(
                {
                    "parent": parent,
                    "child": child,
                    "stress": p_stress,
                    "alpha": float(torch.sigmoid(self.cell_leak_logit[parent]).item()),
                    "num_alive": self.num_alive,
                }
            )
        return events

    @staticmethod
    def split_runtime_state(
        cells: torch.Tensor,
        edges: torch.Tensor,
        parent: int,
        child: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Mirror a Theorem 1 split `(parent -> child)` on carried `(cells, edges)` tensors."""
        cells_new = cells.clone()
        cells_new[:, child, :] = cells_new[:, parent, :]
        edges_new = edges.clone()
        edges_new[:, child, :, :] = edges_new[:, parent, :, :]
        edges_new[:, :, child, :] = edges_new[:, :, parent, :]
        return cells_new, edges_new
