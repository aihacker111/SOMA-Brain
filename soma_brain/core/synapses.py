"""3-WL Co-Evolving Living Synapse Field (Dynamic Functional Connectivity E_t) for SOMA-Brain v16.

Directly ports SOMA-LMG v16's mass-conserving 3-WL living graph `(V_t, E_t)` to brain network modeling:
  1. Rank-2 Hebbian Node -> Synapse plasticity captures symmetric synchronization and asymmetric contrast
     between Active Brain Cells (e.g., Visual <-> Motor <-> Cerebellum <-> PFC).
  2. Mass-Conserving 3-WL Triangular Closure (`sum_k m_k * L[i, k] * R[k, j] / sqrt(M)`) lifts pairwise
     connectivity to transitive 3-way functional motifs while preserving exact Theorem 1 Zero-Shock Split
     and Theorem 2 Merge under physical cell mass `m_k = exp(log_mass_k)`.
  3. Multi-timescale leaky consolidation + non-destructive structural anchor `E_0`.
  4. Signed Synaptic Conductance readout (`tanh(W_c E_t) * m_j / sqrt(M)`) explicitly models both
     excitatory co-activation (+) and anti-correlated inhibition (-, e.g., DMN vs Task-Positive networks).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .primitives import RMSNorm


class LivingSynapseField(nn.Module):
    """Mass-conserving 3-WL Co-Evolving Living Synapse Field over Active Brain Cells `(B, K, K, d_e)`."""

    def __init__(self, d_model: int, synapse_dim: int = 16) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.synapse_dim = int(synapse_dim)
        de = self.synapse_dim

        # Shared uniform equivariant initialization across ALL cell pairs (i, j) so that
        # e0[p, p] == e0[p, c] == e0[c, p] == e0[c, c] -> bit-for-bit Theorem 1 Zero-Shock Split
        # even after arbitrary steps of training!
        self.cell_synapse_init = nn.Parameter(torch.zeros(1, 1, 1, de))

        # 1. Rank-2 Hebbian Node -> Synapse plasticity
        self.node_norm = RMSNorm(d_model)
        self.hebb_a = nn.Linear(d_model, 2 * de, bias=False)
        self.hebb_b = nn.Linear(d_model, 2 * de, bias=False)
        self.hebb_out = nn.Linear(de, de, bias=False)
        nn.init.normal_(self.hebb_a.weight, std=1.0 / math.sqrt(d_model))
        nn.init.normal_(self.hebb_b.weight, std=1.0 / math.sqrt(d_model))
        nn.init.normal_(self.hebb_out.weight, std=0.10 / math.sqrt(de))

        # 2. Mass-Conserving 3-WL Triangular Closure (Synapse x Synapse -> Synapse)
        self.edge_norm = RMSNorm(de)
        self.tri_proj = nn.Linear(de, 4 * de, bias=True)
        self.tri_norm = RMSNorm(de)
        self.tri_out = nn.Linear(de, de, bias=False)
        nn.init.normal_(self.tri_proj.weight, std=1.0 / math.sqrt(de))
        nn.init.zeros_(self.tri_proj.bias)
        nn.init.normal_(self.tri_out.weight, std=0.05 / math.sqrt(de))

        # 3. Non-destructive anchor + Multi-timescale leaky synaptic consolidation
        self.topo_anchor_gate = nn.Parameter(torch.full((1, 1, 1, de), -0.4))
        self.syn_leak_logit = nn.Parameter(torch.linspace(-1.2, 1.2, de))
        self.out_norm = RMSNorm(de)

    def init_edges(self, batch_size: int, n_cells: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Build strictly equivariant uniform initial connectivity `E_0` of shape `(B, K, K, d_e)`."""
        return (
            self.cell_synapse_init.to(device=device, dtype=dtype)
            .expand(batch_size, n_cells, n_cells, self.synapse_dim)
            .contiguous()
        )

    def update(
        self,
        edges: torch.Tensor,
        nodes: torch.Tensor,
        e0: Optional[torch.Tensor] = None,
        node_mass: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """One 3-WL synaptic plasticity step `(V_t, E_t) -> E_{t+1}` preserving physical node mass `m_k`."""
        _, n_nodes, _, de = edges.shape
        dtype = edges.dtype
        if e0 is not None:
            anchor_w = torch.sigmoid(self.topo_anchor_gate.float()).to(dtype)
            e_in = edges + anchor_w * e0.to(dtype)
        else:
            e_in = edges

        # Rank-2 Hebbian update
        u = self.node_norm(nodes)
        a1, a2 = F.silu(self.hebb_a(u)).chunk(2, dim=-1)
        b1, b2 = F.silu(self.hebb_b(u)).chunk(2, dim=-1)
        hebb_raw = a1.unsqueeze(2) * b1.unsqueeze(1) + a2.unsqueeze(2) * b2.unsqueeze(1)
        delta_hebb = self.hebb_out(hebb_raw)

        # Mass-Conserving 3-WL Triangular Closure: `(1 / sqrt(M)) * sum_k m_k * L[i, k] * R[k, j]`
        e_n = self.edge_norm(e_in)
        l_val, l_gate, r_val, r_gate = self.tri_proj(e_n).chunk(4, dim=-1)
        l_mat = (l_val * torch.sigmoid(l_gate)).permute(0, 3, 1, 2)  # (B, d_e, K, K)
        r_mat = (r_val * torch.sigmoid(r_gate)).permute(0, 3, 1, 2)  # (B, d_e, K, K)
        if node_mass is not None:
            m_f = node_mass.float().clamp(min=0.0)
            inv_sqrt_m = m_f.sum(dim=-1).clamp(min=1.0).rsqrt().view(-1, 1, 1, 1).to(dtype)
            l_weighted = l_mat * m_f[:, None, None, :].to(dtype)
        else:
            inv_sqrt_m = edges.new_full((1, 1, 1, 1), 1.0 / math.sqrt(max(n_nodes, 1)), dtype=dtype)
            l_weighted = l_mat
        tri_raw = (torch.matmul(l_weighted, r_mat) * inv_sqrt_m).permute(0, 2, 3, 1)
        delta_tri = self.tri_out(self.tri_norm(tri_raw))

        # Multi-timescale leaky synaptic consolidation
        alpha_e = torch.sigmoid(self.syn_leak_logit.float()).view(1, 1, 1, de).to(dtype)
        e_cand = self.out_norm(e_in + delta_hebb + delta_tri)
        return (1.0 - alpha_e) * edges + alpha_e * e_cand
