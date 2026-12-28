"""SOMA-Brain v16 Organism (`<= 5,000,000` trainable parameters) for Algonauts Project 2027.

Architecture:
  1. `MultimodalSensoryEncoder`: fuses 6 synchronized ~2.01 Hz gameplay streams with Modality Dropout.
  2. `BrainLivingGraphBlock` stack + `FlatAsyncBrainCellBank` (`K: 12 -> 32` via Theorem 1 Zero-Shock Mitosis)
     + `LivingSynapseField` (3-WL Dynamic Functional Connectivity `E_t` + Signed Synaptic Conductance):
       - Runs `T_cycles` coupled neural-time reflection passes between the Fast Sensory-Motor Timeline
         and the Flat-Async Multi-Timescale Brain Cells, carrying `(cells, edges)` across continuous chunks!
  3. `BiophysicalHRFBank`: strictly causal Double-Gamma hemodynamic convolution (`0..18 s`) transforming
     concatenated `[Fast Timeline | Cell Readout]` from Neural Time (~2.01 Hz) -> BOLD Time (TR = 1.49 s).
  4. `AnatomicalSubjectReadout`: shared universal brain topography (`512 -> 1,134`) + low-rank subject
     adaptation (`rank=32`) + FiLM modulation across the 5 CNeuroMod subjects.
  5. `EfferenceCopyAuxHeads` (train-only): predicts next-tick physical motor kinematics, visual latent,
     and low-level surprise in Neural Time — driving cerebellar & basal ganglia forward-model learning.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ExperimentConfig
from ..core.block import BrainLivingGraphBlock
from ..core.cells import FlatAsyncBrainCellBank
from ..core.hrf import BiophysicalHRFBank
from ..core.primitives import RMSNorm, build_rope_cache
from ..core.synapses import LivingSynapseField
from ..encoders.modality_fusion import MultimodalSensoryEncoder


@dataclass
class BrainCarryState:
    """Continuous recurrent brain state carried across sequential gameplay chunks."""

    cells: torch.Tensor       # (B, K_max, D)
    edges: torch.Tensor       # (B, K_max, K_max, d_e)
    hrf_tail: torch.Tensor    # (B, n_lags - 1, 2*D)

    def detach(self) -> "BrainCarryState":
        return BrainCarryState(
            cells=self.cells.detach(),
            edges=self.edges.detach(),
            hrf_tail=self.hrf_tail.detach(),
        )


@dataclass
class BrainForwardOutput:
    fmri_pred: torch.Tensor                   # (B, T_trs, 1134)
    carry: BrainCarryState
    aux_next_motor: Optional[torch.Tensor]    # (B, L - 1, motor_dim)
    aux_next_vis: Optional[torch.Tensor]      # (B, L - 1, d_model)
    aux_next_lowlevel: Optional[torch.Tensor] # (B, L - 1, lowlevel_dim)
    vis_target: Optional[torch.Tensor]        # (B, L - 1, d_model) detached encoded visual latent
    dynamic_fc: Optional[torch.Tensor]        # (B, K_max, K_max, d_e) live 3-WL synapse state


class AnatomicalSubjectReadout(nn.Module):
    """Shared universal brain topography + per-subject FiLM & Low-Rank Adapter + Per-Parcel/Subject HRF Mixing.

    Supports both single-basis `(B, T, d_in)` and multi-basis `(B, M_b, T, d_in)` HRF inputs:
    when `M_b > 1`, EVERY parcel in EVERY subject learns its own exact vascular HRF latency, width, and
    pre-action readiness combination via `(1 + S) * P * M_b` (~27K) biophysical weights!
    """

    def __init__(
        self,
        d_in: int = 512,
        n_parcels: int = 1134,
        n_subjects: int = 5,
        lora_rank: int = 24,
        dropout: float = 0.30,
        n_hrf_bases: int = 1,
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.n_parcels = int(n_parcels)
        self.n_subjects = int(n_subjects)
        self.lora_rank = int(lora_rank)
        self.n_hrf_bases = max(1, int(n_hrf_bases))

        # Amplitude-preserving per-channel scale (NEVER per-TR RMSNorm before BOLD readout, which would destroy
        # quiet-vs-intense BOLD amplitude modulation across time!)
        self.in_scale = nn.Parameter(torch.ones(d_in))
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        # Shared universal human brain topography across all subjects
        self.shared_head = nn.Linear(d_in, n_parcels, bias=True)
        nn.init.normal_(self.shared_head.weight, std=1.0 / math.sqrt(d_in))
        nn.init.zeros_(self.shared_head.bias)

        # Subject-specific FiLM gain/shift + low-rank adapter Delta_W_s = U_s @ V_s
        self.sub_film_gamma = nn.Parameter(torch.zeros(n_subjects, d_in))
        self.sub_film_beta = nn.Parameter(torch.zeros(n_subjects, d_in))
        self.sub_lora_v = nn.Parameter(torch.randn(n_subjects, d_in, lora_rank) * (0.1 / math.sqrt(d_in)))
        self.sub_lora_u = nn.Parameter(torch.zeros(n_subjects, lora_rank, n_parcels))
        self.sub_bias = nn.Parameter(torch.zeros(n_subjects, n_parcels))

        # Exact Biophysical Per-Parcel & Per-Subject Multi-Basis HRF Weights (init to pure canonical basis 0!)
        if self.n_hrf_bases > 1:
            init_shared = torch.zeros(self.n_hrf_bases, n_parcels)
            init_shared[0, :] = 1.0
            self.hrf_parcel_weights = nn.Parameter(init_shared)  # (M_b, P)
            self.hrf_sub_delta = nn.Parameter(torch.zeros(n_subjects, self.n_hrf_bases, n_parcels))  # (S, M_b, P)
        else:
            self.hrf_parcel_weights = None
            self.hrf_sub_delta = None

    def _project_single(self, h_bold: torch.Tensor, subject_idx: torch.Tensor) -> torch.Tensor:
        h = h_bold * self.in_scale.to(h_bold.dtype)
        gamma = 1.0 + 0.5 * torch.tanh(self.sub_film_gamma[subject_idx]).unsqueeze(1)  # (B, 1, D)
        beta = self.sub_film_beta[subject_idx].unsqueeze(1)
        h_mod = self.drop(h * gamma + beta)

        y_shared = self.shared_head(h_mod)
        v_s = self.sub_lora_v[subject_idx]
        u_s = self.sub_lora_u[subject_idx]
        y_sub = torch.bmm(torch.bmm(h_mod, v_s), u_s) + self.sub_bias[subject_idx].unsqueeze(1)
        return y_shared + y_sub

    def forward(self, h_bold: torch.Tensor, subject_idx: torch.Tensor) -> torch.Tensor:
        """Map `(B, T, d_in)` OR `(B, M_b, T, d_in)` + `subject_idx (B,)` -> `(B, T, 1134)`."""
        if h_bold.ndim == 3:
            return self._project_single(h_bold, subject_idx)

        bsz, m_b, n_t, dim = h_bold.shape
        # Normalize each basis independently (basis 0 = canonical, bases 1..M_b-1 = derivatives / pre-action)
        h_flat = h_bold.reshape(bsz * m_b, n_t, dim)
        sub_rep = subject_idx.unsqueeze(1).expand(bsz, m_b).reshape(bsz * m_b)
        y_bases = self._project_single(h_flat, sub_rep).reshape(bsz, m_b, n_t, self.n_parcels)

        if self.hrf_parcel_weights is None or self.hrf_sub_delta is None:
            return y_bases[:, 0]
        w_hrf = self.hrf_parcel_weights.unsqueeze(0) + self.hrf_sub_delta[subject_idx]  # (B, M_b, P)
        return (y_bases * w_hrf.unsqueeze(2).to(y_bases.dtype)).sum(dim=1)  # (B, T, P)


class CellToTimelineReadout(nn.Module):
    """Mass-conserving cross-attention reading Living Brain Cells back onto each neural tick."""

    def __init__(self, d_model: int = 256, n_heads: int = 8) -> None:
        super().__init__()
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads
        self.q_norm = RMSNorm(d_model)
        self.kv_norm = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_norm = RMSNorm(d_model)

    def forward(
        self,
        h_fast: torch.Tensor,
        cells: torch.Tensor,
        cell_log_mass: torch.Tensor,
        cell_alive: torch.Tensor,
    ) -> torch.Tensor:
        """Read living cells `(B, K, D)` at each tick `(B, L, D)` preserving Theorem 1 invariance."""
        bsz, seq_len, _ = h_fast.shape
        n_cells = cells.shape[1]
        q = self.q_proj(self.q_norm(h_fast)).reshape(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        c_n = self.kv_norm(cells)
        k = self.k_proj(c_n).reshape(bsz, n_cells, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(c_n).reshape(bsz, n_cells, self.n_heads, self.head_dim).transpose(1, 2)
        bias = torch.where(
            cell_alive,
            cell_log_mass.float(),
            torch.full_like(cell_log_mass.float(), float("-inf")),
        )[:, None, None, :].expand(bsz, self.n_heads, seq_len, n_cells)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype), is_causal=False)
        return self.out_norm(self.o_proj(out.transpose(1, 2).flatten(2)))


class EfferenceCopyAuxHeads(nn.Module):
    """Neural-time predictive forward model (next motor kinematics, visual latent, sensory surprise)."""

    def __init__(self, d_model: int, motor_dim: int, lowlevel_dim: int) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.next_motor = nn.Linear(d_model, motor_dim, bias=True)
        self.next_vis = nn.Linear(d_model, d_model, bias=False)
        self.next_lowlevel = nn.Linear(d_model, lowlevel_dim, bias=True)

    def forward(self, h_neural: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.norm(h_neural[:, :-1, :])
        return self.next_motor(h), self.next_vis(h), self.next_lowlevel(h)


class SOMABrainModel(nn.Module):
    """Complete SOMA-Brain v16 Multimodal Living-Graph Brain Encoder (<= 5,000,000 params)."""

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
            feature_noise_std=m.feature_noise_std,
            temporal_cutout_prob=m.temporal_cutout_prob,
            use_thalamocortical_skip=m.use_thalamocortical_skip,
        )
        self.cell_bank = FlatAsyncBrainCellBank(
            d_model=d,
            n_cells_init=m.n_cells_init,
            n_cells_max=m.n_cells_max,
            slow_cell_frac=m.slow_cell_frac,
        )
        self.synapse_field: Optional[LivingSynapseField] = (
            LivingSynapseField(d_model=d, synapse_dim=m.synapse_dim) if m.use_living_synapses else None
        )
        self.core_layers = nn.ModuleList(
            [
                BrainLivingGraphBlock(
                    d_model=d,
                    n_heads=m.n_heads,
                    n_kv_heads=m.n_kv_heads,
                    mlp_hidden=m.mlp_hidden,
                    ffn_act=m.ffn_act,
                    use_diff_attn=m.use_diff_attn,
                    use_attn_gate=m.use_attn_gate,
                    attn_gate_rank=m.attn_gate_rank,
                    use_fox=m.use_fox,
                    fox_min_halflife=m.fox_min_halflife,
                    fox_max_halflife=m.fox_max_halflife,
                    future_lookahead_ticks=m.future_lookahead_ticks,
                    use_living_synapses=m.use_living_synapses,
                    synapse_dim=m.synapse_dim,
                    dropout=m.dropout,
                    layer_idx=idx,
                )
                for idx in range(m.n_layers)
            ]
        )
        self.cell_readout = CellToTimelineReadout(d_model=d, n_heads=m.n_heads)
        self.cell_feedback_scale = nn.Parameter(torch.tensor(math.log(math.expm1(0.35))))
        # Balanced initial amplitudes across [h_fast (accumulated cortex), z_cells (unit RMS), _thalamo (direct sensory)]
        self.stream_out_scales = nn.Parameter(torch.tensor([0.35, 0.50, 1.0]))
        self.neural_out_dim = 3 * d if m.use_thalamocortical_skip else 2 * d
        self.hrf_bank = BiophysicalHRFBank(
            d_in=self.neural_out_dim,
            sub_steps_per_tr=cfg.data.sub_steps_per_tr,
            tr=cfg.data.tr,
            n_lags_ticks=m.hrf_lags_ticks,
            n_basis=m.hrf_basis_k,
            future_ticks=m.hrf_future_ticks,
        )
        n_hrf_bases = self.hrf_bank.num_multi_bases if m.use_per_parcel_hrf else 1
        self.readout = AnatomicalSubjectReadout(
            d_in=self.neural_out_dim,
            n_parcels=cfg.data.n_parcels,
            n_subjects=len(cfg.data.subjects),
            lora_rank=m.subject_lora_rank,
            dropout=m.readout_dropout,
            n_hrf_bases=n_hrf_bases,
        )
        self.efference_aux: Optional[EfferenceCopyAuxHeads] = (
            EfferenceCopyAuxHeads(d_model=d, motor_dim=cfg.features.motor_dim, lowlevel_dim=cfg.features.lowlevel_dim)
            if m.use_efference_aux
            else None
        )

    def init_carry(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> BrainCarryState:
        cells = self.cell_bank.initial_cells(batch_size, device=device, dtype=dtype)
        if self.synapse_field is not None:
            edges = self.synapse_field.init_edges(batch_size, self.cell_bank.n_cells_max, device=device, dtype=dtype)
        else:
            edges = torch.zeros(
                (batch_size, self.cell_bank.n_cells_max, self.cell_bank.n_cells_max, self.cfg.model.synapse_dim),
                device=device,
                dtype=dtype,
            )
        hrf_tail = torch.zeros(
            (batch_size, max(0, self.hrf_bank.n_lags_ticks - 1), self.neural_out_dim),
            device=device,
            dtype=dtype,
        )
        return BrainCarryState(cells=cells, edges=edges, hrf_tail=hrf_tail)

    def forward(
        self,
        streams: Dict[str, torch.Tensor],
        subject_idx: torch.Tensor,
        carry: Optional[BrainCarryState] = None,
        present_mask: Optional[Dict[str, torch.Tensor]] = None,
        return_aux: bool = True,
    ) -> BrainForwardOutput:
        h_in, encoded_mods = self.sensory_encoder(streams, present_mask=present_mask)
        bsz, seq_len, _ = h_in.shape
        device, dtype = h_in.device, h_in.dtype

        if carry is None:
            carry = self.init_carry(bsz, device=device, dtype=dtype)
        cells = carry.cells.to(device=device, dtype=dtype)
        edges = carry.edges.to(device=device, dtype=dtype)

        e0 = (
            self.synapse_field.init_edges(1, self.cell_bank.n_cells_max, device=device, dtype=dtype)
            if self.synapse_field is not None
            else None
        )
        cell_log_mass = self.cell_bank.cell_log_mass.unsqueeze(0)  # (1, K_max)
        cell_alive = self.cell_bank.alive_mask.unsqueeze(0)        # (1, K_max)
        phys_mass = self.cell_bank.physical_mass()                 # (1, K_max)

        # RoPE cache for Fast Timeline (exact qk_dim = head_dim // 2 when Diff-Attn is active)
        rope_dim = self.core_layers[0].qk_dim
        cos, sin = build_rope_cache(seq_len, rope_dim, device=device, dtype=dtype, base=self.cfg.model.rope_base)

        # Streaming Causal Multi-Window Living Cells & 3-WL Dynamic Functional Connectivity:
        #   - Pass 1 runs the full continuous FoX sensory-motor timeline (preserving 60s halflives!).
        #   - Living Cells (cells_w, E_w) then step CAUSALLY over fixed windows (`cell_window_trs * r`, default 24 ticks ≈ 12s)
        #     so slow PFC/DMN dynamics truly EVOLVE over gameplay time with ZERO train-vs-eval length mismatch!
        #   - Optional Cycle 2 injects time-varying top-down cell feedback back into the sensory-motor cortex!
        h_fast = h_in
        k_last = v_last = None
        for layer in self.core_layers:
            h_fast, k_last, v_last = layer.forward_timeline(
                h_fast,
                cos=cos,
                sin=sin,
                cells=cells,
                cell_log_mass=cell_log_mass,
                cell_alive=cell_alive,
            )
        assert k_last is not None and v_last is not None

        win_trs = int(getattr(self.cfg.model, "cell_window_trs", 0))
        win_ticks = (win_trs * self.cfg.data.sub_steps_per_tr) if win_trs > 0 else seq_len
        z_cell_chunks = []
        for t_s in range(0, seq_len, win_ticks):
            t_e = min(seq_len, t_s + win_ticks)
            prev_cells = cells
            k_w = k_last[:, :, t_s:t_e, :]
            v_w = v_last[:, :, t_s:t_e, :]
            cand_cells = cells
            for layer in self.core_layers:
                cand_cells = layer.forward_cells(
                    cand_cells,
                    cell_log_mass=cell_log_mass,
                    cell_alive=cell_alive,
                    k_fast=k_w,
                    v_fast=v_w,
                    edges=edges if self.synapse_field is not None else None,
                )
            cells = self.cell_bank.leaky_update(prev_cells, cand_cells)
            if self.synapse_field is not None:
                edges = self.synapse_field.update(edges, cells, e0=e0, node_mass=phys_mass)
            z_w = self.cell_readout(h_fast[:, t_s:t_e, :], cells, cell_log_mass=cell_log_mass, cell_alive=cell_alive)
            z_cell_chunks.append(z_w)
        z_cells = torch.cat(z_cell_chunks, dim=1)  # (B, L, D) true time-varying living cell trajectory!

        # Cycle 2 top-down feedback: enrich fast sensory-motor cortex with time-varying living cell trajectory
        if int(self.cfg.model.t_cycles) >= 2:
            fb_scale = F.softplus(self.cell_feedback_scale.float()).clamp(max=1.5).to(dtype)
            h_fast = h_fast + fb_scale * z_cells
            for layer in self.core_layers:
                h_fast, _, _ = layer.forward_timeline(
                    h_fast,
                    cos=cos,
                    sin=sin,
                    cells=None,
                )

        # Dual-Stream Neural Representation: [Fast Associative | Time-Varying Living Cells | Direct Thalamocortical Skip]
        s0 = self.stream_out_scales[0].to(dtype)
        s1 = self.stream_out_scales[1].to(dtype)
        s2 = self.stream_out_scales[2].to(dtype)
        if self.cfg.model.use_thalamocortical_skip and "_thalamo" in encoded_mods:
            z_neural = torch.cat([h_fast * s0, z_cells * s1, encoded_mods["_thalamo"] * s2], dim=-1)  # (B, L, 3*D)
        else:
            z_neural = torch.cat([h_fast * s0, z_cells * s1], dim=-1)  # (B, L, 2*D)

        # Biophysical Multi-Basis HRF Convolution -> Per-Parcel & Per-Subject Vascular Mixing -> fMRI BOLD!
        h_bold, new_hrf_tail = self.hrf_bank(
            z_neural,
            prev_tail=carry.hrf_tail,
            return_multi_basis=bool(self.cfg.model.use_per_parcel_hrf),
        )
        fmri_pred = self.readout(h_bold, subject_idx)

        aux_motor = aux_vis = aux_ll = vis_tgt = None
        if return_aux and self.efference_aux is not None and seq_len > 1:
            aux_motor, aux_vis, aux_ll = self.efference_aux(h_fast)
            if "vis" in encoded_mods:
                vis_tgt = encoded_mods["vis"][:, 1:, :].detach()

        next_carry = BrainCarryState(cells=cells, edges=edges, hrf_tail=new_hrf_tail)
        return BrainForwardOutput(
            fmri_pred=fmri_pred,
            carry=next_carry,
            aux_next_motor=aux_motor,
            aux_next_vis=aux_vis,
            aux_next_lowlevel=aux_ll,
            vis_target=vis_tgt,
            dynamic_fc=edges if self.synapse_field is not None else None,
        )

    def param_budget_report(self) -> Dict[str, int]:
        def _cnt(mod: Optional[nn.Module]) -> int:
            return sum(p.numel() for p in mod.parameters() if p.requires_grad) if mod is not None else 0

        report = {
            "sensory_encoder": _cnt(self.sensory_encoder),
            "cortex_blocks": _cnt(self.core_layers),
            "cell_bank_and_readout": (
                _cnt(self.cell_bank)
                + _cnt(self.cell_readout)
                + int(self.cell_feedback_scale.numel())
                + int(self.stream_out_scales.numel())
            ),
            "living_synapses_3wl": _cnt(self.synapse_field),
            "biophysical_hrf": _cnt(self.hrf_bank),
            "anatomical_readout": _cnt(self.readout),
            "efference_aux": _cnt(self.efference_aux),
        }
        report["total_trainable"] = sum(report.values())
        return report
