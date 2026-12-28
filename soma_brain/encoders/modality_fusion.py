"""Multimodal Sensory-Motor Encoder with Low-Rank Bottlenecks & Structured Modality Dropout.

Maps synchronized high-rate gameplay streams (`~2.01 Hz`, 3 ticks / TR):
  - `vis`:        Frozen pretrained video representations (V-JEPA-2 / DINOv2 / Slow-R50)
  - `aud`:        Frozen pretrained audio representations (Wav2Vec-BERT-2.0 / MFCC-Mel)
  - `motor`:      16-d Game-Agnostic Left/Right-Hand Physical Motor Kinematics
  - `action_sem`: 384-d OOD-Safe Semantic Action Embeddings (all-MiniLM-L6-v2)
  - `event_sem`:  385-d OOD-Safe Semantic Game Event Embeddings + Total Activity
  - `lowlevel`:   12-d Precomputed Luminance, Optical Flow, Audio Envelope + Δ+ Surprise Spikes
into a unified `d_model = 256` neural-time representation with per-modality reliability gating and
independent Modality Dropout (proven critical for OOD generalization in Algonauts).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import FeatureConfig
from ..core.primitives import RMSNorm

MODALITY_ORDER = ("vis", "aud", "motor", "action_sem", "event_sem", "lowlevel")


class ModalityBottleneck(nn.Module):
    """Amplitude-preserving low-rank projection + learnable channel scale for one sensory/motor stream.

    Deliberately avoids per-tick RMSNorm on input/output so true temporal intensity contrast (idle vs intense
    action, dark underground vs bright sky, silence vs loud SFX) flows intact into the Biophysical HRF!
    """

    def __init__(self, in_dim: int, d_model: int, hidden_dim: Optional[int] = None, dropout: float = 0.05) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        if hidden_dim is not None and (hidden_dim < in_dim or in_dim < d_model):
            lin1 = nn.Linear(in_dim, hidden_dim, bias=True)
            lin2 = nn.Linear(hidden_dim, d_model, bias=False)
            nn.init.normal_(lin1.weight, std=math.sqrt(2.0) / math.sqrt(in_dim))
            nn.init.zeros_(lin1.bias)
            nn.init.normal_(lin2.weight, std=1.0 / math.sqrt(hidden_dim))
            self.proj = nn.Sequential(
                nn.Dropout(dropout * 0.5),
                lin1,
                nn.SiLU(),
                nn.Dropout(dropout),
                lin2,
            )
        else:
            lin = nn.Linear(in_dim, d_model, bias=False)
            nn.init.normal_(lin.weight, std=1.0 / math.sqrt(in_dim))
            self.proj = nn.Sequential(
                nn.Dropout(dropout),
                lin,
            )
        self.scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x) * F.softplus(self.scale).to(x.dtype)


class MultimodalSensoryEncoder(nn.Module):
    """Fuses 6 synchronized gameplay streams into neural-time tokens `(B, L, d_model)`."""

    def __init__(
        self,
        feat_cfg: FeatureConfig,
        d_model: int = 256,
        dropout: float = 0.10,
        modality_dropout: Optional[Dict[str, float]] = None,
        feature_noise_std: float = 0.0,
        temporal_cutout_prob: float = 0.0,
        use_thalamocortical_skip: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.feature_noise_std = float(max(0.0, feature_noise_std))
        self.temporal_cutout_prob = float(max(0.0, temporal_cutout_prob))
        self.use_thalamocortical_skip = bool(use_thalamocortical_skip)
        self.modality_dropout = dict(
            modality_dropout
            or {
                "vis": 0.15,
                "aud": 0.15,
                "motor": 0.10,
                "action_sem": 0.20,
                "event_sem": 0.30,
                "lowlevel": 0.10,
            }
        )
        # Keep high-dim projectors compact so total SOMA-Brain stays strictly <= 5M params
        # Lossless 1024-d audio uses a learned 128-d bottleneck instead of lossy offline random projection!
        self.encoders = nn.ModuleDict(
            {
                "vis": ModalityBottleneck(feat_cfg.vis_dim, d_model, hidden_dim=None, dropout=dropout),
                "aud": ModalityBottleneck(
                    feat_cfg.aud_dim, d_model, hidden_dim=(128 if feat_cfg.aud_dim > d_model else None), dropout=dropout
                ),
                "motor": ModalityBottleneck(feat_cfg.motor_dim, d_model, hidden_dim=96, dropout=dropout * 0.5),
                "action_sem": ModalityBottleneck(feat_cfg.action_sem_dim, d_model, hidden_dim=128, dropout=dropout),
                "event_sem": ModalityBottleneck(feat_cfg.event_sem_dim, d_model, hidden_dim=128, dropout=dropout),
                "lowlevel": ModalityBottleneck(feat_cfg.lowlevel_dim, d_model, hidden_dim=96, dropout=dropout * 0.5),
            }
        )
        # Learnable fallback embedding when a modality is dropped or missing on an OOD game
        self.missing_tokens = nn.ParameterDict(
            {k: nn.Parameter(torch.zeros(1, 1, d_model)) for k in MODALITY_ORDER}
        )
        # Lightweight amplitude-preserving gated cross-modal fusion
        self.fuse_norm = RMSNorm(d_model)
        self.fuse_gate = nn.Linear(d_model, d_model, bias=True)
        self.fuse_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.zeros_(self.fuse_gate.weight)
        nn.init.constant_(self.fuse_gate.bias, 1.0)

        # Dual-Stream Thalamocortical Direct Pathway: strictly segregated non-overlapping sensory/motor channels
        # bypassing the 256-d associative attention bottleneck directly into multi-basis HRF -> V1/A1/M1 readout!
        if self.use_thalamocortical_skip:
            # Partition `d_model` (256) orthogonally across all 6 streams: 96 + 48 + 32 + 32 + 24 + 24 = 256
            d_vis = (d_model * 3) // 8
            d_aud = (d_model * 3) // 16
            d_mot = d_model // 8
            d_ll = d_model // 8
            d_act = (d_model - d_vis - d_aud - d_mot - d_ll) // 2
            d_evt = d_model - d_vis - d_aud - d_mot - d_ll - d_act
            self._thalamo_dims = {
                "vis": d_vis,
                "aud": d_aud,
                "motor": d_mot,
                "lowlevel": d_ll,
                "action_sem": d_act,
                "event_sem": d_evt,
            }
            self.thalamo_projs = nn.ModuleDict(
                {name: nn.Linear(d_model, dim_m, bias=False) for name, dim_m in self._thalamo_dims.items()}
            )
            for lin_t in self.thalamo_projs.values():
                nn.init.normal_(lin_t.weight, std=1.0 / math.sqrt(d_model))
            self.thalamo_scale = nn.Parameter(torch.ones(d_model))
        else:
            self._thalamo_dims = {}
            self.thalamo_projs = None
            self.thalamo_scale = None

    def forward(
        self,
        streams: Dict[str, torch.Tensor],
        present_mask: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Encode streams into `(h_fast, encoded_by_mod)`.

        Returns `encoded_by_mod` (notably `vis` latent `(B, L, d_model)`) so the Efference-Copy auxiliary
        head can predict next-tick compressed visual dynamics in neural time!
        """
        ref = next(iter(streams.values()))
        bsz, seq_len = ref.shape[0], ref.shape[1]
        device, dtype = ref.device, ref.dtype

        encoded: Dict[str, torch.Tensor] = {}
        active_flags: Dict[str, torch.Tensor] = {}
        for name in MODALITY_ORDER:
            if name in streams and streams[name] is not None:
                x_in = streams[name].to(device=device, dtype=dtype)
                if self.training and self.feature_noise_std > 0.0 and name in ("vis", "aud", "lowlevel"):
                    x_in = x_in + torch.randn_like(x_in) * self.feature_noise_std
                h_m = self.encoders[name](x_in)
                keep = torch.ones((bsz, 1, 1), device=device, dtype=dtype)
                if present_mask is not None and name in present_mask:
                    keep = keep * present_mask[name].to(device=device, dtype=dtype).view(bsz, 1, 1)
                if self.training:
                    p_drop = float(self.modality_dropout.get(name, 0.0))
                    if p_drop > 0.0:
                        draw = (torch.rand((bsz, 1, 1), device=device) >= p_drop).to(dtype)
                        keep = keep * draw
                encoded[name] = h_m
                active_flags[name] = keep
            else:
                encoded[name] = self.missing_tokens[name].to(device=device, dtype=dtype).expand(bsz, seq_len, -1)
                active_flags[name] = torch.zeros((bsz, 1, 1), device=device, dtype=dtype)

        # Guarantee at least one modality survives per batch item during Modality Dropout
        if self.training:
            total_keep = sum(active_flags.values())  # (B, 1, 1)
            all_dropped = (total_keep < 0.5).squeeze(-1).squeeze(-1)  # (B,)
            if bool(all_dropped.any()):
                fallback = "vis" if "vis" in streams else next(iter(streams.keys()))
                active_flags[fallback] = torch.where(
                    all_dropped.view(bsz, 1, 1),
                    torch.ones_like(active_flags[fallback]),
                    active_flags[fallback],
                )

        fused = torch.zeros((bsz, seq_len, self.d_model), device=device, dtype=dtype)
        thalamo_parts = []
        for name in MODALITY_ORDER:
            k_m = active_flags[name]
            miss = self.missing_tokens[name].to(device=device, dtype=dtype)
            gated_m = k_m * encoded[name] + (1.0 - k_m) * miss
            fused = fused + gated_m
            if self.thalamo_projs is not None:
                thalamo_parts.append(self.thalamo_projs[name](gated_m))

        # Short temporal blink cutout during training (forces FoX + Streaming Cells to interpolate smoothly!)
        if self.training and self.temporal_cutout_prob > 0.0 and seq_len >= 12:
            blink_mask = torch.ones((bsz, seq_len, 1), device=device, dtype=dtype)
            for bi in range(bsz):
                if float(torch.rand(()).item()) < self.temporal_cutout_prob:
                    cut_len = int(torch.randint(2, 6, ()).item())
                    t_c = int(torch.randint(0, seq_len - cut_len + 1, ()).item())
                    blink_mask[bi, t_c : t_c + cut_len, :] = 0.0
            fused = fused * blink_mask

        if self.thalamo_projs is not None and self.thalamo_scale is not None:
            encoded["_thalamo"] = torch.cat(thalamo_parts, dim=-1) * self.thalamo_scale.to(dtype)

        fused_n = self.fuse_norm(fused)
        fused = fused + self.fuse_proj(fused_n) * torch.sigmoid(self.fuse_gate(fused_n))
        return fused, encoded
