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

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import FeatureConfig
from ..core.primitives import RMSNorm

MODALITY_ORDER = ("vis", "aud", "motor", "action_sem", "event_sem", "lowlevel")


class ModalityBottleneck(nn.Module):
    """Low-rank projection + RMSNorm + learnable residual gate for one sensory/motor stream."""

    def __init__(self, in_dim: int, d_model: int, hidden_dim: Optional[int] = None, dropout: float = 0.05) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.in_norm = RMSNorm(in_dim)
        if hidden_dim is not None and hidden_dim < in_dim and hidden_dim < d_model:
            self.proj = nn.Sequential(
                nn.Linear(in_dim, hidden_dim, bias=False),
                RMSNorm(hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, d_model, bias=False),
            )
        elif hidden_dim is not None and in_dim < d_model:
            self.proj = nn.Sequential(
                nn.Linear(in_dim, hidden_dim, bias=False),
                RMSNorm(hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, d_model, bias=False),
            )
        else:
            self.proj = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(in_dim, d_model, bias=False),
            )
        self.out_norm = RMSNorm(d_model)
        self.scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_norm(self.proj(self.in_norm(x))) * F.softplus(self.scale).to(x.dtype)


class MultimodalSensoryEncoder(nn.Module):
    """Fuses 6 synchronized gameplay streams into neural-time tokens `(B, L, d_model)`."""

    def __init__(
        self,
        feat_cfg: FeatureConfig,
        d_model: int = 256,
        dropout: float = 0.10,
        modality_dropout: Optional[Dict[str, float]] = None,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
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
        # Lightweight gated cross-modal fusion
        self.fuse_norm = RMSNorm(d_model)
        self.fuse_gate = nn.Linear(d_model, d_model, bias=True)
        self.fuse_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.zeros_(self.fuse_gate.weight)
        nn.init.constant_(self.fuse_gate.bias, 1.0)
        self.out_norm = RMSNorm(d_model)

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
                h_m = self.encoders[name](streams[name].to(device=device, dtype=dtype))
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
        for name in MODALITY_ORDER:
            k_m = active_flags[name]
            miss = self.missing_tokens[name].to(device=device, dtype=dtype)
            fused = fused + k_m * encoded[name] + (1.0 - k_m) * miss

        fused_n = self.fuse_norm(fused)
        fused = fused + self.fuse_proj(fused_n) * torch.sigmoid(self.fuse_gate(fused_n))
        return self.out_norm(fused), encoded
