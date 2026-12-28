"""Typed configuration loader for SOMA-Brain v16 and matched baselines."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import yaml

ALL_SUBJECTS = ("sub-01", "sub-02", "sub-03", "sub-05", "sub-06")
TRAIN_GAMES = ("mario", "mario3", "shinobi")
ID_TEST_GAME = "mariostars"
N_PARCELS = 1134
TR_SECONDS = 1.49


@dataclass
class DataConfig:
    data_dir: str = "/Users/tinvo0908/Desktop/algonauts_2027.competitors"
    cache_dir: str = "cache/features"
    tr: float = TR_SECONDS
    sub_steps_per_tr: int = 3
    excluded_start_trs: int = 6
    n_parcels: int = N_PARCELS
    subjects: List[str] = field(default_factory=lambda: list(ALL_SUBJECTS))
    chunk_trs: int = 40
    ctx_past_trs: int = 12
    ctx_future_trs: int = 2
    overlap_trs: int = 8


@dataclass
class FeatureConfig:
    vis_dim: int = 1024
    aud_dim: int = 1024
    motor_dim: int = 16
    action_sem_dim: int = 384
    event_sem_dim: int = 385
    lowlevel_dim: int = 64
    per_run_zscore: bool = True


@dataclass
class ModelConfig:
    d_model: int = 256
    n_layers: int = 3
    n_heads: int = 8
    n_kv_heads: int = 4
    mlp_hidden: int = 640
    ffn_act: str = "silu"
    use_diff_attn: bool = True
    use_attn_gate: bool = True
    attn_gate_rank: int = 32
    use_fox: bool = True
    fox_min_halflife: float = 1.5
    fox_max_halflife: float = 120.0
    future_lookahead_ticks: int = 8
    rope_base: float = 10000.0
    dropout: float = 0.15
    readout_dropout: float = 0.30
    feature_noise_std: float = 0.12
    temporal_cutout_prob: float = 0.15

    n_cells_init: int = 1
    n_cells_max: int = 32
    slow_cell_frac: float = 0.25
    cell_window_trs: int = 8
    t_cycles: int = 2

    use_living_synapses: bool = True
    synapse_dim: int = 16
    use_thalamocortical_skip: bool = True

    hrf_lags_ticks: int = 36
    hrf_future_ticks: int = 4
    hrf_basis_k: int = 3
    use_per_parcel_hrf: bool = True

    subject_lora_rank: int = 24
    use_efference_aux: bool = True

    modality_dropout: Dict[str, float] = field(
        default_factory=lambda: {
            "vis": 0.15,
            "aud": 0.15,
            "motor": 0.10,
            "action_sem": 0.20,
            "event_sem": 0.30,
            "lowlevel": 0.10,
        }
    )


@dataclass
class TrainingConfig:
    seed: int = 42
    batch_size: int = 16
    epochs: int = 30
    lr: float = 3.0e-4
    min_lr_ratio: float = 0.10
    warmup_ratio: float = 0.08
    weight_decay: float = 0.15
    use_muon: bool = True
    muon_scale: float = 1.0
    grad_clip: float = 1.0
    ema_decay: float = 0.995
    amp: bool = True

    loss_pearson_weight: float = 1.0
    loss_mse_weight: float = 0.20
    loss_fc_weight: float = 0.10
    loss_efference_weight: float = 0.15

    morphogenesis_enabled: bool = True
    morphogenesis_every_steps: int = 200
    morphogenesis_min_age: int = 100
    morphogenesis_stop_frac: float = 0.65
    morphogenesis_conflict_thresh: float = 0.12
    morphogenesis_start_epoch: int = 1
    morphogenesis_every_epochs: int = 2
    morphogenesis_max_splits_per_event: int = 1


@dataclass
class RidgeConfig:
    hrf_delay_trs: int = 3
    stimulus_window_trs: int = 4
    alphas: List[float] = field(default_factory=lambda: [1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0])
    per_parcel_alpha: bool = True
    n_folds: int = 5
    vis_pca_dim: int = 128
    aud_pca_dim: int = 32


@dataclass
class ExperimentConfig:
    model_type: str = "soma_brain"
    param_cap: int = 5_000_000
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    ridge: RidgeConfig = field(default_factory=RidgeConfig)


def _merge_dataclass(cls: type, raw: Dict[str, Any] | None) -> Any:
    if not raw:
        return cls()
    valid = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
    return cls(**valid)


def load_config(path: str | Path) -> ExperimentConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return ExperimentConfig(
        model_type=str(raw.get("model_type", "soma_brain")),
        param_cap=int(raw.get("param_cap", 5_000_000)),
        data=_merge_dataclass(DataConfig, raw.get("data")),
        features=_merge_dataclass(FeatureConfig, raw.get("features")),
        model=_merge_dataclass(ModelConfig, raw.get("model")),
        training=_merge_dataclass(TrainingConfig, raw.get("training")),
        ridge=_merge_dataclass(RidgeConfig, raw.get("ridge")),
    )
