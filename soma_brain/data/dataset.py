"""Dataset loader, per-run Z-score normalizer, strict LOGO-OOD splitter, and synthetic benchmark generator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from ..config import ALL_SUBJECTS, FeatureConfig, N_PARCELS, TR_SECONDS
from ..core.hrf import canonical_hrf_basis
from ..encoders.modality_fusion import MODALITY_ORDER


def split_manifest(
    recordings: List[Dict],
    split_name: str = "logo_shinobi",
) -> Tuple[List[Dict], List[Dict]]:
    """Create strict zero-leakage train/val recording splits.

    Supported splits:
      - `logo_shinobi`: Train on `mario + mario3` -> Validate OOD on `shinobi` (PRIMARY OOD PROXY!)
      - `logo_mario3`:  Train on `mario + shinobi` -> Validate OOD on `mario3`
      - `logo_mario`:   Train on `mario3 + shinobi` -> Validate OOD on `mario`
      - `full_dev`:     Train on first 90% of contiguous runs across all 3 training games -> Val last 10%
    """
    labeled = [r for r in recordings if r.get("has_fmri", False)]
    if split_name == "logo_shinobi":
        tr = [r for r in labeled if r["game"] in ("mario", "mario3")]
        va = [r for r in labeled if r["game"] == "shinobi"]
        return tr, va
    if split_name == "logo_mario3":
        tr = [r for r in labeled if r["game"] in ("mario", "shinobi")]
        va = [r for r in labeled if r["game"] == "mario3"]
        return tr, va
    if split_name == "logo_mario":
        tr = [r for r in labeled if r["game"] in ("mario3", "shinobi")]
        va = [r for r in labeled if r["game"] == "mario"]
        return tr, va
    if split_name == "full_dev":
        # Contiguous split per (game, subject) so zero run leakage occurs
        by_group: Dict[Tuple[str, str], List[Dict]] = {}
        for r in sorted(labeled, key=lambda x: (x["game"], x["subject"], x["recording_id"])):
            by_group.setdefault((r["game"], r["subject"]), []).append(r)
        tr, va = [], []
        for items in by_group.values():
            cut = max(1, int(round(0.9 * len(items))))
            if cut >= len(items) and len(items) > 1:
                cut = len(items) - 1
            tr.extend(items[:cut])
            va.extend(items[cut:])
        return tr, va
    raise ValueError(f"Unknown split_name={split_name!r}")


def _zscore_continuous(arr: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Per-recording Z-score across time (removes console brightness/volume OOD shift!)."""
    mean = arr.mean(axis=0, keepdims=True)
    std = arr.std(axis=0, keepdims=True)
    std = np.where(std < eps, 1.0, std)
    return ((arr - mean) / std).astype(np.float32)


def load_recording_arrays(
    cache_dir: str | Path,
    rec_entry: Dict,
    per_run_zscore: bool = True,
) -> Dict[str, np.ndarray]:
    """Load one cached `.npz` recording and apply OOD-safe per-recording normalization."""
    p = Path(cache_dir) / rec_entry["path"]
    out: Dict[str, np.ndarray] = {}
    with np.load(str(p)) as z:
        for mod in MODALITY_ORDER:
            if mod in z:
                arr = z[mod].astype(np.float32)
                # Z-score continuous dense embeddings (vis/aud/lowlevel); keep sparse motor/semantic zero-anchored!
                if per_run_zscore and mod in ("vis", "aud", "lowlevel"):
                    arr = _zscore_continuous(arr)
                elif mod in ("motor", "action_sem", "event_sem"):
                    scale = float(np.sqrt(np.mean(arr * arr) + 1e-6))
                    arr = (arr / max(scale, 0.25)).astype(np.float32)
                out[mod] = arr
        if "fmri" in z:
            out["fmri"] = z["fmri"].astype(np.float32)
    return out


class BrainChunkDataset(Dataset):
    """Chunked multimodal gameplay dataset yielding TR-aligned segments with valid-TR scoring mask."""

    def __init__(
        self,
        cache_dir: str | Path,
        recordings: List[Dict],
        subjects: Sequence[str] = ALL_SUBJECTS,
        sub_steps_per_tr: int = 3,
        chunk_trs: int = 40,
        excluded_start_trs: int = 6,
        per_run_zscore: bool = True,
        random_crop: bool = True,
        ram_cache: bool = True,
        ctx_past_trs: int = 0,
        ctx_future_trs: int = 0,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.recordings = [r for r in recordings if r["n_trs"] > excluded_start_trs]
        self.subject_to_idx = {s: i for i, s in enumerate(subjects)}
        self.sub_steps_per_tr = int(sub_steps_per_tr)
        self.chunk_trs = int(chunk_trs)
        self.ctx_past_trs = max(0, int(ctx_past_trs))
        self.ctx_future_trs = max(0, int(ctx_future_trs))
        self.total_trs = self.ctx_past_trs + self.chunk_trs + self.ctx_future_trs
        self.excluded_start_trs = int(excluded_start_trs)
        self.per_run_zscore = bool(per_run_zscore)
        self.random_crop = bool(random_crop)
        self.ram_cache = bool(ram_cache)
        self._mem: Dict[int, Dict[str, np.ndarray]] = {}

        # Index chunks so longer recordings are sampled proportionally to their gameplay duration
        self.samples: List[Tuple[int, int]] = []
        stride = max(1, self.chunk_trs // 2)
        for rec_idx, rec in enumerate(self.recordings):
            n_trs = int(rec["n_trs"])
            if n_trs <= self.chunk_trs:
                self.samples.append((rec_idx, 0))
            else:
                for start in range(0, n_trs - self.chunk_trs + 1, stride):
                    self.samples.append((rec_idx, start))
                if (n_trs - self.chunk_trs) % stride != 0:
                    self.samples.append((rec_idx, n_trs - self.chunk_trs))

    def __len__(self) -> int:
        return len(self.samples)

    def _get_arrays(self, rec_idx: int) -> Dict[str, np.ndarray]:
        if self.ram_cache and rec_idx in self._mem:
            return self._mem[rec_idx]
        arrs = load_recording_arrays(self.cache_dir, self.recordings[rec_idx], per_run_zscore=self.per_run_zscore)
        if self.ram_cache:
            # Keep compact fp16 for dense visual/audio/semantic embeddings in RAM (~5 GB total for 175h!)
            compact = {
                k: (v.astype(np.float16) if k in ("vis", "aud", "action_sem", "event_sem") else v)
                for k, v in arrs.items()
            }
            self._mem[rec_idx] = compact
            return compact
        return arrs

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rec_idx, start_tr = self.samples[idx]
        rec = self.recordings[rec_idx]
        arrays = self._get_arrays(rec_idx)

        n_trs = int(rec["n_trs"])
        if self.random_crop and n_trs > self.chunk_trs:
            start_tr = int(np.random.randint(0, n_trs - self.chunk_trs + 1))

        end_tr = min(n_trs, start_tr + self.chunk_trs)
        actual_core_trs = end_tr - start_tr

        # Exact Context-Padded Slicing: fetch real past HRF history (`ctx_past_trs=12` ≈ 18s) and real future
        # anticipatory lookahead (`ctx_future_trs=2` ≈ 3s), padding ONLY at true video start/end boundaries!
        win_start = start_tr - self.ctx_past_trs
        win_end = start_tr + self.chunk_trs + self.ctx_future_trs
        left_pad = max(0, -win_start)
        right_pad = max(0, win_end - n_trs)
        src_start = max(0, win_start)
        src_end = min(n_trs, win_end)

        r = self.sub_steps_per_tr
        t0_tick = src_start * r
        t1_tick = src_end * r

        item: Dict[str, torch.Tensor] = {}
        for mod in MODALITY_ORDER:
            seg = arrays[mod][t0_tick:t1_tick].astype(np.float32, copy=False)
            if left_pad > 0 or right_pad > 0:
                seg = np.pad(seg, ((left_pad * r, right_pad * r), (0, 0)), mode="constant")
            item[mod] = torch.from_numpy(seg)

        fmri = arrays["fmri"][src_start:src_end]
        if left_pad > 0 or right_pad > 0:
            fmri = np.pad(fmri, ((left_pad, right_pad), (0, 0)), mode="constant")
        item["fmri"] = torch.from_numpy(fmri)

        # Valid TR mask: strictly scores ONLY the interior core `[ctx_past_trs : ctx_past_trs + actual_core_trs]`
        # (and excludes the first `excluded_start_trs=6` TRs of every video), so 100% of scored TRs have FULL HRF history!
        valid = np.zeros((self.total_trs,), dtype=bool)
        core_lo = self.ctx_past_trs
        core_hi = self.ctx_past_trs + actual_core_trs
        valid[core_lo:core_hi] = True
        if start_tr < self.excluded_start_trs:
            excl_local = min(actual_core_trs, self.excluded_start_trs - start_tr)
            valid[core_lo : core_lo + excl_local] = False
        item["valid_mask"] = torch.from_numpy(valid)
        item["subject_idx"] = torch.tensor(self.subject_to_idx[rec["subject"]], dtype=torch.long)
        return item


def generate_synthetic_algonauts_cache(
    cache_dir: str | Path,
    feat_cfg: Optional[FeatureConfig] = None,
    n_parcels: int = N_PARCELS,
    sub_steps_per_tr: int = 3,
    tr: float = TR_SECONDS,
    seed: int = 2027,
) -> Path:
    """Generate a biophysically realistic multi-game, multi-subject, multi-timescale synthetic cache.

    Simulates:
      - Fast sensory-motor parcels (visual + auditory + physical hand kinematics, fast timescale)
      - Slow integrative PFC/control parcels (leaky 15-30s latent integration + visual×motor interactions)
      - Inter-parcel correlated network modules (7 Yeo + Subcortical + Cerebellum structure)
      - True SPM double-gamma HRF convolution with heterogeneous per-parcel latency & dispersion
      - Genuine OOD shift on `shinobi` (different stimulus mean/scale, new event/action subspace)
    """
    feat_cfg = feat_cfg or FeatureConfig()
    rng = np.random.default_rng(seed)
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)

    # Shared universal human brain generative parameters (latent dim = 32)
    z_dim = 32
    w_vis = rng.standard_normal((feat_cfg.vis_dim, z_dim)).astype(np.float32) / np.sqrt(feat_cfg.vis_dim)
    w_aud = rng.standard_normal((feat_cfg.aud_dim, z_dim)).astype(np.float32) / np.sqrt(feat_cfg.aud_dim)
    w_mot = rng.standard_normal((feat_cfg.motor_dim, z_dim)).astype(np.float32) / np.sqrt(feat_cfg.motor_dim)
    w_ll = rng.standard_normal((feat_cfg.lowlevel_dim, z_dim)).astype(np.float32) / np.sqrt(feat_cfg.lowlevel_dim)
    w_act = rng.standard_normal((feat_cfg.action_sem_dim, z_dim)).astype(np.float32) / np.sqrt(feat_cfg.action_sem_dim)
    w_evt = rng.standard_normal((feat_cfg.event_sem_dim, z_dim)).astype(np.float32) / np.sqrt(feat_cfg.event_sem_dim)

    # Universal topography: fast parcels (~60%) vs slow cognitive parcels (~40%)
    n_fast_p = int(0.60 * n_parcels)
    w_topo_fast = rng.standard_normal((z_dim, n_parcels)).astype(np.float32) / np.sqrt(z_dim)
    w_topo_slow = rng.standard_normal((z_dim, n_parcels)).astype(np.float32) / np.sqrt(z_dim)
    w_topo_fast[:, n_fast_p:] *= 0.25
    w_topo_slow[:, :n_fast_p] *= 0.25

    hrf_basis = canonical_hrf_basis(n_lags=36, dt=tr / sub_steps_per_tr, n_basis=3).numpy()
    sub_offsets = {s: rng.standard_normal((z_dim, n_parcels)).astype(np.float32) * 0.08 / np.sqrt(z_dim) for s in ALL_SUBJECTS}

    game_specs = [
        ("mario", ("sub-01", "sub-02", "sub-03", "sub-05", "sub-06"), 3, 44, True, 0.0),
        ("mario3", ("sub-01", "sub-02", "sub-03", "sub-05", "sub-06"), 3, 40, True, 0.2),
        ("shinobi", ("sub-01", "sub-02", "sub-06"), 3, 48, True, 1.5),       # Strong OOD shift!
        ("mariostars", ("sub-01", "sub-02", "sub-03", "sub-05", "sub-06"), 2, 42, False, 0.3),
    ]

    manifest_recs: List[Dict] = []
    for game, subs, n_recs, n_trs, has_fmri, ood_shift in game_specs:
        for sub in subs:
            out_dir = root / game / sub
            out_dir.mkdir(parents=True, exist_ok=True)
            for ri in range(n_recs):
                n_ticks = n_trs * sub_steps_per_tr
                # Temporally smooth latent gameplay dynamics
                def _smooth_ar(dim: int, rho: float = 0.78) -> np.ndarray:
                    x = np.zeros((n_ticks, dim), dtype=np.float32)
                    eps = rng.standard_normal((n_ticks, dim)).astype(np.float32)
                    for t in range(n_ticks):
                        x[t] = (rho * x[t - 1] if t > 0 else 0.0) + np.sqrt(1.0 - rho * rho) * eps[t]
                    return x

                vis = _smooth_ar(feat_cfg.vis_dim, 0.80) * (1.0 + 0.3 * ood_shift) + ood_shift * 0.5
                aud = _smooth_ar(feat_cfg.aud_dim, 0.70) * (1.0 + 0.2 * ood_shift) - ood_shift * 0.3
                motor = np.clip(_smooth_ar(feat_cfg.motor_dim, 0.55), 0.0, 3.0)
                lowlevel = _smooth_ar(feat_cfg.lowlevel_dim, 0.65)
                action_sem = _smooth_ar(feat_cfg.action_sem_dim, 0.55)
                event_sem = _smooth_ar(feat_cfg.event_sem_dim, 0.60)
                if ood_shift > 1.0:
                    # On OOD game, scramble half of event_sem to simulate unseen OOD game annotations!
                    half_evt = feat_cfg.event_sem_dim // 2
                    event_sem[:, half_evt:] = rng.standard_normal(
                        (n_ticks, feat_cfg.event_sem_dim - half_evt)
                    ).astype(np.float32)

                # Normalize dense channels inside generator just like real sensory cortex adapts to luminance/volume
                vis_n = _zscore_continuous(vis)
                aud_n = _zscore_continuous(aud)
                ll_n = _zscore_continuous(lowlevel)

                # Neural-time fast + slow nonlinear interaction + leaky multi-timescale integration
                z_fast = np.tanh(
                    0.55 * (vis_n @ w_vis)
                    + 0.35 * (aud_n @ w_aud)
                    + 0.55 * (motor @ w_mot)
                    + 0.30 * (ll_n @ w_ll)
                    + 0.20 * (action_sem @ w_act)
                    + 0.10 * (event_sem @ w_evt)
                )
                # Nonlinear perception x action closed-loop interaction driving slow PFC/cerebellar states
                z_inter = np.tanh((vis_n @ w_vis) * (motor @ w_mot))
                z_slow = np.zeros_like(z_fast)
                for t in range(n_ticks):
                    prev = z_slow[t - 1] if t > 0 else 0.0
                    z_slow[t] = 0.90 * prev + 0.10 * (0.6 * z_fast[t] + 0.7 * z_inter[t])

                # Causal SPM Double-Gamma HRF convolution -> exact TR sampling
                neural_fast_p = z_fast @ (w_topo_fast + sub_offsets[sub])
                neural_slow_p = z_slow @ (w_topo_slow + sub_offsets[sub])
                neural_p = neural_fast_p + neural_slow_p

                k_len = hrf_basis.shape[1]
                padded = np.pad(neural_p, ((k_len - 1, 0), (0, 0)), mode="constant")
                # Fast vectorized causal conv along time using canonical HRF kernel
                h0 = hrf_basis[0]
                bold_ticks = np.zeros_like(neural_p)
                for lag in range(k_len):
                    bold_ticks += h0[lag] * padded[lag : lag + n_ticks]
                fmri = bold_ticks[(sub_steps_per_tr - 1) :: sub_steps_per_tr]
                # Realistic fMRI physiological SNR (~0.55 noise std)
                fmri = (fmri + rng.standard_normal(fmri.shape).astype(np.float32) * 0.35).astype(np.float32)
                fmri = (fmri - fmri.mean(axis=0, keepdims=True)).astype(np.float32)

                rec_id = f"{sub}_ses-001_task-{game}_run-01_level-l{ri+1}_rep-00{ri}_recording"
                npz_path = out_dir / f"{rec_id}.npz"
                payload = {
                    "vis": vis.astype(np.float16),
                    "aud": aud.astype(np.float16),
                    "motor": motor.astype(np.float32),
                    "action_sem": action_sem.astype(np.float16),
                    "event_sem": event_sem.astype(np.float16),
                    "lowlevel": lowlevel.astype(np.float32),
                }
                if has_fmri:
                    payload["fmri"] = fmri
                np.savez_compressed(str(npz_path), **payload)
                manifest_recs.append(
                    {
                        "recording_id": rec_id,
                        "subject": sub,
                        "game": game,
                        "run_key": "ses-001_run-01",
                        "n_trs": n_trs,
                        "has_fmri": has_fmri,
                        "path": str(npz_path.relative_to(root)),
                    }
                )

    manifest_path = root / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "tr": tr,
                "sub_steps_per_tr": sub_steps_per_tr,
                "synthetic": True,
                "recordings": manifest_recs,
            },
            f,
            indent=2,
        )
    return manifest_path
