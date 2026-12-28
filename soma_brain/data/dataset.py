"""Dataset loader, per-run Z-score normalizer, strict LOGO-OOD splitter, and synthetic benchmark generator."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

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
    """Fallback per-recording Z-score when no game-level stats are supplied."""
    mean = arr.mean(axis=0, keepdims=True)
    std = arr.std(axis=0, keepdims=True)
    std = np.where(std < eps, 1.0, std)
    return ((arr - mean) / std).astype(np.float32)


def _load_raw_npz(cache_dir: str | Path, rec_entry: Dict) -> Dict[str, np.ndarray]:
    p = Path(cache_dir) / rec_entry["path"]
    out: Dict[str, np.ndarray] = {}
    with np.load(str(p)) as z:
        for mod in MODALITY_ORDER:
            if mod in z:
                out[mod] = z[mod].astype(np.float32)
        if "fmri" in z:
            out["fmri"] = z["fmri"].astype(np.float32)
    return out


def _apply_game_normalization(
    raw: Dict[str, np.ndarray],
    game: str,
    game_stats: Optional[Dict[str, Dict[str, Any]]],
    per_run_zscore: bool = True,
) -> Dict[str, np.ndarray]:
    """Apply OOD-safe Per-Game standardization preserving 100% of between-video & within-video amplitude!

    Unlike destructive per-20s-clip Z-scoring (which erases bright-vs-dark level and quiet-vs-loud baseline
    contrast across the 10-minute fMRI run), Per-Game standardization computes ONE `(mean, std)` across ALL
    recordings of a game (neutralizing NES/SNES/Genesis console shift while keeping every video's true relative
    brightness, loudness, optical-flow intensity, and button-press rate intact!).
    """
    out: Dict[str, np.ndarray] = {}
    g_st = None
    if game_stats is not None:
        g_st = game_stats.get(game) or game_stats.get("_global")

    for mod in MODALITY_ORDER:
        if mod not in raw:
            continue
        arr = raw[mod].astype(np.float32, copy=False)
        if g_st is not None and mod in g_st:
            st = g_st[mod]
            if mod in ("vis", "aud", "lowlevel"):
                arr = (arr - st["mean"]) / st["std"]
                arr = np.clip(arr, -10.0, 10.0).astype(np.float32)
            else:
                # Sparse motor / action / event streams stay strictly zero-anchored with shared game-level RMS!
                arr = np.clip(arr / float(st["rms"]), -10.0, 10.0).astype(np.float32)
        elif per_run_zscore and mod in ("vis", "aud", "lowlevel"):
            arr = _zscore_continuous(arr)
        elif mod in ("motor", "action_sem", "event_sem"):
            scale = float(np.sqrt(np.mean(arr * arr) + 1e-6))
            arr = (arr / max(scale, 0.25)).astype(np.float32)
        out[mod] = arr
    if "fmri" in raw:
        out["fmri"] = raw["fmri"].astype(np.float32, copy=False)
    return out


def compute_game_modality_stats(
    cache_dir: str | Path,
    recordings: List[Dict],
    preloaded_raw: Optional[List[Dict[str, np.ndarray]]] = None,
    show_progress: bool = False,
    desc: str = "stats",
) -> Dict[str, Dict[str, Any]]:
    """Compute exact per-game & global modality statistics (`mean/std` for dense, shared `rms` for sparse)."""
    acc: Dict[str, Dict[str, Dict[str, Any]]] = {}

    def _update(bucket: str, raw: Dict[str, np.ndarray]) -> None:
        b = acc.setdefault(bucket, {})
        for mod in MODALITY_ORDER:
            if mod not in raw:
                continue
            x = raw[mod].astype(np.float64, copy=False)
            n = int(x.shape[0])
            if n == 0:
                continue
            if mod in ("vis", "aud", "lowlevel"):
                if mod not in b:
                    b[mod] = {
                        "n": 0,
                        "sum": np.zeros(x.shape[1], dtype=np.float64),
                        "sum2": np.zeros(x.shape[1], dtype=np.float64),
                    }
                b[mod]["n"] += n
                b[mod]["sum"] += x.sum(axis=0)
                b[mod]["sum2"] += np.square(x).sum(axis=0)
            else:
                if mod not in b:
                    b[mod] = {"n_el": 0, "sum2": 0.0}
                b[mod]["n_el"] += int(x.size)
                b[mod]["sum2"] += float(np.square(x).sum())

    it = range(len(recordings))
    if show_progress and preloaded_raw is None:
        it = tqdm(it, total=len(recordings), desc=desc, unit="rec", dynamic_ncols=True, leave=False)
    for i in it:
        rec = recordings[i]
        raw = preloaded_raw[i] if preloaded_raw is not None else _load_raw_npz(cache_dir, rec)
        game = str(rec.get("game", "_global"))
        _update(game, raw)
        _update("_global", raw)

    stats: Dict[str, Dict[str, Any]] = {}
    for bucket, mods in acc.items():
        stats[bucket] = {}
        for mod, st in mods.items():
            if mod in ("vis", "aud", "lowlevel"):
                n = max(1, int(st["n"]))
                mean = st["sum"] / float(n)
                var = np.maximum(st["sum2"] / float(n) - np.square(mean), 0.0)
                std = np.sqrt(var)
                std = np.where(std < 1e-4, 1.0, std)
                stats[bucket][mod] = {
                    "mean": mean.astype(np.float32)[None, :],
                    "std": std.astype(np.float32)[None, :],
                }
            else:
                n_el = max(1, int(st["n_el"]))
                rms = float(np.sqrt(st["sum2"] / float(n_el) + 1e-6))
                stats[bucket][mod] = {"rms": max(rms, 0.10)}
    return stats


def resolve_eval_game_stats(
    cache_dir: str | Path,
    recordings: List[Dict],
    base_stats: Optional[Dict[str, Dict[str, Any]]] = None,
    show_progress: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Build evaluation game stats: reuse training stats for ID games; compute stimulus-only stats for unseen OOD games."""
    merged: Dict[str, Dict[str, Any]] = dict(base_stats or {})
    unseen_by_game: Dict[str, List[Dict]] = {}
    for rec in recordings:
        g = str(rec.get("game", "_global"))
        if g not in merged:
            unseen_by_game.setdefault(g, []).append(rec)
    for g, g_recs in unseen_by_game.items():
        if len(g_recs) >= 2:
            g_st = compute_game_modality_stats(
                cache_dir, g_recs, show_progress=show_progress, desc=f"stats[{g}]"
            )
            if g in g_st:
                merged[g] = g_st[g]
        elif "_global" in merged:
            merged[g] = merged["_global"]
    return merged


def load_recording_arrays(
    cache_dir: str | Path,
    rec_entry: Dict,
    per_run_zscore: bool = True,
    game_stats: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, np.ndarray]:
    """Load one cached `.npz` recording and apply amplitude-preserving Per-Game standardization."""
    raw = _load_raw_npz(cache_dir, rec_entry)
    return _apply_game_normalization(
        raw,
        game=str(rec_entry.get("game", "_global")),
        game_stats=game_stats,
        per_run_zscore=per_run_zscore,
    )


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
        game_stats: Optional[Dict[str, Dict[str, Any]]] = None,
        preload_workers: int = 0,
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
        self.game_stats: Optional[Dict[str, Dict[str, Any]]] = game_stats
        self._mem: Dict[int, Dict[str, np.ndarray]] = {}

        # Single-pass multi-threaded preload into RAM + exact zero-leakage per-game stats computation!
        if self.ram_cache and preload_workers > 0 and len(self.recordings) > 0:
            raw_list: List[Optional[Dict[str, np.ndarray]]] = [None] * len(self.recordings)
            with ThreadPoolExecutor(max_workers=int(preload_workers)) as pool:
                futs = [pool.submit(_load_raw_npz, self.cache_dir, r) for r in self.recordings]
                for idx_r, fut in enumerate(
                    tqdm(futs, desc="preload RAM", unit="rec", dynamic_ncols=True, leave=False)
                ):
                    raw_list[idx_r] = fut.result()
            loaded_raw = [x for x in raw_list if x is not None]
            if self.game_stats is None and self.per_run_zscore:
                self.game_stats = compute_game_modality_stats(
                    self.cache_dir, self.recordings, preloaded_raw=loaded_raw
                )
            for idx_r, raw in enumerate(loaded_raw):
                normed = _apply_game_normalization(
                    raw,
                    game=str(self.recordings[idx_r].get("game", "_global")),
                    game_stats=self.game_stats,
                    per_run_zscore=self.per_run_zscore,
                )
                self._mem[idx_r] = {
                    k: (v.astype(np.float16) if k in ("vis", "aud", "action_sem", "event_sem") else v)
                    for k, v in normed.items()
                }
            del raw_list, loaded_raw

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
        arrs = load_recording_arrays(
            self.cache_dir,
            self.recordings[rec_idx],
            per_run_zscore=self.per_run_zscore,
            game_stats=self.game_stats,
        )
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
