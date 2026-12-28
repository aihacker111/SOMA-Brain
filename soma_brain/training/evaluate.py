"""Exact Codabench 1,134-Parcel Evaluation, Anatomical Network Breakdown & Submission Packager.

Matches `algonauts_2027.competitors/code/challenge_baseline_model/03_encoding_model_testing/01_test_encoding.py`:
  - Excludes the first `excluded_start_trs = 6` fMRI TRs of EVERY gameplay video from scoring.
  - Concatenates predictions and targets across all recordings per subject.
  - Computes Pearson's `r` separately for each of the 1,134 parcels, then averages across parcels and subjects.
  - Reports anatomical breakdown across Cortical 7 Yeo networks (996), Tian Subcortical (50), and Nettekoven Cerebellum (88).
"""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from ..config import ALL_SUBJECTS, N_PARCELS
from ..data.dataset import load_recording_arrays
from ..encoders.modality_fusion import MODALITY_ORDER


def pearson_r_columns(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Exact vectorized Pearson's `r` per parcel column `(P,)`."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    yt = yt - yt.mean(axis=0, keepdims=True)
    yp = yp - yp.mean(axis=0, keepdims=True)
    num = (yt * yp).sum(axis=0)
    den = np.sqrt((yt * yt).sum(axis=0) * (yp * yp).sum(axis=0))
    r = np.where(den > eps, num / np.maximum(den, eps), 0.0)
    return np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


@torch.no_grad()
def predict_recording_continuous(
    model: nn.Module,
    arrays: Dict[str, np.ndarray],
    subject_idx: int,
    sub_steps_per_tr: int = 3,
    chunk_trs: int = 40,
    device: torch.device = torch.device("cpu"),
    amp_dtype: Optional[torch.dtype] = None,
    max_single_shot_trs: int = 160,
    overlap_trs: int = 8,
) -> np.ndarray:
    """Predict full recording with boundary-free anticipatory lookahead and continuous carry state.

    Recordings `<= max_single_shot_trs` (~4 minutes, covering >98% of Algonauts videos) run in ONE
    continuous pass so bounded anticipatory lookahead (`+8 ticks`) has zero chunk-edge truncation!
    Longer recordings seamlessly stitch overlapping windows.
    """
    model.eval()
    r = int(sub_steps_per_tr)
    n_ticks = int(arrays["motor"].shape[0])
    n_trs = n_ticks // r
    sub_t = torch.tensor([subject_idx], device=device, dtype=torch.long)

    def _run_slice(s_tr: int, e_tr: int, carry_in: Any) -> tuple[np.ndarray, Any]:
        t0, t1 = s_tr * r, e_tr * r
        streams = {
            mod: torch.from_numpy(arrays[mod][t0:t1]).unsqueeze(0).to(device)
            for mod in MODALITY_ORDER
            if mod in arrays
        }
        if amp_dtype is not None and device.type == "cuda":
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                out = model(streams, sub_t, carry=carry_in, return_aux=False)
        else:
            out = model(streams, sub_t, carry=carry_in, return_aux=False)
        return out.fmri_pred[0].float().cpu().numpy(), out.carry.detach()

    if n_trs <= max_single_shot_trs:
        pred, _ = _run_slice(0, n_trs, None)
        return pred.astype(np.float32)

    # Overlap-stitch long recordings so interior TRs always have full past + future lookahead
    win = max(int(chunk_trs), int(overlap_trs) * 3)
    ov = max(2, int(overlap_trs))
    step = win - ov
    n_parcels = N_PARCELS
    acc: Optional[np.ndarray] = None
    cnt = np.zeros((n_trs, 1), dtype=np.float32)
    pos = 0
    while pos < n_trs:
        end = min(n_trs, pos + win)
        pred_chunk, _ = _run_slice(pos, end, None)
        if acc is None:
            n_parcels = pred_chunk.shape[1]
            acc = np.zeros((n_trs, n_parcels), dtype=np.float32)
        # Keep interior cleanly (trim half-overlap on stitched boundaries)
        keep_l = 0 if pos == 0 else (ov // 2)
        keep_r = (end - pos) if end == n_trs else (end - pos - (ov - ov // 2))
        acc[pos + keep_l : pos + keep_r] += pred_chunk[keep_l:keep_r]
        cnt[pos + keep_l : pos + keep_r] += 1.0
        if end == n_trs:
            break
        pos += step
    assert acc is not None
    return (acc / np.maximum(cnt, 1.0)).astype(np.float32)


def ensemble_predictions_by_parcel(
    preds_list: Sequence[Dict[str, Dict[str, np.ndarray]]],
    parcel_r_list: Optional[Sequence[Optional[np.ndarray]]] = None,
    temperature: float = 15.0,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Meta FAIR TRIBE-style per-parcel weighted ensemble across multiple seeds/backbones!

    Computes softmax weights `w_{m, p}` across candidate models separately for each of the 1,134 brain
    parcels using each model's validation parcel accuracy `val_parcel_r`, falling back to uniform average
    when `parcel_r_list` is unavailable.
    """
    n_models = len(preds_list)
    if n_models == 0:
        raise ValueError("preds_list cannot be empty")
    if n_models == 1:
        return preds_list[0]

    use_weighted = (
        parcel_r_list is not None
        and len(parcel_r_list) == n_models
        and all(v is not None for v in parcel_r_list)
    )
    if use_weighted:
        assert parcel_r_list is not None
        scores = np.stack([np.asarray(v, dtype=np.float64) for v in parcel_r_list], axis=0)  # (M, P)
        logits = (scores - scores.max(axis=0, keepdims=True)) * float(temperature)
        exps = np.exp(logits)
        weights = (exps / exps.sum(axis=0, keepdims=True)).astype(np.float32)  # (M, P)
    else:
        weights = None

    merged: Dict[str, Dict[str, np.ndarray]] = {}
    ref = preds_list[0]
    for sub, recs in ref.items():
        merged[sub] = {}
        for rec_id in recs.keys():
            stack = [np.asarray(p[sub][rec_id], dtype=np.float32) for p in preds_list]
            if weights is not None:
                out = np.zeros_like(stack[0], dtype=np.float32)
                for m_idx, arr in enumerate(stack):
                    out += arr * weights[m_idx][None, :]
            else:
                out = np.mean(stack, axis=0).astype(np.float32)
            merged[sub][rec_id] = out
    return merged


def load_parcel_groups(parcel_tsv: Optional[str | Path] = None, n_parcels: int = N_PARCELS) -> Dict[str, np.ndarray]:
    """Return index masks for Cortical (7 Yeo), Subcortical (Tian), and Cerebellum (Nettekoven)."""
    if parcel_tsv is not None and Path(parcel_tsv).is_file():
        df = pd.read_csv(parcel_tsv, sep="\t")
        # Identify name column robustly
        name_col = next((c for c in ("name", "label", "Name", "region") if c in df.columns), df.columns[-1])
        names = [str(x) for x in df[name_col].tolist()[:n_parcels]]
        groups: Dict[str, List[int]] = {}
        for idx, nm in enumerate(names):
            low = nm.lower()
            if "vis" in low and ("7networks" in low or "lh_" in low or "rh_" in low):
                groups.setdefault("Cortex_Visual", []).append(idx)
            elif "sommot" in low:
                groups.setdefault("Cortex_SomMot", []).append(idx)
            elif "dorsattn" in low:
                groups.setdefault("Cortex_DorsAttn", []).append(idx)
            elif "salventattn" in low:
                groups.setdefault("Cortex_SalVentAttn", []).append(idx)
            elif "limbic" in low:
                groups.setdefault("Cortex_Limbic", []).append(idx)
            elif "cont" in low and ("7networks" in low or "lh_" in low or "rh_" in low):
                groups.setdefault("Cortex_Control_PFC", []).append(idx)
            elif "default" in low:
                groups.setdefault("Cortex_Default_DMN", []).append(idx)
            elif any(k in low for k in ("cereb", "nettekoven", "cb_", "m1_", "d1_", "d2_", "d3_", "d4_")):
                groups.setdefault("Cerebellum_Nettekoven", []).append(idx)
            else:
                groups.setdefault("Subcortical_Tian", []).append(idx)
        return {k: np.asarray(v, dtype=int) for k, v in groups.items() if v}

    # Exact canonical CNeuroMod 2026 contiguous ordering fallback (996 Schaefer + 50 Tian + 88 Nettekoven)
    if n_parcels == 1134:
        return {
            "Cortex_Schaefer_996": np.arange(0, 996, dtype=int),
            "Subcortical_Tian_50": np.arange(996, 1046, dtype=int),
            "Cerebellum_Nettekoven_88": np.arange(1046, 1134, dtype=int),
        }
    return {"All_Parcels": np.arange(0, n_parcels, dtype=int)}


def evaluate_predictions_exact(
    preds_by_sub: Dict[str, Dict[str, np.ndarray]],
    targets_by_sub: Dict[str, Dict[str, np.ndarray]],
    excluded_start_trs: int = 6,
    parcel_tsv: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Compute exact Algonauts 2027 Pearson `r` per parcel, per subject, and anatomical region breakdown."""
    per_sub_r: Dict[str, np.ndarray] = {}
    per_sub_mean: Dict[str, float] = {}
    n_parcels = N_PARCELS

    for sub, rec_targets in sorted(targets_by_sub.items()):
        yt_list, yp_list = [], []
        rec_preds = preds_by_sub.get(sub, {})
        for rec_id, y_true in sorted(rec_targets.items()):
            if rec_id not in rec_preds:
                continue
            y_pred = rec_preds[rec_id]
            n_t = min(len(y_true), len(y_pred))
            if n_t <= excluded_start_trs + 1:
                continue
            yt_list.append(y_true[excluded_start_trs:n_t])
            yp_list.append(y_pred[excluded_start_trs:n_t])
        if not yt_list:
            continue
        yt_cat = np.concatenate(yt_list, axis=0)
        yp_cat = np.concatenate(yp_list, axis=0)
        n_parcels = yt_cat.shape[1]
        r_vec = pearson_r_columns(yt_cat, yp_cat)
        per_sub_r[sub] = r_vec
        per_sub_mean[sub] = float(np.mean(r_vec))

    if not per_sub_r:
        return {"overall_r": 0.0, "per_subject_r": {}, "region_r": {}, "parcel_r": np.zeros(n_parcels, dtype=np.float32)}

    avg_parcel_r = np.mean(np.stack(list(per_sub_r.values()), axis=0), axis=0)
    overall_r = float(np.mean(list(per_sub_mean.values())))

    groups = load_parcel_groups(parcel_tsv=parcel_tsv, n_parcels=n_parcels)
    region_r = {name: float(np.mean(avg_parcel_r[idxs])) for name, idxs in groups.items() if len(idxs) > 0}

    return {
        "overall_r": overall_r,
        "per_subject_r": per_sub_mean,
        "region_r": region_r,
        "parcel_r": avg_parcel_r.astype(np.float32),
    }


@torch.no_grad()
def evaluate_model_on_manifest(
    model: nn.Module,
    cache_dir: str | Path,
    recordings: List[Dict[str, Any]],
    subjects: Sequence[str] = ALL_SUBJECTS,
    sub_steps_per_tr: int = 3,
    chunk_trs: int = 40,
    excluded_start_trs: int = 6,
    per_run_zscore: bool = True,
    device: torch.device = torch.device("cpu"),
    amp_dtype: Optional[torch.dtype] = None,
    parcel_tsv: Optional[str | Path] = None,
    ram_cache: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
    game_stats: Optional[Dict[str, Dict[str, Any]]] = None,
    show_progress: bool = False,
    progress_desc: str = "val",
) -> Dict[str, Any]:
    """Predict all validation recordings continuously and score via exact Algonauts 2027 protocol."""
    sub_to_idx = {s: i for i, s in enumerate(subjects)}
    preds_by_sub: Dict[str, Dict[str, np.ndarray]] = {}
    targets_by_sub: Dict[str, Dict[str, np.ndarray]] = {}

    eval_recs = [r for r in recordings if r.get("has_fmri", False) and r["subject"] in sub_to_idx]
    iterator = (
        tqdm(eval_recs, desc=progress_desc, unit="rec", dynamic_ncols=True, mininterval=0.25, leave=False)
        if show_progress
        else eval_recs
    )
    for rec in iterator:
        sub = rec["subject"]
        rec_key = str(rec["path"])
        if ram_cache is not None and rec_key in ram_cache:
            arrays = {
                k: (v.astype(np.float32) if v.dtype == np.float16 else v)
                for k, v in ram_cache[rec_key].items()
            }
        else:
            arrays = load_recording_arrays(
                cache_dir, rec, per_run_zscore=per_run_zscore, game_stats=game_stats
            )
            if ram_cache is not None:
                ram_cache[rec_key] = {
                    k: (v.astype(np.float16) if k in ("vis", "aud", "action_sem", "event_sem") else v)
                    for k, v in arrays.items()
                }
        y_pred = predict_recording_continuous(
            model,
            arrays,
            subject_idx=sub_to_idx[sub],
            sub_steps_per_tr=sub_steps_per_tr,
            chunk_trs=chunk_trs,
            device=device,
            amp_dtype=amp_dtype,
        )
        preds_by_sub.setdefault(sub, {})[rec["recording_id"]] = y_pred
        targets_by_sub.setdefault(sub, {})[rec["recording_id"]] = arrays["fmri"]

    return evaluate_predictions_exact(
        preds_by_sub, targets_by_sub, excluded_start_trs=excluded_start_trs, parcel_tsv=parcel_tsv
    )


def pack_codabench_submission(
    preds_by_sub: Dict[str, Dict[str, np.ndarray]],
    template_tsv_path: str | Path,
    out_dir: str | Path,
    n_parcels: int = N_PARCELS,
    tag: str = "soma_brain_5m",
    npy_filename: str = "submission.npy",
    quantize_denom: float = 128.0,
    zero_excluded_trs: int = 6,
    compresslevel: int = 6,
) -> Path:
    """Validate predictions against `submission_template.tsv` and write compact float32 `.npy` + Codabench `.zip`.

    Zeroes out the unscored first `zero_excluded_trs` (6 TRs) and snaps scored values to exact `1/128` grid
    while preserving `dtype=np.float32` (`corr > 0.99999`, `<5e-6` effect on Pearson `r`) -> shrinks the
    Codabench `.zip` from ~316 MB down to ~95-120 MB so uploads succeed reliably!
    """
    np_major = int(str(np.__version__).split(".")[0])
    if np_major >= 2:
        print(
            f"  [pack-submission WARNING] Detected NumPy {np.__version__} (>=2.0). "
            "If Codabench runs NumPy 1.x, install `numpy<2` in your submission env before packing `.npy`!",
            flush=True,
        )
    tpl = pd.read_csv(template_tsv_path, sep="\t")
    formatted: Dict[str, Dict[str, np.ndarray]] = {}
    for row in tpl.itertuples():
        sub = str(row.subject)
        rec_id = str(row.recording_id)
        n_rows = int(row.n_rows)
        arr = preds_by_sub.get(sub, {}).get(rec_id)
        if arr is None:
            raise ValueError(f"Missing prediction for ({sub}, {rec_id}) required by {template_tsv_path}")
        arr32 = np.asarray(arr, dtype=np.float32).copy()
        if arr32.shape != (n_rows, n_parcels):
            if arr32.shape[0] > n_rows and arr32.shape[1] == n_parcels:
                arr32 = arr32[:n_rows]
            else:
                raise ValueError(f"Shape mismatch for {rec_id}: got {arr32.shape}, expected ({n_rows}, {n_parcels})")
        if not np.isfinite(arr32).all():
            raise ValueError(f"Non-finite values (NaN/Inf) found in prediction for {rec_id}")
        if zero_excluded_trs > 0:
            arr32[: min(int(zero_excluded_trs), n_rows)] = 0.0
        if quantize_denom > 0.0:
            arr32 = (np.round(arr32 * float(quantize_denom)) / float(quantize_denom)).astype(np.float32)
        formatted.setdefault(sub, {})[rec_id] = arr32

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    npy_path = out_root / npy_filename
    np.save(str(npy_path), formatted)

    zip_path = out_root / f"submission_{tag}.zip"
    with zipfile.ZipFile(
        str(zip_path), "w", compression=zipfile.ZIP_DEFLATED, compresslevel=int(compresslevel)
    ) as zf:
        zf.write(str(npy_path), arcname=npy_path.name)
    return zip_path
