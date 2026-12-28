"""Offline Frozen Feature Extraction Pipeline for The Algonauts Project 2027 (CNeuroMod).

Aligns all 6 multimodal gameplay streams onto an exact TR-phase-locked Neural Time grid
(`sub_steps_per_tr = 3` ticks per `TR = 1.49 s`, i.e., `dt ≈ 0.497 s` / ~2.01 Hz):
  1. `vis`:        Frozen pretrained video backbone (`vjepa2`, `dinov2`, `slow_r50`, or fast `pixel_stats`).
  2. `aud`:        Frozen pretrained audio backbone (`wav2vec2_bert`, or `mfcc_mel`).
  3. `motor`:      16-d Game-Agnostic Physical Hand Motor Kinematics (Left D-pad vs Right Action buttons)
                   — 100% invariant to unseen OOD controller action vocabularies!
  4. `action_sem`: 384-d OOD-Safe Semantic Action Embeddings (`all-MiniLM-L6-v2` on `event_vocabulary.json`).
  5. `event_sem`:  385-d Official OOD-Safe Semantic Game Event Embeddings + Total Activity Sum.
  6. `lowlevel`:   12-d Precomputed `*_lowlevel.npy` (`luminance`, `optical_flow`, `audio_envelope`
                   -> `[mean, std, max, mean_pos_diff]` surprise spikes).

Every recording is saved as one self-contained `.npz` alongside its aligned fMRI `(N_trs, 1134)` target
(for training games `mario`, `mario3`, `shinobi`) and metadata manifest for instant GPU training.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..config import ALL_SUBJECTS, N_PARCELS, TR_SECONDS

DIRECTION_ACTIONS = ("Action/Left", "Action/Right", "Action/Up", "Action/Down")


def load_event_vocabulary(data_dir: str | Path) -> Tuple[List[str], Dict[str, str], List[str], Dict[str, str]]:
    """Read official `event_vocabulary.json` returning sorted action/event labels & descriptions."""
    vocab_path = Path(data_dir) / "event_vocabulary.json"
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)
    action_descs: Dict[str, str] = {}
    event_descs: Dict[str, str] = {}
    for game_data in vocab.values():
        action_descs.update(game_data.get("actions", {}))
        event_descs.update(game_data.get("events", {}))
    return sorted(action_descs), action_descs, sorted(event_descs), event_descs


def encode_text_descriptions(
    descriptions: List[str],
    dim: int = 384,
    backend: str = "minilm",
) -> np.ndarray:
    """Encode action/event descriptions into centered unit-norm embeddings `(N, 384)`.

    Uses exact official `sentence-transformers/all-MiniLM-L6-v2` when `backend='minilm'` and installed;
    falls back cleanly to deterministic signed char-trigram hashing (`backend='hash'`) for offline tests.
    """
    if not descriptions:
        return np.zeros((0, dim), dtype=np.float32)

    if backend == "minilm":
        emb = None
        try:
            from sentence_transformers import SentenceTransformer

            enc = SentenceTransformer(
                "sentence-transformers/all-MiniLM-L6-v2",
                revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
                device="cpu",
            )
            emb = enc.encode(descriptions, convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
        except Exception:
            # Pure `transformers` fallback (avoids sentence-transformers -> pyarrow NumPy-2.0 conflicts!)
            try:
                import torch
                import torch.nn.functional as F
                from transformers import AutoModel, AutoTokenizer

                mid = "sentence-transformers/all-MiniLM-L6-v2"
                rev = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
                tok = AutoTokenizer.from_pretrained(mid, revision=rev)
                mdl = AutoModel.from_pretrained(mid, revision=rev).eval()
                encoded = tok(descriptions, padding=True, truncation=True, return_tensors="pt")
                with torch.no_grad():
                    out = mdl(**encoded)
                    mask = encoded["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
                    pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                    emb = F.normalize(pooled, p=2, dim=1).cpu().numpy().astype(np.float32)
                print("  [extract] Loaded all-MiniLM-L6-v2 via pure transformers (exact mean-pool parity!)", flush=True)
            except Exception as exc:
                print(
                    f"  [extract] all-MiniLM-L6-v2 unavailable ({exc}); falling back to deterministic hash embeddings",
                    flush=True,
                )
                emb = _hash_text_embeddings(descriptions, dim=dim)
    else:
        emb = _hash_text_embeddings(descriptions, dim=dim)

    centered = emb - emb.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True).clip(min=1e-6)
    return (centered / norms).astype(np.float32)


def _hash_text_embeddings(texts: List[str], dim: int = 384) -> np.ndarray:
    """Deterministic char-trigram random projection for offline testing without internet downloads."""
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, text in enumerate(texts):
        s = f" {text.lower().strip()} "
        for j in range(max(1, len(s) - 2)):
            gram = s[j : j + 3].encode("utf-8")
            h = hashlib.blake2b(gram, digest_size=8).digest()
            idx = int.from_bytes(h[:4], "little") % dim
            sign = 1.0 if (h[4] & 1) == 0 else -1.0
            out[i, idx] += sign
        out[i] /= max(np.linalg.norm(out[i]), 1e-6)
    return out


def list_game_recordings(
    data_dir: str | Path,
    subject: str,
    game: str,
    tr: float = TR_SECONDS,
) -> List[Dict[str, Any]]:
    """Enumerate valid recordings for `(subject, game)` matching official `DATASET.md` TR boundaries."""
    gamelogs_dir = Path(data_dir) / game / "gamelogs" / subject
    events_files = sorted(glob.glob(str(gamelogs_dir / "ses-*" / "game_events" / "*_desc-annotated_events.tsv")))
    recs: List[Dict[str, Any]] = []
    for ef in events_files:
        m = re.search(r"(ses-\d+)_task-\w+?_(run-\d+)", ef)
        run_key = f"{m.group(1)}_{m.group(2)}" if m else Path(ef).stem
        df = pd.read_csv(ef, sep="\t")
        reps = df[df["trial_type"] == "Repetition"]
        for rep in reps.itertuples():
            stim = str(rep.stim_file)
            if stim == "Missing File" or stim == "nan":
                continue
            onset = float(rep.onset)
            duration = float(rep.duration)
            first_tr = int(np.ceil(onset / tr))
            last_tr = int(np.floor((onset + duration) / tr))
            n_trs = last_tr - first_tr
            if n_trs <= 0:
                continue
            video_path = (gamelogs_dir.parent / stim).resolve()
            lowlevel_path = video_path.with_name(video_path.name.replace("_recording.mp4", "_lowlevel.npy"))
            recs.append(
                {
                    "recording_id": Path(stim).stem,
                    "subject": subject,
                    "game": game,
                    "run_key": run_key,
                    "events_file": ef,
                    "video_path": str(video_path),
                    "lowlevel_path": str(lowlevel_path),
                    "onset": onset,
                    "duration": duration,
                    "first_tr": first_tr,
                    "last_tr": last_tr,
                    "n_trs": n_trs,
                    "first_tr_in_video": first_tr * tr - onset,
                }
            )
    return recs


def extract_lowlevel_subticks(
    lowlevel_path: str | Path,
    recording: Dict[str, Any],
    sub_steps_per_tr: int = 3,
    tr: float = TR_SECONDS,
) -> np.ndarray:
    """Aggregate precomputed `*_lowlevel.npy` onto `(n_trs * R, 12)` [mean, std, max, Δ+ surprise] x 3."""
    n_ticks = recording["n_trs"] * sub_steps_per_tr
    out = np.zeros((n_ticks, 12), dtype=np.float32)
    p = Path(lowlevel_path)
    if not p.is_file():
        return out
    raw = np.load(str(p), allow_pickle=True).item()
    keys = ("luminance", "optical_flow", "audio_envelope")
    duration = max(float(recording["duration"]), 1e-3)
    dt = tr / float(sub_steps_per_tr)
    t0 = float(recording["first_tr_in_video"])

    for k_idx, k in enumerate(keys):
        arr = np.asarray(raw.get(k, []), dtype=np.float32).reshape(-1)
        if arr.size == 0:
            continue
        fps = float(arr.size) / duration
        diff_pos = np.maximum(np.diff(arr, prepend=arr[0]), 0.0)
        for tick in range(n_ticks):
            s = max(0, int(np.floor((t0 + tick * dt) * fps)))
            e = min(arr.size, int(np.ceil((t0 + (tick + 1) * dt) * fps)))
            if e <= s:
                s = min(s, arr.size - 1)
                e = s + 1
            seg = arr[s:e]
            dseg = diff_pos[s:e]
            base = k_idx * 4
            out[tick, base + 0] = float(seg.mean())
            out[tick, base + 1] = float(seg.std())
            out[tick, base + 2] = float(seg.max())
            out[tick, base + 3] = float(dseg.mean())
    return out


def extract_motor_and_semantic_subticks(
    recording: Dict[str, Any],
    action_types: List[str],
    action_phi: np.ndarray,
    event_types: List[str],
    event_phi: np.ndarray,
    sub_steps_per_tr: int = 3,
    tr: float = TR_SECONDS,
    sampling_rate: int = 20,
    events_cache: Optional[Dict[str, Tuple[pd.DataFrame, pd.Series]]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(motor [L, 16], action_sem [L, 384], event_sem [L, 385])` at `sub_steps_per_tr` per TR.

    `motor` encodes 16 completely game-agnostic hand kinematics features:
      [0..3]  Left/Right/Up/Down hold fraction (Left-hand D-pad)
      [4..7]  D-pad total hold, D-pad press onset count, D-pad direction switch rate, horizontal net velocity (R-L)
      [8..13] Non-directional (Right-hand) action hold fraction, simultaneous multi-button count, action press onsets,
              action release rate, mean active hold duration, action entropy across active buttons
      [14..15] Total motor activity rate, Screen/Gameplay active fraction
    """
    n_ticks = recording["n_trs"] * sub_steps_per_tr
    dt = tr / float(sub_steps_per_tr)
    t0 = float(recording["first_tr_in_video"])
    duration = max(float(recording["duration"]), 1e-3)
    n_samples = max(1, int(np.ceil(duration * sampling_rate)))

    ef_path = recording["events_file"]
    if events_cache is not None and ef_path in events_cache:
        df, video_of_row = events_cache[ef_path]
    else:
        df = pd.read_csv(ef_path, sep="\t")
        video_of_row = df["stim_file"].ffill().map(lambda s: Path(str(s)).stem)
        if events_cache is not None:
            events_cache[ef_path] = (df, video_of_row)
    sub_df = df[video_of_row == recording["recording_id"]]

    act_col = {lbl: i for i, lbl in enumerate(action_types)}
    evt_col = {lbl: i for i, lbl in enumerate(event_types)}

    act_grid = np.zeros((len(action_types), n_samples), dtype=bool)
    act_onsets = np.zeros((n_ticks, len(action_types)), dtype=np.float32)
    act_releases = np.zeros((n_ticks, len(action_types)), dtype=np.float32)
    act_hold_sum = np.zeros((n_ticks,), dtype=np.float32)
    act_hold_cnt = np.zeros((n_ticks,), dtype=np.float32)

    evt_grid = np.zeros((len(event_types), n_samples), dtype=bool)
    evt_inst = np.zeros((n_ticks, len(event_types)), dtype=np.float32)
    gameplay_grid = np.zeros((n_samples,), dtype=bool)

    for row in sub_df.itertuples():
        tt = str(row.trial_type)
        onset_v = float(row.onset_in_video)
        dur = float(row.duration)
        tick_on = int(np.floor((onset_v - t0) / dt))
        tick_off = int(np.floor((onset_v + dur - t0) / dt))
        s_idx = max(0, int(onset_v * sampling_rate))
        e_idx = min(n_samples, max(s_idx + 1, int((onset_v + dur) * sampling_rate)))

        if tt == "Screen/Gameplay":
            gameplay_grid[s_idx:e_idx] = True

        if tt in act_col:
            c = act_col[tt]
            if 0 <= tick_on < n_ticks:
                act_onsets[tick_on, c] += 1.0
                act_hold_sum[tick_on] += min(dur, 5.0)
                act_hold_cnt[tick_on] += 1.0
            if 0 <= tick_off < n_ticks:
                act_releases[tick_off, c] += 1.0
            if dur >= 0.001:
                act_grid[c, s_idx:e_idx] = True
        elif tt in evt_col:
            c = evt_col[tt]
            if dur < 0.001:
                if 0 <= tick_on < n_ticks:
                    evt_inst[tick_on, c] = 1.0
            else:
                evt_grid[c, s_idx:e_idx] = True

    # Aggregate into sub-ticks
    act_activity = np.zeros((n_ticks, len(action_types)), dtype=np.float32)
    evt_activity = np.zeros((n_ticks, len(event_types)), dtype=np.float32)
    gameplay_frac = np.zeros((n_ticks,), dtype=np.float32)
    for tick in range(n_ticks):
        s = max(0, int((t0 + tick * dt) * sampling_rate))
        e = min(n_samples, int((t0 + (tick + 1) * dt) * sampling_rate))
        if e > s:
            if len(action_types) > 0:
                act_activity[tick] = act_grid[:, s:e].mean(axis=1)
            if len(event_types) > 0:
                evt_activity[tick] = evt_grid[:, s:e].mean(axis=1)
            gameplay_frac[tick] = float(gameplay_grid[s:e].mean())

    act_activity = np.maximum(act_activity, (act_onsets > 0).astype(np.float32))
    evt_activity = np.maximum(evt_activity, evt_inst)

    # 16-d Game-Agnostic Physical Hand Motor Kinematics
    motor = np.zeros((n_ticks, 16), dtype=np.float32)
    dir_indices = [act_col[d] for d in DIRECTION_ACTIONS if d in act_col]
    non_dir_indices = [i for i in range(len(action_types)) if i not in set(dir_indices)]

    for di, d_name in enumerate(DIRECTION_ACTIONS):
        if d_name in act_col:
            motor[:, di] = act_activity[:, act_col[d_name]]
    if dir_indices:
        d_act = act_activity[:, dir_indices]
        motor[:, 4] = d_act.sum(axis=1).clip(0.0, 2.0)
        motor[:, 5] = act_onsets[:, dir_indices].sum(axis=1)
        motor[:, 6] = np.abs(np.diff(d_act, axis=0, prepend=d_act[:1])).sum(axis=1)
    motor[:, 7] = motor[:, 1] - motor[:, 0]  # Net Right - Left horizontal steering

    if non_dir_indices:
        r_act = act_activity[:, non_dir_indices]
        motor[:, 8] = r_act.sum(axis=1)
        motor[:, 9] = (r_act > 0.05).sum(axis=1).astype(np.float32)
        motor[:, 10] = act_onsets[:, non_dir_indices].sum(axis=1)
        motor[:, 11] = act_releases[:, non_dir_indices].sum(axis=1)
        motor[:, 12] = np.where(act_hold_cnt > 0, act_hold_sum / np.maximum(act_hold_cnt, 1.0), 0.0)
        p = r_act / np.maximum(r_act.sum(axis=1, keepdims=True), 1e-6)
        motor[:, 13] = -(p * np.log(np.maximum(p, 1e-6))).sum(axis=1)

    motor[:, 14] = act_onsets.sum(axis=1)
    motor[:, 15] = gameplay_frac

    # OOD-Safe Semantic Action & Event Embeddings
    action_sem = (
        (act_activity @ action_phi).astype(np.float32)
        if action_phi.shape[0] > 0
        else np.zeros((n_ticks, 384), dtype=np.float32)
    )
    if event_phi.shape[0] > 0:
        evt_emb = (evt_activity @ event_phi).astype(np.float32)
        evt_sum = evt_activity.sum(axis=1, keepdims=True).astype(np.float32)
        event_sem = np.concatenate([evt_emb, evt_sum], axis=1)
    else:
        event_sem = np.zeros((n_ticks, 385), dtype=np.float32)
    return motor, action_sem, event_sem


def compute_retinotopic_video_features(chunk: np.ndarray) -> np.ndarray:
    """Extract 52-d OOD-invariant Retinotopic Spatial-Motion features from one tick's RGB frames `(F, H, W, 3)`.

    Preserves contralateral Left/Right hemifield & Upper/Lower visual field topography (critical for V1-V4/MT!):
      - 5 spatial zones (Top-Left, Top-Right, Bottom-Left, Bottom-Right, Center Fovea) x 8 descriptors = 40 dims:
          [mean_R, mean_G, mean_B, std_luma, edge_energy, mean_motion, max_motion, color_sat]
      - 12 explicit Retinotopic Contrast descriptors:
          Left - Right (luma, edge, motion, R-B color), Top - Bottom (luma, edge, motion, R-B color),
          Center - Periphery (luma, edge, motion), Horizontal motion asymmetry (Right_motion - Left_motion)
    """
    f_arr = chunk.astype(np.float32) / 255.0
    n_f, h, w, _ = f_arr.shape
    luma = 0.299 * f_arr[..., 0] + 0.587 * f_arr[..., 1] + 0.114 * f_arr[..., 2]  # (F, H, W)
    # Temporal motion magnitude between consecutive frames
    if n_f > 1:
        motion = np.abs(luma[1:] - luma[:-1])
    else:
        motion = np.zeros_like(luma)
    # Spatial edge magnitude on middle frame
    mid_luma = luma[n_f // 2]
    gx = np.abs(np.diff(mid_luma, axis=1, append=mid_luma[:, -1:]))
    gy = np.abs(np.diff(mid_luma, axis=0, append=mid_luma[-1:, :]))
    edges = gx + gy
    sat = f_arr.max(axis=-1) - f_arr.min(axis=-1)

    mh, mw = max(1, h // 2), max(1, w // 2)
    h1, h2 = h // 4, max(h // 4 + 1, (3 * h) // 4)
    w1, w2 = w // 4, max(w // 4 + 1, (3 * w) // 4)
    zones = [
        (slice(0, mh), slice(0, mw)),     # 0: Top-Left (Left hemifield -> Right cortex!)
        (slice(0, mh), slice(mw, w)),     # 1: Top-Right (Right hemifield -> Left cortex!)
        (slice(mh, h), slice(0, mw)),     # 2: Bottom-Left
        (slice(mh, h), slice(mw, w)),     # 3: Bottom-Right
        (slice(h1, h2), slice(w1, w2)),   # 4: Center Fovea
    ]
    z_feats = np.zeros((5, 8), dtype=np.float32)
    for zi, (ys, xs) in enumerate(zones):
        z_rgb = f_arr[:, ys, xs, :]
        z_lum = luma[:, ys, xs]
        z_mot = motion[:, ys, xs]
        z_edg = edges[ys, xs]
        z_sat = sat[:, ys, xs]
        z_feats[zi, 0:3] = z_rgb.mean(axis=(0, 1, 2))
        z_feats[zi, 3] = float(z_lum.std())
        z_feats[zi, 4] = float(z_edg.mean())
        z_feats[zi, 5] = float(z_mot.mean())
        z_feats[zi, 6] = float(z_mot.max()) if z_mot.size > 0 else 0.0
        z_feats[zi, 7] = float(z_sat.mean())

    # Left = (TL + BL)/2, Right = (TR + BR)/2, Top = (TL + TR)/2, Bottom = (BL + BR)/2, Periph = avg(0..3)
    left = 0.5 * (z_feats[0] + z_feats[2])
    right = 0.5 * (z_feats[1] + z_feats[3])
    top = 0.5 * (z_feats[0] + z_feats[1])
    bot = 0.5 * (z_feats[2] + z_feats[3])
    periph = 0.25 * (z_feats[0] + z_feats[1] + z_feats[2] + z_feats[3])
    fovea = z_feats[4]

    luma_z = 0.299 * z_feats[:, 0] + 0.587 * z_feats[:, 1] + 0.114 * z_feats[:, 2]
    rb_z = z_feats[:, 0] - z_feats[:, 2]
    l_lum, r_lum = 0.5 * (luma_z[0] + luma_z[2]), 0.5 * (luma_z[1] + luma_z[3])
    t_lum, b_lum = 0.5 * (luma_z[0] + luma_z[1]), 0.5 * (luma_z[2] + luma_z[3])
    l_rb, r_rb = 0.5 * (rb_z[0] + rb_z[2]), 0.5 * (rb_z[1] + rb_z[3])
    t_rb, b_rb = 0.5 * (rb_z[0] + rb_z[1]), 0.5 * (rb_z[2] + rb_z[3])
    p_lum = 0.25 * luma_z[:4].sum()

    contrasts = np.array(
        [
            l_lum - r_lum,
            left[4] - right[4],
            left[5] - right[5],
            l_rb - r_rb,
            t_lum - b_lum,
            top[4] - bot[4],
            top[5] - bot[5],
            t_rb - b_rb,
            luma_z[4] - p_lum,
            fovea[4] - periph[4],
            fovea[5] - periph[5],
            right[6] - left[6],
        ],
        dtype=np.float32,
    )
    return np.concatenate([z_feats.reshape(-1), contrasts], axis=0)


def _load_hf_model_fast(model_cls: Any, model_id: str, device: str) -> Any:
    """Load HF Transformer in bfloat16 with fused SDPA/FlashAttention enabled when supported."""
    import torch

    if "cuda" in device:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    try:
        return model_cls.from_pretrained(model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa").eval().to(device)
    except Exception:
        return model_cls.from_pretrained(model_id, torch_dtype=torch.bfloat16).eval().to(device)


def decode_media_once(
    video_path: str | Path,
    audio_sr: int = 16000,
    target_fps: float = 12.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode video (~12fps) AND mono audio in ONE single PyAV pass (eliminates double .mp4 open!)."""
    import av

    frames: List[np.ndarray] = []
    times: List[float] = []
    audio_chunks: List[np.ndarray] = []

    container = av.open(str(video_path))
    v_stream = container.streams.video[0]
    v_stream.thread_type = "AUTO"
    fps_est = float(v_stream.average_rate) if v_stream.average_rate is not None else 60.0
    frame_stride = max(1, int(round(fps_est / target_fps)))

    has_audio = len(container.streams.audio) > 0
    a_stream = container.streams.audio[0] if has_audio else None
    resampler = av.AudioResampler(format="flt", layout="mono", rate=audio_sr) if has_audio else None

    streams_to_demux = [v_stream, a_stream] if a_stream is not None else [v_stream]
    v_idx = 0
    for packet in container.demux(streams_to_demux):
        if packet.dts is None:
            continue
        if packet.stream.type == "video":
            for frame in packet.decode():
                if (v_idx % frame_stride) == 0:
                    frames.append(frame.to_ndarray(format="rgb24"))
                    ts = float(frame.pts * v_stream.time_base) if frame.pts is not None else (v_idx / max(fps_est, 1.0))
                    times.append(ts)
                v_idx += 1
        elif packet.stream.type == "audio" and resampler is not None:
            for frame in packet.decode():
                for rf in resampler.resample(frame):
                    audio_chunks.append(rf.to_ndarray().reshape(-1))
    container.close()

    frames_arr = np.asarray(frames, dtype=np.uint8) if frames else np.zeros((0, 1, 1, 3), dtype=np.uint8)
    times_arr = np.asarray(times, dtype=np.float64) if times else np.zeros((0,), dtype=np.float64)
    wav_arr = np.concatenate(audio_chunks, axis=0).astype(np.float32) if audio_chunks else np.zeros((0,), dtype=np.float32)
    return frames_arr, times_arr, wav_arr


class VideoFeatureExtractor:
    """Pluggable batched frozen video backbone (`vjepa2`, `dinov3`, `dinov2`, `slow_r50`, or `pixel_stats`)."""

    DEFAULT_MODEL_IDS = {
        "vjepa2": "facebook/vjepa2-vitl-fpc64-256",
        "dinov3": "facebook/dinov3-vitl16-pretrain-lvd1689m",
        "dinov2": "facebook/dinov2-large",
    }

    def __init__(
        self,
        backbone: str = "vjepa2",
        out_dim: int = 1024,
        device: str = "cuda",
        batch_size: int = 32,
        model_id: Optional[str] = None,
        vis_stride_ticks: int = 3,
    ) -> None:
        self.backbone = backbone
        self.out_dim = int(out_dim)
        self.device = device
        self.batch_size = max(1, int(batch_size))
        self.model_id = model_id or self.DEFAULT_MODEL_IDS.get(backbone)
        self.vis_stride_ticks = max(1, int(vis_stride_ticks))
        self.model: Any = None
        self.processor: Any = None
        self._proj_matrix: Optional[np.ndarray] = None
        self._init_backbone()

    def _init_backbone(self) -> None:
        import torch

        if self.backbone == "pixel_stats":
            return
        if self.backbone == "vjepa2":
            from transformers import AutoModel, AutoVideoProcessor

            mid = str(self.model_id)
            self.processor = AutoVideoProcessor.from_pretrained(mid)
            self.model = _load_hf_model_fast(AutoModel, mid, self.device)
        elif self.backbone in ("dinov3", "dinov2"):
            from transformers import AutoImageProcessor, AutoModel

            mid = str(self.model_id)
            self.processor = AutoImageProcessor.from_pretrained(mid)
            self.model = _load_hf_model_fast(AutoModel, mid, self.device)
        elif self.backbone == "slow_r50":
            from torchvision.models.feature_extraction import create_feature_extractor

            m = torch.hub.load("facebookresearch/pytorchvideo", "slow_r50", pretrained=True).eval().to(self.device)
            self.model = create_feature_extractor(m, return_nodes=["blocks.5.pool"])
        else:
            raise ValueError(f"Unsupported video backbone={self.backbone!r}")

    def _project_dim(self, feats: np.ndarray) -> np.ndarray:
        """Preserve native dimensions losslessly (zero-pad if smaller; deterministic projection only if larger)."""
        arr = feats.astype(np.float32)
        in_d = arr.shape[-1]
        if in_d == self.out_dim:
            return arr
        if in_d < self.out_dim:
            return np.pad(arr, ((0, 0), (0, self.out_dim - in_d)), mode="constant").astype(np.float32)
        if self._proj_matrix is None:
            rng = np.random.default_rng(2027)
            self._proj_matrix = (rng.standard_normal((in_d, self.out_dim)) / np.sqrt(in_d)).astype(np.float32)
        return (arr @ self._proj_matrix).astype(np.float32)

    def extract_from_decoded(
        self,
        frames_arr: np.ndarray,
        times_arr: np.ndarray,
        recording: Dict[str, Any],
        sub_steps_per_tr: int = 3,
        tr: float = TR_SECONDS,
        precomputed_retino: Optional[np.ndarray] = None,
        precomputed_chunks: Optional[List[np.ndarray]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run batched GPU video feature extraction from pre-decoded RGB frames."""
        import torch

        n_ticks = recording["n_trs"] * sub_steps_per_tr
        dt = tr / float(sub_steps_per_tr)
        t0 = float(recording["first_tr_in_video"])

        if frames_arr.shape[0] == 0:
            return np.zeros((n_ticks, self.out_dim), dtype=np.float32), np.zeros((n_ticks, 52), dtype=np.float32)

        if precomputed_chunks is not None and precomputed_retino is not None:
            tick_chunks = precomputed_chunks
            retino_arr = precomputed_retino
        else:
            tick_chunks = []
            retino_list: List[np.ndarray] = []
            for tick in range(n_ticks):
                s = t0 + tick * dt
                e = s + dt
                idx = np.where((times_arr >= s) & (times_arr < e))[0]
                if idx.size == 0:
                    idx = np.array([int(np.argmin(np.abs(times_arr - s)))])
                ch = frames_arr[idx]
                tick_chunks.append(ch)
                retino_list.append(compute_retinotopic_video_features(ch))
            retino_arr = np.asarray(retino_list, dtype=np.float32)

        raw_feats: List[np.ndarray] = []
        dev_type = "cuda" if "cuda" in self.device else "cpu"

        if self.backbone == "pixel_stats":
            for chunk in tick_chunks:
                mid = chunk[len(chunk) // 2].astype(np.float32) / 255.0
                delta = (chunk[-1].astype(np.float32) - chunk[0].astype(np.float32)) / 255.0
                h, w, _ = mid.shape
                bh, bw = max(1, h // 8), max(1, w // 8)
                grid_m = mid[: bh * 8, : bw * 8].reshape(8, bh, 8, bw, 3).mean(axis=(1, 3)).reshape(-1)
                grid_d = np.abs(delta[: bh * 8, : bw * 8]).reshape(8, bh, 8, bw, 3).mean(axis=(1, 3)).reshape(-1)
                raw_feats.append(np.concatenate([grid_m, grid_d], axis=0))
            return self._project_dim(np.asarray(raw_feats, dtype=np.float32)), retino_arr

        if self.backbone == "vjepa2":
            # MAX-TURBO V-JEPA-2: sample 1 temporal tubelet per `vis_stride_ticks` (default 3 = 1/TR = 0.67 Hz,
            # 4.5x above fMRI BOLD Nyquist!) packing 8 steps (= 8 TRs = 12s continuous motion!) into ONE 16-frame clip,
            # then smoothly interpolate back to exact `n_ticks` (retino/motor/audio remain full 3 ticks/TR!).
            stride = self.vis_stride_ticks
            step_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
            for s0 in range(0, n_ticks, stride):
                g_chunks = tick_chunks[s0 : min(n_ticks, s0 + stride)]
                step_pairs.append((g_chunks[0][0], g_chunks[-1][-1]))
            n_steps = len(step_pairs)

            ticks_per_clip = 8
            img_size = int(getattr(getattr(self.model, "config", None), "crop_size", 256))
            patch_size = int(getattr(getattr(self.model, "config", None), "patch_size", 16))
            n_spatial = (img_size // patch_size) ** 2
            im_mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 1, 3, 1, 1)
            im_std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 1, 3, 1, 1)

            clip_tensors: List[torch.Tensor] = []
            clip_valid_lens: List[int] = []
            for c0 in range(0, n_steps, ticks_per_clip):
                c_pairs = step_pairs[c0 : c0 + ticks_per_clip]
                valid_k = len(c_pairs)
                picked = [f for pair in c_pairs for f in pair]
                while len(picked) < ticks_per_clip * 2:
                    picked.append(picked[-1])
                clip_tensors.append(torch.from_numpy(np.stack(picked, axis=0)))
                clip_valid_lens.append(valid_k)

            clip_bs = max(1, self.batch_size // 2)
            step_vecs_list: List[np.ndarray] = []
            for b0 in range(0, len(clip_tensors), clip_bs):
                b_clips = torch.stack(clip_tensors[b0 : b0 + clip_bs], dim=0).to(self.device, non_blocking=True)
                b_n, t_f, h0, w0, _ = b_clips.shape
                x = b_clips.permute(0, 1, 4, 2, 3).reshape(b_n * t_f, 3, h0, w0).float() / 255.0
                if h0 != img_size or w0 != img_size:
                    x = torch.nn.functional.interpolate(x, size=(img_size, img_size), mode="bilinear", align_corners=False)
                x = x.reshape(b_n, t_f, 3, img_size, img_size)
                x = ((x - im_mean) / im_std).to(torch.bfloat16 if dev_type == "cuda" else torch.float32)

                with torch.no_grad(), torch.amp.autocast(device_type=dev_type, dtype=torch.bfloat16):
                    out = self.model(pixel_values_videos=x, output_hidden_states=True)
                    hs = out.hidden_states
                    h_mix = 0.5 * hs[len(hs) // 2].float() + 0.5 * hs[-1].float()
                    t_tube = h_mix.shape[1] // n_spatial
                    if t_tube * n_spatial == h_mix.shape[1] and t_tube == ticks_per_clip:
                        tick_vecs = h_mix.reshape(b_n, t_tube, n_spatial, -1).mean(dim=2).cpu().numpy()
                    else:
                        tick_vecs = h_mix.mean(dim=1, keepdim=True).expand(b_n, ticks_per_clip, -1).cpu().numpy()
                for bi, vk in enumerate(clip_valid_lens[b0 : b0 + clip_bs]):
                    step_vecs_list.extend(tick_vecs[bi, :vk])

            vis_steps = np.asarray(step_vecs_list, dtype=np.float32)  # (n_steps, D)
            if stride > 1 and vis_steps.shape[0] != n_ticks:
                vt = torch.from_numpy(vis_steps).transpose(0, 1).unsqueeze(0)  # (1, D, n_steps)
                vis_full = (
                    torch.nn.functional.interpolate(vt, size=n_ticks, mode="linear", align_corners=False)
                    .squeeze(0)
                    .transpose(0, 1)
                    .numpy()
                )
            else:
                vis_full = vis_steps[:n_ticks]
            return self._project_dim(vis_full), retino_arr

        if self.backbone in ("dinov3", "dinov2"):
            stride = self.vis_stride_ticks
            step_pairs = [
                (tick_chunks[s0][0], tick_chunks[min(n_ticks, s0 + stride) - 1][-1])
                for s0 in range(0, n_ticks, stride)
            ]
            img_size = 224
            im_mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
            im_std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
            bs = self.batch_size
            step_vecs_list = []
            for b0 in range(0, len(step_pairs), bs):
                b_pairs = step_pairs[b0 : b0 + bs]
                imgs_np = np.stack([f for pair in b_pairs for f in pair], axis=0)
                x = torch.from_numpy(imgs_np).to(self.device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
                if x.shape[-2] != img_size or x.shape[-1] != img_size:
                    x = torch.nn.functional.interpolate(x, size=(img_size, img_size), mode="bilinear", align_corners=False)
                x = ((x - im_mean) / im_std).to(torch.bfloat16 if dev_type == "cuda" else torch.float32)
                with torch.no_grad(), torch.amp.autocast(device_type=dev_type, dtype=torch.bfloat16):
                    out = self.model(pixel_values=x, output_hidden_states=True)
                    hs = out.hidden_states
                    f_early = hs[len(hs) // 3][:, 0].float()
                    f_mid = hs[(2 * len(hs)) // 3][:, 0].float()
                    f_late = hs[-1][:, 0].float()
                    feats = (0.33 * f_early + 0.33 * f_mid + 0.34 * f_late).reshape(len(b_pairs), 2, -1).mean(dim=1)
                step_vecs_list.extend(feats.cpu().numpy())
            vis_steps = np.asarray(step_vecs_list, dtype=np.float32)
            if stride > 1 and vis_steps.shape[0] != n_ticks:
                vt = torch.from_numpy(vis_steps).transpose(0, 1).unsqueeze(0)
                vis_full = (
                    torch.nn.functional.interpolate(vt, size=n_ticks, mode="linear", align_corners=False)
                    .squeeze(0)
                    .transpose(0, 1)
                    .numpy()
                )
            else:
                vis_full = vis_steps[:n_ticks]
            return self._project_dim(vis_full), retino_arr

        bs = self.batch_size
        for b0 in range(0, n_ticks, bs):
            batch_chunks = tick_chunks[b0 : b0 + bs]
            if self.backbone == "slow_r50":
                mean = torch.tensor([0.45, 0.45, 0.45]).view(1, 3, 1, 1, 1)
                std = torch.tensor([0.225, 0.225, 0.225]).view(1, 3, 1, 1, 1)
                tensors = []
                for ch in batch_chunks:
                    sub_idx = np.linspace(0, len(ch) - 1, 8, dtype=int)
                    x = torch.from_numpy(ch[sub_idx]).permute(3, 0, 1, 2).float() / 255.0
                    x = torch.nn.functional.interpolate(
                        x.transpose(0, 1), size=(256, 256), mode="bilinear", align_corners=False
                    ).transpose(0, 1)
                    tensors.append(x)
                bx = ((torch.stack(tensors, dim=0) - mean) / std).to(self.device)
                with torch.no_grad(), torch.amp.autocast(device_type=dev_type, dtype=torch.bfloat16):
                    feats = self.model(bx)["blocks.5.pool"].flatten(1).float()
                raw_feats.extend(feats.cpu().numpy())

        return self._project_dim(np.asarray(raw_feats, dtype=np.float32)), retino_arr

    def extract_recording(
        self,
        video_path: str | Path,
        recording: Dict[str, Any],
        sub_steps_per_tr: int = 3,
        tr: float = TR_SECONDS,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Convenience wrapper decoding video + extracting features."""
        frames_arr, times_arr, _ = decode_media_once(video_path)
        return self.extract_from_decoded(frames_arr, times_arr, recording, sub_steps_per_tr=sub_steps_per_tr, tr=tr)


class AudioFeatureExtractor:
    """Pluggable batched frozen audio backbone (`wav2vec2_bert`, `ast`, `clap`, or fast `mfcc_mel`).

    - `wav2vec2_bert`: Speech/acoustic continuous SSL (1024-d, 16 kHz) — Algonauts 2025 winner backbone.
    - `ast`:           Audio Spectrogram Transformer pretrained on AudioSet SFX+Music (768-d, 16 kHz).
    - `clap`:          LAION CLAP-HTSAT general SFX+Music audio encoder (768-d, 48 kHz).
    """

    DEFAULT_MODEL_IDS = {
        "wav2vec2_bert": "facebook/w2v-bert-2.0",
        "ast": "MIT/ast-finetuned-audioset-10-10-0.4593",
        "clap": "laion/clap-htsat-unfused",
    }

    def __init__(
        self,
        backbone: str = "wav2vec2_bert",
        out_dim: int = 1024,
        device: str = "cuda",
        batch_size: int = 64,
        model_id: Optional[str] = None,
    ) -> None:
        self.backbone = backbone
        self.out_dim = int(out_dim)
        self.device = device
        self.batch_size = max(1, int(batch_size))
        self.model_id = model_id or self.DEFAULT_MODEL_IDS.get(backbone)
        self.target_sr = 48000 if backbone == "clap" else 16000
        self.model: Any = None
        self.processor: Any = None
        self._proj_matrix: Optional[np.ndarray] = None

        if self.backbone == "wav2vec2_bert":
            from transformers import AutoFeatureExtractor, Wav2Vec2BertModel

            mid = str(self.model_id)
            self.processor = AutoFeatureExtractor.from_pretrained(mid)
            self.model = _load_hf_model_fast(Wav2Vec2BertModel, mid, self.device)
        elif self.backbone == "ast":
            from transformers import ASTModel, AutoFeatureExtractor

            mid = str(self.model_id)
            self.processor = AutoFeatureExtractor.from_pretrained(mid)
            self.model = _load_hf_model_fast(ASTModel, mid, self.device)
        elif self.backbone == "clap":
            from transformers import AutoFeatureExtractor, ClapAudioModel

            mid = str(self.model_id)
            self.processor = AutoFeatureExtractor.from_pretrained(mid)
            self.model = _load_hf_model_fast(ClapAudioModel, mid, self.device)
        elif self.backbone != "mfcc_mel":
            raise ValueError(f"Unsupported audio backbone={self.backbone!r}")

    def _project_dim(self, feats: np.ndarray) -> np.ndarray:
        """Preserve native pretrained channels losslessly (zero-pad if smaller; project only if larger)."""
        arr = feats.astype(np.float32)
        in_d = arr.shape[-1]
        if in_d == self.out_dim:
            return arr
        if in_d < self.out_dim:
            return np.pad(arr, ((0, 0), (0, self.out_dim - in_d)), mode="constant").astype(np.float32)
        if self._proj_matrix is None:
            rng = np.random.default_rng(2028)
            self._proj_matrix = (rng.standard_normal((in_d, self.out_dim)) / np.sqrt(in_d)).astype(np.float32)
        return (arr @ self._proj_matrix).astype(np.float32)

    def extract_from_waveform(
        self,
        wav: np.ndarray,
        recording: Dict[str, Any],
        sub_steps_per_tr: int = 3,
        tr: float = TR_SECONDS,
    ) -> np.ndarray:
        """Run batched GPU audio feature extraction from a pre-decoded mono waveform."""
        n_ticks = recording["n_trs"] * sub_steps_per_tr
        dt = tr / float(sub_steps_per_tr)
        t0 = float(recording["first_tr_in_video"])
        sr = self.target_sr
        if wav.size == 0:
            return np.zeros((n_ticks, self.out_dim), dtype=np.float32)

        raw_feats: List[np.ndarray] = []
        if self.backbone == "ast" and self.model is not None:
            # TURBO AST WINDOWING: AST natively encodes 10.24s (1024 mel frames -> 12 freq x 101 time patches)!
            # Instead of padding every 0.5s tick to 10.24s (20x wasted compute!), feed 20 ticks (~9.93s) at once
            # and slice the exact 101-step temporal patch axis back into each of the 20 sub-ticks -> 20x FASTER!
            import torch

            dev_type = "cuda" if "cuda" in self.device else "cpu"
            ticks_per_win = 20  # 20 * 0.4967s = 9.93s fits cleanly inside AST's 10.24s window!
            win_dur_s = 10.24
            win_wavs: List[np.ndarray] = []
            win_valid_k: List[int] = []
            for w0 in range(0, n_ticks, ticks_per_win):
                vk = min(ticks_per_win, n_ticks - w0)
                s = max(0, int((t0 + w0 * dt) * sr))
                e = min(wav.size, int((t0 + (w0 + vk) * dt) * sr))
                seg = wav[s:e] if e > s else np.zeros(int(0.5 * sr), dtype=np.float32)
                if seg.size < 400:
                    seg = np.pad(seg, (0, 400 - seg.size))
                win_wavs.append(seg)
                win_valid_k.append(vk)

            win_bs = max(1, self.batch_size // 2)
            for b0 in range(0, len(win_wavs), win_bs):
                batch_wavs = win_wavs[b0 : b0 + win_bs]
                inputs = self.processor(batch_wavs, sampling_rate=sr, return_tensors="pt").to(self.device)
                with torch.no_grad(), torch.amp.autocast(device_type=dev_type, dtype=torch.bfloat16):
                    out = self.model(**inputs, output_hidden_states=True)
                    hs = out.hidden_states
                    h_mix = 0.5 * hs[len(hs) // 2].float() + 0.5 * hs[-1].float()  # (B, 2 + 12*101, 768)
                    patches = h_mix[:, 2:, :]
                    b_n, n_p, d_h = patches.shape
                    if n_p == 12 * 101:
                        # Average over 12 frequency patches -> (B, 101_time, 768) covering 0..10.24s
                        t_grid = patches.reshape(b_n, 12, 101, d_h).mean(dim=1).cpu().numpy()
                    else:
                        n_t = max(1, n_p // 12)
                        t_grid = patches[:, : 12 * n_t, :].reshape(b_n, 12, n_t, d_h).mean(dim=1).cpu().numpy()
                n_t_cols = t_grid.shape[1]
                for bi, vk in enumerate(win_valid_k[b0 : b0 + win_bs]):
                    for k_i in range(vk):
                        c_s = int(np.floor((k_i * dt / win_dur_s) * n_t_cols))
                        c_e = max(c_s + 1, int(np.ceil(((k_i + 1) * dt / win_dur_s) * n_t_cols)))
                        c_s = min(c_s, n_t_cols - 1)
                        c_e = min(c_e, n_t_cols)
                        raw_feats.append(t_grid[bi, c_s:c_e].mean(axis=0))
            return self._project_dim(np.asarray(raw_feats, dtype=np.float32))

        if self.backbone in ("wav2vec2_bert", "clap") and self.model is not None:
            import torch

            dev_type = "cuda" if "cuda" in self.device else "cpu"
            min_len = max(400, int(0.1 * sr))
            segs: List[np.ndarray] = []
            for tick in range(n_ticks):
                s = max(0, int((t0 + tick * dt) * sr))
                e = min(wav.size, int((t0 + (tick + 1) * dt) * sr))
                seg = wav[s:e] if e > s else np.zeros(min_len, dtype=np.float32)
                if seg.size < min_len:
                    seg = np.pad(seg, (0, min_len - seg.size))
                segs.append(seg)
            bs = self.batch_size
            for b0 in range(0, n_ticks, bs):
                batch_segs = segs[b0 : b0 + bs]
                if self.backbone == "clap":
                    inputs = self.processor(batch_segs, sampling_rate=sr, return_tensors="pt").to(self.device)
                    with torch.no_grad(), torch.amp.autocast(device_type=dev_type, dtype=torch.bfloat16):
                        out = self.model(**inputs)
                        feats = out.pooler_output.float()
                else:
                    inputs = self.processor(batch_segs, sampling_rate=sr, return_tensors="pt", padding=True).to(self.device)
                    with torch.no_grad(), torch.amp.autocast(device_type=dev_type, dtype=torch.bfloat16):
                        out = self.model(**inputs, output_hidden_states=True)
                        hs = out.hidden_states
                        feats = 0.5 * hs[len(hs) // 2].float().mean(dim=1) + 0.5 * hs[-1].float().mean(dim=1)
                raw_feats.extend(feats.cpu().numpy())
            return self._project_dim(np.asarray(raw_feats, dtype=np.float32))

        for tick in range(n_ticks):
            s = max(0, int((t0 + tick * dt) * sr))
            e = min(wav.size, int((t0 + (tick + 1) * dt) * sr))
            seg = wav[s:e] if e > s else np.zeros(256, dtype=np.float32)
            # Fast log-spectrum + energy + zero-crossing descriptor (zero external librosa required!)
            n_fft = 512
            if seg.size < n_fft:
                seg = np.pad(seg, (0, n_fft - seg.size))
            spec = np.abs(np.fft.rfft(seg[: (seg.size // n_fft) * n_fft].reshape(-1, n_fft), axis=-1))
            log_spec = np.log1p(spec)
            feat = np.concatenate(
                [
                    log_spec.mean(axis=0)[:128],
                    log_spec.std(axis=0)[:120],
                    np.array(
                        [
                            float(np.sqrt(np.mean(seg * seg))),
                            float(np.max(np.abs(seg))),
                            float(np.mean(np.abs(np.diff(np.signbit(seg).astype(np.float32))))),
                            float(np.percentile(np.abs(seg), 90)),
                            float(log_spec.mean()),
                            float(log_spec.max()),
                            float(np.diff(log_spec.mean(axis=1)).clip(min=0.0).mean()) if log_spec.shape[0] > 1 else 0.0,
                            float(np.abs(np.diff(seg)).mean()),
                        ],
                        dtype=np.float32,
                    ),
                ],
                axis=0,
            )
            raw_feats.append(feat)
        return self._project_dim(np.asarray(raw_feats, dtype=np.float32))

    def extract_recording(
        self,
        video_path: str | Path,
        recording: Dict[str, Any],
        sub_steps_per_tr: int = 3,
        tr: float = TR_SECONDS,
    ) -> np.ndarray:
        _, _, wav = decode_media_once(video_path, audio_sr=self.target_sr)
        return self.extract_from_waveform(wav, recording, sub_steps_per_tr=sub_steps_per_tr, tr=tr)


def _cpu_prepare_recording(
    rec: Dict[str, Any],
    action_types: List[str],
    action_phi: np.ndarray,
    event_types: List[str],
    event_phi: np.ndarray,
    audio_sr: int,
    sub_steps_per_tr: int,
    tr: float,
    events_cache: Dict[str, Tuple[pd.DataFrame, pd.Series]],
) -> Dict[str, Any]:
    """Background CPU worker: single-pass PyAV decode + retinotopy + motor/events + official lowlevel."""
    frames_arr, times_arr, wav_arr = decode_media_once(rec["video_path"], audio_sr=audio_sr)
    n_ticks = rec["n_trs"] * sub_steps_per_tr
    dt = tr / float(sub_steps_per_tr)
    t0 = float(rec["first_tr_in_video"])

    tick_chunks: List[np.ndarray] = []
    if frames_arr.shape[0] > 0:
        retino_list: List[np.ndarray] = []
        for tick in range(n_ticks):
            s = t0 + tick * dt
            e = s + dt
            idx = np.where((times_arr >= s) & (times_arr < e))[0]
            if idx.size == 0:
                idx = np.array([int(np.argmin(np.abs(times_arr - s)))])
            ch = frames_arr[idx]
            tick_chunks.append(ch)
            retino_list.append(compute_retinotopic_video_features(ch))
        retino_arr = np.asarray(retino_list, dtype=np.float32)
    else:
        retino_arr = np.zeros((n_ticks, 52), dtype=np.float32)

    motor, action_sem, event_sem = extract_motor_and_semantic_subticks(
        rec,
        action_types,
        action_phi,
        event_types,
        event_phi,
        sub_steps_per_tr=sub_steps_per_tr,
        tr=tr,
        events_cache=events_cache,
    )
    ll_official = extract_lowlevel_subticks(rec["lowlevel_path"], rec, sub_steps_per_tr=sub_steps_per_tr, tr=tr)
    lowlevel = np.concatenate([ll_official, retino_arr], axis=1).astype(np.float32)
    return {
        "rec": rec,
        "frames_arr": frames_arr,
        "times_arr": times_arr,
        "wav_arr": wav_arr,
        "tick_chunks": tick_chunks,
        "retino_arr": retino_arr,
        "motor": motor,
        "action_sem": action_sem,
        "event_sem": event_sem,
        "lowlevel": lowlevel,
    }


def run_feature_extraction(
    data_dir: str | Path,
    cache_dir: str | Path,
    games: List[str],
    subjects: Optional[List[str]] = None,
    video_backbone: str = "vjepa2",
    audio_backbone: str = "ast",
    video_model_id: Optional[str] = None,
    audio_model_id: Optional[str] = None,
    text_backend: str = "minilm",
    vis_dim: int = 1024,
    aud_dim: int = 1024,
    sub_steps_per_tr: int = 3,
    vis_stride_ticks: int = 3,
    tr: float = TR_SECONDS,
    device: str = "cuda",
    extract_batch_size: int = 32,
    num_cpu_workers: int = 4,
    max_recordings_per_game: int = 0,
) -> Path:
    """Pipelined GPU+CPU extraction: 4 CPU threads prefetch & decode media while RTX 3090 runs SDPA backbones!"""
    import h5py

    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    subjects = list(subjects or ALL_SUBJECTS)

    action_types, action_descs, event_types, event_descs = load_event_vocabulary(data_dir)
    action_phi = encode_text_descriptions([action_descs[a] for a in action_types], dim=384, backend=text_backend)
    event_phi = encode_text_descriptions([event_descs[e] for e in event_types], dim=384, backend=text_backend)

    vis_ext = VideoFeatureExtractor(
        backbone=video_backbone,
        out_dim=vis_dim,
        device=device,
        batch_size=extract_batch_size,
        model_id=video_model_id,
        vis_stride_ticks=vis_stride_ticks,
    )
    aud_ext = AudioFeatureExtractor(
        backbone=audio_backbone,
        out_dim=aud_dim,
        device=device,
        batch_size=max(extract_batch_size * 2, 32),
        model_id=audio_model_id,
    )

    events_cache: Dict[str, Tuple[pd.DataFrame, pd.Series]] = {}
    manifest: List[Dict[str, Any]] = []
    n_workers = max(1, int(num_cpu_workers))
    prefetch_depth = n_workers * 2

    with ThreadPoolExecutor(max_workers=n_workers) as cpu_pool, ThreadPoolExecutor(max_workers=2) as io_pool:
        pending_writes: List[Future] = []
        for game in games:
            for sub in subjects:
                recs = list_game_recordings(data_dir, subject=sub, game=game, tr=tr)
                if not recs:
                    continue
                if max_recordings_per_game > 0:
                    recs = recs[:max_recordings_per_game]

                # Pre-populate events_cache on main thread once per unique run .tsv (zero thread contention!)
                for ef in {r["events_file"] for r in recs}:
                    if ef not in events_cache:
                        df = pd.read_csv(ef, sep="\t")
                        events_cache[ef] = (df, df["stim_file"].ffill().map(lambda s: Path(str(s)).stem))

                fmri_path = (
                    Path(data_dir)
                    / game
                    / "fmri"
                    / f"{sub}_task-{game}_space-MNI152NLin2009cAsym_atlas-cneuromod2026_desc-{N_PARCELS}Parcels_timeseries.h5"
                )
                fmri_h5 = h5py.File(str(fmri_path), "r") if fmri_path.is_file() else None
                sub_out = cache_root / game / sub
                sub_out.mkdir(parents=True, exist_ok=True)

                # Separate already-cached recordings (instant resume) from pending ones
                todo_recs: List[Dict[str, Any]] = []
                for rec in recs:
                    rec_id = rec["recording_id"]
                    npz_path = sub_out / f"{rec_id}.npz"
                    if npz_path.is_file():
                        with np.load(str(npz_path)) as z:
                            n_trs_saved = int(z["motor"].shape[0] // sub_steps_per_tr)
                            has_fmri = "fmri" in z
                        manifest.append(
                            {
                                "recording_id": rec_id,
                                "subject": sub,
                                "game": game,
                                "run_key": rec["run_key"],
                                "n_trs": n_trs_saved,
                                "has_fmri": has_fmri,
                                "path": str(npz_path.relative_to(cache_root)),
                            }
                        )
                    else:
                        todo_recs.append(rec)

                try:
                    try:
                        from tqdm import tqdm as _tqdm

                        pbar = _tqdm(total=len(todo_recs), desc=f"{game}/{sub}", unit="vid")
                    except Exception:
                        pbar = None

                    # Pipelined CPU prefetch ring buffer feeding the GPU back-to-back!
                    futures: List[Future] = []
                    submit_idx = 0
                    while submit_idx < min(prefetch_depth, len(todo_recs)):
                        futures.append(
                            cpu_pool.submit(
                                _cpu_prepare_recording,
                                todo_recs[submit_idx],
                                action_types,
                                action_phi,
                                event_types,
                                event_phi,
                                aud_ext.target_sr,
                                sub_steps_per_tr,
                                tr,
                                events_cache,
                            )
                        )
                        submit_idx += 1

                    while futures:
                        prep = futures.pop(0).result()
                        if submit_idx < len(todo_recs):
                            futures.append(
                                cpu_pool.submit(
                                    _cpu_prepare_recording,
                                    todo_recs[submit_idx],
                                    action_types,
                                    action_phi,
                                    event_types,
                                    event_phi,
                                    aud_ext.target_sr,
                                    sub_steps_per_tr,
                                    tr,
                                    events_cache,
                                )
                            )
                            submit_idx += 1

                        rec = prep["rec"]
                        rec_id = rec["recording_id"]
                        npz_path = sub_out / f"{rec_id}.npz"

                        vis, _ = vis_ext.extract_from_decoded(
                            prep["frames_arr"],
                            prep["times_arr"],
                            rec,
                            sub_steps_per_tr=sub_steps_per_tr,
                            tr=tr,
                            precomputed_retino=prep["retino_arr"],
                            precomputed_chunks=prep["tick_chunks"],
                        )
                        aud = aud_ext.extract_from_waveform(
                            prep["wav_arr"], rec, sub_steps_per_tr=sub_steps_per_tr, tr=tr
                        )
                        payload: Dict[str, np.ndarray] = {
                            "vis": vis.astype(np.float16),
                            "aud": aud.astype(np.float16),
                            "motor": prep["motor"].astype(np.float32),
                            "action_sem": prep["action_sem"].astype(np.float16),
                            "event_sem": prep["event_sem"].astype(np.float16),
                            "lowlevel": prep["lowlevel"].astype(np.float32),
                        }
                        n_trs_eff = rec["n_trs"]
                        has_fmri = False
                        if fmri_h5 is not None and rec["run_key"] in fmri_h5:
                            fmri_run = fmri_h5[rec["run_key"]]
                            fmri_slice = np.asarray(fmri_run[rec["first_tr"] : rec["last_tr"]], dtype=np.float32)
                            if fmri_slice.shape[0] < n_trs_eff:
                                n_trs_eff = fmri_slice.shape[0]
                                n_ticks_eff = n_trs_eff * sub_steps_per_tr
                                for k in list(payload.keys()):
                                    payload[k] = payload[k][:n_ticks_eff]
                            if n_trs_eff > 0:
                                payload["fmri"] = fmri_slice[:n_trs_eff]
                                has_fmri = True

                        if n_trs_eff > 0:
                            # Async non-blocking disk write
                            pending_writes.append(io_pool.submit(np.savez, str(npz_path), **payload))
                            if len(pending_writes) > 16:
                                pending_writes.pop(0).result()
                            manifest.append(
                                {
                                    "recording_id": rec_id,
                                    "subject": sub,
                                    "game": game,
                                    "run_key": rec["run_key"],
                                    "n_trs": n_trs_eff,
                                    "has_fmri": has_fmri,
                                    "path": str(npz_path.relative_to(cache_root)),
                                }
                            )
                        if pbar is not None:
                            pbar.update(1)
                    if pbar is not None:
                        pbar.close()
                finally:
                    if fmri_h5 is not None:
                        fmri_h5.close()

        for fw in pending_writes:
            fw.result()

    manifest_path = cache_root / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "tr": tr,
                "sub_steps_per_tr": sub_steps_per_tr,
                "vis_stride_ticks": vis_stride_ticks,
                "video_backbone": video_backbone,
                "audio_backbone": audio_backbone,
                "vis_dim": vis_dim,
                "aud_dim": aud_dim,
                "recordings": manifest,
            },
            f,
            indent=2,
        )
    return manifest_path
