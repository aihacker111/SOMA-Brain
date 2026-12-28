"""End-to-end training engine for SOMA-Brain v16, matched Transformer baseline, and Per-Parcel Banded Ridge."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..config import ExperimentConfig
from ..data.dataset import (
    BrainChunkDataset,
    load_recording_arrays,
    resolve_eval_game_stats,
    split_manifest,
)
from ..encoders.modality_fusion import MODALITY_ORDER
from ..model.baselines import (
    PerParcelBandedRidge,
    TRIBETransformerBaseline,
    build_lagged_design_matrix,
    build_lagged_design_matrix_full,
)
from ..model.soma_brain import SOMABrainModel
from .evaluate import evaluate_model_on_manifest, evaluate_predictions_exact
from .losses import compute_total_loss
from .optim import ModelEMA, build_optimizer, reset_cell_moments


def build_model_from_config(cfg: ExperimentConfig) -> nn.Module:
    if cfg.model_type == "soma_brain":
        model: nn.Module = SOMABrainModel(cfg)
    elif cfg.model_type == "transformer_baseline":
        model = TRIBETransformerBaseline(cfg)
    else:
        raise ValueError(f"Unsupported neural model_type={cfg.model_type!r}")
    report = model.param_budget_report()
    total = int(report["total_trainable"])
    if cfg.param_cap > 0 and total > cfg.param_cap:
        raise ValueError(
            f"Model {cfg.model_type} exceeds strict parameter cap: {total:,} > {cfg.param_cap:,}. "
            f"Breakdown: {report}"
        )
    return model


def _lr_schedule(step: int, total_steps: int, base_lr: float, warmup_ratio: float, min_lr_ratio: float) -> float:
    warm = max(1, int(total_steps * warmup_ratio))
    if step < warm:
        return base_lr * float(step + 1) / float(warm)
    prog = min(1.0, float(step - warm) / float(max(1, total_steps - warm)))
    cos_val = 0.5 * (1.0 + math.cos(math.pi * prog))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cos_val)


def train_neural_model(
    cfg: ExperimentConfig,
    cache_dir: str | Path,
    out_dir: str | Path,
    split_name: str = "logo_shinobi",
    device_str: str = "auto",
    epochs_override: Optional[int] = None,
    batch_size_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Train `SOMABrainModel` or `TRIBETransformerBaseline` and evaluate on strict LOGO-OOD split."""
    torch.manual_seed(cfg.training.seed)
    np.random.seed(cfg.training.seed)

    if device_str == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device_str)

    amp_dtype = torch.bfloat16 if (cfg.training.amp and device.type == "cuda" and torch.cuda.is_bf16_supported()) else None

    manifest_path = Path(cache_dir) / "manifest.json"
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    train_recs, val_recs = split_manifest(manifest["recordings"], split_name=split_name)
    if not train_recs or not val_recs:
        raise RuntimeError(f"Empty split {split_name!r}: train={len(train_recs)}, val={len(val_recs)}")

    preload_workers = 8 if len(train_recs) >= 50 else 0
    train_ds = BrainChunkDataset(
        cache_dir=cache_dir,
        recordings=train_recs,
        subjects=cfg.data.subjects,
        sub_steps_per_tr=cfg.data.sub_steps_per_tr,
        chunk_trs=cfg.data.chunk_trs,
        excluded_start_trs=cfg.data.excluded_start_trs,
        per_run_zscore=cfg.features.per_run_zscore,
        random_crop=True,
        ctx_past_trs=cfg.data.ctx_past_trs,
        ctx_future_trs=cfg.data.ctx_future_trs,
        preload_workers=preload_workers,
    )
    train_game_stats = train_ds.game_stats
    if train_game_stats is None and cfg.features.per_run_zscore:
        train_game_stats = resolve_eval_game_stats(cache_dir, train_recs, base_stats=None, show_progress=False)
        train_ds.game_stats = train_game_stats
    val_game_stats = (
        resolve_eval_game_stats(cache_dir, val_recs, base_stats=train_game_stats, show_progress=(len(val_recs) >= 50))
        if cfg.features.per_run_zscore
        else None
    )
    bs = int(batch_size_override or cfg.training.batch_size)
    epochs = int(epochs_override or cfg.training.epochs)
    train_loader = DataLoader(
        train_ds,
        batch_size=bs,
        shuffle=True,
        drop_last=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    model = build_model_from_config(cfg).to(device)
    budget = model.param_budget_report()
    opt = build_optimizer(
        model,
        lr=cfg.training.lr,
        weight_decay=cfg.training.weight_decay,
        use_muon=cfg.training.use_muon,
        muon_scale=cfg.training.muon_scale,
    )
    ema = ModelEMA(model, decay=cfg.training.ema_decay)

    parcel_tsv = Path(cfg.data.data_dir) / "atlases" / "tpl-MNI152NLin2009cAsym_atlas-cneuromod2026_desc-1134Parcels.tsv"
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    print(
        f"[{cfg.model_type}] device={device} | params={budget['total_trainable']:,} / {cfg.param_cap:,} | "
        f"split={split_name} (train_recs={len(train_recs)}, val_recs={len(val_recs)}, chunks={len(train_ds)})",
        flush=True,
    )

    total_steps = max(1, epochs * len(train_loader))
    morph_stop_step = int(total_steps * float(cfg.training.morphogenesis_stop_frac))
    morph_every = int(cfg.training.morphogenesis_every_steps)
    global_step = 0
    best_r = -1e9
    history: List[Dict[str, Any]] = []
    val_ram_cache: Dict[str, Dict[str, np.ndarray]] = {}

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        ep_loss = ep_r = ep_eff = 0.0
        n_batches = 0
        morph_events: List[Dict[str, Any]] = []
        k_cur = model.cell_bank.num_alive if hasattr(model, "cell_bank") else 0

        pbar = tqdm(
            train_loader,
            total=len(train_loader),
            desc=f"ep {epoch:02d}/{epochs:02d} [K={k_cur:2d}]",
            unit="batch",
            dynamic_ncols=True,
            mininterval=0.25,
            leave=False,
        )
        for batch in pbar:
            lr_now = _lr_schedule(
                global_step, total_steps, cfg.training.lr, cfg.training.warmup_ratio, cfg.training.min_lr_ratio
            )
            opt.set_lr(lr_now)
            opt.zero_grad(set_to_none=True)

            streams = {mod: batch[mod].to(device, non_blocking=True) for mod in MODALITY_ORDER}
            fmri_tgt = batch["fmri"].to(device, non_blocking=True)
            valid_mask = batch["valid_mask"].to(device, non_blocking=True)
            sub_idx = batch["subject_idx"].to(device, non_blocking=True)

            if amp_dtype is not None:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    out = model(streams, sub_idx, return_aux=True)
                    loss, stats = compute_total_loss(
                        out,
                        fmri_tgt,
                        valid_mask,
                        streams,
                        subject_idx=sub_idx,
                        w_pearson=cfg.training.loss_pearson_weight,
                        w_mse=cfg.training.loss_mse_weight,
                        w_fc=cfg.training.loss_fc_weight,
                        w_eff=cfg.training.loss_efference_weight,
                    )
            else:
                out = model(streams, sub_idx, return_aux=True)
                loss, stats = compute_total_loss(
                    out,
                    fmri_tgt,
                    valid_mask,
                    streams,
                    subject_idx=sub_idx,
                    w_pearson=cfg.training.loss_pearson_weight,
                    w_mse=cfg.training.loss_mse_weight,
                    w_fc=cfg.training.loss_fc_weight,
                    w_eff=cfg.training.loss_efference_weight,
                )

            loss.backward()
            if hasattr(model, "cell_bank"):
                model.cell_bank.record_stress()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip)
            opt.step()
            ema.update(model)

            ep_loss += stats["loss"]
            ep_r += stats["pearson_r"]
            ep_eff += stats["eff_loss"]
            n_batches += 1
            global_step += 1

            # Step-level SOMA-LMG v16 Conflict-Gated Pareto Mitosis (`K = 1 -> K* <= 32`)
            if (
                cfg.training.morphogenesis_enabled
                and hasattr(model, "cell_bank")
                and morph_every > 0
                and global_step <= morph_stop_step
                and (global_step % morph_every == 0)
            ):
                ev = model.cell_bank.pareto_mitosis(
                    max_splits=cfg.training.morphogenesis_max_splits_per_event,
                    eps_noise=1e-3,
                    min_age=cfg.training.morphogenesis_min_age,
                    conflict_thresh=cfg.training.morphogenesis_conflict_thresh,
                )
                if ev:
                    morph_events.extend(ev)
                    reset_cell_moments(opt, model, [int(e["child"]) for e in ev])
                    ema.sync_prefix(model, "cell_bank.")
                    k_cur = model.cell_bank.num_alive
                    pbar.set_description(f"ep {epoch:02d}/{epochs:02d} [K={k_cur:2d}]")
                    for e in ev:
                        role = "SLOW" if e.get("is_slow") else "FAST"
                        tqdm.write(
                            f"  >>> [MORPHOGENESIS @ step {global_step}] Pareto Mitosis "
                            f"C{int(e['parent'])} -> (C{int(e['parent'])}, C{int(e['child'])}) [{role} α={e['alpha']:.2f}] | "
                            f"conflict={e.get('conflict', 0.0):.2f} | K={int(e['num_alive'])} (slow={int(e.get('num_slow', 0))})"
                        )

            pbar.set_postfix(
                loss=f"{ep_loss / n_batches:.3f}",
                r=f"{ep_r / n_batches:.3f}",
                lr=f"{lr_now:.1e}",
                refresh=False,
            )
        pbar.close()

        # Legacy epoch-level fallback if `morphogenesis_every_steps <= 0`
        if (
            cfg.training.morphogenesis_enabled
            and hasattr(model, "cell_bank")
            and morph_every <= 0
            and epoch >= cfg.training.morphogenesis_start_epoch
            and ((epoch - cfg.training.morphogenesis_start_epoch) % max(1, cfg.training.morphogenesis_every_epochs) == 0)
        ):
            ev = model.cell_bank.pareto_mitosis(
                max_splits=cfg.training.morphogenesis_max_splits_per_event,
                eps_noise=1e-3,
                min_age=cfg.training.morphogenesis_min_age,
                conflict_thresh=cfg.training.morphogenesis_conflict_thresh,
            )
            if ev:
                morph_events.extend(ev)
                reset_cell_moments(opt, model, [int(e["child"]) for e in ev])
                ema.sync_prefix(model, "cell_bank.")

        # Evaluate EMA shadow on strict OOD validation split
        ema.apply_to(model)
        val_res = evaluate_model_on_manifest(
            model,
            cache_dir=cache_dir,
            recordings=val_recs,
            subjects=cfg.data.subjects,
            sub_steps_per_tr=cfg.data.sub_steps_per_tr,
            chunk_trs=cfg.data.chunk_trs,
            excluded_start_trs=cfg.data.excluded_start_trs,
            per_run_zscore=cfg.features.per_run_zscore,
            device=device,
            amp_dtype=amp_dtype,
            parcel_tsv=parcel_tsv if parcel_tsv.is_file() else None,
            ram_cache=val_ram_cache,
            game_stats=val_game_stats,
            show_progress=True,
            progress_desc=f"val {epoch:02d}/{epochs:02d}",
        )
        is_best = val_res["overall_r"] > best_r
        if is_best:
            best_r = float(val_res["overall_r"])
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config_model_type": cfg.model_type,
                    "epoch": epoch,
                    "val_overall_r": best_r,
                    "val_per_subject_r": val_res["per_subject_r"],
                    "val_region_r": val_res["region_r"],
                    "val_parcel_r": val_res["parcel_r"],
                    "param_budget": budget,
                    "game_stats": train_game_stats,
                },
                out_root / "best.pt",
            )
        ema.restore(model)

        k_alive = model.cell_bank.num_alive if hasattr(model, "cell_bank") else 0
        row = {
            "epoch": epoch,
            "train_loss": ep_loss / max(n_batches, 1),
            "train_r": ep_r / max(n_batches, 1),
            "train_eff": ep_eff / max(n_batches, 1),
            "val_ood_r": float(val_res["overall_r"]),
            "val_per_subject_r": val_res["per_subject_r"],
            "val_region_r": val_res["region_r"],
            "num_cells": k_alive,
            "splits": morph_events,
            "sec": round(time.time() - t0, 2),
        }
        history.append(row)
        print(
            f"  ep {epoch:02d}/{epochs:02d} [K={k_alive:2d}] | train_loss={row['train_loss']:.4f} "
            f"train_r={row['train_r']:.4f} | val_OOD_r={row['val_ood_r']:.4f} "
            f"(best={best_r:.4f}) | {row['sec']:.1f}s",
            flush=True,
        )
        if is_best and val_res["per_subject_r"]:
            sub_str = " ".join(f"{k}:{v:.3f}" for k, v in sorted(val_res["per_subject_r"].items()))
            reg_str = " ".join(f"{k}:{v:.3f}" for k, v in sorted(val_res["region_r"].items()))
            print(f"    [BEST] subs=[{sub_str}] | regions=[{reg_str}]", flush=True)

    summary = {
        "model_type": cfg.model_type,
        "split": split_name,
        "param_budget": budget,
        "best_val_ood_r": best_r,
        "final_epoch": history[-1],
        "history": history,
    }
    with open(out_root / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_ridge_experiment(
    cfg: ExperimentConfig,
    cache_dir: str | Path,
    out_dir: str | Path,
    split_name: str = "logo_shinobi",
) -> Dict[str, Any]:
    """Train & evaluate `PerParcelBandedRidge` per subject on the exact same cached manifest & OOD split."""
    manifest_path = Path(cache_dir) / "manifest.json"
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    train_recs, val_recs = split_manifest(manifest["recordings"], split_name=split_name)

    r_sub = cfg.data.sub_steps_per_tr
    excl = cfg.data.excluded_start_trs
    d_hrf = cfg.ridge.hrf_delay_trs
    w_tr = cfg.ridge.stimulus_window_trs

    def _rec_to_tr_features(arrs: Dict[str, np.ndarray], vis_proj: np.ndarray, aud_proj: np.ndarray) -> np.ndarray:
        n_trs = arrs["motor"].shape[0] // r_sub
        # Pool sub-ticks into TR-level features & compress high-dim vis/aud cleanly
        vis_tr = arrs["vis"].reshape(n_trs, r_sub, -1).mean(axis=1) @ vis_proj
        aud_tr = arrs["aud"].reshape(n_trs, r_sub, -1).mean(axis=1) @ aud_proj
        mot_tr = arrs["motor"].reshape(n_trs, r_sub, -1).mean(axis=1)
        ll_tr = arrs["lowlevel"].reshape(n_trs, r_sub, -1).mean(axis=1)
        # Keep action/event compactly summarized (first <=32 dims) to avoid Ridge dim explosion
        act_tr = arrs["action_sem"].reshape(n_trs, r_sub, -1).mean(axis=1)[:, : min(32, arrs["action_sem"].shape[-1])]
        evt_tr = arrs["event_sem"].reshape(n_trs, r_sub, -1).mean(axis=1)[:, : min(32, arrs["event_sem"].shape[-1])]
        return np.concatenate([vis_tr, aud_tr, mot_tr, ll_tr, act_tr, evt_tr], axis=1).astype(np.float32)

    rng = np.random.default_rng(42)
    vis_proj = (rng.standard_normal((cfg.features.vis_dim, cfg.ridge.vis_pca_dim)) / np.sqrt(cfg.features.vis_dim)).astype(np.float32)
    aud_proj = (rng.standard_normal((cfg.features.aud_dim, cfg.ridge.aud_pca_dim)) / np.sqrt(cfg.features.aud_dim)).astype(np.float32)

    preds_by_sub: Dict[str, Dict[str, np.ndarray]] = {}
    targets_by_sub: Dict[str, Dict[str, np.ndarray]] = {}

    for sub in cfg.data.subjects:
        sub_tr = [r for r in train_recs if r["subject"] == sub]
        sub_va = [r for r in val_recs if r["subject"] == sub]
        if not sub_tr or not sub_va:
            continue
        x_tr_list, y_tr_list = [], []
        for rec in sub_tr:
            arrs = load_recording_arrays(cache_dir, rec, per_run_zscore=cfg.features.per_run_zscore)
            x_tr = _rec_to_tr_features(arrs, vis_proj, aud_proj)
            x_lag = build_lagged_design_matrix(x_tr, hrf_delay_trs=d_hrf, stimulus_window_trs=w_tr, excluded_start_trs=excl)
            y_val = arrs["fmri"][excl:]
            n_min = min(len(x_lag), len(y_val))
            if n_min > 0:
                x_tr_list.append(x_lag[:n_min])
                y_tr_list.append(y_val[:n_min])
        x_all = np.concatenate(x_tr_list, axis=0)
        y_all = np.concatenate(y_tr_list, axis=0)

        ridge = PerParcelBandedRidge(
            alphas=cfg.ridge.alphas,
            n_folds=cfg.ridge.n_folds,
            per_parcel_alpha=cfg.ridge.per_parcel_alpha,
        ).fit(x_all, y_all)

        for rec in sub_va:
            arrs = load_recording_arrays(cache_dir, rec, per_run_zscore=cfg.features.per_run_zscore)
            x_tr = _rec_to_tr_features(arrs, vis_proj, aud_proj)
            x_full = build_lagged_design_matrix_full(x_tr, hrf_delay_trs=d_hrf, stimulus_window_trs=w_tr)
            preds_by_sub.setdefault(sub, {})[rec["recording_id"]] = ridge.predict(x_full)
            targets_by_sub.setdefault(sub, {})[rec["recording_id"]] = arrs["fmri"]

    parcel_tsv = Path(cfg.data.data_dir) / "atlases" / "tpl-MNI152NLin2009cAsym_atlas-cneuromod2026_desc-1134Parcels.tsv"
    res = evaluate_predictions_exact(
        preds_by_sub, targets_by_sub, excluded_start_trs=excl, parcel_tsv=parcel_tsv if parcel_tsv.is_file() else None
    )
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    summary = {
        "model_type": "ridge_baseline",
        "split": split_name,
        "val_ood_r": float(res["overall_r"]),
        "per_subject_r": res["per_subject_r"],
        "region_r": res["region_r"],
    }
    with open(out_root / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[ridge_baseline] split={split_name} | val_OOD_r={summary['val_ood_r']:.4f}", flush=True)
    return summary
