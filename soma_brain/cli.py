"""Command-line interface for SOMA-Brain v16 (Algonauts Project 2027 Challenge)."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Dict

import torch

from .config import ALL_SUBJECTS, load_config
from .data.dataset import (
    generate_synthetic_algonauts_cache,
    load_recording_arrays,
    resolve_eval_game_stats,
)
from .encoders.extract_features import run_feature_extraction
from .training.evaluate import (
    ensemble_predictions_by_parcel,
    pack_codabench_submission,
    predict_recording_continuous,
)
from .training.trainer import build_model_from_config, run_ridge_experiment, train_neural_model


def cmd_inspect(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    model = build_model_from_config(cfg)
    report = model.param_budget_report()
    total = report["total_trainable"]
    print(f"\n=== SOMA-Brain Parameter Budget Audit ({cfg.model_type}) ===")
    for k, v in report.items():
        if k != "total_trainable":
            print(f"  {k:26s}: {v:>10,d}")
    print(f"  {'-' * 39}")
    status = "PASS" if total <= cfg.param_cap else "FAIL"
    print(f"  {'TOTAL TRAINABLE':26s}: {total:>10,d} / {cfg.param_cap:,d}  [{status}]")
    if hasattr(model, "cell_bank"):
        print(
            f"  Living Cells: K_init={model.cell_bank.n_cells_init} -> K_max={model.cell_bank.n_cells_max} "
            f"(fixed pool: 0 extra params on Mitosis!)"
        )


def cmd_extract(args: argparse.Namespace) -> None:
    manifest_path = run_feature_extraction(
        data_dir=args.data_dir,
        cache_dir=args.cache_dir,
        games=args.games,
        subjects=args.subjects,
        video_backbone=args.video_backbone,
        audio_backbone=args.audio_backbone,
        video_model_id=args.video_model_id,
        audio_model_id=args.audio_model_id,
        text_backend=args.text_backend,
        vis_dim=args.vis_dim,
        aud_dim=args.aud_dim,
        sub_steps_per_tr=args.sub_steps_per_tr,
        vis_stride_ticks=args.vis_stride_ticks,
        device=args.device,
        extract_batch_size=args.extract_batch_size,
        num_cpu_workers=args.num_cpu_workers,
        max_recordings_per_game=args.max_recordings,
    )
    print(f"[extract] Done! Saved feature manifest -> {manifest_path}")


def cmd_train(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg.training.seed = int(args.seed)
    train_neural_model(
        cfg=cfg,
        cache_dir=args.cache_dir or cfg.data.cache_dir,
        out_dir=args.out_dir,
        split_name=args.split,
        device_str=args.device,
        epochs_override=args.epochs,
        batch_size_override=args.batch_size,
    )


def cmd_train_ridge(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    run_ridge_experiment(
        cfg=cfg,
        cache_dir=args.cache_dir or cfg.data.cache_dir,
        out_dir=args.out_dir,
        split_name=args.split,
    )


def cmd_pack_submission(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    model = build_model_from_config(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    with open(Path(args.cache_dir) / "manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)
    test_recs = [r for r in manifest["recordings"] if r["game"] == args.test_game]
    if not test_recs:
        raise RuntimeError(f"No cached recordings found for test_game={args.test_game!r} in {args.cache_dir}")

    sub_to_idx = {s: i for i, s in enumerate(cfg.data.subjects)}
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else None
    test_game_stats = (
        resolve_eval_game_stats(
            args.cache_dir, test_recs, base_stats=ckpt.get("game_stats"), show_progress=True
        )
        if cfg.features.per_run_zscore
        else None
    )
    preds_by_sub: Dict[str, Dict[str, object]] = {}
    from tqdm import tqdm

    for rec in tqdm(test_recs, desc=f"predict[{args.test_game}]", unit="rec", dynamic_ncols=True):
        arrs = load_recording_arrays(
            args.cache_dir, rec, per_run_zscore=cfg.features.per_run_zscore, game_stats=test_game_stats
        )
        pred = predict_recording_continuous(
            model,
            arrs,
            subject_idx=sub_to_idx[rec["subject"]],
            sub_steps_per_tr=cfg.data.sub_steps_per_tr,
            chunk_trs=cfg.data.chunk_trs,
            device=device,
            amp_dtype=amp_dtype,
        )
        preds_by_sub.setdefault(rec["subject"], {})[rec["recording_id"]] = pred

    zip_path = pack_codabench_submission(
        preds_by_sub=preds_by_sub,  # type: ignore[arg-type]
        template_tsv_path=args.template_tsv,
        out_dir=args.out_dir,
        n_parcels=cfg.data.n_parcels,
        tag=args.tag,
    )
    print(f"[pack-submission] Validated & saved Codabench archive -> {zip_path}")


def cmd_ensemble_submit(args: argparse.Namespace) -> None:
    """Predict test recordings across multiple seeds/backbones and pack per-parcel weighted Codabench .zip."""
    n_m = len(args.checkpoints)
    configs = args.configs if len(args.configs) == n_m else [args.configs[0]] * n_m
    caches = args.cache_dirs if len(args.cache_dirs) == n_m else [args.cache_dirs[0]] * n_m

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)
    )
    preds_list = []
    parcel_r_list = []
    n_parcels = 1134

    for cfg_p, ckpt_p, cache_p in zip(configs, args.checkpoints, caches):
        cfg = load_config(cfg_p)
        n_parcels = cfg.data.n_parcels
        model = build_model_from_config(cfg).to(device)
        ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        parcel_r_list.append(ckpt.get("val_parcel_r", None))

        with open(Path(cache_p) / "manifest.json", "r", encoding="utf-8") as f:
            manifest = json.load(f)
        test_recs = [r for r in manifest["recordings"] if r["game"] == args.test_game]
        sub_to_idx = {s: i for i, s in enumerate(cfg.data.subjects)}
        amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else None
        test_game_stats = (
            resolve_eval_game_stats(
                cache_p, test_recs, base_stats=ckpt.get("game_stats"), show_progress=True
            )
            if cfg.features.per_run_zscore
            else None
        )
        preds_m: Dict[str, Dict[str, object]] = {}
        from tqdm import tqdm

        for rec in tqdm(test_recs, desc=f"ensemble[{Path(ckpt_p).parent.name}]", unit="rec", dynamic_ncols=True):
            arrs = load_recording_arrays(
                cache_p, rec, per_run_zscore=cfg.features.per_run_zscore, game_stats=test_game_stats
            )
            pred = predict_recording_continuous(
                model,
                arrs,
                subject_idx=sub_to_idx[rec["subject"]],
                sub_steps_per_tr=cfg.data.sub_steps_per_tr,
                chunk_trs=cfg.data.chunk_trs,
                device=device,
                amp_dtype=amp_dtype,
            )
            preds_m.setdefault(rec["subject"], {})[rec["recording_id"]] = pred
        preds_list.append(preds_m)

    merged = ensemble_predictions_by_parcel(
        preds_list,  # type: ignore[arg-type]
        parcel_r_list=(None if args.uniform else parcel_r_list),
        temperature=args.temperature,
    )
    zip_path = pack_codabench_submission(
        preds_by_sub=merged,
        template_tsv_path=args.template_tsv,
        out_dir=args.out_dir,
        n_parcels=n_parcels,
        tag=args.tag,
    )
    print(f"[ensemble-submit] Merged {n_m} checkpoints (per-parcel weighted={not args.uniform}) -> {zip_path}")


def cmd_smoke_bench(args: argparse.Namespace) -> None:
    """Run an end-to-end synthetic LOGO-OOD benchmark comparing SOMA-Brain 5M vs Transformer 5M vs Ridge."""
    root = Path(__file__).resolve().parent.parent
    soma_cfg = load_config(root / "configs" / "soma_brain_5m.yaml")
    tx_cfg = load_config(root / "configs" / "baseline_transformer_5m.yaml")
    ridge_cfg = load_config(root / "configs" / "baseline_ridge.yaml")

    # Compact dims for fast local CPU smoke run while keeping identical model equations
    with tempfile.TemporaryDirectory(prefix="soma_brain_smoke_") as tmp:
        tmp_path = Path(tmp)
        cache_dir = tmp_path / "synth_cache"
        print("[smoke-bench] Generating realistic multi-timescale synthetic CNeuroMod cache (with OOD Shinobi shift)...")
        generate_synthetic_algonauts_cache(
            cache_dir=cache_dir,
            feat_cfg=soma_cfg.features,
            n_parcels=soma_cfg.data.n_parcels,
            sub_steps_per_tr=soma_cfg.data.sub_steps_per_tr,
        )
        r_res = run_ridge_experiment(ridge_cfg, cache_dir=cache_dir, out_dir=tmp_path / "ridge", split_name="logo_shinobi")
        s_res = train_neural_model(
            soma_cfg,
            cache_dir=cache_dir,
            out_dir=tmp_path / "soma",
            split_name="logo_shinobi",
            device_str=args.device,
            epochs_override=args.epochs,
            batch_size_override=8,
        )
        t_res = train_neural_model(
            tx_cfg,
            cache_dir=cache_dir,
            out_dir=tmp_path / "tx",
            split_name="logo_shinobi",
            device_str=args.device,
            epochs_override=args.epochs,
            batch_size_override=8,
        )
        print("\n=== Synthetic LOGO-OOD Head-to-Head Summary (OOD Game = Shinobi) ===")
        print(f"  PerParcelBandedRidge          : OOD r = {r_res['val_ood_r']:.4f}")
        print(f"  TRIBETransformer ({t_res['param_budget']['total_trainable']:,d}p) : OOD r = {t_res['best_val_ood_r']:.4f}")
        print(f"  SOMA-Brain v16   ({s_res['param_budget']['total_trainable']:,d}p) : OOD r = {s_res['best_val_ood_r']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="SOMA-Brain v16 (<=5M) — Algonauts Project 2027 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ins = sub.add_parser("inspect", help="Audit exact trainable parameter budget (<=5M)")
    p_ins.add_argument("--config", type=str, default="configs/soma_brain_5m.yaml")
    p_ins.set_defaults(func=cmd_inspect)

    p_ext = sub.add_parser("extract", help="Extract offline frozen multimodal features aligned to 3 ticks/TR")
    p_ext.add_argument("--data-dir", type=str, default="/Users/tinvo0908/Desktop/algonauts_2027.competitors")
    p_ext.add_argument("--cache-dir", type=str, default="cache/features")
    p_ext.add_argument("--games", nargs="+", default=["mario", "mario3", "shinobi", "mariostars"])
    p_ext.add_argument("--subjects", nargs="+", default=list(ALL_SUBJECTS))
    p_ext.add_argument(
        "--video-backbone", type=str, default="vjepa2", choices=["vjepa2", "dinov3", "dinov2", "slow_r50", "pixel_stats"]
    )
    p_ext.add_argument(
        "--audio-backbone", type=str, default="wav2vec2_bert", choices=["wav2vec2_bert", "ast", "clap", "mfcc_mel"]
    )
    p_ext.add_argument("--video-model-id", type=str, default=None, help="Optional HF model ID override (e.g. dinov3-vith16plus)")
    p_ext.add_argument("--audio-model-id", type=str, default=None, help="Optional HF audio model ID override")
    p_ext.add_argument("--text-backend", type=str, default="minilm", choices=["minilm", "hash"])
    p_ext.add_argument("--vis-dim", type=int, default=1024)
    p_ext.add_argument("--aud-dim", type=int, default=1024)
    p_ext.add_argument("--sub-steps-per-tr", type=int, default=3)
    p_ext.add_argument("--vis-stride-ticks", type=int, default=3, help="3 = 1 V-JEPA-2 tubelet/TR (3x faster, 4.5x above BOLD Nyquist!)")
    p_ext.add_argument("--device", type=str, default="cuda")
    p_ext.add_argument("--extract-batch-size", type=int, default=32)
    p_ext.add_argument("--num-cpu-workers", type=int, default=4)
    p_ext.add_argument("--max-recordings", type=int, default=0)
    p_ext.set_defaults(func=cmd_extract)

    p_tr = sub.add_parser("train", help="Train SOMA-Brain v16 or matched Transformer baseline")
    p_tr.add_argument("--config", type=str, default="configs/soma_brain_5m.yaml")
    p_tr.add_argument("--cache-dir", type=str, default=None)
    p_tr.add_argument("--out-dir", type=str, default="runs/soma_brain_logo_shinobi")
    p_tr.add_argument("--split", type=str, default="logo_shinobi", choices=["logo_shinobi", "logo_mario3", "logo_mario", "full_dev"])
    p_tr.add_argument("--device", type=str, default="auto")
    p_tr.add_argument("--epochs", type=int, default=None)
    p_tr.add_argument("--batch-size", type=int, default=None)
    p_tr.add_argument("--seed", type=int, default=None)
    p_tr.set_defaults(func=cmd_train)

    p_rg = sub.add_parser("train-ridge", help="Train Per-Parcel Banded Ridge baseline on identical cached features")
    p_rg.add_argument("--config", type=str, default="configs/baseline_ridge.yaml")
    p_rg.add_argument("--cache-dir", type=str, default=None)
    p_rg.add_argument("--out-dir", type=str, default="runs/ridge_logo_shinobi")
    p_rg.add_argument("--split", type=str, default="logo_shinobi", choices=["logo_shinobi", "logo_mario3", "logo_mario", "full_dev"])
    p_rg.set_defaults(func=cmd_train_ridge)

    p_pk = sub.add_parser("pack-submission", help="Generate & validate Codabench submission .zip")
    p_pk.add_argument("--config", type=str, default="configs/soma_brain_5m.yaml")
    p_pk.add_argument("--checkpoint", type=str, required=True)
    p_pk.add_argument("--cache-dir", type=str, required=True)
    p_pk.add_argument("--template-tsv", type=str, default="/Users/tinvo0908/Desktop/algonauts_2027.competitors/mariostars/fmri/submission_template.tsv")
    p_pk.add_argument("--test-game", type=str, default="mariostars")
    p_pk.add_argument("--out-dir", type=str, default="submissions")
    p_pk.add_argument("--tag", type=str, default="soma_brain_5m")
    p_pk.add_argument("--device", type=str, default="auto")
    p_pk.set_defaults(func=cmd_pack_submission)

    p_en = sub.add_parser("ensemble-submit", help="Per-parcel weighted ensemble across multiple checkpoints/backbones")
    p_en.add_argument("--configs", nargs="+", default=["configs/soma_brain_5m.yaml"])
    p_en.add_argument("--checkpoints", nargs="+", required=True)
    p_en.add_argument("--cache-dirs", nargs="+", required=True)
    p_en.add_argument("--template-tsv", type=str, default="/Users/tinvo0908/Desktop/algonauts_2027.competitors/mariostars/fmri/submission_template.tsv")
    p_en.add_argument("--test-game", type=str, default="mariostars")
    p_en.add_argument("--out-dir", type=str, default="submissions")
    p_en.add_argument("--tag", type=str, default="soma_brain_ensemble")
    p_en.add_argument("--temperature", type=float, default=15.0)
    p_en.add_argument("--uniform", action="store_true")
    p_en.add_argument("--device", type=str, default="auto")
    p_en.set_defaults(func=cmd_ensemble_submit)

    p_sm = sub.add_parser("smoke-bench", help="Run synthetic LOGO-OOD smoke benchmark (Ridge vs Transformer vs SOMA)")
    p_sm.add_argument("--device", type=str, default="cpu")
    p_sm.add_argument("--epochs", type=int, default=3)
    p_sm.set_defaults(func=cmd_smoke_bench)

    args = parser.parse_args()
    args.func(args)
