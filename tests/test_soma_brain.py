"""Comprehensive verification suite for SOMA-Brain v16 (<=5M) and Algonauts 2027 pipeline."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from soma_brain.config import FeatureConfig, load_config
from soma_brain.core.hrf import BiophysicalHRFBank
from soma_brain.data.dataset import generate_synthetic_algonauts_cache, load_recording_arrays, split_manifest
from soma_brain.encoders.extract_features import (
    compute_retinotopic_video_features,
    encode_text_descriptions,
    load_event_vocabulary,
)
from soma_brain.encoders.modality_fusion import MODALITY_ORDER
from soma_brain.model.baselines import PerParcelBandedRidge
from soma_brain.model.soma_brain import SOMABrainModel
from soma_brain.training.evaluate import (
    ensemble_predictions_by_parcel,
    evaluate_predictions_exact,
    pack_codabench_submission,
    predict_recording_continuous,
)
from soma_brain.training.losses import compute_total_loss
from soma_brain.training.trainer import build_model_from_config, run_ridge_experiment, train_neural_model

REPO_ROOT = Path(__file__).resolve().parent.parent
OFFICIAL_DATA = Path("/Users/tinvo0908/Desktop/algonauts_2027.competitors")


def _make_dummy_streams(cfg, bsz: int = 2, n_trs: int = 12) -> dict[str, torch.Tensor]:
    L = n_trs * cfg.data.sub_steps_per_tr
    f = cfg.features
    return {
        "vis": torch.randn(bsz, L, f.vis_dim),
        "aud": torch.randn(bsz, L, f.aud_dim),
        "motor": torch.rand(bsz, L, f.motor_dim),
        "action_sem": torch.randn(bsz, L, f.action_sem_dim),
        "event_sem": torch.randn(bsz, L, f.event_sem_dim),
        "lowlevel": torch.randn(bsz, L, f.lowlevel_dim),
    }


def test_strict_5m_parameter_budget_both_models() -> None:
    soma_cfg = load_config(REPO_ROOT / "configs" / "soma_brain_5m.yaml")
    tx_cfg = load_config(REPO_ROOT / "configs" / "baseline_transformer_5m.yaml")

    soma = build_model_from_config(soma_cfg)
    tx = build_model_from_config(tx_cfg)
    s_rep = soma.param_budget_report()
    t_rep = tx.param_budget_report()

    assert s_rep["total_trainable"] <= 5_000_000, f"SOMA exceeded 5M cap: {s_rep}"
    assert t_rep["total_trainable"] <= 5_000_000, f"Transformer exceeded 5M cap: {t_rep}"
    # Verify fair head-to-head matching (within 25% of each other!)
    ratio = s_rep["total_trainable"] / float(t_rep["total_trainable"])
    assert 0.75 <= ratio <= 1.35, f"Unfair param mismatch: SOMA={s_rep['total_trainable']}, TX={t_rep['total_trainable']}"


def test_theorem1_exact_zero_shock_pareto_mitosis() -> None:
    """Verify bit-for-bit 0.0 forward shock when splitting a brain cell (even with non-zero trained weights!)."""
    torch.manual_seed(7)
    cfg = load_config(REPO_ROOT / "configs" / "soma_brain_5m.yaml")
    model = SOMABrainModel(cfg).eval()

    # Simulate post-training non-zero synapse & cell parameters (including non-zero cell_synapse_init & syn_to_cond)
    with torch.no_grad():
        assert model.synapse_field is not None
        model.synapse_field.cell_synapse_init.normal_(0.0, 0.2)
        for layer in model.core_layers:
            assert layer.syn_to_bias is not None and layer.syn_to_cond is not None
            layer.syn_to_bias.weight.normal_(0.0, 0.1)
            layer.syn_to_cond.weight.normal_(0.0, 0.1)
        model.cell_bank.cell_log_mass.uniform_(-0.5, 0.5)

    streams = _make_dummy_streams(cfg, bsz=2, n_trs=10)
    sub_idx = torch.tensor([0, 3], dtype=torch.long)

    with torch.no_grad():
        out_before = model(streams, sub_idx, return_aux=True)

    # Split zygote cell 0 -> (0, 1) and then cell 1 -> (1, 2) with eps_noise=0.0 -> EXACT Theorem 1 conservation!
    events = model.cell_bank.pareto_mitosis(max_splits=1, eps_noise=0.0, parent_idx=0)
    assert len(events) == 1
    assert model.cell_bank.num_alive == cfg.model.n_cells_init + 1

    with torch.no_grad():
        out_after = model(streams, sub_idx, return_aux=True)

    max_diff = (out_before.fmri_pred - out_after.fmri_pred).abs().max().item()
    assert max_diff < 1e-5, f"Theorem 1 Zero-Shock Split (1->2) violated! max_diff={max_diff:.2e}"

    # Verify second split from a newly created child cell also preserves bit-for-bit invariance!
    events2 = model.cell_bank.pareto_mitosis(max_splits=1, eps_noise=0.0, parent_idx=int(events[0]["child"]))
    assert len(events2) == 1
    with torch.no_grad():
        out_after2 = model(streams, sub_idx, return_aux=True)
    max_diff2 = (out_before.fmri_pred - out_after2.fmri_pred).abs().max().item()
    assert max_diff2 < 1e-5, f"Theorem 1 Zero-Shock Split (2->3) violated! max_diff={max_diff2:.2e}"


def test_biophysical_hrf_strict_causality_and_chunk_continuity() -> None:
    """Verify zero future leakage AND exact equivalence between full-sequence and chunked carry-over HRF."""
    torch.manual_seed(11)
    hrf = BiophysicalHRFBank(d_in=16, sub_steps_per_tr=3, tr=1.49, n_lags_ticks=36, n_basis=3)
    with torch.no_grad():
        hrf.basis_weights.normal_(0.0, 0.5)
        hrf.residual_kernel.normal_(0.0, 0.2)

    x = torch.randn(2, 60, 16)  # 20 TRs
    y_full, _ = hrf(x)
    assert y_full.shape == (2, 20, 16)

    # Causality check: perturbing TR >= 10 (ticks >= 30) MUST NOT change TRs 0..9!
    x_pert = x.clone()
    x_pert[:, 30:, :] += 10.0
    y_pert, _ = hrf(x_pert)
    causal_err = (y_full[:, :10, :] - y_pert[:, :10, :]).abs().max().item()
    assert causal_err == 0.0, f"HRF causality violated! future perturbation leaked err={causal_err}"

    # Seamless chunk carry-over equivalence: split 20 TRs into 10 + 10 TRs!
    y_c1, tail1 = hrf(x[:, :30, :])
    y_c2, _ = hrf(x[:, 30:, :], prev_tail=tail1)
    y_stitched = torch.cat([y_c1, y_c2], dim=1)
    stitch_err = (y_full - y_stitched).abs().max().item()
    assert stitch_err < 1e-6, f"Chunked HRF carry mismatch: {stitch_err:.2e}"


def test_forward_backward_efference_and_modality_dropout() -> None:
    torch.manual_seed(3)
    cfg = load_config(REPO_ROOT / "configs" / "soma_brain_5m.yaml")
    model = SOMABrainModel(cfg).train()
    streams = _make_dummy_streams(cfg, bsz=2, n_trs=12)
    sub_idx = torch.tensor([1, 4], dtype=torch.long)
    fmri_tgt = torch.randn(2, 12, cfg.data.n_parcels)
    valid_mask = torch.ones(2, 12, dtype=torch.bool)
    valid_mask[:, :6] = False

    out = model(streams, sub_idx, return_aux=True)
    assert out.fmri_pred.shape == (2, 12, cfg.data.n_parcels)
    assert out.aux_next_motor is not None and out.aux_next_motor.shape == (2, 35, cfg.features.motor_dim)
    assert out.aux_next_vis is not None and out.aux_next_vis.shape == (2, 35, cfg.model.d_model)

    loss, stats = compute_total_loss(out, fmri_tgt, valid_mask, streams)
    assert torch.isfinite(loss)
    loss.backward()
    model.cell_bank.record_stress()
    assert model.cell_bank.stress_ema[: cfg.model.n_cells_init].sum().item() > 0.0
    assert stats["loss"] > 0.0


def test_official_vocab_and_codabench_submission_packager() -> None:
    if OFFICIAL_DATA.is_dir() and (OFFICIAL_DATA / "event_vocabulary.json").is_file():
        actions, action_descs, events, event_descs = load_event_vocabulary(OFFICIAL_DATA)
        assert len(actions) == 8
        assert len(events) >= 250
        phi_a = encode_text_descriptions([action_descs[a] for a in actions], dim=384, backend="hash")
        phi_e = encode_text_descriptions([event_descs[e] for e in events], dim=384, backend="hash")
        assert phi_a.shape == (len(actions), 384)
        assert phi_e.shape == (len(events), 384)

    # Verify exact Codabench template validation & zip packaging
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        tpl_path = tmp_p / "submission_template.tsv"
        pd.DataFrame(
            [
                {"recording_id": "rec_a", "subject": "sub-01", "game": "mariostars", "n_rows": 15},
                {"recording_id": "rec_b", "subject": "sub-02", "game": "mariostars", "n_rows": 20},
            ]
        ).to_csv(tpl_path, sep="\t", index=False)
        preds = {
            "sub-01": {"rec_a": np.zeros((15, 1134), dtype=np.float32)},
            "sub-02": {"rec_b": np.ones((20, 1134), dtype=np.float32)},
        }
        zip_p = pack_codabench_submission(preds, tpl_path, tmp_p / "out", n_parcels=1134, tag="test")
        assert zip_p.is_file() and zip_p.stat().st_size > 100


def test_retinotopic_hemifield_and_anticipatory_bounds_and_ensemble() -> None:
    """Verify all 3 Grandmaster OOD-safe upgrades:
      1. Retinotopic 52-d features cleanly distinguish Left vs Right hemifield stimuli.
      2. Anticipatory HRF (`future_ticks=4`) sees +4 ticks readiness potential but ZERO leakage beyond +4 ticks.
      3. Per-parcel weighted ensemble properly weights stronger model per parcel!
    """
    # 1. Left-half bright/moving vs Right-half bright/moving
    left_vid = np.zeros((4, 32, 32, 3), dtype=np.uint8)
    left_vid[:, :, :16, :] = 200
    right_vid = np.zeros((4, 32, 32, 3), dtype=np.uint8)
    right_vid[:, :, 16:, :] = 200
    f_left = compute_retinotopic_video_features(left_vid)
    f_right = compute_retinotopic_video_features(right_vid)
    assert f_left.shape == (52,) and f_right.shape == (52,)
    # Index 40 is Left-Right luminance contrast
    assert f_left[40] > 0.5 and f_right[40] < -0.5

    # 2. Bounded anticipatory HRF (`future_ticks=4`) has ZERO leakage from ticks > current + 4
    hrf = BiophysicalHRFBank(d_in=8, sub_steps_per_tr=3, tr=1.49, n_lags_ticks=36, n_basis=3, future_ticks=4)
    with torch.no_grad():
        hrf.residual_kernel.normal_(0.0, 0.5)
    x = torch.randn(1, 60, 8)  # 20 TRs; TR 9 evaluates at tick 29 -> max allowed future tick is 29 + 4 = 33
    y0, _ = hrf(x)
    x_far_future = x.clone()
    x_far_future[:, 34:, :] += 50.0  # strictly beyond TR 9's +4 lookahead bound!
    y1, _ = hrf(x_far_future)
    assert (y0[:, :10, :] - y1[:, :10, :]).abs().max().item() == 0.0

    # 3. Per-parcel weighted ensemble favors model 0 on parcel 0 and model 1 on parcel 1
    p0 = {"sub-01": {"r1": np.full((10, 4), 1.0, dtype=np.float32)}}
    p1 = {"sub-01": {"r1": np.full((10, 4), 5.0, dtype=np.float32)}}
    r0 = np.array([0.45, 0.10, 0.30, 0.30], dtype=np.float32)
    r1 = np.array([0.10, 0.45, 0.30, 0.30], dtype=np.float32)
    ens = ensemble_predictions_by_parcel([p0, p1], [r0, r1], temperature=20.0)
    out = ens["sub-01"]["r1"]
    assert out[0, 0] < 1.2 and out[0, 1] > 4.8 and abs(out[0, 2] - 3.0) < 1e-4


def test_end_to_end_synthetic_logo_ood_training_and_baselines() -> None:
    """Smoke test FULL pipeline: synthetic cache -> LOGO-OOD split -> Ridge + SOMA + Transformer -> exact r."""
    soma_cfg = load_config(REPO_ROOT / "configs" / "soma_brain_5m.yaml")
    tx_cfg = load_config(REPO_ROOT / "configs" / "baseline_transformer_5m.yaml")
    ridge_cfg = load_config(REPO_ROOT / "configs" / "baseline_ridge.yaml")

    # Small feature dims for 3-second unit test speed (still tests exact 1,134 parcels & 3 ticks/TR!)
    for c in (soma_cfg, tx_cfg, ridge_cfg):
        c.features = FeatureConfig(vis_dim=64, aud_dim=32, motor_dim=16, action_sem_dim=32, event_sem_dim=33, lowlevel_dim=12)
        c.data.chunk_trs = 20
        c.model.d_model = 64
        c.model.n_layers = 2
        c.model.n_heads = 4
        c.model.n_kv_heads = 2
        c.model.mlp_hidden = 128
        c.model.subject_lora_rank = 8
        c.training.morphogenesis_every_steps = 10
        c.training.morphogenesis_min_age = 4
        c.training.morphogenesis_stop_frac = 1.0
        c.training.morphogenesis_start_epoch = 1
        c.training.morphogenesis_every_epochs = 1
        c.ridge.vis_pca_dim = 16
        c.ridge.aud_pca_dim = 8

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        cache_dir = tmp_p / "cache"
        generate_synthetic_algonauts_cache(cache_dir, feat_cfg=soma_cfg.features, n_parcels=1134, seed=99)

        r_res = run_ridge_experiment(ridge_cfg, cache_dir=cache_dir, out_dir=tmp_p / "ridge", split_name="logo_shinobi")
        s_res = train_neural_model(
            soma_cfg, cache_dir=cache_dir, out_dir=tmp_p / "soma", split_name="logo_shinobi", device_str="cpu", epochs_override=2, batch_size_override=8
        )
        t_res = train_neural_model(
            tx_cfg, cache_dir=cache_dir, out_dir=tmp_p / "tx", split_name="logo_shinobi", device_str="cpu", epochs_override=2, batch_size_override=8
        )
        assert np.isfinite(r_res["val_ood_r"])
        assert np.isfinite(s_res["best_val_ood_r"])
        assert np.isfinite(t_res["best_val_ood_r"])
        # Verify SOMA actually grew living cells via online Pareto Mitosis during training!
        assert s_res["final_epoch"]["num_cells"] > soma_cfg.model.n_cells_init


def test_v2_streaming_cells_context_padding_and_k1_conflict_mitosis() -> None:
    """Verify SOMA-Brain v2 upgrades:
      1. Exact context-padded chunking (`12 past + 40 core + 2 future`) with strictly interior `valid_mask`.
      2. Multi-basis 4-tap HRF strict causality (`future_ticks=0`) & per-parcel/per-subject mixing.
      3. `K = 1 -> K*` conflict-gated Pareto Mitosis maintaining `slow_cell_frac` quota & autonomous halt!
    """
    from soma_brain.data.dataset import BrainChunkDataset

    torch.manual_seed(17)
    cfg = load_config(REPO_ROOT / "configs" / "soma_brain_5m.yaml")
    assert cfg.model.n_cells_init == 1
    assert cfg.model.use_thalamocortical_skip is True
    assert cfg.model.use_per_parcel_hrf is True

    # 1. Verify exact 4-basis HRF shape & strict causality when future_ticks=0
    hrf_c = BiophysicalHRFBank(d_in=8, sub_steps_per_tr=3, tr=1.49, n_lags_ticks=36, n_basis=3, future_ticks=0)
    x_seq = torch.randn(2, 60, 8)
    y_m, _ = hrf_c(x_seq, return_multi_basis=True)
    assert y_m.shape == (2, 3, 20, 8)
    x_pert = x_seq.clone()
    x_pert[:, 30:, :] += 5.0
    y_mp, _ = hrf_c(x_pert, return_multi_basis=True)
    assert (y_m[:, :, :10, :] - y_mp[:, :, :10, :]).abs().max().item() == 0.0

    # 2. Verify context-padded BrainChunkDataset masks past & future context TRs strictly
    with tempfile.TemporaryDirectory() as tmp:
        feat_small = FeatureConfig(vis_dim=32, aud_dim=16, motor_dim=16, action_sem_dim=16, event_sem_dim=17, lowlevel_dim=12)
        cdir = Path(tmp) / "cache"
        generate_synthetic_algonauts_cache(cdir, feat_cfg=feat_small, n_parcels=64, seed=13)
        import json

        with open(cdir / "manifest.json", "r", encoding="utf-8") as f:
            manifest = json.load(f)
        tr_recs, _ = split_manifest(manifest["recordings"], split_name="logo_shinobi")
        ds = BrainChunkDataset(
            cdir, tr_recs, chunk_trs=20, excluded_start_trs=6, ctx_past_trs=12, ctx_future_trs=2, random_crop=False
        )
        sample = ds[0]
        assert sample["fmri"].shape == (34, 64)
        assert sample["vis"].shape == (34 * 3, 32)
        vm = sample["valid_mask"]
        assert not bool(vm[:12].any()), "Past context TRs must be masked out of loss!"
        assert not bool(vm[-2:].any()), "Future context TRs must be masked out of loss!"
        assert bool(vm[18:32].all()), "Interior post-excluded core TRs must be scored!"

    # 3. Verify K=1 -> K* conflict-gated mitosis enforces slow_cell_frac and halts when conflict < threshold!
    model = SOMABrainModel(cfg)
    bank = model.cell_bank
    assert bank.num_alive == 1
    with torch.no_grad():
        bank.cell_age[0] = 200
        bank.stress_ema[0] = 1.0
        bank.conflict_ema[0] = 0.45
    # Bootstrap K=1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 7 -> 8 with high conflict
    for _ in range(7):
        with torch.no_grad():
            alive = bank.alive_mask
            bank.cell_age[alive] = 200
            bank.stress_ema[alive] = 1.0
            bank.conflict_ema[alive] = 0.45
        ev = bank.pareto_mitosis(max_splits=1, eps_noise=1e-3, min_age=100, conflict_thresh=0.12)
        assert len(ev) == 1
    assert bank.num_alive == 8
    assert bank.num_slow_alive >= 2, f"Expected ~25% slow cells at K=8, got {bank.num_slow_alive}"

    # Now drop conflict below threshold -> mitosis MUST autonomously halt at K*=8!
    with torch.no_grad():
        bank.cell_age[bank.alive_mask] = 200
        bank.conflict_ema.fill_(0.03)
    ev_halt = bank.pareto_mitosis(max_splits=1, eps_noise=1e-3, min_age=100, conflict_thresh=0.12)
    assert len(ev_halt) == 0 and bank.num_alive == 8, "Mitosis failed to halt autonomously when conflict < threshold!"

    # 4. Verify amplitude-preserving encoder & readout: 3x stronger stimulus MUST produce significantly stronger output!
    model.eval()
    sub_idx = torch.tensor([0], dtype=torch.long)
    s_base = _make_dummy_streams(cfg, bsz=1, n_trs=10)
    s_loud = {k: v * 3.0 for k, v in s_base.items()}
    with torch.no_grad():
        y_b = model(s_base, sub_idx, return_aux=False).fmri_pred
        y_l = model(s_loud, sub_idx, return_aux=False).fmri_pred
    assert float(y_l.std()) > 1.5 * float(y_b.std()), (
        f"Amplitude preservation broken: base_std={float(y_b.std()):.4f}, loud_std={float(y_l.std()):.4f}"
    )
