"""Fast CPU-only unit tests for Steps 4 & 5 (Ensembling, Multi-Layer Patch-CAM, FFHQ Pairing & Final Scoreboard).

Runs in seconds on local Linux CPU with ZERO CUDA, ZERO PyTorch requirement, and ZERO downloads.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from deepfake_gen.step01_data_preparation.s01_build_zero_leakage_manifest_and_protocols import (
    assign_subject_splits,
    load_manifest,
    save_manifest,
    verify_zero_subject_leakage,
)
from deepfake_gen.step03_gend_training.s02_gend_layernorm_classifier import (
    DummyCPUGenDModel,
    infer_logit_scale_init_from_checkpoint,
    load_lightweight_checkpoint,
    save_lightweight_checkpoint,
)
from deepfake_gen.step03_gend_training.s03_train_gend_colab_trainer import train_gend_fold
from deepfake_gen.step04_05_final_evaluation import (
    __all__ as STEP04_05_ALL,
    border_energy_ratio,
    build_final_scoreboard,
    build_step04_05_commands,
    center_vs_border_density_ratio,
    check_ffhq_availability,
    combine_ensemble_probabilities,
    compare_frozen_vs_gend_layer_evolution,
    compare_unpaired_vs_paired_results,
    compute_effective_face_center_frac,
    compute_softmax_fake_probs,
    evaluate_gend_ensemble,
    prepare_paired_training_manifest,
    tune_ensemble_weight_on_val,
    uniform_border_baseline_pct,
)
from deepfake_gen.utils.io import load_yaml_config

REPO_ROOT = Path(__file__).resolve().parents[1]
ATTACKS = ("DaGAN", "HyperReenact", "LIA", "MCNet", "MRFA", "TPSMM")
FAMILIES = {
    "DaGAN": "warping",
    "HyperReenact": "latent",
    "LIA": "warping",
    "MCNet": "warping",
    "MRFA": "warping",
    "TPSMM": "warping",
}


def _make_synthetic_hqreenact_manifest(tmp_path: Path, n_per_class_per_attack: int = 8) -> Path:
    """Create a tiny zero-leakage synthetic HQReenact dataset + manifest CSV on disk."""
    rng = np.random.default_rng(123)
    img_root = tmp_path / "synth_hqreenact"
    rows: list[dict] = []
    subj_counter = 1

    for atk in ATTACKS:
        fam = FAMILIES[atk]
        for i in range(n_per_class_per_attack):
            src_id = f"{subj_counter:05d}"
            subj_counter += 1
            tgt_id = f"{subj_counter:05d}"
            subj_counter += 1

            # Real image: subtle center pattern
            real_arr = np.full((32, 32, 3), 110, dtype=np.uint8)
            real_arr[8:24, 8:24, 0] = np.clip(140 + (i % 5) * 10, 0, 255)
            real_arr += rng.integers(0, 8, size=(32, 32, 3), dtype=np.uint8)
            real_path = img_root / "real_256" / atk / f"{tgt_id}.png"
            real_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(real_arr).save(real_path)

            # Fake image: distinct central facial manipulation signal
            fake_arr = np.full((32, 32, 3), 110, dtype=np.uint8)
            fake_arr[8:24, 8:24, 2] = np.clip(210 - (i % 5) * 10, 0, 255)
            fake_arr += rng.integers(0, 8, size=(32, 32, 3), dtype=np.uint8)
            fake_path = img_root / "fake_256" / atk / f"{src_id}_to_{tgt_id}.png"
            fake_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(fake_arr).save(fake_path)

            rows.append(
                {
                    "path": real_path.as_posix(),
                    "label": 0,
                    "attack": atk,
                    "family": fam,
                    "source_id": "",
                    "target_id": tgt_id,
                    "pair_id": "",
                    "is_paired_real": False,
                    "paired_real_path": "",
                }
            )
            rows.append(
                {
                    "path": fake_path.as_posix(),
                    "label": 1,
                    "attack": atk,
                    "family": fam,
                    "source_id": src_id,
                    "target_id": tgt_id,
                    "pair_id": "",
                    "is_paired_real": False,
                    "paired_real_path": "",
                }
            )

    cat_df = pd.DataFrame(rows)
    split_df = assign_subject_splits(
        cat_df, split_fractions={"train": 0.50, "val": 0.25, "test": 0.25}, seed=42
    )
    verify_zero_subject_leakage(split_df)
    manifest_p = tmp_path / "synth_manifest.csv"
    save_manifest(split_df, manifest_p)
    return manifest_p


# ==============================================================================
# 1. Backwards-Compatible Cosine Logit Scale (Step 3 Upgrade)
# ==============================================================================


def test_backwards_compatible_logit_scale_init_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    x = rng.standard_normal((4, 3, 64, 64)).astype(np.float32)

    m_legacy = DummyCPUGenDModel(ablation="full_gend", seed=42, logit_scale_init=None)
    m_scaled = DummyCPUGenDModel(ablation="full_gend", seed=42, logit_scale_init=10.0)

    logits_leg, emb_leg = m_legacy.forward(x)
    logits_scl, emb_scl = m_scaled.forward(x)

    # Identical embeddings; logits scaled strictly by 10.0x.
    assert np.allclose(emb_leg, emb_scl, atol=1e-6)
    assert np.allclose(logits_scl, 10.0 * logits_leg, atol=1e-4)

    # Legacy state_dict has ZERO extra keys -> 100% backwards-compatible with existing Step 3 ckpts!
    st_legacy = m_legacy.get_trainable_state_dict()
    st_scaled = m_scaled.get_trainable_state_dict()
    assert "log_logit_scale" not in st_legacy
    assert "log_logit_scale" in st_scaled
    assert m_legacy.current_logit_scale() == pytest.approx(1.0)
    assert m_scaled.current_logit_scale() == pytest.approx(10.0, rel=1e-5)

    # Verify gradient step updates log_logit_scale cleanly and stays clamped inside [1, 50].
    m_scaled.train_step_numpy(x, np.array([0, 1, 0, 1], dtype=np.int64), lr=1e-2)
    assert 1.0 <= m_scaled.current_logit_scale() <= 50.0

    # Checkpoint round-trip & automatic scale inference for BOTH legacy & scaled checkpoints.
    p_leg = save_lightweight_checkpoint(
        tmp_path / "legacy.pt", m_legacy, metadata={"backbone": "dummy_cpu", "ablation": "full_gend"}
    )
    p_scl = save_lightweight_checkpoint(
        tmp_path / "scaled.pt",
        m_scaled,
        metadata={
            "backbone": "dummy_cpu",
            "ablation": "full_gend",
            "logit_scale_init": 10.0,
        },
    )
    pay_leg = load_lightweight_checkpoint(p_leg)
    pay_scl = load_lightweight_checkpoint(p_scl)
    assert infer_logit_scale_init_from_checkpoint(pay_leg) is None
    assert infer_logit_scale_init_from_checkpoint(pay_scl) == pytest.approx(10.0)

    m_reloaded = DummyCPUGenDModel(
        ablation="full_gend",
        seed=42,
        logit_scale_init=infer_logit_scale_init_from_checkpoint(pay_scl),
    )
    # Perturb trainable weights first to prove load_trainable_state_dict restores exact state.
    m_reloaded.head_weight[:] = 0.0
    m_reloaded.ln_weight[:] = 2.0
    m_reloaded.load_trainable_state_dict(pay_scl["trainable_state_dict"])
    l_before, _ = m_scaled.forward(x)
    l_after, _ = m_reloaded.forward(x)
    assert np.allclose(l_before, l_after, atol=1e-6)


# ==============================================================================
# 2. Step 4.1 — Zero-Cost Multi-Backbone Probability Ensembling
# ==============================================================================


def test_ensemble_math_and_val_weight_tuning() -> None:
    logits = np.array([[2.0, -2.0], [-1.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    probs = compute_softmax_fake_probs(logits)
    assert probs.shape == (3,)
    assert probs[0] < 0.05 and probs[1] > 0.70 and probs[2] == pytest.approx(0.5)

    p_comb = combine_ensemble_probabilities({"a": probs, "b": 1.0 - probs}, {"a": 0.75, "b": 0.25})
    assert np.allclose(p_comb, 0.75 * probs + 0.25 * (1.0 - probs))

    # Model A is perfect on val; Model B is strongly inverted -> val tuning must favor w_a >= 0.75.
    y_val = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    pa = np.array([0.05, 0.10, 0.15, 0.20, 0.80, 0.85, 0.90, 0.95])
    pb = np.array([0.95, 0.90, 0.85, 0.80, 0.05, 0.10, 0.15, 0.20])
    best_w, best_auc, _ = tune_ensemble_weight_on_val(y_val, pa, pb)
    assert best_w >= 0.75
    assert best_auc == pytest.approx(1.0)


def test_end_to_end_gend_probability_ensemble_cpu(tmp_path: Path) -> None:
    manifest_p = _make_synthetic_hqreenact_manifest(tmp_path, n_per_class_per_attack=8)

    dir_a = tmp_path / "ckpt_clip_mock"
    dir_b = tmp_path / "ckpt_dino_mock"
    train_gend_fold(
        manifest_path=manifest_p,
        output_dir=dir_a,
        backbone="dummy_cpu",
        ablation="full_gend",
        protocol="cross_family",
        fold_name="warping_to_latent",
        device="cpu",
        dry_run=True,
        max_steps=2,
        seed=42,
    )
    train_gend_fold(
        manifest_path=manifest_p,
        output_dir=dir_b,
        backbone="dummy_cpu",
        ablation="full_gend",
        protocol="cross_family",
        fold_name="warping_to_latent",
        logit_scale_init=10.0,
        device="cpu",
        dry_run=True,
        max_steps=2,
        seed=99,
    )

    out_dir = tmp_path / "ensemble_out"
    res = evaluate_gend_ensemble(
        manifest=manifest_p,
        output_dir=out_dir,
        checkpoint_pairs=[
            {
                "checkpoint_a": dir_a / "best_crossgen.pt",
                "checkpoint_b": dir_b / "best_crossgen.pt",
                "label_a": "clip_vit_l14",
                "label_b": "dinov2_vit_l14",
                "protocol": "cross_family",
                "fold_name": "warping_to_latent",
                "ablation": "full_gend",
            }
        ],
        degradations=("clean", "jpeg_q40"),
        tune_weights_on_val=True,
        device="cpu",
        dry_run=True,
        max_batches=2,
        seed=42,
    )

    test_df = res["test_df"]
    per_gen_df = res["per_generator_df"]
    deg_df = res["degradation_df"]
    assert (out_dir / "ensemble_test_results.csv").is_file()
    assert (out_dir / "ensemble_per_generator_results.csv").is_file()
    assert (out_dir / "ensemble_degradation_robustness.csv").is_file()
    assert (out_dir / "ensemble_summary.json").is_file()
    assert "HyperReenact" in set(per_gen_df["test_attack"].tolist())

    models_found = set(test_df["model_name"].tolist())
    assert {
        "gend_clip_vit_l14",
        "gend_dinov2_vit_l14",
        "gend_ensemble_50_50",
        "gend_ensemble_val_tuned",
    }.issubset(models_found)
    assert set(deg_df["degradation"].tolist()) == {"clean", "jpeg_q40"}
    assert np.all(np.isfinite(test_df["thr_val"].to_numpy(dtype=float)))


# ==============================================================================
# 3. Step 4.2 — Strategic Multi-Layer Face Patch-CAM & Exact CAM_bord_% Metric
# ==============================================================================


def test_border_energy_ratio_exact_phase2e_values() -> None:
    # Center-only heatmap -> exactly 0.0% border energy
    h_center = np.zeros((224, 224), dtype=np.float32)
    h_center[80:144, 80:144] = 1.0
    assert border_energy_ratio(h_center, center_frac=0.58) == pytest.approx(0.0, abs=1e-6)

    # Border-only heatmap -> exactly 100.0% border energy
    h_border = np.zeros((224, 224), dtype=np.float32)
    h_border[:20, :] = 1.0
    assert border_energy_ratio(h_border, center_frac=0.58) == pytest.approx(100.0, abs=1e-6)

    # Uniform 224x224 map -> 100 * (1 - (130/224)^2) ≈ 66.32%
    h_unif = np.ones((224, 224), dtype=np.float32)
    bord_unif = border_energy_ratio(h_unif, center_frac=0.58)
    assert 65.5 <= bord_unif <= 67.5
    assert uniform_border_baseline_pct(224, 0.58) == pytest.approx(bord_unif, abs=1e-4)

    # Area-normalized Focus Ratio (C/B): uniform == 1.00x, border-only == 0.0x, face-crop adapts 0.58 -> 0.7692
    assert center_vs_border_density_ratio(h_unif, center_frac=0.58) == pytest.approx(1.0, abs=1e-4)
    assert center_vs_border_density_ratio(h_border, center_frac=0.58) == pytest.approx(0.0, abs=1e-6)
    assert compute_effective_face_center_frac(0.58, face_crop=False, crop_margin=1.3) == pytest.approx(0.58)
    assert compute_effective_face_center_frac(0.58, face_crop=True, crop_margin=1.3) == pytest.approx(
        1.0 / 1.3, abs=1e-4
    )
    assert uniform_border_baseline_pct(224, 1.0 / 1.3) < 42.0


def test_multilayer_patch_cam_frozen_vs_gend_evolution_cpu(tmp_path: Path) -> None:
    manifest_p = _make_synthetic_hqreenact_manifest(tmp_path, n_per_class_per_attack=8)
    ckpt_dir = tmp_path / "ckpt_pc"
    train_gend_fold(
        manifest_path=manifest_p,
        output_dir=ckpt_dir,
        backbone="dummy_cpu",
        ablation="full_gend",
        protocol="cross_family",
        fold_name="warping_to_latent",
        device="cpu",
        dry_run=True,
        max_steps=2,
        seed=42,
    )

    out_dir = tmp_path / "patch_cam_out"
    res = compare_frozen_vs_gend_layer_evolution(
        checkpoints=[ckpt_dir / "best_crossgen.pt"],
        manifest=manifest_p,
        output_dir=out_dir,
        layers=(6, 12, 18, 24),
        n_images=12,
        center_frac=0.58,
        curated_attacks="auto",
        device="cpu",
        save_plots=True,
        seed=42,
    )

    evo_df = res["layer_evolution_df"]
    img_df = res["per_image_df"]
    sum_df = res["summary_df"]

    assert (out_dir / "patch_cam_layer_evolution.csv").is_file()
    assert (out_dir / "patch_cam_per_image.csv").is_file()
    assert (out_dir / "patch_cam_summary.csv").is_file()
    assert (out_dir / "patch_cam_summary.json").is_file()

    assert set(evo_df["stage"].unique()) == {"frozen_before", "gend_after"}
    assert set(evo_df["layer"].unique()) == {6, 12, 18, 24}
    assert {"ALL", "ALL_REAL", "ALL_FAKE"}.issubset(set(evo_df["attack"].unique()))
    assert "face_focus_ratio_mean" in evo_df.columns
    assert "cam_bord_face_pct_mean" in evo_df.columns
    assert len(sum_df) == 1
    assert len(img_df) == 12 * 2 * 4  # 12 faces x 2 stages x 4 strategic layers
    assert np.all((img_df["cam_bord_pct"] >= 0.0) & (img_df["cam_bord_pct"] <= 100.0))
    # Curated 'auto' keeps output lean: 1 curve + 1 signed REAL-vs-FAKE summary + 1 unseen-target overlay = 3 PNGs
    pngs = sorted(out_dir.glob("*.png"))
    assert len(pngs) == 3, f"Expected 3 curated PNGs for 1 checkpoint, got {[p.name for p in pngs]}"
    assert any("HyperReenact" in p.name for p in pngs)


# ==============================================================================
# 4. Step 4.3 — Optional Toggleable FFHQ Paired Training Helper
# ==============================================================================


def test_ffhq_paired_helper_graceful_skip_and_synthetic_pairing(tmp_path: Path) -> None:
    manifest_p = _make_synthetic_hqreenact_manifest(tmp_path, n_per_class_per_attack=8)
    df = load_manifest(manifest_p)

    # 1) Graceful skip when FFHQ directory does not exist
    missing_info = check_ffhq_availability(manifest_p, ffhq_root=tmp_path / "nonexistent_ffhq")
    assert missing_info["available"] is False
    assert missing_info["status"] == "skipped_no_ffhq_root"
    assert missing_info["n_matched"] == 0

    # 2) Build synthetic FFHQ dir matching every train fake's source_id (XXXXX.png)
    ffhq_dir = tmp_path / "synth_ffhq_256"
    ffhq_dir.mkdir()
    train_fakes = df[(df["split"] == "train") & (df["label"] == 1)]
    for sid in train_fakes["source_id"].astype(str).unique():
        Image.fromarray(np.full((32, 32, 3), 120, dtype=np.uint8)).save(ffhq_dir / f"{sid}.png")

    avail = check_ffhq_availability(manifest_p, ffhq_root=ffhq_dir)
    assert avail["available"] is True
    assert avail["status"] == "ready"
    assert avail["n_matched"] == len(train_fakes)
    assert avail["n_protected_overlap"] == 0

    paired_csv = tmp_path / "paired_manifest.csv"
    prep = prepare_paired_training_manifest(
        manifest=manifest_p,
        ffhq_root=ffhq_dir,
        output_manifest=paired_csv,
        replace_train_reals=True,
        require_all=True,
    )
    assert prep["zero_subject_leakage_verified"] is True
    assert prep["n_train_fakes"] == prep["n_train_paired_reals"] == len(train_fakes)
    paired_df = load_manifest(paired_csv)
    verify_zero_subject_leakage(paired_df)
    # Val & test splits remain strictly untouched!
    assert len(paired_df[paired_df["split"] == "val"]) == len(df[df["split"] == "val"])
    assert len(paired_df[paired_df["split"] == "test"]) == len(df[df["split"] == "test"])

    # 3) Unpaired vs paired CSV comparison
    unp_dir = tmp_path / "unpaired_res"
    par_dir = tmp_path / "paired_res"
    unp_dir.mkdir()
    par_dir.mkdir()
    pd.DataFrame(
        [
            {
                "backbone": "clip_vit_l14",
                "protocol": "cross_family",
                "fold_name": "warping_to_latent",
                "AUROC": 0.990,
                "D_EER_pct": 2.0,
                "FNR_pct": 4.0,
            }
        ]
    ).to_csv(unp_dir / "gend_test_results.csv", index=False)
    pd.DataFrame(
        [
            {
                "backbone": "clip_vit_l14",
                "protocol": "cross_family",
                "fold_name": "warping_to_latent",
                "AUROC": 0.996,
                "D_EER_pct": 1.0,
                "FNR_pct": 1.5,
            }
        ]
    ).to_csv(par_dir / "gend_test_results.csv", index=False)

    comp = compare_unpaired_vs_paired_results(unp_dir, par_dir, tmp_path / "comp_out")
    assert comp["status"] == "comparison_written"
    comp_df = pd.read_csv(comp["comparison_csv"])
    assert comp_df["delta_AUROC"].iloc[0] == pytest.approx(0.006)
    assert comp_df["delta_D_EER_pct"].iloc[0] == pytest.approx(-1.0)


# ==============================================================================
# 5. Step 5.4 — Final Master Scoreboard & Verbatim HQReenact BIOSIG 2026 Benchmark
# ==============================================================================


def test_eval_config_verbatim_biosig2026_benchmarks_and_scoreboard_merge(tmp_path: Path) -> None:
    cfg = load_yaml_config(REPO_ROOT / "configs" / "eval_cross_generator.yaml")
    ref = cfg["paper_reference_hqreenact_biosig2026"]

    # Verify exact published numbers from Facereenactment_Dataset.pdf (BIOSIG 2026)
    assert ref["intra_dataset_exp2"]["openclip_svc"] == pytest.approx(0.19)
    assert ref["intra_dataset_exp2"]["dinov2_svc"] == pytest.approx(0.03)
    assert ref["cross_dataset_to_hqreenact"]["df40_to_hqreenact"]["openclip_svc"] == pytest.approx(4.60)
    assert ref["cross_dataset_to_hqreenact"]["df40_to_hqreenact"]["dinov2_svc"] == pytest.approx(22.73)
    assert ref["sota_per_generator_eer_pct"]["effort_icml2025"]["mean"] == pytest.approx(5.03)
    assert ref["sota_per_generator_eer_pct"]["effort_icml2025"]["LIA"] == pytest.approx(7.07)
    assert ref["sota_per_generator_eer_pct"]["deitfake_2026"]["mean"] == pytest.approx(40.85)
    assert ref["sota_per_generator_eer_pct"]["deitfake_2026"]["HyperReenact"] == pytest.approx(47.13)
    # Also verify verbatim Exp 8 (HQ->DFF) and Exp 9 (HQ->DF40) out-of-HQReenact transfer benchmarks
    assert ref["cross_dataset_from_hqreenact"]["hqreenact_to_dff_exp8"]["openclip_svc"] == pytest.approx(40.20)
    assert ref["cross_dataset_from_hqreenact"]["hqreenact_to_df40_exp9"]["openclip_svc"] == pytest.approx(29.08)
    assert ref["cross_dataset_from_hqreenact"]["hqreenact_to_df40_exp9"]["dinov2_svc"] == pytest.approx(38.78)

    # Create mock Step 2, Step 3, Step 4 Ensemble, and Patch-CAM CSVs
    s2_dir = tmp_path / "s2" / "clip_vit_l14"
    s3_dir = tmp_path / "s3" / "clip_vit_l14" / "cross_family"
    ens_dir = tmp_path / "ens"
    cam_dir = tmp_path / "cam"
    for d in (s2_dir, s3_dir, ens_dir, cam_dir):
        d.mkdir(parents=True)

    pd.DataFrame(
        [
            {
                "backbone": "clip_vit_l14",
                "protocol": "nested_loao",
                "fold_name": f"test_{atk}",
                "classifier": "linear_probe",
                "test_attack": atk,
                "AUROC": 0.999,
                "AP": 0.999,
                "D_EER_pct": 0.5,
                "Err_pct": 0.8,
                "FPR_pct": 0.6,
                "FNR_pct": 1.0,
            }
            for atk in ATTACKS
        ]
    ).to_csv(s2_dir / "ojha_nested_loao_results.csv", index=False)

    pd.DataFrame(
        [
            {
                "backbone": "clip_vit_l14",
                "protocol": "cross_family",
                "fold_name": "warping_to_latent",
                "classifier": "linear_probe",
                "degradation": deg,
                "AUROC": 0.99 if deg == "clean" else 0.90,
                "AP": 0.99 if deg == "clean" else 0.90,
                "D_EER_pct": 0.5 if deg == "clean" else 12.0,
                "Err_pct": 0.5 if deg == "clean" else 27.1,
                "FPR_pct": 0.5 if deg == "clean" else 54.1,
                "FNR_pct": 0.5 if deg == "clean" else 0.1,
            }
            for deg in ("clean", "jpeg_q40")
        ]
    ).to_csv(s2_dir / "ojha_degradation_robustness.csv", index=False)

    pd.DataFrame(
        [
            {
                "backbone": "clip_vit_l14",
                "ablation": "full_gend",
                "setup": "Setup 4: Full GenD LN+L2+UA",
                "protocol": "cross_family",
                "fold_name": "warping_to_latent",
                "test_attack": "HyperReenact",
                "is_unseen": True,
                "degradation": "clean",
                "AUROC": 0.9989,
                "AP": 0.9989,
                "D_EER_pct": 0.67,
                "Err_pct": 4.0,
                "FPR_pct": 0.0,
                "FNR_pct": 8.0,
            }
        ]
    ).to_csv(s3_dir / "gend_test_results.csv", index=False)

    pd.DataFrame(
        [
            {
                "backbone": "clip_vit_l14",
                "ablation": "full_gend",
                "setup": "Setup 4: Full GenD LN+L2+UA",
                "protocol": "cross_family",
                "fold_name": "warping_to_latent",
                "degradation": deg,
                "AUROC": 0.9989 if deg == "clean" else 0.975,
                "AP": 0.9989 if deg == "clean" else 0.975,
                "D_EER_pct": 0.67 if deg == "clean" else 8.0,
                "Err_pct": 4.0 if deg == "clean" else 9.04,
                "FPR_pct": 0.0 if deg == "clean" else 6.67,
                "FNR_pct": 8.0 if deg == "clean" else 11.4,
            }
            for deg in ("clean", "jpeg_q40")
        ]
    ).to_csv(s3_dir / "gend_degradation_robustness.csv", index=False)

    pd.DataFrame(
        [
            {
                "model_name": "gend_ensemble_50_50",
                "setup": "Step 4 GenD Ensemble (50/50)",
                "backbone": "clip_vit_l14+dinov2_vit_l14",
                "ablation": "full_gend",
                "protocol": "cross_family",
                "fold_name": "warping_to_latent",
                "test_attack": "HyperReenact",
                "is_unseen": True,
                "degradation": "clean",
                "AUROC": 0.9995,
                "AP": 0.9995,
                "D_EER_pct": 0.33,
                "Err_pct": 1.0,
                "FPR_pct": 0.5,
                "FNR_pct": 1.5,
            }
        ]
    ).to_csv(ens_dir / "ensemble_test_results.csv", index=False)

    pd.DataFrame(
        [
            {
                "model_tag": "clip_vit_l14_full_gend_warping_to_latent",
                "stage": st,
                "backbone": "clip_vit_l14",
                "ablation": "full_gend",
                "protocol": "cross_family",
                "fold_name": "warping_to_latent",
                "layer": l,
                "attack": "ALL",
                "n_images": 24,
                "cam_bord_pct_mean": 62.0 - 0.8 * l if st == "frozen_before" else 52.0 - 1.1 * l,
                "cam_bord_pct_std": 3.0,
                "attn_bord_pct_mean": 55.0 - 0.5 * l,
                "attn_bord_pct_std": 2.5,
            }
            for st in ("frozen_before", "gend_after")
            for l in (6, 12, 18, 24)
        ]
    ).to_csv(cam_dir / "patch_cam_layer_evolution.csv", index=False)

    out_dir = tmp_path / "scoreboard"
    res = build_final_scoreboard(
        output_dir=out_dir,
        config_path=REPO_ROOT / "configs" / "eval_cross_generator.yaml",
        step02_results_dir=tmp_path / "s2",
        step03_results_dir=tmp_path / "s3",
        ensemble_dir=ens_dir,
        patch_cam_dir=cam_dir,
        save_plots=False,
    )

    assert (out_dir / "final_master_scoreboard.csv").is_file()
    assert (out_dir / "final_vs_hqreenact_paper_comparison.csv").is_file()
    assert (out_dir / "final_degradation_comparison.csv").is_file()
    assert (out_dir / "final_master_scoreboard.md").is_file()

    md = (out_dir / "final_master_scoreboard.md").read_text(encoding="utf-8")
    for token in (
        "Effort (ICML 2025)",
        "DeiTFake (2026)",
        "Methodological Protocol Comparison Note",
        "Ojha",
        "Full GenD",
        "Ensemble",
        "L6 CAM_bord (%)",
        "L24 CAM_bord (%)",
        "jpeg_q40",
    ):
        assert token in md, f"Expected token '{token}' missing from final_master_scoreboard.md"

    paper_df = res["paper_df"]
    assert set(paper_df["comparison_scope"].unique()) == {"overall", "per_generator"}
    overall_tiers = set(paper_df[paper_df["comparison_scope"] == "overall"]["tier_rank"].astype(int).unique())
    assert {1, 2, 3, 4, 5}.issubset(overall_tiers)
    per_gen = paper_df[paper_df["comparison_scope"] == "per_generator"]
    assert set(ATTACKS).issubset(set(per_gen["generator"].unique()))
    # Partial 1/6 cross_family coverage must never masquerade as a 6-generator mean!
    assert "n/a (partial)" in md
    assert "HQReenact -> DF40" in md


# ==============================================================================
# 6. Orchestrator, Root Launcher, -W error Hygiene, Lazy Exports & 5-Cell Notebook
# ==============================================================================


def test_step04_05_orchestrator_order_and_skip_gpu_eval() -> None:
    ns_full = SimpleNamespace(
        config="configs/eval_cross_generator.yaml",
        subset="dev",
        manifest="runs/step01_data_preparation/manifests/hqreenact_dev_zero_leakage_manifest.csv",
        root_dir=None,
        step02_results_dir=None,
        step03_runs_dir=None,
        output_root=None,
        backbones=["clip_vit_l14", "dinov2_vit_l14"],
        ablation="full_gend",
        protocol="cross_family",
        fold=None,
        degradations=["clean", "jpeg_q40"],
        layers="6,12,18,24",
        n_patch_cam_images=24,
        ffhq_root=None,
        enable_ffhq_paired=False,
        device="cpu",
        skip_gpu_eval=False,
        skip_ensemble=False,
        skip_patch_cam=False,
        no_plots=True,
        dry_run=True,
        max_batches=2,
        seed=42,
    )
    steps, _ = build_step04_05_commands(ns_full)
    mods = [cmd[2] for _, cmd in steps]
    assert mods == [
        "deepfake_gen.step04_05_final_evaluation.s01_ensemble_gend_models",
        "deepfake_gen.step04_05_final_evaluation.s02_patch_cam_border_diagnostics",
        "deepfake_gen.step04_05_final_evaluation.s03_paired_ffhq_training_helper",
        "deepfake_gen.step04_05_final_evaluation.s04_build_final_cross_generator_scoreboard",
    ]

    ns_skip = SimpleNamespace(**{**ns_full.__dict__, "skip_gpu_eval": True})
    steps_skip, _ = build_step04_05_commands(ns_skip)
    mods_skip = [cmd[2] for _, cmd in steps_skip]
    assert "deepfake_gen.step04_05_final_evaluation.s01_ensemble_gend_models" not in mods_skip
    assert "deepfake_gen.step04_05_final_evaluation.s02_patch_cam_border_diagnostics" not in mods_skip
    assert mods_skip[-1] == "deepfake_gen.step04_05_final_evaluation.s04_build_final_cross_generator_scoreboard"


def test_step04_05_cli_warning_hygiene_and_root_launcher() -> None:
    assert "evaluate_gend_ensemble" in STEP04_05_ALL
    assert "compare_frozen_vs_gend_layer_evolution" in STEP04_05_ALL
    assert "build_final_scoreboard" in STEP04_05_ALL

    for mod in (
        "deepfake_gen.step04_05_final_evaluation.s01_ensemble_gend_models",
        "deepfake_gen.step04_05_final_evaluation.s02_patch_cam_border_diagnostics",
        "deepfake_gen.step04_05_final_evaluation.s03_paired_ffhq_training_helper",
        "deepfake_gen.step04_05_final_evaluation.s04_build_final_cross_generator_scoreboard",
        "deepfake_gen.step04_05_final_evaluation.run_step04_05_final_evaluation_pipeline",
    ):
        proc = subprocess.run(
            [sys.executable, "-W", "error", "-m", mod, "--help"],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
        )
        assert proc.returncode == 0, f"-W error failed for {mod}: {proc.stderr}"

    proc_root = subprocess.run(
        [sys.executable, str(REPO_ROOT / "run_step04_05.py"), "--dry-run", "--device", "cpu"],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert proc_root.returncode == 0, proc_root.stderr
    assert "[DRY RUN]" in proc_root.stdout


def test_colab_step04_05_notebook_golden_rules() -> None:
    nb_path = REPO_ROOT / "colab" / "04_step04_05_ensemble_patchcam_and_scoreboard_v2.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = nb.get("cells", [])
    assert 1 <= len(cells) <= 5, f"Golden Rule #1 violated: expected <= 5 cells, got {len(cells)}"

    joined = ""
    for i, cell in enumerate(cells, start=1):
        src = "".join(cell.get("source", []))
        joined += "\n" + src
        if cell.get("cell_type") == "code":
            ast.parse(src, filename=f"colab_step04_05_cell_{i}.py")

    for required_tok in (
        "data.tar.gz",
        "/content/data",
        "--root-dir",
        "run_step04_05_final_evaluation_pipeline",
        "final_master_scoreboard.md",
        "face_heatmap_layer_evolution_",
        "RETRAIN_LATENT_TO_WARPING_LOGIT_SCALE",
    ):
        assert required_tok in joined, f"Expected '{required_tok}' in Colab Step 4-5 notebook."
