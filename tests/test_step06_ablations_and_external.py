"""Fast CPU-only unit tests for Step 6 (BIOSIG Classifiers, Naive CNN, Ablation Ladder, LoRA Q/V, Calibration & Tier 5 External)."""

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
    save_manifest,
    verify_zero_subject_leakage,
)
from deepfake_gen.step02_ojha_baselines.s02_extract_frozen_vit_features import feature_cache_paths
from deepfake_gen.step04_05_final_evaluation import (
    build_final_scoreboard,
    compare_frozen_vs_gend_layer_evolution,
)
from deepfake_gen.step06_ablations_and_external_eval import (
    __all__ as STEP06_ALL,
    BiosigRBFSVCClassifier,
    BiosigRandomForestClassifier,
    DummyCPULoRAGenDModel,
    apply_temperature_scaling,
    build_step06_commands,
    build_step06_report,
    combine_calibrated_ensemble,
    compute_bootstrap_ci,
    evaluate_all_models_on_external,
    fit_temperature_scaling,
    prepare_external_dataset,
    run_biosig_exact_classifiers,
    run_controlled_ablation_ladder,
    run_posthoc_calibration_benchmark,
    train_and_eval_lora_gend_fold,
    train_and_eval_naive_cnn_protocol,
)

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


def _make_synthetic_hq_manifest(tmp_path: Path, n_per_class_per_attack: int = 8) -> Path:
    rng = np.random.default_rng(77)
    img_root = tmp_path / "synth_hq"
    rows: list[dict] = []
    sc = 1
    for atk in ATTACKS:
        fam = FAMILIES[atk]
        for i in range(n_per_class_per_attack):
            sid = f"{sc:05d}"
            sc += 1
            tid = f"{sc:05d}"
            sc += 1
            r_arr = np.full((32, 32, 3), 100, dtype=np.uint8)
            r_arr[6:26, 6:26, 0] = 160
            r_arr += rng.integers(0, 6, size=(32, 32, 3), dtype=np.uint8)
            rp = img_root / "real_256" / atk / f"{tid}.png"
            rp.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(r_arr).save(rp)

            f_arr = np.full((32, 32, 3), 100, dtype=np.uint8)
            f_arr[6:26, 6:26, 2] = 200
            f_arr += rng.integers(0, 6, size=(32, 32, 3), dtype=np.uint8)
            fp = img_root / "fake_256" / atk / f"{sid}_to_{tid}.png"
            fp.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(f_arr).save(fp)

            rows.append(
                {
                    "path": rp.as_posix(), "label": 0, "attack": atk, "family": fam,
                    "source_id": "", "target_id": tid, "pair_id": "", "is_paired_real": False, "paired_real_path": "",
                }
            )
            rows.append(
                {
                    "path": fp.as_posix(), "label": 1, "attack": atk, "family": fam,
                    "source_id": sid, "target_id": tid, "pair_id": "", "is_paired_real": False, "paired_real_path": "",
                }
            )
    split_df = assign_subject_splits(
        pd.DataFrame(rows), split_fractions={"train": 0.5, "val": 0.25, "test": 0.25}, seed=42
    )
    verify_zero_subject_leakage(split_df)
    mp = tmp_path / "hq_manifest.csv"
    save_manifest(split_df, mp)
    return mp


def _make_synthetic_external_folder(tmp_path: Path, n_per_class: int = 20) -> Path:
    rng = np.random.default_rng(99)
    ext = tmp_path / "ext_df40"
    (ext / "val" / "real").mkdir(parents=True, exist_ok=True)
    (ext / "val" / "fake").mkdir(parents=True, exist_ok=True)
    for i in range(n_per_class):
        r = np.full((32, 32, 3), 90, dtype=np.uint8)
        r[8:24, 8:24, 0] = 155
        r += rng.integers(0, 12, size=(32, 32, 3), dtype=np.uint8)
        Image.fromarray(r).save(ext / "val" / "real" / f"r_{i:04d}.png")

        f = np.full((32, 32, 3), 90, dtype=np.uint8)
        f[8:24, 8:24, 2] = 205
        f += rng.integers(0, 12, size=(32, 32, 3), dtype=np.uint8)
        Image.fromarray(f).save(ext / "val" / "fake" / f"f_{i:04d}.png")
    return ext


def test_biosig_exact_classifiers_and_posthoc_calibration_cpu(tmp_path: Path) -> None:
    mp = _make_synthetic_hq_manifest(tmp_path, n_per_class_per_attack=8)
    df = pd.read_csv(mp)
    y = df["label"].to_numpy(dtype=np.int64)
    rng = np.random.default_rng(42)

    feat_dir = tmp_path / "feats"
    feat_dir.mkdir()
    for bb, shift in (("clip_vit_l14", 1.2), ("dinov2_vit_l14", 0.9)):
        for deg, noise in (("clean", 0.35), ("jpeg_q40", 0.7)):
            X = rng.normal(0.0, noise, size=(len(df), 32)).astype(np.float32)
            X[y == 1, 0] += shift
            X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
            npy_p, _ = feature_cache_paths(feat_dir, bb, "dev", deg)
            np.save(npy_p, X.astype(np.float16))

    bio_out = tmp_path / "biosig_out"
    res = run_biosig_exact_classifiers(
        manifest=mp,
        features_dir=feat_dir,
        output_dir=bio_out,
        backbones=("clip_vit_l14", "dinov2_vit_l14"),
        subset_tag="dev",
        svc_c_grid=(1.0,),
        rf_n_estimators=20,
        degradations=("clean", "jpeg_q40"),
        evaluate_in_domain=True,
        seed=42,
    )
    assert not res["cross_family_df"].empty
    assert not res["in_domain_df"].empty
    assert (bio_out / "biosig_classifiers_cross_family_results.csv").is_file()
    assert (bio_out / "biosig_classifiers_in_domain_results.csv").is_file()
    assert res["summary"]["n_saved_models"] == 16  # 2 backbones x 2 folds x 4 classifiers

    # Verify resume=True cleanly reuses existing BIOSIG models without refitting
    res_resume = run_biosig_exact_classifiers(
        manifest=mp,
        features_dir=feat_dir,
        output_dir=bio_out,
        backbones=("clip_vit_l14", "dinov2_vit_l14"),
        subset_tag="dev",
        svc_c_grid=(1.0,),
        rf_n_estimators=20,
        degradations=("clean", "jpeg_q40"),
        evaluate_in_domain=True,
        resume=True,
        seed=42,
    )
    assert len(res_resume["cross_family_df"]) == len(res["cross_family_df"])

    # Test post-hoc calibration math & CPU runner
    cal_df = run_posthoc_calibration_benchmark(
        manifest=mp,
        features_dir=feat_dir,
        biosig_models_dir=bio_out / "biosig_models",
        output_dir=tmp_path / "cal_out",
        degradations=("clean", "jpeg_q40"),
    )
    assert not cal_df.empty
    assert {"raw_avg_50_50", "temp_prob_50_50", "zscore_50_50", "rank_50_50"}.issubset(
        set(cal_df["calibration_method"].unique())
    )

    y_v = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    s_v = np.array([-3.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 3.0], dtype=np.float64)
    t_opt = fit_temperature_scaling(y_v, s_v, thr_val=0.0)
    assert 0.05 <= t_opt <= 25.0
    probs = apply_temperature_scaling(s_v, t_opt, thr_val=0.0)
    assert probs[0] < 0.2 and probs[-1] > 0.8


def test_naive_cnn_lora_qv_ablation_ladder_and_patchcam_cpu(tmp_path: Path) -> None:
    mp = _make_synthetic_hq_manifest(tmp_path, n_per_class_per_attack=8)

    # 1) Baseline 0 Naive CNN (dummy_cpu)
    cnn_out = tmp_path / "cnn_out"
    cnn_res = train_and_eval_naive_cnn_protocol(
        manifest=mp,
        output_dir=cnn_out,
        arch="dummy_cpu",
        folds=("warping_to_latent",),
        epochs=1,
        degradations=("clean", "jpeg_q40"),
        device="cpu",
        dry_run=True,
        max_steps=2,
        seed=42,
    )
    assert (cnn_out / "naive_cnn_test_results.csv").is_file()
    assert len(cnn_res["test_df"]) == 1

    # 2) LoRA Q/V model param budget (~0.13% at r=4) & Patch-CAM compatibility!
    lora_m = DummyCPULoRAGenDModel(rank=4, alpha=8.0, logit_scale_init=10.0, seed=42)
    ps = lora_m.parameter_summary()
    assert 0.08 <= ps["trainable_pct"] <= 0.25
    assert ps["ablation"] == "lora_qv"

    # 3) Controlled Ablation Ladder (A2 + A4-raw + O1-LoRA)
    abl_out = tmp_path / "abl_out"
    abl_res = run_controlled_ablation_ladder(
        manifest=mp,
        output_dir=abl_out,
        backbone="dummy_cpu",
        folds=("warping_to_latent",),
        ablation_ids=("A2_frozen_lp_crop_aug", "A4_full_gend_raw", "O1_lora_qv_gend"),
        degradations=("clean", "jpeg_q40"),
        device="cpu",
        dry_run=True,
        max_steps=2,
        seed=42,
    )
    assert set(abl_res["test_df"]["ablation_id"].unique()) == {
        "A2_frozen_lp_crop_aug",
        "A4_full_gend_raw",
        "O1_lora_qv_gend",
    }

    # Verify Step 4.2 Patch-CAM seamlessly loads LoRA Q/V checkpoints!
    lora_ckpt = abl_out / "checkpoints" / "O1_lora_qv_gend" / "dummy_cpu" / "cross_family" / "warping_to_latent" / "best_crossgen.pt"
    assert lora_ckpt.is_file()
    pc_res = compare_frozen_vs_gend_layer_evolution(
        checkpoints=[lora_ckpt],
        manifest=mp,
        output_dir=tmp_path / "pc_lora",
        layers=(6, 24),
        n_images=12,
        curated_attacks="auto",
        device="cpu",
        save_plots=False,
        seed=42,
    )
    assert "face_focus_ratio_mean" in pc_res["layer_evolution_df"].columns


def test_external_tier5_eval_bootstrap_ci_report_and_step05_integration(tmp_path: Path) -> None:
    mp = _make_synthetic_hq_manifest(tmp_path, n_per_class_per_attack=8)
    ext_dir = _make_synthetic_external_folder(tmp_path, n_per_class=20)
    s6_root = tmp_path / "step06"

    # Prepare lightweight external dataset (no internet needed!)
    prep = prepare_external_dataset(
        external_dir=ext_dir,
        output_dir=s6_root / "external_eval",
        preset="df40_val_hf",
        n_samples=30,
        allow_download=False,
        seed=42,
    )
    assert prep["info"]["n_sampled_real"] == 15
    assert prep["info"]["n_sampled_fake"] == 15

    # Bootstrap 95% CI sanity
    y = np.array([0] * 25 + [1] * 25, dtype=np.int64)
    s = np.concatenate([np.linspace(-2.0, 0.2, 25), np.linspace(-0.1, 2.5, 25)])
    ci = compute_bootstrap_ci(y, s, n_bootstrap=100, seed=42)
    assert 0.0 <= ci["AUROC_ci_low"] <= ci["AUROC_ci_high"] <= 1.0
    assert 0.0 <= ci["D_EER_ci_low"] <= ci["D_EER_ci_high"] <= 100.0

    # Train 1 dummy CNN + 1 dummy LoRA and run universal external evaluator
    train_and_eval_naive_cnn_protocol(
        manifest=mp,
        output_dir=s6_root / "naive_cnn",
        arch="dummy_cpu",
        folds=("warping_to_latent",),
        degradations=("clean", "jpeg_q40"),
        device="cpu",
        dry_run=True,
        max_steps=2,
        seed=42,
    )
    train_and_eval_lora_gend_fold(
        manifest_path=mp,
        output_dir=s6_root / "ablations" / "checkpoints" / "O1_lora_qv_gend" / "dummy_cpu" / "cross_family" / "warping_to_latent",
        backbone="dummy_cpu",
        fold_name="warping_to_latent",
        degradations=("clean", "jpeg_q40"),
        device="cpu",
        dry_run=True,
        max_steps=2,
        seed=42,
    )

    ext_res = evaluate_all_models_on_external(
        external_manifest_df=prep["manifest_df"],
        output_dir=s6_root / "external_eval",
        dataset_name="df40_synth",
        naive_cnn_dir=s6_root / "naive_cnn",
        step06_ablations_dir=s6_root / "ablations",
        n_bootstrap=50,
        batch_size=16,
        device="cpu",
        seed=42,
    )
    assert (s6_root / "external_eval" / "external_eval_summary.csv").is_file()
    assert len(ext_res["summary_df"]) == 2

    # Build Step 6 report & verify Step 5 scoreboard automatically ingests Tier 5 external rows!
    rep = build_step06_report(step06_dir=s6_root, save_plots=True)
    assert rep["markdown_path"].is_file()
    assert len(rep["plots"]) >= 1

    sb = build_final_scoreboard(
        output_dir=tmp_path / "scoreboard",
        config_path=REPO_ROOT / "configs" / "eval_cross_generator.yaml",
        step02_results_dir=tmp_path / "empty_s2",
        step03_results_dir=tmp_path / "empty_s3",
        ensemble_dir=tmp_path / "empty_ens",
        patch_cam_dir=tmp_path / "empty_cam",
        step06_dir=s6_root,
        save_plots=False,
    )
    md = sb["markdown_path"].read_text(encoding="utf-8")
    assert "df40_synth" in md
    assert "Not evaluated locally yet" not in md


def test_step06_orchestrator_cli_warning_hygiene_and_colab_notebook() -> None:
    assert "run_biosig_exact_classifiers" in STEP06_ALL
    assert "evaluate_all_models_on_external" in STEP06_ALL

    ns = SimpleNamespace(
        config="configs/exp_step06_ablations_external.yaml",
        subset="dev",
        manifest="runs/step01_data_preparation/manifests/hqreenact_dev_zero_leakage_manifest.csv",
        root_dir=None,
        step02_features_dir=None,
        step02_results_dir=None,
        step03_runs_dir=None,
        step04_05_runs_dir=None,
        output_root=None,
        backbone="clip_vit_l14",
        cnn_arch="resnet50",
        lora_rank=4,
        rf_estimators=None,
        ablation_ids=None,
        external_preset="df40_val_hf",
        external_dir=None,
        external_manifest=None,
        external_n_samples=2000,
        n_bootstrap=1000,
        device="cpu",
        cpu_only=True,
        skip_biosig=False,
        skip_cnn=False,
        skip_ablations=False,
        skip_calibration=False,
        skip_external=False,
        skip_patch_cam=False,
        no_plots=True,
        dry_run=True,
        seed=42,
    )
    steps, _ = build_step06_commands(ns)
    mods = [cmd[2] for _, cmd in steps]
    assert "deepfake_gen.step06_ablations_and_external_eval.s01_biosig_classifiers_and_naive_cnn" in mods
    assert "deepfake_gen.step06_ablations_and_external_eval.s04_build_step06_report_and_figures" in mods
    assert "deepfake_gen.step06_ablations_and_external_eval.s03_external_dataset_builder_and_eval" not in mods

    for mod in (
        "deepfake_gen.step06_ablations_and_external_eval.s01_biosig_classifiers_and_naive_cnn",
        "deepfake_gen.step06_ablations_and_external_eval.s02_controlled_ablations_lora_and_calibration",
        "deepfake_gen.step06_ablations_and_external_eval.s03_external_dataset_builder_and_eval",
        "deepfake_gen.step06_ablations_and_external_eval.s04_build_step06_report_and_figures",
        "deepfake_gen.step06_ablations_and_external_eval.s05_paired_and_paper_enhancements",
        "deepfake_gen.step06_ablations_and_external_eval.run_step06_pipeline",
    ):
        proc = subprocess.run(
            [sys.executable, "-W", "error", "-m", mod, "--help"],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
        )
        assert proc.returncode == 0, f"-W error failed for {mod}: {proc.stderr}"

    proc_root = subprocess.run(
        [sys.executable, str(REPO_ROOT / "run_step06.py"), "--dry-run", "--cpu-only"],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert proc_root.returncode == 0, proc_root.stderr
    assert "[DRY RUN]" in proc_root.stdout

    nb_p = REPO_ROOT / "colab" / "05_step06_ablations_and_external_benchmark.ipynb"
    assert nb_p.is_file()
    nb = json.loads(nb_p.read_text(encoding="utf-8"))
    cells = nb.get("cells", [])
    assert 1 <= len(cells) <= 5
    joined = ""
    for i, cell in enumerate(cells, start=1):
        src = "".join(cell.get("source", []))
        joined += "\n" + src
        if cell.get("cell_type") == "code":
            ast.parse(src, filename=f"colab_step06_cell_{i}.py")
    for tok in (
        "data.tar.gz",
        "df40_val_hf",
        "run_step06_pipeline",
        "step06_ablation_and_external_report.md",
        "PYTHONUNBUFFERED",
        "RUN_PAPER_ENHANCEMENTS",
        "merkol/ffhq-256",
        "datasets",
    ):
        assert tok in joined, f"Missing token {tok} in Step 6 Colab notebook."

    # Verify GPU command plan runs Step 6.5 (s05) BEFORE Step 6.3 (s03) and wires --step06-enhancements-dir
    ns_gpu = SimpleNamespace(**vars(ns))
    ns_gpu.cpu_only = False
    ns_gpu.skip_enhancements = False
    ns_gpu.ffhq_dir = "/content/ffhq_256"
    ns_gpu.ffhq_repo_id = "merkol/ffhq-256"
    ns_gpu.secondary_backbone = "dinov2_vit_l14"
    steps_gpu, _ = build_step06_commands(ns_gpu)
    mods_gpu = [cmd[2] for _, cmd in steps_gpu]
    assert "deepfake_gen.step06_ablations_and_external_eval.s05_paired_and_paper_enhancements" in mods_gpu
    idx_s05 = mods_gpu.index("deepfake_gen.step06_ablations_and_external_eval.s05_paired_and_paper_enhancements")
    idx_s03 = mods_gpu.index("deepfake_gen.step06_ablations_and_external_eval.s03_external_dataset_builder_and_eval")
    assert idx_s05 < idx_s03
    assert "--step06-enhancements-dir" in steps_gpu[idx_s03][1]

    # Guard against PyTorch-only VisionBackboneWrapper / scheduler / open_clip 3.x API mismatches!
    s02_src = (REPO_ROOT / "src/deepfake_gen/step06_ablations_and_external_eval/s02_controlled_ablations_lora_and_calibration.py").read_text(encoding="utf-8")
    s03_src = (REPO_ROOT / "src/deepfake_gen/step06_ablations_and_external_eval/s03_external_dataset_builder_and_eval.py").read_text(encoding="utf-8")
    assert "bb.device" not in s02_src and "bb.device" not in s03_src
    assert "scheduler.lr_at(" not in s02_src
    assert "scheduler.lr_at_epoch(" in s02_src
    assert "backbone_wrapper.model" not in s02_src
    assert "register_parametrization" in s02_src
    assert "LoRAInProjParametrization" in s02_src
    assert "isinstance(attn, nn.MultiheadAttention)" not in s02_src


def test_step06_unnormalized_ablations_do_not_inherit_logit_scale_or_ua_loss(tmp_path: Path) -> None:
    from deepfake_gen.step03_gend_training.s02_gend_layernorm_classifier import load_lightweight_checkpoint
    from deepfake_gen.step03_gend_training.s03_train_gend_colab_trainer import train_gend_fold

    mp = _make_synthetic_hq_manifest(tmp_path, n_per_class_per_attack=6)
    for abl in ("linear_probe", "ln_ce_only", "fft_neg_control"):
        out_dir = tmp_path / abl
        train_gend_fold(
            manifest_path=mp,
            output_dir=out_dir,
            backbone="dummy_cpu",
            ablation=abl,
            protocol="cross_family",
            fold_name="warping_to_latent",
            config_path=REPO_ROOT / "configs" / "exp_gend_clip.yaml",
            lr_max=1e-5,
            device="cpu",
            dry_run=True,
            max_steps=2,
            seed=42,
        )
        pay = load_lightweight_checkpoint(out_dir / "best_crossgen.pt", map_location="cpu")
        meta = pay["metadata"]
        assert meta["logit_scale_init"] is None
        assert meta["alpha_align"] == 0.0
        assert meta["beta_uniform"] == 0.0


def test_step06_stale_checkpoint_resume_auto_resets_cleanly(tmp_path: Path) -> None:
    """Reproduces the exact Colab bug: linear_probe resuming from a stale last.pt that had log_logit_scale."""
    from deepfake_gen.step03_gend_training.s02_gend_layernorm_classifier import load_lightweight_checkpoint
    from deepfake_gen.step03_gend_training.s03_train_gend_colab_trainer import train_gend_fold

    mp = _make_synthetic_hq_manifest(tmp_path, n_per_class_per_attack=6)
    out_dir = tmp_path / "stale_linear_probe"

    # Step 1: Simulate stale pre-fix checkpoint saved WITH logit_scale_init=10.0 (creates log_logit_scale key)
    train_gend_fold(
        manifest_path=mp,
        output_dir=out_dir,
        backbone="dummy_cpu",
        ablation="linear_probe",
        protocol="cross_family",
        fold_name="warping_to_latent",
        logit_scale_init=10.0,
        device="cpu",
        dry_run=True,
        max_steps=2,
        seed=42,
    )
    stale_pay = load_lightweight_checkpoint(out_dir / "last.pt", map_location="cpu")
    assert "log_logit_scale" in stale_pay["trainable_state_dict"]

    # Step 2: Resume with fixed config (logit_scale_init=None) -> must auto-reset & retrain cleanly!
    train_gend_fold(
        manifest_path=mp,
        output_dir=out_dir,
        backbone="dummy_cpu",
        ablation="linear_probe",
        protocol="cross_family",
        fold_name="warping_to_latent",
        config_path=REPO_ROOT / "configs" / "exp_gend_clip.yaml",
        logit_scale_init=None,
        resume=True,
        device="cpu",
        dry_run=True,
        max_steps=2,
        seed=42,
    )
    clean_pay = load_lightweight_checkpoint(out_dir / "best_crossgen.pt", map_location="cpu")
    assert "log_logit_scale" not in clean_pay["trainable_state_dict"]
    assert clean_pay["metadata"]["logit_scale_init"] is None

    # Step 3: Verify Naive CNN fast full-protocol resume reuses completed checkpoints & CSVs
    cnn_dir = tmp_path / "naive_cnn_resume"
    r1 = train_and_eval_naive_cnn_protocol(
        manifest=mp,
        output_dir=cnn_dir,
        arch="dummy_cpu",
        folds=("warping_to_latent",),
        epochs=1,
        degradations=("clean", "jpeg_q40"),
        device="cpu",
        resume=True,
        dry_run=False,
        seed=42,
    )
    r2 = train_and_eval_naive_cnn_protocol(
        manifest=mp,
        output_dir=cnn_dir,
        arch="dummy_cpu",
        folds=("warping_to_latent",),
        epochs=1,
        degradations=("clean", "jpeg_q40"),
        device="cpu",
        resume=True,
        dry_run=False,
        seed=42,
    )
    assert len(r2["test_df"]) == len(r1["test_df"]) == 1
    assert len(r2["degradation_df"]) == len(r1["degradation_df"]) == 2


def test_slerp_hyperspherical_and_multi_family_protocol_cpu(tmp_path: Path) -> None:
    from deepfake_gen.step01_data_preparation.s01_build_zero_leakage_manifest_and_protocols import (
        get_protocol_folds,
    )
    from deepfake_gen.step03_gend_training.s01_gend_hyperspherical_losses import (
        apply_hyperspherical_slerp_numpy,
    )
    from deepfake_gen.step03_gend_training.s02_gend_layernorm_classifier import (
        load_lightweight_checkpoint,
    )
    from deepfake_gen.step03_gend_training.s03_train_gend_colab_trainer import train_gend_fold

    rng = np.random.default_rng(123)
    raw = rng.normal(size=(8, 16)).astype(np.float32)
    z = raw / np.linalg.norm(raw, axis=-1, keepdims=True)
    # Include identical pair to verify collinear fallback produces zero NaNs!
    z[1] = z[0]
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    z_mixed = apply_hyperspherical_slerp_numpy(z, y, p=1.0, rng=np.random.default_rng(7))
    assert z_mixed.shape == z.shape
    assert np.all(np.isfinite(z_mixed))
    norms = np.linalg.norm(z_mixed, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    assert not np.allclose(z_mixed, z)

    # Verify multi_family_hq protocol has 5 train generators -> strictly unseen LIA
    folds = get_protocol_folds("multi_family_hq")
    assert len(folds) == 1
    f0 = folds[0]
    assert f0.fold_name == "all_5_to_lia"
    assert len(f0.train_attacks) == 5
    assert f0.val_attacks == ("LIA",)
    assert f0.test_attacks == ("LIA",)
    assert "LIA" not in f0.train_attacks

    # Train dummy_cpu on multi_family_hq with SLERP enabled & check metadata
    mp = _make_synthetic_hq_manifest(tmp_path, n_per_class_per_attack=8)
    out_dir = tmp_path / "mf_slerp"
    train_gend_fold(
        manifest_path=mp,
        output_dir=out_dir,
        backbone="dummy_cpu",
        ablation="full_gend",
        protocol="multi_family_hq",
        fold_name="all_5_to_lia",
        logit_scale_init=10.0,
        use_slerp=True,
        slerp_p=0.5,
        device="cpu",
        dry_run=True,
        max_steps=2,
        seed=42,
    )
    pay = load_lightweight_checkpoint(out_dir / "best_crossgen.pt", map_location="cpu")
    assert pay["metadata"]["use_slerp"] is True
    assert pay["metadata"]["protocol"] == "multi_family_hq"
    assert pay["metadata"]["fold_name"] == "all_5_to_lia"


def test_ucf_entropy_fusion_and_external_double_crop_fix_cpu(tmp_path: Path) -> None:
    y_val = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int64)
    va_a = np.array([-3.0, -2.2, -1.5, -0.8, 0.2, -0.2, 0.8, 1.5, 2.2, 3.0], dtype=np.float64)
    va_b = np.array([-2.5, -1.8, -1.0, -0.5, 0.3, -0.3, 0.5, 1.0, 1.8, 2.5], dtype=np.float64)
    te_a = np.array([-3.0, 3.0], dtype=np.float64)
    te_b = np.array([0.05, -0.05], dtype=np.float64)  # near-uncertain / noisy backbone B

    out_eq = combine_calibrated_ensemble(te_a, te_b, va_a, va_b, y_val, method="temp_prob_50_50")
    out_ucf = combine_calibrated_ensemble(te_a, te_b, va_a, va_b, y_val, method="entropy_weighted")
    assert np.all(np.isfinite(out_ucf["scores"]))
    # Confident backbone A must dominate uncertain backbone B strictly more than 50/50 avg!
    assert out_ucf["scores"][0] < out_eq["scores"][0] < 0.35
    assert out_ucf["scores"][1] > out_eq["scores"][1] > 0.65

    # Double-crop bias fix: dataset_is_face_cropped=True -> external_face_crop_applied == False!
    mp = _make_synthetic_hq_manifest(tmp_path, n_per_class_per_attack=8)
    ext_dir = _make_synthetic_external_folder(tmp_path, n_per_class=12)
    s6_root = tmp_path / "step06_dc"
    prep = prepare_external_dataset(
        external_dir=ext_dir,
        output_dir=s6_root / "external_eval",
        preset="df40_val_hf",
        n_samples=20,
        allow_download=False,
        seed=42,
    )
    train_and_eval_lora_gend_fold(
        manifest_path=mp,
        output_dir=s6_root / "ablations" / "checkpoints" / "O1_lora_qv_gend" / "dummy_cpu" / "cross_family" / "warping_to_latent",
        backbone="dummy_cpu",
        fold_name="warping_to_latent",
        face_crop=True,
        degradations=("clean",),
        device="cpu",
        dry_run=True,
        max_steps=2,
        seed=42,
    )
    res_fair = evaluate_all_models_on_external(
        external_manifest_df=prep["manifest_df"],
        output_dir=s6_root / "ext_fair",
        dataset_name="df40_fair",
        step06_ablations_dir=s6_root / "ablations",
        dataset_is_face_cropped=True,
        n_bootstrap=30,
        batch_size=16,
        device="cpu",
        seed=42,
    )
    assert bool(res_fair["per_fold_df"]["face_crop"].iloc[0]) is True
    assert bool(res_fair["per_fold_df"]["external_face_crop_applied"].iloc[0]) is False

    res_keep = evaluate_all_models_on_external(
        external_manifest_df=prep["manifest_df"],
        output_dir=s6_root / "ext_keep",
        dataset_name="df40_keep",
        step06_ablations_dir=s6_root / "ablations",
        dataset_is_face_cropped=False,
        n_bootstrap=30,
        batch_size=16,
        device="cpu",
        seed=42,
    )
    assert bool(res_keep["per_fold_df"]["external_face_crop_applied"].iloc[0]) is True


def test_step06_5_paper_enhancements_paired_ffhq_ojha_aug_slerp_end_to_end_cpu(tmp_path: Path) -> None:
    from deepfake_gen.step01_data_preparation.s01_build_zero_leakage_manifest_and_protocols import (
        load_manifest,
    )
    from deepfake_gen.step06_ablations_and_external_eval import (
        extract_enhanced_external_features,
        run_step06_paper_enhancements,
    )

    mp = _make_synthetic_hq_manifest(tmp_path, n_per_class_per_attack=8)
    df = load_manifest(mp)
    # Build synthetic FFHQ folder containing ONLY exact train source_ids (0% overlap with val/test)
    ffhq_dir = tmp_path / "ffhq_256"
    ffhq_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(55)
    train_fakes = df[(df["split"] == "train") & (df["label"] == 1)]
    for sid in sorted(set(train_fakes["source_id"].astype(str))):
        arr = np.full((32, 32, 3), 105, dtype=np.uint8)
        arr[6:26, 6:26, 0] = 165
        arr += rng.integers(0, 6, size=(32, 32, 3), dtype=np.uint8)
        Image.fromarray(arr).save(ffhq_dir / f"{sid}.png")

    s6_root = tmp_path / "step06_enh"
    enh_dir = s6_root / "paper_enhancements"
    enh_sum = run_step06_paper_enhancements(
        manifest=mp,
        ffhq_dir=ffhq_dir,
        output_dir=enh_dir,
        primary_backbone="dummy_cpu",
        secondary_backbone=None,
        n_ojha_aug_passes=1,
        epochs=1,
        batch_size=16,
        degradations=("clean", "jpeg_q40"),
        allow_download=False,
        device="cpu",
        resume=True,
        dry_run=True,
        seed=42,
    )
    assert enh_sum["pairing_stats"]["match_rate_pct"] == 100.0
    assert enh_sum["pairing_stats"]["zero_leakage_verified"] is True
    assert enh_sum["n_ojha_models"] == 6  # 3 feature modes (proj_768, cls_1024, multilayer) x 2 clfs (LP, SVC)
    assert enh_sum["n_gend_models"] == 4  # P1 (2 folds) + P2 (1 fold) + P3 (1 fold)
    assert (enh_dir / "paper_enhancements_results.csv").is_file()
    assert (enh_dir / "paper_enhancements_degradation_robustness.csv").is_file()

    # Check exact feature dimensions for all 3 modes on dummy_cpu
    ext_dir = _make_synthetic_external_folder(tmp_path, n_per_class=10)
    prep = prepare_external_dataset(
        external_dir=ext_dir,
        output_dir=s6_root / "external_eval",
        preset="df40_val_hf",
        n_samples=16,
        allow_download=False,
        seed=42,
    )
    for fm, exp_d in (("proj_768", 768), ("cls_1024", 1024), ("multilayer_l12_18_24", 3072)):
        feats = extract_enhanced_external_features(
            backbone_name="dummy_cpu", feature_mode=fm, df=prep["manifest_df"], batch_size=8, device="cpu"
        )
        assert feats.shape == (16, exp_d)
        assert np.allclose(np.linalg.norm(feats, axis=-1), 1.0, atol=1e-4)

    # Evaluate ALL Step 6.5 models (neural checkpoints + Ojha 768d/1024d/multilayer .joblib) on external DF40!
    ext_res = evaluate_all_models_on_external(
        external_manifest_df=prep["manifest_df"],
        output_dir=s6_root / "external_eval",
        dataset_name="df40_enh_test",
        hq_manifest=mp,
        step06_enhancements_dir=enh_dir,
        dataset_is_face_cropped=True,
        n_bootstrap=30,
        batch_size=8,
        device="cpu",
        seed=42,
    )
    assert len(ext_res["per_fold_df"]) == 10  # 4 neural ckpts + 6 Ojha enhanced .joblib bundles
    assert all(not b for b in ext_res["per_fold_df"]["external_face_crop_applied"].tolist())

    # Build Step 6 report & verify Section 5b is populated cleanly
    rep = build_step06_report(step06_dir=s6_root, save_plots=True)
    md_text = rep["markdown_path"].read_text(encoding="utf-8")
    assert "5b. Step 6.5 Paper-Faithful Enhancements" in md_text
    assert "Ojha-Exact 768d" in md_text
    assert "P2: Full GenD + Paired FFHQ + SLERP" in md_text
