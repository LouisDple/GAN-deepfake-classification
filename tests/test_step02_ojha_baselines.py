"""Fast CPU unit tests for Step 2 (Ojha et al. Frozen ViT-L/14 Baselines).

ZERO CUDA and ZERO model weight downloads — runs in a few seconds on local CPU.

Covers:
  1. ``deepfake_gen.utils.metrics``: perfect separation, imperfect scores,
     ``calibrate_eer_threshold``, fixed-val-threshold error metrics (``Err_pct``,
     ``FPR_pct``, ``FNR_pct``, ``BPCER_pct``, ``APCER_pct``), and single-class ``ValueError``.
  2. ``configs/exp_ojha_baseline.yaml`` & ``s01_vision_backbone_loader.py``:
     canonical specs for ``clip_vit_l14``, ``dinov2_vit_l14``, ``dummy_cpu`` (1024-d),
     and deterministic unit-norm ``DummyCPUBackbone`` outputs.
  3. ``s02_extract_frozen_vit_features.py``: end-to-end ``dummy_cpu`` extraction on
     a tiny synthetic HQReenact tree for ``clean`` and ``jpeg_q40``, shape ``(N, 1024)``,
     unit L2 norms, ``_meta.json`` cache hit on second call, and ``--dry-run --max-batches 2``
     writing nothing.
  4. ``s03_ojha_cosine_knn_and_linear_probe.py``: ``CosineKNNClassifier`` (``k=1,3,5,9``,
     ``class_margin`` & ``global_vote``) and ``LinearProbeClassifier`` on separable 1024-d
     clusters, strict validation-split ``thr_val`` and ``best_C`` calibration.
  5. ``s04_evaluate_ojha_cross_generator_protocols.py``: end-to-end evaluation on synthetic
     cached ``clean`` + ``jpeg_q40`` features, exact row counts (``36``/clf for 6x6 matrix,
     ``6``/clf for Nested LOAO, ``2``/clf for Cross-Family), degradation CSV with frozen clean
     ``thr_val``, and ``ojha_step02_summary.md``.
  6. ``run_step02_ojha_baselines_pipeline.py``, ``run_step02.py``, and
     ``colab/02_step02_ojha_baselines_no_tar.ipynb``: command ordering (``s01 -> s02 -> s04``),
     ``--dry-run`` Colab GPU warnings, Golden Rule notebook checks (``<= 5`` cells, valid
     nbformat JSON & Python AST, zero ``.tar`` calls, GitHub repo & pipeline references),
     ``-W error`` CLI checks across ``s01``–``s04`` + runner, and ``/usr/bin/python3 run_step02.py``
     auto-venv delegation.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import deepfake_gen.step02_ojha_baselines as step02_pkg
from deepfake_gen.step01_data_preparation.s01_build_zero_leakage_manifest_and_protocols import (
    MANIFEST_COLUMNS,
    build_subset_manifest,
    save_manifest,
    scan_hqreenact,
)
from deepfake_gen.step02_ojha_baselines.run_step02_ojha_baselines_pipeline import (
    _parse_args as parse_step02_runner_args,
    build_step02_commands,
    main as run_step02_pipeline_main,
)
from deepfake_gen.step02_ojha_baselines.s01_vision_backbone_loader import (
    BACKBONE_SPECS,
    DummyCPUBackbone,
    get_backbone_spec,
    l2_normalize_numpy,
    load_vision_backbone,
)
from deepfake_gen.step02_ojha_baselines.s02_extract_frozen_vit_features import (
    compute_manifest_signature,
    extract_features_to_cache,
    feature_cache_paths,
    load_cached_features,
    main as s02_main,
)
from deepfake_gen.step02_ojha_baselines.s03_ojha_cosine_knn_and_linear_probe import (
    CosineKNNClassifier,
    LinearProbeClassifier,
    evaluate_classifier_on_fold,
)
from deepfake_gen.step02_ojha_baselines.s04_evaluate_ojha_cross_generator_protocols import (
    run_ojha_protocol_evaluation,
)
from deepfake_gen.utils.io import load_yaml_config, resolve_repo_root
from deepfake_gen.utils.metrics import (
    calibrate_eer_threshold,
    compute_detection_metrics,
    summarize_metric_rows,
)

ALL_ATTACKS = [
    ("DaGAN", "warping", "dagan", "DaGAN"),
    ("LIA", "warping", "lia", "LIA"),
    ("MCNet", "warping", "mcnet", "MCNET"),
    ("MRFA", "warping", "mrfa", "MRFA"),
    ("TPSMM", "warping", "tpsmm", "TPSMM"),
    ("HyperReenact", "latent", "hyperreenact", "Hyperreenact"),
]


def _create_tiny_hqreenact_on_disk(
    tmp_path: Path, n_per_attack: int = 8, size: int = 64
) -> tuple[Path, Path]:
    """Create a tiny real-PNG HQReenact tree on disk for fast CPU extraction tests."""
    fake_root = tmp_path / "datasetfake256" / "not_upscaled"
    real_root = tmp_path / "real_256"

    rng = np.random.default_rng(2026)
    next_id = 0
    for _, _, fake_dir, real_dir in ALL_ATTACKS:
        f_dir = fake_root / fake_dir
        r_dir = real_root / real_dir
        f_dir.mkdir(parents=True, exist_ok=True)
        r_dir.mkdir(parents=True, exist_ok=True)
        for _ in range(n_per_attack):
            src = f"{next_id:05d}"
            tgt = f"{next_id + 1:05d}"
            next_id += 2
            # Give reals & fakes distinct high-frequency patterns so JPEG q40 changes embeddings.
            arr_f = rng.integers(100, 256, size=(size, size, 3), dtype=np.uint8)
            arr_r = rng.integers(0, 155, size=(size, size, 3), dtype=np.uint8)
            Image.fromarray(arr_f, mode="RGB").save(f_dir / f"{src}_to_{tgt}.png")
            Image.fromarray(arr_r, mode="RGB").save(r_dir / f"{tgt}.png")
    return fake_root, real_root


def _make_synthetic_catalog(n_per_attack: int = 24) -> pd.DataFrame:
    """Build an in-memory HQReenact-like catalog (fast, zero image disk I/O)."""
    rows = []
    next_id = 0
    for attack, family, fake_dir, real_dir in ALL_ATTACKS:
        for _ in range(n_per_attack):
            src = f"{next_id:05d}"
            tgt = f"{next_id + 1:05d}"
            next_id += 2
            rows.append(
                {
                    "path": f"data/datasetfake256/not_upscaled/{fake_dir}/{src}_to_{tgt}.png",
                    "label": 1,
                    "attack": attack,
                    "family": family,
                    "source_id": src,
                    "target_id": tgt,
                    "subject_group": "",
                    "split": "",
                    "pair_id": "",
                    "is_paired_real": False,
                    "paired_real_path": "",
                }
            )
            rows.append(
                {
                    "path": f"data/real_256/{real_dir}/{tgt}.png",
                    "label": 0,
                    "attack": attack,
                    "family": family,
                    "source_id": "",
                    "target_id": tgt,
                    "subject_group": "",
                    "split": "",
                    "pair_id": "",
                    "is_paired_real": False,
                    "paired_real_path": "",
                }
            )
    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


def _write_synthetic_feature_cache(
    df: pd.DataFrame,
    features_dir: Path,
    backbone: str,
    subset_tag: str,
    degradation: str,
    feats: np.ndarray,
) -> tuple[Path, Path]:
    """Write a Step 2.2-compatible .npy + _meta.json cache entry for fast s04 tests."""
    features_dir.mkdir(parents=True, exist_ok=True)
    npy_path, meta_path = feature_cache_paths(features_dir, backbone, subset_tag, degradation)
    feats_norm = l2_normalize_numpy(feats).astype(np.float16)
    np.save(npy_path, feats_norm)
    meta = {
        "backbone": backbone,
        "subset_tag": subset_tag,
        "degradation": degradation,
        "feature_dim": int(feats_norm.shape[1]),
        "num_images": len(df),
        "done": len(df),
        "complete": True,
        "save_dtype": "float16",
        "compute_dtype": "float32",
        "device": "cpu",
        "signature": compute_manifest_signature(df, backbone_name=backbone, degradation=degradation),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return npy_path, meta_path


# ---------------------------------------------------------------------------
# 1) Shared Cross-Generator Metrics (src/deepfake_gen/utils/metrics.py)
# ---------------------------------------------------------------------------


def test_metrics_perfect_imperfect_val_threshold_and_single_class_errors() -> None:
    # 1a. Perfect separation -> AUROC = 1.0, AP = 1.0, D_EER_pct = 0.0
    y_perf = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    s_perf = np.array([-2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0])
    m_perf = compute_detection_metrics(y_perf, s_perf)
    assert m_perf["AUROC"] == pytest.approx(1.0)
    assert m_perf["AP"] == pytest.approx(1.0)
    assert m_perf["D_EER_pct"] == pytest.approx(0.0)
    assert m_perf["Err_pct"] == pytest.approx(0.0)
    assert m_perf["FPR_pct"] == pytest.approx(0.0)
    assert m_perf["FNR_pct"] == pytest.approx(0.0)
    assert m_perf["BPCER_pct"] == pytest.approx(m_perf["FPR_pct"])
    assert m_perf["APCER_pct"] == pytest.approx(m_perf["FNR_pct"])
    assert m_perf["Acc_pct"] == pytest.approx(100.0)
    assert m_perf["Balanced_Acc_pct"] == pytest.approx(100.0)

    # 1b. Imperfect / overlapping scores + strict val-calibrated fixed threshold
    y_val = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    s_val = np.array([-1.0, -0.6, -0.2, 0.1, 0.4, -0.1, 0.2, 0.5, 0.8, 1.2])
    val_eer_pct, thr_val = calibrate_eer_threshold(y_val, s_val)
    assert 0.0 < val_eer_pct < 50.0
    assert np.isfinite(thr_val)

    # Shifted unseen test distribution where fixed thr_val reveals high FNR (APCER)
    y_test = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    s_test = np.array([-0.8, -0.5, -0.2, 0.3, -0.4, -0.1, 0.1, 0.9])
    m_fixed = compute_detection_metrics(y_test, s_test, threshold=thr_val)
    assert 0.0 < m_fixed["AUROC"] < 1.0
    assert 0.0 < m_fixed["AP"] < 1.0
    assert m_fixed["D_EER_pct"] > 0.0
    assert m_fixed["threshold"] == pytest.approx(thr_val)

    # Manually check fixed-threshold confusion rates at thr_val
    preds = (s_test >= thr_val).astype(np.int64)
    exp_fpr = float(np.mean(preds[y_test == 0] == 1)) * 100.0
    exp_fnr = float(np.mean(preds[y_test == 1] == 0)) * 100.0
    exp_err = float(np.mean(preds != y_test)) * 100.0
    assert m_fixed["FPR_pct"] == pytest.approx(exp_fpr)
    assert m_fixed["BPCER_pct"] == pytest.approx(exp_fpr)
    assert m_fixed["FNR_pct"] == pytest.approx(exp_fnr)
    assert m_fixed["APCER_pct"] == pytest.approx(exp_fnr)
    assert m_fixed["Err_pct"] == pytest.approx(exp_err)

    # Changing fixed threshold must NOT alter threshold-free metrics (AUROC, AP, D_EER_pct)
    m_high_thr = compute_detection_metrics(y_test, s_test, threshold=0.5)
    assert m_high_thr["AUROC"] == pytest.approx(m_fixed["AUROC"])
    assert m_high_thr["AP"] == pytest.approx(m_fixed["AP"])
    assert m_high_thr["D_EER_pct"] == pytest.approx(m_fixed["D_EER_pct"])
    assert m_high_thr["FPR_pct"] == pytest.approx(0.0)
    assert m_high_thr["FNR_pct"] == pytest.approx(75.0)
    assert m_high_thr["APCER_pct"] == pytest.approx(75.0)
    assert m_high_thr["BPCER_pct"] == pytest.approx(0.0)

    # Summary helper
    summary = summarize_metric_rows([m_perf, m_fixed])
    assert summary["AUROC_mean"] == pytest.approx(0.5 * (m_perf["AUROC"] + m_fixed["AUROC"]))
    assert summary["AUROC_std"] >= 0.0

    # 1c. Single-class & invalid inputs raise ValueError
    with pytest.raises(ValueError, match="both classes"):
        compute_detection_metrics([0, 0, 0], [0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="both classes"):
        calibrate_eer_threshold([1, 1, 1], [0.5, 0.6, 0.7])
    with pytest.raises(ValueError, match="same length"):
        compute_detection_metrics([0, 1], [0.5])
    with pytest.raises(ValueError, match="NaN|infinite"):
        compute_detection_metrics([0, 1], [0.1, float("nan")])


# ---------------------------------------------------------------------------
# 2) Config YAML & s01 Vision Backbone Loader
# ---------------------------------------------------------------------------


def test_config_yaml_and_s01_backbone_specs_and_dummy_cpu() -> None:
    cfg = load_yaml_config("configs/exp_ojha_baseline.yaml")
    assert cfg["experiment"]["name"] == "step02_ojha_baselines"
    assert cfg["backbones"]["clip_vit_l14"]["feature_dim"] == 1024
    assert cfg["backbones"]["clip_vit_l14"]["pre_projection_cls"] is True
    assert cfg["backbones"]["dinov2_vit_l14"]["feature_dim"] == 1024
    assert cfg["backbones"]["dinov2_vit_l14"]["image_size"] == 224
    assert cfg["classifiers"]["cosine_knn"]["k_values"] == [1, 3, 5, 9]
    assert "clean" in cfg["extraction"]["degradations"]
    assert "jpeg_q40" in cfg["extraction"]["degradations"]

    # Specs for all 3 backbones
    assert set(BACKBONE_SPECS.keys()) == {"clip_vit_l14", "dinov2_vit_l14", "dummy_cpu"}
    for name in ("clip_vit_l14", "dinov2_vit_l14", "dummy_cpu"):
        spec = get_backbone_spec(name)
        assert spec.name == name
        assert spec.feature_dim == 1024
        assert spec.image_size == 224

    with pytest.raises(ValueError, match="Unknown backbone"):
        get_backbone_spec("nonexistent_vit")

    # DummyCPUBackbone: deterministic unit-norm (B, 1024) outputs
    bb_a = load_vision_backbone("dummy_cpu", device="cpu")
    bb_b = load_vision_backbone("dummy_cpu", device="cpu")
    assert isinstance(bb_a, DummyCPUBackbone)
    assert bb_a.feature_dim == 1024

    rng = np.random.default_rng(7)
    batch = rng.standard_normal((4, 3, 224, 224)).astype(np.float32)
    feats_a = bb_a.extract_features(batch, l2_normalize=True)
    feats_b = bb_b.extract_features(batch, l2_normalize=True)

    assert feats_a.shape == (4, 1024)
    assert feats_a.dtype == np.float32
    np.testing.assert_allclose(feats_a, feats_b, atol=0.0)
    norms = np.linalg.norm(feats_a, axis=-1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)

    # Single 3D image input works and produces distinct vectors for distinct images
    single = bb_a.extract_features(batch[0], l2_normalize=True)
    assert single.shape == (1, 1024)
    np.testing.assert_allclose(single[0], feats_a[0], atol=1e-6)
    assert not np.allclose(feats_a[0], feats_a[1])


# ---------------------------------------------------------------------------
# 3) s02 Frozen Feature Extraction, Cache Hit & Dry-Run
# ---------------------------------------------------------------------------


def test_s02_extract_clean_jpeg_cache_hit_and_dry_run(tmp_path: Path) -> None:
    fake_root, real_root = _create_tiny_hqreenact_on_disk(tmp_path, n_per_attack=6, size=64)
    catalog = scan_hqreenact(fake_root=fake_root, real_root=real_root)
    subset_df, _ = build_subset_manifest(
        subset="fast_debug",
        catalog=catalog,
        n_fake_per_attack=6,
        n_real_per_attack=6,
        seed=42,
    )
    manifest_csv = save_manifest(subset_df, tmp_path / "hqreenact_fast_debug_manifest.csv")
    n_expected = len(subset_df)  # 6 attacks * 12 = 72 images
    assert n_expected == 72

    feats_dir = tmp_path / "features"

    # Extract clean features
    res_clean = extract_features_to_cache(
        manifest=manifest_csv,
        backbone_name="dummy_cpu",
        output_dir=feats_dir,
        subset_tag="fast_debug",
        degradation="clean",
        batch_size=16,
        device="cpu",
        save_dtype="float16",
        show_progress=False,
    )
    assert res_clean["status"] == "extracted"
    assert Path(res_clean["npy_path"]).is_file()
    assert Path(res_clean["meta_path"]).is_file()

    meta_clean = json.loads(Path(res_clean["meta_path"]).read_text(encoding="utf-8"))
    assert meta_clean["complete"] is True
    assert meta_clean["done"] == n_expected
    assert meta_clean["feature_dim"] == 1024

    clean_feats, loaded_meta = load_cached_features(
        res_clean["npy_path"],
        res_clean["meta_path"],
        expected_signature=meta_clean["signature"],
    )
    assert clean_feats.shape == (n_expected, 1024)
    assert loaded_meta["degradation"] == "clean"
    np.testing.assert_allclose(np.linalg.norm(clean_feats, axis=-1), 1.0, atol=1e-2)

    # Second call -> immediate cache hit
    res_hit = extract_features_to_cache(
        manifest=manifest_csv,
        backbone_name="dummy_cpu",
        output_dir=feats_dir,
        subset_tag="fast_debug",
        degradation="clean",
        batch_size=16,
        device="cpu",
        show_progress=False,
    )
    assert res_hit["status"] == "cache_hit"
    assert res_hit["elapsed_s"] == 0.0

    # Extract jpeg_q40 features
    res_jpeg = extract_features_to_cache(
        manifest=manifest_csv,
        backbone_name="dummy_cpu",
        output_dir=feats_dir,
        subset_tag="fast_debug",
        degradation="jpeg_q40",
        batch_size=16,
        device="cpu",
        save_dtype="float16",
        show_progress=False,
    )
    assert res_jpeg["status"] == "extracted"
    jpeg_feats, meta_jpeg = load_cached_features(res_jpeg["npy_path"], res_jpeg["meta_path"])
    assert jpeg_feats.shape == (n_expected, 1024)
    assert meta_jpeg["degradation"] == "jpeg_q40"
    np.testing.assert_allclose(np.linalg.norm(jpeg_feats, axis=-1), 1.0, atol=1e-2)
    assert not np.allclose(clean_feats, jpeg_feats, atol=1e-4)

    # Dry-run via CLI (--dry-run --max-batches 2) must write NOTHING
    dry_dir = tmp_path / "dry_run_features"
    s02_main(
        [
            "--manifest",
            str(manifest_csv),
            "--backbone",
            "dummy_cpu",
            "--subset-tag",
            "fast_debug",
            "--degradation",
            "clean",
            "--output-dir",
            str(dry_dir),
            "--batch-size",
            "8",
            "--device",
            "cpu",
            "--dry-run",
            "--max-batches",
            "2",
        ]
    )
    assert not dry_dir.exists() or list(dry_dir.iterdir()) == []


# ---------------------------------------------------------------------------
# 4) s03 Cosine k-NN & Linear Probe Classifiers
# ---------------------------------------------------------------------------


def test_s03_cosine_knn_and_linear_probe_calibration() -> None:
    rng = np.random.default_rng(1234)
    dim = 1024
    signal = rng.standard_normal(dim).astype(np.float32)
    signal /= np.linalg.norm(signal)

    noise_scale = 0.50 / np.sqrt(dim)

    def _make_cluster(n_per_class: int, offset: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        x_real = rng.standard_normal((n_per_class, dim)).astype(np.float32) * noise_scale - 0.85 * signal
        x_fake = rng.standard_normal((n_per_class, dim)).astype(np.float32) * noise_scale + (0.85 + offset) * signal
        X = l2_normalize_numpy(np.vstack([x_real, x_fake]))
        y = np.concatenate([np.zeros(n_per_class, dtype=np.int64), np.ones(n_per_class, dtype=np.int64)])
        return X, y

    X_train, y_train = _make_cluster(60, offset=0.0)
    X_val, y_val = _make_cluster(40, offset=0.05)
    X_test, y_test = _make_cluster(50, offset=-0.05)

    # CosineKNNClassifier across k=1,3,5,9 and BOTH scoring modes (with small chunk_size)
    for mode in ("class_margin", "global_vote"):
        for k in (1, 3, 5, 9):
            clf = CosineKNNClassifier(k=k, scoring_mode=mode, chunk_size=17)
            m = evaluate_classifier_on_fold(clf, X_train, y_train, X_val, y_val, X_test, y_test)
            assert m["AUROC"] > 0.98, f"Low AUROC for k={k}, mode={mode}: {m['AUROC']}"
            assert m["AP"] > 0.98
            assert m["best_C"] is None

            # Verify thr_val matches strict validation-split EER threshold
            val_scores = clf.predict_scores(X_val)
            _, expected_thr = calibrate_eer_threshold(y_val, val_scores)
            assert m["thr_val"] == pytest.approx(expected_thr)

            # Verify test Err_pct / FPR_pct / FNR_pct come from frozen thr_val
            test_scores = clf.predict_scores(X_test)
            recheck = compute_detection_metrics(y_test, test_scores, threshold=expected_thr)
            assert m["Err_pct"] == pytest.approx(recheck["Err_pct"])
            assert m["FPR_pct"] == pytest.approx(recheck["FPR_pct"])
            assert m["FNR_pct"] == pytest.approx(recheck["FNR_pct"])

    # Clamping when k > n_class must not crash
    tiny_knn = CosineKNNClassifier(k=25, scoring_mode="class_margin")
    tiny_knn.fit(X_train[:10:2].tolist() + X_train[-5:].tolist(), [0] * 5 + [1] * 5)
    assert tiny_knn.predict_scores(X_test[:6]).shape == (6,)

    # LinearProbeClassifier: high AUROC + strict val-only best_C & thr_val selection
    c_grid = (0.01, 0.1, 1.0, 10.0, 100.0)
    lp = LinearProbeClassifier(c_grid=c_grid, max_iter=1000, seed=42)
    m_lp = evaluate_classifier_on_fold(lp, X_train, y_train, X_val, y_val, X_test, y_test)
    assert m_lp["AUROC"] > 0.99
    assert m_lp["best_C"] in c_grid
    assert set(lp.val_c_scores.keys()) == set(c_grid)

    # Confirm best_C is the first (smallest C) maximizer of validation AUROC
    max_val_auc = max(lp.val_c_scores.values())
    expected_best_c = next(c for c in c_grid if lp.val_c_scores[c] == max_val_auc)
    assert lp.best_C == pytest.approx(expected_best_c)
    assert m_lp["best_C"] == pytest.approx(expected_best_c)

    # Confirm thr_val matches validation split calibration strictly
    _, expected_lp_thr = calibrate_eer_threshold(y_val, lp.predict_scores(X_val))
    assert m_lp["thr_val"] == pytest.approx(expected_lp_thr)


# ---------------------------------------------------------------------------
# 5) s04 Cross-Generator Protocols, Degradation Robustness & Summary Markdown
# ---------------------------------------------------------------------------


def test_s04_end_to_end_protocols_degradation_and_summary(tmp_path: Path) -> None:
    catalog = _make_synthetic_catalog(n_per_attack=20)
    subset_df, _ = build_subset_manifest(
        subset="fast_debug",
        catalog=catalog,
        n_fake_per_attack=20,
        n_real_per_attack=20,
        seed=42,
    )
    manifest_csv = save_manifest(subset_df, tmp_path / "hqreenact_fast_debug_zero_leakage_manifest.csv")

    # Build separable 1024-d clean features + slightly noisier jpeg_q40 features
    rng = np.random.default_rng(99)
    n_rows, dim = len(subset_df), 1024
    signal = rng.standard_normal(dim).astype(np.float32)
    signal /= np.linalg.norm(signal)
    signed_y = (2.0 * subset_df["label"].to_numpy(dtype=np.float32) - 1.0)[:, None]

    noise_scale = 0.60 / np.sqrt(dim)
    clean_feats = l2_normalize_numpy(
        rng.standard_normal((n_rows, dim)).astype(np.float32) * noise_scale + 0.80 * signed_y * signal[None, :]
    )
    jpeg_feats = l2_normalize_numpy(
        clean_feats + rng.standard_normal((n_rows, dim)).astype(np.float32) * (0.50 / np.sqrt(dim))
    )

    feats_dir = tmp_path / "features"
    _write_synthetic_feature_cache(subset_df, feats_dir, "dummy_cpu", "fast_debug", "clean", clean_feats)
    _write_synthetic_feature_cache(subset_df, feats_dir, "dummy_cpu", "fast_debug", "jpeg_q40", jpeg_feats)

    out_parent = tmp_path / "results"
    res = run_ojha_protocol_evaluation(
        manifest_path=manifest_csv,
        features_dir=feats_dir,
        backbone="dummy_cpu",
        subset_tag="fast_debug",
        output_dir=out_parent,
        config_path="configs/exp_ojha_baseline.yaml",
        save_plots=False,
        seed=42,
    )

    assert res["degradations"] == ["clean", "jpeg_q40"]
    expected_clfs = ["cosine_knn_k1", "cosine_knn_k3", "cosine_knn_k5", "cosine_knn_k9", "linear_probe"]
    n_clfs = len(expected_clfs)

    # Exact CSV existence & row counts
    df_1to5 = pd.read_csv(res["paths"]["one_to_five_csv"])
    df_loao = pd.read_csv(res["paths"]["nested_loao_csv"])
    df_cf = pd.read_csv(res["paths"]["cross_family_csv"])
    assert res["paths"]["degradation_csv"] is not None
    df_deg = pd.read_csv(res["paths"]["degradation_csv"])

    assert len(df_1to5) == 36 * n_clfs
    assert len(df_loao) == 6 * n_clfs
    assert len(df_cf) == 2 * n_clfs
    assert len(df_deg) == (6 + 2) * 2 * n_clfs  # (nested_loao + cross_family) x (clean + jpeg_q40)

    for clf in expected_clfs:
        sub_1to5 = df_1to5[df_1to5["classifier"] == clf]
        assert len(sub_1to5) == 36
        assert int(sub_1to5["is_unseen"].sum()) == 30
        assert int((~sub_1to5["is_unseen"]).sum()) == 6

        sub_loao = df_loao[df_loao["classifier"] == clf]
        assert len(sub_loao) == 6
        assert sub_loao["AUROC"].mean() > 0.90

        sub_cf = df_cf[df_cf["classifier"] == clf]
        assert len(sub_cf) == 2
        assert set(sub_cf["fold_name"]) == {"warping_to_latent", "latent_to_warping"}

    # Verify degradation sweep keeps frozen clean thr_val identical between clean and jpeg_q40
    deg_clean = df_deg[df_deg["degradation"] == "clean"].sort_values(
        ["protocol", "fold_name", "classifier"]
    )
    deg_jpeg = df_deg[df_deg["degradation"] == "jpeg_q40"].sort_values(
        ["protocol", "fold_name", "classifier"]
    )
    np.testing.assert_allclose(
        deg_clean["thr_val"].to_numpy(), deg_jpeg["thr_val"].to_numpy(), atol=1e-12
    )

    # Summary Markdown written cleanly with all key sections
    summary_md_path = res["paths"]["summary_md"]
    assert summary_md_path.is_file()
    md_text = summary_md_path.read_text(encoding="utf-8")
    for required_token in (
        "dummy_cpu",
        "6x6",
        "Nested LOAO",
        "HyperReenact",
        "LIA",
        "Cross-Family",
        "Degradation Robustness",
        "jpeg_q40",
        "linear_probe",
        "cosine_knn_k5",
    ):
        assert required_token in md_text

    # Lazy package exports (__init__.py)
    for sym in step02_pkg.__all__:
        assert getattr(step02_pkg, sym) is not None


# ---------------------------------------------------------------------------
# 6) Pipeline Runner, Colab Notebook Golden Rules, -W error & run_step02.py
# ---------------------------------------------------------------------------


def test_step02_runner_order_dry_run_and_colab_notebook_rules(tmp_path: Path, capsys) -> None:
    # 6a. Command ordering: s01 -> s02 -> s04
    args = parse_step02_runner_args(
        [
            "--subset",
            "fast_debug",
            "--backbones",
            "dummy_cpu",
            "--degradations",
            "clean",
            "jpeg_q40",
            "--runs-dir",
            str(tmp_path / "runs"),
            "--dry-run",
        ]
    )
    steps, outputs = build_step02_commands(args)
    modules = [cmd[2] for _, cmd in steps]
    assert modules == [
        "deepfake_gen.step02_ojha_baselines.s01_vision_backbone_loader",
        "deepfake_gen.step02_ojha_baselines.s02_extract_frozen_vit_features",
        "deepfake_gen.step02_ojha_baselines.s02_extract_frozen_vit_features",
        "deepfake_gen.step02_ojha_baselines.s04_evaluate_ojha_cross_generator_protocols",
    ]
    assert outputs["summary_md_dummy_cpu"] == tmp_path / "runs" / "results" / "dummy_cpu" / "ojha_step02_summary.md"

    # --skip-extract emits ONLY s04
    args_skip = parse_step02_runner_args(
        [
            "--subset",
            "fast_debug",
            "--backbones",
            "dummy_cpu",
            "--skip-extract",
            "--runs-dir",
            str(tmp_path / "runs"),
            "--dry-run",
        ]
    )
    steps_skip, _ = build_step02_commands(args_skip)
    assert [cmd[2] for _, cmd in steps_skip] == [
        "deepfake_gen.step02_ojha_baselines.s04_evaluate_ojha_cross_generator_protocols"
    ]

    # 6b. --dry-run prints Colab GPU warnings cleanly for real ViT backbones on CPU
    run_step02_pipeline_main(
        [
            "--subset",
            "dev",
            "--backbones",
            "clip_vit_l14",
            "--degradations",
            "clean",
            "--device",
            "cpu",
            "--runs-dir",
            str(tmp_path / "runs"),
            "--dry-run",
        ]
    )
    out = capsys.readouterr().out
    assert "[DRY RUN]" in out
    assert "COLAB PRO GPU" in out
    assert "02_step02_ojha_baselines_no_tar.ipynb" in out

    # 6c. Colab notebook Golden Rules (<= 5 cells, valid nbformat JSON & AST, zero .tar)
    nb_path = resolve_repo_root() / "colab" / "02_step02_ojha_baselines_no_tar.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list)
    assert 1 <= len(nb["cells"]) <= 5

    full_source = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "LouisDple/GAN-deepfake-classification" in full_source
    assert "run_step02_ojha_baselines_pipeline" in full_source

    non_comment_lines = [
        line
        for cell in nb["cells"]
        for line in cell["source"]
        if not line.lstrip().startswith("#")
    ]
    non_comment_code = "".join(non_comment_lines)
    assert ".tar" not in non_comment_code
    assert "tarfile" not in non_comment_code
    assert '"tar"' not in non_comment_code

    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            py_lines = [line for line in cell["source"] if not line.lstrip().startswith("!")]
            ast.parse("".join(py_lines))


def test_step02_cli_modules_zero_warnings_and_system_python_entrypoint(tmp_path: Path) -> None:
    repo_root = resolve_repo_root()

    # Create tiny manifest + dummy_cpu caches for -W error CLI checks on s02 and s04
    fake_root, real_root = _create_tiny_hqreenact_on_disk(tmp_path, n_per_attack=14, size=32)
    catalog = scan_hqreenact(fake_root=fake_root, real_root=real_root)
    subset_df, _ = build_subset_manifest(
        subset="fast_debug",
        catalog=catalog,
        n_fake_per_attack=14,
        n_real_per_attack=14,
        seed=42,
    )
    manifest_csv = save_manifest(subset_df, tmp_path / "hqreenact_fast_debug_zero_leakage_manifest.csv")
    feats_dir = tmp_path / "features"
    results_dir = tmp_path / "results"

    cli_checks = [
        # s01
        [
            sys.executable,
            "-W",
            "error",
            "-m",
            "deepfake_gen.step02_ojha_baselines.s01_vision_backbone_loader",
            "--backbone",
            "dummy_cpu",
            "--device",
            "cpu",
        ],
        # s02 (dry-run)
        [
            sys.executable,
            "-W",
            "error",
            "-m",
            "deepfake_gen.step02_ojha_baselines.s02_extract_frozen_vit_features",
            "--manifest",
            str(manifest_csv),
            "--backbone",
            "dummy_cpu",
            "--subset-tag",
            "fast_debug",
            "--degradation",
            "clean",
            "--output-dir",
            str(feats_dir),
            "--device",
            "cpu",
            "--dry-run",
            "--max-batches",
            "2",
        ],
        # s03 (standalone synthetic demo)
        [
            sys.executable,
            "-W",
            "error",
            "-m",
            "deepfake_gen.step02_ojha_baselines.s03_ojha_cosine_knn_and_linear_probe",
            "--k-values",
            "1,3,5",
        ],
        # s04 (--help verifies module import + argparse under -W error; full s04 also tested below)
        [
            sys.executable,
            "-W",
            "error",
            "-m",
            "deepfake_gen.step02_ojha_baselines.s04_evaluate_ojha_cross_generator_protocols",
            "--help",
        ],
        # master runner (--dry-run)
        [
            sys.executable,
            "-W",
            "error",
            "-m",
            "deepfake_gen.step02_ojha_baselines.run_step02_ojha_baselines_pipeline",
            "--backbones",
            "dummy_cpu",
            "--subset",
            "fast_debug",
            "--degradations",
            "clean",
            "--runs-dir",
            str(tmp_path / "runner_dry"),
            "--dry-run",
        ],
    ]

    for cmd in cli_checks:
        proc = subprocess.run(
            cmd,
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (
            f"CLI check failed with -W error: {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    # Also run s04 end-to-end via CLI under -W error on cached dummy_cpu features
    rng = np.random.default_rng(11)
    synth_feats = l2_normalize_numpy(rng.standard_normal((len(subset_df), 1024)).astype(np.float32))
    _write_synthetic_feature_cache(subset_df, feats_dir, "dummy_cpu", "fast_debug", "clean", synth_feats)
    proc_s04 = subprocess.run(
        [
            sys.executable,
            "-W",
            "error",
            "-m",
            "deepfake_gen.step02_ojha_baselines.s04_evaluate_ojha_cross_generator_protocols",
            "--manifest",
            str(manifest_csv),
            "--features-dir",
            str(feats_dir),
            "--backbone",
            "dummy_cpu",
            "--subset-tag",
            "fast_debug",
            "--output-dir",
            str(results_dir),
            "--no-plots",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_s04.returncode == 0, (
        f"s04 CLI failed under -W error:\nSTDOUT:\n{proc_s04.stdout}\nSTDERR:\n{proc_s04.stderr}"
    )
    assert (results_dir / "dummy_cpu" / "ojha_step02_summary.md").is_file()

    # End-to-end /usr/bin/python3 run_step02.py without activating .venv
    sys_py = Path("/usr/bin/python3")
    if sys_py.is_file():
        clean_env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH")}
        proc_entry = subprocess.run(
            [
                str(sys_py),
                str(repo_root / "run_step02.py"),
                "--backbones",
                "dummy_cpu",
                "--subset",
                "fast_debug",
                "--dry-run",
            ],
            cwd=str(repo_root),
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_entry.returncode == 0, (
            f"/usr/bin/python3 run_step02.py failed:\nSTDOUT:\n{proc_entry.stdout}\nSTDERR:\n{proc_entry.stderr}"
        )
        assert "[DRY RUN]" in proc_entry.stdout
