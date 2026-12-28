"""Step 6.1 — Exact BIOSIG 2026 Frozen Classifiers (RBF-SVC / RF-1000T) & Naive Classic CNN Baseline.

================================================================================
PURPOSE IN STEP 6 (CONTROLLED ABLATIONS & EXTERNAL BENCHMARK)
================================================================================
Provides the two foundational baselines missing from Steps 2–5 so every paper
improvement can be measured without confounding variables:

  1. **BIOSIG-Exact Frozen Classifiers (``run_biosig_exact_classifiers`` — LOCAL CPU < 1 min!):**
     Reuses Step 2's already-cached ``12,000 x 1024`` frozen ``CLIP ViT-L/14`` and
     ``DINOv2 ViT-L/14`` embeddings (``runs/step02_ojha_baselines/features/*.npy``) to
     fit the **exact classifiers from Facereenactment_Dataset.pdf (BIOSIG 2026, Tables 2–3)**:
       - ``biosig_rbf_svc`` (RBF-kernel SVC, ``C`` selected strictly on unseen ``val`` AUROC)
       - ``biosig_rf_1000t`` (Random Forest, 1000 trees)
       - Plus exports Step 2's ``ojha_linear_probe`` and ``ojha_cosine_knn_k9`` as
         ``.joblib`` bundles (with frozen ``thr_val``) so Step 6.3 can evaluate ALL
         frozen classifiers zero-shot on the external DF40 Tier 5 benchmark!
     Evaluates:
       - ``one_to_five`` In-Domain Diagonal (``train == test``, closest match to Paper Exp 2)
       - ``cross_family`` clean + all cached Sec. 4.6 degradations (frozen clean ``thr_val``)
  2. **Baseline 0 — Naive Classic CNN (``train_and_eval_naive_cnn_protocol`` — COLAB PRO GPU):**
     Trains a standard supervised ``ResNet-50`` (ImageNet-pretrained, full fine-tuning,
     raw ``256x256`` images, ZERO face crop, ZERO augmentations, standard CrossEntropy)
     on the exact same zero-leakage ``cross_family`` split. Demonstrates the classic
     pre-foundation-model baseline: near-0% clean D-EER via low-level shortcuts, severe
     collapse under JPEG compression and external cross-dataset transfer.
     Supports ``arch="dummy_cpu"`` for instant zero-PyTorch local CPU unit testing.

================================================================================
HOW TO EXECUTE IN YOUR UBUNTU TERMINAL
================================================================================
1. Run BIOSIG-exact RBF-SVC & RF-1000T on already-cached Step 2 features (LOCAL CPU):
     .venv/bin/python -m deepfake_gen.step06_ablations_and_external_eval.s01_biosig_classifiers_and_naive_cnn --mode biosig --manifest runs/step01_data_preparation/manifests/hqreenact_dev_zero_leakage_manifest.csv

2. Run Naive ResNet-50 Baseline 0 on Google Colab Pro GPU:
     python3 -m deepfake_gen.step06_ablations_and_external_eval.s01_biosig_classifiers_and_naive_cnn --mode cnn --arch resnet50 --manifest /content/manifest_colab.csv --root-dir /content --device cuda
"""

from __future__ import annotations

import argparse
import contextlib
import json
import pickle
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from deepfake_gen.step01_data_preparation.s01_build_zero_leakage_manifest_and_protocols import (
    apply_protocol_fold,
    get_attack_eval_mask,
    get_fold_masks,
    get_protocol_folds,
    load_manifest,
)
from deepfake_gen.step01_data_preparation.s02_augmentations_and_degradation_suite import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    get_eval_degradation,
)
from deepfake_gen.step01_data_preparation.s04_pytorch_dataset_and_paired_batch_sampler import (
    HQReenactDataset,
)
from deepfake_gen.step02_ojha_baselines.s02_extract_frozen_vit_features import (
    feature_cache_paths,
)
from deepfake_gen.step02_ojha_baselines.s03_ojha_cosine_knn_and_linear_probe import (
    CosineKNNClassifier,
    LinearProbeClassifier,
    fit_and_calibrate_classifier,
)
from deepfake_gen.step03_gend_training.s03_train_gend_colab_trainer import (
    logits_to_fake_scores,
    resolve_protocol_fold,
    resolve_training_precision,
    select_stratified_indices,
)
from deepfake_gen.utils.io import load_yaml_config, resolve_repo_root, seed_everything
from deepfake_gen.utils.metrics import calibrate_eer_threshold, compute_detection_metrics

try:
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

DEFAULT_DEGRADATIONS: tuple[str, ...] = (
    "clean",
    "jpeg_q80",
    "jpeg_q60",
    "jpeg_q40",
    "blur_sigma_1",
    "blur_sigma_2",
    "resize_112",
    "resize_64",
)


# ==============================================================================
# 1. BIOSIG 2026 Exact Frozen Classifiers (RBF-SVC & Random Forest 1000T)
# ==============================================================================


class BiosigRBFSVCClassifier:
    """RBF-kernel SVC mirroring BIOSIG 2026 (Tables 2 & 3) with unseen-val C selection."""

    def __init__(
        self,
        c_grid: Sequence[float] = (0.1, 1.0, 10.0),
        gamma: str = "scale",
        seed: int = 42,
    ) -> None:
        self.c_grid = tuple(float(c) for c in c_grid)
        self.gamma = str(gamma)
        self.seed = int(seed)
        self.best_c: float | None = None
        self._clf: SVC | None = None

    @property
    def name(self) -> str:
        return "biosig_rbf_svc"

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "BiosigRBFSVCClassifier":
        X_tr = np.asarray(X_train, dtype=np.float32)
        y_tr = np.asarray(y_train, dtype=np.int64).ravel()

        if X_val is None or y_val is None or len(self.c_grid) == 1:
            c_val = self.c_grid[0]
            clf = SVC(kernel="rbf", C=c_val, gamma=self.gamma, random_state=self.seed)
            clf.fit(X_tr, y_tr)
            self._clf = clf
            self.best_c = float(c_val)
            return self

        X_va = np.asarray(X_val, dtype=np.float32)
        y_va = np.asarray(y_val, dtype=np.int64).ravel()
        best_key: tuple[float, float] | None = None
        best_clf: SVC | None = None
        best_c = self.c_grid[0]

        for c_val in self.c_grid:
            clf = SVC(kernel="rbf", C=c_val, gamma=self.gamma, random_state=self.seed)
            clf.fit(X_tr, y_tr)
            scores = clf.decision_function(X_va)
            m = compute_detection_metrics(y_va, scores, threshold=None)
            key = (round(float(m["AUROC"]), 8), -round(float(m["D_EER_pct"]), 8))
            if best_key is None or key > best_key:
                best_key = key
                best_clf = clf
                best_c = float(c_val)

        self._clf = best_clf
        self.best_c = best_c
        return self

    def predict_scores(self, X_eval: np.ndarray) -> np.ndarray:
        if self._clf is None:
            raise RuntimeError("BiosigRBFSVCClassifier must be fitted before predict_scores().")
        return np.asarray(
            self._clf.decision_function(np.asarray(X_eval, dtype=np.float32)),
            dtype=np.float64,
        )


class BiosigRandomForestClassifier:
    """Random Forest (1000T default) mirroring BIOSIG 2026 (Tables 2 & 3)."""

    def __init__(self, n_estimators: int = 1000, seed: int = 42, n_jobs: int = -1) -> None:
        self.n_estimators = int(n_estimators)
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)
        self._clf: RandomForestClassifier | None = None

    @property
    def name(self) -> str:
        return f"biosig_rf_{self.n_estimators}t"

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "BiosigRandomForestClassifier":
        del X_val, y_val
        clf = RandomForestClassifier(
            n_estimators=self.n_estimators,
            random_state=self.seed,
            n_jobs=self.n_jobs,
        )
        clf.fit(np.asarray(X_train, dtype=np.float32), np.asarray(y_train, dtype=np.int64).ravel())
        self._clf = clf
        return self

    def predict_scores(self, X_eval: np.ndarray) -> np.ndarray:
        if self._clf is None:
            raise RuntimeError("BiosigRandomForestClassifier must be fitted before predict_scores().")
        probs = self._clf.predict_proba(np.asarray(X_eval, dtype=np.float32))
        return np.asarray(probs[:, 1], dtype=np.float64)


def load_biosig_model_bundle(path: str | Path) -> dict[str, Any]:
    """Load a Step 6.1 ``.joblib`` model bundle safely even if saved from ``__main__``."""
    try:
        return joblib.load(path)
    except AttributeError:
        import sys

        main_mod = sys.modules.get("__main__")
        patched: list[str] = []
        for cls in (BiosigRBFSVCClassifier, BiosigRandomForestClassifier):
            if main_mod is not None and not hasattr(main_mod, cls.__name__):
                setattr(main_mod, cls.__name__, cls)
                patched.append(cls.__name__)
        try:
            bundle = joblib.load(path)
        finally:
            if main_mod is not None:
                for nm in patched:
                    delattr(main_mod, nm)
        return bundle


def score_biosig_model_bundle(bundle: dict[str, Any], X_eval: np.ndarray) -> np.ndarray:
    """Score features using either a wrapper classifier or raw scikit-learn estimator."""
    if "sklearn_estimator" in bundle and bundle["sklearn_estimator"] is not None:
        est = bundle["sklearn_estimator"]
        X_f = np.asarray(X_eval, dtype=np.float32)
        if hasattr(est, "decision_function"):
            return np.asarray(est.decision_function(X_f), dtype=np.float64)
        return np.asarray(est.predict_proba(X_f)[:, 1], dtype=np.float64)
    return np.asarray(bundle["classifier"].predict_scores(X_eval), dtype=np.float64)


def _fit_and_calibrate_any(
    clf: Any,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
) -> dict[str, Any]:
    """Fit any classifier (supporting unseen-val C selection) and calibrate EER threshold on val."""
    if isinstance(clf, (LinearProbeClassifier, BiosigRBFSVCClassifier)):
        clf.fit(X_tr, y_tr, X_val=X_va, y_val=y_va)
    else:
        clf.fit(X_tr, y_tr)
    val_scores = np.asarray(clf.predict_scores(X_va), dtype=np.float64)
    val_eer_pct, thr_val = calibrate_eer_threshold(y_va, val_scores)
    val_m = compute_detection_metrics(y_va, val_scores, threshold=thr_val)
    return {
        "val_AUROC": float(val_m["AUROC"]),
        "val_AP": float(val_m["AP"]),
        "val_D_EER_pct": float(val_eer_pct),
        "thr_val": float(thr_val),
        "val_scores": val_scores,
        "best_c": getattr(clf, "best_c", getattr(clf, "best_C", None)),
    }


def _load_cached_feature_matrix(
    features_dir: Path,
    backbone: str,
    subset_tag: str,
    degradation: str,
) -> np.ndarray | None:
    npy_p, _ = feature_cache_paths(features_dir, backbone, subset_tag, degradation)
    if not npy_p.is_file():
        return None
    return np.asarray(np.load(npy_p), dtype=np.float32)


def run_biosig_exact_classifiers(
    manifest: pd.DataFrame | str | Path,
    features_dir: str | Path,
    output_dir: str | Path,
    backbones: Sequence[str] = ("clip_vit_l14", "dinov2_vit_l14"),
    subset_tag: str = "dev",
    svc_c_grid: Sequence[float] = (0.1, 1.0, 10.0),
    rf_n_estimators: int = 1000,
    knn_k: int = 9,
    degradations: Sequence[str] = DEFAULT_DEGRADATIONS,
    datasets_config: str | Path = "configs/datasets.yaml",
    real_policy: Literal["matched_attack", "all_split"] = "matched_attack",
    evaluate_in_domain: bool = True,
    resume: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit & evaluate exact BIOSIG 2026 RBF-SVC / RF-1000T (+ export Step 2 LP & kNN) on cached features."""
    seed_everything(seed)
    out_dir = Path(output_dir)
    models_dir = out_dir / "biosig_models"
    p_cf = out_dir / "biosig_classifiers_cross_family_results.csv"
    p_deg = out_dir / "biosig_classifiers_degradation_robustness.csv"
    p_indom = out_dir / "biosig_classifiers_in_domain_results.csv"
    p_json = out_dir / "biosig_classifiers_summary.json"

    if (
        resume
        and p_cf.is_file()
        and p_deg.is_file()
        and p_indom.is_file()
        and p_json.is_file()
    ):
        joblib_files = sorted(models_dir.glob("*.joblib"))
        if len(joblib_files) >= len(backbones) * 2 * 4:
            # Verify saved .joblib models can actually be unpickled & scored in THIS
            # Python / scikit-learn / numpy environment (e.g. laptop sklearn 1.10 vs Colab 1.6).
            probe_ok = True
            probe_err = ""
            try:
                for jp in joblib_files:
                    b_test = load_biosig_model_bundle(jp)
                    est = b_test.get("sklearn_estimator") or b_test.get("classifier")
                    n_feat = int(
                        getattr(est, "n_features_in_", 0)
                        or getattr(getattr(est, "_clf", None), "n_features_in_", 0)
                        or (est._X_train.shape[1] if hasattr(est, "_X_train") and getattr(est, "_X_train", None) is not None else 0)
                        or 1024
                    )
                    dummy_x = np.zeros((2, n_feat), dtype=np.float32)
                    _ = score_biosig_model_bundle(b_test, dummy_x)
            except Exception as exc:
                probe_ok = False
                probe_err = f"{type(exc).__name__}: {exc}"
            if probe_ok:
                print(
                    f"[Step 6.1 BIOSIG RESUME] Verified & reusing {len(joblib_files)} BIOSIG/Ojha models "
                    f"in {out_dir} (pass --no-resume to refit).",
                    flush=True,
                )
                return {
                    "cross_family_df": pd.read_csv(p_cf),
                    "degradation_df": pd.read_csv(p_deg),
                    "in_domain_df": pd.read_csv(p_indom),
                    "summary": json.loads(p_json.read_text(encoding="utf-8")),
                }
            print(
                f"[Step 6.1 BIOSIG WARN] Cached .joblib models in {models_dir} are incompatible with "
                f"this Python/scikit-learn environment ({probe_err}) -> refitting natively now...",
                flush=True,
            )

    df = manifest if isinstance(manifest, pd.DataFrame) else load_manifest(manifest)
    y_all = df["label"].to_numpy(dtype=np.int64)
    feat_root = Path(features_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    cf_folds = get_protocol_folds("cross_family", config_path=datasets_config)
    one_to_five_folds = get_protocol_folds("one_to_five", config_path=datasets_config)

    cf_rows: list[dict[str, Any]] = []
    deg_rows: list[dict[str, Any]] = []
    indom_rows: list[dict[str, Any]] = []
    saved_models: list[str] = []

    for bb in backbones:
        X_clean = _load_cached_feature_matrix(feat_root, str(bb), subset_tag, "clean")
        if X_clean is None:
            print(f"[Step 6.1 WARN] Clean feature cache missing for {bb} under {feat_root}; skipping.")
            continue
        if len(X_clean) != len(df):
            raise ValueError(
                f"Feature matrix length mismatch for {bb}: features={len(X_clean)} vs manifest={len(df)}."
            )

        # Load any available degradation feature caches once per backbone.
        deg_caches: dict[str, np.ndarray] = {"clean": X_clean}
        for deg in degradations:
            if deg == "clean":
                continue
            mat = _load_cached_feature_matrix(feat_root, str(bb), subset_tag, str(deg))
            if mat is not None and len(mat) == len(df):
                deg_caches[str(deg)] = mat

        # 1) Cross-family folds (train on clean, calibrate strictly on unseen LIA val, test clean + degradations)
        for fold in cf_folds:
            masks = get_fold_masks(df, fold, real_policy=real_policy)
            X_tr, y_tr = X_clean[masks["train"]], y_all[masks["train"]]
            X_va, y_va = X_clean[masks["val"]], y_all[masks["val"]]
            m_te = masks["test"]
            y_te = y_all[m_te]

            clf_specs: list[tuple[str, str, Any]] = [
                ("Step 6 BIOSIG", "BIOSIG RBF-SVC", BiosigRBFSVCClassifier(c_grid=svc_c_grid, seed=seed)),
                ("Step 6 BIOSIG", f"BIOSIG RF ({rf_n_estimators}T)", BiosigRandomForestClassifier(n_estimators=rf_n_estimators, seed=seed)),
                ("Step 2 Ojha (Exported)", "Setup 1: Ojha LP", LinearProbeClassifier(c_grid=(0.01, 0.1, 1.0, 10.0), seed=seed)),
                ("Step 2 Ojha (Exported)", f"Setup 2: Ojha (cosine_knn_k{knn_k})", CosineKNNClassifier(k=knn_k)),
            ]

            for stage_lbl, setup_lbl, clf in clf_specs:
                cal = _fit_and_calibrate_any(clf, X_tr, y_tr, X_va, y_va)
                val_scores = cal["val_scores"]
                val_mean = float(np.mean(val_scores))
                val_std = float(np.std(val_scores)) + 1e-8
                thr_val = float(cal["thr_val"])

                # Save portable bundle (store raw sklearn estimator for SVC/RF so joblib never depends on __main__!)
                bundle_path = models_dir / f"{bb}_{fold.fold_name}_{clf.name}.joblib"
                is_local_wrapper = isinstance(clf, (BiosigRBFSVCClassifier, BiosigRandomForestClassifier))
                joblib.dump(
                    {
                        "classifier": None if is_local_wrapper else clf,
                        "sklearn_estimator": clf._clf if is_local_wrapper else None,
                        "classifier_name": clf.name,
                        "stage": stage_lbl,
                        "setup": setup_lbl,
                        "backbone": str(bb),
                        "protocol": "cross_family",
                        "fold_name": fold.fold_name,
                        "train_attacks": list(fold.train_attacks),
                        "val_attacks": list(fold.val_attacks),
                        "test_attacks": list(fold.test_attacks),
                        "thr_val": thr_val,
                        "val_AUROC": float(cal["val_AUROC"]),
                        "val_AP": float(cal["val_AP"]),
                        "val_D_EER_pct": float(cal["val_D_EER_pct"]),
                        "val_score_mean": val_mean,
                        "val_score_std": val_std,
                        "face_crop": False,
                        "best_c": cal["best_c"],
                    },
                    bundle_path,
                )
                saved_models.append(bundle_path.as_posix())

                # Evaluate across clean + all cached Sec. 4.6 degradations under frozen clean thr_val.
                for deg_name, X_deg in deg_caches.items():
                    s_te = np.asarray(clf.predict_scores(X_deg[m_te]), dtype=np.float64)
                    m_te_dict = compute_detection_metrics(y_te, s_te, threshold=thr_val)
                    row_base = {
                        "stage": stage_lbl,
                        "setup": setup_lbl,
                        "classifier": clf.name,
                        "backbone": str(bb),
                        "protocol": "cross_family",
                        "fold_name": fold.fold_name,
                        "train_attacks": ",".join(fold.train_attacks),
                        "val_attacks": ",".join(fold.val_attacks),
                        "test_attack": ",".join(fold.test_attacks),
                        "is_unseen": True,
                        "degradation": deg_name,
                        "n_test": int(m_te.sum()),
                        **m_te_dict,
                        "val_AUROC": float(cal["val_AUROC"]),
                        "val_D_EER_pct": float(cal["val_D_EER_pct"]),
                        "thr_val": thr_val,
                        "best_c": getattr(clf, "best_c", float("nan")),
                    }
                    deg_rows.append(row_base)
                    if deg_name == "clean":
                        cf_rows.append(row_base)

        # 2) Closest match to BIOSIG 2026 Exp 2: In-Domain 1->5 Diagonal (train == test, 6 attacks)
        if evaluate_in_domain:
            for fold in one_to_five_folds:
                masks = get_fold_masks(df, fold, real_policy=real_policy)
                train_atk = fold.train_attacks[0]
                m_in_te = get_attack_eval_mask(df, attack=train_atk, split="test", real_policy=real_policy)
                if not masks["train"].any() or not masks["val"].any() or not m_in_te.any():
                    continue
                X_tr, y_tr = X_clean[masks["train"]], y_all[masks["train"]]
                X_va, y_va = X_clean[masks["val"]], y_all[masks["val"]]
                X_te, y_te = X_clean[m_in_te], y_all[m_in_te]

                for setup_lbl, clf in (
                    ("BIOSIG RBF-SVC", BiosigRBFSVCClassifier(c_grid=svc_c_grid, seed=seed)),
                    (f"BIOSIG RF ({rf_n_estimators}T)", BiosigRandomForestClassifier(n_estimators=rf_n_estimators, seed=seed)),
                ):
                    cal = _fit_and_calibrate_any(clf, X_tr, y_tr, X_va, y_va)
                    s_te = np.asarray(clf.predict_scores(X_te), dtype=np.float64)
                    m_te_dict = compute_detection_metrics(y_te, s_te, threshold=float(cal["thr_val"]))
                    indom_rows.append(
                        {
                            "stage": "Step 6 BIOSIG (In-Domain Diag)",
                            "setup": setup_lbl,
                            "classifier": clf.name,
                            "backbone": str(bb),
                            "protocol": "one_to_five_in_domain",
                            "fold_name": fold.fold_name,
                            "train_attack": train_atk,
                            "test_attack": train_atk,
                            "is_unseen": False,
                            "n_test": int(m_in_te.sum()),
                            **m_te_dict,
                            "val_AUROC": float(cal["val_AUROC"]),
                            "val_D_EER_pct": float(cal["val_D_EER_pct"]),
                            "thr_val": float(cal["thr_val"]),
                        }
                    )

    cf_df = pd.DataFrame(cf_rows)
    deg_df = pd.DataFrame(deg_rows)
    indom_df = pd.DataFrame(indom_rows)

    p_cf = out_dir / "biosig_classifiers_cross_family_results.csv"
    p_deg = out_dir / "biosig_classifiers_degradation_robustness.csv"
    p_indom = out_dir / "biosig_classifiers_in_domain_results.csv"
    p_json = out_dir / "biosig_classifiers_summary.json"

    cf_df.to_csv(p_cf, index=False)
    deg_df.to_csv(p_deg, index=False)
    indom_df.to_csv(p_indom, index=False)

    summary = {
        "backbones": list(backbones),
        "subset_tag": subset_tag,
        "rf_n_estimators": int(rf_n_estimators),
        "n_cross_family_rows": int(len(cf_df)),
        "n_degradation_rows": int(len(deg_df)),
        "n_in_domain_rows": int(len(indom_df)),
        "n_saved_models": len(saved_models),
        "artifacts": {
            "cross_family_csv": p_cf.as_posix(),
            "degradation_csv": p_deg.as_posix(),
            "in_domain_csv": p_indom.as_posix(),
            "models_dir": models_dir.as_posix(),
            "summary_json": p_json.as_posix(),
        },
    }
    p_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {
        "cross_family_df": cf_df,
        "degradation_df": deg_df,
        "in_domain_df": indom_df,
        "summary": summary,
    }


# ==============================================================================
# 2. Baseline 0 — Naive Classic CNN (ResNet-50 / DummyCPUCNN, Raw 256, No Aug)
# ==============================================================================


class DummyCPUCNNModel:
    """Pure-NumPy lightweight CNN mock for instant local CPU unit tests (zero PyTorch)."""

    def __init__(self, arch: str = "dummy_cpu", seed: int = 42) -> None:
        self.arch = str(arch)
        rng = np.random.default_rng(int(seed))
        self.in_dim = 12  # channel means, stds, spatial center/border stats
        self.weight = rng.normal(0.0, 0.1, size=(2, self.in_dim)).astype(np.float32)
        self.bias = np.zeros((2,), dtype=np.float32)

    def _extract_stats(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[None, ...]
        _, _, h, w = arr.shape
        ch_mean = arr.mean(axis=(2, 3))
        ch_std = arr.std(axis=(2, 3))
        c0, c1 = h // 4, max(h // 4 + 1, 3 * h // 4)
        w0, w1 = w // 4, max(w // 4 + 1, 3 * w // 4)
        cen_mean = arr[:, :, c0:c1, w0:w1].mean(axis=(2, 3))
        diff_mean = np.abs(arr[:, :, 1:, :] - arr[:, :, :-1, :]).mean(axis=(2, 3))
        return np.concatenate([ch_mean, ch_std, cen_mean, diff_mean], axis=1).astype(np.float32)

    def forward(self, x: np.ndarray) -> np.ndarray:
        feats = self._extract_stats(x)
        return (feats @ self.weight.T + self.bias[None, :]).astype(np.float32)

    def train_step(self, x: np.ndarray, y: np.ndarray, lr: float = 1e-2) -> float:
        feats = self._extract_stats(x)
        logits = feats @ self.weight.T + self.bias[None, :]
        shifted = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
        y_arr = np.asarray(y, dtype=np.int64).ravel()
        n = max(1, len(y_arr))
        loss = float(-np.mean(np.log(np.clip(probs[np.arange(n), y_arr], 1e-9, 1.0))))
        grad_logits = probs.copy()
        grad_logits[np.arange(n), y_arr] -= 1.0
        grad_logits /= float(n)
        self.weight -= float(lr) * (grad_logits.T @ feats).astype(np.float32)
        self.bias -= float(lr) * grad_logits.sum(axis=0).astype(np.float32)
        return loss

    def state_dict_cpu(self) -> dict[str, Any]:
        return {"weight": self.weight.copy(), "bias": self.bias.copy()}

    def load_state_dict_cpu(self, state: dict[str, Any]) -> None:
        self.weight = np.asarray(state["weight"], dtype=np.float32).copy()
        self.bias = np.asarray(state["bias"], dtype=np.float32).copy()


def build_naive_cnn_model(
    arch: str = "resnet50",
    num_classes: int = 2,
    device: str = "cpu",
    pretrained: bool = True,
    seed: int = 42,
) -> Any:
    """Build standard supervised ImageNet CNN (ResNet-50 / ConvNeXt-Tiny) or CPU mock."""
    key = arch.strip().lower()
    if key == "dummy_cpu":
        return DummyCPUCNNModel(arch=key, seed=seed)
    if not HAS_TORCH:
        raise ImportError(
            f"Naive CNN arch='{arch}' requires PyTorch (run on Colab GPU, or use arch='dummy_cpu' locally)."
        )
    try:
        import timm  # type: ignore[import-not-found]

        model = timm.create_model(key, pretrained=bool(pretrained), num_classes=int(num_classes))
    except Exception:
        import torchvision.models as tv_models  # type: ignore[import-not-found]

        if key == "resnet50":
            weights = tv_models.ResNet50_Weights.DEFAULT if pretrained else None
            model = tv_models.resnet50(weights=weights)
            model.fc = nn.Linear(model.fc.in_features, int(num_classes))
        else:
            raise ValueError(f"Unsupported naive CNN arch='{arch}'. Install timm or use 'resnet50'.")
    return model.to(device)


def save_naive_cnn_checkpoint(path: str | Path, model: Any, metadata: dict[str, Any]) -> Path:
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(model, DummyCPUCNNModel):
        payload = {"format": "naive_cnn_numpy_v1", "state_dict": model.state_dict_cpu(), "metadata": dict(metadata)}
        with open(out_p, "wb") as f:
            pickle.dump(payload, f)
    else:
        state_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save({"format": "naive_cnn_torch_v1", "state_dict": state_cpu, "metadata": dict(metadata)}, out_p)
    return out_p


def load_naive_cnn_checkpoint(path: str | Path, device: str = "cpu", seed: int = 42) -> tuple[Any, dict[str, Any]]:
    p = Path(path)
    if HAS_TORCH:
        try:
            payload = torch.load(p, map_location=device, weights_only=False)
        except Exception:
            with open(p, "rb") as f:
                payload = pickle.load(f)
    else:
        with open(p, "rb") as f:
            payload = pickle.load(f)

    meta = dict(payload.get("metadata", {}))
    arch = str(meta.get("arch", "resnet50"))
    model = build_naive_cnn_model(arch=arch, num_classes=2, device=device, pretrained=False, seed=seed)
    if isinstance(model, DummyCPUCNNModel):
        model.load_state_dict_cpu(payload["state_dict"])
    else:
        model.load_state_dict(payload["state_dict"], strict=True)
        model.eval()
    return model, meta


def _predict_cnn_scores(
    model: Any,
    eval_df: pd.DataFrame,
    root_dir: str | Path | None,
    image_size: int,
    degradation: str,
    batch_size: int,
    precision: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    tfm = get_eval_degradation(degradation, image_size=image_size)
    is_dummy = isinstance(model, DummyCPUCNNModel)
    ds = HQReenactDataset(
        manifest=eval_df,
        root_dir=root_dir,
        transform=tfm,
        output_format="numpy" if is_dummy else "torch",
        norm_mean=IMAGENET_MEAN,
        norm_std=IMAGENET_STD,
    )
    if is_dummy:
        ys, ss = [], []
        for start in range(0, len(ds), max(1, batch_size)):
            items = [ds[i] for i in range(start, min(len(ds), start + batch_size))]
            x_np = np.stack([it["image"] for it in items], axis=0).astype(np.float32)
            y_np = np.asarray([int(it["label"]) for it in items], dtype=np.int64)
            logits = model.forward(x_np)
            ys.append(y_np)
            ss.append(logits_to_fake_scores(logits))
        return np.concatenate(ys, axis=0), np.concatenate(ss, axis=0)

    from deepfake_gen.step01_data_preparation.s04_pytorch_dataset_and_paired_batch_sampler import (
        build_dataloader,
    )

    model.eval()
    dev = precision["device"]
    amp_enabled = bool(precision["amp_enabled"] and dev.startswith("cuda"))
    amp_dtype = torch.bfloat16 if precision["dtype"] == "bfloat16" else torch.float16
    loader = build_dataloader(
        ds, batch_size=max(1, batch_size), shuffle=False, paired=False, drop_last=False, num_workers=0, pin_memory=dev.startswith("cuda")
    )
    autocast_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=True)
        if amp_enabled
        else contextlib.nullcontext()
    )
    ys_t, ss_t = [], []
    with torch.no_grad():
        for batch in loader:
            imgs = batch["image"].to(device=dev, non_blocking=dev.startswith("cuda"))
            lbls = batch["label"].cpu().numpy().astype(np.int64)
            with autocast_ctx:
                logits = model(imgs)
            ys_t.append(lbls)
            ss_t.append(logits_to_fake_scores(logits.detach().float().cpu().numpy()))
    return np.concatenate(ys_t, axis=0), np.concatenate(ss_t, axis=0)


def train_and_eval_naive_cnn_protocol(
    manifest: pd.DataFrame | str | Path,
    output_dir: str | Path,
    arch: str = "resnet50",
    protocol: Literal["cross_family", "nested_loao", "one_to_five"] = "cross_family",
    folds: Sequence[str] | None = None,
    root_dir: str | Path | None = None,
    datasets_config: str | Path = "configs/datasets.yaml",
    epochs: int = 12,
    batch_size: int = 64,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    image_size: int = 224,
    degradations: Sequence[str] = DEFAULT_DEGRADATIONS,
    device: str = "auto",
    resume: bool = True,
    dry_run: bool = False,
    max_steps: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    """Train & evaluate Baseline 0 (naive supervised CNN on unmodified raw 256x256, no aug)."""
    seed_everything(seed)
    df = manifest if isinstance(manifest, pd.DataFrame) else load_manifest(manifest)
    precision = resolve_training_precision(
        device=device, requested_dtype="auto", effective_batch_size=batch_size, t4_micro_batch_size=batch_size
    )
    all_folds = get_protocol_folds(protocol, config_path=datasets_config)
    target_folds = [f for f in all_folds if (folds is None or f.fold_name in set(folds))]
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p_test = out_dir / "naive_cnn_test_results.csv"
    p_deg = out_dir / "naive_cnn_degradation_robustness.csv"
    p_json = out_dir / "naive_cnn_summary.json"

    # Fast verified full-protocol resume (avoids re-running ~90s of degradation inference on Colab re-runs).
    if resume and (not dry_run) and p_test.is_file() and p_deg.is_file() and p_json.is_file():
        try:
            prev_sum = json.loads(p_json.read_text(encoding="utf-8"))
            expected_folds = [f.fold_name for f in target_folds]
            saved_folds = [f.get("fold_name") for f in prev_sum.get("folds", [])]
            all_ckpts_ok = all(
                (out_dir / "checkpoints" / arch / protocol / fn / "best_cnn.pt").is_file()
                for fn in expected_folds
            )
            if (
                str(prev_sum.get("arch", "")) == str(arch)
                and str(prev_sum.get("protocol", "")) == str(protocol)
                and set(expected_folds).issubset(set(saved_folds))
                and all_ckpts_ok
            ):
                print(
                    f"[Step 6.1 Naive CNN RESUME] Reusing completed {arch} checkpoints & CSVs in {out_dir} "
                    "(pass --no-resume to refit).",
                    flush=True,
                )
                return {
                    "test_df": pd.read_csv(p_test),
                    "degradation_df": pd.read_csv(p_deg),
                    "summary": prev_sum,
                }
        except Exception:
            pass

    test_rows: list[dict[str, Any]] = []
    deg_rows: list[dict[str, Any]] = []
    fold_summaries: list[dict[str, Any]] = []
    eff_epochs = 1 if dry_run else int(epochs)

    for fold in target_folds:
        fold_dir = out_dir / "checkpoints" / arch / protocol / fold.fold_name
        ckpt_p = fold_dir / "best_cnn.pt"
        splits = apply_protocol_fold(df, fold, real_policy="matched_attack")
        train_df, val_df, test_df = splits["train"], splits["val"], splits["test"]
        if dry_run:
            cap = min(32, max(8, max_steps * 8))
            train_df = train_df.iloc[select_stratified_indices(train_df["label"].to_numpy(int), cap, seed)].reset_index(drop=True)
            val_df = val_df.iloc[select_stratified_indices(val_df["label"].to_numpy(int), cap, seed + 1)].reset_index(drop=True)
            test_df = test_df.iloc[select_stratified_indices(test_df["label"].to_numpy(int), cap, seed + 2)].reset_index(drop=True)

        t0 = time.perf_counter()
        loaded_ckpt = False
        if resume and ckpt_p.is_file():
            try:
                model, ckpt_meta = load_naive_cnn_checkpoint(ckpt_p, device=precision["device"], seed=seed)
                if str(ckpt_meta.get("arch", arch)) != str(arch):
                    raise ValueError(f"arch {ckpt_meta.get('arch')!r} != {arch!r}")
                thr_val = float(ckpt_meta["thr_val"])
                best_val_auroc = float(ckpt_meta["val_AUROC"])
                best_val_eer = float(ckpt_meta["val_D_EER_pct"])
                best_epoch = int(ckpt_meta.get("best_epoch", eff_epochs))
                loaded_ckpt = True
            except Exception as exc:
                print(
                    f"  [Naive CNN RESUME RESET] Ignoring stale/incompatible {ckpt_p} ({type(exc).__name__}: {exc}) -> retraining.",
                    flush=True,
                )
                ckpt_p.unlink(missing_ok=True)
                loaded_ckpt = False
        if not loaded_ckpt:
            model = build_naive_cnn_model(
                arch=arch, num_classes=2, device=precision["device"], pretrained=(not dry_run), seed=seed
            )
            is_dummy = isinstance(model, DummyCPUCNNModel)
            clean_tfm = get_eval_degradation("clean", image_size=image_size)
            train_ds = HQReenactDataset(
                manifest=train_df,
                root_dir=root_dir,
                transform=clean_tfm,
                output_format="numpy" if is_dummy else "torch",
                norm_mean=IMAGENET_MEAN,
                norm_std=IMAGENET_STD,
            )

            best_val_auroc = -1.0
            best_val_eer = 100.0
            thr_val = 0.0
            best_epoch = 1

            if is_dummy:
                rng = np.random.default_rng(seed)
                for ep in range(1, eff_epochs + 1):
                    order = rng.permutation(len(train_ds))
                    steps = 0
                    for start in range(0, len(order), max(1, min(batch_size, 16))):
                        idx_b = order[start : start + max(1, min(batch_size, 16))]
                        items = [train_ds[int(i)] for i in idx_b]
                        x_b = np.stack([it["image"] for it in items], axis=0).astype(np.float32)
                        y_b = np.asarray([int(it["label"]) for it in items], dtype=np.int64)
                        model.train_step(x_b, y_b, lr=lr)
                        steps += 1
                        if dry_run and steps >= max_steps:
                            break
                    y_va, s_va = _predict_cnn_scores(model, val_df, root_dir, image_size, "clean", batch_size, precision)
                    v_eer, v_thr = calibrate_eer_threshold(y_va, s_va)
                    v_m = compute_detection_metrics(y_va, s_va, threshold=v_thr)
                    if float(v_m["AUROC"]) >= best_val_auroc:
                        best_val_auroc = float(v_m["AUROC"])
                        best_val_eer = float(v_eer)
                        thr_val = float(v_thr)
                        best_epoch = ep
                        save_naive_cnn_checkpoint(
                            ckpt_p,
                            model,
                            {
                                "arch": arch,
                                "protocol": protocol,
                                "fold_name": fold.fold_name,
                                "face_crop": False,
                                "use_augmentations": False,
                                "image_size": image_size,
                                "thr_val": thr_val,
                                "val_AUROC": best_val_auroc,
                                "val_D_EER_pct": best_val_eer,
                                "best_epoch": best_epoch,
                            },
                        )
            else:
                from deepfake_gen.step01_data_preparation.s04_pytorch_dataset_and_paired_batch_sampler import (
                    build_dataloader,
                )

                dev = precision["device"]
                amp_enabled = bool(precision["amp_enabled"] and dev.startswith("cuda"))
                amp_dtype = torch.bfloat16 if precision["dtype"] == "bfloat16" else torch.float16
                use_scaler = bool(amp_enabled and amp_dtype == torch.float16)
                scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
                optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
                loader = build_dataloader(
                    train_ds,
                    batch_size=min(batch_size, len(train_ds)),
                    shuffle=True,
                    paired=False,
                    drop_last=False,
                    num_workers=2 if dev.startswith("cuda") else 0,
                    pin_memory=dev.startswith("cuda"),
                    seed=seed,
                )
                for ep in range(1, eff_epochs + 1):
                    model.train()
                    steps = 0
                    for batch in loader:
                        imgs = batch["image"].to(device=dev, non_blocking=dev.startswith("cuda"))
                        lbls = batch["label"].long().to(device=dev, non_blocking=dev.startswith("cuda"))
                        optimizer.zero_grad(set_to_none=True)
                        with (
                            torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=True)
                            if amp_enabled
                            else contextlib.nullcontext()
                        ):
                            logits = model(imgs)
                            loss = F.cross_entropy(logits.float(), lbls)
                        if use_scaler:
                            scaler.scale(loss).backward()
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            loss.backward()
                            optimizer.step()
                        steps += 1
                        if dry_run and steps >= max_steps:
                            break
                    y_va, s_va = _predict_cnn_scores(model, val_df, root_dir, image_size, "clean", batch_size, precision)
                    v_eer, v_thr = calibrate_eer_threshold(y_va, s_va)
                    v_m = compute_detection_metrics(y_va, s_va, threshold=v_thr)
                    is_best = float(v_m["AUROC"]) >= best_val_auroc
                    print(
                        f"  [Naive CNN {arch} | {fold.fold_name}] Epoch {ep:02d}/{eff_epochs:02d} | "
                        f"val_AUROC={float(v_m['AUROC']):.4f} | val_D-EER={float(v_eer):.2f}%{' *BEST*' if is_best else ''}",
                        flush=True,
                    )
                    if is_best:
                        best_val_auroc = float(v_m["AUROC"])
                        best_val_eer = float(v_eer)
                        thr_val = float(v_thr)
                        best_epoch = ep
                        save_naive_cnn_checkpoint(
                            ckpt_p,
                            model,
                            {
                                "arch": arch,
                                "protocol": protocol,
                                "fold_name": fold.fold_name,
                                "face_crop": False,
                                "use_augmentations": False,
                                "image_size": image_size,
                                "thr_val": thr_val,
                                "val_AUROC": best_val_auroc,
                                "val_D_EER_pct": best_val_eer,
                                "best_epoch": best_epoch,
                            },
                        )
            model, _ = load_naive_cnn_checkpoint(ckpt_p, device=precision["device"], seed=seed)

        # Evaluate clean + degradations under frozen clean thr_val.
        deg_list = list(degradations) if not dry_run else list(degradations)[:2]
        if "clean" not in deg_list:
            deg_list = ["clean"] + deg_list
        for deg in deg_list:
            y_te, s_te = _predict_cnn_scores(model, test_df, root_dir, image_size, deg, batch_size, precision)
            m_te = compute_detection_metrics(y_te, s_te, threshold=thr_val)
            row = {
                "stage": "Step 6 Baseline 0 (Naive CNN)",
                "setup": f"B0: Naive {arch} (raw 256, no aug)",
                "backbone": arch,
                "ablation": "naive_cnn_raw",
                "protocol": protocol,
                "fold_name": fold.fold_name,
                "train_attacks": ",".join(fold.train_attacks),
                "val_attacks": ",".join(fold.val_attacks),
                "test_attack": ",".join(fold.test_attacks),
                "is_unseen": True,
                "degradation": deg,
                "n_test": int(len(test_df)),
                **m_te,
                "val_AUROC": best_val_auroc,
                "val_D_EER_pct": best_val_eer,
                "thr_val": thr_val,
                "checkpoint": ckpt_p.as_posix(),
            }
            deg_rows.append(row)
            if deg == "clean":
                test_rows.append(row)

        fold_summaries.append(
            {
                "fold_name": fold.fold_name,
                "best_epoch": best_epoch,
                "val_AUROC": best_val_auroc,
                "val_D_EER_pct": best_val_eer,
                "thr_val": thr_val,
                "checkpoint": ckpt_p.as_posix(),
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }
        )

    test_df_out = pd.DataFrame(test_rows)
    deg_df_out = pd.DataFrame(deg_rows)
    p_test = out_dir / "naive_cnn_test_results.csv"
    p_deg = out_dir / "naive_cnn_degradation_robustness.csv"
    p_json = out_dir / "naive_cnn_summary.json"
    test_df_out.to_csv(p_test, index=False)
    deg_df_out.to_csv(p_deg, index=False)
    summary = {
        "arch": arch,
        "protocol": protocol,
        "folds": fold_summaries,
        "artifacts": {
            "test_csv": p_test.as_posix(),
            "degradation_csv": p_deg.as_posix(),
            "summary_json": p_json.as_posix(),
        },
    }
    p_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {"test_df": test_df_out, "degradation_df": deg_df_out, "summary": summary}


# ==============================================================================
# 3. CLI Entrypoint
# ==============================================================================


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 6.1: BIOSIG-exact RBF-SVC/RF-1000T classifiers & Baseline 0 Naive CNN."
    )
    parser.add_argument("--config", default="configs/exp_step06_ablations_external.yaml")
    parser.add_argument("--mode", choices=["biosig", "cnn", "all"], default="biosig")
    parser.add_argument("--manifest", required=True, help="Step 1 zero-leakage manifest CSV.")
    parser.add_argument("--root-dir", default=None, help="Root directory for image paths.")
    parser.add_argument("--features-dir", default=None, help="Step 2 cached .npy features directory.")
    parser.add_argument("--subset-tag", default="dev", help="Feature cache subset tag (default: dev).")
    parser.add_argument("--backbones", nargs="+", default=None, help="Backbones for BIOSIG classifiers.")
    parser.add_argument("--rf-estimators", type=int, default=None, help="Random Forest trees (default: 1000).")
    parser.add_argument("--arch", default="resnet50", help="Naive CNN architecture (resnet50 | dummy_cpu).")
    parser.add_argument("--epochs", type=int, default=None, help="CNN epochs (default: 12).")
    parser.add_argument("--batch-size", type=int, default=64, help="CNN batch size (default: 64).")
    parser.add_argument("--output-dir", default=None, help="Output folder.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--no-resume", action="store_true", help="Retrain CNN even if checkpoint exists.")
    parser.add_argument("--dry-run", action="store_true", help="Fast smoke test.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    cfg_p = Path(args.config)
    if not cfg_p.is_absolute():
        cfg_p = resolve_repo_root() / cfg_p
    cfg = load_yaml_config(cfg_p) if cfg_p.is_file() else {}
    paths_cfg = cfg.get("paths", {})
    bio_cfg = cfg.get("biosig_exact_classifiers", {})
    cnn_cfg = cfg.get("naive_cnn_baseline", {})

    base_out = Path(args.output_dir or paths_cfg.get("step06_runs_dir", "runs/step06_ablations_and_external_eval"))
    feat_dir = Path(args.features_dir or paths_cfg.get("step02_features_dir", "runs/step02_ojha_baselines/features"))

    if args.mode in ("biosig", "all"):
        res_bio = run_biosig_exact_classifiers(
            manifest=args.manifest,
            features_dir=feat_dir,
            output_dir=base_out / "biosig_classifiers",
            backbones=args.backbones or bio_cfg.get("backbones", ["clip_vit_l14", "dinov2_vit_l14"]),
            subset_tag=args.subset_tag,
            svc_c_grid=bio_cfg.get("svc_c_grid", [0.1, 1.0, 10.0]),
            rf_n_estimators=int(args.rf_estimators if args.rf_estimators is not None else bio_cfg.get("rf_n_estimators", 1000)),
            knn_k=int(bio_cfg.get("knn_k", 9)),
            degradations=bio_cfg.get("degradations", DEFAULT_DEGRADATIONS),
            resume=(not args.no_resume),
            seed=args.seed,
        )
        print(
            f"[Step 6.1 BIOSIG OK] Cross-family={len(res_bio['cross_family_df'])} rows | "
            f"Degradations={len(res_bio['degradation_df'])} rows | "
            f"In-Domain Diag={len(res_bio['in_domain_df'])} rows | "
            f"Saved models={res_bio['summary']['n_saved_models']}"
        )

    if args.mode in ("cnn", "all"):
        res_cnn = train_and_eval_naive_cnn_protocol(
            manifest=args.manifest,
            output_dir=base_out / "naive_cnn",
            arch=args.arch or str(cnn_cfg.get("arch", "resnet50")),
            protocol=str(cnn_cfg.get("protocol", "cross_family")),
            folds=cnn_cfg.get("folds", ["warping_to_latent", "latent_to_warping"]),
            root_dir=args.root_dir,
            epochs=int(args.epochs if args.epochs is not None else cnn_cfg.get("epochs", 12)),
            batch_size=args.batch_size,
            lr=float(cnn_cfg.get("lr", 1e-4)),
            weight_decay=float(cnn_cfg.get("weight_decay", 1e-4)),
            degradations=cnn_cfg.get("degradations", DEFAULT_DEGRADATIONS),
            device=args.device,
            resume=(not args.no_resume),
            dry_run=args.dry_run,
            seed=args.seed,
        )
        print(
            f"[Step 6.1 Naive CNN OK] arch={args.arch} | Clean={len(res_cnn['test_df'])} rows | "
            f"Degradations={len(res_cnn['degradation_df'])} rows"
        )


if __name__ == "__main__":
    main()
