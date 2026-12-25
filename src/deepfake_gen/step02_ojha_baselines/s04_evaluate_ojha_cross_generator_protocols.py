"""Step 2.4 — Ojha Cross-Generator Protocol Evaluator, Scoreboard & Degradation Curves.

================================================================================
PURPOSE IN THE CROSS-GENERATOR PIPELINE (STEP 2)
================================================================================
Evaluates frozen foundation-model baselines (UniversalFakeDetect, Ojha et al.,
CVPR 2023) — ``cosine_knn_k1``, ``cosine_knn_k3``, ``cosine_knn_k5``,
``cosine_knn_k9``, and ``linear_probe`` — on Step 2.2 cached ``.npy`` features
across **ALL 4 mandatory cross-generator benchmarks** on HQReenact:

  1. **Protocol 1 — ``one_to_five`` (``6x6`` Single-Generator Transfer Matrix):**
     - 6 train generators x 6 test generators = **36 rows per classifier**.
     - Each fold trains on 1 generator, calibrates ``best_C`` & ``thr_val``
       **strictly** on the held-out ``val_attack`` in ``split=="val"``, and
       evaluates on ALL 6 attacks in ``split=="test"`` via ``get_attack_eval_mask``
       with ``is_unseen = (test_attack != train_attack)``.
  2. **Protocol 2 — ``nested_loao`` (Nested Leave-One-Attack-Out):**
     - 6 folds: ``4 train / 1 unseen val / 1 unseen test`` generator.
     - Explicitly tracks hard unseen generators (``HyperReenact`` & ``LIA`` ``FNR_%``).
  3. **Protocol 3 — ``cross_family`` (Warping <-> Latent StyleGAN2):**
     - 2 folds: ``warping_to_latent`` and ``latent_to_warping``.
  4. **Protocol 4 — Degradation Robustness (GenD Sec. 4.6):**
     - Whenever additional degraded ``.npy`` feature caches exist beyond ``clean``
       (e.g. ``jpeg_q80``, ``jpeg_q40``, ``blur_sigma_1``, ``resize_112``),
       trains on ``clean`` features and evaluates on every degraded test split
       across ``nested_loao`` and ``cross_family`` using the **frozen clean
       validation threshold ``thr_val``** (never re-calibrated on degraded data!).

Outputs written to ``<output_dir>/<backbone>/``:
  - ``ojha_one_to_five_6x6_matrix.csv``
  - ``ojha_nested_loao_results.csv``
  - ``ojha_cross_family_results.csv``
  - ``ojha_degradation_robustness.csv`` (when >1 degradation caches exist)
  - ``ojha_step02_summary.md`` (clean Markdown comparison scoreboard)
  - Optional PNG plots (``heatmap_6x6_auroc_<clf>.png``, ``heatmap_6x6_fnr_<clf>.png``,
    ``degradation_curves.png``) when ``matplotlib`` is available and ``--no-plots`` is unset.

================================================================================
WHERE TO RUN (LOCAL CPU vs. GOOGLE COLAB PRO)
================================================================================
- **LOCAL LINUX CPU (Recommended):** Pure NumPy + scikit-learn + pandas. Runs
  all 3 protocols + degradation sweeps on 12,000 ``dev`` embeddings in a few
  seconds with zero GPU or PyTorch required!
- **GOOGLE COLAB PRO:** Runs automatically right after Step 2.2 feature caching.

================================================================================
HOW TO EXECUTE IN YOUR UBUNTU TERMINAL (SIMPLE COMMANDS)
================================================================================
Run ``source .venv/bin/activate`` once in your terminal, then:

1. Evaluate CLIP ViT-L/14 cached features on the default ``dev`` manifest:
     python3 src/deepfake_gen/step02_ojha_baselines/s04_evaluate_ojha_cross_generator_protocols.py --manifest runs/step01_data_preparation/manifests/hqreenact_dev_zero_leakage_manifest.csv --features-dir runs/step02_ojha_baselines/features --backbone clip_vit_l14

2. Evaluate DINOv2 ViT-L/14 without plotting (minimal CPU env):
     python3 src/deepfake_gen/step02_ojha_baselines/s04_evaluate_ojha_cross_generator_protocols.py --manifest runs/step01_data_preparation/manifests/hqreenact_dev_zero_leakage_manifest.csv --features-dir runs/step02_ojha_baselines/features --backbone dinov2_vit_l14 --no-plots

3. Local CPU end-to-end smoke check on ``dummy_cpu`` cached features:
     python3 src/deepfake_gen/step02_ojha_baselines/s04_evaluate_ojha_cross_generator_protocols.py --manifest runs/step01_data_preparation/manifests/hqreenact_fast_debug_zero_leakage_manifest.csv --features-dir runs/step02_ojha_baselines/features --backbone dummy_cpu --subset-tag fast_debug --no-plots

================================================================================
CLI OPTIONS
================================================================================
  --manifest PATH            Step 1 manifest CSV (required)
  --features-dir PATH        Folder containing Step 2.2 .npy feature caches
                             (default: <runs_dir>/features from --config)
  --backbone NAME            clip_vit_l14 | dinov2_vit_l14 | dummy_cpu (default: clip_vit_l14)
  --subset-tag STR           Cache subset tag (default: inferred from manifest name)
  --output-dir PATH          Parent output directory; writes into <output_dir>/<backbone>/
                             (default: <runs_dir>/results from --config)
  --config PATH              Experiment YAML config (default: configs/exp_ojha_baseline.yaml)
  --degradations STR [..]    Optional comma- or space-separated degradation override
                             (default: auto-discover all cached degradations)
  --real-policy NAME         matched_attack (default) | all_split
  --no-plots                 Disable PNG heatmap and degradation curve generation
  --seed INT                 Random seed for Linear Probe (default: 42)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import numpy as np
import pandas as pd

from deepfake_gen.step01_data_preparation.s01_build_zero_leakage_manifest_and_protocols import (
    ProtocolFold,
    get_attack_eval_mask,
    get_fold_masks,
    get_protocol_folds,
    load_manifest,
)
from deepfake_gen.step02_ojha_baselines.s01_vision_backbone_loader import BACKBONE_SPECS
from deepfake_gen.step02_ojha_baselines.s02_extract_frozen_vit_features import (
    compute_manifest_signature,
    feature_cache_paths,
    load_cached_features,
)
from deepfake_gen.step02_ojha_baselines.s03_ojha_cosine_knn_and_linear_probe import (
    CosineKNNClassifier,
    LinearProbeClassifier,
    evaluate_fitted_classifier,
    fit_and_calibrate_classifier,
)
from deepfake_gen.utils.io import load_yaml_config


# ==============================================================================
# 1. Classifier Factories & Feature Cache Discovery
# ==============================================================================


def build_ojha_classifiers(
    k_values: Sequence[int] = (1, 3, 5, 9),
    scoring_mode: Literal["class_margin", "global_vote"] = "class_margin",
    chunk_size: int = 1024,
    c_grid: Sequence[float] = (0.01, 0.1, 1.0, 10.0, 100.0),
    max_iter: int = 1000,
    seed: int = 42,
) -> dict[str, Callable[[], CosineKNNClassifier | LinearProbeClassifier]]:
    """Return fresh classifier factory callables for Cosine k-NN and Linear Probe."""
    factories: dict[str, Callable[[], CosineKNNClassifier | LinearProbeClassifier]] = {}
    for k in k_values:
        k_int = int(k)
        factories[f"cosine_knn_k{k_int}"] = (
            lambda k_val=k_int: CosineKNNClassifier(
                k=k_val,
                scoring_mode=scoring_mode,
                chunk_size=chunk_size,
            )
        )
    c_tuple = tuple(float(c) for c in c_grid)
    factories["linear_probe"] = lambda: LinearProbeClassifier(
        c_grid=c_tuple,
        max_iter=int(max_iter),
        seed=int(seed),
    )
    return factories


def _infer_subset_tag(manifest_path: str | Path) -> str:
    stem = Path(manifest_path).stem
    for tag in ("fast_debug", "dev", "full"):
        if tag in stem:
            return tag
    return "custom"


def _parse_degradations_arg(raw_items: Sequence[str] | None) -> list[str] | None:
    if not raw_items:
        return None
    parsed: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        for tok in str(item).split(","):
            deg = tok.strip()
            if deg and deg not in seen:
                parsed.append(deg)
                seen.add(deg)
    return parsed or None


def discover_available_degradations(
    features_dir: str | Path,
    backbone: str,
    subset_tag: str,
    requested_degradations: Sequence[str] | None = None,
    config_degradations: Sequence[str] | None = None,
) -> list[str]:
    """Resolve available degradation caches (always ensuring ``clean`` is present first)."""
    f_dir = Path(features_dir)

    if requested_degradations is not None:
        ordered = ["clean"] if "clean" not in requested_degradations else []
        for deg in requested_degradations:
            if deg not in ordered:
                ordered.append(deg)
        missing = [
            deg
            for deg in ordered
            if not feature_cache_paths(f_dir, backbone, subset_tag, deg)[0].is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"Missing cached .npy feature file(s) in {f_dir} for backbone='{backbone}', "
                f"subset_tag='{subset_tag}': {missing}"
            )
        return ordered

    candidates = list(config_degradations or ("clean",))
    if "clean" not in candidates:
        candidates.insert(0, "clean")

    available: list[str] = []
    seen_stems: set[str] = set()
    for deg in candidates:
        npy_path, _ = feature_cache_paths(f_dir, backbone, subset_tag, deg)
        if npy_path.is_file():
            available.append(deg)
            seen_stems.add(npy_path.name)

    # Also pick up any extra cached degradations in features_dir matching <backbone>_<subset_tag>_*_feats.npy.
    prefix = f"{backbone}_{subset_tag}_"
    suffix = "_feats.npy"
    if f_dir.is_dir():
        for p in sorted(f_dir.glob(f"{prefix}*{suffix}")):
            if p.name in seen_stems:
                continue
            meta_p = p.with_name(p.name.replace(suffix, "_meta.json"))
            deg_name: str | None = None
            if meta_p.is_file():
                try:
                    meta_obj = json.loads(meta_p.read_text(encoding="utf-8"))
                    if isinstance(meta_obj.get("degradation"), str) and meta_obj["degradation"]:
                        deg_name = str(meta_obj["degradation"])
                except (OSError, json.JSONDecodeError):
                    deg_name = None
            if not deg_name:
                deg_name = p.name[len(prefix) : -len(suffix)]
            if deg_name not in available:
                available.append(deg_name)
                seen_stems.add(p.name)

    if "clean" not in available:
        clean_npy, _ = feature_cache_paths(f_dir, backbone, subset_tag, "clean")
        raise FileNotFoundError(
            f"Clean feature cache not found: {clean_npy}. "
            "Run Step 2.2 (s02_extract_frozen_vit_features.py) first."
        )

    # Guarantee 'clean' is always first.
    available = ["clean"] + [d for d in available if d != "clean"]
    return available


def load_degradation_feature_caches(
    df: pd.DataFrame,
    features_dir: str | Path,
    backbone: str,
    subset_tag: str,
    degradations: Sequence[str],
) -> dict[str, np.ndarray]:
    """Load and validate all requested cached ``.npy`` feature matrices against ``df``."""
    caches: dict[str, np.ndarray] = {}
    for deg in degradations:
        npy_path, meta_path = feature_cache_paths(features_dir, backbone, subset_tag, deg)
        expected_sig = compute_manifest_signature(df, backbone_name=backbone, degradation=deg)
        feats, _ = load_cached_features(
            npy_path=npy_path,
            meta_path=meta_path if meta_path.is_file() else None,
            expected_signature=expected_sig if meta_path.is_file() else None,
        )
        if len(feats) != len(df):
            raise ValueError(
                f"Feature cache '{npy_path.name}' has {len(feats)} rows, "
                f"expected {len(df)} to match manifest."
            )
        caches[deg] = feats
    return caches


# ==============================================================================
# 2. Protocol Evaluators (1->5 6x6 Matrix, Nested LOAO, Cross-Family, Degradations)
# ==============================================================================


def evaluate_one_to_five(
    df: pd.DataFrame,
    features: np.ndarray,
    classifier_factories: dict[str, Callable[[], Any]],
    datasets_cfg: dict[str, Any],
    backbone: str,
    subset_tag: str,
    real_policy: Literal["matched_attack", "all_split"] = "matched_attack",
) -> pd.DataFrame:
    """Evaluate the full 6x6 Single-Generator Transfer matrix (Ojha et al. 1 -> 5 protocol).

    Each fold trains on 1 attack, calibrates ``best_C`` & ``thr_val`` strictly on the held-out
    ``val_attack`` in ``split == "val"``, and evaluates on ALL 6 attacks in ``split == "test"``
    via ``get_attack_eval_mask`` (marking ``is_unseen = (test_attack != train_attack)``).
    """
    folds = get_protocol_folds("one_to_five", config=datasets_cfg)
    all_attacks = [f.train_attacks[0] for f in folds]
    y_all = df["label"].to_numpy(dtype=np.int64)

    # Precompute test masks for all 6 attacks so every cell uses the exact same test slice.
    test_masks = {
        atk: get_attack_eval_mask(df, attack=atk, split="test", real_policy=real_policy)
        for atk in all_attacks
    }

    rows: list[dict[str, Any]] = []
    for fold in folds:
        train_attack = fold.train_attacks[0]
        val_attack = fold.val_attacks[0]
        masks = get_fold_masks(df, fold, real_policy=real_policy)

        X_tr, y_tr = features[masks["train"]], y_all[masks["train"]]
        X_va, y_va = features[masks["val"]], y_all[masks["val"]]

        for clf_name, factory in classifier_factories.items():
            clf, val_info = fit_and_calibrate_classifier(
                clf=factory(),
                X_train=X_tr,
                y_train=y_tr,
                X_val=X_va,
                y_val=y_va,
            )
            for test_attack in all_attacks:
                m_te = test_masks[test_attack]
                metrics = evaluate_fitted_classifier(
                    clf=clf,
                    val_info=val_info,
                    X_test=features[m_te],
                    y_test=y_all[m_te],
                )
                rows.append(
                    {
                        "backbone": backbone,
                        "subset_tag": subset_tag,
                        "degradation": "clean",
                        "protocol": "one_to_five",
                        "classifier": clf_name,
                        "train_attack": train_attack,
                        "val_attack": val_attack,
                        "test_attack": test_attack,
                        "is_unseen": bool(test_attack != train_attack),
                        "is_val_attack": bool(test_attack == val_attack),
                        "n_train": int(masks["train"].sum()),
                        "n_val": int(masks["val"].sum()),
                        "n_test": int(m_te.sum()),
                        **metrics,
                    }
                )

    return pd.DataFrame(rows)


def evaluate_nested_loao(
    df: pd.DataFrame,
    features: np.ndarray,
    classifier_factories: dict[str, Callable[[], Any]],
    datasets_cfg: dict[str, Any],
    backbone: str,
    subset_tag: str,
    real_policy: Literal["matched_attack", "all_split"] = "matched_attack",
    return_fitted: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Evaluate Nested Leave-One-Attack-Out (6 folds: 4 train / 1 unseen val / 1 unseen test)."""
    folds = get_protocol_folds("nested_loao", config=datasets_cfg)
    y_all = df["label"].to_numpy(dtype=np.int64)

    rows: list[dict[str, Any]] = []
    fitted_records: list[dict[str, Any]] = []

    for fold in folds:
        masks = get_fold_masks(df, fold, real_policy=real_policy)
        X_tr, y_tr = features[masks["train"]], y_all[masks["train"]]
        X_va, y_va = features[masks["val"]], y_all[masks["val"]]
        X_te, y_te = features[masks["test"]], y_all[masks["test"]]

        for clf_name, factory in classifier_factories.items():
            clf, val_info = fit_and_calibrate_classifier(
                clf=factory(),
                X_train=X_tr,
                y_train=y_tr,
                X_val=X_va,
                y_val=y_va,
            )
            metrics = evaluate_fitted_classifier(
                clf=clf,
                val_info=val_info,
                X_test=X_te,
                y_test=y_te,
            )
            rows.append(
                {
                    "backbone": backbone,
                    "subset_tag": subset_tag,
                    "degradation": "clean",
                    "protocol": "nested_loao",
                    "fold_name": fold.fold_name,
                    "classifier": clf_name,
                    "train_attacks": ",".join(fold.train_attacks),
                    "val_attack": fold.val_attacks[0],
                    "test_attack": fold.test_attacks[0],
                    "n_train": int(masks["train"].sum()),
                    "n_val": int(masks["val"].sum()),
                    "n_test": int(masks["test"].sum()),
                    **metrics,
                }
            )
            if return_fitted:
                fitted_records.append(
                    {
                        "protocol": "nested_loao",
                        "fold": fold,
                        "classifier": clf_name,
                        "clf": clf,
                        "val_info": val_info,
                        "test_mask": masks["test"],
                    }
                )

    res_df = pd.DataFrame(rows)
    return (res_df, fitted_records) if return_fitted else res_df


def evaluate_cross_family(
    df: pd.DataFrame,
    features: np.ndarray,
    classifier_factories: dict[str, Callable[[], Any]],
    datasets_cfg: dict[str, Any],
    backbone: str,
    subset_tag: str,
    real_policy: Literal["matched_attack", "all_split"] = "matched_attack",
    return_fitted: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Evaluate Cross-Family transfer (``warping_to_latent`` & ``latent_to_warping``)."""
    folds = get_protocol_folds("cross_family", config=datasets_cfg)
    y_all = df["label"].to_numpy(dtype=np.int64)

    rows: list[dict[str, Any]] = []
    fitted_records: list[dict[str, Any]] = []

    for fold in folds:
        masks = get_fold_masks(df, fold, real_policy=real_policy)
        X_tr, y_tr = features[masks["train"]], y_all[masks["train"]]
        X_va, y_va = features[masks["val"]], y_all[masks["val"]]
        X_te, y_te = features[masks["test"]], y_all[masks["test"]]

        for clf_name, factory in classifier_factories.items():
            clf, val_info = fit_and_calibrate_classifier(
                clf=factory(),
                X_train=X_tr,
                y_train=y_tr,
                X_val=X_va,
                y_val=y_va,
            )
            metrics = evaluate_fitted_classifier(
                clf=clf,
                val_info=val_info,
                X_test=X_te,
                y_test=y_te,
            )
            rows.append(
                {
                    "backbone": backbone,
                    "subset_tag": subset_tag,
                    "degradation": "clean",
                    "protocol": "cross_family",
                    "fold_name": fold.fold_name,
                    "classifier": clf_name,
                    "train_attacks": ",".join(fold.train_attacks),
                    "val_attacks": ",".join(fold.val_attacks),
                    "test_attacks": ",".join(fold.test_attacks),
                    "n_train": int(masks["train"].sum()),
                    "n_val": int(masks["val"].sum()),
                    "n_test": int(masks["test"].sum()),
                    **metrics,
                }
            )
            if return_fitted:
                fitted_records.append(
                    {
                        "protocol": "cross_family",
                        "fold": fold,
                        "classifier": clf_name,
                        "clf": clf,
                        "val_info": val_info,
                        "test_mask": masks["test"],
                    }
                )

    res_df = pd.DataFrame(rows)
    return (res_df, fitted_records) if return_fitted else res_df


def evaluate_degradation_robustness(
    df: pd.DataFrame,
    features_by_deg: dict[str, np.ndarray],
    fitted_records: Sequence[dict[str, Any]],
    backbone: str,
    subset_tag: str,
) -> pd.DataFrame:
    """Evaluate clean-trained models on degraded unseen test sets with frozen clean ``thr_val``."""
    y_all = df["label"].to_numpy(dtype=np.int64)
    rows: list[dict[str, Any]] = []

    for deg, deg_feats in features_by_deg.items():
        for rec in fitted_records:
            fold: ProtocolFold = rec["fold"]
            test_mask: np.ndarray = rec["test_mask"]
            metrics = evaluate_fitted_classifier(
                clf=rec["clf"],
                val_info=rec["val_info"],
                X_test=deg_feats[test_mask],
                y_test=y_all[test_mask],
            )
            rows.append(
                {
                    "backbone": backbone,
                    "subset_tag": subset_tag,
                    "degradation": deg,
                    "protocol": rec["protocol"],
                    "fold_name": fold.fold_name,
                    "classifier": rec["classifier"],
                    "test_attacks": ",".join(fold.test_attacks),
                    "n_test": int(test_mask.sum()),
                    "AUROC": metrics["AUROC"],
                    "AP": metrics["AP"],
                    "D_EER_pct": metrics["D_EER_pct"],
                    "Err_pct": metrics["Err_pct"],
                    "FPR_pct": metrics["FPR_pct"],
                    "FNR_pct": metrics["FNR_pct"],
                    "BPCER_pct": metrics["BPCER_pct"],
                    "APCER_pct": metrics["APCER_pct"],
                    "Acc_pct": metrics["Acc_pct"],
                    "Balanced_Acc_pct": metrics["Balanced_Acc_pct"],
                    "clean_val_AUROC": metrics["val_AUROC"],
                    "clean_val_D_EER_pct": metrics["val_D_EER_pct"],
                    "thr_val": metrics["thr_val"],
                    "best_C": metrics["best_C"],
                }
            )

    return pd.DataFrame(rows)


# ==============================================================================
# 3. Markdown Scoreboard & Optional Matplotlib Visualizations
# ==============================================================================


def _fmt_mean_std(series: pd.Series, digits: int = 2) -> str:
    arr = series.to_numpy(dtype=np.float64)
    if len(arr) == 0:
        return "-"
    return f"{arr.mean():.{digits}f} ± {arr.std():.{digits}f}"


def render_step02_summary_markdown(
    backbone: str,
    subset_tag: str,
    real_policy: str,
    n_manifest: int,
    df_1to5: pd.DataFrame,
    df_loao: pd.DataFrame,
    df_cf: pd.DataFrame,
    df_deg: pd.DataFrame | None = None,
) -> str:
    """Build a concise, publication-ready Markdown scoreboard for Step 2 Ojha baselines."""
    clf_order = list(dict.fromkeys(df_loao["classifier"].tolist()))

    lines: list[str] = [
        f"# Step 2 — UniversalFakeDetect (Ojha et al.) Baseline Scoreboard (`{backbone}`)",
        "",
        f"- **Backbone:** `{backbone}` (frozen L2-normalized pre-projection CLS features)",
        f"- **Subset tag:** `{subset_tag}` ({n_manifest:,} manifest images, zero FFHQ subject leakage)",
        f"- **Real policy:** `{real_policy}`",
        "- **Threshold discipline:** `best_C` and `thr_val` calibrated strictly on held-out unseen `val` generators (never on test).",
        "",
        "## 1. Protocol 1 — `6x6` Single-Generator Transfer (`1 -> 5`, Ojha et al.)",
        "",
        "Mean ± Std across the **30 unseen** `(train_attack != test_attack)` transfer cells (plus mean **in-domain** diagonal AUROC for reference):",
        "",
        "| Classifier | Unseen AUROC | Unseen AP | Unseen D-EER (%) | Unseen Err (%) | Unseen FPR (%) | Unseen FNR (%) | In-Domain AUROC |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    best_1to5_clf = None
    best_1to5_auc = -1.0
    for clf in clf_order:
        sub = df_1to5[df_1to5["classifier"] == clf]
        unseen = sub[sub["is_unseen"]]
        indom = sub[~sub["is_unseen"]]
        unseen_auc = float(unseen["AUROC"].mean())
        if unseen_auc > best_1to5_auc:
            best_1to5_auc = unseen_auc
            best_1to5_clf = clf
        lines.append(
            f"| `{clf}` | {_fmt_mean_std(unseen['AUROC'], 4)} | {_fmt_mean_std(unseen['AP'], 4)} | "
            f"{_fmt_mean_std(unseen['D_EER_pct'], 2)} | {_fmt_mean_std(unseen['Err_pct'], 2)} | "
            f"{_fmt_mean_std(unseen['FPR_pct'], 2)} | {_fmt_mean_std(unseen['FNR_pct'], 2)} | "
            f"{float(indom['AUROC'].mean()):.4f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Protocol 2 — Nested LOAO (`4 train / 1 unseen val / 1 unseen test`)",
            "",
            "### 2.1 Overall Unseen Mean ± Std (All 6 Held-Out Test Generators)",
            "",
            "| Classifier | AUROC | AP | D-EER (%) | Err (%) | FPR (%) | FNR (%) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    best_loao_clf = None
    best_loao_auc = -1.0
    for clf in clf_order:
        sub = df_loao[df_loao["classifier"] == clf]
        mean_auc = float(sub["AUROC"].mean())
        if mean_auc > best_loao_auc:
            best_loao_auc = mean_auc
            best_loao_clf = clf
        lines.append(
            f"| `{clf}` | {_fmt_mean_std(sub['AUROC'], 4)} | {_fmt_mean_std(sub['AP'], 4)} | "
            f"{_fmt_mean_std(sub['D_EER_pct'], 2)} | {_fmt_mean_std(sub['Err_pct'], 2)} | "
            f"{_fmt_mean_std(sub['FPR_pct'], 2)} | {_fmt_mean_std(sub['FNR_pct'], 2)} |"
        )

    lines.extend(
        [
            "",
            "### 2.2 Hard Unseen Generators Highlight (`HyperReenact` & `LIA`)",
            "",
            "| Classifier | HyperReenact AUROC | HyperReenact D-EER (%) | HyperReenact FNR (%) | LIA AUROC | LIA D-EER (%) | LIA FNR (%) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for clf in clf_order:
        sub = df_loao[df_loao["classifier"] == clf]
        hr = sub[sub["test_attack"] == "HyperReenact"]
        lia = sub[sub["test_attack"] == "LIA"]
        hr_auc = f"{float(hr['AUROC'].iloc[0]):.4f}" if len(hr) else "-"
        hr_eer = f"{float(hr['D_EER_pct'].iloc[0]):.2f}" if len(hr) else "-"
        hr_fnr = f"{float(hr['FNR_pct'].iloc[0]):.2f}" if len(hr) else "-"
        lia_auc = f"{float(lia['AUROC'].iloc[0]):.4f}" if len(lia) else "-"
        lia_eer = f"{float(lia['D_EER_pct'].iloc[0]):.2f}" if len(lia) else "-"
        lia_fnr = f"{float(lia['FNR_pct'].iloc[0]):.2f}" if len(lia) else "-"
        lines.append(
            f"| `{clf}` | {hr_auc} | {hr_eer} | {hr_fnr} | {lia_auc} | {lia_eer} | {lia_fnr} |"
        )

    lines.extend(
        [
            "",
            "## 3. Protocol 3 — Cross-Family Transfer (`Warping <-> HyperReenact`)",
            "",
            "| Fold | Classifier | AUROC | AP | D-EER (%) | Err (%) | FPR (%) | FNR (%) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for fold_name in ("warping_to_latent", "latent_to_warping"):
        sub_f = df_cf[df_cf["fold_name"] == fold_name]
        for clf in clf_order:
            row = sub_f[sub_f["classifier"] == clf]
            if row.empty:
                continue
            r = row.iloc[0]
            lines.append(
                f"| `{fold_name}` | `{clf}` | {float(r['AUROC']):.4f} | {float(r['AP']):.4f} | "
                f"{float(r['D_EER_pct']):.2f} | {float(r['Err_pct']):.2f} | "
                f"{float(r['FPR_pct']):.2f} | {float(r['FNR_pct']):.2f} |"
            )

    if df_deg is not None and not df_deg.empty:
        lines.extend(
            [
                "",
                "## 4. Degradation Robustness (GenD Sec. 4.6 — Nested LOAO Mean, Frozen Clean `thr_val`)",
                "",
                "| Degradation | Classifier | Mean AUROC | Mean D-EER (%) | Mean Err (%) | Mean FPR (%) | Mean FNR (%) |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        loao_deg = df_deg[df_deg["protocol"] == "nested_loao"]
        deg_order = list(dict.fromkeys(loao_deg["degradation"].tolist()))
        for deg in deg_order:
            for clf in clf_order:
                part = loao_deg[(loao_deg["degradation"] == deg) & (loao_deg["classifier"] == clf)]
                if part.empty:
                    continue
                lines.append(
                    f"| `{deg}` | `{clf}` | {float(part['AUROC'].mean()):.4f} | "
                    f"{float(part['D_EER_pct'].mean()):.2f} | {float(part['Err_pct'].mean()):.2f} | "
                    f"{float(part['FPR_pct'].mean()):.2f} | {float(part['FNR_pct'].mean()):.2f} |"
                )

    lines.extend(
        [
            "",
            "## Key Takeaways",
            "",
            f"- Best unseen `1 -> 5` mean AUROC: **`{best_1to5_clf}`** (`{best_1to5_auc:.4f}`).",
            f"- Best Nested LOAO mean AUROC: **`{best_loao_clf}`** (`{best_loao_auc:.4f}`).",
            "",
        ]
    )
    return "\n".join(lines)


def save_ojha_plots(
    out_dir: Path,
    backbone: str,
    df_1to5: pd.DataFrame,
    df_deg: pd.DataFrame | None = None,
) -> list[Path]:
    """Generate optional 6x6 heatmaps and degradation curves if ``matplotlib`` is installed."""
    try:
        import matplotlib  # type: ignore[import-not-found]

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore[import-not-found]
    except ImportError:
        print("[Step 2.4 INFO] matplotlib not installed; skipping optional PNG plots.")
        return []

    saved: list[Path] = []
    attacks = sorted(df_1to5["train_attack"].unique().tolist())
    classifiers = list(dict.fromkeys(df_1to5["classifier"].tolist()))

    for clf in classifiers:
        sub = df_1to5[df_1to5["classifier"] == clf]

        for metric_col, suffix, cmap, vmin, vmax, fmt in (
            ("AUROC", "auroc", "viridis", 0.5, 1.0, "{:.2f}"),
            ("FNR_pct", "fnr", "magma_r", 0.0, 100.0, "{:.1f}"),
        ):
            piv = sub.pivot(index="train_attack", columns="test_attack", values=metric_col)
            piv = piv.reindex(index=attacks, columns=attacks)
            mat = piv.to_numpy(dtype=np.float64)

            fig, ax = plt.subplots(figsize=(6.8, 5.6))
            im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
            ax.set_xticks(range(len(attacks)))
            ax.set_yticks(range(len(attacks)))
            ax.set_xticklabels(attacks, rotation=35, ha="right", fontsize=9)
            ax.set_yticklabels(attacks, fontsize=9)
            ax.set_xlabel("Test Generator")
            ax.set_ylabel("Train Generator")
            ax.set_title(f"{backbone} | {clf} | 6x6 {metric_col}")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

            mid = 0.5 * (vmin + vmax)
            for i in range(len(attacks)):
                for j in range(len(attacks)):
                    val = mat[i, j]
                    txt_color = "white" if val < mid else "black"
                    ax.text(
                        j,
                        i,
                        fmt.format(val),
                        ha="center",
                        va="center",
                        color=txt_color,
                        fontsize=8,
                        fontweight="bold" if i == j else "normal",
                    )

            fig.tight_layout()
            plot_path = out_dir / f"heatmap_6x6_{suffix}_{clf}.png"
            fig.savefig(plot_path, dpi=150)
            plt.close(fig)
            saved.append(plot_path)

    if df_deg is not None and not df_deg.empty:
        loao_deg = df_deg[df_deg["protocol"] == "nested_loao"]
        degs = list(dict.fromkeys(loao_deg["degradation"].tolist()))
        if len(degs) > 1:
            fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
            x_idx = np.arange(len(degs))
            for clf in classifiers:
                sub_c = loao_deg[loao_deg["classifier"] == clf]
                aucs = [float(sub_c[sub_c["degradation"] == d]["AUROC"].mean()) for d in degs]
                fnrs = [float(sub_c[sub_c["degradation"] == d]["FNR_pct"].mean()) for d in degs]
                axes[0].plot(x_idx, aucs, marker="o", label=clf)
                axes[1].plot(x_idx, fnrs, marker="s", label=clf)

            axes[0].set_title(f"{backbone} | Nested LOAO Mean AUROC vs Degradation")
            axes[0].set_ylabel("Mean Unseen AUROC")
            axes[0].set_ylim(0.45, 1.02)
            axes[1].set_title(f"{backbone} | Nested LOAO Mean FNR (%) (Frozen Clean thr_val)")
            axes[1].set_ylabel("Mean Unseen FNR (%)")
            axes[1].set_ylim(0.0, 100.0)

            for ax in axes:
                ax.set_xticks(x_idx)
                ax.set_xticklabels(degs, rotation=35, ha="right", fontsize=8)
                ax.grid(True, linestyle="--", alpha=0.35)
                ax.legend(fontsize=8)

            fig.tight_layout()
            deg_plot = out_dir / "degradation_curves.png"
            fig.savefig(deg_plot, dpi=150)
            plt.close(fig)
            saved.append(deg_plot)

    return saved


# ==============================================================================
# 4. High-Level Evaluation Orchestrator & CLI
# ==============================================================================


def run_ojha_protocol_evaluation(
    manifest_path: str | Path,
    features_dir: str | Path,
    backbone: str = "clip_vit_l14",
    subset_tag: str | None = None,
    output_dir: str | Path | None = None,
    config_path: str | Path = "configs/exp_ojha_baseline.yaml",
    degradations: Sequence[str] | None = None,
    real_policy: Literal["matched_attack", "all_split"] = "matched_attack",
    save_plots: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Run all Step 2 Ojha baseline protocols and write CSVs, Markdown summary, and optional plots."""
    exp_cfg = load_yaml_config(config_path)
    ds_cfg = load_yaml_config(exp_cfg["experiment"].get("datasets_config", "configs/datasets.yaml"))

    df = load_manifest(manifest_path)
    resolved_subset = subset_tag or _infer_subset_tag(manifest_path)
    resolved_out_parent = (
        Path(output_dir)
        if output_dir is not None
        else Path(exp_cfg["experiment"]["runs_dir"]) / "results"
    )
    out_dir = resolved_out_parent / backbone
    out_dir.mkdir(parents=True, exist_ok=True)

    available_degs = discover_available_degradations(
        features_dir=features_dir,
        backbone=backbone,
        subset_tag=resolved_subset,
        requested_degradations=degradations,
        config_degradations=exp_cfg.get("extraction", {}).get("degradations"),
    )
    features_by_deg = load_degradation_feature_caches(
        df=df,
        features_dir=features_dir,
        backbone=backbone,
        subset_tag=resolved_subset,
        degradations=available_degs,
    )
    clean_feats = features_by_deg["clean"]

    clf_cfg = exp_cfg.get("classifiers", {})
    knn_cfg = clf_cfg.get("cosine_knn", {})
    lp_cfg = clf_cfg.get("linear_probe", {})
    classifier_factories = build_ojha_classifiers(
        k_values=knn_cfg.get("k_values", (1, 3, 5, 9)),
        scoring_mode=knn_cfg.get("scoring_mode", "class_margin"),
        chunk_size=int(knn_cfg.get("chunk_size", 1024)),
        c_grid=lp_cfg.get("c_grid", (0.01, 0.1, 1.0, 10.0, 100.0)),
        max_iter=int(lp_cfg.get("max_iter", 1000)),
        seed=int(seed),
    )

    df_1to5 = evaluate_one_to_five(
        df=df,
        features=clean_feats,
        classifier_factories=classifier_factories,
        datasets_cfg=ds_cfg,
        backbone=backbone,
        subset_tag=resolved_subset,
        real_policy=real_policy,
    )

    need_fitted = len(available_degs) > 1
    loao_out = evaluate_nested_loao(
        df=df,
        features=clean_feats,
        classifier_factories=classifier_factories,
        datasets_cfg=ds_cfg,
        backbone=backbone,
        subset_tag=resolved_subset,
        real_policy=real_policy,
        return_fitted=need_fitted,
    )
    cf_out = evaluate_cross_family(
        df=df,
        features=clean_feats,
        classifier_factories=classifier_factories,
        datasets_cfg=ds_cfg,
        backbone=backbone,
        subset_tag=resolved_subset,
        real_policy=real_policy,
        return_fitted=need_fitted,
    )

    if need_fitted:
        df_loao, fitted_loao = loao_out
        df_cf, fitted_cf = cf_out
        df_deg = evaluate_degradation_robustness(
            df=df,
            features_by_deg=features_by_deg,
            fitted_records=[*fitted_loao, *fitted_cf],
            backbone=backbone,
            subset_tag=resolved_subset,
        )
    else:
        df_loao = loao_out
        df_cf = cf_out
        df_deg = None

    p_1to5 = out_dir / "ojha_one_to_five_6x6_matrix.csv"
    p_loao = out_dir / "ojha_nested_loao_results.csv"
    p_cf = out_dir / "ojha_cross_family_results.csv"
    p_deg = out_dir / "ojha_degradation_robustness.csv"
    p_md = out_dir / "ojha_step02_summary.md"

    df_1to5.to_csv(p_1to5, index=False)
    df_loao.to_csv(p_loao, index=False)
    df_cf.to_csv(p_cf, index=False)

    if df_deg is not None:
        df_deg.to_csv(p_deg, index=False)
    else:
        p_deg = None  # type: ignore[assignment]

    summary_md = render_step02_summary_markdown(
        backbone=backbone,
        subset_tag=resolved_subset,
        real_policy=real_policy,
        n_manifest=len(df),
        df_1to5=df_1to5,
        df_loao=df_loao,
        df_cf=df_cf,
        df_deg=df_deg,
    )
    p_md.write_text(summary_md, encoding="utf-8")

    plot_paths: list[Path] = []
    if save_plots:
        plot_paths = save_ojha_plots(
            out_dir=out_dir,
            backbone=backbone,
            df_1to5=df_1to5,
            df_deg=df_deg,
        )

    return {
        "output_dir": out_dir,
        "backbone": backbone,
        "subset_tag": resolved_subset,
        "degradations": available_degs,
        "paths": {
            "one_to_five_csv": p_1to5,
            "nested_loao_csv": p_loao,
            "cross_family_csv": p_cf,
            "degradation_csv": p_deg,
            "summary_md": p_md,
            "plots": plot_paths,
        },
        "dataframes": {
            "one_to_five": df_1to5,
            "nested_loao": df_loao,
            "cross_family": df_cf,
            "degradation": df_deg,
        },
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 2.4: Evaluate Ojha Cosine k-NN & Linear Probe across all cross-generator protocols."
    )
    parser.add_argument("--manifest", required=True, help="Step 1 manifest CSV path.")
    parser.add_argument(
        "--features-dir",
        default=None,
        help="Directory containing cached Step 2.2 .npy features (default: <runs_dir>/features).",
    )
    parser.add_argument(
        "--backbone",
        choices=sorted(BACKBONE_SPECS.keys()),
        default="clip_vit_l14",
        help="Backbone name matching cached .npy files (default: clip_vit_l14).",
    )
    parser.add_argument(
        "--subset-tag",
        default=None,
        help="Subset cache tag (default: inferred from manifest filename).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Parent output directory; writes into <output_dir>/<backbone>/.",
    )
    parser.add_argument(
        "--config",
        default="configs/exp_ojha_baseline.yaml",
        help="Experiment YAML config (default: configs/exp_ojha_baseline.yaml).",
    )
    parser.add_argument(
        "--degradations",
        nargs="+",
        default=None,
        help="Optional comma- or space-separated list of degradations to evaluate.",
    )
    parser.add_argument(
        "--real-policy",
        choices=["matched_attack", "all_split"],
        default="matched_attack",
        help="Real-image selection policy per fold (default: matched_attack).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Disable optional PNG heatmaps and degradation curve generation.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for Linear Probe LogisticRegression (default: 42).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    exp_cfg = load_yaml_config(args.config)
    features_dir = (
        Path(args.features_dir)
        if args.features_dir
        else Path(exp_cfg["experiment"]["runs_dir"]) / "features"
    )
    parsed_degs = _parse_degradations_arg(args.degradations)
    cfg_save_plots = bool(exp_cfg.get("evaluation", {}).get("save_plots", True))
    save_plots = cfg_save_plots and (not args.no_plots)

    res = run_ojha_protocol_evaluation(
        manifest_path=args.manifest,
        features_dir=features_dir,
        backbone=args.backbone,
        subset_tag=args.subset_tag,
        output_dir=args.output_dir,
        config_path=args.config,
        degradations=parsed_degs,
        real_policy=args.real_policy,
        save_plots=save_plots,
        seed=args.seed,
    )

    df_1to5 = res["dataframes"]["one_to_five"]
    df_loao = res["dataframes"]["nested_loao"]
    unseen_1to5 = df_1to5[df_1to5["is_unseen"]]

    print(
        f"[Step 2.4 OK] Evaluated '{res['backbone']}' ({res['subset_tag']}) across "
        f"degradations={res['degradations']} -> {res['output_dir']}"
    )
    print(f"  - 6x6 matrix (1->5)   : {res['paths']['one_to_five_csv']} ({len(df_1to5)} rows)")
    print(f"  - Nested LOAO         : {res['paths']['nested_loao_csv']} ({len(df_loao)} rows)")
    print(
        f"  - Cross-Family        : {res['paths']['cross_family_csv']} "
        f"({len(res['dataframes']['cross_family'])} rows)"
    )
    if res["paths"]["degradation_csv"] is not None:
        print(
            f"  - Degradation suite   : {res['paths']['degradation_csv']} "
            f"({len(res['dataframes']['degradation'])} rows)"
        )
    print(f"  - Markdown scoreboard : {res['paths']['summary_md']}")
    if res["paths"]["plots"]:
        print(f"  - Saved PNG plots     : {len(res['paths']['plots'])} files")

    print("\nQuick Summary (Unseen 1->5 AUROC | Nested LOAO AUROC | Nested LOAO FNR%):")
    for clf in dict.fromkeys(df_loao["classifier"].tolist()):
        u_auc = float(unseen_1to5[unseen_1to5["classifier"] == clf]["AUROC"].mean())
        l_sub = df_loao[df_loao["classifier"] == clf]
        l_auc = float(l_sub["AUROC"].mean())
        l_fnr = float(l_sub["FNR_pct"].mean())
        print(f"  {clf:<18s}: 1->5 AUROC={u_auc:.4f} | LOAO AUROC={l_auc:.4f} | LOAO FNR={l_fnr:.2f}%")


if __name__ == "__main__":
    main()
