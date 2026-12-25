"""Step 2 — UniversalFakeDetect (Ojha et al., CVPR 2023) Frozen ViT-L/14 Baselines.

Modules (in execution order):
  1. ``s01_vision_backbone_loader``                 — CLIP ViT-L/14 (pre-proj 1024-d CLS), DINOv2 ViT-L/14, dummy_cpu
  2. ``s02_extract_frozen_vit_features``            — Resumable L2-normalized ``.npy`` feature cache extraction
  3. ``s03_ojha_cosine_knn_and_linear_probe``       — Pure NumPy/scikit-learn Cosine k-NN & Linear Probe classifiers
  4. ``s04_evaluate_ojha_cross_generator_protocols``— 6x6 (1->5), Nested LOAO, Cross-Family & Sec. 4.6 degradations
  5. ``run_step02_ojha_baselines_pipeline``         — Master runner executing Steps 2.1 -> 2.4 in order
"""

from __future__ import annotations

import importlib
from typing import Any

_S01 = "deepfake_gen.step02_ojha_baselines.s01_vision_backbone_loader"
_S02 = "deepfake_gen.step02_ojha_baselines.s02_extract_frozen_vit_features"
_S03 = "deepfake_gen.step02_ojha_baselines.s03_ojha_cosine_knn_and_linear_probe"
_S04 = "deepfake_gen.step02_ojha_baselines.s04_evaluate_ojha_cross_generator_protocols"

_EXPORTS: dict[str, tuple[str, str]] = {
    # Step 2.1 — Vision backbones
    "BACKBONE_SPECS": (_S01, "BACKBONE_SPECS"),
    "BackboneSpec": (_S01, "BackboneSpec"),
    "DummyCPUBackbone": (_S01, "DummyCPUBackbone"),
    "HAS_TORCH": (_S01, "HAS_TORCH"),
    "get_backbone_spec": (_S01, "get_backbone_spec"),
    "l2_normalize_numpy": (_S01, "l2_normalize_numpy"),
    "load_vision_backbone": (_S01, "load_vision_backbone"),
    # Step 2.2 — Feature extraction & .npy cache
    "compute_manifest_signature": (_S02, "compute_manifest_signature"),
    "extract_features_to_cache": (_S02, "extract_features_to_cache"),
    "feature_cache_paths": (_S02, "feature_cache_paths"),
    "load_cached_features": (_S02, "load_cached_features"),
    # Step 2.3 — Cosine k-NN & Linear Probe
    "CosineKNNClassifier": (_S03, "CosineKNNClassifier"),
    "LinearProbeClassifier": (_S03, "LinearProbeClassifier"),
    "evaluate_classifier_on_fold": (_S03, "evaluate_classifier_on_fold"),
    "evaluate_fitted_classifier": (_S03, "evaluate_fitted_classifier"),
    "fit_and_calibrate_classifier": (_S03, "fit_and_calibrate_classifier"),
    # Step 2.4 — Cross-generator protocol evaluation & reporting
    "build_ojha_classifiers": (_S04, "build_ojha_classifiers"),
    "discover_available_degradations": (_S04, "discover_available_degradations"),
    "evaluate_cross_family": (_S04, "evaluate_cross_family"),
    "evaluate_degradation_robustness": (_S04, "evaluate_degradation_robustness"),
    "evaluate_nested_loao": (_S04, "evaluate_nested_loao"),
    "evaluate_one_to_five": (_S04, "evaluate_one_to_five"),
    "load_degradation_feature_caches": (_S04, "load_degradation_feature_caches"),
    "render_step02_summary_markdown": (_S04, "render_step02_summary_markdown"),
    "run_ojha_protocol_evaluation": (_S04, "run_ojha_protocol_evaluation"),
    "save_ojha_plots": (_S04, "save_ojha_plots"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        mod_name, attr_name = _EXPORTS[name]
        module = importlib.import_module(mod_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
