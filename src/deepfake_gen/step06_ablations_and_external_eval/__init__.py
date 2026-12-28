"""Step 6 — Controlled Ablation Ladder, BIOSIG-Exact Classifiers, LoRA Q/V, Calibration & Tier 5 External Eval."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BiosigRBFSVCClassifier": (
        "deepfake_gen.step06_ablations_and_external_eval.s01_biosig_classifiers_and_naive_cnn",
        "BiosigRBFSVCClassifier",
    ),
    "BiosigRandomForestClassifier": (
        "deepfake_gen.step06_ablations_and_external_eval.s01_biosig_classifiers_and_naive_cnn",
        "BiosigRandomForestClassifier",
    ),
    "DummyCPUCNNModel": (
        "deepfake_gen.step06_ablations_and_external_eval.s01_biosig_classifiers_and_naive_cnn",
        "DummyCPUCNNModel",
    ),
    "run_biosig_exact_classifiers": (
        "deepfake_gen.step06_ablations_and_external_eval.s01_biosig_classifiers_and_naive_cnn",
        "run_biosig_exact_classifiers",
    ),
    "train_and_eval_naive_cnn_protocol": (
        "deepfake_gen.step06_ablations_and_external_eval.s01_biosig_classifiers_and_naive_cnn",
        "train_and_eval_naive_cnn_protocol",
    ),
    "DummyCPULoRAGenDModel": (
        "deepfake_gen.step06_ablations_and_external_eval.s02_controlled_ablations_lora_and_calibration",
        "DummyCPULoRAGenDModel",
    ),
    "build_lora_gend_model": (
        "deepfake_gen.step06_ablations_and_external_eval.s02_controlled_ablations_lora_and_calibration",
        "build_lora_gend_model",
    ),
    "train_and_eval_lora_gend_fold": (
        "deepfake_gen.step06_ablations_and_external_eval.s02_controlled_ablations_lora_and_calibration",
        "train_and_eval_lora_gend_fold",
    ),
    "run_controlled_ablation_ladder": (
        "deepfake_gen.step06_ablations_and_external_eval.s02_controlled_ablations_lora_and_calibration",
        "run_controlled_ablation_ladder",
    ),
    "fit_temperature_scaling": (
        "deepfake_gen.step06_ablations_and_external_eval.s02_controlled_ablations_lora_and_calibration",
        "fit_temperature_scaling",
    ),
    "apply_temperature_scaling": (
        "deepfake_gen.step06_ablations_and_external_eval.s02_controlled_ablations_lora_and_calibration",
        "apply_temperature_scaling",
    ),
    "combine_calibrated_ensemble": (
        "deepfake_gen.step06_ablations_and_external_eval.s02_controlled_ablations_lora_and_calibration",
        "combine_calibrated_ensemble",
    ),
    "run_posthoc_calibration_benchmark": (
        "deepfake_gen.step06_ablations_and_external_eval.s02_controlled_ablations_lora_and_calibration",
        "run_posthoc_calibration_benchmark",
    ),
    "compute_bootstrap_ci": (
        "deepfake_gen.step06_ablations_and_external_eval.s03_external_dataset_builder_and_eval",
        "compute_bootstrap_ci",
    ),
    "prepare_external_dataset": (
        "deepfake_gen.step06_ablations_and_external_eval.s03_external_dataset_builder_and_eval",
        "prepare_external_dataset",
    ),
    "evaluate_all_models_on_external": (
        "deepfake_gen.step06_ablations_and_external_eval.s03_external_dataset_builder_and_eval",
        "evaluate_all_models_on_external",
    ),
    "build_step06_report": (
        "deepfake_gen.step06_ablations_and_external_eval.s04_build_step06_report_and_figures",
        "build_step06_report",
    ),
    "build_step06_commands": (
        "deepfake_gen.step06_ablations_and_external_eval.run_step06_pipeline",
        "build_step06_commands",
    ),
    "prepare_paired_ffhq_manifest": (
        "deepfake_gen.step06_ablations_and_external_eval.s05_paired_and_paper_enhancements",
        "prepare_paired_ffhq_manifest",
    ),
    "extract_enhanced_external_features": (
        "deepfake_gen.step06_ablations_and_external_eval.s05_paired_and_paper_enhancements",
        "extract_enhanced_external_features",
    ),
    "run_ojha_enhanced_paired_and_aug": (
        "deepfake_gen.step06_ablations_and_external_eval.s05_paired_and_paper_enhancements",
        "run_ojha_enhanced_paired_and_aug",
    ),
    "run_gend_paired_slerp_and_multifamily": (
        "deepfake_gen.step06_ablations_and_external_eval.s05_paired_and_paper_enhancements",
        "run_gend_paired_slerp_and_multifamily",
    ),
    "run_step06_paper_enhancements": (
        "deepfake_gen.step06_ablations_and_external_eval.s05_paired_and_paper_enhancements",
        "run_step06_paper_enhancements",
    ),
}

__all__ = list(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_path, attr_name = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_path)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
