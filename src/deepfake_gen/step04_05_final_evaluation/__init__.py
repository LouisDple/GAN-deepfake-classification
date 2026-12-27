"""Steps 4 & 5 — Multi-Backbone Probability Ensembling, Multi-Layer Patch-CAM & Final Scoreboard.

Modules (in execution order):
  1. ``s01_ensemble_gend_models``                    — Zero-cost GenD-CLIP + GenD-DINOv2 probability ensembling
  2. ``s02_patch_cam_border_diagnostics``            — Strategic L6->L12->L18->L24 face-overlay Patch-CAM & CAM_bord_%
  3. ``s03_paired_ffhq_training_helper``             — Optional toggleable Phase 4 Exp A FFHQ paired training helper
  4. ``s04_build_final_cross_generator_scoreboard``  — Master scoreboard, HQReenact BIOSIG 2026 benchmark & 4 PNG figures
  5. ``run_step04_05_final_evaluation_pipeline``     — Master Steps 4 & 5 orchestrator (s01 -> s02 -> s03 -> s04)
"""

from __future__ import annotations

import importlib
from typing import Any

_S01 = "deepfake_gen.step04_05_final_evaluation.s01_ensemble_gend_models"
_S02 = "deepfake_gen.step04_05_final_evaluation.s02_patch_cam_border_diagnostics"
_S03 = "deepfake_gen.step04_05_final_evaluation.s03_paired_ffhq_training_helper"
_S04 = "deepfake_gen.step04_05_final_evaluation.s04_build_final_cross_generator_scoreboard"
_RUN = "deepfake_gen.step04_05_final_evaluation.run_step04_05_final_evaluation_pipeline"

_EXPORTS: dict[str, tuple[str, str]] = {
    # Step 4.1 — Zero-cost probability ensembling
    "DEFAULT_FAST_DEGRADATIONS": (_S01, "DEFAULT_FAST_DEGRADATIONS"),
    "DEGRADATION_CSV_COLUMNS": (_S01, "DEGRADATION_CSV_COLUMNS"),
    "TEST_CSV_COLUMNS": (_S01, "TEST_CSV_COLUMNS"),
    "combine_ensemble_probabilities": (_S01, "combine_ensemble_probabilities"),
    "compute_softmax_fake_probs": (_S01, "compute_softmax_fake_probs"),
    "discover_paired_backbone_checkpoints": (_S01, "discover_paired_backbone_checkpoints"),
    "evaluate_gend_ensemble": (_S01, "evaluate_gend_ensemble"),
    "tune_ensemble_weight_on_val": (_S01, "tune_ensemble_weight_on_val"),
    # Step 4.2 — Strategic multi-layer face-overlay Patch-CAM & CAM_bord_%
    "DEFAULT_STRATEGIC_LAYERS": (_S02, "DEFAULT_STRATEGIC_LAYERS"),
    "PHASE1_DIAGNOSTIC_WORST_FOCUS_RATIO": (_S02, "PHASE1_DIAGNOSTIC_WORST_FOCUS_RATIO"),
    "PHASE2_BASELINE_RANGE": (_S02, "PHASE2_BASELINE_RANGE"),
    "border_energy_ratio": (_S02, "border_energy_ratio"),
    "center_vs_border_density_ratio": (_S02, "center_vs_border_density_ratio"),
    "compare_frozen_vs_gend_layer_evolution": (_S02, "compare_frozen_vs_gend_layer_evolution"),
    "compute_effective_face_center_frac": (_S02, "compute_effective_face_center_frac"),
    "compute_layer_heatmaps": (_S02, "compute_layer_heatmaps"),
    "extract_multilayer_spatial_tokens": (_S02, "extract_multilayer_spatial_tokens"),
    "select_balanced_patch_cam_samples": (_S02, "select_balanced_patch_cam_samples"),
    "uniform_border_baseline_pct": (_S02, "uniform_border_baseline_pct"),
    # Step 4.3 — Optional toggleable FFHQ paired training helper
    "check_ffhq_availability": (_S03, "check_ffhq_availability"),
    "compare_unpaired_vs_paired_results": (_S03, "compare_unpaired_vs_paired_results"),
    "prepare_paired_training_manifest": (_S03, "prepare_paired_training_manifest"),
    # Step 5.4 — Final master scoreboard & HQReenact BIOSIG 2026 benchmark
    "CANONICAL_GENERATORS": (_S04, "CANONICAL_GENERATORS"),
    "DEFAULT_BIOSIG2026_PAPER_REF": (_S04, "DEFAULT_BIOSIG2026_PAPER_REF"),
    "build_degradation_comparison_df": (_S04, "build_degradation_comparison_df"),
    "build_final_scoreboard": (_S04, "build_final_scoreboard"),
    "build_hqreenact_paper_comparison_df": (_S04, "build_hqreenact_paper_comparison_df"),
    "build_master_scoreboard_df": (_S04, "build_master_scoreboard_df"),
    "load_all_project_results": (_S04, "load_all_project_results"),
    "render_final_scoreboard_markdown": (_S04, "render_final_scoreboard_markdown"),
    "save_final_scoreboard_figures": (_S04, "save_final_scoreboard_figures"),
    # Master orchestrator
    "build_step04_05_commands": (_RUN, "build_step04_05_commands"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        mod_name, attr_name = _EXPORTS[name]
        module = importlib.import_module(mod_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
