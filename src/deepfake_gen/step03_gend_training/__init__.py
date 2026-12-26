"""Step 3 — GenD Core (LayerNorm-Only PEFT ~0.03% + Hyperspherical Alignment & Uniformity).

Modules (in execution order):
  1. ``s01_gend_hyperspherical_losses``        — CE + alpha * L_align + beta * L_uniform (fp32 distances)
  2. ``s02_gend_layernorm_classifier``         — GenDClassifier (LN-only ~0.03%), DummyCPUGenDModel, <1 MB ckpts
  3. ``s03_train_gend_colab_trainer``          — Colab Pro bf16 / T4 fp16 trainer with --resume & unseen-val selection
  4. ``s04_evaluate_gend_checkpoints``         — Unseen-test + Sec. 4.6 degradation & Step 2 ablation scoreboard
  5. ``run_step03_gend_training_pipeline``     — Master Step 3 orchestrator (s01 -> s02 -> s03 -> s04)
"""

from __future__ import annotations

import importlib
from typing import Any

_S01 = "deepfake_gen.step03_gend_training.s01_gend_hyperspherical_losses"
_S02 = "deepfake_gen.step03_gend_training.s02_gend_layernorm_classifier"
_S03 = "deepfake_gen.step03_gend_training.s03_train_gend_colab_trainer"
_S04 = "deepfake_gen.step03_gend_training.s04_evaluate_gend_checkpoints"
_RUN = "deepfake_gen.step03_gend_training.run_step03_gend_training_pipeline"

_EXPORTS: dict[str, tuple[str, str]] = {
    # Step 3.1 — Hyperspherical losses
    "HAS_TORCH": (_S01, "HAS_TORCH"),
    "GenDLoss": (_S01, "GenDLoss"),
    "compute_alignment_loss_numpy": (_S01, "compute_alignment_loss_numpy"),
    "compute_cross_entropy_numpy": (_S01, "compute_cross_entropy_numpy"),
    "compute_gend_loss_numpy": (_S01, "compute_gend_loss_numpy"),
    "compute_uniformity_loss_numpy": (_S01, "compute_uniformity_loss_numpy"),
    # Step 3.2 — GenD LayerNorm classifier & lightweight <1 MB checkpoints
    "ABLATION_MODES": (_S02, "ABLATION_MODES"),
    "DummyCPUGenDModel": (_S02, "DummyCPUGenDModel"),
    "GenDClassifier": (_S02, "GenDClassifier"),
    "build_gend_model": (_S02, "build_gend_model"),
    "infer_logit_scale_init_from_checkpoint": (_S02, "infer_logit_scale_init_from_checkpoint"),
    "load_lightweight_checkpoint": (_S02, "load_lightweight_checkpoint"),
    "save_lightweight_checkpoint": (_S02, "save_lightweight_checkpoint"),
    # Step 3.3 — Colab Pro bf16 trainer & LR scheduler
    "AlignedFaceCropTransform": (_S03, "AlignedFaceCropTransform"),
    "CosineCyclicLRScheduler": (_S03, "CosineCyclicLRScheduler"),
    "build_gend_eval_transform": (_S03, "build_gend_eval_transform"),
    "build_gend_train_transform": (_S03, "build_gend_train_transform"),
    "default_config_for_backbone": (_S03, "default_config_for_backbone"),
    "logits_to_fake_scores": (_S03, "logits_to_fake_scores"),
    "resolve_protocol_fold": (_S03, "resolve_protocol_fold"),
    "resolve_training_precision": (_S03, "resolve_training_precision"),
    "train_gend_fold": (_S03, "train_gend_fold"),
    # Step 3.4 — Checkpoint evaluation & ablation scoreboard
    "build_ablation_comparison_table": (_S04, "build_ablation_comparison_table"),
    "discover_gend_checkpoints": (_S04, "discover_gend_checkpoints"),
    "evaluate_gend_checkpoint": (_S04, "evaluate_gend_checkpoint"),
    "render_step03_summary_markdown": (_S04, "render_step03_summary_markdown"),
    "save_gend_plots": (_S04, "save_gend_plots"),
    # Master runner helper
    "build_step03_commands": (_RUN, "build_step03_commands"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        mod_name, attr_name = _EXPORTS[name]
        module = importlib.import_module(mod_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
