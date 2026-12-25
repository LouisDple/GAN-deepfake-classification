"""Shared I/O, environment resolution, deterministic seeding, and evaluation metrics."""

from .io import detect_runtime_env, load_yaml_config, resolve_repo_root, seed_everything
from .metrics import (
    calibrate_eer_threshold,
    compute_detection_metrics,
    summarize_metric_rows,
)

__all__ = [
    "calibrate_eer_threshold",
    "compute_detection_metrics",
    "detect_runtime_env",
    "load_yaml_config",
    "resolve_repo_root",
    "seed_everything",
    "summarize_metric_rows",
]
