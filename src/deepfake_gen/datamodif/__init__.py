"""Data manifests, paired real-fake builders, face preprocessing, datasets, and augmentations."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    # augmentations
    "CLIP_MEAN": ("deepfake_gen.data.augmentations", "CLIP_MEAN"),
    "CLIP_STD": ("deepfake_gen.data.augmentations", "CLIP_STD"),
    "IMAGENET_MEAN": ("deepfake_gen.data.augmentations", "IMAGENET_MEAN"),
    "IMAGENET_STD": ("deepfake_gen.data.augmentations", "IMAGENET_STD"),
    "Compose": ("deepfake_gen.data.augmentations", "Compose"),
    "GaussianBlurDegradation": ("deepfake_gen.data.augmentations", "GaussianBlurDegradation"),
    "IdentityDegradation": ("deepfake_gen.data.augmentations", "IdentityDegradation"),
    "JPEGDegradation": ("deepfake_gen.data.augmentations", "JPEGDegradation"),
    "RandomAffine": ("deepfake_gen.data.augmentations", "RandomAffine"),
    "RandomColorJitter": ("deepfake_gen.data.augmentations", "RandomColorJitter"),
    "RandomGaussianBlur": ("deepfake_gen.data.augmentations", "RandomGaussianBlur"),
    "RandomHorizontalFlip": ("deepfake_gen.data.augmentations", "RandomHorizontalFlip"),
    "RandomJPEGCompression": ("deepfake_gen.data.augmentations", "RandomJPEGCompression"),
    "Resize": ("deepfake_gen.data.augmentations", "Resize"),
    "ResizeDegradation": ("deepfake_gen.data.augmentations", "ResizeDegradation"),
    "ToNormalizedArray": ("deepfake_gen.data.augmentations", "ToNormalizedArray"),
    "ToNormalizedTensor": ("deepfake_gen.data.augmentations", "ToNormalizedTensor"),
    "build_eval_degradation_suite": (
        "deepfake_gen.data.augmentations",
        "build_eval_degradation_suite",
    ),
    "build_train_augmentations": ("deepfake_gen.data.augmentations", "build_train_augmentations"),
    "get_eval_degradation": ("deepfake_gen.data.augmentations", "get_eval_degradation"),
    # datasets
    "HAS_TORCH": ("deepfake_gen.data.datasets", "HAS_TORCH"),
    "HQReenactDataset": ("deepfake_gen.data.datasets", "HQReenactDataset"),
    "PairedBatchSampler": ("deepfake_gen.data.datasets", "PairedBatchSampler"),
    "build_dataloader": ("deepfake_gen.data.datasets", "build_dataloader"),
    # manifest
    "MANIFEST_COLUMNS": ("deepfake_gen.data.manifest", "MANIFEST_COLUMNS"),
    "ProtocolFold": ("deepfake_gen.data.manifest", "ProtocolFold"),
    "apply_protocol_fold": ("deepfake_gen.data.manifest", "apply_protocol_fold"),
    "assign_subject_splits": ("deepfake_gen.data.manifest", "assign_subject_splits"),
    "build_paired_train_manifest": ("deepfake_gen.data.manifest", "build_paired_train_manifest"),
    "build_subset_manifest": ("deepfake_gen.data.manifest", "build_subset_manifest"),
    "check_subset_representativeness": (
        "deepfake_gen.data.manifest",
        "check_subset_representativeness",
    ),
    "format_representativeness_report": (
        "deepfake_gen.data.manifest",
        "format_representativeness_report",
    ),
    "get_attack_eval_mask": ("deepfake_gen.data.manifest", "get_attack_eval_mask"),
    "get_fold_masks": ("deepfake_gen.data.manifest", "get_fold_masks"),
    "get_protocol_folds": ("deepfake_gen.data.manifest", "get_protocol_folds"),
    "load_manifest": ("deepfake_gen.data.manifest", "load_manifest"),
    "save_manifest": ("deepfake_gen.data.manifest", "save_manifest"),
    "scan_hqreenact": ("deepfake_gen.data.manifest", "scan_hqreenact"),
    "verify_zero_subject_leakage": ("deepfake_gen.data.manifest", "verify_zero_subject_leakage"),
    # preprocess
    "crop_face_image": ("deepfake_gen.data.preprocess", "crop_face_image"),
    "detect_face_bbox": ("deepfake_gen.data.preprocess", "detect_face_bbox"),
    "expand_face_bbox": ("deepfake_gen.data.preprocess", "expand_face_bbox"),
    "pack_subset_to_tar_shards": ("deepfake_gen.data.preprocess", "pack_subset_to_tar_shards"),
    "unpack_tar_shards": ("deepfake_gen.data.preprocess", "unpack_tar_shards"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        mod_name, attr_name = _EXPORTS[name]
        module = importlib.import_module(mod_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
