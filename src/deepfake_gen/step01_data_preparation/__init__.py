"""Step 1 — Zero-Leakage HQReenact Data Preparation, Sharding, Datasets & Augmentations.

Modules (in execution order):
  1. ``s01_build_zero_leakage_manifest_and_protocols`` — Scan, zero-leakage splits, subsets, stats, protocols, FFHQ pairing
  2. ``s02_augmentations_and_degradation_suite``       — GenD training augmentations & Sec. 4.6 evaluation degradations
  3. ``s03_face_crop_and_pack_colab_tar_shards``       — Optional 1.3x aligned face crop (224x224 PNG) & .tar shard packer
  4. ``s04_pytorch_dataset_and_paired_batch_sampler``  — ``HQReenactDataset`` & ``PairedBatchSampler``
  5. ``run_step01_data_preparation_pipeline``          — Master runner executing Steps 1.1 -> 1.4 in order
"""

from __future__ import annotations

import importlib
from typing import Any

_S01 = "deepfake_gen.step01_data_preparation.s01_build_zero_leakage_manifest_and_protocols"
_S02 = "deepfake_gen.step01_data_preparation.s02_augmentations_and_degradation_suite"
_S03 = "deepfake_gen.step01_data_preparation.s03_face_crop_and_pack_colab_tar_shards"
_S04 = "deepfake_gen.step01_data_preparation.s04_pytorch_dataset_and_paired_batch_sampler"

_EXPORTS: dict[str, tuple[str, str]] = {
    # Step 1.1 — Manifest, splits, protocols, pairing
    "MANIFEST_COLUMNS": (_S01, "MANIFEST_COLUMNS"),
    "ProtocolFold": (_S01, "ProtocolFold"),
    "apply_protocol_fold": (_S01, "apply_protocol_fold"),
    "assign_subject_splits": (_S01, "assign_subject_splits"),
    "build_paired_train_manifest": (_S01, "build_paired_train_manifest"),
    "build_subset_manifest": (_S01, "build_subset_manifest"),
    "check_subset_representativeness": (_S01, "check_subset_representativeness"),
    "format_representativeness_report": (_S01, "format_representativeness_report"),
    "get_attack_eval_mask": (_S01, "get_attack_eval_mask"),
    "get_fold_masks": (_S01, "get_fold_masks"),
    "get_protocol_folds": (_S01, "get_protocol_folds"),
    "load_manifest": (_S01, "load_manifest"),
    "save_manifest": (_S01, "save_manifest"),
    "scan_hqreenact": (_S01, "scan_hqreenact"),
    "verify_zero_subject_leakage": (_S01, "verify_zero_subject_leakage"),
    # Step 1.2 — Augmentations & Sec. 4.6 degradations
    "CLIP_MEAN": (_S02, "CLIP_MEAN"),
    "CLIP_STD": (_S02, "CLIP_STD"),
    "IMAGENET_MEAN": (_S02, "IMAGENET_MEAN"),
    "IMAGENET_STD": (_S02, "IMAGENET_STD"),
    "Compose": (_S02, "Compose"),
    "GaussianBlurDegradation": (_S02, "GaussianBlurDegradation"),
    "IdentityDegradation": (_S02, "IdentityDegradation"),
    "JPEGDegradation": (_S02, "JPEGDegradation"),
    "RandomAffine": (_S02, "RandomAffine"),
    "RandomColorJitter": (_S02, "RandomColorJitter"),
    "RandomGaussianBlur": (_S02, "RandomGaussianBlur"),
    "RandomHorizontalFlip": (_S02, "RandomHorizontalFlip"),
    "RandomJPEGCompression": (_S02, "RandomJPEGCompression"),
    "Resize": (_S02, "Resize"),
    "ResizeDegradation": (_S02, "ResizeDegradation"),
    "ToNormalizedArray": (_S02, "ToNormalizedArray"),
    "ToNormalizedTensor": (_S02, "ToNormalizedTensor"),
    "build_eval_degradation_suite": (_S02, "build_eval_degradation_suite"),
    "build_train_augmentations": (_S02, "build_train_augmentations"),
    "get_eval_degradation": (_S02, "get_eval_degradation"),
    # Step 1.3 — Aligned face crop & .tar shard packer
    "crop_face_image": (_S03, "crop_face_image"),
    "detect_face_bbox": (_S03, "detect_face_bbox"),
    "expand_face_bbox": (_S03, "expand_face_bbox"),
    "pack_subset_to_tar_shards": (_S03, "pack_subset_to_tar_shards"),
    "unpack_tar_shards": (_S03, "unpack_tar_shards"),
    # Step 1.4 — Dataset & PairedBatchSampler
    "HAS_TORCH": (_S04, "HAS_TORCH"),
    "HQReenactDataset": (_S04, "HQReenactDataset"),
    "PairedBatchSampler": (_S04, "PairedBatchSampler"),
    "build_dataloader": (_S04, "build_dataloader"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        mod_name, attr_name = _EXPORTS[name]
        module = importlib.import_module(mod_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
