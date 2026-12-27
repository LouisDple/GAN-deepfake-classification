"""Step 4.1 — Zero-Cost Multi-Backbone Probability Ensembling (GenD-CLIP + GenD-DINOv2).

================================================================================
PURPOSE IN THE CROSS-GENERATOR PIPELINE (STEPS 4 & 5)
================================================================================
Combines complementary Step 3 lightweight (<1 MB) GenD checkpoints — e.g.,
``GenD-CLIP ViT-L/14`` (semantic / text-aligned artifacts, strong on ``latent_to_warping``
and JPEG robustness) + ``GenD-DINOv2 ViT-L/14`` (dense geometric facial features,
strong on ``HyperReenact`` FNR and Gaussian blur) — via zero-training **probability
ensembling**:

    p_ens(x) = w_clip * softmax(logits_clip(x))_1 + w_dino * softmax(logits_dino(x))_1

Strict Cross-Generator Calibration Discipline:
  1. Both backbones are evaluated on the fold's strictly held-out **unseen validation
     generator** (clean) to compute ``p_val_clip`` and ``p_val_dino``.
  2. Equal-weight 50/50 ensemble threshold ``thr_val_eq`` is calibrated strictly on
     unseen ``val`` via ``calibrate_eer_threshold(y_val, p_val_eq)``.
  3. Optional validation weight tuning selects ``w_clip`` over the coarse grid
     ``{0.0, 0.25, 0.5, 0.75, 1.0}`` strictly maximizing unseen ``val`` AUROC
     (tie-breaking on lowest ``val_D_EER_pct`` then closest to ``0.5``), and freezes
     ``thr_val_tuned`` strictly on unseen ``val``.
  4. Held-out unseen ``test`` generator(s) — both clean and across GenD Sec. 4.6
     degradations — are evaluated using ONLY those frozen validation thresholds!

Outputs written into ``<output-dir>`` (default: ``runs/step04_05_final_evaluation/ensemble``):
  - ``ensemble_test_results.csv`` (individual backbones + 50/50 ensemble + val-tuned ensemble)
  - ``ensemble_per_generator_results.csv`` (zero-extra-cost per-generator breakdown across multi-attack folds)
  - ``ensemble_degradation_robustness.csv`` (clean + Sec. 4.6 degradations)
  - ``ensemble_summary.json``

================================================================================
WHERE TO RUN (LOCAL CPU vs. GOOGLE COLAB PRO)
================================================================================
- **LOCAL LINUX CPU:** Instant unit tests & ``--dry-run`` on synthetic ``dummy_cpu``
  checkpoints (zero PyTorch / zero downloads required).
- **GOOGLE COLAB PRO (L4 / A100 GPU):** Evaluates your already-trained Step 3
  ``clip_vit_l14`` and ``dinov2_vit_l14`` ``<1 MB`` checkpoints in ~1–2 minutes
  against `/content/data/` SSD!

================================================================================
HOW TO EXECUTE IN YOUR UBUNTU TERMINAL (SIMPLE COMMANDS)
================================================================================
Run ``source .venv/bin/activate`` once in your terminal, then:

1. Evaluate paired CLIP + DINOv2 GenD checkpoints on Google Colab Pro GPU:
     python3 src/deepfake_gen/step04_05_final_evaluation/s01_ensemble_gend_models.py --runs-dir runs/step03_gend_training --manifest /content/manifest_colab.csv --root-dir /content --protocol cross_family --output-dir runs/step04_05_final_evaluation/ensemble

2. Local CPU dry-run with two explicit dummy checkpoints:
     python3 src/deepfake_gen/step04_05_final_evaluation/s01_ensemble_gend_models.py --clip-checkpoint path/to/ckpt_a.pt --dino-checkpoint path/to/ckpt_b.pt --manifest runs/step01_data_preparation/manifests/hqreenact_fast_debug_zero_leakage_manifest.csv --degradations clean,jpeg_q40 --device cpu --dry-run --max-batches 2

================================================================================
CLI OPTIONS
================================================================================
  --config PATH            Step 4-5 YAML config (default: configs/eval_cross_generator.yaml)
  --runs-dir PATH          Step 3 runs root containing best_crossgen.pt checkpoints
  --clip-checkpoint PATH   Optional explicit first checkpoint (overrides --runs-dir discovery)
  --dino-checkpoint PATH   Optional explicit second checkpoint (overrides --runs-dir discovery)
  --manifest PATH          Step 1 zero-leakage manifest CSV (required)
  --root-dir PATH          Optional root folder resolving relative manifest paths
  --backbones A B          Two backbone names to pair (default: clip_vit_l14 dinov2_vit_l14)
  --ablation MODE          Ablation filter (default: full_gend)
  --protocol NAME          Optional filter: cross_family | nested_loao | one_to_five
  --fold NAME              Optional fold_name filter
  --degradations STR       Comma- or space-separated Sec. 4.6 degradations
  --no-tune-weights        Disable val weight grid search (evaluate 50/50 + individuals only)
  --output-dir PATH        Destination directory (default: runs/step04_05_final_evaluation/ensemble)
  --batch-size INT         Evaluation mini-batch size (default: 64)
  --device NAME            auto | cpu | cuda (default: auto)
  --dry-run                Evaluate capped balanced slices for fast smoke verification
  --max-batches INT        Max batches per split/degradation under --dry-run (default: 2)
  --seed INT               Deterministic seed (default: 42)
"""

from __future__ import annotations

import argparse
import contextlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from deepfake_gen.step01_data_preparation.s01_build_zero_leakage_manifest_and_protocols import (
    apply_protocol_fold,
    get_attack_eval_mask,
    get_protocol_folds,
    load_manifest,
)
from deepfake_gen.step01_data_preparation.s04_pytorch_dataset_and_paired_batch_sampler import (
    HQReenactDataset,
)
from deepfake_gen.step02_ojha_baselines.s01_vision_backbone_loader import get_backbone_spec
from deepfake_gen.step03_gend_training.s02_gend_layernorm_classifier import (
    build_gend_model,
    infer_logit_scale_init_from_checkpoint,
    load_lightweight_checkpoint,
)
from deepfake_gen.step03_gend_training.s03_train_gend_colab_trainer import (
    _extract_state_dict_from_ckpt,
    _is_numpy_dummy_model,
    build_gend_eval_transform,
    resolve_protocol_fold,
    resolve_training_precision,
    select_stratified_indices,
)
from deepfake_gen.utils.io import load_yaml_config, resolve_repo_root, seed_everything
from deepfake_gen.utils.metrics import calibrate_eer_threshold, compute_detection_metrics

try:
    import torch  # type: ignore[import-not-found]

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    torch = None  # type: ignore[assignment]

DEFAULT_FAST_DEGRADATIONS: tuple[str, ...] = (
    "clean",
    "jpeg_q80",
    "jpeg_q60",
    "jpeg_q40",
    "blur_sigma_1",
    "blur_sigma_2",
    "resize_112",
    "resize_64",
)

TEST_CSV_COLUMNS: tuple[str, ...] = (
    "model_name",
    "setup",
    "backbone",
    "ablation",
    "protocol",
    "fold_name",
    "train_attacks",
    "val_attacks",
    "test_attack",
    "is_unseen",
    "is_val_attack",
    "degradation",
    "weight_a",
    "weight_b",
    "n_test",
    "AUROC",
    "AP",
    "D_EER_pct",
    "threshold",
    "Err_pct",
    "FPR_pct",
    "FNR_pct",
    "BPCER_pct",
    "APCER_pct",
    "Acc_pct",
    "Balanced_Acc_pct",
    "val_AUROC",
    "val_AP",
    "val_D_EER_pct",
    "thr_val",
    "checkpoint_a",
    "checkpoint_b",
)

DEGRADATION_CSV_COLUMNS: tuple[str, ...] = (
    "model_name",
    "setup",
    "backbone",
    "ablation",
    "protocol",
    "fold_name",
    "test_attacks",
    "degradation",
    "weight_a",
    "weight_b",
    "n_test",
    "AUROC",
    "AP",
    "D_EER_pct",
    "threshold",
    "Err_pct",
    "FPR_pct",
    "FNR_pct",
    "BPCER_pct",
    "APCER_pct",
    "Acc_pct",
    "Balanced_Acc_pct",
    "clean_val_AUROC",
    "clean_val_D_EER_pct",
    "thr_val",
)


# ==============================================================================
# 1. Pure Math Helpers (Softmax Probabilities, Weighted Combination, Val Tuning)
# ==============================================================================


def compute_softmax_fake_probs(logits: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
    """Convert raw 2-class logits ``(N, 2)`` (or 1D log-odds) into fake probabilities in ``[0, 1]``."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim == 1:
        # 1D log-odds sigmoid fallback
        clipped = np.clip(arr, -60.0, 60.0)
        return (1.0 / (1.0 + np.exp(-clipped))).astype(np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"Expected logits with shape (N, 2) or (N,), got {arr.shape}.")
    shifted = arr[:, :2] - np.max(arr[:, :2], axis=-1, keepdims=True)
    exp_s = np.exp(shifted)
    probs = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
    return np.clip(probs[:, 1], 0.0, 1.0).astype(np.float64)


def combine_ensemble_probabilities(
    probs_by_backbone: Mapping[str, np.ndarray] | Sequence[np.ndarray],
    weights: Mapping[str, float] | Sequence[float] | None = None,
) -> np.ndarray:
    """Compute normalized weighted average of fake probabilities across models."""
    if isinstance(probs_by_backbone, Mapping):
        keys = list(probs_by_backbone.keys())
        arrays = [np.asarray(probs_by_backbone[k], dtype=np.float64).ravel() for k in keys]
        if weights is None:
            w_arr = np.ones(len(keys), dtype=np.float64)
        elif isinstance(weights, Mapping):
            w_arr = np.asarray([float(weights[k]) for k in keys], dtype=np.float64)
        else:
            w_arr = np.asarray(list(weights), dtype=np.float64)
    else:
        arrays = [np.asarray(a, dtype=np.float64).ravel() for a in probs_by_backbone]
        if weights is None:
            w_arr = np.ones(len(arrays), dtype=np.float64)
        elif isinstance(weights, Mapping):
            raise TypeError("Mapping weights require a Mapping for probs_by_backbone.")
        else:
            w_arr = np.asarray(list(weights), dtype=np.float64)

    if not arrays:
        raise ValueError("probs_by_backbone must contain at least one probability array.")
    if len(w_arr) != len(arrays):
        raise ValueError(
            f"Number of weights ({len(w_arr)}) must match number of models ({len(arrays)})."
        )
    if np.any(w_arr < 0.0) or float(np.sum(w_arr)) <= 0.0:
        raise ValueError(f"Ensemble weights must be non-negative with positive sum, got {w_arr.tolist()}.")

    n = len(arrays[0])
    for i, a in enumerate(arrays):
        if len(a) != n:
            raise ValueError(
                f"Probability length mismatch at model index {i}: expected {n}, got {len(a)}."
            )

    norm_w = w_arr / float(np.sum(w_arr))
    combined = np.zeros(n, dtype=np.float64)
    for w, a in zip(norm_w, arrays):
        combined += float(w) * a
    return np.clip(combined, 0.0, 1.0)


def tune_ensemble_weight_on_val(
    y_val: Sequence[int] | np.ndarray,
    probs_a: Sequence[float] | np.ndarray,
    probs_b: Sequence[float] | np.ndarray,
    weight_grid: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
) -> tuple[float, float, float]:
    """Select optimal ``w_a in weight_grid`` strictly on held-out unseen ``val`` AUROC.

    Tie-breaking order: highest ``val_AUROC``, lowest ``val_D_EER_pct``, closest to ``0.5``.
    Returns ``(best_w_a, best_val_auroc, best_val_eer_pct)``.
    """
    y = np.asarray(y_val, dtype=np.int64).ravel()
    pa = np.asarray(probs_a, dtype=np.float64).ravel()
    pb = np.asarray(probs_b, dtype=np.float64).ravel()
    if not weight_grid:
        raise ValueError("weight_grid must be non-empty.")

    best_key: tuple[float, float, float] | None = None
    best_result = (0.5, 0.0, 100.0)
    for raw_w in weight_grid:
        w_a = float(raw_w)
        if w_a < 0.0 or w_a > 1.0:
            raise ValueError(f"Weight {w_a} outside [0.0, 1.0].")
        p_ens = combine_ensemble_probabilities([pa, pb], [w_a, 1.0 - w_a])
        metrics = compute_detection_metrics(y, p_ens, threshold=None)
        auroc = float(metrics["AUROC"])
        eer = float(metrics["D_EER_pct"])
        # Maximize AUROC, minimize D-EER, prefer balanced 0.5 on exact ties.
        cand_key = (round(auroc, 8), -round(eer, 8), -abs(w_a - 0.5))
        if best_key is None or cand_key > best_key:
            best_key = cand_key
            best_result = (w_a, auroc, eer)
    return best_result


# ==============================================================================
# 2. Paired Backbone Checkpoint Discovery & Probability Inference
# ==============================================================================


def _parse_degradations_arg(raw_items: Sequence[str] | str | None) -> list[str]:
    if raw_items is None:
        return list(DEFAULT_FAST_DEGRADATIONS)
    items = [raw_items] if isinstance(raw_items, str) else list(raw_items)
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        for tok in str(item).split(","):
            deg = tok.strip()
            if deg and deg not in seen:
                out.append(deg)
                seen.add(deg)
    return out or ["clean"]


def discover_paired_backbone_checkpoints(
    runs_dir: str | Path,
    backbones: Sequence[str] = ("clip_vit_l14", "dinov2_vit_l14"),
    ablation: str | None = "full_gend",
    protocol: str | None = None,
    fold: str | None = None,
) -> list[dict[str, Any]]:
    """Discover matched ``best_crossgen.pt`` checkpoint pairs across two backbones."""
    if len(backbones) != 2:
        raise ValueError(f"Expected exactly 2 backbones for ensembling, got {list(backbones)}.")
    bb_a, bb_b = str(backbones[0]), str(backbones[1])
    root = Path(runs_dir)
    if not root.is_dir():
        return []

    grouped: dict[tuple[str, str, str], dict[str, Path]] = {}
    for p in sorted(root.rglob("best_crossgen.pt")):
        try:
            payload = load_lightweight_checkpoint(p, map_location="cpu")
            meta = payload.get("metadata", {})
        except Exception:
            continue
        bb = str(meta.get("backbone", ""))
        abl = str(meta.get("ablation", "full_gend"))
        proto = str(meta.get("protocol", ""))
        fld = str(meta.get("fold_name", ""))
        if bb not in (bb_a, bb_b):
            continue
        if ablation and abl != str(ablation):
            continue
        if protocol and proto != str(protocol):
            continue
        if fold and fld != str(fold):
            continue
        key = (proto, fld, abl)
        grouped.setdefault(key, {})[bb] = p

    pairs: list[dict[str, Any]] = []
    for (proto, fld, abl), mapping in sorted(grouped.items()):
        if bb_a in mapping and bb_b in mapping:
            pairs.append(
                {
                    "protocol": proto,
                    "fold_name": fld,
                    "ablation": abl,
                    "backbone_a": bb_a,
                    "backbone_b": bb_b,
                    "checkpoint_a": mapping[bb_a],
                    "checkpoint_b": mapping[bb_b],
                }
            )
    return pairs


def _load_model_from_checkpoint(
    checkpoint_path: str | Path,
    device: str,
    seed: int = 42,
) -> tuple[Any, dict[str, Any], Any]:
    ckpt_p = Path(checkpoint_path)
    payload = load_lightweight_checkpoint(ckpt_p, map_location=device)
    meta = dict(payload.get("metadata", {}))
    backbone = str(meta["backbone"])
    ablation = str(meta.get("ablation", "full_gend"))
    logit_scale_init = infer_logit_scale_init_from_checkpoint(payload)
    spec = get_backbone_spec(backbone)

    model = build_gend_model(
        backbone_name=backbone,
        ablation=ablation,
        num_classes=2,
        device=device,
        pretrained=True,
        seed=seed,
        logit_scale_init=logit_scale_init,
    )
    model.load_trainable_state_dict(_extract_state_dict_from_ckpt(payload))
    if not _is_numpy_dummy_model(model):
        model.eval()
    return model, meta, spec


def _predict_fake_probs_on_df(
    model: Any,
    eval_df: pd.DataFrame,
    root_dir: str | Path | None,
    spec: Any,
    image_size: int,
    face_crop: bool,
    crop_margin: float,
    degradation: str,
    batch_size: int,
    precision: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Run deterministic inference returning ``(y_true, fake_probs in [0, 1])``."""
    is_dummy = _is_numpy_dummy_model(model)
    tfm = build_gend_eval_transform(
        image_size=image_size,
        face_crop=face_crop,
        crop_margin=crop_margin,
        degradation=degradation,
    )
    ds = HQReenactDataset(
        manifest=eval_df,
        root_dir=root_dir,
        transform=tfm,
        output_format="numpy" if is_dummy else "torch",
        norm_mean=spec.mean,
        norm_std=spec.std,
    )

    if is_dummy:
        n = len(ds)
        ys: list[np.ndarray] = []
        ps: list[np.ndarray] = []
        for start in range(0, n, max(1, batch_size)):
            end = min(n, start + max(1, batch_size))
            items = [ds[i] for i in range(start, end)]
            x_np = np.stack([it["image"] for it in items], axis=0).astype(np.float32)
            y_np = np.asarray([int(it["label"]) for it in items], dtype=np.int64)
            logits, _ = model.forward(x_np)
            ys.append(y_np)
            ps.append(compute_softmax_fake_probs(logits))
        return np.concatenate(ys, axis=0), np.concatenate(ps, axis=0)

    from deepfake_gen.step01_data_preparation.s04_pytorch_dataset_and_paired_batch_sampler import (
        build_dataloader,
    )

    model.eval()
    dev = precision["device"]
    amp_enabled = bool(precision["amp_enabled"] and dev.startswith("cuda"))
    amp_dtype = torch.bfloat16 if precision["dtype"] == "bfloat16" else torch.float16
    loader = build_dataloader(
        ds,
        batch_size=max(1, batch_size),
        shuffle=False,
        paired=False,
        drop_last=False,
        num_workers=0,
        pin_memory=dev.startswith("cuda"),
    )
    autocast_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=True)
        if amp_enabled
        else contextlib.nullcontext()
    )

    ys_t: list[np.ndarray] = []
    ps_t: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            imgs = batch["image"].to(device=dev, non_blocking=dev.startswith("cuda"))
            lbls = batch["label"].cpu().numpy().astype(np.int64)
            with autocast_ctx:
                logits, _ = model(imgs)
            logits_np = logits.detach().float().cpu().numpy()
            ys_t.append(lbls)
            ps_t.append(compute_softmax_fake_probs(logits_np))
    return np.concatenate(ys_t, axis=0), np.concatenate(ps_t, axis=0)


# ==============================================================================
# 3. End-to-End Multi-Backbone Probability Ensemble Evaluation
# ==============================================================================


def _cap_df(df: pd.DataFrame, max_samples: int, seed: int) -> pd.DataFrame:
    if max_samples <= 0 or len(df) <= max_samples:
        return df.reset_index(drop=True)
    idx = select_stratified_indices(
        df["label"].to_numpy(dtype=np.int64),
        max_samples=max_samples,
        seed=seed,
    )
    return df.iloc[idx].reset_index(drop=True)


def evaluate_gend_ensemble(
    manifest: pd.DataFrame | str | Path,
    output_dir: str | Path,
    checkpoint_pairs: Sequence[Mapping[str, Any]] | None = None,
    runs_dir: str | Path | None = None,
    backbones: Sequence[str] = ("clip_vit_l14", "dinov2_vit_l14"),
    ablation: str = "full_gend",
    protocol: str | None = None,
    fold: str | None = None,
    root_dir: str | Path | None = None,
    datasets_config: str | Path = "configs/datasets.yaml",
    degradations: Sequence[str] = DEFAULT_FAST_DEGRADATIONS,
    tune_weights_on_val: bool = True,
    weight_grid: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
    batch_size: int = 64,
    device: str = "auto",
    dry_run: bool = False,
    max_batches: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate zero-cost probability ensembles (50/50 + optional val-tuned) across pairs."""
    seed_everything(seed)
    df = manifest if isinstance(manifest, pd.DataFrame) else load_manifest(manifest)
    precision = resolve_training_precision(
        device=device,
        requested_dtype="auto",
        effective_batch_size=batch_size,
        t4_micro_batch_size=batch_size,
    )

    if checkpoint_pairs is None:
        if runs_dir is None:
            raise ValueError("Provide either checkpoint_pairs or runs_dir.")
        pairs = discover_paired_backbone_checkpoints(
            runs_dir=runs_dir,
            backbones=backbones,
            ablation=ablation,
            protocol=protocol,
            fold=fold,
        )
    else:
        pairs = [dict(p) for p in checkpoint_pairs]

    if not pairs:
        raise FileNotFoundError(
            f"No paired checkpoints found for backbones={list(backbones)}, ablation={ablation}, "
            f"protocol={protocol}, fold={fold} under {runs_dir}."
        )

    eff_max_batches = int(max_batches)
    if dry_run and eff_max_batches <= 0:
        eff_max_batches = 2
    max_samples = (eff_max_batches * max(1, int(batch_size))) if eff_max_batches > 0 else 0
    if dry_run and max_samples > 0:
        max_samples = min(max_samples, 32)

    deg_list = _parse_degradations_arg(degradations)
    test_rows: list[dict[str, Any]] = []
    per_gen_rows: list[dict[str, Any]] = []
    deg_rows: list[dict[str, Any]] = []
    pair_summaries: list[dict[str, Any]] = []

    for pair in pairs:
        ckpt_a = Path(pair["checkpoint_a"])
        ckpt_b = Path(pair["checkpoint_b"])
        model_a, meta_a, spec_a = _load_model_from_checkpoint(ckpt_a, device=precision["device"], seed=seed)
        model_b, meta_b, spec_b = _load_model_from_checkpoint(ckpt_b, device=precision["device"], seed=seed + 1)

        label_a = str(pair.get("label_a", pair.get("backbone_a", meta_a["backbone"])))
        label_b = str(pair.get("label_b", pair.get("backbone_b", meta_b["backbone"])))
        if label_a == label_b:
            label_a = f"{label_a}_A"
            label_b = f"{label_b}_B"

        proto: Literal["cross_family", "nested_loao", "one_to_five"] = pair.get(
            "protocol", meta_a["protocol"]
        )
        fold_name = str(pair.get("fold_name", meta_a["fold_name"]))
        eff_ablation = str(pair.get("ablation", meta_a.get("ablation", ablation)))
        real_policy: Literal["matched_attack", "all_split"] = meta_a.get(
            "real_policy", "matched_attack"
        )

        face_crop_a = bool(meta_a.get("face_crop", False))
        crop_margin_a = float(meta_a.get("crop_margin", 1.3))
        img_size_a = int(meta_a.get("image_size", spec_a.image_size))
        face_crop_b = bool(meta_b.get("face_crop", False))
        crop_margin_b = float(meta_b.get("crop_margin", 1.3))
        img_size_b = int(meta_b.get("image_size", spec_b.image_size))

        fold_obj = resolve_protocol_fold(proto, fold_name=fold_name, datasets_config=datasets_config)
        splits = apply_protocol_fold(df, fold_obj, real_policy=real_policy)
        val_df = _cap_df(splits["val"], max_samples=max_samples, seed=seed)
        fold_test_df = _cap_df(splits["test"], max_samples=max_samples, seed=seed + 17)

        # 1) Strict held-out unseen VAL probability inference & threshold calibration.
        y_val_a, p_val_a = _predict_fake_probs_on_df(
            model_a, val_df, root_dir, spec_a, img_size_a, face_crop_a, crop_margin_a, "clean", batch_size, precision
        )
        y_val_b, p_val_b = _predict_fake_probs_on_df(
            model_b, val_df, root_dir, spec_b, img_size_b, face_crop_b, crop_margin_b, "clean", batch_size, precision
        )
        assert np.array_equal(y_val_a, y_val_b), "Validation label ordering mismatch between models."
        y_val = y_val_a

        # Calibrate individual, 50/50 equal-weight, and optional val-tuned weights strictly on unseen val.
        p_val_eq = combine_ensemble_probabilities([p_val_a, p_val_b], [0.5, 0.5])
        configs_to_eval: list[dict[str, Any]] = [
            {
                "model_name": f"gend_{label_a}",
                "setup": f"Step 3 GenD ({label_a})",
                "backbone": label_a,
                "w_a": 1.0,
                "w_b": 0.0,
                "val_probs": p_val_a,
            },
            {
                "model_name": f"gend_{label_b}",
                "setup": f"Step 3 GenD ({label_b})",
                "backbone": label_b,
                "w_a": 0.0,
                "w_b": 1.0,
                "val_probs": p_val_b,
            },
            {
                "model_name": "gend_ensemble_50_50",
                "setup": "Step 4 GenD Ensemble (50/50)",
                "backbone": f"{label_a}+{label_b}",
                "w_a": 0.5,
                "w_b": 0.5,
                "val_probs": p_val_eq,
            },
        ]

        tuned_w_a = 0.5
        if tune_weights_on_val:
            tuned_w_a, _, _ = tune_ensemble_weight_on_val(
                y_val, p_val_a, p_val_b, weight_grid=weight_grid
            )
            p_val_tuned = combine_ensemble_probabilities([p_val_a, p_val_b], [tuned_w_a, 1.0 - tuned_w_a])
            configs_to_eval.append(
                {
                    "model_name": "gend_ensemble_val_tuned",
                    "setup": "Step 4 GenD Ensemble (Val-Tuned)",
                    "backbone": f"{label_a}+{label_b}",
                    "w_a": float(tuned_w_a),
                    "w_b": float(1.0 - tuned_w_a),
                    "val_probs": p_val_tuned,
                }
            )

        for entry in configs_to_eval:
            val_eer, thr_val = calibrate_eer_threshold(y_val, entry["val_probs"])
            val_m = compute_detection_metrics(y_val, entry["val_probs"], threshold=thr_val)
            entry["thr_val"] = float(thr_val)
            entry["val_AUROC"] = float(val_m["AUROC"])
            entry["val_AP"] = float(val_m["AP"])
            entry["val_D_EER_pct"] = float(val_eer)

        pair_summaries.append(
            {
                "protocol": proto,
                "fold_name": fold_obj.fold_name,
                "ablation": eff_ablation,
                "backbone_a": label_a,
                "backbone_b": label_b,
                "checkpoint_a": ckpt_a.as_posix(),
                "checkpoint_b": ckpt_b.as_posix(),
                "n_val": int(len(val_df)),
                "n_test": int(len(fold_test_df)),
                "val_tuned_weight_a": float(tuned_w_a),
                "val_tuned_weight_b": float(1.0 - tuned_w_a),
                "val_thresholds": {e["model_name"]: e["thr_val"] for e in configs_to_eval},
            }
        )

        # 2) Clean unseen test evaluation.
        clean_fold_cache: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        if proto == "one_to_five":
            all_attacks = [
                f.train_attacks[0]
                for f in get_protocol_folds("one_to_five", config_path=datasets_config)
            ]
            train_atk = fold_obj.train_attacks[0]
            val_atk = fold_obj.val_attacks[0]
            for test_atk in all_attacks:
                m_te = get_attack_eval_mask(df, attack=test_atk, split="test", real_policy=real_policy)
                atk_df = _cap_df(df.loc[m_te], max_samples=max_samples, seed=seed + 31)
                y_te, p_te_a = _predict_fake_probs_on_df(
                    model_a, atk_df, root_dir, spec_a, img_size_a, face_crop_a, crop_margin_a, "clean", batch_size, precision
                )
                _, p_te_b = _predict_fake_probs_on_df(
                    model_b, atk_df, root_dir, spec_b, img_size_b, face_crop_b, crop_margin_b, "clean", batch_size, precision
                )
                for entry in configs_to_eval:
                    p_comb = combine_ensemble_probabilities([p_te_a, p_te_b], [entry["w_a"], entry["w_b"]])
                    m = compute_detection_metrics(y_te, p_comb, threshold=entry["thr_val"])
                    row_1to5 = {
                        "model_name": entry["model_name"],
                        "setup": entry["setup"],
                        "backbone": entry["backbone"],
                        "ablation": eff_ablation,
                        "protocol": proto,
                        "fold_name": fold_obj.fold_name,
                        "train_attacks": ",".join(fold_obj.train_attacks),
                        "val_attacks": ",".join(fold_obj.val_attacks),
                        "test_attack": test_atk,
                        "is_unseen": bool(test_atk != train_atk),
                        "is_val_attack": bool(test_atk == val_atk),
                        "degradation": "clean",
                        "weight_a": entry["w_a"],
                        "weight_b": entry["w_b"],
                        "n_test": int(len(atk_df)),
                        **m,
                        "val_AUROC": entry["val_AUROC"],
                        "val_AP": entry["val_AP"],
                        "val_D_EER_pct": entry["val_D_EER_pct"],
                        "thr_val": entry["thr_val"],
                        "checkpoint_a": ckpt_a.as_posix(),
                        "checkpoint_b": ckpt_b.as_posix(),
                    }
                    test_rows.append(row_1to5)
                    if bool(test_atk != train_atk):
                        per_gen_rows.append(dict(row_1to5))
        else:
            y_te, p_te_a = _predict_fake_probs_on_df(
                model_a, fold_test_df, root_dir, spec_a, img_size_a, face_crop_a, crop_margin_a, "clean", batch_size, precision
            )
            _, p_te_b = _predict_fake_probs_on_df(
                model_b, fold_test_df, root_dir, spec_b, img_size_b, face_crop_b, crop_margin_b, "clean", batch_size, precision
            )
            clean_fold_cache = (y_te, p_te_a, p_te_b)
            for entry in configs_to_eval:
                p_comb = combine_ensemble_probabilities([p_te_a, p_te_b], [entry["w_a"], entry["w_b"]])
                m = compute_detection_metrics(y_te, p_comb, threshold=entry["thr_val"])
                test_rows.append(
                    {
                        "model_name": entry["model_name"],
                        "setup": entry["setup"],
                        "backbone": entry["backbone"],
                        "ablation": eff_ablation,
                        "protocol": proto,
                        "fold_name": fold_obj.fold_name,
                        "train_attacks": ",".join(fold_obj.train_attacks),
                        "val_attacks": ",".join(fold_obj.val_attacks),
                        "test_attack": ",".join(fold_obj.test_attacks),
                        "is_unseen": True,
                        "is_val_attack": False,
                        "degradation": "clean",
                        "weight_a": entry["w_a"],
                        "weight_b": entry["w_b"],
                        "n_test": int(len(fold_test_df)),
                        **m,
                        "val_AUROC": entry["val_AUROC"],
                        "val_AP": entry["val_AP"],
                        "val_D_EER_pct": entry["val_D_EER_pct"],
                        "thr_val": entry["thr_val"],
                        "checkpoint_a": ckpt_a.as_posix(),
                        "checkpoint_b": ckpt_b.as_posix(),
                    }
                )

            # Zero-extra-cost per-generator slicing across pooled folds (e.g. latent_to_warping -> 4 generators).
            atk_col = fold_test_df["attack"].astype(str).to_numpy()
            for single_atk in fold_obj.test_attacks:
                if real_policy == "matched_attack":
                    m_atk = atk_col == str(single_atk)
                else:
                    m_atk = (atk_col == str(single_atk)) | (y_te == 0)
                y_sub = y_te[m_atk]
                if len(y_sub) < 2 or len(np.unique(y_sub)) < 2:
                    continue
                pa_sub = p_te_a[m_atk]
                pb_sub = p_te_b[m_atk]
                for entry in configs_to_eval:
                    p_sub = combine_ensemble_probabilities([pa_sub, pb_sub], [entry["w_a"], entry["w_b"]])
                    m_sub = compute_detection_metrics(y_sub, p_sub, threshold=entry["thr_val"])
                    per_gen_rows.append(
                        {
                            "model_name": entry["model_name"],
                            "setup": entry["setup"],
                            "backbone": entry["backbone"],
                            "ablation": eff_ablation,
                            "protocol": proto,
                            "fold_name": fold_obj.fold_name,
                            "train_attacks": ",".join(fold_obj.train_attacks),
                            "val_attacks": ",".join(fold_obj.val_attacks),
                            "test_attack": str(single_atk),
                            "is_unseen": True,
                            "is_val_attack": False,
                            "degradation": "clean",
                            "weight_a": entry["w_a"],
                            "weight_b": entry["w_b"],
                            "n_test": int(m_atk.sum()),
                            **m_sub,
                            "val_AUROC": entry["val_AUROC"],
                            "val_AP": entry["val_AP"],
                            "val_D_EER_pct": entry["val_D_EER_pct"],
                            "thr_val": entry["thr_val"],
                            "checkpoint_a": ckpt_a.as_posix(),
                            "checkpoint_b": ckpt_b.as_posix(),
                        }
                    )

        # 3) GenD Sec. 4.6 degradation robustness sweep using FROZEN clean thr_val.
        for deg in deg_list:
            if deg == "clean" and clean_fold_cache is not None:
                y_deg, p_deg_a, p_deg_b = clean_fold_cache
            else:
                y_deg, p_deg_a = _predict_fake_probs_on_df(
                    model_a, fold_test_df, root_dir, spec_a, img_size_a, face_crop_a, crop_margin_a, deg, batch_size, precision
                )
                _, p_deg_b = _predict_fake_probs_on_df(
                    model_b, fold_test_df, root_dir, spec_b, img_size_b, face_crop_b, crop_margin_b, deg, batch_size, precision
                )
            for entry in configs_to_eval:
                p_comb = combine_ensemble_probabilities([p_deg_a, p_deg_b], [entry["w_a"], entry["w_b"]])
                m = compute_detection_metrics(y_deg, p_comb, threshold=entry["thr_val"])
                deg_rows.append(
                    {
                        "model_name": entry["model_name"],
                        "setup": entry["setup"],
                        "backbone": entry["backbone"],
                        "ablation": eff_ablation,
                        "protocol": proto,
                        "fold_name": fold_obj.fold_name,
                        "test_attacks": ",".join(fold_obj.test_attacks),
                        "degradation": deg,
                        "weight_a": entry["w_a"],
                        "weight_b": entry["w_b"],
                        "n_test": int(len(fold_test_df)),
                        **m,
                        "clean_val_AUROC": entry["val_AUROC"],
                        "clean_val_D_EER_pct": entry["val_D_EER_pct"],
                        "thr_val": entry["thr_val"],
                    }
                )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    test_df = pd.DataFrame(test_rows, columns=list(TEST_CSV_COLUMNS))
    per_gen_df = pd.DataFrame(per_gen_rows, columns=list(TEST_CSV_COLUMNS))
    deg_df = pd.DataFrame(deg_rows, columns=list(DEGRADATION_CSV_COLUMNS))

    p_test = out_dir / "ensemble_test_results.csv"
    p_per_gen = out_dir / "ensemble_per_generator_results.csv"
    p_deg = out_dir / "ensemble_degradation_robustness.csv"
    p_json = out_dir / "ensemble_summary.json"
    test_df.to_csv(p_test, index=False)
    per_gen_df.to_csv(p_per_gen, index=False)
    deg_df.to_csv(p_deg, index=False)

    summary = {
        "n_pairs": len(pair_summaries),
        "degradations": deg_list,
        "tune_weights_on_val": bool(tune_weights_on_val),
        "weight_grid": [float(w) for w in weight_grid],
        "pairs": pair_summaries,
        "artifacts": {
            "test_csv": p_test.as_posix(),
            "per_generator_csv": p_per_gen.as_posix(),
            "degradation_csv": p_deg.as_posix(),
            "summary_json": p_json.as_posix(),
        },
    }
    p_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {
        "test_df": test_df,
        "per_generator_df": per_gen_df,
        "degradation_df": deg_df,
        "summary": summary,
    }


# ==============================================================================
# 4. CLI Entrypoint
# ==============================================================================


def _load_eval_config(config_path: str | Path | None) -> dict[str, Any]:
    cand = Path(config_path) if config_path is not None else Path("configs/eval_cross_generator.yaml")
    if not cand.is_absolute():
        repo_cand = resolve_repo_root() / cand
        if repo_cand.is_file():
            cand = repo_cand
    if cand.is_file():
        return load_yaml_config(cand)
    if config_path is not None:
        raise FileNotFoundError(f"Evaluation config not found: {config_path}")
    return {}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 4.1: Zero-cost GenD-CLIP + GenD-DINOv2 probability ensembling."
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional Step 4-5 YAML config (default: configs/eval_cross_generator.yaml).",
    )
    parser.add_argument(
        "--runs-dir",
        default=None,
        help="Step 3 runs root to discover paired best_crossgen.pt checkpoints.",
    )
    parser.add_argument("--clip-checkpoint", default=None, help="Explicit first checkpoint path.")
    parser.add_argument("--dino-checkpoint", default=None, help="Explicit second checkpoint path.")
    parser.add_argument("--manifest", required=True, help="Step 1 zero-leakage manifest CSV.")
    parser.add_argument("--root-dir", default=None, help="Root folder resolving relative manifest paths.")
    parser.add_argument(
        "--backbones",
        nargs=2,
        default=None,
        help="Two backbones to ensemble (default: clip_vit_l14 dinov2_vit_l14).",
    )
    parser.add_argument("--ablation", default=None, help="Ablation filter (default: full_gend).")
    parser.add_argument(
        "--protocol",
        choices=["cross_family", "nested_loao", "one_to_five"],
        default=None,
        help="Optional protocol filter.",
    )
    parser.add_argument("--fold", default=None, help="Optional fold_name filter.")
    parser.add_argument(
        "--degradations",
        nargs="+",
        default=None,
        help="Comma- or space-separated GenD Sec. 4.6 degradations.",
    )
    parser.add_argument(
        "--no-tune-weights",
        action="store_true",
        help="Disable validation weight grid search (report 50/50 + individuals only).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output folder (default: runs/step04_05_final_evaluation/ensemble).",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Eval batch size (default: 64).")
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Compute device (default: auto).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Fast capped balanced evaluation.")
    parser.add_argument("--max-batches", type=int, default=0, help="Max batches per slice (default under --dry-run: 2).")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed (default: 42).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    cfg = _load_eval_config(args.config)
    paths_cfg = cfg.get("paths", {})
    ens_cfg = cfg.get("ensemble", {})
    deg_cfg = cfg.get("degradations", {})

    runs_dir = args.runs_dir or paths_cfg.get("step03_runs_root", "runs/step03_gend_training")
    out_dir = args.output_dir or (
        Path(paths_cfg.get("step04_05_runs_root", "runs/step04_05_final_evaluation")) / "ensemble"
    )
    backbones = tuple(args.backbones or ens_cfg.get("backbones", ["clip_vit_l14", "dinov2_vit_l14"]))
    ablation = args.ablation or str(ens_cfg.get("ablation", "full_gend"))
    weight_grid = tuple(float(w) for w in ens_cfg.get("weight_grid", [0.0, 0.25, 0.5, 0.75, 1.0]))
    tune_weights = (not args.no_tune_weights) and bool(ens_cfg.get("tune_weights_on_val", True))
    degradations = (
        _parse_degradations_arg(args.degradations)
        if args.degradations is not None
        else _parse_degradations_arg(deg_cfg.get("fast_degradations", DEFAULT_FAST_DEGRADATIONS))
    )

    explicit_pairs: list[dict[str, Any]] | None = None
    if args.clip_checkpoint and args.dino_checkpoint:
        explicit_pairs = [
            {
                "checkpoint_a": Path(args.clip_checkpoint),
                "checkpoint_b": Path(args.dino_checkpoint),
                "label_a": backbones[0],
                "label_b": backbones[1],
            }
        ]
    elif args.clip_checkpoint or args.dino_checkpoint:
        raise ValueError("Specify BOTH --clip-checkpoint and --dino-checkpoint when using explicit checkpoints.")

    res = evaluate_gend_ensemble(
        manifest=args.manifest,
        output_dir=out_dir,
        checkpoint_pairs=explicit_pairs,
        runs_dir=None if explicit_pairs else runs_dir,
        backbones=backbones,
        ablation=ablation,
        protocol=args.protocol,
        fold=args.fold,
        root_dir=args.root_dir,
        degradations=degradations,
        tune_weights_on_val=tune_weights,
        weight_grid=weight_grid,
        batch_size=args.batch_size,
        device=args.device,
        dry_run=args.dry_run,
        max_batches=args.max_batches,
        seed=args.seed,
    )
    arts = res["summary"]["artifacts"]
    print(
        f"[Step 4.1 OK] Evaluated {res['summary']['n_pairs']} paired checkpoint fold(s) "
        f"across degradations={degradations}"
    )
    print(f"  - Clean test CSV     : {arts['test_csv']} ({len(res['test_df'])} rows)")
    print(f"  - Per-generator CSV  : {arts['per_generator_csv']} ({len(res['per_generator_df'])} rows)")
    print(f"  - Degradation CSV    : {arts['degradation_csv']} ({len(res['degradation_df'])} rows)")
    print(f"  - Summary JSON       : {arts['summary_json']}")


if __name__ == "__main__":
    main()
