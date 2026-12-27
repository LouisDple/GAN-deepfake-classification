"""Step 4.2 — Strategic Multi-Layer Signed Face-Overlay Patch-CAM & Phase 1/2 Evolution Diagnostics.

================================================================================
PURPOSE IN THE CROSS-GENERATOR PIPELINE (STEPS 4 & 5)
================================================================================
Directly compares spatial decision evidence across transformer depth
(``L6 -> L12 -> L18 -> L24``) between **Frozen Backbone (Before)**,
**GenD LN-Tuned (After ~0.03% PEFT)**, and the **Phase 1/2 Diagnostic Baseline**
(``08_phase2_heatmaps.py``):

  1. **Face-Aligned Box Adaptation (Fixes the ``face_crop=1.3x`` Double-Zoom Bias):**
     - On uncropped FFHQ 256x256 images (Phase 1/2), the face spans ``58%`` of
       the frame (``center_frac = 0.58``, uniform border energy = ``66.32%``).
     - After ``1.3x`` face cropping (``crop_side = 0.754``), the exact same face
       spans ``0.58 / 0.754 = 76.92%`` of the cropped 224x224 frame (uniform
       border energy = ``40.48%``). Keeping ``center_frac = 0.58`` on cropped
       images misclassifies ``43.15%`` of the face itself (forehead, chin, jaw,
       cheeks, blending contour) as "border"!
     - This module therefore computes BOTH the legacy ``58%`` metric
       (``cam_bord_pct``) AND the face-aligned metric (``cam_bord_face_pct``),
       plus the **area-normalized Facial Focus Ratio (``face_focus_ratio = C/B``)**:
         ``C/B = mean(|CAM|_face) / mean(|CAM|_border)``
       where ``1.00x`` = perfectly uniform, ``> 1.00x`` = face-centered focus,
       and ``< 1.00x`` = border overfitting (Phase 1/2 global avg: ``0.40x`` on
       CLIP Fakes and DINOv2 Reals!).
  2. **Signed Patch-CAM & Separate REAL vs. FAKE Aggregation (Phase 1/2 Parity):**
     - Uses signed ``coolwarm`` overlays (Blue = pushes REAL, Red = pushes FAKE)
       and separates ``ALL_REAL`` vs. ``ALL_FAKE`` in both CSVs and global mean
       synthesis plots, directly mirroring ``00_synthese_globale_vrai_vs_faux.png``.
     - Also logs raw (pre-L2-normalization) patch focus ratio
       (``cam_raw_face_focus_ratio``) so any per-patch L2 norm equalization effect
       on flat background patches is exposed transparently.
     - Clearly labels ``Attn_bord_%`` as ``[CLS]-to-Patch Cosine Similarity``
       (distinct from Phase 1/2's eager multi-head softmax attention weights).
  3. **Lean, Curated Visual Outputs (~9 High-Signal PNGs Instead of 29):**
     - Default ``--curated-attacks auto`` generates ONLY **1 representative
       unseen-target face overlay per fold** (e.g., ``HyperReenact`` for
       ``warping_to_latent``, ``DaGAN`` for ``latent_to_warping``), plus 1
       signed Real-vs-Fake global synthesis per model and 1 combined 3-panel
       evolution curve vs. Phase 1/2 -> **9 PNGs total for 4 checkpoints**!

Outputs written into ``<output-dir>`` (default: ``runs/step04_05_final_evaluation/patch_cam``):
  - ``patch_cam_layer_evolution.csv`` (ALL, ALL_REAL, ALL_FAKE, + per-attack stats)
  - ``patch_cam_per_image.csv`` (per image x stage x layer metrics & fake prob)
  - ``patch_cam_summary.csv`` & ``patch_cam_summary.json``
  - Curated PNG figures (when matplotlib is installed and ``--no-plots`` unset):
      * ``face_heatmap_layer_evolution_<tag>_<attack>.png`` (curated unseen target only)
      * ``face_heatmap_global_mean_layers_<tag>.png`` (4x4 Signed Real vs Fake synthesis)
      * ``patch_cam_layer_evolution_curve.png`` (3-panel Phase 1/2 -> GenD evolution)

================================================================================
WHERE TO RUN (LOCAL CPU vs. GOOGLE COLAB PRO)
================================================================================
- **LOCAL LINUX CPU:** Runs end-to-end on ``dummy_cpu`` checkpoints in <1s for
  unit tests and ``--dry-run`` verification (zero GPU, zero PyTorch required).
- **GOOGLE COLAB PRO (L4 / A100 GPU):** Runs on real Step 3 ``clip_vit_l14`` and
  ``dinov2_vit_l14`` checkpoints over 24 balanced test faces in ~10 seconds.

================================================================================
CLI OPTIONS
================================================================================
  --config PATH            Step 4-5 YAML config (default: configs/eval_cross_generator.yaml)
  --checkpoint PATH        Explicit Step 3 best_crossgen.pt checkpoint(s)
  --runs-dir PATH          Step 3 runs root to discover best_crossgen.pt checkpoints
  --manifest PATH          Step 1 zero-leakage manifest CSV (required)
  --root-dir PATH          Optional root folder resolving relative manifest paths
  --backbone NAME          Optional backbone filter when discovering under --runs-dir
  --ablation MODE          Optional ablation filter (default: full_gend)
  --protocol NAME          Optional protocol filter (default: cross_family)
  --fold NAME              Optional fold filter (e.g. warping_to_latent)
  --layers STR             Comma-separated strategic layers (default: 6,12,18,24)
  --n-images INT           Balanced test faces to analyze (default: 24 = 12 real + 12 fake)
  --center-frac FLOAT      Base uncropped facial box fraction (default: 0.58)
  --no-adapt-center-frac   Disable automatic face_crop 1.3x box adaptation (keep fixed 0.58)
  --curated-attacks STR    auto (1 unseen target/fold, default) | all | comma list (e.g. HyperReenact,LIA)
  --output-dir PATH        Destination folder (default: runs/step04_05_final_evaluation/patch_cam)
  --batch-size INT         Inference batch size (default: 16)
  --device NAME            auto | cpu | cuda (default: auto)
  --no-plots               Skip matplotlib PNG figure generation
  --dry-run                Cap sample count to <= 12 for fast smoke verification
  --seed INT               Deterministic seed (default: 42)
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from deepfake_gen.step01_data_preparation.s01_build_zero_leakage_manifest_and_protocols import (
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
    resolve_training_precision,
)
from deepfake_gen.step04_05_final_evaluation.s01_ensemble_gend_models import (
    compute_softmax_fake_probs,
)
from deepfake_gen.utils.io import load_yaml_config, resolve_repo_root, seed_everything

try:
    import torch  # type: ignore[import-not-found]

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    torch = None  # type: ignore[assignment]

DEFAULT_STRATEGIC_LAYERS: tuple[int, ...] = (6, 12, 18, 24)
PHASE2_BASELINE_RANGE: tuple[float, float] = (55.0, 81.0)
# Verbatim Phase 1/2 global-average Focus Ratio (C/B) on uncropped 256x256 (58% box):
# CLIP L12 Fake 83% border -> 0.40x | DINOv2-s L12 Real 83% border -> 0.40x.
PHASE1_DIAGNOSTIC_WORST_FOCUS_RATIO: float = 0.40
# Canonical FFHQ-aligned face box height in Step 1.3 (0.80 - 0.22 = 0.58).
_FFHQ_BASE_FACE_FRAC: float = 0.58


# ==============================================================================
# 1. Exact Border Energy, Face-Crop Box Adaptation & Area-Normalized Focus Ratio
# ==============================================================================


def compute_effective_face_center_frac(
    base_center_frac: float = 0.58,
    face_crop: bool = False,
    crop_margin: float = 1.3,
) -> float:
    """Compute the anatomical facial box fraction matching ``base_center_frac`` after face cropping.

    - Uncropped FFHQ portrait (``face_crop=False``): returns ``base_center_frac`` (``0.58``).
    - Cropped portrait (``face_crop=True``, ``crop_margin=1.3``): Step 1.3 extracts a square of
      side ``0.58 * crop_margin`` (``0.754``), so the exact same face now occupies
      ``base_center_frac / (0.58 * crop_margin) = 1.0 / 1.3 ≈ 0.7692`` of the cropped frame.
    """
    base = float(base_center_frac)
    if not (0.0 < base < 1.0):
        raise ValueError(f"base_center_frac must lie strictly in (0, 1), got {base_center_frac}.")
    if not face_crop:
        return base
    margin = float(crop_margin)
    if margin <= 0.0:
        raise ValueError(f"crop_margin must be positive, got {crop_margin}.")
    crop_side_frac = min(1.0, _FFHQ_BASE_FACE_FRAC * margin)
    adapted = base / crop_side_frac
    return float(np.clip(adapted, base, 0.92))


def _center_box_slices(h: int, w: int, center_frac: float) -> tuple[slice, slice]:
    if not (0.0 < float(center_frac) < 1.0):
        raise ValueError(f"center_frac must lie strictly in (0, 1), got {center_frac}.")
    margin_h = int(round((1.0 - float(center_frac)) * h / 2.0))
    margin_w = int(round((1.0 - float(center_frac)) * w / 2.0))
    margin_h = min(margin_h, max(0, (h - 1) // 2))
    margin_w = min(margin_w, max(0, (w - 1) // 2))
    return slice(margin_h, h - margin_h), slice(margin_w, w - margin_w)


def border_energy_ratio(heat_2d: np.ndarray, center_frac: float = 0.58) -> float:
    """Compute exact Phase 2e peripheral border energy (%) outside the central ``center_frac`` box.

    Matches ``archive/phase0_2_legacy/pyscriptphase1and2/08_phase2_heatmaps.py`` verbatim:
      - Uses ``abs(heat_2d)`` energy.
      - Central facial window spans ``[margin_h : H - margin_h, margin_w : W - margin_w]``
        where ``margin = round((1.0 - center_frac) * dim / 2.0)``.
      - Returns ``100.0 * (1.0 - center_energy / total_energy)`` in ``[0.0, 100.0]``.
    """
    arr = np.abs(np.asarray(heat_2d, dtype=np.float64))
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D heatmap array, got shape {arr.shape}.")
    total = float(arr.sum())
    if total <= 1e-12:
        return 0.0
    sh, sw = _center_box_slices(arr.shape[0], arr.shape[1], center_frac)
    center_energy = float(arr[sh, sw].sum())
    ratio = 1.0 - (center_energy / total)
    return float(np.clip(ratio * 100.0, 0.0, 100.0))


def uniform_border_baseline_pct(image_size: int = 224, center_frac: float = 0.58) -> float:
    """Return exact border energy (%) of a perfectly uniform map on ``image_size x image_size``."""
    sz = max(4, int(image_size))
    return border_energy_ratio(np.ones((sz, sz), dtype=np.float64), center_frac=center_frac)


def center_vs_border_density_ratio(heat_2d: np.ndarray, center_frac: float = 0.58) -> float:
    """Compute area-normalized Facial Focus Ratio: ``mean(|heat|_center) / mean(|heat|_border)``.

    Interpretation (100% invariant to box area and ``face_crop`` zoom):
      - ``1.00`` : uniform map (zero spatial preference)
      - ``> 1.00`` : stronger activation density inside the facial box than in the border
      - ``< 1.00`` : peripheral border / background overfitting (e.g. Phase 1/2 CLIP Fake = 0.40x)
    """
    arr = np.abs(np.asarray(heat_2d, dtype=np.float64))
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D heatmap array, got shape {arr.shape}.")
    h, w = arr.shape
    sh, sw = _center_box_slices(h, w, center_frac)
    center = arr[sh, sw]
    n_total = int(h * w)
    n_center = int(center.size)
    n_border = n_total - n_center
    if n_center <= 0 or n_border <= 0:
        return 1.0
    center_sum = float(center.sum())
    border_sum = max(0.0, float(arr.sum()) - center_sum)
    mean_center = center_sum / float(n_center)
    mean_border = border_sum / float(n_border)
    if mean_border <= 1e-12:
        return float("inf") if mean_center > 1e-12 else 1.0
    return float(mean_center / mean_border)


def _upsample_2d(grid_2d: np.ndarray, target_size: int = 224) -> np.ndarray:
    """Bicubic upsample a 2D float map to ``(target_size, target_size)`` via Pillow."""
    arr = np.asarray(grid_2d, dtype=np.float32)
    if arr.shape == (target_size, target_size):
        return arr
    pil_f = Image.fromarray(arr, mode="F")
    resampling = getattr(Image, "Resampling", Image).BICUBIC
    up = pil_f.resize((int(target_size), int(target_size)), resample=resampling)
    return np.asarray(up, dtype=np.float32)


def _l2_normalize_last(arr: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float64)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / np.maximum(norms, eps)).astype(np.float32)


# ==============================================================================
# 2. Multi-Layer Spatial Token Extraction (Hooks on CLIP & DINOv2 + Dummy CPU)
# ==============================================================================


def _resolve_transformer_blocks_and_post_ln(model: Any) -> tuple[list[Any], Any | None, str]:
    """Locate transformer blocks list, post-LN module, and backend tag on ``GenDClassifier``."""
    bb = model.backbone
    enc = bb.encoder
    backend = str(getattr(bb, "backend", ""))

    if backend == "open_clip":
        blocks = list(enc.transformer.resblocks)
        post_ln = getattr(enc, "ln_post", None)
        return blocks, post_ln, backend
    if backend == "hf_clip":
        blocks = list(enc.vision_model.encoder.layers)
        post_ln = getattr(enc.vision_model, "post_layernorm", None)
        return blocks, post_ln, backend
    if backend == "timm_dinov2":
        blocks = list(enc.blocks)
        post_ln = getattr(enc, "norm", None)
        return blocks, post_ln, backend
    if backend == "hf_dinov2":
        blocks = list(enc.encoder.layer)
        post_ln = getattr(enc, "layernorm", None)
        return blocks, post_ln, backend

    raise ValueError(f"Unsupported vision backbone backend for Patch-CAM hooks: '{backend}'.")


def _extract_cls_and_spatial_tokens(
    hidden: Any,
    batch_size: int,
    backend: str,
    post_ln: Any | None,
    batch_first_hint: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize a hooked transformer block output to ``(cls (B, D), patches (B, G*G, D))``."""
    tensor = hidden[0] if isinstance(hidden, (tuple, list)) else hidden
    if backend == "open_clip":
        if tensor.shape[0] != batch_size and tensor.shape[1] == batch_size:
            tensor = tensor.transpose(0, 1)
        elif tensor.shape[0] == batch_size and tensor.shape[1] == batch_size and not batch_first_hint:
            tensor = tensor.transpose(0, 1)
    elif tensor.shape[0] != batch_size and tensor.shape[1] == batch_size:
        tensor = tensor.transpose(0, 1)

    if post_ln is not None:
        with torch.no_grad():
            tensor = post_ln(tensor.to(dtype=next(post_ln.parameters()).dtype))

    arr = tensor.detach().float().cpu().numpy()  # (B, L, D)
    cls_tok = arr[:, 0, :]
    rest = arr[:, 1:, :]
    n_tokens = int(rest.shape[1])
    side = int(math.isqrt(n_tokens))
    n_spatial = side * side
    if n_spatial <= 0:
        raise ValueError(f"Expected >= 1 spatial patch token, got sequence length {arr.shape[1]}.")
    spatial = rest[:, -n_spatial:, :]
    return cls_tok.astype(np.float32), spatial.astype(np.float32)


def extract_multilayer_spatial_tokens(
    model: Any,
    x: Any,
    layers: Sequence[int] = DEFAULT_STRATEGIC_LAYERS,
    amp_enabled: bool = False,
    amp_dtype: Any = None,
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """Capture ``(cls_tokens (B, D), patch_tokens (B, P, D))`` at strategic layers + logits."""
    clean_layers = tuple(dict.fromkeys(int(l) for l in layers))
    if not clean_layers:
        raise ValueError("layers must contain at least one positive layer index.")

    if _is_numpy_dummy_model(model):
        logits, _ = model.forward(x)
        layer_map = model.forward_patch_tokens(x, layers=clean_layers)
        return layer_map, np.asarray(logits, dtype=np.float32)

    blocks, post_ln, backend = _resolve_transformer_blocks_and_post_ln(model)
    n_blocks = len(blocks)
    if n_blocks == 0:
        raise RuntimeError("No transformer blocks found on vision backbone.")

    batch_size = int(x.shape[0])
    batch_first_hint = bool(
        getattr(getattr(model.backbone.encoder, "transformer", None), "batch_first", False)
        if backend == "open_clip"
        else True
    )

    resolved_indices: list[tuple[int, int]] = []
    for req_l in clean_layers:
        clamped = min(n_blocks, max(1, int(req_l)))
        resolved_indices.append((req_l, clamped - 1))

    captured: dict[int, Any] = {}
    handles: list[Any] = []

    def _make_hook(layer_key: int):
        def _hook(_mod: Any, _inp: Any, output: Any) -> None:
            captured[layer_key] = output

        return _hook

    try:
        for req_l, idx0 in resolved_indices:
            handles.append(blocks[idx0].register_forward_hook(_make_hook(req_l)))

        autocast_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=True)
            if (amp_enabled and amp_dtype is not None and x.device.type == "cuda")
            else contextlib.nullcontext()
        )
        with torch.no_grad():
            with autocast_ctx:
                logits_t, _ = model(x)
        logits_np = logits_t.detach().float().cpu().numpy().astype(np.float32)

        layer_tokens: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for req_l, _ in resolved_indices:
            if req_l not in captured:
                raise RuntimeError(f"Forward hook for layer L{req_l} did not fire.")
            layer_tokens[req_l] = _extract_cls_and_spatial_tokens(
                captured[req_l],
                batch_size=batch_size,
                backend=backend,
                post_ln=post_ln,
                batch_first_hint=batch_first_hint,
            )
    finally:
        for h in handles:
            h.remove()

    return layer_tokens, logits_np


# ==============================================================================
# 3. Layer-Wise Signed Patch-CAM & [CLS]-to-Patch Cosine Relevance Maps
# ==============================================================================


def _get_head_weight_numpy(model: Any) -> np.ndarray:
    if _is_numpy_dummy_model(model):
        return np.asarray(model.head_weight, dtype=np.float32)
    return model.head.weight.detach().float().cpu().numpy().astype(np.float32)


def compute_layer_heatmaps(
    cls_tokens: np.ndarray,
    patch_tokens: np.ndarray,
    head_weight: np.ndarray,
    l2_normalize: bool = True,
    target_size: int = 224,
    center_frac: float = 0.58,
    face_center_frac: float | None = None,
) -> dict[str, np.ndarray]:
    """Compute signed Patch-CAM, ``[CLS]``-to-Patch cosine maps, border energies & focus ratios."""
    cls_arr = np.asarray(cls_tokens, dtype=np.float32)
    pat_arr = np.asarray(patch_tokens, dtype=np.float32)
    w_arr = np.asarray(head_weight, dtype=np.float32)
    if pat_arr.ndim != 3:
        raise ValueError(f"Expected patch_tokens shape (B, P, D), got {pat_arr.shape}.")
    if w_arr.ndim != 2 or w_arr.shape[0] < 2:
        raise ValueError(f"Expected head_weight shape (2, D), got {w_arr.shape}.")

    bsz, n_patches, _ = pat_arr.shape
    side = int(math.isqrt(n_patches))
    if side * side != n_patches:
        raise ValueError(f"Patch count {n_patches} is not a perfect square.")

    eff_face_frac = float(center_frac if face_center_frac is None else face_center_frac)
    w_diff = (w_arr[1] - w_arr[0]).astype(np.float32)
    pat_for_cam = _l2_normalize_last(pat_arr) if l2_normalize else pat_arr
    cls_norm = _l2_normalize_last(cls_arr)
    pat_norm = _l2_normalize_last(pat_arr)

    # Signed discriminative Patch-CAM (L2-normalized and raw pre-L2) & [CLS]-to-Patch cosine map
    cam_grids = np.einsum("bpd,d->bp", pat_for_cam, w_diff, optimize=True).reshape(bsz, side, side)
    cam_raw_grids = np.einsum("bpd,d->bp", pat_arr, w_diff, optimize=True).reshape(bsz, side, side)
    attn_grids = np.einsum("bd,bpd->bp", cls_norm, pat_norm, optimize=True).reshape(bsz, side, side)

    cam_maps = np.empty((bsz, target_size, target_size), dtype=np.float32)
    attn_maps = np.empty((bsz, target_size, target_size), dtype=np.float32)
    cam_bord = np.empty((bsz,), dtype=np.float64)
    attn_bord = np.empty((bsz,), dtype=np.float64)
    cam_bord_face = np.empty((bsz,), dtype=np.float64)
    attn_bord_face = np.empty((bsz,), dtype=np.float64)
    face_focus = np.empty((bsz,), dtype=np.float64)
    legacy_focus = np.empty((bsz,), dtype=np.float64)
    raw_face_focus = np.empty((bsz,), dtype=np.float64)
    signed_mean = np.empty((bsz,), dtype=np.float64)

    for i in range(bsz):
        c_up = _upsample_2d(cam_grids[i], target_size=target_size)
        c_raw_up = _upsample_2d(cam_raw_grids[i], target_size=target_size)
        a_up = _upsample_2d(attn_grids[i], target_size=target_size)
        cam_maps[i] = c_up
        attn_maps[i] = a_up
        cam_bord[i] = border_energy_ratio(c_up, center_frac=center_frac)
        attn_bord[i] = border_energy_ratio(a_up, center_frac=center_frac)
        cam_bord_face[i] = border_energy_ratio(c_up, center_frac=eff_face_frac)
        attn_bord_face[i] = border_energy_ratio(a_up, center_frac=eff_face_frac)
        face_focus[i] = center_vs_border_density_ratio(c_up, center_frac=eff_face_frac)
        legacy_focus[i] = center_vs_border_density_ratio(c_up, center_frac=center_frac)
        raw_face_focus[i] = center_vs_border_density_ratio(c_raw_up, center_frac=eff_face_frac)
        signed_mean[i] = float(np.mean(c_up))

    return {
        "cam_maps": cam_maps,
        "attn_maps": attn_maps,
        "cam_bord_pct": cam_bord,
        "attn_bord_pct": attn_bord,
        "cam_bord_face_pct": cam_bord_face,
        "attn_bord_face_pct": attn_bord_face,
        "face_focus_ratio": face_focus,
        "legacy58_focus_ratio": legacy_focus,
        "cam_raw_face_focus_ratio": raw_face_focus,
        "cam_signed_mean": signed_mean,
    }


# ==============================================================================
# 4. Balanced Test Face Selection & Frozen-vs-GenD Multi-Layer Comparison
# ==============================================================================


def select_balanced_patch_cam_samples(
    manifest_df: pd.DataFrame,
    n_images: int = 24,
    split: str = "test",
    seed: int = 42,
) -> pd.DataFrame:
    """Select balanced test faces across all attacks (e.g. 24 = 12 real + 12 fake, 2/attack)."""
    pool = manifest_df[manifest_df["split"] == split].copy()
    if pool.empty:
        pool = manifest_df.copy()

    attacks = sorted(pool["attack"].astype(str).unique().tolist())
    n_atk = max(1, len(attacks))
    per_cell = max(1, int(round(n_images / float(2 * n_atk))))

    rng = np.random.default_rng(seed)
    picked_indices: list[int] = []
    for atk in attacks:
        for lbl in (0, 1):
            sub = pool[(pool["attack"].astype(str) == atk) & (pool["label"] == lbl)]
            if sub.empty:
                continue
            sub_sorted = sub.sort_values(by=["path"], kind="mergesort")
            k = min(len(sub_sorted), per_cell)
            chosen = rng.choice(sub_sorted.index.to_numpy(), size=k, replace=False)
            picked_indices.extend(int(i) for i in sorted(chosen))

    selected = manifest_df.loc[picked_indices].copy()
    if len(selected) > n_images:
        selected = selected.iloc[:n_images].copy()
    return selected.sort_values(by=["attack", "label", "path"], kind="mergesort").reset_index(
        drop=True
    )


def _resolve_curated_attacks_for_fold(
    available_attacks: Sequence[str],
    fold_name: str,
    curated_attacks: str | Sequence[str] | None = "auto",
) -> list[str]:
    """Select ONLY the most diagnostic unseen attack(s) per fold to keep visual output lean.

    - ``"auto"`` (default): 1 representative unseen target per fold:
        * ``warping_to_latent`` -> ``["HyperReenact"]``
        * ``latent_to_warping`` -> ``["DaGAN"]`` (or ``"LIA"`` if absent)
        * ``test_<ATK>`` -> ``["<ATK>"]``
        * fallback -> first available attack
    - ``"all"``: render all available attacks.
    - Explicit list / comma-separated string: filter to those attacks when present.
    """
    avail = list(dict.fromkeys(str(a) for a in available_attacks))
    if not avail:
        return []
    if curated_attacks is None:
        mode = "auto"
    elif isinstance(curated_attacks, str):
        tok = curated_attacks.strip()
        if tok.lower() in ("auto", ""):
            mode = "auto"
        elif tok.lower() == "all":
            return avail
        else:
            wanted = [x.strip() for x in tok.split(",") if x.strip()]
            matched = [a for a in wanted if a in avail]
            return matched or [avail[0]]
    else:
        wanted = [str(x).strip() for x in curated_attacks if str(x).strip()]
        if len(wanted) == 1 and wanted[0].lower() == "auto":
            mode = "auto"
        elif len(wanted) == 1 and wanted[0].lower() == "all":
            return avail
        else:
            matched = [a for a in wanted if a in avail]
            return matched or [avail[0]]

    # mode == "auto": 1 high-signal unseen target generator per fold
    fn = str(fold_name).strip()
    if fn == "warping_to_latent" and "HyperReenact" in avail:
        return ["HyperReenact"]
    if fn == "latent_to_warping":
        for cand in ("DaGAN", "LIA", "MCNet"):
            if cand in avail:
                return [cand]
    if fn.startswith("test_"):
        target = fn[len("test_") :]
        if target in avail:
            return [target]
    return [avail[0]]


def _build_frozen_counterpart_with_same_head(
    tuned_model: Any,
    backbone: str,
    ablation: str,
    logit_scale_init: float | None,
    device: str,
    seed: int,
) -> Any:
    """Construct exact Frozen Backbone (Before PEFT) sharing the tuned linear head."""
    eff_abl = "full_gend" if ablation == "lora_qv" else ablation
    frozen_model = build_gend_model(
        backbone_name=backbone,
        ablation=eff_abl,
        num_classes=2,
        device=device,
        pretrained=True,
        seed=seed,
        logit_scale_init=logit_scale_init,
    )
    if _is_numpy_dummy_model(tuned_model) or hasattr(tuned_model, "head_weight"):
        frozen_model.head_weight = np.array(tuned_model.head_weight, dtype=np.float32, copy=True)
        frozen_model.head_bias = np.array(tuned_model.head_bias, dtype=np.float32, copy=True)
        if tuned_model.log_logit_scale is not None and frozen_model.log_logit_scale is not None:
            frozen_model.log_logit_scale = np.array(
                tuned_model.log_logit_scale, dtype=np.float32, copy=True
            )
        frozen_model.eval()
        return frozen_model

    with torch.no_grad():
        frozen_model.head.weight.copy_(tuned_model.head.weight)
        frozen_model.head.bias.copy_(tuned_model.head.bias)
        if tuned_model.log_logit_scale is not None and frozen_model.log_logit_scale is not None:
            frozen_model.log_logit_scale.copy_(tuned_model.log_logit_scale)
    frozen_model.eval()
    return frozen_model


def _run_model_multilayer_diagnostics(
    model: Any,
    sample_df: pd.DataFrame,
    root_dir: str | Path | None,
    spec: Any,
    image_size: int,
    face_crop: bool,
    crop_margin: float,
    layers: Sequence[int],
    center_frac: float,
    face_center_frac: float,
    batch_size: int,
    precision: dict[str, Any],
) -> dict[str, Any]:
    """Run multi-layer Patch-CAM over ``sample_df`` and return per-layer maps & metrics."""
    is_dummy = _is_numpy_dummy_model(model) or hasattr(model, "head_weight")
    eval_tfm = build_gend_eval_transform(
        image_size=image_size,
        face_crop=face_crop,
        crop_margin=crop_margin,
        degradation="clean",
    )
    ds = HQReenactDataset(
        manifest=sample_df,
        root_dir=root_dir,
        transform=eval_tfm,
        output_format="numpy" if is_dummy else "torch",
        norm_mean=spec.mean,
        norm_std=spec.std,
    )

    rgb_images: list[np.ndarray] = []
    for idx in range(len(sample_df)):
        raw_path = Path(str(sample_df.iloc[idx]["path"]))
        full_p = (
            (Path(root_dir) / raw_path)
            if (root_dir is not None and not raw_path.is_absolute())
            else raw_path
        )
        with Image.open(full_p) as im:
            rgb = eval_tfm(im.convert("RGB"))
            rgb_images.append(np.asarray(rgb, dtype=np.uint8))

    head_w = _get_head_weight_numpy(model)
    l2_norm = bool(getattr(model, "l2_normalize", True))
    n = len(ds)
    dev = precision["device"]
    amp_enabled = bool(precision["amp_enabled"] and dev.startswith("cuda"))
    amp_dtype = (
        (torch.bfloat16 if precision["dtype"] == "bfloat16" else torch.float16)
        if HAS_TORCH
        else None
    )

    per_layer: dict[str, dict[int, list[np.ndarray]]] = {
        k: {int(l): [] for l in layers}
        for k in (
            "cam_maps",
            "attn_maps",
            "cam_bord_pct",
            "attn_bord_pct",
            "cam_bord_face_pct",
            "attn_bord_face_pct",
            "face_focus_ratio",
            "legacy58_focus_ratio",
            "cam_raw_face_focus_ratio",
            "cam_signed_mean",
        )
    }
    all_fake_probs: list[np.ndarray] = []

    for start in range(0, n, max(1, batch_size)):
        end = min(n, start + max(1, batch_size))
        items = [ds[i] for i in range(start, end)]
        if is_dummy:
            x_in: Any = np.stack([it["image"] for it in items], axis=0).astype(np.float32)
        else:
            x_in = torch.stack([it["image"] for it in items], dim=0).to(device=dev)

        layer_tokens, logits_np = extract_multilayer_spatial_tokens(
            model=model,
            x=x_in,
            layers=layers,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
        )
        all_fake_probs.append(compute_softmax_fake_probs(logits_np))

        for l_idx in layers:
            cls_tok, pat_tok = layer_tokens[int(l_idx)]
            hm = compute_layer_heatmaps(
                cls_tokens=cls_tok,
                patch_tokens=pat_tok,
                head_weight=head_w,
                l2_normalize=l2_norm,
                target_size=image_size,
                center_frac=center_frac,
                face_center_frac=face_center_frac,
            )
            for key in per_layer:
                per_layer[key][int(l_idx)].append(hm[key])

    out: dict[str, Any] = {
        "rgb_images": np.stack(rgb_images, axis=0),
        "fake_probs": np.concatenate(all_fake_probs, axis=0),
    }
    for key, lmap in per_layer.items():
        out[key] = {l: np.concatenate(v, axis=0) for l, v in lmap.items()}
    return out


# ==============================================================================
# 5. Curated, Phase-1-Aligned Signed Face-Overlay & Evolution Figures
# ==============================================================================


def _draw_center_box(
    ax: Any,
    size: int,
    center_frac: float,
    edgecolor: str = "white",
    linestyle: str = "--",
    linewidth: float = 1.4,
    alpha: float = 0.92,
) -> None:
    from matplotlib.patches import Rectangle  # type: ignore[import-not-found]

    margin = int(round((1.0 - float(center_frac)) * size / 2.0))
    box_w = size - 2 * margin
    rect = Rectangle(
        (margin, margin),
        box_w,
        box_w,
        linewidth=linewidth,
        edgecolor=edgecolor,
        facecolor="none",
        linestyle=linestyle,
        alpha=alpha,
    )
    ax.add_patch(rect)


def _save_face_overlay_figures(
    out_dir: Path,
    model_tag: str,
    backbone: str,
    fold_name: str,
    face_crop: bool,
    sample_df: pd.DataFrame,
    frozen_res: dict[str, Any],
    tuned_res: dict[str, Any],
    layers: Sequence[int],
    center_frac: float,
    face_center_frac: float,
    curated_attacks: str | Sequence[str] | None = "auto",
    n_example_faces_per_attack: int = 1,
) -> list[Path]:
    """Generate lean curated signed face-overlay grids + 4x4 Real-vs-Fake global synthesis."""
    try:
        import matplotlib  # type: ignore[import-not-found]

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore[import-not-found]
    except ImportError:
        return []

    saved: list[Path] = []
    img_size = int(frozen_res["rgb_images"].shape[1])
    n_layers = len(layers)
    all_attacks = sorted(sample_df["attack"].astype(str).unique().tolist())
    selected_attacks = _resolve_curated_attacks_for_fold(
        all_attacks, fold_name=fold_name, curated_attacks=curated_attacks
    )
    box_is_adapted = abs(float(face_center_frac) - float(center_frac)) > 1e-3

    # 1) Curated individual signed Patch-CAM grids (Blue = pushes REAL, Red = pushes FAKE)
    for atk in selected_attacks:
        fake_idxs = sample_df.index[
            (sample_df["attack"].astype(str) == atk) & (sample_df["label"] == 1)
        ].tolist()
        if not fake_idxs:
            fake_idxs = sample_df.index[sample_df["attack"].astype(str) == atk].tolist()
        for ex_i, idx in enumerate(fake_idxs[: max(1, int(n_example_faces_per_attack))]):
            rgb = tuned_res["rgb_images"][idx]
            lbl_str = "FAKE" if int(sample_df.iloc[idx]["label"]) == 1 else "REAL"
            p_froz = float(frozen_res["fake_probs"][idx])
            p_gend = float(tuned_res["fake_probs"][idx])

            vmax = max(
                float(np.percentile(np.abs(res_d["cam_maps"][int(l_idx)][idx]), 98))
                for res_d in (frozen_res, tuned_res)
                for l_idx in layers
            )
            vmax = max(vmax, 1e-3)

            fig, axes = plt.subplots(2, n_layers + 1, figsize=(3.2 * (n_layers + 1), 6.6))
            row_specs = [
                (0, f"Frozen {backbone}\n(Before LN-Tuning, p={p_froz:.2f})", frozen_res),
                (1, f"GenD LN-Tuned\n(After ~0.03% PEFT, p={p_gend:.2f})", tuned_res),
            ]
            last_im = None
            for r_i, r_title, res_dict in row_specs:
                ax0 = axes[r_i, 0]
                ax0.imshow(rgb)
                _draw_center_box(ax0, img_size, face_center_frac, edgecolor="white", linestyle="--")
                if box_is_adapted:
                    _draw_center_box(
                        ax0, img_size, center_frac, edgecolor="cyan", linestyle=":", linewidth=1.1, alpha=0.8
                    )
                box_lbl = (
                    f"Face {face_center_frac*100:.0f}% (white)\nLegacy 58% (cyan)"
                    if box_is_adapted
                    else f"Face Box ({center_frac*100:.0f}%)"
                )
                ax0.set_title(box_lbl if r_i == 0 else f"{atk} ({lbl_str})", fontsize=8.5)
                ax0.set_ylabel(r_title, fontsize=8.8, fontweight="bold")
                ax0.set_xticks([])
                ax0.set_yticks([])

                for c_i, l_idx in enumerate(layers, start=1):
                    ax = axes[r_i, c_i]
                    signed_hm = res_dict["cam_maps"][int(l_idx)][idx]
                    bord_face = float(res_dict["cam_bord_face_pct"][int(l_idx)][idx])
                    focus_cb = float(res_dict["face_focus_ratio"][int(l_idx)][idx])
                    ax.imshow(rgb)
                    last_im = ax.imshow(
                        signed_hm, cmap="coolwarm", alpha=0.58, vmin=-vmax, vmax=vmax
                    )
                    _draw_center_box(ax, img_size, face_center_frac, edgecolor="white", linestyle="--")
                    ax.set_title(
                        f"L{l_idx} | bord={bord_face:.1f}%\nFocus C/B={focus_cb:.2f}x",
                        fontsize=8.5,
                    )
                    ax.set_xticks([])
                    ax.set_yticks([])

            if last_im is not None:
                cbar_ax = fig.add_axes([0.925, 0.12, 0.016, 0.72])
                cbar = fig.colorbar(last_im, cax=cbar_ax)
                cbar.set_label("← REAL | FAKE →", fontsize=8)

            crop_note = "face_crop 1.3x" if face_crop else "uncropped"
            fig.suptitle(
                f"Signed Patch-CAM Evolution (L{layers[0]}->L{layers[-1]}, {crop_note}) | {model_tag} | {atk} ({lbl_str})\n"
                "Blue = pushes REAL, Red = pushes FAKE | Focus C/B > 1.0x = Face-Centered (Phase 1 worst = 0.40x)",
                fontsize=10.2,
                fontweight="bold",
            )
            fig.subplots_adjust(left=0.06, right=0.905, top=0.83, bottom=0.04, wspace=0.08, hspace=0.22)
            suffix = "" if ex_i == 0 else f"_{ex_i}"
            out_png = out_dir / f"face_heatmap_layer_evolution_{model_tag}_{atk}{suffix}.png"
            fig.savefig(out_png, dpi=150)
            plt.close(fig)
            saved.append(out_png)

    # 2) Signed Global Mean Synthesis — REAL vs FAKE separated (mirrors Phase 1/2 00_synthese_globale)
    real_mask = (sample_df["label"].to_numpy(dtype=np.int64) == 0)
    fake_mask = (sample_df["label"].to_numpy(dtype=np.int64) == 1)
    row_defs: list[tuple[str, dict[str, Any], np.ndarray]] = []
    if real_mask.any():
        row_defs.append((f"Frozen REAL (n={int(real_mask.sum())})", frozen_res, real_mask))
        row_defs.append((f"GenD REAL (n={int(real_mask.sum())})", tuned_res, real_mask))
    if fake_mask.any():
        row_defs.append((f"Frozen FAKE (n={int(fake_mask.sum())})", frozen_res, fake_mask))
        row_defs.append((f"GenD FAKE (n={int(fake_mask.sum())})", tuned_res, fake_mask))
    if not row_defs:
        all_m = np.ones(len(sample_df), dtype=bool)
        row_defs = [("Frozen (Before)", frozen_res, all_m), ("GenD (After)", tuned_res, all_m)]

    n_rows = len(row_defs)
    all_mean_maps = [
        np.mean(res_d["cam_maps"][int(l_idx)][mask], axis=0)
        for _, res_d, mask in row_defs
        for l_idx in layers
    ]
    vmax_g = max(float(np.percentile(np.abs(m), 98)) for m in all_mean_maps)
    vmax_g = max(vmax_g, 1e-3)

    fig, axes = plt.subplots(n_rows, n_layers, figsize=(3.2 * n_layers + 0.6, 2.75 * n_rows + 1.0))
    axes_2d = np.asarray(axes).reshape(n_rows, n_layers)
    last_hm = None
    for r_i, (r_label, res_dict, mask) in enumerate(row_defs):
        for c_i, l_idx in enumerate(layers):
            ax = axes_2d[r_i, c_i]
            mean_signed = np.mean(res_dict["cam_maps"][int(l_idx)][mask], axis=0)
            bord_mean_map = border_energy_ratio(mean_signed, center_frac=face_center_frac)
            focus_mean_map = center_vs_border_density_ratio(mean_signed, center_frac=face_center_frac)
            last_hm = ax.imshow(mean_signed, cmap="coolwarm", vmin=-vmax_g, vmax=vmax_g)
            _draw_center_box(ax, img_size, face_center_frac, edgecolor="black", linestyle="--", linewidth=1.2)
            ax.set_title(
                f"L{l_idx} | bord={bord_mean_map:.1f}% | C/B={focus_mean_map:.2f}x",
                fontsize=8.3,
            )
            if c_i == 0:
                ax.set_ylabel(r_label, fontsize=8.8, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    if last_hm is not None:
        cbar_ax = fig.add_axes([0.925, 0.10, 0.016, 0.76])
        cbar = fig.colorbar(last_hm, cax=cbar_ax)
        cbar.set_label("← REAL | FAKE →", fontsize=8.5)

    unif_f = uniform_border_baseline_pct(img_size, face_center_frac)
    fig.suptitle(
        f"Signed Global Mean Patch-CAM: REAL vs. FAKE ({model_tag})\n"
        f"Box = {face_center_frac*100:.1f}% face-aligned (uniform bord={unif_f:.1f}%) | "
        f"C/B > 1.0x = Face Focus (Phase 1 CLIP Fake / DINO Real = 0.40x)",
        fontsize=10.5,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.07, right=0.905, top=0.88, bottom=0.04, wspace=0.08, hspace=0.22)
    mean_png = out_dir / f"face_heatmap_global_mean_layers_{model_tag}.png"
    fig.savefig(mean_png, dpi=150)
    plt.close(fig)
    saved.append(mean_png)
    return saved


def _save_layer_evolution_curve_plot(
    out_dir: Path,
    layer_evo_df: pd.DataFrame,
    layers: Sequence[int],
    phase2_range: tuple[float, float] = PHASE2_BASELINE_RANGE,
) -> Path | None:
    """Plot 3-panel quantitative evolution directly comparable against Phase 1/2 diagnostics."""
    if layer_evo_df.empty:
        return None
    try:
        import matplotlib  # type: ignore[import-not-found]

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore[import-not-found]
    except ImportError:
        return None

    all_df = layer_evo_df[layer_evo_df["attack"] == "ALL"].copy()
    if all_df.empty:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))
    x_pos = np.arange(len(layers))
    x_labels = [f"L{l}" for l in layers]

    has_face_cols = "cam_bord_face_pct_mean" in all_df.columns and "face_focus_ratio_mean" in all_df.columns
    unif_face = (
        float(all_df["uniform_bord_face_pct"].iloc[0])
        if "uniform_bord_face_pct" in all_df.columns
        else uniform_border_baseline_pct(224, 0.58)
    )

    # Panel 1: Face-aligned CAM_bord_% vs exact uniform baseline
    ax0 = axes[0]
    ax0.axhline(
        unif_face,
        color="#444444",
        linestyle=":",
        linewidth=1.5,
        label=f"Uniform Map Baseline ({unif_face:.1f}%)",
    )
    col_p1 = "cam_bord_face_pct_mean" if has_face_cols else "cam_bord_pct_mean"
    for (tag, stage), grp in all_df.groupby(["model_tag", "stage"], sort=False):
        y_vals = [
            float(grp[grp["layer"] == int(l)][col_p1].iloc[0])
            if not grp[grp["layer"] == int(l)].empty
            else float("nan")
            for l in layers
        ]
        is_f = str(stage) == "frozen_before"
        ax0.plot(
            x_pos,
            y_vals,
            marker="s" if is_f else "o",
            linestyle="--" if is_f else "-",
            linewidth=1.6 if is_f else 2.2,
            alpha=0.8 if is_f else 1.0,
            label=f"{tag} ({'Frozen' if is_f else 'GenD'})",
        )
    ax0.set_title("1. Face-Aligned Patch-CAM Border (%)\n(Lower than Uniform = Face Focus)", fontsize=9.8, fontweight="bold")
    ax0.set_xlabel("Strategic ViT Layer Depth")
    ax0.set_ylabel("Border Energy Outside Face Box (%)")
    ax0.set_xticks(x_pos)
    ax0.set_xticklabels(x_labels)
    ax0.set_ylim(0.0, 100.0)
    ax0.grid(True, linestyle="--", alpha=0.35)

    # Panel 2: Area-Normalized Facial Focus Ratio (C/B) vs Phase 1/2 Diagnostic (0.40x)
    ax1 = axes[1]
    ax1.axhline(1.0, color="#444444", linestyle=":", linewidth=1.5, label="Uniform Map (1.00x)")
    ax1.axhline(
        PHASE1_DIAGNOSTIC_WORST_FOCUS_RATIO,
        color="#d62728",
        linestyle="-.",
        linewidth=1.6,
        label=f"Phase 1/2 Border Overfit ({PHASE1_DIAGNOSTIC_WORST_FOCUS_RATIO:.2f}x = 83% bord)",
    )
    ax1.axhspan(0.0, 1.0, color="#d62728", alpha=0.07)
    ax1.axhspan(1.0, 2.5, color="#2ca02c", alpha=0.06)
    col_p2 = "face_focus_ratio_mean" if has_face_cols else "legacy58_focus_ratio_mean"
    for (tag, stage), grp in all_df.groupby(["model_tag", "stage"], sort=False):
        y_vals = [
            float(grp[grp["layer"] == int(l)][col_p2].iloc[0])
            if (col_p2 in grp.columns and not grp[grp["layer"] == int(l)].empty)
            else float("nan")
            for l in layers
        ]
        is_f = str(stage) == "frozen_before"
        ax1.plot(
            x_pos,
            y_vals,
            marker="s" if is_f else "o",
            linestyle="--" if is_f else "-",
            linewidth=1.6 if is_f else 2.2,
            alpha=0.8 if is_f else 1.0,
            label=f"{tag} ({'Frozen' if is_f else 'GenD'})",
        )
    ax1.set_title("2. Area-Normalized Facial Focus Ratio (C/B)\n(> 1.0x = Face Focus | < 1.0x = Border Overfit)", fontsize=9.8, fontweight="bold")
    ax1.set_xlabel("Strategic ViT Layer Depth")
    ax1.set_ylabel("Center / Border Energy Density Ratio")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(x_labels)
    ax1.set_ylim(0.0, 2.5)
    ax1.grid(True, linestyle="--", alpha=0.35)

    # Panel 3: [CLS]-to-Patch Cosine Similarity Border Energy (labeled accurately!)
    ax2 = axes[2]
    ax2.axhline(
        unif_face,
        color="#444444",
        linestyle=":",
        linewidth=1.5,
        label=f"Uniform Map ({unif_face:.1f}%)",
    )
    col_p3 = "attn_bord_face_pct_mean" if "attn_bord_face_pct_mean" in all_df.columns else "attn_bord_pct_mean"
    for (tag, stage), grp in all_df.groupby(["model_tag", "stage"], sort=False):
        y_vals = [
            float(grp[grp["layer"] == int(l)][col_p3].iloc[0])
            if not grp[grp["layer"] == int(l)].empty
            else float("nan")
            for l in layers
        ]
        is_f = str(stage) == "frozen_before"
        ax2.plot(
            x_pos,
            y_vals,
            marker="s" if is_f else "o",
            linestyle="--" if is_f else "-",
            linewidth=1.6 if is_f else 2.2,
            alpha=0.8 if is_f else 1.0,
            label=f"{tag} ({'Frozen' if is_f else 'GenD'})",
        )
    ax2.set_title("3. [CLS]-to-Patch Cosine Border (%)\n(Cosine Relevance — Not Softmax Attention)", fontsize=9.8, fontweight="bold")
    ax2.set_xlabel("Strategic ViT Layer Depth")
    ax2.set_ylabel("Peripheral Cosine Energy (%)")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(x_labels)
    ax2.set_ylim(0.0, 100.0)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=7.3, loc="lower left")

    fig.suptitle(
        "Patch-CAM Spatial Evolution Across Depth vs. Phase 1/2 Diagnostic Baseline",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png = out_dir / "patch_cam_layer_evolution_curve.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png


# ==============================================================================
# 6. Full Pipeline Entrypoint for Multi-Layer Patch-CAM Comparison
# ==============================================================================


def compare_frozen_vs_gend_layer_evolution(
    checkpoints: Sequence[str | Path],
    manifest: pd.DataFrame | str | Path,
    output_dir: str | Path,
    root_dir: str | Path | None = None,
    layers: Sequence[int] = DEFAULT_STRATEGIC_LAYERS,
    n_images: int = 24,
    center_frac: float = 0.58,
    adapt_center_frac_to_face_crop: bool = True,
    phase2_range: tuple[float, float] = PHASE2_BASELINE_RANGE,
    curated_attacks: str | Sequence[str] | None = "auto",
    n_example_faces_per_attack: int = 1,
    batch_size: int = 16,
    device: str = "auto",
    save_plots: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare Frozen Backbone (Before) vs. GenD LN-Tuned (After) across strategic layers."""
    seed_everything(seed)
    df = manifest if isinstance(manifest, pd.DataFrame) else load_manifest(manifest)
    sample_df = select_balanced_patch_cam_samples(df, n_images=n_images, split="test", seed=seed)
    clean_layers = tuple(int(l) for l in layers)

    precision = resolve_training_precision(
        device=device,
        requested_dtype="auto",
        effective_batch_size=batch_size,
        t4_micro_batch_size=batch_size,
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    evo_rows: list[dict[str, Any]] = []
    per_image_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    saved_plots: list[Path] = []

    for ckpt_raw in checkpoints:
        ckpt_p = Path(ckpt_raw)
        payload = load_lightweight_checkpoint(ckpt_p, map_location=precision["device"])
        meta = dict(payload.get("metadata", {}))
        backbone = str(meta["backbone"])
        ablation = str(meta.get("ablation", "full_gend"))
        protocol = str(meta.get("protocol", "unknown"))
        fold_name = str(meta.get("fold_name", "unknown"))
        face_crop = bool(meta.get("face_crop", False))
        crop_margin = float(meta.get("crop_margin", 1.3))
        logit_scale_init = infer_logit_scale_init_from_checkpoint(payload)
        spec = get_backbone_spec(backbone)
        image_size = int(meta.get("image_size", spec.image_size))
        model_tag = f"{backbone}_{ablation}_{fold_name}"

        eff_face_frac = (
            compute_effective_face_center_frac(
                base_center_frac=center_frac, face_crop=face_crop, crop_margin=crop_margin
            )
            if adapt_center_frac_to_face_crop
            else float(center_frac)
        )
        unif_legacy_pct = uniform_border_baseline_pct(image_size=image_size, center_frac=center_frac)
        unif_face_pct = uniform_border_baseline_pct(image_size=image_size, center_frac=eff_face_frac)

        if ablation == "lora_qv":
            from deepfake_gen.step06_ablations_and_external_eval.s02_controlled_ablations_lora_and_calibration import (
                build_lora_gend_model,
            )

            tuned_model = build_lora_gend_model(
                backbone_name=backbone,
                rank=int(meta.get("lora_rank", 4)),
                alpha=float(meta.get("lora_alpha", 8.0)),
                logit_scale_init=logit_scale_init,
                device=precision["device"],
                pretrained=True,
                seed=seed,
            )
        else:
            tuned_model = build_gend_model(
                backbone_name=backbone,
                ablation=ablation,
                num_classes=2,
                device=precision["device"],
                pretrained=True,
                seed=seed,
                logit_scale_init=logit_scale_init,
            )
        tuned_model.load_trainable_state_dict(_extract_state_dict_from_ckpt(payload))
        if not (_is_numpy_dummy_model(tuned_model) or hasattr(tuned_model, "head_weight")):
            tuned_model.eval()

        frozen_model = _build_frozen_counterpart_with_same_head(
            tuned_model=tuned_model,
            backbone=backbone,
            ablation=ablation,
            logit_scale_init=logit_scale_init,
            device=precision["device"],
            seed=seed,
        )

        frozen_res = _run_model_multilayer_diagnostics(
            model=frozen_model,
            sample_df=sample_df,
            root_dir=root_dir,
            spec=spec,
            image_size=image_size,
            face_crop=face_crop,
            crop_margin=crop_margin,
            layers=clean_layers,
            center_frac=center_frac,
            face_center_frac=eff_face_frac,
            batch_size=batch_size,
            precision=precision,
        )
        tuned_res = _run_model_multilayer_diagnostics(
            model=tuned_model,
            sample_df=sample_df,
            root_dir=root_dir,
            spec=spec,
            image_size=image_size,
            face_crop=face_crop,
            crop_margin=crop_margin,
            layers=clean_layers,
            center_frac=center_frac,
            face_center_frac=eff_face_frac,
            batch_size=batch_size,
            precision=precision,
        )

        labels_np = sample_df["label"].to_numpy(dtype=np.int64)
        real_mask = labels_np == 0
        fake_mask = labels_np == 1

        def _append_agg_row(
            stage_name: str,
            l_idx: int,
            res_dict: dict[str, Any],
            attack_label: str,
            mask: np.ndarray,
        ) -> None:
            if not np.any(mask):
                return
            c_arr = res_dict["cam_bord_pct"][l_idx][mask]
            a_arr = res_dict["attn_bord_pct"][l_idx][mask]
            cf_arr = res_dict["cam_bord_face_pct"][l_idx][mask]
            af_arr = res_dict["attn_bord_face_pct"][l_idx][mask]
            fr_arr = res_dict["face_focus_ratio"][l_idx][mask]
            lf_arr = res_dict["legacy58_focus_ratio"][l_idx][mask]
            rf_arr = res_dict["cam_raw_face_focus_ratio"][l_idx][mask]
            sm_arr = res_dict["cam_signed_mean"][l_idx][mask]
            evo_rows.append(
                {
                    "model_tag": model_tag,
                    "stage": stage_name,
                    "backbone": backbone,
                    "ablation": ablation,
                    "protocol": protocol,
                    "fold_name": fold_name,
                    "face_crop": bool(face_crop),
                    "effective_face_center_frac": round(eff_face_frac, 4),
                    "uniform_bord_58_pct": round(unif_legacy_pct, 2),
                    "uniform_bord_face_pct": round(unif_face_pct, 2),
                    "layer": int(l_idx),
                    "attack": attack_label,
                    "n_images": int(mask.sum()),
                    "cam_bord_pct_mean": float(np.mean(c_arr)),
                    "cam_bord_pct_std": float(np.std(c_arr, ddof=0)),
                    "attn_bord_pct_mean": float(np.mean(a_arr)),
                    "attn_bord_pct_std": float(np.std(a_arr, ddof=0)),
                    "cam_bord_face_pct_mean": float(np.mean(cf_arr)),
                    "cam_bord_face_pct_std": float(np.std(cf_arr, ddof=0)),
                    "attn_bord_face_pct_mean": float(np.mean(af_arr)),
                    "face_focus_ratio_mean": float(np.mean(fr_arr[np.isfinite(fr_arr)])) if np.any(np.isfinite(fr_arr)) else float("nan"),
                    "legacy58_focus_ratio_mean": float(np.mean(lf_arr[np.isfinite(lf_arr)])) if np.any(np.isfinite(lf_arr)) else float("nan"),
                    "cam_raw_face_focus_ratio_mean": float(np.mean(rf_arr[np.isfinite(rf_arr)])) if np.any(np.isfinite(rf_arr)) else float("nan"),
                    "cam_signed_mean": float(np.mean(sm_arr)),
                }
            )

        all_mask = np.ones(len(sample_df), dtype=bool)
        for stage_name, res_dict in [("frozen_before", frozen_res), ("gend_after", tuned_res)]:
            for l_idx in clean_layers:
                _append_agg_row(stage_name, l_idx, res_dict, "ALL", all_mask)
                _append_agg_row(stage_name, l_idx, res_dict, "ALL_REAL", real_mask)
                _append_agg_row(stage_name, l_idx, res_dict, "ALL_FAKE", fake_mask)
                for atk in sorted(sample_df["attack"].astype(str).unique().tolist()):
                    m = (sample_df["attack"].astype(str) == atk).to_numpy()
                    _append_agg_row(stage_name, l_idx, res_dict, atk, m)

                for i in range(len(sample_df)):
                    row_s = sample_df.iloc[i]
                    per_image_rows.append(
                        {
                            "model_tag": model_tag,
                            "stage": stage_name,
                            "backbone": backbone,
                            "ablation": ablation,
                            "protocol": protocol,
                            "fold_name": fold_name,
                            "face_crop": bool(face_crop),
                            "effective_face_center_frac": round(eff_face_frac, 4),
                            "layer": int(l_idx),
                            "path": str(row_s["path"]),
                            "attack": str(row_s["attack"]),
                            "label": int(row_s["label"]),
                            "p_fake": float(res_dict["fake_probs"][i]),
                            "cam_bord_pct": float(res_dict["cam_bord_pct"][l_idx][i]),
                            "attn_bord_pct": float(res_dict["attn_bord_pct"][l_idx][i]),
                            "cam_bord_face_pct": float(res_dict["cam_bord_face_pct"][l_idx][i]),
                            "attn_bord_face_pct": float(res_dict["attn_bord_face_pct"][l_idx][i]),
                            "face_focus_ratio": float(res_dict["face_focus_ratio"][l_idx][i]),
                            "legacy58_focus_ratio": float(res_dict["legacy58_focus_ratio"][l_idx][i]),
                            "cam_raw_face_focus_ratio": float(res_dict["cam_raw_face_focus_ratio"][l_idx][i]),
                            "cam_signed_mean": float(res_dict["cam_signed_mean"][l_idx][i]),
                        }
                    )

        first_l, last_l = clean_layers[0], clean_layers[-1]
        froz_first = float(np.mean(frozen_res["cam_bord_pct"][first_l]))
        froz_last = float(np.mean(frozen_res["cam_bord_pct"][last_l]))
        gend_first = float(np.mean(tuned_res["cam_bord_pct"][first_l]))
        gend_last = float(np.mean(tuned_res["cam_bord_pct"][last_l]))
        froz_face_last = float(np.mean(frozen_res["cam_bord_face_pct"][last_l]))
        gend_face_last = float(np.mean(tuned_res["cam_bord_face_pct"][last_l]))
        froz_focus_last = float(np.mean(frozen_res["face_focus_ratio"][last_l]))
        gend_focus_last = float(np.mean(tuned_res["face_focus_ratio"][last_l]))
        gend_raw_focus_last = float(np.mean(tuned_res["cam_raw_face_focus_ratio"][last_l]))
        froz_attn_last = float(np.mean(frozen_res["attn_bord_pct"][last_l]))
        gend_attn_last = float(np.mean(tuned_res["attn_bord_pct"][last_l]))
        phase2_mid = 0.5 * (float(phase2_range[0]) + float(phase2_range[1]))

        real_face_bord = float(np.mean(tuned_res["cam_bord_face_pct"][last_l][real_mask])) if real_mask.any() else float("nan")
        fake_face_bord = float(np.mean(tuned_res["cam_bord_face_pct"][last_l][fake_mask])) if fake_mask.any() else float("nan")
        real_focus = float(np.mean(tuned_res["face_focus_ratio"][last_l][real_mask])) if real_mask.any() else float("nan")
        fake_focus = float(np.mean(tuned_res["face_focus_ratio"][last_l][fake_mask])) if fake_mask.any() else float("nan")

        summary_rows.append(
            {
                "model_tag": model_tag,
                "checkpoint": ckpt_p.as_posix(),
                "backbone": backbone,
                "ablation": ablation,
                "protocol": protocol,
                "fold_name": fold_name,
                "face_crop": bool(face_crop),
                "n_images": int(len(sample_df)),
                "center_frac": float(center_frac),
                "effective_face_center_frac": round(eff_face_frac, 4),
                "uniform_bord_58_pct": round(unif_legacy_pct, 2),
                "uniform_bord_face_pct": round(unif_face_pct, 2),
                f"frozen_L{first_l}_cam_bord_pct": round(froz_first, 2),
                f"frozen_L{last_l}_cam_bord_pct": round(froz_last, 2),
                f"gend_L{first_l}_cam_bord_pct": round(gend_first, 2),
                f"gend_L{last_l}_cam_bord_pct": round(gend_last, 2),
                "final_cam_bord_pct_mean": round(gend_last, 2),
                "delta_gend_vs_frozen_final_pct": round(gend_last - froz_last, 2),
                "delta_depth_gend_Llast_minus_Lfirst_pct": round(gend_last - gend_first, 2),
                "delta_vs_phase2_low55_pct": round(gend_last - float(phase2_range[0]), 2),
                "delta_vs_phase2_mid68_pct": round(gend_last - phase2_mid, 2),
                f"frozen_L{last_l}_cam_bord_face_pct": round(froz_face_last, 2),
                f"gend_L{last_l}_cam_bord_face_pct": round(gend_face_last, 2),
                "delta_vs_uniform_face_pct": round(gend_face_last - unif_face_pct, 2),
                f"frozen_L{last_l}_face_focus_ratio": round(froz_focus_last, 3),
                f"gend_L{last_l}_face_focus_ratio": round(gend_focus_last, 3),
                f"gend_L{last_l}_raw_face_focus_ratio": round(gend_raw_focus_last, 3),
                "delta_focus_ratio_vs_phase1_0p40": round(gend_focus_last - PHASE1_DIAGNOSTIC_WORST_FOCUS_RATIO, 3),
                "gend_final_real_cam_bord_face_pct": round(real_face_bord, 2) if np.isfinite(real_face_bord) else float("nan"),
                "gend_final_fake_cam_bord_face_pct": round(fake_face_bord, 2) if np.isfinite(fake_face_bord) else float("nan"),
                "gend_final_real_focus_ratio": round(real_focus, 3) if np.isfinite(real_focus) else float("nan"),
                "gend_final_fake_focus_ratio": round(fake_focus, 3) if np.isfinite(fake_focus) else float("nan"),
                f"frozen_L{last_l}_attn_bord_pct": round(froz_attn_last, 2),
                f"gend_L{last_l}_attn_bord_pct": round(gend_attn_last, 2),
            }
        )

        if save_plots:
            saved_plots.extend(
                _save_face_overlay_figures(
                    out_dir=out_dir,
                    model_tag=model_tag,
                    backbone=backbone,
                    fold_name=fold_name,
                    face_crop=face_crop,
                    sample_df=sample_df,
                    frozen_res=frozen_res,
                    tuned_res=tuned_res,
                    layers=clean_layers,
                    center_frac=center_frac,
                    face_center_frac=eff_face_frac,
                    curated_attacks=curated_attacks,
                    n_example_faces_per_attack=n_example_faces_per_attack,
                )
            )

    evo_df = pd.DataFrame(evo_rows)
    per_img_df = pd.DataFrame(per_image_rows)
    summary_df = pd.DataFrame(summary_rows)

    p_evo = out_dir / "patch_cam_layer_evolution.csv"
    p_img = out_dir / "patch_cam_per_image.csv"
    p_sum_csv = out_dir / "patch_cam_summary.csv"
    p_sum_json = out_dir / "patch_cam_summary.json"

    evo_df.to_csv(p_evo, index=False)
    per_img_df.to_csv(p_img, index=False)
    summary_df.to_csv(p_sum_csv, index=False)

    if save_plots:
        curve_png = _save_layer_evolution_curve_plot(
            out_dir=out_dir,
            layer_evo_df=evo_df,
            layers=clean_layers,
            phase2_range=phase2_range,
        )
        if curve_png is not None:
            saved_plots.append(curve_png)

    summary_payload = {
        "strategic_layers": list(clean_layers),
        "n_images": int(len(sample_df)),
        "center_frac": float(center_frac),
        "adapt_center_frac_to_face_crop": bool(adapt_center_frac_to_face_crop),
        "curated_attacks": curated_attacks if isinstance(curated_attacks, str) else list(curated_attacks or []),
        "phase2_baseline_border_pct_range": [float(phase2_range[0]), float(phase2_range[1])],
        "phase1_diagnostic_worst_focus_ratio": PHASE1_DIAGNOSTIC_WORST_FOCUS_RATIO,
        "n_models": int(len(summary_rows)),
        "models": summary_rows,
        "artifacts": {
            "layer_evolution_csv": p_evo.as_posix(),
            "per_image_csv": p_img.as_posix(),
            "summary_csv": p_sum_csv.as_posix(),
            "summary_json": p_sum_json.as_posix(),
            "plots": [p.as_posix() for p in saved_plots],
        },
    }
    p_sum_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    return {
        "layer_evolution_df": evo_df,
        "per_image_df": per_img_df,
        "summary_df": summary_df,
        "summary": summary_payload,
        "plots": saved_plots,
    }


# ==============================================================================
# 7. CLI Entrypoint
# ==============================================================================


def _discover_checkpoints_for_patchcam(
    explicit_checkpoints: Sequence[str] | None,
    runs_dir: str | Path | None,
    backbone: str | None = None,
    ablation: str | None = None,
    protocol: str | None = None,
    fold: str | None = None,
) -> list[Path]:
    if explicit_checkpoints:
        out = [Path(p) for p in explicit_checkpoints]
        for p in out:
            if not p.is_file():
                raise FileNotFoundError(f"Checkpoint not found: {p}")
        return out

    if runs_dir is None or not Path(runs_dir).is_dir():
        raise FileNotFoundError(f"Step 3 runs directory not found: {runs_dir}")

    matched: list[Path] = []
    for p in sorted(Path(runs_dir).rglob("best_crossgen.pt")):
        try:
            payload = load_lightweight_checkpoint(p, map_location="cpu")
            meta = payload.get("metadata", {})
        except Exception:
            continue
        if backbone and str(meta.get("backbone", "")) != str(backbone):
            continue
        if ablation and str(meta.get("ablation", "")) != str(ablation):
            continue
        if protocol and str(meta.get("protocol", "")) != str(protocol):
            continue
        if fold and str(meta.get("fold_name", "")) != str(fold):
            continue
        matched.append(p)

    if not matched:
        raise FileNotFoundError(
            f"No best_crossgen.pt checkpoints matched under {runs_dir} "
            f"(backbone={backbone}, ablation={ablation}, protocol={protocol}, fold={fold})."
        )
    return matched


def _parse_layers(raw: str | Sequence[int]) -> tuple[int, ...]:
    if isinstance(raw, str):
        vals = [int(tok.strip()) for tok in raw.split(",") if tok.strip()]
    else:
        vals = [int(v) for v in raw]
    if not vals:
        return DEFAULT_STRATEGIC_LAYERS
    return tuple(dict.fromkeys(vals))


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 4.2: Strategic Multi-Layer (L6->L24) Signed Face Patch-CAM & Phase 1/2 Evolution."
    )
    parser.add_argument(
        "--config",
        default="configs/eval_cross_generator.yaml",
        help="Step 4-5 YAML configuration.",
    )
    parser.add_argument(
        "--checkpoint",
        nargs="+",
        default=None,
        help="Explicit best_crossgen.pt checkpoint path(s).",
    )
    parser.add_argument("--runs-dir", default=None, help="Step 3 runs root to discover checkpoints.")
    parser.add_argument("--manifest", required=True, help="Step 1 zero-leakage manifest CSV.")
    parser.add_argument("--root-dir", default=None, help="Root folder resolving relative manifest paths.")
    parser.add_argument("--backbone", default=None, help="Optional backbone filter.")
    parser.add_argument("--ablation", default="full_gend", help="Optional ablation filter (default: full_gend).")
    parser.add_argument("--protocol", default=None, help="Optional protocol filter.")
    parser.add_argument("--fold", default=None, help="Optional fold filter (e.g. warping_to_latent).")
    parser.add_argument("--layers", default=None, help="Comma-separated strategic layers (default: 6,12,18,24).")
    parser.add_argument("--n-images", type=int, default=None, help="Balanced test faces (default: 24).")
    parser.add_argument("--center-frac", type=float, default=None, help="Base uncropped facial box fraction (default: 0.58).")
    parser.add_argument(
        "--no-adapt-center-frac",
        action="store_true",
        help="Keep fixed center_frac even when face_crop=True (disables 1.3x facial-box adaptation).",
    )
    parser.add_argument(
        "--curated-attacks",
        default=None,
        help="Attacks to plot individually: 'auto' (1 unseen target/fold, default) | 'all' | comma list (e.g. HyperReenact,LIA).",
    )
    parser.add_argument("--output-dir", default=None, help="Destination directory.")
    parser.add_argument("--batch-size", type=int, default=16, help="Inference batch size (default: 16).")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="Compute device.")
    parser.add_argument("--no-plots", action="store_true", help="Disable matplotlib PNG figures.")
    parser.add_argument("--dry-run", action="store_true", help="Cap images to <= 12 for quick smoke verification.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed (default: 42).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    cfg_p = Path(args.config)
    if not cfg_p.is_absolute():
        cfg_p = resolve_repo_root() / cfg_p
    cfg = load_yaml_config(cfg_p) if cfg_p.is_file() else {}
    paths_cfg = cfg.get("paths", {})
    pc_cfg = cfg.get("patch_cam", {})

    runs_dir = args.runs_dir or paths_cfg.get("step03_runs_root", "runs/step03_gend_training")
    out_dir = args.output_dir or (
        Path(paths_cfg.get("step04_05_runs_root", "runs/step04_05_final_evaluation")) / "patch_cam"
    )
    layers = _parse_layers(
        args.layers if args.layers is not None else pc_cfg.get("strategic_layers", DEFAULT_STRATEGIC_LAYERS)
    )
    n_images = int(args.n_images if args.n_images is not None else pc_cfg.get("n_images", 24))
    if args.dry_run:
        n_images = min(n_images, 12)
    center_frac = float(args.center_frac if args.center_frac is not None else pc_cfg.get("center_frac", 0.58))
    adapt_crop = (
        False
        if args.no_adapt_center_frac
        else bool(pc_cfg.get("adapt_center_frac_to_face_crop", True))
    )
    curated_atk = (
        args.curated_attacks
        if args.curated_attacks is not None
        else pc_cfg.get("curated_attacks", "auto")
    )
    p2_raw = pc_cfg.get("phase2_baseline_border_pct_range", list(PHASE2_BASELINE_RANGE))
    phase2_range = (float(p2_raw[0]), float(p2_raw[1]))
    n_ex = int(pc_cfg.get("n_example_faces_per_attack", 1))

    ckpts = _discover_checkpoints_for_patchcam(
        explicit_checkpoints=args.checkpoint,
        runs_dir=runs_dir,
        backbone=args.backbone,
        ablation=args.ablation,
        protocol=args.protocol,
        fold=args.fold,
    )

    res = compare_frozen_vs_gend_layer_evolution(
        checkpoints=ckpts,
        manifest=args.manifest,
        output_dir=out_dir,
        root_dir=args.root_dir,
        layers=layers,
        n_images=n_images,
        center_frac=center_frac,
        adapt_center_frac_to_face_crop=adapt_crop,
        phase2_range=phase2_range,
        curated_attacks=curated_atk,
        n_example_faces_per_attack=n_ex,
        batch_size=args.batch_size,
        device=args.device,
        save_plots=(not args.no_plots),
        seed=args.seed,
    )
    arts = res["summary"]["artifacts"]
    print(
        f"[Step 4.2 OK] Analyzed {len(ckpts)} checkpoint(s) across layers={list(layers)} "
        f"on {res['summary']['n_images']} balanced test faces -> {out_dir}"
    )
    print(f"  - Layer evolution CSV : {arts['layer_evolution_csv']} ({len(res['layer_evolution_df'])} rows)")
    print(f"  - Per-image CSV       : {arts['per_image_csv']} ({len(res['per_image_df'])} rows)")
    print(f"  - Summary CSV / JSON  : {arts['summary_csv']} | {arts['summary_json']}")
    if res["plots"]:
        print(f"  - Saved curated PNGs  : {len(res['plots'])} plot(s) (curated_attacks={curated_atk})")


if __name__ == "__main__":
    main()
