"""Step 4.2 — Strategic Multi-Layer Face-Overlay Patch-CAM & Border-Energy Diagnostics.

================================================================================
PURPOSE IN THE CROSS-GENERATOR PIPELINE (STEPS 4 & 5)
================================================================================
Directly answers the central interpretability question of our study:

  **"Does GenD LayerNorm-only PEFT (~0.03% params) concentrate spatial decision
  evidence onto facial manipulation regions across transformer depth
  (L6 -> L12 -> L18 -> L24), instead of overfitting peripheral background
  borders (55-81% border energy observed in Phase 2)?"**

How It Works (Single Forward Pass via Clean PyTorch Forward Hooks):
  1. Hooks 4 strategic transformer depths of 24-block ViT-L/14 (``CLIP ViT-L/14``
     & ``DINOv2 ViT-L/14``): **L6 (25%)**, **L12 (50%)**, **L18 (75%)**, and
     **L24 (100%)** — plus an exact deterministic 4-layer ``8x8`` spatial fallback
     on ``DummyCPUGenDModel`` for fast local CPU unit tests.
  2. Projects every layer's ``16x16`` (256) spatial patch tokens through the
     final post-transformer LayerNorm (logit-lens) and onto the GenD signed
     decision vector ``w_fake - w_real`` -> **Layer-Wise Patch-CAM** (upsampled
     bicubically to ``224x224``).
  3. Also computes **Layer-Wise ``[CLS]``-to-Patch Cosine Relevance** measuring
     where the global ``[CLS]`` token concentrates attention across depth.
  4. Evaluates the exact Phase 2e peripheral border energy metric:
       ``border_energy_ratio(heat_2d, center_frac=0.58)`` -> ``CAM_bord_%`` & ``Attn_bord_%``
     comparing **Frozen Backbone (Before LN-Tuning, same linear head)** vs.
     **GenD LN-Tuned Checkpoint (After ~0.03% PEFT)** on the exact same 24
     balanced test faces (12 real + 12 fake, 2 per attack across all 6 generators).

Outputs written into ``<output-dir>`` (default: ``runs/step04_05_final_evaluation/patch_cam``):
  - ``patch_cam_layer_evolution.csv`` (per model x stage x layer x attack stats)
  - ``patch_cam_per_image.csv`` (per image x stage x layer metrics & fake prob)
  - ``patch_cam_summary.csv`` & ``patch_cam_summary.json``
  - Optional matplotlib visual face-overlay PNG figures (when matplotlib is installed):
      * ``face_heatmap_layer_evolution_<tag>_<attack>.png``
        (2x5 face-overlay grid: [Original | L6 | L12 | L18 | L24], Top=Frozen, Bottom=GenD!)
      * ``face_heatmap_global_mean_layers_<tag>.png``
        (Mean spatial heatmap over all 24 test faces across L6 -> L12 -> L18 -> L24)
      * ``patch_cam_layer_evolution_curve.png``
        (Quantitative CAM_bord_% depth curve vs. Phase 2 55-81% baseline band)

================================================================================
WHERE TO RUN (LOCAL CPU vs. GOOGLE COLAB PRO)
================================================================================
- **LOCAL LINUX CPU:** Runs end-to-end on ``dummy_cpu`` checkpoints in <1s for
  unit tests and ``--dry-run`` verification (zero GPU, zero PyTorch required).
- **GOOGLE COLAB PRO (L4 / A100 GPU):** Runs on real Step 3 ``clip_vit_l14`` and
  ``dinov2_vit_l14`` checkpoints over 24 balanced test faces in ~10 seconds,
  generating all high-DPI face-overlay figures directly into synced Drive!

================================================================================
HOW TO EXECUTE IN YOUR UBUNTU TERMINAL (SIMPLE COMMANDS)
================================================================================
Run ``source .venv/bin/activate`` once in your terminal, then:

1. Run multi-layer face Patch-CAM on all synced Step 3 checkpoints (Colab Pro GPU):
     python3 src/deepfake_gen/step04_05_final_evaluation/s02_patch_cam_border_diagnostics.py --runs-dir runs/step03_gend_training --manifest /content/manifest_colab.csv --root-dir /content --protocol cross_family --n-images 24 --output-dir runs/step04_05_final_evaluation/patch_cam

2. Local CPU smoke check on a dummy_cpu checkpoint:
     python3 src/deepfake_gen/step04_05_final_evaluation/s02_patch_cam_border_diagnostics.py --checkpoint runs/step03_gend_training/dummy_cpu/full_gend/cross_family/warping_to_latent/best_crossgen.pt --manifest runs/step01_data_preparation/manifests/hqreenact_fast_debug_zero_leakage_manifest.csv --n-images 12 --device cpu --no-plots

================================================================================
CLI OPTIONS
================================================================================
  --config PATH          Step 4-5 YAML config (default: configs/eval_cross_generator.yaml)
  --checkpoint PATH      Explicit Step 3 best_crossgen.pt checkpoint (may be passed multiple times)
  --runs-dir PATH        Step 3 runs root to discover best_crossgen.pt checkpoints
  --manifest PATH        Step 1 zero-leakage manifest CSV (required)
  --root-dir PATH        Optional root folder resolving relative manifest paths
  --backbone NAME        Optional backbone filter when discovering under --runs-dir
  --ablation MODE        Optional ablation filter (default: full_gend)
  --protocol NAME        Optional protocol filter (default: cross_family)
  --fold NAME            Optional fold filter (e.g. warping_to_latent)
  --layers STR           Comma-separated strategic layers (default: 6,12,18,24)
  --n-images INT         Balanced test faces to analyze (default: 24 = 12 real + 12 fake)
  --center-frac FLOAT    Central facial box fraction (default: 0.58 — exact Phase 2e metric)
  --output-dir PATH      Destination folder (default: runs/step04_05_final_evaluation/patch_cam)
  --batch-size INT       Inference batch size (default: 16)
  --device NAME          auto | cpu | cuda (default: auto)
  --no-plots             Skip matplotlib PNG figure generation
  --dry-run              Cap sample count to <= 12 for fast smoke verification
  --seed INT             Deterministic seed (default: 42)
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
    DummyCPUGenDModel,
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


# ==============================================================================
# 1. Exact Phase 2e Border Energy Metric & Upsampling
# ==============================================================================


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
    if not (0.0 < float(center_frac) < 1.0):
        raise ValueError(f"center_frac must lie strictly in (0, 1), got {center_frac}.")
    h, w = arr.shape
    total = float(arr.sum())
    if total <= 1e-12:
        return 0.0
    margin_h = int(round((1.0 - float(center_frac)) * h / 2.0))
    margin_w = int(round((1.0 - float(center_frac)) * w / 2.0))
    margin_h = min(margin_h, max(0, (h - 1) // 2))
    margin_w = min(margin_w, max(0, (w - 1) // 2))
    center = arr[margin_h : h - margin_h, margin_w : w - margin_w]
    center_energy = float(center.sum())
    ratio = 1.0 - (center_energy / total)
    return float(np.clip(ratio * 100.0, 0.0, 100.0))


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
    # Handle open_clip (L, B, D) vs (B, L, D) cleanly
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
    # Skip any prefix register tokens (e.g. DINOv2 with registers) by taking trailing side^2 tokens.
    spatial = rest[:, -n_spatial:, :]
    return cls_tok.astype(np.float32), spatial.astype(np.float32)


def extract_multilayer_spatial_tokens(
    model: Any,
    x: Any,
    layers: Sequence[int] = DEFAULT_STRATEGIC_LAYERS,
    amp_enabled: bool = False,
    amp_dtype: Any = None,
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """Capture ``(cls_tokens (B, D), patch_tokens (B, P, D))`` at strategic layers + logits.

    Single forward pass for all requested layers (e.g. ``(6, 12, 18, 24)`` on ViT-L/14).
    """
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

    # Map requested 1-indexed layers cleanly to valid [1..n_blocks]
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
# 3. Layer-Wise Patch-CAM & [CLS]-to-Patch Cosine Relevance Maps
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
) -> dict[str, np.ndarray]:
    """Compute Patch-CAM (``CAM_bord_%``) and ``[CLS]``-to-Patch relevance (``Attn_bord_%``)."""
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

    w_diff = (w_arr[1] - w_arr[0]).astype(np.float32)
    pat_for_cam = _l2_normalize_last(pat_arr) if l2_normalize else pat_arr
    cls_norm = _l2_normalize_last(cls_arr)
    pat_norm = _l2_normalize_last(pat_arr)

    # Signed discriminative Patch-CAM & [CLS]-to-Patch cosine relevance on GxG grid
    cam_grids = np.einsum("bpd,d->bp", pat_for_cam, w_diff, optimize=True).reshape(bsz, side, side)
    attn_grids = np.einsum("bd,bpd->bp", cls_norm, pat_norm, optimize=True).reshape(bsz, side, side)

    cam_maps = np.empty((bsz, target_size, target_size), dtype=np.float32)
    attn_maps = np.empty((bsz, target_size, target_size), dtype=np.float32)
    cam_bord = np.empty((bsz,), dtype=np.float64)
    attn_bord = np.empty((bsz,), dtype=np.float64)

    for i in range(bsz):
        c_up = _upsample_2d(cam_grids[i], target_size=target_size)
        a_up = _upsample_2d(attn_grids[i], target_size=target_size)
        cam_maps[i] = c_up
        attn_maps[i] = a_up
        cam_bord[i] = border_energy_ratio(c_up, center_frac=center_frac)
        attn_bord[i] = border_energy_ratio(a_up, center_frac=center_frac)

    return {
        "cam_maps": cam_maps,
        "attn_maps": attn_maps,
        "cam_bord_pct": cam_bord,
        "attn_bord_pct": attn_bord,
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


def _build_frozen_counterpart_with_same_head(
    tuned_model: Any,
    backbone: str,
    ablation: str,
    logit_scale_init: float | None,
    device: str,
    seed: int,
) -> Any:
    """Construct exact Frozen Backbone (Before LN-Tuning) sharing the tuned linear head."""
    frozen_model = build_gend_model(
        backbone_name=backbone,
        ablation=ablation,
        num_classes=2,
        device=device,
        pretrained=True,
        seed=seed,
        logit_scale_init=logit_scale_init,
    )
    if _is_numpy_dummy_model(tuned_model):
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
    batch_size: int,
    precision: dict[str, Any],
) -> dict[str, Any]:
    """Run multi-layer Patch-CAM over ``sample_df`` and return per-layer maps & metrics."""
    is_dummy = _is_numpy_dummy_model(model)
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

    # Also capture clean RGB uint8 display images matching exact preprocessing (including face crop)
    rgb_images: list[np.ndarray] = []
    for idx in range(len(sample_df)):
        raw_path = Path(str(sample_df.iloc[idx]["path"]))
        full_p = (Path(root_dir) / raw_path) if (root_dir is not None and not raw_path.is_absolute()) else raw_path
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

    per_layer_cam: dict[int, list[np.ndarray]] = {int(l): [] for l in layers}
    per_layer_attn: dict[int, list[np.ndarray]] = {int(l): [] for l in layers}
    per_layer_cam_bord: dict[int, list[np.ndarray]] = {int(l): [] for l in layers}
    per_layer_attn_bord: dict[int, list[np.ndarray]] = {int(l): [] for l in layers}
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
            )
            per_layer_cam[int(l_idx)].append(hm["cam_maps"])
            per_layer_attn[int(l_idx)].append(hm["attn_maps"])
            per_layer_cam_bord[int(l_idx)].append(hm["cam_bord_pct"])
            per_layer_attn_bord[int(l_idx)].append(hm["attn_bord_pct"])

    return {
        "rgb_images": np.stack(rgb_images, axis=0),
        "fake_probs": np.concatenate(all_fake_probs, axis=0),
        "cam_maps": {l: np.concatenate(v, axis=0) for l, v in per_layer_cam.items()},
        "attn_maps": {l: np.concatenate(v, axis=0) for l, v in per_layer_attn.items()},
        "cam_bord_pct": {l: np.concatenate(v, axis=0) for l, v in per_layer_cam_bord.items()},
        "attn_bord_pct": {l: np.concatenate(v, axis=0) for l, v in per_layer_attn_bord.items()},
    }


# ==============================================================================
# 5. Publication-Grade Face-Overlay & Layer-Evolution Figures (Matplotlib)
# ==============================================================================


def _draw_center_box(ax: Any, size: int, center_frac: float) -> None:
    from matplotlib.patches import Rectangle  # type: ignore[import-not-found]

    margin = int(round((1.0 - float(center_frac)) * size / 2.0))
    box_w = size - 2 * margin
    rect = Rectangle(
        (margin, margin),
        box_w,
        box_w,
        linewidth=1.3,
        edgecolor="white",
        facecolor="none",
        linestyle="--",
        alpha=0.92,
    )
    ax.add_patch(rect)


def _normalize_abs_heatmap_for_overlay(heat_2d: np.ndarray) -> np.ndarray:
    arr = np.abs(np.asarray(heat_2d, dtype=np.float32))
    hi = float(np.percentile(arr, 99.0))
    if hi <= 1e-8:
        hi = float(arr.max())
    if hi <= 1e-8:
        return np.zeros_like(arr)
    return np.clip(arr / hi, 0.0, 1.0)


def _save_face_overlay_figures(
    out_dir: Path,
    model_tag: str,
    backbone: str,
    sample_df: pd.DataFrame,
    frozen_res: dict[str, Any],
    tuned_res: dict[str, Any],
    layers: Sequence[int],
    center_frac: float,
    n_example_faces_per_attack: int = 1,
) -> list[Path]:
    """Generate per-attack face-overlay L6->L24 grids and global mean heatmap PNGs."""
    try:
        import matplotlib  # type: ignore[import-not-found]

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore[import-not-found]
    except ImportError:
        return []

    saved: list[Path] = []
    img_size = int(frozen_res["rgb_images"].shape[1])
    n_layers = len(layers)
    attacks = sorted(sample_df["attack"].astype(str).unique().tolist())

    # 1) Representative face overlay grids (Top: Frozen Baseline | Bottom: GenD LN-Tuned)
    for atk in attacks:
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

            fig, axes = plt.subplots(2, n_layers + 1, figsize=(3.0 * (n_layers + 1), 6.2))
            row_specs = [
                (0, f"Frozen {backbone}\n(Before LN-Tuning, p={p_froz:.2f})", frozen_res),
                (1, f"GenD LN-Tuned\n(After ~0.03% PEFT, p={p_gend:.2f})", tuned_res),
            ]
            for r_i, r_title, res_dict in row_specs:
                ax0 = axes[r_i, 0]
                ax0.imshow(rgb)
                _draw_center_box(ax0, img_size, center_frac)
                ax0.set_title("Original Face\n(58% box)" if r_i == 0 else f"{atk} ({lbl_str})", fontsize=9)
                ax0.set_ylabel(r_title, fontsize=9, fontweight="bold")
                ax0.set_xticks([])
                ax0.set_yticks([])

                for c_i, l_idx in enumerate(layers, start=1):
                    ax = axes[r_i, c_i]
                    hm = _normalize_abs_heatmap_for_overlay(res_dict["cam_maps"][int(l_idx)][idx])
                    bord = float(res_dict["cam_bord_pct"][int(l_idx)][idx])
                    ax.imshow(rgb)
                    ax.imshow(hm, cmap="inferno", alpha=0.52, vmin=0.0, vmax=1.0)
                    _draw_center_box(ax, img_size, center_frac)
                    ax.set_title(f"Layer L{l_idx}\nCAM_bord={bord:.1f}%", fontsize=9)
                    ax.set_xticks([])
                    ax.set_yticks([])

            fig.suptitle(
                f"Strategic Layer Feature Evolution (L{layers[0]} -> L{layers[-1]}) | {model_tag} | {atk} ({lbl_str})",
                fontsize=11,
                fontweight="bold",
            )
            fig.tight_layout(rect=[0, 0, 1, 0.94])
            suffix = "" if ex_i == 0 else f"_{ex_i}"
            out_png = out_dir / f"face_heatmap_layer_evolution_{model_tag}_{atk}{suffix}.png"
            fig.savefig(out_png, dpi=150)
            plt.close(fig)
            saved.append(out_png)

    # 2) Global mean spatial energy across all N balanced test faces (L6 -> L12 -> L18 -> L24)
    fig, axes = plt.subplots(2, n_layers, figsize=(3.1 * n_layers, 6.0))
    if n_layers == 1:
        axes = np.asarray(axes).reshape(2, 1)
    for r_i, (stage_label, res_dict) in enumerate(
        [
            (f"Frozen {backbone} (Before)", frozen_res),
            (f"GenD LN-Tuned (After)", tuned_res),
        ]
    ):
        for c_i, l_idx in enumerate(layers):
            ax = axes[r_i, c_i]
            mean_abs = np.mean(np.abs(res_dict["cam_maps"][int(l_idx)]), axis=0)
            mean_norm = _normalize_abs_heatmap_for_overlay(mean_abs)
            mean_bord = float(np.mean(res_dict["cam_bord_pct"][int(l_idx)]))
            ax.imshow(mean_norm, cmap="inferno", vmin=0.0, vmax=1.0)
            _draw_center_box(ax, img_size, center_frac)
            ax.set_title(f"L{l_idx} | Mean CAM_bord={mean_bord:.1f}%", fontsize=9)
            if c_i == 0:
                ax.set_ylabel(stage_label, fontsize=9, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        f"Global Mean Spatial Patch-CAM Energy Across {len(sample_df)} Balanced Faces ({model_tag})",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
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
    """Plot quantitative ``CAM_bord_%`` vs strategic layer depth against Phase 2 55-81% band."""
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

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    x_pos = np.arange(len(layers))
    x_labels = [f"L{l}" for l in layers]

    for ax, metric_col, title in [
        (axes[0], "cam_bord_pct_mean", "Discriminative Patch-CAM Border Energy (CAM_bord_%)"),
        (axes[1], "attn_bord_pct_mean", "[CLS]-to-Patch Cosine Border Energy (Attn_bord_%)"),
    ]:
        ax.axhspan(
            phase2_range[0],
            phase2_range[1],
            color="#d62728",
            alpha=0.14,
            label=f"Phase 2 Baseline Border Focus ({phase2_range[0]:.0f}–{phase2_range[1]:.0f}%)",
        )
        for (tag, stage), grp in all_df.groupby(["model_tag", "stage"], sort=False):
            y_vals = []
            for l_idx in layers:
                sub = grp[grp["layer"] == int(l_idx)]
                y_vals.append(float(sub[metric_col].iloc[0]) if not sub.empty else float("nan"))
            is_frozen = str(stage) == "frozen_before"
            ax.plot(
                x_pos,
                y_vals,
                marker="o" if not is_frozen else "s",
                linestyle="--" if is_frozen else "-",
                linewidth=2.2 if not is_frozen else 1.7,
                alpha=0.85 if is_frozen else 1.0,
                label=f"{tag} ({'Frozen Before' if is_frozen else 'GenD After'})",
            )
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Strategic ViT-L/14 Transformer Layer Depth")
        ax.set_ylabel("Peripheral Border Energy (%) — Lower = More Face Focus")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels)
        ax.set_ylim(0.0, 100.0)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8)

    fig.tight_layout()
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
    phase2_range: tuple[float, float] = PHASE2_BASELINE_RANGE,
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
        if not _is_numpy_dummy_model(tuned_model):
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
            batch_size=batch_size,
            precision=precision,
        )

        # Record per-image rows & aggregated per-layer rows
        for stage_name, res_dict in [("frozen_before", frozen_res), ("gend_after", tuned_res)]:
            for l_idx in clean_layers:
                c_arr = res_dict["cam_bord_pct"][l_idx]
                a_arr = res_dict["attn_bord_pct"][l_idx]

                # Overall ALL-faces aggregate
                evo_rows.append(
                    {
                        "model_tag": model_tag,
                        "stage": stage_name,
                        "backbone": backbone,
                        "ablation": ablation,
                        "protocol": protocol,
                        "fold_name": fold_name,
                        "layer": int(l_idx),
                        "attack": "ALL",
                        "n_images": int(len(sample_df)),
                        "cam_bord_pct_mean": float(np.mean(c_arr)),
                        "cam_bord_pct_std": float(np.std(c_arr, ddof=0)),
                        "attn_bord_pct_mean": float(np.mean(a_arr)),
                        "attn_bord_pct_std": float(np.std(a_arr, ddof=0)),
                    }
                )

                # Per-attack aggregates
                for atk in sorted(sample_df["attack"].astype(str).unique().tolist()):
                    m = (sample_df["attack"].astype(str) == atk).to_numpy()
                    evo_rows.append(
                        {
                            "model_tag": model_tag,
                            "stage": stage_name,
                            "backbone": backbone,
                            "ablation": ablation,
                            "protocol": protocol,
                            "fold_name": fold_name,
                            "layer": int(l_idx),
                            "attack": atk,
                            "n_images": int(m.sum()),
                            "cam_bord_pct_mean": float(np.mean(c_arr[m])),
                            "cam_bord_pct_std": float(np.std(c_arr[m], ddof=0)),
                            "attn_bord_pct_mean": float(np.mean(a_arr[m])),
                            "attn_bord_pct_std": float(np.std(a_arr[m], ddof=0)),
                        }
                    )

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
                            "layer": int(l_idx),
                            "path": str(row_s["path"]),
                            "attack": str(row_s["attack"]),
                            "label": int(row_s["label"]),
                            "p_fake": float(res_dict["fake_probs"][i]),
                            "cam_bord_pct": float(c_arr[i]),
                            "attn_bord_pct": float(a_arr[i]),
                        }
                    )

        first_l, last_l = clean_layers[0], clean_layers[-1]
        froz_first = float(np.mean(frozen_res["cam_bord_pct"][first_l]))
        froz_last = float(np.mean(frozen_res["cam_bord_pct"][last_l]))
        gend_first = float(np.mean(tuned_res["cam_bord_pct"][first_l]))
        gend_last = float(np.mean(tuned_res["cam_bord_pct"][last_l]))
        froz_attn_last = float(np.mean(frozen_res["attn_bord_pct"][last_l]))
        gend_attn_last = float(np.mean(tuned_res["attn_bord_pct"][last_l]))
        phase2_mid = 0.5 * (float(phase2_range[0]) + float(phase2_range[1]))

        summary_rows.append(
            {
                "model_tag": model_tag,
                "checkpoint": ckpt_p.as_posix(),
                "backbone": backbone,
                "ablation": ablation,
                "protocol": protocol,
                "fold_name": fold_name,
                "n_images": int(len(sample_df)),
                "center_frac": float(center_frac),
                f"frozen_L{first_l}_cam_bord_pct": round(froz_first, 2),
                f"frozen_L{last_l}_cam_bord_pct": round(froz_last, 2),
                f"gend_L{first_l}_cam_bord_pct": round(gend_first, 2),
                f"gend_L{last_l}_cam_bord_pct": round(gend_last, 2),
                "final_cam_bord_pct_mean": round(gend_last, 2),
                "delta_gend_vs_frozen_final_pct": round(gend_last - froz_last, 2),
                "delta_depth_gend_Llast_minus_Lfirst_pct": round(gend_last - gend_first, 2),
                "delta_vs_phase2_low55_pct": round(gend_last - float(phase2_range[0]), 2),
                "delta_vs_phase2_mid68_pct": round(gend_last - phase2_mid, 2),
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
                    sample_df=sample_df,
                    frozen_res=frozen_res,
                    tuned_res=tuned_res,
                    layers=clean_layers,
                    center_frac=center_frac,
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
        "phase2_baseline_border_pct_range": [float(phase2_range[0]), float(phase2_range[1])],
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
        description="Step 4.2: Strategic Multi-Layer (L6->L24) Face-Overlay Patch-CAM & CAM_bord_% Diagnostics."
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
    parser.add_argument("--center-frac", type=float, default=None, help="Central facial box fraction (default: 0.58).")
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
    layers = _parse_layers(args.layers if args.layers is not None else pc_cfg.get("strategic_layers", DEFAULT_STRATEGIC_LAYERS))
    n_images = int(args.n_images if args.n_images is not None else pc_cfg.get("n_images", 24))
    if args.dry_run:
        n_images = min(n_images, 12)
    center_frac = float(args.center_frac if args.center_frac is not None else pc_cfg.get("center_frac", 0.58))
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
        phase2_range=phase2_range,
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
        print(f"  - Saved PNG figures   : {len(res['plots'])} plot(s)")


if __name__ == "__main__":
    main()
