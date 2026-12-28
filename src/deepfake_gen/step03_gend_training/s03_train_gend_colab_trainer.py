"""Step 3.3 — GenD LayerNorm-Only PEFT Trainer (Local CPU Dry-Run & Colab Pro GPU).

================================================================================
PURPOSE IN THE CROSS-GENERATOR PIPELINE (STEP 3)
================================================================================
Trains GenD (Yermakov et al., 2025) on frozen foundation ViT-L/14 backbones
(CLIP ViT-L/14 or DINOv2 ViT-L/14) by unfreezing ONLY the LayerNorm affine
parameters (~0.03% of total weights) plus the 2-class linear head on the
L2-normalized pre-projection CLS token, optimized with the hyperspherical
alignment + uniformity loss:

    L = CE + alpha_align * L_align + beta_uniform * L_uniform

Key Engineering Features:
  1. **Zero-Leakage Cross-Generator Folds:** Uses Step 1's ``get_protocol_folds``
     and ``apply_protocol_fold`` to isolate ``train`` generators from strictly
     unseen ``val`` generators (for early stopping & ``thr_val`` calibration)
     and strictly unseen ``test`` generators (untouched during training).
  2. **Exact GenD Cyclic Cosine LR Schedule (``CosineCyclicLRScheduler``):**
     2 cycles x (1-epoch linear warmup ``1e-5 -> 3e-4`` + 9-epoch cosine decay
     ``3e-4 -> 1e-5``) = 20 total epochs, with Adam (``betas=(0.9, 0.999)``,
     ``weight_decay=0.0``).
  3. **Colab Pro GPU Auto-Precision (``resolve_training_precision``):**
     - L4 24 GB / A100 40 GB (bf16 supported): native ``bfloat16``, micro-batch
       128, ``grad_accum_steps=1``, no GradScaler, no gradient checkpointing.
     - T4 16 GB (no bf16): ``float16`` + ``GradScaler`` + gradient checkpointing,
       micro-batch 64 x 2 accumulation = effective batch size 128.
     - Local Linux CPU: ``float32``, micro-batch <= 32, works seamlessly with
       ``--backbone dummy_cpu --dry-run --device cpu --max-steps 2`` even when
       PyTorch is NOT installed!
  4. **Lightweight Resumable Checkpoints (< 1 MB):**
     Saves ONLY trainable LN + head weights + optimizer/scheduler state + fold
     metadata into ``last.pt`` every epoch and ``best_crossgen.pt`` whenever
     held-out unseen ``val_AUROC`` improves. Always supports ``--resume``.

================================================================================
WHERE TO RUN (LOCAL CPU vs. GOOGLE COLAB PRO)
================================================================================
- **LOCAL LINUX CPU:** Use ``--backbone dummy_cpu --dry-run --device cpu --max-steps 2``
  for instant end-to-end smoke checks and ``--resume`` tests (zero GPU, zero downloads).
- **GOOGLE COLAB PRO (L4 / A100 GPU):** Train ``clip_vit_l14`` or ``dinov2_vit_l14``
  for 20 epochs on the ``dev`` (12,000-image) manifest unpacked onto local ``/content/``
  SSD, writing lightweight ``<1 MB`` checkpoints directly to Google Drive with ``--resume``.

================================================================================
HOW TO EXECUTE IN YOUR UBUNTU TERMINAL (SIMPLE COMMANDS)
================================================================================
Run ``source .venv/bin/activate`` once in your terminal, then:

1. Local CPU dry-run smoke test (instant, zero GPU / zero downloads):
     python3 src/deepfake_gen/step03_gend_training/s03_train_gend_colab_trainer.py --manifest runs/step01_data_preparation/manifests/hqreenact_fast_debug_zero_leakage_manifest.csv --backbone dummy_cpu --protocol cross_family --fold warping_to_latent --output-dir runs/step03_gend_training/dummy_cpu/full_gend/cross_family/warping_to_latent --dry-run --device cpu --max-steps 2

2. Colab Pro GPU training (Full GenD Setup 4 on CLIP ViT-L/14, warping -> latent):
     python3 src/deepfake_gen/step03_gend_training/s03_train_gend_colab_trainer.py --config configs/exp_gend_clip.yaml --manifest /content/manifest_colab.csv --root-dir /content --backbone clip_vit_l14 --ablation full_gend --protocol cross_family --fold warping_to_latent --face-crop --resume

3. Colab Pro GPU ablation (Setup 3: LN + CE only without L2/UA losses):
     python3 src/deepfake_gen/step03_gend_training/s03_train_gend_colab_trainer.py --config configs/exp_gend_clip.yaml --manifest /content/manifest_colab.csv --root-dir /content --backbone clip_vit_l14 --ablation ln_ce_only --protocol cross_family --fold warping_to_latent --face-crop --resume

================================================================================
CLI OPTIONS
================================================================================
  --config PATH          Experiment YAML config (default: auto by backbone)
  --manifest PATH        Step 1 zero-leakage manifest CSV (required)
  --root-dir PATH        Optional root directory for relative manifest paths
  --backbone NAME        clip_vit_l14 | dinov2_vit_l14 | dummy_cpu (default: clip_vit_l14)
  --ablation MODE        full_gend | ln_ce_only | linear_probe | fft_neg_control (default: full_gend)
  --protocol NAME        cross_family | nested_loao | one_to_five (default: cross_family)
  --fold NAME            Specific fold name within --protocol (default: first fold)
  --output-dir PATH      Fold checkpoint/log directory (default: auto under step03_runs_root)
  --epochs INT           Override total training epochs (default: 20, or 1 under --dry-run)
  --batch-size INT       Override effective batch size (default: 128)
  --lr-min FLOAT         Minimum cyclic LR (default: 1e-5)
  --lr-max FLOAT         Peak cyclic LR (default: 3e-4)
  --alpha-align FLOAT      Weight for L_align (default: 0.1; forced 0.0 for ln_ce_only/linear_probe)
  --beta-uniform FLOAT     Weight for L_uniform (default: 0.5; forced 0.0 for ln_ce_only/linear_probe)
  --logit-scale-init FLT   Optional learnable cosine logit scale (e.g. 10.0; default: None = exact 1.0)
  --face-crop              Apply aligned 1.3x face crop -> 224x224 before augmentations/eval
  --paired               Use Step 1 PairedBatchSampler (GenD Sec. 4.4 paired training)
  --device NAME          auto | cpu | cuda (default: auto)
  --dtype NAME           auto | bfloat16 | float16 | float32 (default: auto)
  --resume               Resume cleanly from <output-dir>/last.pt if present
  --dry-run              Run fast smoke pass (--max-steps batches, 1 epoch unless --epochs set)
  --max-steps INT        Max training steps per epoch under --dry-run (default: 2)
  --seed INT             Deterministic random seed (default: 42)
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
import pandas as pd
from PIL import Image

from deepfake_gen.step01_data_preparation.s01_build_zero_leakage_manifest_and_protocols import (
    ProtocolFold,
    apply_protocol_fold,
    get_protocol_folds,
    load_manifest,
)
from deepfake_gen.step01_data_preparation.s02_augmentations_and_degradation_suite import (
    Compose,
    Resize,
    build_train_augmentations,
    get_eval_degradation,
)
from deepfake_gen.step01_data_preparation.s03_face_crop_and_pack_colab_tar_shards import (
    crop_face_image,
)
from deepfake_gen.step01_data_preparation.s04_pytorch_dataset_and_paired_batch_sampler import (
    HQReenactDataset,
    PairedBatchSampler,
    build_dataloader,
)
from deepfake_gen.step02_ojha_baselines.s01_vision_backbone_loader import (
    BACKBONE_SPECS,
    get_backbone_spec,
)
from deepfake_gen.step03_gend_training.s01_gend_hyperspherical_losses import (
    GenDLoss,
    apply_hyperspherical_slerp_torch,
)
from deepfake_gen.step03_gend_training.s02_gend_layernorm_classifier import (
    ABLATION_MODES,
    DummyCPUGenDModel,
    build_gend_model,
    load_lightweight_checkpoint,
    save_lightweight_checkpoint,
)
from deepfake_gen.utils.io import load_yaml_config, resolve_repo_root, seed_everything
from deepfake_gen.utils.metrics import calibrate_eer_threshold, compute_detection_metrics

try:
    import torch  # type: ignore[import-not-found]

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    torch = None  # type: ignore[assignment]


# ==============================================================================
# 1. GenD Cyclic Cosine LR Scheduler (2 Cycles x [1 Warmup + 9 Cosine Decay])
# ==============================================================================


class CosineCyclicLRScheduler:
    """Cyclic linear-warmup + cosine-annealing LR schedule used in GenD.

    Within each cycle ``[0, cycle_len)`` where ``cycle_len = warmup_epochs + decay_epochs``:
      - ``t in [0, warmup_epochs]``: linear ramp ``lr_min -> lr_max``.
      - ``t in [warmup_epochs, cycle_len]``: cosine decay ``lr_max -> lr_min``.

    Exact boundary checks for defaults (``1e-5``, ``3e-4``, ``1``, ``9``, ``cycles=2``):
      - ``t = 0.0  -> 1e-5`` (``lr_min``)
      - ``t = 1.0  -> 3e-4`` (``lr_max``)
      - ``t = 5.5  -> 1.55e-4`` (exact midpoint)
      - ``t = 10.0 -> 1e-5`` (``lr_min``)
      - ``t = 11.0 -> 3e-4`` (``lr_max``, cycle 2 peak)
      - ``t = 20.0 -> 1e-5`` (``lr_min``)
    """

    def __init__(
        self,
        lr_min: float = 1e-5,
        lr_max: float = 3e-4,
        warmup_epochs: int = 1,
        decay_epochs: int = 9,
        cycles: int = 2,
    ) -> None:
        if lr_min <= 0.0 or lr_max < lr_min:
            raise ValueError(
                f"Expected 0 < lr_min <= lr_max, got lr_min={lr_min}, lr_max={lr_max}."
            )
        if warmup_epochs < 0 or decay_epochs < 0 or (warmup_epochs + decay_epochs) <= 0:
            raise ValueError(
                f"warmup_epochs ({warmup_epochs}) + decay_epochs ({decay_epochs}) must be > 0."
            )
        if cycles < 1:
            raise ValueError(f"cycles must be >= 1, got {cycles}.")

        self.lr_min = float(lr_min)
        self.lr_max = float(lr_max)
        self.warmup_epochs = int(warmup_epochs)
        self.decay_epochs = int(decay_epochs)
        self.cycles = int(cycles)

    @property
    def cycle_length(self) -> int:
        return self.warmup_epochs + self.decay_epochs

    @property
    def total_epochs(self) -> int:
        return self.cycle_length * self.cycles

    def lr_at_epoch(self, epoch_progress: float) -> float:
        """Return exact learning rate at continuous epoch progress ``epoch_progress``."""
        ep = float(epoch_progress)
        if ep <= 0.0:
            return self.lr_min if self.warmup_epochs > 0 else self.lr_max
        if ep >= float(self.total_epochs):
            return self.lr_min

        t = ep % float(self.cycle_length)
        if self.warmup_epochs > 0 and t <= float(self.warmup_epochs):
            frac = t / float(self.warmup_epochs)
            return self.lr_min + (self.lr_max - self.lr_min) * frac

        if self.decay_epochs <= 0:
            return self.lr_max

        decay_progress = (t - float(self.warmup_epochs)) / float(self.decay_epochs)
        decay_progress = min(1.0, max(0.0, decay_progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * decay_progress))
        return self.lr_min + (self.lr_max - self.lr_min) * cosine

    def state_dict(self) -> dict[str, Any]:
        return {
            "lr_min": self.lr_min,
            "lr_max": self.lr_max,
            "warmup_epochs": self.warmup_epochs,
            "decay_epochs": self.decay_epochs,
            "cycles": self.cycles,
        }

    def as_torch_scheduler(self, optimizer: Any, steps_per_epoch: int = 1) -> Any:
        """Wrap schedule as a PyTorch ``LambdaLR`` stepping once per optimizer update."""
        if not HAS_TORCH:
            raise ImportError("as_torch_scheduler requires PyTorch to be installed.")
        spe = max(1, int(steps_per_epoch))
        base_lr = float(
            optimizer.param_groups[0].get("initial_lr", optimizer.param_groups[0]["lr"])
        )
        if base_lr <= 0.0:
            base_lr = self.lr_max

        def _lr_lambda(step: int) -> float:
            return self.lr_at_epoch(float(step) / float(spe)) / base_lr

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


# ==============================================================================
# 2. Automatic Hardware Precision & Batching Resolution
# ==============================================================================


def resolve_training_precision(
    device: str = "auto",
    requested_dtype: str = "auto",
    effective_batch_size: int = 128,
    t4_micro_batch_size: int = 64,
) -> dict[str, Any]:
    """Resolve precision, micro-batch size, gradient accumulation, and GradScaler policy.

    - CUDA with bf16 (L4 / A100): ``bfloat16``, native batch size, ``grad_accum=1``, no scaler.
    - CUDA without bf16 (T4): ``float16``, micro-batch ``<= t4_micro_batch_size``, grad accum,
      ``use_grad_scaler=True``, ``gradient_checkpointing=True``.
    - CPU: ``float32``, micro-batch ``min(32, effective_batch_size)``, ``grad_accum=1``.
    """
    eff_bs = max(1, int(effective_batch_size))
    t4_bs = max(1, int(t4_micro_batch_size))
    req_dev = str(device).strip().lower()
    req_dt = str(requested_dtype).strip().lower()

    if req_dt not in ("auto", "bfloat16", "float16", "float32"):
        raise ValueError(
            f"Unsupported dtype '{requested_dtype}'. Expected auto, bfloat16, float16, or float32."
        )

    cuda_avail = bool(HAS_TORCH and torch.cuda.is_available())
    if req_dev == "auto":
        resolved_device = "cuda" if cuda_avail else "cpu"
    elif req_dev.startswith("cuda"):
        if not cuda_avail:
            raise RuntimeError(
                "CUDA device was explicitly requested, but PyTorch CUDA is not available. "
                "Use '--device cpu' for local CPU runs or run on Google Colab Pro GPU."
            )
        resolved_device = req_dev
    elif req_dev == "cpu":
        resolved_device = "cpu"
    else:
        raise ValueError(f"Unsupported device '{device}'. Expected auto, cpu, or cuda.")

    if resolved_device == "cpu":
        micro_bs = min(32, eff_bs)
        return {
            "device": "cpu",
            "gpu_name": None,
            "dtype": "float32",
            "effective_batch_size": eff_bs,
            "micro_batch_size": micro_bs,
            "grad_accum_steps": 1,
            "use_grad_scaler": False,
            "gradient_checkpointing": False,
            "amp_enabled": False,
        }

    bf16_ok = bool(HAS_TORCH and torch.cuda.is_bf16_supported())
    gpu_name = str(torch.cuda.get_device_name(0)) if cuda_avail else None

    if req_dt == "auto":
        chosen_dtype = "bfloat16" if bf16_ok else "float16"
    else:
        chosen_dtype = req_dt

    if chosen_dtype == "bfloat16":
        return {
            "device": resolved_device,
            "gpu_name": gpu_name,
            "dtype": "bfloat16",
            "effective_batch_size": eff_bs,
            "micro_batch_size": eff_bs,
            "grad_accum_steps": 1,
            "use_grad_scaler": False,
            "gradient_checkpointing": False,
            "amp_enabled": True,
        }

    if chosen_dtype == "float16":
        micro_bs = min(t4_bs, eff_bs)
        grad_accum = max(1, eff_bs // max(1, micro_bs))
        return {
            "device": resolved_device,
            "gpu_name": gpu_name,
            "dtype": "float16",
            "effective_batch_size": eff_bs,
            "micro_batch_size": micro_bs,
            "grad_accum_steps": grad_accum,
            "use_grad_scaler": True,
            "gradient_checkpointing": True,
            "amp_enabled": True,
        }

    # Explicit float32 on CUDA
    micro_bs = min(t4_bs, eff_bs)
    grad_accum = max(1, eff_bs // max(1, micro_bs))
    return {
        "device": resolved_device,
        "gpu_name": gpu_name,
        "dtype": "float32",
        "effective_batch_size": eff_bs,
        "micro_batch_size": micro_bs,
        "grad_accum_steps": grad_accum,
        "use_grad_scaler": False,
        "gradient_checkpointing": False,
        "amp_enabled": False,
    }


# ==============================================================================
# 3. Picklable Face-Crop + GenD Augmentation / Evaluation Transforms
# ==============================================================================


class AlignedFaceCropTransform:
    """Picklable PIL transform applying Step 1.3 aligned face crop (1.3x -> 224x224)."""

    def __init__(self, target_size: int = 224, margin: float = 1.3) -> None:
        self.target_size = int(target_size)
        self.margin = float(margin)

    def __call__(self, img: Image.Image) -> Image.Image:
        return crop_face_image(
            img,
            target_size=self.target_size,
            margin=self.margin,
            detector="ffhq_aligned",
        )

    def __repr__(self) -> str:
        return f"AlignedFaceCropTransform(target_size={self.target_size}, margin={self.margin})"


def build_gend_train_transform(
    image_size: int = 224,
    face_crop: bool = False,
    crop_margin: float = 1.3,
    aug_cfg: dict[str, Any] | None = None,
    seed: int | None = None,
) -> Callable[[Image.Image], Image.Image]:
    """Build Step 3 training transform: optional 1.3x face crop + Step 1 GenD augmentations."""
    cfg = aug_cfg or {}
    jpeg_q = cfg.get("jpeg_quality", (40, 100))
    train_augs = build_train_augmentations(
        image_size=int(image_size),
        hflip_p=float(cfg.get("hflip_p", 0.5)),
        affine_p=float(cfg.get("affine_p", 0.5)),
        blur_p=float(cfg.get("blur_p", 0.5)),
        color_jitter_p=float(cfg.get("color_jitter_p", 0.5)),
        jpeg_p=float(cfg.get("jpeg_p", 0.5)),
        jpeg_quality=(int(jpeg_q[0]), int(jpeg_q[1])),
        seed=seed,
    )
    if face_crop:
        return Compose(
            [
                AlignedFaceCropTransform(target_size=int(image_size), margin=float(crop_margin)),
                train_augs,
            ]
        )
    return train_augs


def build_gend_eval_transform(
    image_size: int = 224,
    face_crop: bool = False,
    crop_margin: float = 1.3,
    degradation: str = "clean",
) -> Callable[[Image.Image], Image.Image]:
    """Build Step 3 val/test transform: optional 1.3x face crop + Sec. 4.6 degradation."""
    deg_tfm = (
        Resize(size=int(image_size))
        if degradation == "clean"
        else get_eval_degradation(degradation, image_size=int(image_size))
    )
    if face_crop:
        return Compose(
            [
                AlignedFaceCropTransform(target_size=int(image_size), margin=float(crop_margin)),
                deg_tfm,
            ]
        )
    return deg_tfm


# ==============================================================================
# 4. Shared Helpers (Config, Fold Resolution, Score Extraction, Balanced Cap)
# ==============================================================================


def default_config_for_backbone(backbone: str) -> str:
    """Return canonical Step 3 YAML config path for a given backbone."""
    return (
        "configs/exp_gend_dino.yaml"
        if str(backbone).strip().lower() == "dinov2_vit_l14"
        else "configs/exp_gend_clip.yaml"
    )


def _load_step03_config(config_path: str | Path | None, backbone: str) -> dict[str, Any]:
    candidate = Path(config_path) if config_path is not None else Path(default_config_for_backbone(backbone))
    if not candidate.is_absolute():
        repo_cand = resolve_repo_root() / candidate
        if repo_cand.is_file():
            candidate = repo_cand
    if candidate.is_file():
        return load_yaml_config(candidate)
    if config_path is not None:
        raise FileNotFoundError(f"Step 3 config file not found: {config_path}")
    return {}


def resolve_protocol_fold(
    protocol: Literal["cross_family", "nested_loao", "one_to_five", "multi_family_hq"],
    fold_name: str | None = None,
    datasets_config: str | Path = "configs/datasets.yaml",
) -> ProtocolFold:
    """Resolve a ``ProtocolFold`` by name (or default to the first fold of ``protocol``)."""
    folds = get_protocol_folds(protocol, config_path=datasets_config)
    if not fold_name:
        return folds[0]
    target = str(fold_name).strip()
    for f in folds:
        if f.fold_name == target:
            return f
    # Convenience match for bare attack names (e.g. 'HyperReenact' -> 'test_HyperReenact' / 'train_HyperReenact')
    for f in folds:
        if f.fold_name in (f"test_{target}", f"train_{target}"):
            return f
    valid = [f.fold_name for f in folds]
    raise ValueError(
        f"Unknown fold '{fold_name}' for protocol '{protocol}'. Valid folds: {valid}"
    )


def logits_to_fake_scores(logits: np.ndarray) -> np.ndarray:
    """Convert raw 2-class logits ``(B, 2)`` into continuous higher-is-fake log-odds scores."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        return (arr[:, 1] - arr[:, 0]).astype(np.float64)
    return arr.ravel().astype(np.float64)


def select_stratified_indices(
    labels: np.ndarray,
    max_samples: int,
    seed: int = 42,
) -> np.ndarray:
    """Select up to ``max_samples`` indices while preserving both classes ``{0, 1}``."""
    n = len(labels)
    if max_samples <= 0 or n <= max_samples:
        return np.arange(n, dtype=np.int64)

    rng = np.random.default_rng(seed)
    real_idx = np.where(labels == 0)[0]
    fake_idx = np.where(labels == 1)[0]
    if len(real_idx) == 0 or len(fake_idx) == 0:
        return np.sort(rng.choice(n, size=max_samples, replace=False)).astype(np.int64)

    n_half = max(1, max_samples // 2)
    n_real = min(len(real_idx), n_half)
    n_fake = min(len(fake_idx), max_samples - n_real)
    if n_real + n_fake < max_samples:
        rem = max_samples - (n_real + n_fake)
        if len(real_idx) > n_real:
            n_real = min(len(real_idx), n_real + rem)
        elif len(fake_idx) > n_fake:
            n_fake = min(len(fake_idx), n_fake + rem)

    pick_real = rng.choice(real_idx, size=n_real, replace=False)
    pick_fake = rng.choice(fake_idx, size=n_fake, replace=False)
    return np.sort(np.concatenate([pick_real, pick_fake])).astype(np.int64)


def _extract_state_dict_from_ckpt(ckpt: dict[str, Any]) -> dict[str, Any]:
    for key in ("trainable_state_dict", "model_state_dict", "state_dict"):
        if key in ckpt and isinstance(ckpt[key], dict):
            return ckpt[key]
    raise KeyError(
        f"Checkpoint is missing trainable state dict key (found keys: {sorted(ckpt.keys())})."
    )


def _is_numpy_dummy_model(model: Any) -> bool:
    return isinstance(model, DummyCPUGenDModel) or (not HAS_TORCH)


def _evaluate_model_on_dataset(
    model: Any,
    dataset: HQReenactDataset,
    batch_size: int,
    precision: dict[str, Any],
    num_workers: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Run deterministic forward inference returning ``(y_true, scores)``."""
    is_dummy = _is_numpy_dummy_model(model)

    if is_dummy:
        n = len(dataset)
        all_labels: list[np.ndarray] = []
        all_scores: list[np.ndarray] = []
        for start in range(0, n, max(1, batch_size)):
            end = min(n, start + max(1, batch_size))
            items = [dataset[i] for i in range(start, end)]
            x_np = np.stack([it["image"] for it in items], axis=0).astype(np.float32)
            y_np = np.asarray([int(it["label"]) for it in items], dtype=np.int64)
            logits, _ = model.forward(x_np)
            all_labels.append(y_np)
            all_scores.append(logits_to_fake_scores(logits))
        return np.concatenate(all_labels, axis=0), np.concatenate(all_scores, axis=0)

    # PyTorch model path
    model.eval()
    dev = precision["device"]
    amp_enabled = bool(precision["amp_enabled"] and dev.startswith("cuda"))
    amp_dtype = torch.bfloat16 if precision["dtype"] == "bfloat16" else torch.float16
    loader = build_dataloader(
        dataset,
        batch_size=max(1, batch_size),
        shuffle=False,
        paired=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=dev.startswith("cuda"),
    )

    all_labels_t: list[np.ndarray] = []
    all_scores_t: list[np.ndarray] = []
    autocast_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=True)
        if amp_enabled
        else contextlib.nullcontext()
    )
    with torch.no_grad():
        for batch in loader:
            imgs = batch["image"].to(device=dev, non_blocking=dev.startswith("cuda"))
            lbls = batch["label"].cpu().numpy().astype(np.int64)
            with autocast_ctx:
                logits, _ = model(imgs)
            logits_np = logits.detach().float().cpu().numpy()
            all_labels_t.append(lbls)
            all_scores_t.append(logits_to_fake_scores(logits_np))

    return np.concatenate(all_labels_t, axis=0), np.concatenate(all_scores_t, axis=0)


# ==============================================================================
# 5. Main Fold Trainer (Local CPU Dummy & Colab Pro PyTorch GPU)
# ==============================================================================


def train_gend_fold(
    manifest_path: str | Path,
    output_dir: str | Path,
    backbone: str = "clip_vit_l14",
    ablation: str = "full_gend",
    protocol: Literal["cross_family", "nested_loao", "one_to_five", "multi_family_hq"] = "cross_family",
    fold_name: str | None = None,
    config_path: str | Path | None = None,
    root_dir: str | Path | None = None,
    datasets_config: str | Path = "configs/datasets.yaml",
    epochs: int | None = None,
    batch_size: int | None = None,
    lr_min: float | None = None,
    lr_max: float | None = None,
    warmup_epochs: int | None = None,
    decay_epochs: int | None = None,
    cycles: int | None = None,
    alpha_align: float | None = None,
    beta_uniform: float | None = None,
    uniform_t: float | None = None,
    logit_scale_init: float | None = None,
    face_crop: bool | None = None,
    crop_margin: float | None = None,
    use_augmentations: bool = True,
    use_slerp: bool = False,
    slerp_p: float = 0.5,
    paired: bool = False,
    real_policy: Literal["matched_attack", "all_split"] | None = None,
    device: str = "auto",
    dtype: str = "auto",
    num_workers: int | None = None,
    resume: bool = False,
    dry_run: bool = False,
    max_steps: int = 2,
    seed: int | None = None,
) -> dict[str, Any]:
    """Train one zero-leakage cross-generator GenD fold with lightweight resumable checkpoints."""
    if ablation not in ABLATION_MODES:
        raise ValueError(f"Unknown ablation '{ablation}'. Expected one of {ABLATION_MODES}.")

    cfg = _load_step03_config(config_path, backbone=backbone)
    model_cfg = cfg.get("model", {})
    loss_cfg = cfg.get("loss", {})
    train_cfg = cfg.get("training", {})
    eval_cfg = cfg.get("evaluation", {})

    effective_seed = int(seed if seed is not None else train_cfg.get("seed", 42))
    seed_everything(effective_seed)

    spec = get_backbone_spec(backbone)
    image_size = int(train_cfg.get("image_size", spec.image_size))
    effective_face_crop = bool(
        face_crop if face_crop is not None else train_cfg.get("face_crop", False)
    )
    effective_crop_margin = float(
        crop_margin if crop_margin is not None else train_cfg.get("crop_margin", 1.3)
    )
    effective_real_policy: Literal["matched_attack", "all_split"] = (
        real_policy or eval_cfg.get("real_policy", "matched_attack")
    )

    eff_lr_min = float(lr_min if lr_min is not None else train_cfg.get("lr_min", 1e-5))
    eff_lr_max = float(lr_max if lr_max is not None else train_cfg.get("lr_max", 3e-4))
    if eff_lr_min > eff_lr_max:
        eff_lr_min = eff_lr_max * 0.1
    eff_warmup = int(warmup_epochs if warmup_epochs is not None else train_cfg.get("warmup_epochs", 1))
    eff_decay = int(decay_epochs if decay_epochs is not None else train_cfg.get("decay_epochs", 9))
    eff_cycles = int(cycles if cycles is not None else train_cfg.get("cycles", 2))
    betas_raw = train_cfg.get("betas", [0.9, 0.999])
    betas = (float(betas_raw[0]), float(betas_raw[1]))
    weight_decay = float(train_cfg.get("weight_decay", 0.0))

    raw_alpha = float(alpha_align if alpha_align is not None else loss_cfg.get("alpha_align", 0.1))
    raw_beta = float(beta_uniform if beta_uniform is not None else loss_cfg.get("beta_uniform", 0.5))
    eff_uniform_t = float(uniform_t if uniform_t is not None else loss_cfg.get("uniform_t", 2.0))

    # Ablations without hyperspherical L2 normalization force alpha=beta=0.0 cleanly.
    if ablation in ("ln_ce_only", "linear_probe", "fft_neg_control"):
        eff_alpha = 0.0
        eff_beta = 0.0
    else:
        eff_alpha = raw_alpha
        eff_beta = raw_beta

    scheduler = CosineCyclicLRScheduler(
        lr_min=eff_lr_min,
        lr_max=eff_lr_max,
        warmup_epochs=eff_warmup,
        decay_epochs=eff_decay,
        cycles=eff_cycles,
    )
    if epochs is not None:
        target_epochs = int(epochs)
    elif dry_run:
        target_epochs = 1
    else:
        target_epochs = int(train_cfg.get("total_epochs", scheduler.total_epochs))
    if target_epochs < 1:
        raise ValueError(f"target_epochs must be >= 1, got {target_epochs}.")

    eff_batch_size = int(
        batch_size if batch_size is not None else train_cfg.get("effective_batch_size", 128)
    )
    t4_micro_bs = int(train_cfg.get("t4_micro_batch_size", 64))
    precision = resolve_training_precision(
        device=device,
        requested_dtype=dtype,
        effective_batch_size=eff_batch_size,
        t4_micro_batch_size=t4_micro_bs,
    )

    # Load zero-leakage manifest & slice strictly disjoint train / unseen val fold splits.
    df = load_manifest(manifest_path)
    fold = resolve_protocol_fold(protocol, fold_name=fold_name, datasets_config=datasets_config)
    splits = apply_protocol_fold(df, fold, real_policy=effective_real_policy)
    train_df = splits["train"]
    val_df = splits["val"]
    test_df = splits["test"]

    if train_df.empty or val_df.empty:
        raise ValueError(
            f"Empty train ({len(train_df)}) or val ({len(val_df)}) split for "
            f"{protocol}/{fold.fold_name}."
        )

    # Cap micro-batch cleanly for small datasets or --dry-run smoke tests.
    micro_bs = int(precision["micro_batch_size"])
    if dry_run:
        dry_cap = max(2, len(train_df) // max(1, int(max_steps)))
        if batch_size is None:
            micro_bs = min(micro_bs, dry_cap, 16)
        else:
            micro_bs = min(micro_bs, len(train_df))
    else:
        micro_bs = min(micro_bs, len(train_df))
    if paired and micro_bs % 2 != 0:
        micro_bs = max(2, micro_bs - 1)
    micro_bs = max(2 if paired else 1, micro_bs)
    grad_accum_steps = 1 if dry_run else int(precision["grad_accum_steps"])

    # In --dry-run mode, evaluate a deterministic class-balanced validation slice so smoke checks
    # run in ~1s even on 12k dev manifests while always containing both classes {0, 1}.
    val_eval_df = val_df
    if dry_run:
        max_val_samples = max(16, int(max_steps) * micro_bs)
        val_idx = select_stratified_indices(
            val_df["label"].to_numpy(dtype=np.int64),
            max_samples=max_val_samples,
            seed=effective_seed,
        )
        val_eval_df = val_df.iloc[val_idx].reset_index(drop=True)

    # Build GenD model (DummyCPUGenDModel for dummy_cpu; PyTorch GenDClassifier for ViT-L/14).
    num_classes = int(model_cfg.get("num_classes", 2))
    # Only L2-normalized full_gend inherits cosine logit_scale_init from exp_gend_*.yaml;
    # unnormalized ablations (ln_ce_only, linear_probe, fft_neg_control) stay at 1.0 unless explicit.
    if ablation in ("ln_ce_only", "linear_probe", "fft_neg_control"):
        eff_logit_scale_init = float(logit_scale_init) if logit_scale_init is not None else None
    else:
        raw_logit_scale = (
            logit_scale_init if logit_scale_init is not None else model_cfg.get("logit_scale_init", None)
        )
        eff_logit_scale_init = float(raw_logit_scale) if raw_logit_scale is not None else None
    model = build_gend_model(
        backbone_name=backbone,
        ablation=ablation,
        num_classes=num_classes,
        device=precision["device"],
        pretrained=True,
        seed=effective_seed,
        logit_scale_init=eff_logit_scale_init,
    )
    is_dummy = _is_numpy_dummy_model(model)
    if (not is_dummy) and (precision["gradient_checkpointing"] or ablation == "fft_neg_control"):
        model.set_gradient_checkpointing(True)
    param_summary = model.parameter_summary()

    # Build datasets with backbone normalization and optional aligned face cropping / augmentations.
    train_tfm = (
        build_gend_train_transform(
            image_size=image_size,
            face_crop=effective_face_crop,
            crop_margin=effective_crop_margin,
            aug_cfg=train_cfg.get("augmentations"),
            seed=effective_seed,
        )
        if use_augmentations
        else build_gend_eval_transform(
            image_size=image_size,
            face_crop=effective_face_crop,
            crop_margin=effective_crop_margin,
            degradation="clean",
        )
    )
    val_tfm = build_gend_eval_transform(
        image_size=image_size,
        face_crop=effective_face_crop,
        crop_margin=effective_crop_margin,
        degradation="clean",
    )
    out_fmt: Literal["numpy", "torch"] = "numpy" if is_dummy else "torch"
    train_ds = HQReenactDataset(
        manifest=train_df,
        root_dir=root_dir,
        transform=train_tfm,
        output_format=out_fmt,
        norm_mean=spec.mean,
        norm_std=spec.std,
    )
    val_ds = HQReenactDataset(
        manifest=val_eval_df,
        root_dir=root_dir,
        transform=val_tfm,
        output_format=out_fmt,
        norm_mean=spec.mean,
        norm_std=spec.std,
    )

    eff_num_workers = (
        0
        if (is_dummy or dry_run or precision["device"] == "cpu")
        else int(num_workers if num_workers is not None else train_cfg.get("num_workers", 2))
    )

    # Estimate optimizer steps per epoch for LR schedule alignment.
    if paired:
        _probe_sampler = PairedBatchSampler(
            train_df, batch_size=micro_bs, shuffle=True, drop_last=False, seed=effective_seed
        )
        raw_batches_per_epoch = len(_probe_sampler)
    else:
        raw_batches_per_epoch = max(1, math.ceil(len(train_df) / float(micro_bs)))
    if dry_run and max_steps > 0:
        raw_batches_per_epoch = min(raw_batches_per_epoch, int(max_steps))
    opt_steps_per_epoch = max(1, math.ceil(raw_batches_per_epoch / float(grad_accum_steps)))

    # Initialize PyTorch optimizer, scheduler, loss, and AMP GradScaler when using torch.
    optimizer = None
    torch_scheduler = None
    scaler = None
    criterion = None
    trainable_params: list[Any] = []
    if not is_dummy:
        criterion = GenDLoss(
            alpha_align=eff_alpha,
            beta_uniform=eff_beta,
            uniform_t=eff_uniform_t,
        )
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(
            trainable_params,
            lr=eff_lr_max,
            betas=betas,
            weight_decay=weight_decay,
        )
        torch_scheduler = scheduler.as_torch_scheduler(
            optimizer, steps_per_epoch=opt_steps_per_epoch
        )
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
            scaler = torch.amp.GradScaler("cuda", enabled=bool(precision["use_grad_scaler"]))
        else:
            scaler = torch.cuda.amp.GradScaler(enabled=bool(precision["use_grad_scaler"]))

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = out_dir / "last.pt"
    best_ckpt_path = out_dir / "best_crossgen.pt"
    history_csv_path = out_dir / "history.csv"
    summary_json_path = out_dir / "train_summary.json"

    # Resume state if --resume is set and a compatible last.pt exists.
    # If an older run saved a checkpoint with incompatible structure/hyperparams
    # (e.g. stale `log_logit_scale` in linear_probe/ln_ce_only/fft_neg_control),
    # cleanly purge the stale artifacts and restart from epoch 1 instead of crashing.
    start_epoch = 1
    resumed_from_epoch = 0
    global_step = 0
    best_val_auroc = -1.0
    best_epoch = 0
    best_thr_val: float | None = None
    best_val_metrics: dict[str, float] = {}
    history_rows: list[dict[str, Any]] = []

    def _ckpt_incompatibility_reason(meta: dict[str, Any]) -> str | None:
        if str(meta.get("backbone", backbone)) != str(backbone):
            return f"backbone {meta.get('backbone')!r} != {backbone!r}"
        if str(meta.get("ablation", ablation)) != str(ablation):
            return f"ablation {meta.get('ablation')!r} != {ablation!r}"
        if "face_crop" in meta and bool(meta["face_crop"]) != bool(effective_face_crop):
            return f"face_crop {meta['face_crop']} != {effective_face_crop}"
        if "use_augmentations" in meta and bool(meta["use_augmentations"]) != bool(use_augmentations):
            return f"use_augmentations {meta['use_augmentations']} != {use_augmentations}"
        expected_l2 = bool(getattr(model, "l2_normalize", ablation == "full_gend"))
        if "l2_normalize" in meta and bool(meta["l2_normalize"]) != expected_l2:
            return f"l2_normalize {meta['l2_normalize']} != {expected_l2}"
        if (meta.get("logit_scale_init") is None) != (eff_logit_scale_init is None):
            return f"logit_scale_init {meta.get('logit_scale_init')!r} != {eff_logit_scale_init!r}"
        if "alpha_align" in meta and abs(float(meta["alpha_align"]) - float(eff_alpha)) > 1e-9:
            return f"alpha_align {meta['alpha_align']} != {eff_alpha}"
        if "beta_uniform" in meta and abs(float(meta["beta_uniform"]) - float(eff_beta)) > 1e-9:
            return f"beta_uniform {meta['beta_uniform']} != {eff_beta}"
        if "paired" in meta and bool(meta["paired"]) != bool(paired):
            return f"paired {meta['paired']} != {paired}"
        if "use_slerp" in meta and bool(meta["use_slerp"]) != bool(use_slerp):
            return f"use_slerp {meta['use_slerp']} != {use_slerp}"
        return None

    def _purge_stale_fold_artifacts(reason: str) -> None:
        print(
            f"[Step 3.3 RESUME RESET] Incompatible/stale checkpoint in {out_dir} ({reason}) "
            "-> removing stale files and restarting cleanly from epoch 1.",
            flush=True,
        )
        for stale_p in (last_ckpt_path, best_ckpt_path, history_csv_path, summary_json_path):
            stale_p.unlink(missing_ok=True)

    if resume and last_ckpt_path.is_file():
        try:
            ckpt = load_lightweight_checkpoint(last_ckpt_path, map_location=precision["device"])
            meta = ckpt.get("metadata", {})
            incompat = _ckpt_incompatibility_reason(meta)
            if incompat is not None:
                raise ValueError(incompat)
            cand_epoch = int(meta.get("epoch", 0))
            if cand_epoch >= target_epochs and not best_ckpt_path.is_file():
                raise ValueError("completed last.pt exists but best_crossgen.pt is missing")
            model.load_trainable_state_dict(_extract_state_dict_from_ckpt(ckpt))
            if (not is_dummy) and optimizer is not None and ckpt.get("optimizer_state") is not None:
                optimizer.load_state_dict(ckpt["optimizer_state"])
            if (
                (not is_dummy)
                and torch_scheduler is not None
                and ckpt.get("scheduler_state") is not None
            ):
                torch_scheduler.load_state_dict(ckpt["scheduler_state"])

            resumed_from_epoch = cand_epoch
            start_epoch = resumed_from_epoch + 1
            global_step = int(meta.get("global_step", 0))
            best_val_auroc = float(meta.get("best_val_auroc", -1.0))
            best_epoch = int(meta.get("best_epoch", resumed_from_epoch))
            best_thr_val = (
                float(meta["best_thr_val"])
                if meta.get("best_thr_val") is not None
                else (float(meta["thr_val"]) if meta.get("thr_val") is not None else None)
            )
            if history_csv_path.is_file():
                try:
                    existing_hist = pd.read_csv(history_csv_path)
                    if not existing_hist.empty:
                        history_rows = existing_hist[existing_hist["epoch"] <= resumed_from_epoch].to_dict(
                            orient="records"
                        )
                except (OSError, pd.errors.EmptyDataError):
                    history_rows = []
            print(
                f"[Step 3.3 RESUME] Loaded {last_ckpt_path} (epoch={resumed_from_epoch}, "
                f"best_val_AUROC={best_val_auroc:.4f}) -> continuing at epoch {start_epoch}/{target_epochs}",
                flush=True,
            )
        except Exception as exc:
            _purge_stale_fold_artifacts(f"{type(exc).__name__}: {exc}")
            start_epoch = 1
            resumed_from_epoch = 0
            global_step = 0
            best_val_auroc = -1.0
            best_epoch = 0
            best_thr_val = None
            history_rows = []
            if not is_dummy:
                optimizer = torch.optim.Adam(
                    trainable_params,
                    lr=eff_lr_max,
                    betas=betas,
                    weight_decay=weight_decay,
                )
                torch_scheduler = scheduler.as_torch_scheduler(
                    optimizer, steps_per_epoch=opt_steps_per_epoch
                )
    elif resume and ablation == "fft_neg_control" and best_ckpt_path.is_file() and summary_json_path.is_file():
        try:
            prev_sum = json.loads(summary_json_path.read_text(encoding="utf-8"))
            ckpt = load_lightweight_checkpoint(best_ckpt_path, map_location=precision["device"])
            meta = ckpt.get("metadata", {})
            incompat = _ckpt_incompatibility_reason(meta)
            if incompat is not None:
                raise ValueError(incompat)
            if int(prev_sum.get("epochs_completed", 0)) >= target_epochs:
                model.load_trainable_state_dict(_extract_state_dict_from_ckpt(ckpt))
                resumed_from_epoch = int(prev_sum.get("epochs_completed", target_epochs))
                start_epoch = target_epochs + 1
                best_val_auroc = float(meta.get("best_val_auroc", prev_sum.get("best_val_auroc", -1.0)))
                best_epoch = int(meta.get("best_epoch", prev_sum.get("best_epoch", resumed_from_epoch)))
                best_thr_val = float(meta.get("best_thr_val", meta.get("thr_val", 0.0)))
                print(
                    f"[Step 3.3 RESUME] Completed FFT checkpoint found at {best_ckpt_path} "
                    f"(epochs={resumed_from_epoch}, best_val_AUROC={best_val_auroc:.4f}) -> skipping retrain.",
                    flush=True,
                )
        except Exception as exc:
            _purge_stale_fold_artifacts(f"{type(exc).__name__}: {exc}")

    # Training loop across epochs [start_epoch .. target_epochs].
    last_completed_epoch = resumed_from_epoch
    for epoch in range(start_epoch, target_epochs + 1):
        t0 = time.perf_counter()
        loss_totals = {"total": 0.0, "ce": 0.0, "align": 0.0, "uniform": 0.0}
        n_batches_done = 0
        last_lr = scheduler.lr_at_epoch(float(epoch - 1))

        if is_dummy:
            # Deterministic pure-NumPy batch iteration (supports both standard and paired modes).
            if paired:
                sampler = PairedBatchSampler(
                    train_df,
                    batch_size=micro_bs,
                    shuffle=True,
                    drop_last=False,
                    seed=effective_seed,
                )
                sampler.set_epoch(epoch)
                batch_index_iter = list(sampler)
            else:
                rng = np.random.default_rng(effective_seed + epoch * 101)
                perm = rng.permutation(len(train_ds))
                batch_index_iter = [
                    perm[s : s + micro_bs].tolist() for s in range(0, len(train_ds), micro_bs)
                ]

            if dry_run and max_steps > 0:
                batch_index_iter = batch_index_iter[: int(max_steps)]

            n_epoch_steps = max(1, len(batch_index_iter))
            for step_idx, b_idx in enumerate(batch_index_iter):
                items = [train_ds[int(i)] for i in b_idx]
                x_np = np.stack([it["image"] for it in items], axis=0).astype(np.float32)
                y_np = np.asarray([int(it["label"]) for it in items], dtype=np.int64)

                epoch_progress = float(epoch - 1) + (float(step_idx) / float(n_epoch_steps))
                step_lr = scheduler.lr_at_epoch(epoch_progress)
                last_lr = step_lr

                step_losses = model.train_step_numpy(
                    x_np,
                    y_np,
                    lr=step_lr,
                    alpha_align=eff_alpha,
                    beta_uniform=eff_beta,
                    uniform_t=eff_uniform_t,
                    use_slerp=bool(use_slerp and getattr(model, "l2_normalize", False)),
                    slerp_p=float(slerp_p),
                    rng=np.random.default_rng(effective_seed + epoch * 1009 + step_idx),
                )
                for k in loss_totals:
                    loss_totals[k] += float(step_losses.get(k, 0.0))
                n_batches_done += 1
                global_step += 1
        else:
            # Native PyTorch GPU/CPU mixed-precision training loop.
            model.train()
            dev = precision["device"]
            amp_enabled = bool(precision["amp_enabled"] and dev.startswith("cuda"))
            amp_dtype = torch.bfloat16 if precision["dtype"] == "bfloat16" else torch.float16
            train_loader = build_dataloader(
                train_ds,
                batch_size=micro_bs,
                shuffle=True,
                paired=paired,
                drop_last=False,
                num_workers=eff_num_workers,
                pin_memory=dev.startswith("cuda"),
                seed=effective_seed + epoch,
            )
            if paired and hasattr(train_loader, "batch_sampler") and hasattr(
                train_loader.batch_sampler, "set_epoch"
            ):
                train_loader.batch_sampler.set_epoch(epoch)

            assert optimizer is not None and torch_scheduler is not None
            assert criterion is not None and scaler is not None
            optimizer.zero_grad(set_to_none=True)

            total_batches_this_epoch = (
                min(len(train_loader), int(max_steps))
                if (dry_run and max_steps > 0)
                else len(train_loader)
            )
            autocast_ctx = (
                torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=True)
                if amp_enabled
                else contextlib.nullcontext()
            )

            for batch_idx, batch in enumerate(train_loader):
                if dry_run and max_steps > 0 and batch_idx >= int(max_steps):
                    break

                imgs = batch["image"].to(device=dev, non_blocking=dev.startswith("cuda"))
                lbls = batch["label"].to(device=dev, dtype=torch.long, non_blocking=dev.startswith("cuda"))

                with autocast_ctx:
                    logits, embeddings = model(imgs)
                if use_slerp and getattr(model, "l2_normalize", False):
                    embeddings = apply_hyperspherical_slerp_torch(
                        embeddings.float(), lbls, p=float(slerp_p)
                    )
                    logits = model.classify_embeddings(embeddings)
                # Always compute CE + hyperspherical distances strictly in float32.
                loss_tensor, loss_dict = criterion(logits.float(), embeddings.float(), lbls)
                scaled_loss = loss_tensor / float(grad_accum_steps)

                if precision["use_grad_scaler"]:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                is_accum_boundary = ((batch_idx + 1) % grad_accum_steps == 0) or (
                    batch_idx + 1 >= total_batches_this_epoch
                )
                if is_accum_boundary:
                    if precision["use_grad_scaler"]:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    last_lr = float(optimizer.param_groups[0]["lr"])
                    torch_scheduler.step()
                    global_step += 1

                for k in loss_totals:
                    loss_totals[k] += float(loss_dict.get(k, 0.0))
                n_batches_done += 1

        denom = max(1, n_batches_done)
        avg_loss = {k: v / denom for k, v in loss_totals.items()}

        # Strictly evaluate on held-out unseen validation generator & calibrate thr_val.
        val_y, val_scores = _evaluate_model_on_dataset(
            model=model,
            dataset=val_ds,
            batch_size=max(micro_bs, 32),
            precision=precision,
            num_workers=eff_num_workers,
        )
        val_eer_pct, thr_val = calibrate_eer_threshold(val_y, val_scores)
        val_metrics = compute_detection_metrics(val_y, val_scores, threshold=thr_val)

        is_best = (val_metrics["AUROC"] > best_val_auroc) or (not best_ckpt_path.is_file())
        if is_best:
            best_val_auroc = float(val_metrics["AUROC"])
            best_epoch = epoch
            best_thr_val = float(thr_val)
            best_val_metrics = dict(val_metrics)

        elapsed_sec = time.perf_counter() - t0
        last_completed_epoch = epoch

        ckpt_meta: dict[str, Any] = {
            "backbone": backbone,
            "ablation": ablation,
            "protocol": protocol,
            "fold_name": fold.fold_name,
            "train_attacks": list(fold.train_attacks),
            "val_attacks": list(fold.val_attacks),
            "test_attacks": list(fold.test_attacks),
            "real_policy": effective_real_policy,
            "epoch": epoch,
            "global_step": global_step,
            "best_epoch": best_epoch,
            "best_val_auroc": float(best_val_auroc),
            "best_thr_val": float(best_thr_val) if best_thr_val is not None else float(thr_val),
            "val_AUROC": float(val_metrics["AUROC"]),
            "val_AP": float(val_metrics["AP"]),
            "val_D_EER_pct": float(val_eer_pct),
            "thr_val": float(thr_val),
            "face_crop": bool(effective_face_crop),
            "use_augmentations": bool(use_augmentations),
            "crop_margin": float(effective_crop_margin),
            "image_size": int(image_size),
            "l2_normalize": bool(getattr(model, "l2_normalize", ablation != "ln_ce_only")),
            "logit_scale_init": getattr(model, "logit_scale_init", eff_logit_scale_init),
            "logit_scale": float(model.current_logit_scale()) if hasattr(model, "current_logit_scale") else 1.0,
            "alpha_align": float(eff_alpha),
            "beta_uniform": float(eff_beta),
            "uniform_t": float(eff_uniform_t),
            "lr_min": float(eff_lr_min),
            "lr_max": float(eff_lr_max),
            "warmup_epochs": int(eff_warmup),
            "decay_epochs": int(eff_decay),
            "cycles": int(eff_cycles),
            "effective_batch_size": int(eff_batch_size),
            "paired": bool(paired),
            "use_slerp": bool(use_slerp),
            "slerp_p": float(slerp_p),
            "seed": int(effective_seed),
            "parameter_summary": param_summary,
            "precision": precision,
            "score_convention": "logit_fake_minus_real",
        }

        opt_state = (
            optimizer.state_dict()
            if (not is_dummy and optimizer is not None)
            else {"type": "numpy_sgd", "step": global_step, "lr": float(last_lr)}
        )
        sched_state = (
            torch_scheduler.state_dict()
            if (not is_dummy and torch_scheduler is not None)
            else scheduler.state_dict()
        )

        # Save lightweight last.pt every epoch and best_crossgen.pt on unseen val_AUROC improvement.
        # For real PyTorch Full Fine-Tuning (304M params), avoid writing a 3.6GB last.pt+Adam state
        # to Drive every epoch and store best_crossgen.pt in compact fp16 (~608MB instead of 4.8GB).
        is_heavy_fft = (not is_dummy) and (ablation == "fft_neg_control")
        if not is_heavy_fft:
            save_lightweight_checkpoint(
                last_ckpt_path,
                model,
                metadata=ckpt_meta,
                optimizer_state=opt_state,
                scheduler_state=sched_state,
            )
        if is_best:
            save_lightweight_checkpoint(
                best_ckpt_path,
                model,
                metadata=ckpt_meta,
                optimizer_state=None,
                scheduler_state=None,
                cast_fp16=is_heavy_fft,
            )

        history_rows.append(
            {
                "epoch": epoch,
                "lr": round(float(last_lr), 8),
                "train_loss": round(float(avg_loss["total"]), 6),
                "train_ce": round(float(avg_loss["ce"]), 6),
                "train_align": round(float(avg_loss["align"]), 6),
                "train_uniform": round(float(avg_loss["uniform"]), 6),
                "val_AUROC": round(float(val_metrics["AUROC"]), 6),
                "val_AP": round(float(val_metrics["AP"]), 6),
                "val_D_EER_pct": round(float(val_eer_pct), 4),
                "thr_val": round(float(thr_val), 6),
                "val_Err_pct": round(float(val_metrics["Err_pct"]), 4),
                "val_FPR_pct": round(float(val_metrics["FPR_pct"]), 4),
                "val_FNR_pct": round(float(val_metrics["FNR_pct"]), 4),
                "is_best": bool(is_best),
                "elapsed_sec": round(float(elapsed_sec), 3),
            }
        )
        pd.DataFrame(history_rows).to_csv(history_csv_path, index=False)

        best_marker = " *BEST*" if is_best else ""
        print(
            f"[Epoch {epoch:02d}/{target_epochs:02d}] lr={last_lr:.2e} | "
            f"loss={avg_loss['total']:.4f} (ce={avg_loss['ce']:.4f}, "
            f"align={avg_loss['align']:.4f}, unif={avg_loss['uniform']:.4f}) | "
            f"unseen val_AUROC={val_metrics['AUROC']:.4f} | val_D-EER={val_eer_pct:.2f}% | "
            f"thr_val={thr_val:.4f} ({elapsed_sec:.1f}s){best_marker}",
            flush=True,
        )

    last_bytes = last_ckpt_path.stat().st_size if last_ckpt_path.is_file() else 0
    best_bytes = best_ckpt_path.stat().st_size if best_ckpt_path.is_file() else 0
    summary: dict[str, Any] = {
        "backbone": backbone,
        "ablation": ablation,
        "protocol": protocol,
        "fold_name": fold.fold_name,
        "train_attacks": list(fold.train_attacks),
        "val_attacks": list(fold.val_attacks),
        "test_attacks": list(fold.test_attacks),
        "real_policy": effective_real_policy,
        "n_train": int(len(train_df)),
        "n_val": int(len(val_eval_df)),
        "n_test_heldout": int(len(test_df)),
        "epochs_completed": int(last_completed_epoch),
        "target_epochs": int(target_epochs),
        "resumed_from_epoch": int(resumed_from_epoch),
        "global_step": int(global_step),
        "best_epoch": int(best_epoch),
        "best_val_auroc": float(best_val_auroc),
        "best_thr_val": float(best_thr_val) if best_thr_val is not None else None,
        "best_val_metrics": best_val_metrics,
        "loss_weights": {
            "alpha_align": float(eff_alpha),
            "beta_uniform": float(eff_beta),
            "uniform_t": float(eff_uniform_t),
        },
        "scheduler": scheduler.state_dict(),
        "face_crop": bool(effective_face_crop),
        "crop_margin": float(effective_crop_margin),
        "image_size": int(image_size),
        "logit_scale_init": getattr(model, "logit_scale_init", eff_logit_scale_init),
        "logit_scale": float(model.current_logit_scale()) if hasattr(model, "current_logit_scale") else 1.0,
        "paired": bool(paired),
        "use_slerp": bool(use_slerp),
        "slerp_p": float(slerp_p),
        "dry_run": bool(dry_run),
        "seed": int(effective_seed),
        "parameter_summary": param_summary,
        "precision": precision,
        "artifacts": {
            "output_dir": out_dir.as_posix(),
            "last_checkpoint": last_ckpt_path.as_posix(),
            "last_checkpoint_kb": round(last_bytes / 1024.0, 2),
            "best_checkpoint": best_ckpt_path.as_posix(),
            "best_checkpoint_kb": round(best_bytes / 1024.0, 2),
            "history_csv": history_csv_path.as_posix(),
            "summary_json": summary_json_path.as_posix(),
        },
    }
    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    del model, optimizer, torch_scheduler, scaler
    gc.collect()
    if HAS_TORCH and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


# ==============================================================================
# 6. CLI Entrypoint
# ==============================================================================


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 3.3: Train GenD LayerNorm-only PEFT detector on a zero-leakage cross-generator fold."
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Experiment YAML config (default: configs/exp_gend_dino.yaml for DINOv2 else exp_gend_clip.yaml).",
    )
    parser.add_argument("--manifest", required=True, help="Step 1 zero-leakage manifest CSV path.")
    parser.add_argument(
        "--root-dir",
        default=None,
        help="Optional root directory resolving relative image paths in the manifest.",
    )
    parser.add_argument(
        "--backbone",
        choices=sorted(BACKBONE_SPECS.keys()),
        default="clip_vit_l14",
        help="Vision backbone (default: clip_vit_l14; use dummy_cpu for local CPU dry-runs).",
    )
    parser.add_argument(
        "--ablation",
        choices=list(ABLATION_MODES),
        default="full_gend",
        help="GenD ablation setup (default: full_gend).",
    )
    parser.add_argument(
        "--protocol",
        choices=["cross_family", "nested_loao", "one_to_five", "multi_family_hq"],
        default="cross_family",
        help="Cross-generator protocol (default: cross_family).",
    )
    parser.add_argument(
        "--fold",
        default=None,
        help="Fold name within --protocol (default: first fold of protocol).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output folder for last.pt, best_crossgen.pt, history.csv, train_summary.json.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Total training epochs override.")
    parser.add_argument("--batch-size", type=int, default=None, help="Effective batch size override.")
    parser.add_argument("--lr-min", type=float, default=None, help="Minimum cyclic LR (default: 1e-5).")
    parser.add_argument("--lr-max", type=float, default=None, help="Peak cyclic LR (default: 3e-4).")
    parser.add_argument("--alpha-align", type=float, default=None, help="Weight for L_align (default: 0.1).")
    parser.add_argument("--beta-uniform", type=float, default=None, help="Weight for L_uniform (default: 0.5).")
    parser.add_argument(
        "--logit-scale-init",
        type=float,
        default=None,
        help="Optional learnable cosine logit scale init (e.g. 10.0; default: None = exact 1.0).",
    )
    parser.add_argument(
        "--face-crop",
        action="store_true",
        help="Apply aligned 1.3x face crop -> 224x224 before augmentations/eval.",
    )
    parser.add_argument(
        "--paired",
        action="store_true",
        help="Enable Step 1 PairedBatchSampler (GenD Sec. 4.4 paired training).",
    )
    parser.add_argument(
        "--slerp",
        action="store_true",
        help="Enable GenD Sec. 3.6 hyperspherical SLERP latent augmentation on L2 embeddings.",
    )
    parser.add_argument(
        "--slerp-p",
        type=float,
        default=0.5,
        help="Probability of mixing each embedding with a same-class SLERP partner (default: 0.5).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Compute device (default: auto).",
    )
    parser.add_argument(
        "--dtype",
        choices=["auto", "bfloat16", "float16", "float32"],
        default="auto",
        help="Mixed-precision dtype (default: auto -> bf16 on L4/A100, fp16 on T4, fp32 on CPU).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from <output-dir>/last.pt if it exists.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run fast smoke test (--max-steps batches, 1 epoch unless --epochs set).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=2,
        help="Maximum training steps per epoch under --dry-run (default: 2).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed (default: 42).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    cfg = _load_step03_config(args.config, backbone=args.backbone)
    fold = resolve_protocol_fold(args.protocol, fold_name=args.fold)

    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        runs_root = cfg.get("paths", {}).get("step03_runs_root", "runs/step03_gend_training")
        out_dir = Path(runs_root) / args.backbone / args.ablation / args.protocol / fold.fold_name

    # Honor YAML face_crop=True even if CLI omits --face-crop, while CLI --face-crop always enables it.
    yaml_face_crop = bool(cfg.get("training", {}).get("face_crop", False))
    effective_face_crop = True if args.face_crop else yaml_face_crop

    summary = train_gend_fold(
        manifest_path=args.manifest,
        output_dir=out_dir,
        backbone=args.backbone,
        ablation=args.ablation,
        protocol=args.protocol,
        fold_name=fold.fold_name,
        config_path=args.config,
        root_dir=args.root_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr_min=args.lr_min,
        lr_max=args.lr_max,
        alpha_align=args.alpha_align,
        beta_uniform=args.beta_uniform,
        logit_scale_init=args.logit_scale_init,
        face_crop=effective_face_crop,
        use_slerp=args.slerp,
        slerp_p=args.slerp_p,
        paired=args.paired,
        device=args.device,
        dtype=args.dtype,
        resume=args.resume,
        dry_run=args.dry_run,
        max_steps=args.max_steps,
        seed=args.seed,
    )

    arts = summary["artifacts"]
    print(
        f"[Step 3.3 OK] Finished {summary['backbone']} ({summary['ablation']}) on "
        f"{summary['protocol']}/{summary['fold_name']} | "
        f"epochs={summary['epochs_completed']}/{summary['target_epochs']} | "
        f"best_val_AUROC={summary['best_val_auroc']:.4f} (epoch {summary['best_epoch']}) | "
        f"last.pt={arts['last_checkpoint_kb']:.1f} KB | "
        f"best_crossgen.pt={arts['best_checkpoint_kb']:.1f} KB"
    )


if __name__ == "__main__":
    main()
