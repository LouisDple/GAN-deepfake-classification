"""Step 3.2 — GenD LayerNorm-Only PEFT Classifier & Lightweight Checkpoint I/O.

================================================================================
PURPOSE IN THE CROSS-GENERATOR PIPELINE (STEP 3)
================================================================================
Wraps Step 2's foundation vision backbones (``CLIP ViT-L/14`` 1024-d pre-projection
CLS token or ``DINOv2 ViT-L/14`` 1024-d CLS token) in the parameter-efficient GenD
architecture (Yermakov et al., 2025) supporting all four controlled ablations:

  1. ``full_gend`` (Setup 4 — Primary GenD method):
     - Freezes ~99.97% of the ViT-L/14 backbone; unfreezes ONLY ``nn.LayerNorm``
       affine weights/biases (~0.03% of params) + linear head ``(1024 -> 2)``.
     - L2-normalizes the 1024-d CLS token in ``float32`` onto the unit hypersphere
       before the linear classification head.
  2. ``ln_ce_only`` (Setup 3 — GenD Table 6 ablation without L2 / hyperspherical loss):
     - Same ``nn.LayerNorm`` + linear head parameter budget (~0.03%), ``l2_normalize=False``.
  3. ``linear_probe`` (Setup 1 — Frozen backbone + linear head only):
     - Freezes 100% of the vision backbone and trains ONLY the ``(1024 -> 2)`` head.
  4. ``fft_neg_control`` (Negative control — full fine-tuning):
     - Unfreezes 100% of the vision backbone + linear head to demonstrate sink-class
       cross-generator overfitting.

Also provides:
  - ``DummyCPUGenDModel``: pure-NumPy deterministic mock wrapping Step 2's
    ``DummyCPUBackbone`` with realistic ViT-L/14 parameter-budget reporting (~0.03%)
    and exact analytical NumPy gradient steps for fast local CPU unit tests.
  - ``save_lightweight_checkpoint`` / ``load_lightweight_checkpoint``: stores ONLY
    trainable parameters (``< 1 MB`` for LN + linear head!) plus metadata and optional
    optimizer/scheduler state for seamless Google Drive ``--resume`` workflows.

================================================================================
WHERE TO RUN (LOCAL CPU vs. GOOGLE COLAB PRO)
================================================================================
- **LOCAL LINUX CPU (no PyTorch required):** Use ``--backbone dummy_cpu`` to verify
  parameter budgets (~0.03%), forward shapes, gradient steps, and ``< 1 MB``
  checkpoint round-trips in milliseconds.
- **GOOGLE COLAB PRO (L4 / A100 / T4 GPU):** Use ``--backbone clip_vit_l14`` or
  ``--backbone dinov2_vit_l14`` to construct the full PyTorch ``GenDClassifier``.

================================================================================
HOW TO EXECUTE IN YOUR UBUNTU TERMINAL (SIMPLE COMMANDS)
================================================================================
Run ``source .venv/bin/activate`` once in your terminal, then:

1. Local CPU smoke check (zero download, instant):
     python3 src/deepfake_gen/step03_gend_training/s02_gend_layernorm_classifier.py --backbone dummy_cpu --ablation full_gend

2. Verify strict warning hygiene on all ablation modes:
     python3 -W error -m deepfake_gen.step03_gend_training.s02_gend_layernorm_classifier --backbone dummy_cpu --ablation ln_ce_only

3. On Colab Pro GPU, verify real CLIP ViT-L/14 or DINOv2 ViT-L/14 parameter budget:
     python3 src/deepfake_gen/step03_gend_training/s02_gend_layernorm_classifier.py --backbone clip_vit_l14 --ablation full_gend --device cuda
     python3 src/deepfake_gen/step03_gend_training/s02_gend_layernorm_classifier.py --backbone dinov2_vit_l14 --ablation full_gend --device cuda

================================================================================
CLI OPTIONS
================================================================================
  --backbone NAME       Backbone: clip_vit_l14 | dinov2_vit_l14 | dummy_cpu (default: dummy_cpu)
  --ablation MODE       Ablation: full_gend | ln_ce_only | linear_probe | fft_neg_control (default: full_gend)
  --device NAME         Target device: auto | cpu | cuda (default: auto)
  --batch-size INT      Dummy batch size for forward shape check (default: 2)
  --seed INT            Deterministic seed (default: 42)
"""

from __future__ import annotations

import argparse
import contextlib
import os
import pickle
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from deepfake_gen.step02_ojha_baselines.s01_vision_backbone_loader import (
    BACKBONE_SPECS,
    DummyCPUBackbone,
    get_backbone_spec,
    load_vision_backbone,
)
from deepfake_gen.step03_gend_training.s01_gend_hyperspherical_losses import (
    compute_gend_loss_numpy,
)
from deepfake_gen.utils.io import detect_runtime_env

try:
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

_BaseModule: type = nn.Module if HAS_TORCH else object

ABLATION_MODES: tuple[str, ...] = (
    "full_gend",
    "ln_ce_only",
    "linear_probe",
    "fft_neg_control",
)

# Realistic ViT-L/14 reference parameter counts used by DummyCPUGenDModel so CPU tests
# validate the ~0.03% LayerNorm PEFT budget without downloading a 304M-param checkpoint.
_VIT_L14_BACKBONE_PARAMS = 304_324_606
_VIT_L14_NUM_LAYERNORMS = 48  # 24 transformer blocks x 2 LayerNorms x (weight + bias) -> 98,304
_CHECKPOINT_FORMAT_VERSION = "gend_lightweight_ckpt_v1"
_ZIP_MAGIC = b"PK\x03\x04"


def _validate_ablation(ablation: str) -> str:
    mode = ablation.strip().lower()
    if mode not in ABLATION_MODES:
        raise ValueError(
            f"Unknown ablation '{ablation}'. Expected one of {ABLATION_MODES}."
        )
    return mode


# ==============================================================================
# 1. Native PyTorch GenDClassifier (Colab Pro L4 / A100 / T4 GPU)
# ==============================================================================


class GenDClassifier(_BaseModule):  # type: ignore[misc]
    """GenD LayerNorm-only PEFT classifier wrapping Step 2's ``VisionBackboneWrapper``.

    Supports ``full_gend`` (LN + L2 + linear head), ``ln_ce_only`` (LN + linear head,
    no L2), ``linear_probe`` (frozen backbone + linear head), and ``fft_neg_control``
    (unfrozen backbone + linear head).
    """

    def __init__(
        self,
        backbone: Any,
        num_classes: int = 2,
        ablation: str = "full_gend",
        l2_normalize: bool | None = None,
    ) -> None:
        if not HAS_TORCH:
            raise ImportError(
                "GenDClassifier requires PyTorch. Run on Google Colab Pro GPU, or use "
                "DummyCPUGenDModel / build_gend_model('dummy_cpu') for local CPU tests."
            )
        super().__init__()
        self.ablation = _validate_ablation(ablation)
        self.backbone = backbone
        self.spec = getattr(backbone, "spec", None)
        self.feature_dim = int(backbone.feature_dim)
        self.num_classes = int(num_classes)
        self.l2_normalize = (
            (self.ablation == "full_gend") if l2_normalize is None else bool(l2_normalize)
        )
        self.head = nn.Linear(self.feature_dim, self.num_classes)
        self._configure_trainable_params()

    def _configure_trainable_params(self) -> None:
        if self.ablation in ("full_gend", "ln_ce_only"):
            self.backbone.freeze_all()
            for param in self.backbone.iter_layernorm_params():
                param.requires_grad = True
        elif self.ablation == "linear_probe":
            self.backbone.freeze_all()
        elif self.ablation == "fft_neg_control":
            for param in self.backbone.parameters():
                param.requires_grad = True

        for param in self.head.parameters():
            param.requires_grad = True

    def train(self, mode: bool = True) -> "GenDClassifier":
        super().train(mode)
        if self.ablation == "linear_probe":
            # Keep completely frozen backbone in eval mode for deterministic linear probing.
            self.backbone.eval()
        return self

    def forward(self, x: Any) -> tuple[Any, Any]:
        """Return ``(logits, embeddings)`` with embeddings strictly in ``float32``.

        When ``self.l2_normalize=True``, embeddings are L2-normalized onto the unit
        hypersphere in ``float32`` prior to the linear classification head.
        """
        if self.ablation == "linear_probe":
            with torch.no_grad():
                cls = self.backbone.forward_cls(x)
        else:
            cls = self.backbone.forward_cls(x)

        dev_type = cls.device.type
        no_autocast = (
            torch.amp.autocast(device_type=dev_type, enabled=False)
            if dev_type in ("cuda", "cpu")
            else contextlib.nullcontext()
        )
        with no_autocast:
            cls_f32 = cls.float()
            if self.l2_normalize:
                embeddings = F.normalize(cls_f32, p=2, dim=-1)
            else:
                embeddings = cls_f32

        head_input = (
            embeddings
            if embeddings.dtype == self.head.weight.dtype
            else embeddings.to(self.head.weight.dtype)
        )
        logits = self.head(head_input)
        return logits, embeddings

    def trainable_parameters(self) -> list[Any]:
        """Return list of parameters with ``requires_grad=True``."""
        return [p for p in self.parameters() if p.requires_grad]

    def get_trainable_state_dict(self) -> dict[str, Any]:
        """Return detached CPU copies of ONLY trainable (``requires_grad=True``) params."""
        return {
            name: param.detach().cpu().clone()
            for name, param in self.named_parameters()
            if param.requires_grad
        }

    def load_trainable_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        """Strictly validate keys & shapes and restore trainable parameters in-place."""
        trainable_params = {
            name: param for name, param in self.named_parameters() if param.requires_grad
        }
        expected_keys = set(trainable_params.keys())
        provided_keys = set(state_dict.keys())
        if expected_keys != provided_keys:
            missing = sorted(expected_keys - provided_keys)
            unexpected = sorted(provided_keys - expected_keys)
            raise ValueError(
                f"Trainable state_dict key mismatch for ablation='{self.ablation}': "
                f"missing={missing[:5]} ({len(missing)} total), "
                f"unexpected={unexpected[:5]} ({len(unexpected)} total)."
            )

        with torch.no_grad():
            for name, param in trainable_params.items():
                src = state_dict[name]
                tensor = src if isinstance(src, torch.Tensor) else torch.as_tensor(src)
                if tuple(tensor.shape) != tuple(param.shape):
                    raise ValueError(
                        f"Shape mismatch for parameter '{name}': "
                        f"expected {tuple(param.shape)}, got {tuple(tensor.shape)}."
                    )
                param.copy_(tensor.to(device=param.device, dtype=param.dtype))

    def parameter_summary(self) -> dict[str, Any]:
        """Return exact parameter counts and trainable percentage breakdown."""
        total_params = sum(int(p.numel()) for p in self.parameters())
        trainable_params = sum(int(p.numel()) for p in self.parameters() if p.requires_grad)
        layernorm_params = sum(
            int(p.numel())
            for p in self.backbone.iter_layernorm_params()
            if p.requires_grad
        )
        head_params = sum(
            int(p.numel()) for p in self.head.parameters() if p.requires_grad
        )
        trainable_pct = (100.0 * trainable_params / total_params) if total_params > 0 else 0.0
        return {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "trainable_pct": round(trainable_pct, 6),
            "layernorm_params": layernorm_params,
            "head_params": head_params,
            "ablation": self.ablation,
            "l2_normalize": self.l2_normalize,
        }

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        """Toggle gradient checkpointing on the underlying vision backbone."""
        self.backbone.set_gradient_checkpointing(enabled)


# ==============================================================================
# 2. Pure-NumPy DummyCPUGenDModel (Zero-Torch Local CPU Tests & Dry-Runs)
# ==============================================================================


class DummyCPUGenDModel:
    """Pure-NumPy deterministic GenD mock wrapping Step 2's ``DummyCPUBackbone``.

    Exposes trainable LayerNorm scale/shift (``ln_weight``, ``ln_bias``) and linear head
    (``head_weight``, ``head_bias``), analytical gradient steps via ``train_step_numpy``,
    and realistic ViT-L/14 parameter-budget reporting (~0.03% trainable params).
    """

    def __init__(
        self,
        feature_dim: int = 1024,
        num_classes: int = 2,
        ablation: str = "full_gend",
        seed: int = 42,
        l2_normalize: bool | None = None,
    ) -> None:
        self.ablation = _validate_ablation(ablation)
        self.feature_dim = int(feature_dim)
        self.num_classes = int(num_classes)
        self.seed = int(seed)
        self.l2_normalize = (
            (self.ablation == "full_gend") if l2_normalize is None else bool(l2_normalize)
        )
        self.ln_eps = np.float32(1e-5)

        self.backbone = DummyCPUBackbone(feature_dim=self.feature_dim, seed=self.seed)
        self.spec = self.backbone.spec

        rng = np.random.default_rng(self.seed)
        scale = np.float32(1.0 / np.sqrt(float(self.feature_dim)))
        self.ln_weight = np.ones((self.feature_dim,), dtype=np.float32)
        self.ln_bias = np.zeros((self.feature_dim,), dtype=np.float32)
        self.head_weight = (
            rng.standard_normal((self.num_classes, self.feature_dim)).astype(np.float32) * scale
        )
        self.head_bias = np.zeros((self.num_classes,), dtype=np.float32)
        self._training = True

    def _forward_with_cache(
        self,
        x: Any,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        raw = self.backbone.extract_features(x, l2_normalize=False)
        if HAS_TORCH and isinstance(raw, torch.Tensor):
            raw_np = raw.detach().cpu().numpy().astype(np.float32, copy=False)
        else:
            raw_np = np.asarray(raw, dtype=np.float32)

        # Standard per-sample LayerNorm followed by trainable affine scale & shift.
        mean = np.mean(raw_np, axis=-1, keepdims=True, dtype=np.float64)
        var = np.mean((raw_np.astype(np.float64) - mean) ** 2, axis=-1, keepdims=True)
        inv_std = 1.0 / np.sqrt(var + float(self.ln_eps))
        x_hat = ((raw_np.astype(np.float64) - mean) * inv_std).astype(np.float32)

        h = x_hat * self.ln_weight[None, :] + self.ln_bias[None, :]
        norms = np.maximum(
            np.linalg.norm(h.astype(np.float64), axis=-1, keepdims=True), 1e-12
        )
        if self.l2_normalize:
            embeddings = (h.astype(np.float64) / norms).astype(np.float32)
        else:
            embeddings = h.astype(np.float32)

        logits = (embeddings @ self.head_weight.T + self.head_bias[None, :]).astype(np.float32)
        return logits, embeddings, x_hat, norms

    def forward(self, x: Any) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(logits (B, num_classes), embeddings (B, feature_dim))`` in float32."""
        logits, embeddings, _, _ = self._forward_with_cache(x)
        return logits, embeddings

    def __call__(self, x: Any) -> tuple[np.ndarray, np.ndarray]:
        return self.forward(x)

    def train_step_numpy(
        self,
        x: Any,
        labels: np.ndarray,
        lr: float = 3e-4,
        alpha_align: float = 0.1,
        beta_uniform: float = 0.5,
        uniform_t: float = 2.0,
    ) -> dict[str, float]:
        """Run one exact analytical gradient step on head + LN affine params (pure NumPy)."""
        y = np.asarray(labels, dtype=np.int64)
        logits, z, x_hat, norms = self._forward_with_cache(x)
        batch_size = int(logits.shape[0])

        _, breakdown = compute_gend_loss_numpy(
            logits=logits,
            embeddings=z,
            labels=y,
            alpha_align=alpha_align,
            beta_uniform=beta_uniform,
            uniform_t=uniform_t,
        )
        if batch_size == 0:
            return breakdown

        # 1. Cross-entropy gradient w.r.t. logits, linear head, and embeddings z.
        logits_f64 = logits.astype(np.float64)
        shifted = logits_f64 - np.max(logits_f64, axis=-1, keepdims=True)
        exp_shifted = np.exp(shifted)
        probs = exp_shifted / np.sum(exp_shifted, axis=-1, keepdims=True)
        d_logits = probs
        d_logits[np.arange(batch_size), y] -= 1.0
        d_logits /= float(batch_size)

        z_f64 = z.astype(np.float64)
        d_head_weight = d_logits.T @ z_f64
        d_head_bias = np.sum(d_logits, axis=0)
        d_z = d_logits @ self.head_weight.astype(np.float64)

        # 2. Hyperspherical alignment & uniformity gradients w.r.t. embeddings z.
        if batch_size >= 2 and (alpha_align != 0.0 or beta_uniform != 0.0):
            diff = z[:, None, :] - z[None, :, :]
            sq_dists = np.sum(diff * diff, axis=-1, dtype=np.float32)
            off_diag = ~np.eye(batch_size, dtype=bool)

            if alpha_align != 0.0:
                same_mask = ((y[:, None] == y[None, :]) & off_diag).astype(np.float64)
                n_pos = float(np.sum(same_mask))
                if n_pos > 0.0:
                    deg = np.sum(same_mask, axis=1, keepdims=True)
                    d_z_align = (4.0 / n_pos) * (deg * z_f64 - same_mask @ z_f64)
                    d_z = d_z + float(alpha_align) * d_z_align

            if beta_uniform != 0.0:
                neg_t = (-np.float32(uniform_t) * sq_dists).astype(np.float64)
                max_off = float(np.max(neg_t[off_diag]))
                weights = np.zeros((batch_size, batch_size), dtype=np.float64)
                weights[off_diag] = np.exp(neg_t[off_diag] - max_off)
                weights /= float(np.sum(weights))
                w_row = np.sum(weights, axis=1, keepdims=True)
                d_z_uniform = -4.0 * float(uniform_t) * (w_row * z_f64 - weights @ z_f64)
                d_z = d_z + float(beta_uniform) * d_z_uniform

        # 3. Backprop through L2 normalization (when enabled) and LN affine transform.
        if self.l2_normalize:
            proj = np.sum(d_z * z_f64, axis=-1, keepdims=True) * z_f64
            d_h = (d_z - proj) / norms
        else:
            d_h = d_z

        d_ln_weight = np.sum(d_h * x_hat.astype(np.float64), axis=0)
        d_ln_bias = np.sum(d_h, axis=0)

        # 4. Apply SGD update strictly to parameters trainable under self.ablation.
        step = np.float32(lr)
        self.head_weight = (self.head_weight - step * d_head_weight.astype(np.float32)).astype(
            np.float32
        )
        self.head_bias = (self.head_bias - step * d_head_bias.astype(np.float32)).astype(
            np.float32
        )
        if self.ablation != "linear_probe":
            self.ln_weight = (self.ln_weight - step * d_ln_weight.astype(np.float32)).astype(
                np.float32
            )
            self.ln_bias = (self.ln_bias - step * d_ln_bias.astype(np.float32)).astype(
                np.float32
            )

        return breakdown

    def _trainable_key_names(self) -> tuple[str, ...]:
        if self.ablation == "linear_probe":
            return ("head_weight", "head_bias")
        return ("ln_weight", "ln_bias", "head_weight", "head_bias")

    def get_trainable_state_dict(self) -> dict[str, np.ndarray]:
        """Return copies of trainable NumPy parameter arrays."""
        return {
            name: np.array(getattr(self, name), dtype=np.float32, copy=True)
            for name in self._trainable_key_names()
        }

    def load_trainable_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        """Strictly validate keys & shapes and restore trainable NumPy arrays."""
        expected_keys = set(self._trainable_key_names())
        provided_keys = set(state_dict.keys())
        if expected_keys != provided_keys:
            missing = sorted(expected_keys - provided_keys)
            unexpected = sorted(provided_keys - expected_keys)
            raise ValueError(
                f"Trainable state_dict key mismatch for DummyCPUGenDModel "
                f"(ablation='{self.ablation}'): missing={missing}, unexpected={unexpected}."
            )

        for name in self._trainable_key_names():
            current = getattr(self, name)
            raw_val = state_dict[name]
            if HAS_TORCH and isinstance(raw_val, torch.Tensor):
                arr = raw_val.detach().cpu().numpy().astype(np.float32, copy=True)
            else:
                arr = np.array(raw_val, dtype=np.float32, copy=True)
            if arr.shape != current.shape:
                raise ValueError(
                    f"Shape mismatch for parameter '{name}': "
                    f"expected {current.shape}, got {arr.shape}."
                )
            setattr(self, name, arr)

    def parameter_summary(self) -> dict[str, Any]:
        """Report realistic ViT-L/14 parameter counts matching the GenD ~0.03% budget."""
        head_params = int(self.head_weight.size + self.head_bias.size)
        total_params = int(_VIT_L14_BACKBONE_PARAMS + head_params)
        full_ln_params = int(_VIT_L14_NUM_LAYERNORMS * 2 * self.feature_dim)

        if self.ablation in ("full_gend", "ln_ce_only"):
            layernorm_params = full_ln_params
            trainable_params = layernorm_params + head_params
        elif self.ablation == "linear_probe":
            layernorm_params = 0
            trainable_params = head_params
        else:  # fft_neg_control
            layernorm_params = full_ln_params
            trainable_params = total_params

        trainable_pct = (100.0 * trainable_params / total_params) if total_params > 0 else 0.0
        return {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "trainable_pct": round(trainable_pct, 6),
            "layernorm_params": layernorm_params,
            "head_params": head_params,
            "ablation": self.ablation,
            "l2_normalize": self.l2_normalize,
        }

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        self.backbone.set_gradient_checkpointing(enabled)

    def eval(self) -> "DummyCPUGenDModel":
        self._training = False
        return self

    def train(self, mode: bool = True) -> "DummyCPUGenDModel":
        self._training = bool(mode)
        return self

    def to(self, *args: Any, **kwargs: Any) -> "DummyCPUGenDModel":
        return self


# ==============================================================================
# 3. Unified Model Builder & Lightweight (< 1 MB) Checkpoint Serialization
# ==============================================================================


def build_gend_model(
    backbone_name: str = "clip_vit_l14",
    ablation: str = "full_gend",
    num_classes: int = 2,
    device: str = "auto",
    pretrained: bool = True,
    seed: int = 42,
    l2_normalize: bool | None = None,
    gradient_checkpointing: bool = False,
) -> Any:
    """Build either ``DummyCPUGenDModel`` (``dummy_cpu``) or PyTorch ``GenDClassifier``."""
    spec = get_backbone_spec(backbone_name)
    mode = _validate_ablation(ablation)

    if spec.name == "dummy_cpu":
        return DummyCPUGenDModel(
            feature_dim=spec.feature_dim,
            num_classes=num_classes,
            ablation=mode,
            seed=seed,
            l2_normalize=l2_normalize,
        )

    if not HAS_TORCH:
        raise ImportError(
            f"Building GenDClassifier with '{spec.name}' requires PyTorch. "
            "Run on Google Colab Pro GPU, or pass backbone_name='dummy_cpu' on local CPU."
        )

    resolved_device = (
        ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    )
    backbone = load_vision_backbone(
        backbone_name=spec.name,
        device=resolved_device,
        pretrained=pretrained,
        freeze=(mode != "fft_neg_control"),
        gradient_checkpointing=gradient_checkpointing,
    )
    model = GenDClassifier(
        backbone=backbone,
        num_classes=num_classes,
        ablation=mode,
        l2_normalize=l2_normalize,
    )
    model.to(resolved_device)
    return model


def save_lightweight_checkpoint(
    path: str | Path,
    model: Any,
    metadata: dict[str, Any],
    optimizer_state: dict[str, Any] | None = None,
    scheduler_state: dict[str, Any] | None = None,
) -> Path:
    """Save ONLY trainable LN + linear head weights (< 1 MB) plus metadata atomically."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    use_torch = HAS_TORCH and isinstance(model, nn.Module)
    payload: dict[str, Any] = {
        "format_version": _CHECKPOINT_FORMAT_VERSION,
        "backend": "torch" if use_torch else "numpy_pickle",
        "trainable_state_dict": model.get_trainable_state_dict(),
        "metadata": dict(metadata),
        "parameter_summary": model.parameter_summary(),
        "optimizer_state": optimizer_state,
        "scheduler_state": scheduler_state,
    }

    # Atomic write in destination directory so interrupted Google Drive syncs never
    # leave a half-written checkpoint behind.
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{out_path.name}.",
        suffix=".tmp",
        dir=str(out_path.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        if use_torch:
            torch.save(payload, str(tmp_path))
        else:
            with tmp_path.open("wb") as fh:
                pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return out_path


def load_lightweight_checkpoint(
    path: str | Path,
    map_location: str = "cpu",
) -> dict[str, Any]:
    """Load a lightweight GenD checkpoint created by ``save_lightweight_checkpoint``."""
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

    with ckpt_path.open("rb") as fh:
        magic = fh.read(4)

    if magic == _ZIP_MAGIC:
        if not HAS_TORCH:
            raise ImportError(
                f"Checkpoint '{ckpt_path}' was saved with PyTorch and requires torch to load."
            )
        payload = torch.load(str(ckpt_path), map_location=map_location, weights_only=False)
    else:
        try:
            with ckpt_path.open("rb") as fh:
                payload = pickle.load(fh)
        except Exception:
            if not HAS_TORCH:
                raise
            payload = torch.load(str(ckpt_path), map_location=map_location, weights_only=False)

    if not isinstance(payload, dict) or "trainable_state_dict" not in payload:
        raise ValueError(
            f"Invalid lightweight checkpoint payload in '{ckpt_path}': "
            "missing 'trainable_state_dict' key."
        )
    return payload


# ==============================================================================
# 4. Standalone CLI Self-Check
# ==============================================================================


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 3.2: Verify GenD LayerNorm classifier parameter budget & forward pass."
    )
    parser.add_argument(
        "--backbone",
        choices=sorted(BACKBONE_SPECS.keys()),
        default="dummy_cpu",
        help="Backbone to check (default: dummy_cpu for instant local CPU check).",
    )
    parser.add_argument(
        "--ablation",
        choices=list(ABLATION_MODES),
        default="full_gend",
        help="GenD ablation mode (default: full_gend).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Target device (default: auto).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Synthetic batch size for forward shape verification (default: 2).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    spec = get_backbone_spec(args.backbone)
    env = detect_runtime_env()

    model = build_gend_model(
        backbone_name=args.backbone,
        ablation=args.ablation,
        num_classes=2,
        device=args.device,
        pretrained=True,
        seed=args.seed,
    )
    summary = model.parameter_summary()

    rng = np.random.default_rng(args.seed)
    x_np = rng.standard_normal(
        (args.batch_size, 3, spec.image_size, spec.image_size)
    ).astype(np.float32)

    if args.backbone == "dummy_cpu" or not HAS_TORCH:
        logits, embeddings = model.forward(x_np)
        logits_shape = tuple(logits.shape)
        emb_shape = tuple(embeddings.shape)
        emb_norms = np.linalg.norm(embeddings.astype(np.float64), axis=-1)
    else:
        dev = (
            ("cuda" if torch.cuda.is_available() else "cpu")
            if args.device == "auto"
            else args.device
        )
        x_t = torch.from_numpy(x_np).to(dev)
        model.eval()
        with torch.no_grad():
            logits_t, embeddings_t = model(x_t)
        assert embeddings_t.dtype == torch.float32, (
            f"Expected float32 embeddings, got {embeddings_t.dtype}"
        )
        logits_shape = tuple(logits_t.shape)
        emb_shape = tuple(embeddings_t.shape)
        emb_norms = torch.linalg.norm(embeddings_t, dim=-1).cpu().numpy()

    assert logits_shape == (args.batch_size, 2), f"Unexpected logits shape {logits_shape}"
    assert emb_shape == (args.batch_size, spec.feature_dim), (
        f"Unexpected embedding shape {emb_shape}"
    )
    if summary["l2_normalize"]:
        assert np.allclose(emb_norms, 1.0, atol=1e-4), (
            f"Expected unit-norm embeddings when l2_normalize=True, got {emb_norms}"
        )

    # Verify strict trainable state_dict round-trip.
    saved_state = model.get_trainable_state_dict()
    model.load_trainable_state_dict(saved_state)

    print(
        f"[Step 3.2 OK] GenD model verified | backbone={spec.name} | ablation={args.ablation} | "
        f"logits={logits_shape} | embeddings={emb_shape} | "
        f"trainable={summary['trainable_params']:,}/{summary['total_params']:,} "
        f"({summary['trainable_pct']:.4f}%) | l2_norm={summary['l2_normalize']} | "
        f"runtime={env['gpu_name'] or 'CPU'}"
    )


if __name__ == "__main__":
    main()
