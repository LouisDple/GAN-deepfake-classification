"""Step 6.2 — Controlled Ablation Ladder, LoRA-Attention Q/V PEFT & Post-Hoc Calibration.

================================================================================
PURPOSE IN STEP 6 (CONTROLLED ABLATIONS & EXTERNAL BENCHMARK)
================================================================================
Eliminates the confounding variables between Step 2 (raw, no aug, frozen ViT) and
Step 3 (face_crop 1.3x, strong aug, LN-only PEFT, L2+UA loss) by evaluating a
strict **1-variable-at-a-time causal ablation ladder** on the exact same
zero-leakage ``cross_family`` split, plus two hypothesis-driven optimizations:

  1. **Controlled Ablation Ladder (``run_controlled_ablation_ladder``):**
     - ``A2_frozen_lp_crop_aug`` : ``ablation="linear_probe"`` + ``face_crop=True`` + aug
       -> Isolates the PURE effect of ``face_crop 1.3x + augmentations`` on a frozen ViT!
     - ``A3_ln_ce_only``         : ``ablation="ln_ce_only"`` + ``face_crop=True`` + aug
       -> Isolates the PURE effect of LayerNorm PEFT (0.034%) without L2 / UA loss!
     - ``A4_full_gend_raw``      : ``ablation="full_gend"`` + ``face_crop=False`` + NO aug
       -> Tests Full GenD directly on unmodified raw 256x256 images (vs. Step 2 Ojha raw)!
     - ``O1_lora_qv_gend``       : **Low-Rank Attention Q/V PEFT (LoRA, r=4, ~0.13% params)**
       + L2 + Alignment/Uniformity + ``face_crop 1.3x`` + aug. Directly tests our Patch-CAM
       hypothesis: *does unlocking low-rank Q/V attention refocus CLIP w2l away from
       peripheral corners (72.5%) onto the face and improve external DF40 transfer?*
     - ``NC_fft_neg_control``    : Full fine-tuning negative control (with gradient
       checkpointing + conservative LR) testing cross-generator sink-class overfitting.
  2. **Zero-Cost Post-Hoc Calibration & Fusion (``run_posthoc_calibration_benchmark``):**
     Directly targets threshold drift (e.g. Ojha CLIP LP ``AUROC=0.993`` yet ``Err=33.04%``
     under JPEG q40; GenD DINOv2 l2w ``FPR=21-43%``):
     - Exact Temperature Scaling (``T > 0`` minimizing validation NLL via SciPy)
     - Validation Z-Score Standardization (``(s - mu_val) / std_val``)
     - Rank-Percentile Fusion across backbones (scale-invariant ensembling)
     Runs locally on CPU over saved Step 6.1 BIOSIG/Ojha models AND integrates cleanly
     into Step 6.3 external DF40 evaluation!

================================================================================
HOW TO EXECUTE IN YOUR UBUNTU TERMINAL
================================================================================
1. Run zero-cost post-hoc calibration benchmark on saved BIOSIG/Ojha features (LOCAL CPU):
     .venv/bin/python -m deepfake_gen.step06_ablations_and_external_eval.s02_controlled_ablations_lora_and_calibration --mode calibrate --manifest runs/step01_data_preparation/manifests/hqreenact_dev_zero_leakage_manifest.csv

2. Run full Controlled Ablation Ladder + LoRA Q/V on Colab Pro GPU:
     python3 -m deepfake_gen.step06_ablations_and_external_eval.s02_controlled_ablations_lora_and_calibration --mode ablations --manifest /content/manifest_colab.csv --root-dir /content --backbone clip_vit_l14 --device cuda
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata

from deepfake_gen.step01_data_preparation.s01_build_zero_leakage_manifest_and_protocols import (
    apply_protocol_fold,
    get_fold_masks,
    get_protocol_folds,
    load_manifest,
)
from deepfake_gen.step01_data_preparation.s04_pytorch_dataset_and_paired_batch_sampler import (
    HQReenactDataset,
)
from deepfake_gen.step02_ojha_baselines.s01_vision_backbone_loader import (
    DummyCPUBackbone,
    get_backbone_spec,
    load_vision_backbone,
)
from deepfake_gen.step02_ojha_baselines.s02_extract_frozen_vit_features import (
    feature_cache_paths,
)
from deepfake_gen.step03_gend_training.s01_gend_hyperspherical_losses import (
    GenDLoss,
    compute_gend_loss_numpy,
)
from deepfake_gen.step03_gend_training.s02_gend_layernorm_classifier import (
    infer_logit_scale_init_from_checkpoint,
    load_lightweight_checkpoint,
    save_lightweight_checkpoint,
)
from deepfake_gen.step03_gend_training.s03_train_gend_colab_trainer import (
    CosineCyclicLRScheduler,
    _extract_state_dict_from_ckpt,
    build_gend_eval_transform,
    build_gend_train_transform,
    logits_to_fake_scores,
    resolve_protocol_fold,
    resolve_training_precision,
    select_stratified_indices,
    train_gend_fold,
)
from deepfake_gen.step03_gend_training.s04_evaluate_gend_checkpoints import (
    evaluate_gend_checkpoint,
)
from deepfake_gen.step06_ablations_and_external_eval.s01_biosig_classifiers_and_naive_cnn import (
    load_biosig_model_bundle,
    score_biosig_model_bundle,
)
from deepfake_gen.utils.io import load_yaml_config, resolve_repo_root, seed_everything
from deepfake_gen.utils.metrics import calibrate_eer_threshold, compute_detection_metrics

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
_VIT_L14_BACKBONE_PARAMS = 304_324_606

DEFAULT_DEGRADATIONS: tuple[str, ...] = (
    "clean",
    "jpeg_q80",
    "jpeg_q60",
    "jpeg_q40",
    "blur_sigma_1",
    "blur_sigma_2",
    "resize_112",
    "resize_64",
)


# ==============================================================================
# 1. LoRA-on-Attention (Q/V) PEFT Architecture (PyTorch ViT-L/14 + CPU Dummy)
# ==============================================================================


class LoRALinear(_BaseModule):  # type: ignore[misc]
    """Wraps a single ``nn.Linear(in_f, out_f)`` projection (HF CLIP/DINOv2 Q or V) with LoRA."""

    def __init__(
        self,
        base_linear: Any,
        rank: int = 4,
        alpha: float = 8.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False
        in_f = int(base_linear.in_features)
        out_f = int(base_linear.out_features)
        self.rank = int(rank)
        self.scaling = float(alpha) / max(1, self.rank)
        self.drop = nn.Dropout(p=float(dropout)) if dropout > 0.0 else nn.Identity()
        self.lora_a = nn.Parameter(torch.empty(self.rank, in_f))
        self.lora_b = nn.Parameter(torch.zeros(out_f, self.rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5.0))

    def forward(self, x: Any) -> Any:
        base_out = self.base(x)
        x_d = self.drop(x).to(dtype=self.lora_a.dtype)
        delta = F.linear(F.linear(x_d, self.lora_a), self.lora_b) * self.scaling
        return base_out + delta.to(dtype=base_out.dtype)


class LoRAQKVLinear(_BaseModule):  # type: ignore[misc]
    """Wraps a fused ``nn.Linear(D, 3*D)`` QKV projection (timm DINOv2) with LoRA on Q & V."""

    def __init__(
        self,
        base_linear: Any,
        rank: int = 4,
        alpha: float = 8.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False
        in_features = int(base_linear.in_features)
        out_features = int(base_linear.out_features)
        if out_features != 3 * in_features:
            raise ValueError(f"Expected fused QKV Linear (D -> 3*D), got ({in_features} -> {out_features}).")
        self.dim = in_features
        self.rank = int(rank)
        self.scaling = float(alpha) / max(1, self.rank)
        self.drop = nn.Dropout(p=float(dropout)) if dropout > 0.0 else nn.Identity()

        self.lora_a_q = nn.Parameter(torch.empty(self.rank, self.dim))
        self.lora_b_q = nn.Parameter(torch.zeros(self.dim, self.rank))
        self.lora_a_v = nn.Parameter(torch.empty(self.rank, self.dim))
        self.lora_b_v = nn.Parameter(torch.zeros(self.dim, self.rank))
        nn.init.kaiming_uniform_(self.lora_a_q, a=math.sqrt(5.0))
        nn.init.kaiming_uniform_(self.lora_a_v, a=math.sqrt(5.0))

    def forward(self, x: Any) -> Any:
        base_out = self.base(x)
        x_d = self.drop(x).to(self.lora_a_q.dtype)
        dq = F.linear(F.linear(x_d, self.lora_a_q), self.lora_b_q) * self.scaling
        dv = F.linear(F.linear(x_d, self.lora_a_v), self.lora_b_v) * self.scaling
        zeros_k = torch.zeros_like(dq)
        delta = torch.cat([dq, zeros_k, dv], dim=-1).to(base_out.dtype)
        return base_out + delta


class LoRAInProjParametrization(_BaseModule):  # type: ignore[misc]
    """PyTorch parametrization adding low-rank Q & V updates to any fused ``(3*D, D)`` ``in_proj_weight``.

    Works natively on BOTH ``open_clip.transformer.Attention`` (open-clip-torch >= 2.26 / 3.x)
    AND ``nn.MultiheadAttention`` without overriding ``forward()``, return conventions,
    ``batch_first``, FlashAttention/SDPA, or ``torch.amp.autocast(bfloat16)``.
    """

    def __init__(self, dim: int, rank: int = 4, alpha: float = 8.0) -> None:
        super().__init__()
        self.dim = int(dim)
        self.rank = int(rank)
        self.scaling = float(alpha) / max(1, self.rank)
        self.lora_a_q = nn.Parameter(torch.empty(self.rank, self.dim))
        self.lora_b_q = nn.Parameter(torch.zeros(self.dim, self.rank))
        self.lora_a_v = nn.Parameter(torch.empty(self.rank, self.dim))
        self.lora_b_v = nn.Parameter(torch.zeros(self.dim, self.rank))
        nn.init.kaiming_uniform_(self.lora_a_q, a=math.sqrt(5.0))
        nn.init.kaiming_uniform_(self.lora_a_v, a=math.sqrt(5.0))

    def forward(self, weight: Any) -> Any:
        dev, dt = weight.device, weight.dtype
        dq = (self.lora_b_q.to(device=dev, dtype=dt) @ self.lora_a_q.to(device=dev, dtype=dt)) * self.scaling
        dv = (self.lora_b_v.to(device=dev, dtype=dt) @ self.lora_a_v.to(device=dev, dtype=dt)) * self.scaling
        zeros_k = torch.zeros_like(dq)
        return weight + torch.cat([dq, zeros_k, dv], dim=0)


class LoRAWeightParametrization(_BaseModule):  # type: ignore[misc]
    """PyTorch parametrization adding low-rank ``(B @ A) * scaling`` to a single ``(out_f, in_f)`` weight."""

    def __init__(self, out_features: int, in_features: int, rank: int = 4, alpha: float = 8.0) -> None:
        super().__init__()
        self.out_features = int(out_features)
        self.in_features = int(in_features)
        self.rank = int(rank)
        self.scaling = float(alpha) / max(1, self.rank)
        self.lora_a = nn.Parameter(torch.empty(self.rank, self.in_features))
        self.lora_b = nn.Parameter(torch.zeros(self.out_features, self.rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5.0))

    def forward(self, weight: Any) -> Any:
        dev, dt = weight.device, weight.dtype
        delta = (self.lora_b.to(device=dev, dtype=dt) @ self.lora_a.to(device=dev, dtype=dt)) * self.scaling
        return weight + delta


def inject_lora_qv_into_backbone(
    backbone_wrapper: Any,
    rank: int = 4,
    alpha: float = 8.0,
    dropout: float = 0.05,
) -> int:
    """Inject LoRA Q/V adapters into every ViT attention block of a ``VisionBackboneWrapper``.

    Supports all ViT attention implementations automatically:
      1) ``open_clip`` 3.x ``Attention`` & 2.x ``nn.MultiheadAttention`` (fused ``in_proj_weight`` ``(3*D, D)``)
      2) ``open_clip`` separate ``q_proj_weight`` & ``v_proj_weight`` parameters
      3) ``timm`` DINOv2 / ViT (fused ``attn.qkv`` ``nn.Linear(D, 3*D)``)
      4) HuggingFace CLIP (``q_proj`` & ``v_proj``) and HuggingFace DINOv2 (``query`` & ``value``)
    """
    backbone_wrapper.freeze_all()
    # VisionBackboneWrapper exposes `.encoder` (fall back to `.model` only for generic mocks).
    model = getattr(backbone_wrapper, "encoder", getattr(backbone_wrapper, "model", backbone_wrapper))
    parametrize = torch.nn.utils.parametrize
    n_injected = 0

    for mod_name, mod in list(model.named_modules()):
        if "parametrizations" in mod_name or isinstance(
            mod, (LoRALinear, LoRAQKVLinear, LoRAInProjParametrization, LoRAWeightParametrization)
        ):
            continue

        # 1) Fused in_proj_weight (3*D, D): open_clip 3.x Attention, open_clip 2.x nn.MultiheadAttention, etc.
        raw_params = getattr(mod, "_parameters", {})
        in_proj_w = raw_params.get("in_proj_weight", None)
        if in_proj_w is not None and in_proj_w.ndim == 2 and in_proj_w.shape[0] == 3 * in_proj_w.shape[1]:
            dim = int(in_proj_w.shape[1])
            p_mod = LoRAInProjParametrization(dim=dim, rank=rank, alpha=alpha).to(
                device=in_proj_w.device, dtype=torch.float32
            )
            parametrize.register_parametrization(mod, "in_proj_weight", p_mod)
            n_injected += 1
            continue

        # 2) Separate q_proj_weight & v_proj_weight Parameter tensors (open_clip cross/split Attention)
        qw = raw_params.get("q_proj_weight", None)
        vw = raw_params.get("v_proj_weight", None)
        if qw is not None and vw is not None and qw.ndim == 2 and vw.ndim == 2:
            pq = LoRAWeightParametrization(qw.shape[0], qw.shape[1], rank=rank, alpha=alpha).to(
                device=qw.device, dtype=torch.float32
            )
            pv = LoRAWeightParametrization(vw.shape[0], vw.shape[1], rank=rank, alpha=alpha).to(
                device=vw.device, dtype=torch.float32
            )
            parametrize.register_parametrization(mod, "q_proj_weight", pq)
            parametrize.register_parametrization(mod, "v_proj_weight", pv)
            n_injected += 1
            continue

        # 3) timm-style fused Linear `qkv` (D -> 3*D)
        qkv = getattr(mod, "qkv", None)
        if isinstance(qkv, nn.Linear) and int(qkv.out_features) == 3 * int(qkv.in_features):
            mod.qkv = LoRAQKVLinear(qkv, rank=rank, alpha=alpha, dropout=dropout).to(
                device=qkv.weight.device, dtype=torch.float32
            )
            n_injected += 1
            continue

        # 4) HuggingFace CLIP (`q_proj`, `v_proj`) or DINOv2 (`query`, `value`) separate nn.Linear projections
        q_lin = getattr(mod, "q_proj", None)
        v_lin = getattr(mod, "v_proj", None)
        if isinstance(q_lin, nn.Linear) and isinstance(v_lin, nn.Linear):
            mod.q_proj = LoRALinear(q_lin, rank=rank, alpha=alpha, dropout=dropout).to(
                device=q_lin.weight.device, dtype=torch.float32
            )
            mod.v_proj = LoRALinear(v_lin, rank=rank, alpha=alpha, dropout=dropout).to(
                device=v_lin.weight.device, dtype=torch.float32
            )
            n_injected += 1
            continue

        q_hf = getattr(mod, "query", None)
        v_hf = getattr(mod, "value", None)
        if isinstance(q_hf, nn.Linear) and isinstance(v_hf, nn.Linear):
            mod.query = LoRALinear(q_hf, rank=rank, alpha=alpha, dropout=dropout).to(
                device=q_hf.weight.device, dtype=torch.float32
            )
            mod.value = LoRALinear(v_hf, rank=rank, alpha=alpha, dropout=dropout).to(
                device=v_hf.weight.device, dtype=torch.float32
            )
            n_injected += 1
            continue

    if n_injected == 0:
        sample_mods = [(n, type(m).__name__, list(getattr(m, "_parameters", {}).keys())) for n, m in list(model.named_modules())[:20]]
        raise RuntimeError(
            f"Could not find supported ViT attention modules to inject LoRA Q/V in {type(model).__name__}. "
            f"Sample modules: {sample_mods[:8]}"
        )
    return n_injected


class LoRAAttentionGenDClassifier(_BaseModule):  # type: ignore[misc]
    """GenD hyperspherical classifier using LoRA Q/V Attention PEFT (~0.13% params) instead of LN-only."""

    def __init__(
        self,
        backbone: Any,
        num_classes: int = 2,
        rank: int = 4,
        alpha: float = 8.0,
        dropout: float = 0.05,
        l2_normalize: bool = True,
        logit_scale_init: float | None = 10.0,
    ) -> None:
        if not HAS_TORCH:
            raise ImportError("LoRAAttentionGenDClassifier requires PyTorch.")
        super().__init__()
        self.ablation = "lora_qv"
        self.backbone = backbone
        self.spec = getattr(backbone, "spec", None)
        self.feature_dim = int(backbone.feature_dim)
        self.num_classes = int(num_classes)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.l2_normalize = bool(l2_normalize)
        self.logit_scale_init = float(logit_scale_init) if logit_scale_init is not None else None

        self.n_lora_blocks = inject_lora_qv_into_backbone(
            self.backbone, rank=self.rank, alpha=self.alpha, dropout=dropout
        )
        self.head = nn.Linear(self.feature_dim, self.num_classes)
        if self.logit_scale_init is not None:
            self.log_logit_scale: Any = nn.Parameter(
                torch.tensor([math.log(self.logit_scale_init)], dtype=torch.float32)
            )
        else:
            self.log_logit_scale = None

    def current_logit_scale(self) -> float:
        if self.log_logit_scale is None:
            return 1.0
        return float(torch.clamp(self.log_logit_scale.detach().float().exp(), 1.0, 50.0).item())

    def set_gradient_checkpointing(self, enabled: bool = True) -> bool:
        if hasattr(self.backbone, "set_gradient_checkpointing"):
            self.backbone.set_gradient_checkpointing(bool(enabled))
            return True
        return False

    def forward(self, x: Any) -> tuple[Any, Any]:
        cls = self.backbone.forward_cls(x)
        dev_type = cls.device.type
        no_autocast = (
            torch.amp.autocast(device_type=dev_type, enabled=False)
            if dev_type in ("cuda", "cpu")
            else contextlib.nullcontext()
        )
        with no_autocast:
            cls_f32 = cls.float()
            embeddings = F.normalize(cls_f32, p=2, dim=-1) if self.l2_normalize else cls_f32
        logits = self.head(embeddings.to(self.head.weight.dtype))
        if self.log_logit_scale is not None:
            scale = torch.clamp(self.log_logit_scale.float().exp(), 1.0, 50.0).to(logits.dtype)
            logits = logits * scale
        return logits, embeddings

    def trainable_parameters(self) -> list[Any]:
        return [p for p in self.parameters() if p.requires_grad]

    def get_trainable_state_dict(self) -> dict[str, Any]:
        return {n: p.detach().cpu().clone() for n, p in self.named_parameters() if p.requires_grad}

    def load_trainable_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        trainable = {n: p for n, p in self.named_parameters() if p.requires_grad}
        if set(trainable.keys()) != set(state_dict.keys()):
            raise ValueError(
                f"LoRA trainable state_dict key mismatch: expected {len(trainable)}, got {len(state_dict)}."
            )
        with torch.no_grad():
            for n, p in trainable.items():
                src = state_dict[n]
                t = src if isinstance(src, torch.Tensor) else torch.as_tensor(src)
                p.copy_(t.to(device=p.device, dtype=p.dtype))

    def parameter_summary(self) -> dict[str, Any]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        lora_p = sum(p.numel() for n, p in self.named_parameters() if p.requires_grad and "lora_" in n)
        head_p = sum(p.numel() for p in self.head.parameters())
        return {
            "total_params": int(total),
            "trainable_params": int(trainable),
            "trainable_pct": round(100.0 * trainable / max(total, 1), 6),
            "lora_params": int(lora_p),
            "head_params": int(head_p),
            "n_lora_blocks": int(self.n_lora_blocks),
            "lora_rank": int(self.rank),
            "lora_alpha": float(self.alpha),
            "ablation": "lora_qv",
            "l2_normalize": bool(self.l2_normalize),
            "logit_scale_init": self.logit_scale_init,
            "logit_scale": self.current_logit_scale(),
        }


class DummyCPULoRAGenDModel:
    """Pure-NumPy deterministic mock of LoRA-Attention Q/V GenD for local CPU unit tests."""

    def __init__(
        self,
        num_classes: int = 2,
        rank: int = 4,
        alpha: float = 8.0,
        logit_scale_init: float | None = 10.0,
        seed: int = 42,
    ) -> None:
        self.ablation = "lora_qv"
        self.backbone = DummyCPUBackbone(seed=seed)
        self.spec = self.backbone.spec
        self.feature_dim = int(self.backbone.feature_dim)
        self.num_classes = int(num_classes)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / max(1, self.rank)
        self.l2_normalize = True
        self.logit_scale_init = float(logit_scale_init) if logit_scale_init is not None else None

        rng = np.random.default_rng(int(seed) + 2026)
        self.lora_a = rng.normal(0.0, 0.05, size=(self.rank, self.feature_dim)).astype(np.float32)
        self.lora_b = np.zeros((self.feature_dim, self.rank), dtype=np.float32)
        self.head_weight = rng.normal(0.0, 0.05, size=(self.num_classes, self.feature_dim)).astype(np.float32)
        self.head_bias = np.zeros((self.num_classes,), dtype=np.float32)
        self.log_logit_scale = (
            np.array([math.log(self.logit_scale_init)], dtype=np.float32)
            if self.logit_scale_init is not None
            else None
        )

    def current_logit_scale(self) -> float:
        if self.log_logit_scale is None:
            return 1.0
        return float(np.clip(np.exp(float(self.log_logit_scale[0])), 1.0, 50.0))

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        base = self.backbone.extract_features(x, l2_normalize=False).astype(np.float32)
        delta = ((base @ self.lora_a.T) @ self.lora_b.T) * self.scaling
        adapted = base + delta
        norms = np.linalg.norm(adapted, axis=-1, keepdims=True)
        emb = adapted / np.maximum(norms, 1e-12)
        logits = (emb @ self.head_weight.T + self.head_bias[None, :]) * self.current_logit_scale()
        return logits.astype(np.float32), emb.astype(np.float32)

    def forward_patch_tokens(
        self,
        x: np.ndarray,
        layers: Sequence[int] = (6, 12, 18, 24),
        grid_size: int = 16,
    ) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """Deterministic synthetic multi-layer spatial tokens matching DummyCPUGenDModel for CPU tests."""
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[None, ...]
        bsz, _, h, w = arr.shape
        _, cls_final = self.forward(arr)
        ph, pw = max(1, h // grid_size), max(1, w // grid_size)
        patches_img = arr[:, :, : ph * grid_size, : pw * grid_size].reshape(
            bsz, 3, grid_size, ph, grid_size, pw
        ).mean(axis=(3, 5))  # (B, 3, G, G)
        patch_flat = patches_img.transpose(0, 2, 3, 1).reshape(bsz, grid_size * grid_size, 3)
        rng = np.random.default_rng(1337)
        proj = rng.normal(0.0, 0.2, size=(3, self.feature_dim)).astype(np.float32)
        base_pat = patch_flat @ proj  # (B, P, D)
        out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for l_idx in layers:
            depth_w = float(l_idx) / 24.0
            pat = (1.0 - 0.3 * depth_w) * base_pat + (0.3 * depth_w) * cls_final[:, None, :]
            delta = ((pat @ self.lora_a.T) @ self.lora_b.T) * self.scaling
            out[int(l_idx)] = (cls_final.astype(np.float32), (pat + delta).astype(np.float32))
        return out

    def train_step_numpy(
        self,
        x: np.ndarray,
        y: np.ndarray,
        lr: float = 3e-4,
        alpha_align: float = 0.1,
        beta_uniform: float = 0.5,
        uniform_t: float = 2.0,
    ) -> dict[str, float]:
        base = self.backbone.extract_features(x, l2_normalize=False).astype(np.float32)
        h_a = base @ self.lora_a.T  # (B, r)
        adapted = base + (h_a @ self.lora_b.T) * self.scaling
        norms = np.maximum(np.linalg.norm(adapted, axis=-1, keepdims=True), 1e-12)
        emb = adapted / norms
        scale = self.current_logit_scale()
        logits = (emb @ self.head_weight.T + self.head_bias[None, :]) * scale
        loss_d = compute_gend_loss_numpy(
            logits, emb, y, alpha_align=alpha_align, beta_uniform=beta_uniform, uniform_t=uniform_t
        )
        shifted = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
        y_arr = np.asarray(y, dtype=np.int64).ravel()
        n = max(1, len(y_arr))
        grad_logits = probs.copy()
        grad_logits[np.arange(n), y_arr] -= 1.0
        grad_logits /= float(n)

        grad_raw = grad_logits * scale
        self.head_weight -= float(lr) * (grad_raw.T @ emb).astype(np.float32)
        self.head_bias -= float(lr) * grad_raw.sum(axis=0).astype(np.float32)

        grad_emb = grad_raw @ self.head_weight
        dot = np.sum(grad_emb * emb, axis=-1, keepdims=True)
        grad_adapted = (grad_emb - emb * dot) / norms
        grad_b = (grad_adapted.T @ h_a) * self.scaling
        grad_a = ((grad_adapted @ self.lora_b).T @ base) * self.scaling
        self.lora_b -= float(lr) * grad_b.astype(np.float32)
        self.lora_a -= float(lr) * grad_a.astype(np.float32)
        return loss_d

    def get_trainable_state_dict(self) -> dict[str, np.ndarray]:
        sd = {
            "lora_a": self.lora_a.copy(),
            "lora_b": self.lora_b.copy(),
            "head.weight": self.head_weight.copy(),
            "head.bias": self.head_bias.copy(),
        }
        if self.log_logit_scale is not None:
            sd["log_logit_scale"] = self.log_logit_scale.copy()
        return sd

    def load_trainable_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        self.lora_a = np.asarray(state_dict["lora_a"], dtype=np.float32).copy()
        self.lora_b = np.asarray(state_dict["lora_b"], dtype=np.float32).copy()
        self.head_weight = np.asarray(state_dict["head.weight"], dtype=np.float32).copy()
        self.head_bias = np.asarray(state_dict["head.bias"], dtype=np.float32).copy()
        if "log_logit_scale" in state_dict:
            self.log_logit_scale = np.asarray(state_dict["log_logit_scale"], dtype=np.float32).copy()

    def parameter_summary(self) -> dict[str, Any]:
        # Realistic ViT-L/14 (24 blocks x Q,V x A,B x 1024 x r) LoRA parameter count (~0.13% at r=4)
        lora_p = 24 * 2 * 2 * 1024 * self.rank
        head_p = self.num_classes * 1024 + self.num_classes
        extra = 1 if self.log_logit_scale is not None else 0
        trainable = lora_p + head_p + extra
        total = _VIT_L14_BACKBONE_PARAMS + trainable
        return {
            "total_params": int(total),
            "trainable_params": int(trainable),
            "trainable_pct": round(100.0 * trainable / max(total, 1), 6),
            "lora_params": int(lora_p),
            "head_params": int(head_p),
            "n_lora_blocks": 24,
            "lora_rank": int(self.rank),
            "lora_alpha": float(self.alpha),
            "ablation": "lora_qv",
            "l2_normalize": True,
            "logit_scale_init": self.logit_scale_init,
            "logit_scale": self.current_logit_scale(),
        }


def build_lora_gend_model(
    backbone_name: str = "clip_vit_l14",
    rank: int = 4,
    alpha: float = 8.0,
    dropout: float = 0.05,
    logit_scale_init: float | None = 10.0,
    device: str = "auto",
    pretrained: bool = True,
    seed: int = 42,
) -> Any:
    """Construct ``LoRAAttentionGenDClassifier`` (PyTorch) or ``DummyCPULoRAGenDModel`` (CPU mock)."""
    if backbone_name.strip().lower() == "dummy_cpu":
        return DummyCPULoRAGenDModel(
            rank=rank, alpha=alpha, logit_scale_init=logit_scale_init, seed=seed
        )
    bb = load_vision_backbone(backbone_name, device=device, pretrained=pretrained)
    target_dev = next(bb.parameters()).device
    model = LoRAAttentionGenDClassifier(
        backbone=bb,
        num_classes=2,
        rank=rank,
        alpha=alpha,
        dropout=dropout,
        l2_normalize=True,
        logit_scale_init=logit_scale_init,
    )
    return model.to(target_dev)


def _eval_lora_scores(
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
    is_dummy = isinstance(model, DummyCPULoRAGenDModel)
    tfm = build_gend_eval_transform(
        image_size=image_size, face_crop=face_crop, crop_margin=crop_margin, degradation=degradation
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
        ys, ss = [], []
        for start in range(0, len(ds), max(1, batch_size)):
            items = [ds[i] for i in range(start, min(len(ds), start + batch_size))]
            x_np = np.stack([it["image"] for it in items], axis=0).astype(np.float32)
            y_np = np.asarray([int(it["label"]) for it in items], dtype=np.int64)
            logits, _ = model.forward(x_np)
            ys.append(y_np)
            ss.append(logits_to_fake_scores(logits))
        return np.concatenate(ys, axis=0), np.concatenate(ss, axis=0)

    from deepfake_gen.step01_data_preparation.s04_pytorch_dataset_and_paired_batch_sampler import (
        build_dataloader,
    )

    model.eval()
    dev = precision["device"]
    amp_enabled = bool(precision["amp_enabled"] and dev.startswith("cuda"))
    amp_dtype = torch.bfloat16 if precision["dtype"] == "bfloat16" else torch.float16
    loader = build_dataloader(
        ds, batch_size=max(1, batch_size), shuffle=False, paired=False, drop_last=False, num_workers=0, pin_memory=dev.startswith("cuda")
    )
    ys_t, ss_t = [], []
    with torch.no_grad():
        for batch in loader:
            imgs = batch["image"].to(device=dev, non_blocking=dev.startswith("cuda"))
            lbls = batch["label"].cpu().numpy().astype(np.int64)
            with (
                torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=True)
                if amp_enabled
                else contextlib.nullcontext()
            ):
                logits, _ = model(imgs)
            ys_t.append(lbls)
            ss_t.append(logits_to_fake_scores(logits.detach().float().cpu().numpy()))
    return np.concatenate(ys_t, axis=0), np.concatenate(ss_t, axis=0)


def train_and_eval_lora_gend_fold(
    manifest_path: str | Path,
    output_dir: str | Path,
    backbone: str = "clip_vit_l14",
    protocol: Literal["cross_family", "nested_loao", "one_to_five"] = "cross_family",
    fold_name: str = "warping_to_latent",
    root_dir: str | Path | None = None,
    datasets_config: str | Path = "configs/datasets.yaml",
    rank: int = 4,
    alpha: float = 8.0,
    dropout: float = 0.05,
    epochs: int = 20,
    batch_size: int = 128,
    lr_min: float = 1e-5,
    lr_max: float = 3e-4,
    alpha_align: float = 0.1,
    beta_uniform: float = 0.5,
    logit_scale_init: float = 10.0,
    face_crop: bool = True,
    crop_margin: float = 1.3,
    degradations: Sequence[str] = DEFAULT_DEGRADATIONS,
    device: str = "auto",
    resume: bool = True,
    dry_run: bool = False,
    max_steps: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    """Train & evaluate one LoRA Q/V Attention GenD fold with lightweight resumable checkpoints."""
    seed_everything(seed)
    df = load_manifest(manifest_path)
    fold = resolve_protocol_fold(protocol, fold_name=fold_name, datasets_config=datasets_config)
    splits = apply_protocol_fold(df, fold, real_policy="matched_attack")
    train_df, val_df, test_df = splits["train"], splits["val"], splits["test"]
    if dry_run:
        cap = min(32, max(8, max_steps * 8))
        train_df = train_df.iloc[select_stratified_indices(train_df["label"].to_numpy(int), cap, seed)].reset_index(drop=True)
        val_df = val_df.iloc[select_stratified_indices(val_df["label"].to_numpy(int), cap, seed + 1)].reset_index(drop=True)
        test_df = test_df.iloc[select_stratified_indices(test_df["label"].to_numpy(int), cap, seed + 2)].reset_index(drop=True)

    spec = get_backbone_spec(backbone)
    precision = resolve_training_precision(
        device=device, requested_dtype="auto", effective_batch_size=batch_size, t4_micro_batch_size=64
    )
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / "best_crossgen.pt"
    eff_epochs = 1 if dry_run else int(epochs)

    model = build_lora_gend_model(
        backbone_name=backbone,
        rank=rank,
        alpha=alpha,
        dropout=dropout,
        logit_scale_init=logit_scale_init,
        device=precision["device"],
        pretrained=(not dry_run),
        seed=seed,
    )
    is_dummy = isinstance(model, DummyCPULoRAGenDModel)

    resumed_lora = False
    if resume and best_ckpt.is_file():
        try:
            payload = load_lightweight_checkpoint(best_ckpt, map_location=precision["device"])
            meta = dict(payload.get("metadata", {}))
            if (
                str(meta.get("backbone", backbone)) != str(backbone)
                or str(meta.get("ablation", "lora_qv")) != "lora_qv"
                or int(meta.get("lora_rank", rank)) != int(rank)
                or bool(meta.get("face_crop", face_crop)) != bool(face_crop)
                or (meta.get("logit_scale_init") is None) != (logit_scale_init is None)
            ):
                raise ValueError("LoRA checkpoint metadata mismatch")
            model.load_trainable_state_dict(_extract_state_dict_from_ckpt(payload))
            thr_val = float(meta["thr_val"])
            best_val_auroc = float(meta["val_AUROC"])
            best_val_eer = float(meta["val_D_EER_pct"])
            resumed_lora = True
            print(
                f"  [LoRA Q/V RESUME] Reusing {best_ckpt} (val_AUROC={best_val_auroc:.4f}, val_D-EER={best_val_eer:.2f}%)",
                flush=True,
            )
        except Exception as exc:
            print(
                f"  [LoRA Q/V RESUME RESET] Ignoring stale/incompatible {best_ckpt} ({type(exc).__name__}: {exc}) -> retraining.",
                flush=True,
            )
            best_ckpt.unlink(missing_ok=True)
            resumed_lora = False

    if not resumed_lora:
        train_tfm = build_gend_train_transform(
            image_size=spec.image_size, face_crop=face_crop, crop_margin=crop_margin, seed=seed
        )
        train_ds = HQReenactDataset(
            manifest=train_df,
            root_dir=root_dir,
            transform=train_tfm,
            output_format="numpy" if is_dummy else "torch",
            norm_mean=spec.mean,
            norm_std=spec.std,
        )
        scheduler = CosineCyclicLRScheduler(lr_min=lr_min, lr_max=lr_max, warmup_epochs=1, decay_epochs=9, cycles=2)
        best_val_auroc = -1.0
        best_val_eer = 100.0
        thr_val = 0.0

        if is_dummy:
            rng = np.random.default_rng(seed)
            for ep in range(1, eff_epochs + 1):
                order = rng.permutation(len(train_ds))
                steps = 0
                for start in range(0, len(order), min(16, len(order))):
                    idx_b = order[start : start + min(16, len(order))]
                    items = [train_ds[int(i)] for i in idx_b]
                    x_b = np.stack([it["image"] for it in items], axis=0).astype(np.float32)
                    y_b = np.asarray([int(it["label"]) for it in items], dtype=np.int64)
                    model.train_step_numpy(x_b, y_b, lr=lr_max, alpha_align=alpha_align, beta_uniform=beta_uniform)
                    steps += 1
                    if dry_run and steps >= max_steps:
                        break
                y_va, s_va = _eval_lora_scores(model, val_df, root_dir, spec, spec.image_size, face_crop, crop_margin, "clean", 32, precision)
                v_eer, v_thr = calibrate_eer_threshold(y_va, s_va)
                v_m = compute_detection_metrics(y_va, s_va, threshold=v_thr)
                if float(v_m["AUROC"]) >= best_val_auroc:
                    best_val_auroc = float(v_m["AUROC"])
                    best_val_eer = float(v_eer)
                    thr_val = float(v_thr)
                    save_lightweight_checkpoint(
                        best_ckpt,
                        model,
                        metadata={
                            "backbone": backbone,
                            "ablation": "lora_qv",
                            "protocol": protocol,
                            "fold_name": fold.fold_name,
                            "face_crop": face_crop,
                            "crop_margin": crop_margin,
                            "image_size": spec.image_size,
                            "lora_rank": rank,
                            "lora_alpha": alpha,
                            "logit_scale_init": logit_scale_init,
                            "thr_val": thr_val,
                            "val_AUROC": best_val_auroc,
                            "val_D_EER_pct": best_val_eer,
                        },
                    )
        else:
            from deepfake_gen.step01_data_preparation.s04_pytorch_dataset_and_paired_batch_sampler import (
                build_dataloader,
            )

            dev = precision["device"]
            amp_enabled = bool(precision["amp_enabled"] and dev.startswith("cuda"))
            amp_dtype = torch.bfloat16 if precision["dtype"] == "bfloat16" else torch.float16
            use_scaler = bool(amp_enabled and amp_dtype == torch.float16)
            scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
            criterion = GenDLoss(alpha_align=alpha_align, beta_uniform=beta_uniform, uniform_t=2.0)
            lora_params = model.trainable_parameters()
            optimizer = torch.optim.AdamW(lora_params, lr=lr_max, weight_decay=0.0)

            # Cap LoRA micro-batch (64 on >=18GB L4/A100, 32 on <=16GB T4) with gradient accumulation
            # to keep effective batch_size=128 while halving peak ViT-L/14 activation VRAM (~22GB -> ~11GB).
            lora_micro_cap = 64
            if dev.startswith("cuda") and torch.cuda.is_available():
                total_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0**3)
                if total_gb < 18.0:
                    lora_micro_cap = 32
            micro_bs = max(2, min(int(precision["micro_batch_size"]), lora_micro_cap, len(train_ds)))
            grad_accum_steps = 1 if dry_run else max(1, math.ceil(int(batch_size) / float(micro_bs)))
            print(
                f"  [LoRA Q/V r={rank} | {fold.fold_name}] micro_bs={micro_bs} x accum={grad_accum_steps} "
                f"(eff_bs={micro_bs * grad_accum_steps}) | dtype={precision['dtype']} | "
                f"trainable={model.parameter_summary()['trainable_pct']:.4f}%",
                flush=True,
            )

            loader = build_dataloader(
                train_ds,
                batch_size=micro_bs,
                shuffle=True,
                paired=False,
                drop_last=False,
                num_workers=2 if dev.startswith("cuda") else 0,
                pin_memory=dev.startswith("cuda"),
                seed=seed,
            )
            for ep in range(1, eff_epochs + 1):
                model.train()
                lr_ep = scheduler.lr_at_epoch(ep - 1)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_ep
                optimizer.zero_grad(set_to_none=True)
                total_batches = min(len(loader), max_steps) if (dry_run and max_steps > 0) else len(loader)
                steps = 0
                for b_idx, batch in enumerate(loader):
                    if dry_run and max_steps > 0 and b_idx >= max_steps:
                        break
                    imgs = batch["image"].to(device=dev, non_blocking=dev.startswith("cuda"))
                    lbls = batch["label"].long().to(device=dev, non_blocking=dev.startswith("cuda"))
                    with (
                        torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=True)
                        if amp_enabled
                        else contextlib.nullcontext()
                    ):
                        logits, emb = model(imgs)
                    loss, _ = criterion(logits.float(), emb.float(), lbls)
                    scaled_loss = loss / float(grad_accum_steps)
                    if use_scaler:
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()

                    is_boundary = ((b_idx + 1) % grad_accum_steps == 0) or ((b_idx + 1) >= total_batches)
                    if is_boundary:
                        if use_scaler:
                            scaler.unscale_(optimizer)
                            torch.nn.utils.clip_grad_norm_(lora_params, max_norm=1.0)
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            torch.nn.utils.clip_grad_norm_(lora_params, max_norm=1.0)
                            optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                    steps += 1
                y_va, s_va = _eval_lora_scores(model, val_df, root_dir, spec, spec.image_size, face_crop, crop_margin, "clean", 64, precision)
                v_eer, v_thr = calibrate_eer_threshold(y_va, s_va)
                v_m = compute_detection_metrics(y_va, s_va, threshold=v_thr)
                is_best = float(v_m["AUROC"]) >= best_val_auroc
                print(
                    f"  [LoRA Q/V r={rank} | {fold.fold_name}] Epoch {ep:02d}/{eff_epochs:02d} | "
                    f"lr={lr_ep:.2e} | val_AUROC={float(v_m['AUROC']):.4f} | val_D-EER={float(v_eer):.2f}%{' *BEST*' if is_best else ''}",
                    flush=True,
                )
                if is_best:
                    best_val_auroc = float(v_m["AUROC"])
                    best_val_eer = float(v_eer)
                    thr_val = float(v_thr)
                    save_lightweight_checkpoint(
                        best_ckpt,
                        model,
                        metadata={
                            "backbone": backbone,
                            "ablation": "lora_qv",
                            "protocol": protocol,
                            "fold_name": fold.fold_name,
                            "face_crop": face_crop,
                            "crop_margin": crop_margin,
                            "image_size": spec.image_size,
                            "lora_rank": rank,
                            "lora_alpha": alpha,
                            "logit_scale_init": logit_scale_init,
                            "thr_val": thr_val,
                            "val_AUROC": best_val_auroc,
                            "val_D_EER_pct": best_val_eer,
                        },
                    )
        payload = load_lightweight_checkpoint(best_ckpt, map_location=precision["device"])
        model.load_trainable_state_dict(_extract_state_dict_from_ckpt(payload))

    deg_list = list(degradations) if not dry_run else list(degradations)[:2]
    if "clean" not in deg_list:
        deg_list = ["clean"] + deg_list

    param_summary = model.parameter_summary()
    test_rows, deg_rows = [], []
    for deg in deg_list:
        y_te, s_te = _eval_lora_scores(model, test_df, root_dir, spec, spec.image_size, face_crop, crop_margin, deg, 64, precision)
        m_te = compute_detection_metrics(y_te, s_te, threshold=thr_val)
        row = {
            "ablation_id": "O1_lora_qv_gend",
            "stage": "Step 6 Optimization (LoRA Q/V)",
            "setup": f"O1: LoRA Q/V (r={rank}) + L2+UA",
            "backbone": backbone,
            "ablation": "lora_qv",
            "protocol": protocol,
            "fold_name": fold.fold_name,
            "train_attacks": ",".join(fold.train_attacks),
            "val_attacks": ",".join(fold.val_attacks),
            "test_attack": ",".join(fold.test_attacks),
            "is_unseen": True,
            "face_crop": face_crop,
            "use_augmentations": True,
            "degradation": deg,
            "n_test": int(len(test_df)),
            **m_te,
            "val_AUROC": best_val_auroc,
            "val_D_EER_pct": best_val_eer,
            "thr_val": thr_val,
            "trainable_pct": param_summary["trainable_pct"],
            "checkpoint": best_ckpt.as_posix(),
        }
        deg_rows.append(row)
        if deg == "clean":
            test_rows.append(row)

    del model
    gc.collect()
    if HAS_TORCH and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"test_rows": test_rows, "deg_rows": deg_rows, "checkpoint": best_ckpt, "param_summary": param_summary}


# ==============================================================================
# 2. Controlled 1-Variable-at-a-Time Ablation Ladder Runner
# ==============================================================================


def run_controlled_ablation_ladder(
    manifest: str | Path,
    output_dir: str | Path,
    backbone: str = "clip_vit_l14",
    protocol: Literal["cross_family", "nested_loao", "one_to_five"] = "cross_family",
    folds: Sequence[str] = ("warping_to_latent", "latent_to_warping"),
    ablation_ids: Sequence[str] | None = None,
    root_dir: str | Path | None = None,
    datasets_config: str | Path = "configs/datasets.yaml",
    epochs: int = 20,
    fft_epochs: int = 6,
    batch_size: int = 128,
    lr_max: float = 3e-4,
    fft_lr_max: float = 1e-5,
    lora_rank: int = 4,
    lora_alpha: float = 8.0,
    degradations: Sequence[str] = DEFAULT_DEGRADATIONS,
    device: str = "auto",
    resume: bool = True,
    dry_run: bool = False,
    max_steps: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    """Run all controlled ablations (A2, A3, A4-raw, O1-LoRA, NC-FFT) on identical zero-leakage folds."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    default_ladder = [
        {"id": "A2_frozen_lp_crop_aug", "ablation": "linear_probe", "face_crop": True, "use_augmentations": True, "logit_scale_init": None, "setup": "A2: Frozen LP (face_crop + aug)"},
        {"id": "A3_ln_ce_only", "ablation": "ln_ce_only", "face_crop": True, "use_augmentations": True, "logit_scale_init": None, "setup": "A3: LN-Only + CE (no L2/UA)"},
        {"id": "A4_full_gend_raw", "ablation": "full_gend", "face_crop": False, "use_augmentations": False, "logit_scale_init": 10.0, "setup": "A4-raw: Full GenD (raw 256, no aug)"},
        {"id": "O1_lora_qv_gend", "ablation": "lora_qv", "face_crop": True, "use_augmentations": True, "logit_scale_init": 10.0, "setup": f"O1: LoRA Q/V (r={lora_rank}) + L2+UA"},
        {"id": "NC_fft_neg_control", "ablation": "fft_neg_control", "face_crop": True, "use_augmentations": True, "logit_scale_init": None, "setup": "NC: Full Fine-Tuning (neg control)"},
    ]
    if ablation_ids is not None:
        keep = set(ablation_ids)
        ladder = [item for item in default_ladder if item["id"] in keep]
    else:
        ladder = default_ladder

    all_test_rows: list[dict[str, Any]] = []
    all_deg_rows: list[dict[str, Any]] = []

    for item in ladder:
        aid = item["id"]
        abl = item["ablation"]
        fc = bool(item["face_crop"])
        use_aug = bool(item["use_augmentations"])
        ls_init = item["logit_scale_init"]

        for fld in folds:
            print(
                f"\n--- [Step 6.2 Ablation {aid} ({abl}) | backbone={backbone} | fold={fld} | "
                f"face_crop={fc} | aug={use_aug} | logit_scale={ls_init}] ---",
                flush=True,
            )
            ckpt_dir = out_dir / "checkpoints" / aid / backbone / protocol / fld
            if abl == "lora_qv":
                r_lora = train_and_eval_lora_gend_fold(
                    manifest_path=manifest,
                    output_dir=ckpt_dir,
                    backbone=backbone,
                    protocol=protocol,
                    fold_name=fld,
                    root_dir=root_dir,
                    datasets_config=datasets_config,
                    rank=lora_rank,
                    alpha=lora_alpha,
                    epochs=epochs,
                    batch_size=batch_size,
                    lr_max=lr_max,
                    logit_scale_init=float(ls_init or 10.0),
                    face_crop=fc,
                    degradations=degradations,
                    device=device,
                    resume=resume,
                    dry_run=dry_run,
                    max_steps=max_steps,
                    seed=seed,
                )
                all_test_rows.extend(r_lora["test_rows"])
                all_deg_rows.extend(r_lora["deg_rows"])
            else:
                eff_ep = 1 if dry_run else (fft_epochs if abl == "fft_neg_control" else epochs)
                eff_lr = fft_lr_max if abl == "fft_neg_control" else lr_max
                eff_lr_min = (fft_lr_max * 0.1) if abl == "fft_neg_control" else None
                eff_bs = min(batch_size, 16) if abl == "fft_neg_control" else batch_size
                t_res = train_gend_fold(
                    manifest_path=manifest,
                    output_dir=ckpt_dir,
                    backbone=backbone,
                    ablation=abl,
                    protocol=protocol,
                    fold_name=fld,
                    root_dir=root_dir,
                    datasets_config=datasets_config,
                    epochs=eff_ep,
                    batch_size=eff_bs,
                    lr_min=eff_lr_min,
                    lr_max=eff_lr,
                    logit_scale_init=ls_init,
                    face_crop=fc,
                    use_augmentations=use_aug,
                    device=device,
                    resume=resume,
                    dry_run=dry_run,
                    max_steps=max_steps,
                    seed=seed,
                )
                deg_eval = list(degradations) if not dry_run else list(degradations)[:2]
                if "clean" not in deg_eval:
                    deg_eval = ["clean"] + deg_eval
                ckpt_best = ckpt_dir / "best_crossgen.pt"
                eval_cache_p = ckpt_dir / "step06_eval_cache.json"
                ckpt_sig = [int(ckpt_best.stat().st_size), int(ckpt_best.stat().st_mtime)] if ckpt_best.is_file() else []
                cached_ev: dict[str, Any] | None = None
                if resume and (not dry_run) and eval_cache_p.is_file() and ckpt_sig:
                    try:
                        c_obj = json.loads(eval_cache_p.read_text(encoding="utf-8"))
                        if c_obj.get("ckpt_sig") == ckpt_sig and c_obj.get("degradations") == deg_eval:
                            cached_ev = c_obj
                            print(f"  [Step 6.2 EVAL RESUME] Reusing cached degradation metrics for {aid}/{fld}.", flush=True)
                    except Exception:
                        cached_ev = None

                if cached_ev is not None:
                    ev = {"test_rows": cached_ev["test_rows"], "degradation_rows": cached_ev["degradation_rows"]}
                else:
                    ev = evaluate_gend_checkpoint(
                        checkpoint_path=ckpt_best,
                        manifest=manifest,
                        root_dir=root_dir,
                        datasets_config=datasets_config,
                        degradations=deg_eval,
                        batch_size=64,
                        device=device,
                        dry_run=dry_run,
                        max_batches=2 if dry_run else 0,
                        seed=seed,
                    )
                    if (not dry_run) and ckpt_sig:
                        try:
                            eval_cache_p.write_text(
                                json.dumps(
                                    {
                                        "ckpt_sig": ckpt_sig,
                                        "degradations": deg_eval,
                                        "test_rows": ev["test_rows"],
                                        "degradation_rows": ev["degradation_rows"],
                                    },
                                    indent=2,
                                ),
                                encoding="utf-8",
                            )
                        except OSError:
                            pass
                trainable_pct = t_res["parameter_summary"]["trainable_pct"]
                for r in ev["test_rows"]:
                    row = dict(r)
                    row["ablation_id"] = aid
                    row["stage"] = "Step 6 Controlled Ablation"
                    row["setup"] = item["setup"]
                    row["face_crop"] = fc
                    row["use_augmentations"] = use_aug
                    row["trainable_pct"] = trainable_pct
                    all_test_rows.append(row)
                for r in ev["degradation_rows"]:
                    row = dict(r)
                    row["ablation_id"] = aid
                    row["stage"] = "Step 6 Controlled Ablation"
                    row["setup"] = item["setup"]
                    row["face_crop"] = fc
                    row["use_augmentations"] = use_aug
                    row["trainable_pct"] = trainable_pct
                    all_deg_rows.append(row)
            gc.collect()
            if HAS_TORCH and torch.cuda.is_available():
                torch.cuda.empty_cache()

    test_df = pd.DataFrame(all_test_rows)
    deg_df = pd.DataFrame(all_deg_rows)
    p_test = out_dir / "ablation_ladder_test_results.csv"
    p_deg = out_dir / "ablation_ladder_degradation_robustness.csv"
    p_json = out_dir / "ablation_ladder_summary.json"
    test_df.to_csv(p_test, index=False)
    deg_df.to_csv(p_deg, index=False)

    summary = {
        "backbone": backbone,
        "protocol": protocol,
        "folds": list(folds),
        "ablation_ids": [x["id"] for x in ladder],
        "n_test_rows": int(len(test_df)),
        "n_degradation_rows": int(len(deg_df)),
        "artifacts": {
            "test_csv": p_test.as_posix(),
            "degradation_csv": p_deg.as_posix(),
            "summary_json": p_json.as_posix(),
        },
    }
    p_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {"test_df": test_df, "degradation_df": deg_df, "summary": summary}


# ==============================================================================
# 3. Zero-Cost Post-Hoc Calibration (Temperature Scaling, Z-Score & Rank Fusion)
# ==============================================================================


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def fit_temperature_scaling(
    y_val: Sequence[int] | np.ndarray,
    scores_val: Sequence[float] | np.ndarray,
    thr_val: float = 0.0,
) -> float:
    """Fit positive temperature ``T`` minimizing binary NLL on centered scores ``(s - thr_val) / T``."""
    y = np.asarray(y_val, dtype=np.float64).ravel()
    centered = np.asarray(scores_val, dtype=np.float64).ravel() - float(thr_val)

    def _nll(temp: float) -> float:
        p = np.clip(_sigmoid(centered / max(temp, 1e-4)), 1e-9, 1.0 - 1e-9)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize_scalar(_nll, bounds=(0.05, 25.0), method="bounded")
    return float(res.x) if res.success and np.isfinite(res.x) else 1.0


def apply_temperature_scaling(
    scores: Sequence[float] | np.ndarray,
    temperature: float,
    thr_val: float = 0.0,
) -> np.ndarray:
    """Map raw scores to calibrated fake probabilities in ``[0, 1]`` centered at ``thr_val``."""
    centered = np.asarray(scores, dtype=np.float64).ravel() - float(thr_val)
    return _sigmoid(centered / max(float(temperature), 1e-4))


def zscore_normalize_scores(
    scores: Sequence[float] | np.ndarray,
    ref_mean: float,
    ref_std: float,
) -> np.ndarray:
    """Standardize raw scores using held-out validation distribution ``(mean, std)``."""
    return (np.asarray(scores, dtype=np.float64).ravel() - float(ref_mean)) / max(float(ref_std), 1e-8)


def _binary_shannon_entropy(p: np.ndarray) -> np.ndarray:
    """Per-sample binary Shannon entropy H(p) in nats (UCF-Net uncertainty proxy)."""
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    return -(pc * np.log(pc) + (1.0 - pc) * np.log(1.0 - pc))


def combine_calibrated_ensemble(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    val_scores_a: np.ndarray,
    val_scores_b: np.ndarray,
    y_val: np.ndarray,
    method: Literal["temp_prob_50_50", "zscore_50_50", "rank_50_50", "entropy_weighted"] = "temp_prob_50_50",
) -> dict[str, Any]:
    """Zero-cost scale-invariant multi-backbone fusion calibrated strictly on held-out ``val``."""
    y_v = np.asarray(y_val, dtype=np.int64).ravel()
    va_a = np.asarray(val_scores_a, dtype=np.float64).ravel()
    va_b = np.asarray(val_scores_b, dtype=np.float64).ravel()
    te_a = np.asarray(scores_a, dtype=np.float64).ravel()
    te_b = np.asarray(scores_b, dtype=np.float64).ravel()

    if method == "temp_prob_50_50":
        _, thr_a = calibrate_eer_threshold(y_v, va_a)
        _, thr_b = calibrate_eer_threshold(y_v, va_b)
        t_a = fit_temperature_scaling(y_v, va_a, thr_val=thr_a)
        t_b = fit_temperature_scaling(y_v, va_b, thr_val=thr_b)
        val_comb = 0.5 * apply_temperature_scaling(va_a, t_a, thr_a) + 0.5 * apply_temperature_scaling(va_b, t_b, thr_b)
        te_comb = 0.5 * apply_temperature_scaling(te_a, t_a, thr_a) + 0.5 * apply_temperature_scaling(te_b, t_b, thr_b)
        _, thr_comb = calibrate_eer_threshold(y_v, val_comb)
        return {"scores": te_comb, "thr_val": float(thr_comb), "temp_a": t_a, "temp_b": t_b}

    if method == "entropy_weighted":
        # UCF-Net (2609.07670v1) uncertainty-aware fusion: weight each calibrated branch inversely
        # by its per-sample predictive entropy u = H(p), favoring the more confident encoder.
        _, thr_a = calibrate_eer_threshold(y_v, va_a)
        _, thr_b = calibrate_eer_threshold(y_v, va_b)
        t_a = fit_temperature_scaling(y_v, va_a, thr_val=thr_a)
        t_b = fit_temperature_scaling(y_v, va_b, thr_val=thr_b)
        p_va_a = apply_temperature_scaling(va_a, t_a, thr_a)
        p_va_b = apply_temperature_scaling(va_b, t_b, thr_b)
        p_te_a = apply_temperature_scaling(te_a, t_a, thr_a)
        p_te_b = apply_temperature_scaling(te_b, t_b, thr_b)

        def _fuse_unc(pa: np.ndarray, pb: np.ndarray) -> np.ndarray:
            wa = 1.0 / (_binary_shannon_entropy(pa) + 0.05)
            wb = 1.0 / (_binary_shannon_entropy(pb) + 0.05)
            return (wa * pa + wb * pb) / (wa + wb)

        val_comb = _fuse_unc(p_va_a, p_va_b)
        te_comb = _fuse_unc(p_te_a, p_te_b)
        _, thr_comb = calibrate_eer_threshold(y_v, val_comb)
        return {"scores": te_comb, "thr_val": float(thr_comb), "temp_a": t_a, "temp_b": t_b}

    if method == "zscore_50_50":
        mu_a, sd_a = float(np.mean(va_a)), float(np.std(va_a)) + 1e-8
        mu_b, sd_b = float(np.mean(va_b)), float(np.std(va_b)) + 1e-8
        val_comb = 0.5 * zscore_normalize_scores(va_a, mu_a, sd_a) + 0.5 * zscore_normalize_scores(va_b, mu_b, sd_b)
        te_comb = 0.5 * zscore_normalize_scores(te_a, mu_a, sd_a) + 0.5 * zscore_normalize_scores(te_b, mu_b, sd_b)
        _, thr_comb = calibrate_eer_threshold(y_v, val_comb)
        return {"scores": te_comb, "thr_val": float(thr_comb)}

    if method == "rank_50_50":
        def _to_pct(x: np.ndarray) -> np.ndarray:
            return (rankdata(x, method="average") - 0.5) / max(len(x), 1)

        val_comb = 0.5 * _to_pct(va_a) + 0.5 * _to_pct(va_b)
        te_comb = 0.5 * _to_pct(te_a) + 0.5 * _to_pct(te_b)
        _, thr_comb = calibrate_eer_threshold(y_v, val_comb)
        return {"scores": te_comb, "thr_val": float(thr_comb)}

    raise ValueError(f"Unknown calibrated ensemble method: {method}")


def run_posthoc_calibration_benchmark(
    manifest: pd.DataFrame | str | Path,
    features_dir: str | Path,
    biosig_models_dir: str | Path,
    output_dir: str | Path,
    subset_tag: str = "dev",
    degradations: Sequence[str] = ("clean", "jpeg_q40", "blur_sigma_2", "resize_64"),
    datasets_config: str | Path = "configs/datasets.yaml",
) -> pd.DataFrame:
    """Run zero-cost CPU benchmark comparing uncalibrated vs Temp-Scaled / Z-Score / Rank fusion."""
    df = manifest if isinstance(manifest, pd.DataFrame) else load_manifest(manifest)
    y_all = df["label"].to_numpy(dtype=np.int64)
    feat_root = Path(features_dir)
    models_root = Path(biosig_models_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    folds = get_protocol_folds("cross_family", config_path=datasets_config)
    rows: list[dict[str, Any]] = []

    for clf_key, label_prefix in (("linear_probe", "Ojha LP"), ("biosig_rbf_svc", "BIOSIG RBF-SVC")):
        for fold in folds:
            p_clip = models_root / f"clip_vit_l14_{fold.fold_name}_{clf_key}.joblib"
            p_dino = models_root / f"dinov2_vit_l14_{fold.fold_name}_{clf_key}.joblib"
            if not (p_clip.is_file() and p_dino.is_file()):
                continue
            b_clip = load_biosig_model_bundle(p_clip)
            b_dino = load_biosig_model_bundle(p_dino)

            c_clean_p, _ = feature_cache_paths(feat_root, "clip_vit_l14", subset_tag, "clean")
            d_clean_p, _ = feature_cache_paths(feat_root, "dinov2_vit_l14", subset_tag, "clean")
            if not (c_clean_p.is_file() and d_clean_p.is_file()):
                continue
            Xc_clean = np.asarray(np.load(c_clean_p), dtype=np.float32)
            Xd_clean = np.asarray(np.load(d_clean_p), dtype=np.float32)
            masks = get_fold_masks(df, fold, real_policy="matched_attack")
            y_va = y_all[masks["val"]]
            y_te = y_all[masks["test"]]
            va_c = score_biosig_model_bundle(b_clip, Xc_clean[masks["val"]])
            va_d = score_biosig_model_bundle(b_dino, Xd_clean[masks["val"]])

            for deg in degradations:
                cp, _ = feature_cache_paths(feat_root, "clip_vit_l14", subset_tag, deg)
                dp, _ = feature_cache_paths(feat_root, "dinov2_vit_l14", subset_tag, deg)
                if not (cp.is_file() and dp.is_file()):
                    continue
                sc = score_biosig_model_bundle(b_clip, np.asarray(np.load(cp), dtype=np.float32)[masks["test"]])
                sd = score_biosig_model_bundle(b_dino, np.asarray(np.load(dp), dtype=np.float32)[masks["test"]])

                # Uncalibrated raw average baseline
                val_raw = 0.5 * va_c + 0.5 * va_d
                _, thr_raw = calibrate_eer_threshold(y_va, val_raw)
                te_raw = 0.5 * sc + 0.5 * sd
                m_raw = compute_detection_metrics(y_te, te_raw, threshold=thr_raw)
                rows.append(
                    {
                        "family": label_prefix,
                        "calibration_method": "raw_avg_50_50",
                        "fold_name": fold.fold_name,
                        "degradation": deg,
                        **m_raw,
                        "thr_val": float(thr_raw),
                    }
                )
                for cal_m in ("temp_prob_50_50", "zscore_50_50", "rank_50_50"):
                    res_c = combine_calibrated_ensemble(sc, sd, va_c, va_d, y_va, method=cal_m)
                    m_c = compute_detection_metrics(y_te, res_c["scores"], threshold=res_c["thr_val"])
                    rows.append(
                        {
                            "family": label_prefix,
                            "calibration_method": cal_m,
                            "fold_name": fold.fold_name,
                            "degradation": deg,
                            **m_c,
                            "thr_val": float(res_c["thr_val"]),
                        }
                    )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_dir / "posthoc_calibration_results.csv", index=False)
    return out_df


# ==============================================================================
# 4. CLI Entrypoint
# ==============================================================================


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 6.2: Controlled Ablation Ladder, LoRA Q/V PEFT & Post-Hoc Calibration."
    )
    parser.add_argument("--config", default="configs/exp_step06_ablations_external.yaml")
    parser.add_argument("--mode", choices=["ablations", "calibrate", "all"], default="calibrate")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--root-dir", default=None)
    parser.add_argument("--features-dir", default=None)
    parser.add_argument("--biosig-models-dir", default=None)
    parser.add_argument("--backbone", default="clip_vit_l14")
    parser.add_argument("--ablation-ids", nargs="+", default=None)
    parser.add_argument("--folds", nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lora-rank", type=int, default=4)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    cfg_p = Path(args.config)
    if not cfg_p.is_absolute():
        cfg_p = resolve_repo_root() / cfg_p
    cfg = load_yaml_config(cfg_p) if cfg_p.is_file() else {}
    paths_cfg = cfg.get("paths", {})
    abl_cfg = cfg.get("controlled_ablations", {})
    base_out = Path(args.output_dir or paths_cfg.get("step06_runs_dir", "runs/step06_ablations_and_external_eval"))

    if args.mode in ("ablations", "all"):
        res = run_controlled_ablation_ladder(
            manifest=args.manifest,
            output_dir=base_out / "ablations",
            backbone=args.backbone,
            protocol=str(abl_cfg.get("protocol", "cross_family")),
            folds=tuple(args.folds or abl_cfg.get("folds", ["warping_to_latent", "latent_to_warping"])),
            ablation_ids=args.ablation_ids,
            root_dir=args.root_dir,
            epochs=int(args.epochs if args.epochs is not None else abl_cfg.get("epochs", 20)),
            fft_epochs=int(abl_cfg.get("fft_epochs", 6)),
            batch_size=int(abl_cfg.get("batch_size", 128)),
            lr_max=float(abl_cfg.get("lr_max", 3e-4)),
            fft_lr_max=float(abl_cfg.get("fft_lr_max", 1e-5)),
            lora_rank=int(args.lora_rank or abl_cfg.get("lora_rank", 4)),
            lora_alpha=float(abl_cfg.get("lora_alpha", 8.0)),
            degradations=abl_cfg.get("degradations", DEFAULT_DEGRADATIONS),
            device=args.device,
            resume=(not args.no_resume),
            dry_run=args.dry_run,
            seed=args.seed,
        )
        print(
            f"[Step 6.2 Ablations OK] backbone={args.backbone} | "
            f"Clean={len(res['test_df'])} rows | Degradations={len(res['degradation_df'])} rows"
        )

    if args.mode in ("calibrate", "all"):
        feat_dir = Path(args.features_dir or paths_cfg.get("step02_features_dir", "runs/step02_ojha_baselines/features"))
        bio_dir = Path(args.biosig_models_dir or (base_out / "biosig_classifiers" / "biosig_models"))
        cal_df = run_posthoc_calibration_benchmark(
            manifest=args.manifest,
            features_dir=feat_dir,
            biosig_models_dir=bio_dir,
            output_dir=base_out / "calibration",
        )
        print(f"[Step 6.2 Calibration OK] Evaluated {len(cal_df)} rows -> {base_out / 'calibration' / 'posthoc_calibration_results.csv'}")


if __name__ == "__main__":
    main()
