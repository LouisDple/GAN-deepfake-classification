"""Step 2.1 — Unified Foundation Vision Backbone Loader (CLIP ViT-L/14 & DINOv2 ViT-L/14).

================================================================================
PURPOSE IN THE CROSS-GENERATOR PIPELINE (STEPS 2 & 3)
================================================================================
Provides a single clean loader for frozen internet-scale ViT-L/14 encoders used
in Step 2 (UniversalFakeDetect / Ojha et al., CVPR 2023) AND reused directly in
Step 3 (GenD LayerNorm-only PEFT, Yermakov et al., 2025):

  1. ``clip_vit_l14`` (Primary Ojha & GenD backbone):
     - Loads OpenAI ``CLIP ViT-L/14`` via ``open_clip`` (with automatic fallback
       to HuggingFace ``openai/clip-vit-large-patch14``).
     - Removes the final ``1024 -> 768`` CLIP text-alignment projection so
       ``extract_features(x)`` returns the **1024-d pre-projection CLS token**
       (matching GenD Sec. 3.1 and preserving richer visual artifact features).
  2. ``dinov2_vit_l14`` (Secondary geometric backbone):
     - Loads ``DINOv2 ViT-L/14`` via ``timm`` (``vit_large_patch14_dinov2.lvd142m``,
       ``dynamic_img_size=True`` for native 224x224 support, with automatic
       fallback to HuggingFace ``facebook/dinov2-large``).
     - Returns the **1024-d CLS token**.
  3. ``dummy_cpu`` (Zero-download local CPU test backbone):
     - Deterministic 1024-d random-projection visual feature extractor requiring
       ZERO GPU and ZERO downloads (works with or without PyTorch installed).

================================================================================
WHERE TO RUN (LOCAL CPU vs. GOOGLE COLAB PRO)
================================================================================
- **LOCAL LINUX CPU:** Use ``--backbone dummy_cpu`` for instant smoke checks and
  ``pytest`` unit tests (never download or run full ViT-L/14 inference on CPU).
- **GOOGLE COLAB PRO (L4 / A100 GPU):** Load ``clip_vit_l14`` and
  ``dinov2_vit_l14`` in native ``bfloat16`` (automatic ``float16`` fallback on T4).

================================================================================
HOW TO EXECUTE IN YOUR UBUNTU TERMINAL (SIMPLE COMMANDS)
================================================================================
Run ``source .venv/bin/activate`` once in your terminal, then:

1. Local CPU smoke check (zero download, instant):
     python3 src/deepfake_gen/step02_ojha_baselines/s01_vision_backbone_loader.py --backbone dummy_cpu

2. On Colab Pro GPU, verify real CLIP ViT-L/14 or DINOv2 ViT-L/14 output shape (2, 1024):
     python3 src/deepfake_gen/step02_ojha_baselines/s01_vision_backbone_loader.py --backbone clip_vit_l14
     python3 src/deepfake_gen/step02_ojha_baselines/s01_vision_backbone_loader.py --backbone dinov2_vit_l14

================================================================================
CLI OPTIONS
================================================================================
  --backbone NAME       Backbone to verify: clip_vit_l14 | dinov2_vit_l14 | dummy_cpu (default: dummy_cpu)
  --device NAME         Target device: auto | cpu | cuda (default: auto)
  --batch-size INT      Dummy batch size for forward shape check (default: 2)
  --grad-checkpoint     Enable gradient checkpointing toggle test
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np

from deepfake_gen.step01_data_preparation.s02_augmentations_and_degradation_suite import (
    CLIP_MEAN,
    CLIP_STD,
    IMAGENET_MEAN,
    IMAGENET_STD,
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


@dataclass(frozen=True)
class BackboneSpec:
    """Static metadata for a supported vision backbone."""

    name: str
    feature_dim: int
    image_size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    provider: str
    model_id: str
    pretrained: str | None = None
    hf_fallback: str | None = None


BACKBONE_SPECS: dict[str, BackboneSpec] = {
    "clip_vit_l14": BackboneSpec(
        name="clip_vit_l14",
        feature_dim=1024,
        image_size=224,
        mean=CLIP_MEAN,
        std=CLIP_STD,
        provider="open_clip",
        model_id="ViT-L-14",
        pretrained="openai",
        hf_fallback="openai/clip-vit-large-patch14",
    ),
    "dinov2_vit_l14": BackboneSpec(
        name="dinov2_vit_l14",
        feature_dim=1024,
        image_size=224,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        provider="timm",
        model_id="vit_large_patch14_dinov2.lvd142m",
        pretrained=None,
        hf_fallback="facebook/dinov2-large",
    ),
    "dummy_cpu": BackboneSpec(
        name="dummy_cpu",
        feature_dim=1024,
        image_size=224,
        mean=CLIP_MEAN,
        std=CLIP_STD,
        provider="numpy_dummy",
        model_id="dummy_patch_projection_1024",
        pretrained=None,
        hf_fallback=None,
    ),
}


def get_backbone_spec(backbone_name: str) -> BackboneSpec:
    """Return canonical ``BackboneSpec`` for ``clip_vit_l14``, ``dinov2_vit_l14``, or ``dummy_cpu``."""
    key = backbone_name.strip().lower()
    if key not in BACKBONE_SPECS:
        raise ValueError(
            f"Unknown backbone '{backbone_name}'. Expected one of {sorted(BACKBONE_SPECS.keys())}."
        )
    return BACKBONE_SPECS[key]


def l2_normalize_numpy(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Row-wise L2 normalization in float64 precision, returned as float32."""
    arr = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return (arr / np.maximum(norms, eps)).astype(np.float32)


class DummyCPUBackbone:
    """Fast deterministic 1024-d feature extractor for CPU unit tests & --dry-run checks.

    Pools every RGB image into an 8x8 spatial grid (3 * 64 = 192 features) and projects
    linearly onto 1024 dimensions with a fixed orthogonal-like Gaussian matrix so images with
    different textures/colors map to distinct, deterministic unit-norm embeddings.
    """

    def __init__(self, feature_dim: int = 1024, seed: int = 42) -> None:
        self.spec = BACKBONE_SPECS["dummy_cpu"]
        self.feature_dim = int(feature_dim)
        rng = np.random.default_rng(seed)
        self._proj = rng.standard_normal((192, self.feature_dim)).astype(np.float32) / np.sqrt(192.0)

    def _pool_8x8(self, x_np: np.ndarray) -> np.ndarray:
        # x_np: (B, 3, H, W)
        b, c, h, w = x_np.shape
        gh, gw = 8, 8
        bh, bw = max(1, h // gh), max(1, w // gw)
        cropped = x_np[:, :, : bh * gh, : bw * gw]
        pooled = cropped.reshape(b, c, gh, bh, gw, bw).mean(axis=(3, 5))
        return pooled.reshape(b, -1).astype(np.float32)

    def extract_features(self, x: Any, l2_normalize: bool = True) -> Any:
        is_torch = HAS_TORCH and isinstance(x, torch.Tensor)
        x_np = x.detach().cpu().numpy() if is_torch else np.asarray(x, dtype=np.float32)
        if x_np.ndim == 3:
            x_np = x_np[None, ...]
        feats = self._pool_8x8(x_np) @ self._proj
        if l2_normalize:
            feats = l2_normalize_numpy(feats)
        if is_torch:
            return torch.from_numpy(feats).to(device=x.device)
        return feats

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        _ = enabled

    def eval(self) -> "DummyCPUBackbone":
        return self

    def to(self, *args: Any, **kwargs: Any) -> "DummyCPUBackbone":
        return self

    def parameter_summary(self) -> dict[str, float | int]:
        n = int(self._proj.size)
        return {"total_params": n, "trainable_params": 0, "trainable_pct": 0.0}


def _build_torch_backbone_wrapper_class():
    """Define ``VisionBackboneWrapper(nn.Module)`` when PyTorch is installed."""

    class VisionBackboneWrapper(nn.Module):
        """Unified PyTorch wrapper exposing 1024-d pre-projection CLS tokens & LN-tuning hooks."""

        def __init__(
            self,
            spec: BackboneSpec,
            encoder: nn.Module,
            backend: str,
        ) -> None:
            super().__init__()
            self.spec = spec
            self.feature_dim = spec.feature_dim
            self.encoder = encoder
            self.backend = backend

        def forward_cls(self, x: torch.Tensor) -> torch.Tensor:
            """Return raw (unnormalized) 1024-d pre-projection CLS token."""
            if self.backend == "open_clip":
                # self.encoder is open_clip's visual tower with visual.proj = None -> 1024-d CLS.
                out = self.encoder(x)
                return out[0] if isinstance(out, tuple) else out
            if self.backend == "hf_clip":
                out = self.encoder(pixel_values=x)
                return out.pooler_output
            if self.backend == "timm_dinov2":
                out = self.encoder(x)
                return out[:, 0] if out.ndim == 3 else out
            if self.backend == "hf_dinov2":
                out = self.encoder(pixel_values=x)
                return out.last_hidden_state[:, 0, :]
            raise ValueError(f"Unsupported backend: {self.backend}")

        def extract_features(self, x: torch.Tensor, l2_normalize: bool = True) -> torch.Tensor:
            """Extract 1024-d CLS token (optionally L2-normalized onto the unit hypersphere)."""
            cls = self.forward_cls(x)
            if l2_normalize:
                cls = F.normalize(cls.float(), p=2, dim=-1).to(cls.dtype)
            return cls

        def forward(self, x: torch.Tensor, l2_normalize: bool = False) -> torch.Tensor:
            return self.extract_features(x, l2_normalize=l2_normalize)

        def set_gradient_checkpointing(self, enabled: bool) -> None:
            if hasattr(self.encoder, "set_grad_checkpointing"):
                self.encoder.set_grad_checkpointing(enabled)
            elif enabled and hasattr(self.encoder, "gradient_checkpointing_enable"):
                self.encoder.gradient_checkpointing_enable()
            elif (not enabled) and hasattr(self.encoder, "gradient_checkpointing_disable"):
                self.encoder.gradient_checkpointing_disable()

        def freeze_all(self) -> None:
            for p in self.encoder.parameters():
                p.requires_grad = False

        def iter_layernorm_params(self) -> Iterator[nn.Parameter]:
            for mod in self.encoder.modules():
                if isinstance(mod, nn.LayerNorm):
                    for p in mod.parameters(recurse=False):
                        yield p

        def unfreeze_layernorms_only(self) -> int:
            """Freeze 99.97% of backbone and unfreeze ONLY nn.LayerNorm affine weights/biases."""
            self.freeze_all()
            n_unfrozen = 0
            for p in self.iter_layernorm_params():
                p.requires_grad = True
                n_unfrozen += int(p.numel())
            return n_unfrozen

        def parameter_summary(self) -> dict[str, float | int]:
            total = sum(int(p.numel()) for p in self.encoder.parameters())
            trainable = sum(int(p.numel()) for p in self.encoder.parameters() if p.requires_grad)
            pct = (100.0 * trainable / total) if total > 0 else 0.0
            return {
                "total_params": total,
                "trainable_params": trainable,
                "trainable_pct": round(pct, 4),
            }

    return VisionBackboneWrapper


def load_vision_backbone(
    backbone_name: str = "clip_vit_l14",
    device: str = "auto",
    pretrained: bool = True,
    freeze: bool = True,
    gradient_checkpointing: bool = False,
) -> Any:
    """Load ``clip_vit_l14``, ``dinov2_vit_l14``, or ``dummy_cpu`` ready for feature extraction."""
    spec = get_backbone_spec(backbone_name)

    if spec.name == "dummy_cpu":
        return DummyCPUBackbone(feature_dim=spec.feature_dim)

    if not HAS_TORCH:
        raise ImportError(
            f"Loading '{spec.name}' requires PyTorch (plus open-clip-torch / timm / transformers). "
            "Run on Google Colab Pro GPU, or pass '--backbone dummy_cpu' for local CPU smoke tests."
        )

    WrapperCls = _build_torch_backbone_wrapper_class()
    resolved_device = (
        ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    )

    wrapper = None
    if spec.name == "clip_vit_l14":
        try:
            import open_clip  # type: ignore[import-not-found]

            full_model = open_clip.create_model(
                spec.model_id,
                pretrained=spec.pretrained if pretrained else None,
            )
            visual = full_model.visual
            # Disable 1024 -> 768 text-alignment projection so forward outputs 1024-d CLS token.
            if hasattr(visual, "proj"):
                visual.proj = None
            if hasattr(visual, "output_tokens"):
                visual.output_tokens = False
            wrapper = WrapperCls(spec=spec, encoder=visual, backend="open_clip")
        except ImportError:
            try:
                from transformers import CLIPVisionConfig, CLIPVisionModel  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    "clip_vit_l14 requires 'open-clip-torch' (recommended) or 'transformers'."
                ) from exc
            enc = (
                CLIPVisionModel.from_pretrained(spec.hf_fallback)
                if pretrained
                else CLIPVisionModel(CLIPVisionConfig.from_pretrained(spec.hf_fallback))
            )
            wrapper = WrapperCls(spec=spec, encoder=enc, backend="hf_clip")

    elif spec.name == "dinov2_vit_l14":
        try:
            import timm  # type: ignore[import-not-found]

            enc = timm.create_model(
                spec.model_id,
                pretrained=pretrained,
                num_classes=0,
                dynamic_img_size=True,
            )
            wrapper = WrapperCls(spec=spec, encoder=enc, backend="timm_dinov2")
        except ImportError:
            try:
                from transformers import AutoModel  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    "dinov2_vit_l14 requires 'timm' (recommended) or 'transformers'."
                ) from exc
            enc = AutoModel.from_pretrained(spec.hf_fallback)
            wrapper = WrapperCls(spec=spec, encoder=enc, backend="hf_dinov2")

    assert wrapper is not None
    if freeze:
        wrapper.freeze_all()
        wrapper.eval()
    if gradient_checkpointing:
        wrapper.set_gradient_checkpointing(True)
    wrapper.to(resolved_device)
    return wrapper


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 2.1: Verify vision backbone loading and 1024-d CLS output shape."
    )
    parser.add_argument(
        "--backbone",
        choices=sorted(BACKBONE_SPECS.keys()),
        default="dummy_cpu",
        help="Backbone to check (default: dummy_cpu for fast local CPU check).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Target device (default: auto).",
    )
    parser.add_argument("--batch-size", type=int, default=2, help="Test batch size (default: 2).")
    parser.add_argument(
        "--grad-checkpoint",
        action="store_true",
        help="Enable gradient checkpointing toggle check.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    spec = get_backbone_spec(args.backbone)
    env = detect_runtime_env()
    backbone = load_vision_backbone(
        backbone_name=args.backbone,
        device=args.device,
        pretrained=True,
        freeze=True,
        gradient_checkpointing=args.grad_checkpoint,
    )

    if args.backbone == "dummy_cpu" or not HAS_TORCH:
        x = np.random.default_rng(42).standard_normal(
            (args.batch_size, 3, spec.image_size, spec.image_size)
        ).astype(np.float32)
        feats = backbone.extract_features(x, l2_normalize=True)
        norms = np.linalg.norm(feats, axis=-1)
        shape = tuple(feats.shape)
    else:
        dev = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
        x_t = torch.randn(args.batch_size, 3, spec.image_size, spec.image_size, device=dev)
        with torch.no_grad():
            feats_t = backbone.extract_features(x_t, l2_normalize=True)
        norms = torch.linalg.norm(feats_t.float(), dim=-1).cpu().numpy()
        shape = tuple(feats_t.shape)

    assert shape == (args.batch_size, spec.feature_dim), f"Unexpected feature shape {shape}"
    assert np.allclose(norms, 1.0, atol=1e-3), f"Expected unit L2 norms, got {norms}"
    print(
        f"[Step 2.1 OK] Backbone '{spec.name}' verified | output_shape={shape} | "
        f"norm_mean={float(norms.mean()):.4f} | params={backbone.parameter_summary()} | "
        f"runtime={env['gpu_name'] or 'CPU'}"
    )


if __name__ == "__main__":
    main()
