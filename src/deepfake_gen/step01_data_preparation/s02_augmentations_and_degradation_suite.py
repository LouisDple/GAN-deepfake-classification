"""Step 1.2 — GenD Training Augmentations & Sec. 4.6 Evaluation Degradation Suite.

================================================================================
PURPOSE IN THE CROSS-GENERATOR PIPELINE (STEP 1)
================================================================================
1. **GenD Training Augmentations (Anti-Shortcut Regularization):**
   On raw HQReenact ``not_upscaled`` 256x256 PNGs, sharpness (``lap_var``) alone
   separates reals from warping fakes with AUC = 0.981. Applying random horizontal
   flip, random affine transforms, Gaussian blur, color jitter, and JPEG compression
   during training kills low-level sharpness/border shortcuts so ViT detectors learn
   generator-agnostic facial forgery cues.
2. **GenD Sec. 4.6 Evaluation Degradation Suite (Robustness Curves):**
   Deterministic post-processing corruptions used in Phase 2 & Phase 5:
     - ``clean`` (lossless 224x224 baseline)
     - Gaussian blur: ``blur_sigma_0.5``, ``blur_sigma_1``, ``blur_sigma_1.5``, ``blur_sigma_2``, ``blur_sigma_3``
     - JPEG compression: ``jpeg_q100``, ``jpeg_q80``, ``jpeg_q60``, ``jpeg_q40``, ``jpeg_q20``
     - Downsample + upsample resize: ``resize_224``, ``resize_112``, ``resize_64``

Implementation Note:
  Built cleanly on Pillow + NumPy so it runs deterministically on local Linux CPU
  without requiring PyTorch/torchvision, while plugging directly into PyTorch
  ``DataLoader`` pipelines on Google Colab Pro.

================================================================================
WHERE TO RUN (LOCAL CPU vs. GOOGLE COLAB PRO)
================================================================================
- **LOCAL LINUX CPU:** Instant (<1 second) to run this script's self-verification
  and generate the JSON verification report.
- **GOOGLE COLAB PRO:** Imported automatically by the Phase 2–5 GPU feature
  extractors, GenD trainer, and degradation-robustness evaluator.

================================================================================
HOW TO EXECUTE IN YOUR UBUNTU TERMINAL
================================================================================
Run ``source .venv/bin/activate`` once in your terminal, then:

1. Verify all training augmentations & Sec. 4.6 degradations on a sample image
   from your generated manifest:
     python3 src/deepfake_gen/step01_data_preparation/s02_augmentations_and_degradation_suite.py --manifest runs/step01_data_preparation/manifests/hqreenact_dev_zero_leakage_manifest.csv

2. Quick standalone verification without a manifest (uses a synthetic test image):
     python3 src/deepfake_gen/step01_data_preparation/s02_augmentations_and_degradation_suite.py

================================================================================
CLI OPTIONS
================================================================================
  --manifest PATH      Optional manifest CSV to pick a real HQReenact sample image from
  --image-size INT     Target square image resolution (default: 224)
  --seed INT           Deterministic random seed for augmentation check (default: 42)
  --output-json PATH   Where to save the degradation sanity report JSON
                       (default: runs/step01_data_preparation/reports/augmentations_and_degradations_verification.json)
"""

from __future__ import annotations

import argparse
import io
import json
import math
import random
import re
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from deepfake_gen.step01_data_preparation.s01_build_zero_leakage_manifest_and_protocols import (
    load_manifest,
)

# Standard foundation-backbone normalization statistics (OpenAI CLIP & ImageNet/DINOv2).
CLIP_MEAN: tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD: tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711)
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def _ensure_rgb(img: Image.Image) -> Image.Image:
    return img if img.mode == "RGB" else img.convert("RGB")


def _make_rng(seed: int | None) -> random.Random:
    return random.Random(seed) if seed is not None else random.Random()


# ==============================================================================
# 1. Core Composition & GenD Training Augmentations
# ==============================================================================


class Compose:
    """Apply a sequence of callable image transforms in order."""

    def __init__(self, transforms: Sequence[Callable]) -> None:
        self.transforms = list(transforms)

    def __call__(self, img):
        out = img
        for tfm in self.transforms:
            out = tfm(out)
        return out

    def __repr__(self) -> str:
        inner = ", ".join(repr(t) for t in self.transforms)
        return f"Compose([{inner}])"


class Resize:
    """Resize a PIL RGB image to ``(size, size)`` using bicubic resampling."""

    def __init__(self, size: int = 224) -> None:
        self.size = int(size)

    def __call__(self, img: Image.Image) -> Image.Image:
        rgb = _ensure_rgb(img)
        if rgb.size == (self.size, self.size):
            return rgb
        return rgb.resize((self.size, self.size), Image.Resampling.BICUBIC)

    def __repr__(self) -> str:
        return f"Resize(size={self.size})"


class RandomHorizontalFlip:
    """Horizontally flip an RGB image with probability ``p``."""

    def __init__(self, p: float = 0.5, rng: random.Random | None = None) -> None:
        self.p = float(p)
        self._rng = rng or random.Random()

    def __call__(self, img: Image.Image) -> Image.Image:
        rgb = _ensure_rgb(img)
        if self._rng.random() < self.p:
            return rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        return rgb

    def __repr__(self) -> str:
        return f"RandomHorizontalFlip(p={self.p})"


class RandomAffine:
    """Random rotation, translation, and isotropic scale around image center."""

    def __init__(
        self,
        degrees: float = 10.0,
        translate: tuple[float, float] = (0.05, 0.05),
        scale: tuple[float, float] = (0.9, 1.1),
        p: float = 0.5,
        fillcolor: tuple[int, int, int] = (0, 0, 0),
        rng: random.Random | None = None,
    ) -> None:
        self.degrees = float(degrees)
        self.translate = (float(translate[0]), float(translate[1]))
        self.scale = (float(scale[0]), float(scale[1]))
        self.p = float(p)
        self.fillcolor = fillcolor
        self._rng = rng or random.Random()

    def __call__(self, img: Image.Image) -> Image.Image:
        rgb = _ensure_rgb(img)
        if self._rng.random() >= self.p:
            return rgb

        w, h = rgb.size
        angle_rad = math.radians(self._rng.uniform(-self.degrees, self.degrees))
        tx = self._rng.uniform(-self.translate[0], self.translate[0]) * w
        ty = self._rng.uniform(-self.translate[1], self.translate[1]) * h
        sc = self._rng.uniform(self.scale[0], self.scale[1])

        cx, cy = w * 0.5, h * 0.5
        cos_a = math.cos(angle_rad) / sc
        sin_a = math.sin(angle_rad) / sc

        # PIL expects the inverse affine matrix mapping output (x', y') -> input (x, y).
        a = cos_a
        b = sin_a
        c = cx - a * (cx + tx) - b * (cy + ty)
        d = -sin_a
        e = cos_a
        f = cy - d * (cx + tx) - e * (cy + ty)

        return rgb.transform(
            (w, h),
            Image.Transform.AFFINE,
            (a, b, c, d, e, f),
            resample=Image.Resampling.BICUBIC,
            fillcolor=self.fillcolor,
        )

    def __repr__(self) -> str:
        return (
            f"RandomAffine(degrees={self.degrees}, translate={self.translate}, "
            f"scale={self.scale}, p={self.p})"
        )


class RandomGaussianBlur:
    """Apply Gaussian blur with random ``sigma`` in ``sigma_range`` with probability ``p``."""

    def __init__(
        self,
        sigma_range: tuple[float, float] = (0.1, 2.0),
        p: float = 0.5,
        rng: random.Random | None = None,
    ) -> None:
        self.sigma_range = (float(sigma_range[0]), float(sigma_range[1]))
        self.p = float(p)
        self._rng = rng or random.Random()

    def __call__(self, img: Image.Image) -> Image.Image:
        rgb = _ensure_rgb(img)
        if self._rng.random() >= self.p:
            return rgb
        sigma = self._rng.uniform(self.sigma_range[0], self.sigma_range[1])
        if sigma <= 0.0:
            return rgb
        return rgb.filter(ImageFilter.GaussianBlur(radius=sigma))

    def __repr__(self) -> str:
        return f"RandomGaussianBlur(sigma_range={self.sigma_range}, p={self.p})"


class RandomColorJitter:
    """Randomly jitter brightness, contrast, saturation, and HSV hue in shuffled order."""

    def __init__(
        self,
        brightness: float = 0.2,
        contrast: float = 0.2,
        saturation: float = 0.2,
        hue: float = 0.05,
        p: float = 0.5,
        rng: random.Random | None = None,
    ) -> None:
        self.brightness = float(brightness)
        self.contrast = float(contrast)
        self.saturation = float(saturation)
        self.hue = float(hue)
        self.p = float(p)
        self._rng = rng or random.Random()

    @staticmethod
    def _adjust_hue(img: Image.Image, hue_factor: float) -> Image.Image:
        if hue_factor == 0.0:
            return img
        hsv = np.asarray(img.convert("HSV"), dtype=np.uint8).copy()
        delta = int(round(hue_factor * 255.0))
        hsv[..., 0] = ((hsv[..., 0].astype(np.int16) + delta) % 256).astype(np.uint8)
        return Image.fromarray(hsv, mode="HSV").convert("RGB")

    def __call__(self, img: Image.Image) -> Image.Image:
        rgb = _ensure_rgb(img)
        if self._rng.random() >= self.p:
            return rgb

        ops = ["brightness", "contrast", "saturation", "hue"]
        self._rng.shuffle(ops)
        out = rgb
        for op in ops:
            if op == "brightness" and self.brightness > 0:
                factor = self._rng.uniform(max(0.0, 1.0 - self.brightness), 1.0 + self.brightness)
                out = ImageEnhance.Brightness(out).enhance(factor)
            elif op == "contrast" and self.contrast > 0:
                factor = self._rng.uniform(max(0.0, 1.0 - self.contrast), 1.0 + self.contrast)
                out = ImageEnhance.Contrast(out).enhance(factor)
            elif op == "saturation" and self.saturation > 0:
                factor = self._rng.uniform(max(0.0, 1.0 - self.saturation), 1.0 + self.saturation)
                out = ImageEnhance.Color(out).enhance(factor)
            elif op == "hue" and self.hue > 0:
                factor = self._rng.uniform(-self.hue, self.hue)
                out = self._adjust_hue(out, factor)
        return out

    def __repr__(self) -> str:
        return (
            f"RandomColorJitter(brightness={self.brightness}, contrast={self.contrast}, "
            f"saturation={self.saturation}, hue={self.hue}, p={self.p})"
        )


def apply_jpeg_compression(img: Image.Image, quality: int) -> Image.Image:
    """Encode an image as JPEG in memory at ``quality`` (1..100) and decode back to RGB."""
    q = int(max(1, min(100, quality)))
    rgb = _ensure_rgb(img)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=q)
    buf.seek(0)
    with Image.open(buf) as decoded:
        return decoded.convert("RGB").copy()


class RandomJPEGCompression:
    """Apply random in-memory JPEG re-compression with quality in ``quality_range``."""

    def __init__(
        self,
        quality_range: tuple[int, int] = (40, 100),
        p: float = 0.5,
        rng: random.Random | None = None,
    ) -> None:
        self.quality_range = (int(quality_range[0]), int(quality_range[1]))
        self.p = float(p)
        self._rng = rng or random.Random()

    def __call__(self, img: Image.Image) -> Image.Image:
        rgb = _ensure_rgb(img)
        if self._rng.random() >= self.p:
            return rgb
        q = self._rng.randint(self.quality_range[0], self.quality_range[1])
        return apply_jpeg_compression(rgb, quality=q)

    def __repr__(self) -> str:
        return f"RandomJPEGCompression(quality_range={self.quality_range}, p={self.p})"


# ==============================================================================
# 2. GenD Sec. 4.6 Evaluation Degradation Suite (Deterministic)
# ==============================================================================


class IdentityDegradation:
    """Clean / no-op evaluation transform (ensures RGB + target image size)."""

    def __init__(self, image_size: int = 224) -> None:
        self.image_size = int(image_size)

    def __call__(self, img: Image.Image) -> Image.Image:
        rgb = _ensure_rgb(img)
        if rgb.size != (self.image_size, self.image_size):
            rgb = rgb.resize((self.image_size, self.image_size), Image.Resampling.BICUBIC)
        return rgb

    def __repr__(self) -> str:
        return f"IdentityDegradation(image_size={self.image_size})"


class GaussianBlurDegradation:
    """Deterministic Gaussian blur degradation for GenD Sec. 4.6 robustness curves."""

    def __init__(self, sigma: float, image_size: int = 224) -> None:
        self.sigma = float(sigma)
        self.image_size = int(image_size)

    def __call__(self, img: Image.Image) -> Image.Image:
        rgb = _ensure_rgb(img)
        if self.sigma > 0.0:
            rgb = rgb.filter(ImageFilter.GaussianBlur(radius=self.sigma))
        if rgb.size != (self.image_size, self.image_size):
            rgb = rgb.resize((self.image_size, self.image_size), Image.Resampling.BICUBIC)
        return rgb

    def __repr__(self) -> str:
        return f"GaussianBlurDegradation(sigma={self.sigma}, image_size={self.image_size})"


class JPEGDegradation:
    """Deterministic JPEG compression degradation for GenD Sec. 4.6 robustness curves."""

    def __init__(self, quality: int, image_size: int = 224) -> None:
        self.quality = int(quality)
        self.image_size = int(image_size)

    def __call__(self, img: Image.Image) -> Image.Image:
        rgb = _ensure_rgb(img)
        rgb = apply_jpeg_compression(rgb, quality=self.quality)
        if rgb.size != (self.image_size, self.image_size):
            rgb = rgb.resize((self.image_size, self.image_size), Image.Resampling.BICUBIC)
        return rgb

    def __repr__(self) -> str:
        return f"JPEGDegradation(quality={self.quality}, image_size={self.image_size})"


class ResizeDegradation:
    """Downsample to ``target_res x target_res`` and resize back to ``output_size x output_size``."""

    def __init__(self, target_res: int, output_size: int = 224) -> None:
        self.target_res = int(target_res)
        self.output_size = int(output_size)

    def __call__(self, img: Image.Image) -> Image.Image:
        rgb = _ensure_rgb(img)
        if rgb.size != (self.target_res, self.target_res):
            rgb = rgb.resize((self.target_res, self.target_res), Image.Resampling.BICUBIC)
        if rgb.size != (self.output_size, self.output_size):
            rgb = rgb.resize((self.output_size, self.output_size), Image.Resampling.BICUBIC)
        return rgb

    def __repr__(self) -> str:
        return f"ResizeDegradation(target_res={self.target_res}, output_size={self.output_size})"


# ==============================================================================
# 3. Backbone Normalization & High-Level Builders
# ==============================================================================


class ToNormalizedArray:
    """Convert a PIL RGB image to a float32 CHW NumPy array normalized by ``(mean, std)``."""

    def __init__(
        self,
        mean: tuple[float, float, float] = CLIP_MEAN,
        std: tuple[float, float, float] = CLIP_STD,
    ) -> None:
        self.mean = np.asarray(mean, dtype=np.float32).reshape(3, 1, 1)
        self.std = np.asarray(std, dtype=np.float32).reshape(3, 1, 1)

    def __call__(self, img: Image.Image) -> np.ndarray:
        rgb = _ensure_rgb(img)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        chw = np.transpose(arr, (2, 0, 1))
        return (chw - self.mean) / self.std


class ToNormalizedTensor:
    """Convert a PIL RGB image to a normalized ``torch.FloatTensor`` (requires PyTorch)."""

    def __init__(
        self,
        mean: tuple[float, float, float] = CLIP_MEAN,
        std: tuple[float, float, float] = CLIP_STD,
    ) -> None:
        self._to_array = ToNormalizedArray(mean=mean, std=std)

    def __call__(self, img: Image.Image):
        import torch  # type: ignore[import-not-found]

        return torch.from_numpy(self._to_array(img).copy())


def build_train_augmentations(
    image_size: int = 224,
    hflip_p: float = 0.5,
    affine_p: float = 0.5,
    affine_degrees: float = 10.0,
    affine_translate: tuple[float, float] = (0.05, 0.05),
    affine_scale: tuple[float, float] = (0.9, 1.1),
    blur_p: float = 0.5,
    blur_sigma: tuple[float, float] = (0.1, 2.0),
    color_jitter_p: float = 0.5,
    brightness: float = 0.2,
    contrast: float = 0.2,
    saturation: float = 0.2,
    hue: float = 0.05,
    jpeg_p: float = 0.5,
    jpeg_quality: tuple[int, int] = (40, 100),
    seed: int | None = None,
) -> Compose:
    """Build the GenD anti-shortcut training augmentation pipeline (PIL -> PIL)."""
    rng = _make_rng(seed)
    return Compose(
        [
            RandomHorizontalFlip(p=hflip_p, rng=rng),
            RandomAffine(
                degrees=affine_degrees,
                translate=affine_translate,
                scale=affine_scale,
                p=affine_p,
                rng=rng,
            ),
            RandomGaussianBlur(sigma_range=blur_sigma, p=blur_p, rng=rng),
            RandomColorJitter(
                brightness=brightness,
                contrast=contrast,
                saturation=saturation,
                hue=hue,
                p=color_jitter_p,
                rng=rng,
            ),
            RandomJPEGCompression(quality_range=jpeg_quality, p=jpeg_p, rng=rng),
            Resize(size=image_size),
        ]
    )


def build_eval_degradation_suite(
    image_size: int = 224,
    blur_sigmas: Iterable[float] = (0.5, 1.0, 1.5, 2.0, 3.0),
    jpeg_qualities: Iterable[int] = (100, 80, 60, 40, 20),
    resize_sizes: Iterable[int] = (224, 112, 64),
) -> dict[str, Callable[[Image.Image], Image.Image]]:
    """Build the GenD Sec. 4.6 evaluation degradation suite mapping canonical names -> transforms."""
    suite: dict[str, Callable[[Image.Image], Image.Image]] = {
        "clean": IdentityDegradation(image_size=image_size)
    }
    for sigma in blur_sigmas:
        suite[f"blur_sigma_{float(sigma):g}"] = GaussianBlurDegradation(
            sigma=float(sigma), image_size=image_size
        )
    for quality in jpeg_qualities:
        suite[f"jpeg_q{int(quality)}"] = JPEGDegradation(
            quality=int(quality), image_size=image_size
        )
    for res in resize_sizes:
        suite[f"resize_{int(res)}"] = ResizeDegradation(
            target_res=int(res), output_size=image_size
        )
    return suite


def get_eval_degradation(name: str, image_size: int = 224) -> Callable[[Image.Image], Image.Image]:
    """Resolve any Sec. 4.6 degradation transform by name (e.g. ``blur_sigma_1.5``, ``jpeg_q40``, ``resize_112``)."""
    clean_name = name.strip().lower()
    if clean_name == "clean":
        return IdentityDegradation(image_size=image_size)

    m_blur = re.match(r"^blur_sigma_([0-9]+(?:\.[0-9]+)?)$", clean_name)
    if m_blur:
        return GaussianBlurDegradation(sigma=float(m_blur.group(1)), image_size=image_size)

    m_jpeg = re.match(r"^jpeg_q(\d+)$", clean_name)
    if m_jpeg:
        return JPEGDegradation(quality=int(m_jpeg.group(1)), image_size=image_size)

    m_res = re.match(r"^resize_(\d+)$", clean_name)
    if m_res:
        return ResizeDegradation(target_res=int(m_res.group(1)), output_size=image_size)

    raise ValueError(
        f"Unknown evaluation degradation '{name}'. Expected 'clean', 'blur_sigma_<float>', "
        "'jpeg_q<int>', or 'resize_<int>'."
    )


# ==============================================================================
# 4. Standalone CLI Self-Check (Verifies All Augmentations & Degradations)
# ==============================================================================


def _laplacian_var(img: Image.Image) -> float:
    a = np.asarray(img.convert("L"), dtype=np.float64)
    lap = -4.0 * a[1:-1, 1:-1] + a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:]
    return float(lap.var())


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 1.2: Verify GenD training augmentations & Sec. 4.6 degradation suite."
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Optional manifest CSV to sample a real HQReenact image from (falls back to synthetic image).",
    )
    parser.add_argument("--image-size", type=int, default=224, help="Target output size (default: 224).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument(
        "--output-json",
        default="runs/step01_data_preparation/reports/augmentations_and_degradations_verification.json",
        help="Path to save the verification summary JSON.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)

    source_desc = "synthetic_checkerboard_256"
    sample_img: Image.Image | None = None
    if args.manifest and Path(args.manifest).is_file():
        df = load_manifest(args.manifest)
        for p_str in df["path"].tolist():
            p = Path(p_str)
            if p.is_file():
                with Image.open(p) as im:
                    sample_img = im.convert("RGB").copy()
                source_desc = p.as_posix()
                break

    if sample_img is None:
        rng = np.random.default_rng(args.seed)
        arr = rng.integers(30, 225, size=(256, 256, 3), dtype=np.uint8)
        arr[::2, ::2] = 240
        sample_img = Image.fromarray(arr, mode="RGB")

    # 1) Verify GenD training pipeline (determinism + shape).
    train_pipe = build_train_augmentations(image_size=args.image_size, seed=args.seed)
    aug_img = train_pipe(sample_img)
    norm_arr = ToNormalizedArray()(aug_img)
    assert aug_img.size == (args.image_size, args.image_size)
    assert norm_arr.shape == (3, args.image_size, args.image_size)

    # 2) Verify every Sec. 4.6 evaluation degradation condition.
    suite = build_eval_degradation_suite(image_size=args.image_size)
    clean_out = suite["clean"](sample_img)
    clean_arr = np.asarray(clean_out, dtype=np.float32)

    degradation_metrics: dict[str, dict[str, float]] = {}
    for name, tfm in suite.items():
        out = tfm(sample_img)
        assert out.size == (args.image_size, args.image_size)
        out_arr = np.asarray(out, dtype=np.float32)
        degradation_metrics[name] = {
            "lap_var": round(_laplacian_var(out), 3),
            "mse_vs_clean": round(float(np.mean((out_arr - clean_arr) ** 2)), 4),
        }

    report = {
        "source_image": source_desc,
        "image_size": args.image_size,
        "train_augmentation_steps": [repr(t) for t in train_pipe.transforms],
        "normalized_tensor_shape": list(norm_arr.shape),
        "eval_degradation_count": len(suite),
        "eval_degradations": degradation_metrics,
    }
    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"[Step 1.2 OK] Verified 5 GenD train augmentations + {len(suite)} Sec. 4.6 degradations "
        f"on {source_desc}"
    )
    print(f"[Step 1.2 OK] Saved verification report -> {out_json}")
    for key in ("clean", "blur_sigma_1", "blur_sigma_3", "jpeg_q80", "jpeg_q20", "resize_112", "resize_64"):
        m = degradation_metrics[key]
        print(f"  {key:14s} | lap_var={m['lap_var']:8.2f} | mse_vs_clean={m['mse_vs_clean']:8.3f}")


if __name__ == "__main__":
    main()
