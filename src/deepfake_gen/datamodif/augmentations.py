"""GenD training augmentations and GenD Sec. 4.6 evaluation degradation suite.

Implemented purely on Pillow + NumPy so every transform runs deterministically on local CPU
without requiring PyTorch/torchvision, while plugging directly into PyTorch DataLoaders on
Google Colab Pro.
"""

from __future__ import annotations

import io
import math
import random
import re
from typing import Callable, Iterable, Sequence

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

CLIP_MEAN: tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD: tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711)
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def _ensure_rgb(img: Image.Image) -> Image.Image:
    return img if img.mode == "RGB" else img.convert("RGB")


def _make_rng(seed: int | None) -> random.Random:
    return random.Random(seed) if seed is not None else random.Random()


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

        # Inverse affine coefficients mapping output (x', y') -> input (x, y).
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
    """Randomly jitter brightness, contrast, saturation, and hue."""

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
    """Apply random JPEG re-compression with quality sampled uniformly from ``quality_range``."""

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


# ---------------------------------------------------------------------------
# GenD Sec. 4.6 Evaluation Degradation Suite (Deterministic)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Normalization & Tensor Conversion Helpers
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# High-Level Builders
# ---------------------------------------------------------------------------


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
    """Build the GenD anti-shortcut training augmentation pipeline (PIL -> PIL).

    Includes random horizontal flip, random affine, Gaussian blur, color jitter,
    JPEG compression, and final resize to ``image_size x image_size``.
    """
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
    """Build the GenD Sec. 4.6 evaluation degradation suite.

    Returns an ordered dictionary mapping degradation names to deterministic PIL -> PIL
    callables:
      - ``clean``
      - ``blur_sigma_<sigma>`` for each blur sigma
      - ``jpeg_q<quality>`` for each JPEG quality
      - ``resize_<size>`` for each resize resolution (224, 112, 64)
    """
    suite: dict[str, Callable[[Image.Image], Image.Image]] = {
        "clean": IdentityDegradation(image_size=image_size)
    }
    for sigma in blur_sigmas:
        key = f"blur_sigma_{float(sigma):g}"
        suite[key] = GaussianBlurDegradation(sigma=float(sigma), image_size=image_size)
    for quality in jpeg_qualities:
        key = f"jpeg_q{int(quality)}"
        suite[key] = JPEGDegradation(quality=int(quality), image_size=image_size)
    for res in resize_sizes:
        key = f"resize_{int(res)}"
        suite[key] = ResizeDegradation(target_res=int(res), output_size=image_size)
    return suite


def get_eval_degradation(name: str, image_size: int = 224) -> Callable[[Image.Image], Image.Image]:
    """Resolve a degradation transform by canonical name (e.g. ``clean``, ``blur_sigma_1.5``, ``jpeg_q60``, ``resize_112``)."""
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
