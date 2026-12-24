"""Step 1.3 — Aligned Face Cropping (1.3x Margin -> 224x224 PNG) & Colab Pro .tar Shard Packer.

================================================================================
PURPOSE IN THE CROSS-GENERATOR PIPELINE (STEP 1)
================================================================================
1. **Optional Aligned Face Cropping (``--face-crop``, GenD Sec. 3.2):**
   Phase 2 Patch-CAM diagnostics showed 55–81% of frozen ViT attention landed on
   background borders. Applying a centered aligned ``1.3x`` face crop resized to
   ``224x224`` PNG strips ~43% of peripheral background while preserving the full
   face, chin, and forehead.
2. **Fast Uncompressed ``.tar`` Shards for Google Colab Pro (10–15s Unpack):**
   Reading tens of thousands of PNGs directly over Google Drive FUSE bottlenecks
   every training epoch. Packing the selected subset (``dev`` = 12,000 images:
   ~770 MB cropped or ~1.2 GB raw) into uncompressed ``.tar`` shard(s) + standalone
   and embedded ``manifest.csv`` lets Colab Pro extract everything onto local
   ``/content/datasets/`` SSD in 10–15 seconds. (Uncompressed ``.tar`` is deliberate:
   PNGs are already compressed, so gzip wastes minutes without shrinking size.)

================================================================================
WHERE TO RUN (LOCAL CPU vs. GOOGLE COLAB PRO)
================================================================================
- **LOCAL LINUX CPU (Recommended for ``fast_debug`` and ``dev``):**
  - ``fast_debug`` (1,200 images): ~2s raw / ~25s with ``--face-crop`` (~77 MB).
  - ``dev`` (12,000 images): ~15–25s raw (~1.2 GB) / ~4 min with ``--face-crop`` (~770 MB).
  - ``full`` (~69,988 images): ~7.2 GB raw / ~20+ min cropped — only run if you
    need optional final full-dataset verification and have sufficient Drive space.
- **GOOGLE COLAB PRO (Unpacking):**
  Upload the output folder to Google Drive (e.g. ``/MyDrive/sy23_gend/shards/``),
  then unpack onto local Colab SSD at session start::

      !mkdir -p /content/datasets
      !for f in /content/drive/MyDrive/sy23_gend/shards/step01_hqreenact_dev*/*.tar; do tar -xf "$f" -C /content/datasets; done

================================================================================
HOW TO EXECUTE IN YOUR UBUNTU TERMINAL
================================================================================
Run ``source .venv/bin/activate`` once in your terminal, then:

1. Pack default ``dev`` (12,000 images) WITH 1.3x aligned face crop -> 224x224 PNG:
     python3 src/deepfake_gen/step01_data_preparation/s03_face_crop_and_pack_colab_tar_shards.py --subset dev --face-crop --check-stats

2. Pack default ``dev`` WITHOUT cropping (raw 256x256 PNG bytes, ultra-fast):
     python3 src/deepfake_gen/step01_data_preparation/s03_face_crop_and_pack_colab_tar_shards.py --subset dev

3. Pack into multiple smaller shards (e.g. 4,000 images per ``.tar``):
     python3 src/deepfake_gen/step01_data_preparation/s03_face_crop_and_pack_colab_tar_shards.py --subset dev --face-crop --images-per-shard 4000

(Or run the full Step 1 pipeline with: ``python3 run_step01.py --subset dev --face-crop``)

================================================================================
CLI OPTIONS
================================================================================
  --config PATH             Datasets YAML config (default: configs/datasets.yaml)
  --subset NAME             Preset: fast_debug | dev (default) | full
  --manifest PATH           Optional pre-built manifest CSV to pack (skips rescanning)
  --output-dir PATH         Destination directory for .tar shard(s) + manifest.csv
                            (default: shards/step01_hqreenact_<subset>_[raw_256|facecrop_1p3x_224])
  --face-crop               Apply 1.3x aligned face crop -> 224x224 PNG (default: off)
  --crop-margin FLOAT       Square bbox expansion factor (default: 1.3)
  --image-size INT          Output square PNG size when --face-crop is set (default: 224)
  --detector NAME           Face bbox backend: ffhq_aligned (default) | auto | mtcnn | opencv
  --images-per-shard INT    Max images per .tar shard (0 = single .tar file)
  --seed INT                Random seed override
  --paired                  Include paired FFHQ train reals from DFG_FFHQ_ROOT
  --paired-ffhq-root PATH   Explicit FFHQ 256x256 directory for paired train mode
  --check-stats             Save representativeness JSON alongside the packed shards
"""

from __future__ import annotations

import argparse
import io
import json
import tarfile
from pathlib import Path
from typing import Any, Literal, Sequence

import pandas as pd
from PIL import Image
from tqdm import tqdm

from deepfake_gen.step01_data_preparation.s01_build_zero_leakage_manifest_and_protocols import (
    build_subset_manifest,
    check_subset_representativeness,
    format_representativeness_report,
    load_manifest,
    save_manifest,
    verify_zero_subject_leakage,
)
from deepfake_gen.utils.io import load_yaml_config, resolve_repo_root

# Canonical FFHQ-aligned face bounding box in normalized [0, 1] coordinates.
# With margin=1.3 this yields a centered ~0.754x square crop removing ~43% background area.
_FFHQ_ALIGNED_BOX_NORM: tuple[float, float, float, float] = (0.22, 0.22, 0.78, 0.80)


# ==============================================================================
# 1. Aligned Face Bounding-Box Expansion & Cropping (1.3x Margin -> 224x224)
# ==============================================================================


def expand_face_bbox(
    bbox: tuple[float, float, float, float],
    width: int,
    height: int,
    margin: float = 1.3,
) -> tuple[int, int, int, int]:
    """Expand ``(x1, y1, x2, y2)`` into a square crop box scaled by ``margin`` inside image bounds."""
    if margin <= 0:
        raise ValueError(f"margin must be positive, got {margin}")
    x1, y1, x2, y2 = bbox
    bw = max(1.0, float(x2 - x1))
    bh = max(1.0, float(y2 - y1))
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    side = min(float(min(width, height)), max(bw, bh) * float(margin))
    half = 0.5 * side

    left = cx - half
    top = cy - half
    right = cx + half
    bottom = cy + half

    # Shift back inside [0, width] x [0, height] so square aspect ratio is never distorted.
    if left < 0.0:
        right -= left
        left = 0.0
    if right > width:
        left -= right - width
        right = float(width)
    if top < 0.0:
        bottom -= top
        top = 0.0
    if bottom > height:
        top -= bottom - height
        bottom = float(height)

    li = max(0, int(round(left)))
    ti = max(0, int(round(top)))
    ri = min(width, max(li + 1, int(round(right))))
    bi = min(height, max(ti + 1, int(round(bottom))))
    return (li, ti, ri, bi)


def _detect_bbox_mtcnn(img: Image.Image) -> tuple[float, float, float, float] | None:
    try:
        from facenet_pytorch import MTCNN  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "detector='mtcnn' requires optional dependency 'facenet-pytorch'."
        ) from exc

    detector = MTCNN(keep_all=False, device="cpu")
    boxes, _ = detector.detect(img)
    if boxes is None or len(boxes) == 0:
        return None
    x1, y1, x2, y2 = [float(v) for v in boxes[0]]
    return (x1, y1, x2, y2)


def _detect_bbox_opencv(img: Image.Image) -> tuple[float, float, float, float] | None:
    try:
        import cv2  # type: ignore[import-not-found]
        import numpy as np
    except ImportError as exc:
        raise ImportError(
            "detector='opencv' requires optional dependency 'opencv-python'."
        ) from exc

    gray = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(str(cascade_path))
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(32, 32))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda b: int(b[2]) * int(b[3]))
    return (float(x), float(y), float(x + w), float(y + h))


def detect_face_bbox(
    img: Image.Image,
    detector: Literal["ffhq_aligned", "auto", "mtcnn", "opencv"] = "ffhq_aligned",
) -> tuple[float, float, float, float]:
    """Return face bounding box ``(x1, y1, x2, y2)`` in pixel coordinates."""
    w, h = img.size
    fallback = (
        _FFHQ_ALIGNED_BOX_NORM[0] * w,
        _FFHQ_ALIGNED_BOX_NORM[1] * h,
        _FFHQ_ALIGNED_BOX_NORM[2] * w,
        _FFHQ_ALIGNED_BOX_NORM[3] * h,
    )

    if detector == "ffhq_aligned":
        return fallback
    if detector == "mtcnn":
        box = _detect_bbox_mtcnn(img)
        return box if box is not None else fallback
    if detector == "opencv":
        box = _detect_bbox_opencv(img)
        return box if box is not None else fallback
    if detector == "auto":
        for fn in (_detect_bbox_mtcnn, _detect_bbox_opencv):
            try:
                box = fn(img)
                if box is not None:
                    return box
            except ImportError:
                continue
        return fallback

    raise ValueError(
        f"Unknown detector '{detector}'. Expected 'ffhq_aligned', 'auto', 'mtcnn', or 'opencv'."
    )


def crop_face_image(
    img: Image.Image,
    target_size: int = 224,
    margin: float = 1.3,
    detector: Literal["ffhq_aligned", "auto", "mtcnn", "opencv"] = "ffhq_aligned",
    bbox: tuple[float, float, float, float] | None = None,
) -> Image.Image:
    """Apply aligned face crop with ``margin`` (default 1.3x) and resize to ``target_size x target_size`` RGB."""
    rgb = img if img.mode == "RGB" else img.convert("RGB")
    raw_box = bbox if bbox is not None else detect_face_bbox(rgb, detector=detector)
    crop_box = expand_face_bbox(raw_box, width=rgb.width, height=rgb.height, margin=margin)
    cropped = rgb.crop(crop_box)
    if cropped.size != (target_size, target_size):
        cropped = cropped.resize((target_size, target_size), Image.Resampling.BICUBIC)
    return cropped


# ==============================================================================
# 2. Uncompressed .tar Shard Packer & Safe Unpacker
# ==============================================================================


def _resolve_source_path(path_str: str, root_dir: Path | None) -> Path:
    p = Path(path_str)
    if p.is_absolute() or p.exists():
        return p
    if root_dir is not None:
        cand = root_dir / p
        if cand.exists():
            return cand
    return resolve_repo_root() / p


def _archive_member_path(row: Any, force_png: bool = False) -> str:
    """Build a collision-free POSIX archive path: ``<split>/<fake|real|paired_real>/<attack>/<file>``."""
    src_name = Path(str(row.path)).name
    if force_png:
        src_name = f"{Path(src_name).stem}.png"
    is_paired_real = bool(getattr(row, "is_paired_real", False))
    if int(row.label) == 1:
        cls_dir = "fake"
    elif is_paired_real:
        cls_dir = "paired_real"
    else:
        cls_dir = "real"
    return f"{row.split}/{cls_dir}/{row.attack}/{src_name}"


def _add_bytes_to_tar(tf: tarfile.TarFile, arcname: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name=arcname)
    info.size = len(payload)
    tf.addfile(info, io.BytesIO(payload))


def pack_subset_to_tar_shards(
    manifest_df: pd.DataFrame,
    output_dir: str | Path,
    subset_name: str = "dev",
    face_crop: bool = False,
    crop_margin: float = 1.3,
    image_size: int = 224,
    detector: Literal["ffhq_aligned", "auto", "mtcnn", "opencv"] = "ffhq_aligned",
    images_per_shard: int = 0,
    root_dir: str | Path | None = None,
    show_progress: bool = False,
) -> dict[str, Any]:
    """Pack manifest images into uncompressed ``.tar`` shard(s) + standalone/embedded ``manifest.csv``."""
    verify_zero_subject_leakage(manifest_df)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_root = Path(root_dir) if root_dir is not None else None

    packed = manifest_df.reset_index(drop=True).copy()
    rel_paths = [
        _archive_member_path(row, force_png=face_crop) for row in packed.itertuples(index=False)
    ]
    if len(set(rel_paths)) != len(rel_paths):
        raise ValueError("Duplicate archive paths detected while preparing tar shards.")

    n_total = len(packed)
    shard_size = n_total if images_per_shard <= 0 else int(images_per_shard)
    num_shards = max(1, (n_total + shard_size - 1) // shard_size)

    shard_names: list[str] = []
    for s_idx in range(num_shards):
        if num_shards == 1:
            shard_names.append(f"hqreenact_{subset_name}.tar")
        else:
            shard_names.append(f"hqreenact_{subset_name}_shard{s_idx:03d}.tar")

    row_shards = [shard_names[i // shard_size] for i in range(n_total)]
    exported_manifest = packed.copy()
    exported_manifest["path"] = rel_paths
    exported_manifest["shard"] = row_shards

    manifest_csv_path = out_dir / "manifest.csv"
    save_manifest(exported_manifest, manifest_csv_path)
    manifest_bytes = manifest_csv_path.read_bytes()

    shard_infos: list[dict[str, Any]] = []
    shard_paths: list[Path] = []

    pbar = tqdm(
        total=n_total,
        desc=f"Packing {subset_name} ({'crop 224' if face_crop else 'raw'})",
        unit="img",
        disable=not show_progress,
    )

    try:
        for s_idx, s_name in enumerate(shard_names):
            start = s_idx * shard_size
            end = min(n_total, start + shard_size)
            shard_path = out_dir / s_name
            shard_paths.append(shard_path)

            # Uncompressed .tar ("w") avoids wasting CPU decompressing already-compressed PNGs.
            with tarfile.open(shard_path, mode="w") as tf:
                if s_idx == 0:
                    _add_bytes_to_tar(tf, "manifest.csv", manifest_bytes)

                for i in range(start, end):
                    src_path = _resolve_source_path(str(packed.at[i, "path"]), base_root)
                    if not src_path.is_file():
                        raise FileNotFoundError(f"Source image missing: {src_path}")
                    arcname = rel_paths[i]

                    if face_crop:
                        with Image.open(src_path) as im:
                            cropped = crop_face_image(
                                im,
                                target_size=image_size,
                                margin=crop_margin,
                                detector=detector,
                            )
                            buf = io.BytesIO()
                            cropped.save(buf, format="PNG")
                            _add_bytes_to_tar(tf, arcname, buf.getvalue())
                    else:
                        tf.add(src_path, arcname=arcname, recursive=False)

                    pbar.update(1)

            size_bytes = shard_path.stat().st_size
            shard_infos.append(
                {
                    "name": s_name,
                    "path": shard_path.as_posix(),
                    "num_images": end - start,
                    "size_bytes": size_bytes,
                    "size_mb": round(size_bytes / (1024 * 1024), 2),
                }
            )
    finally:
        pbar.close()

    total_bytes = sum(item["size_bytes"] for item in shard_infos)
    metadata = {
        "subset": subset_name,
        "num_images": n_total,
        "face_crop": bool(face_crop),
        "crop_margin": float(crop_margin) if face_crop else None,
        "image_size": int(image_size) if face_crop else None,
        "detector": detector if face_crop else None,
        "num_shards": num_shards,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "shards": shard_infos,
        "manifest_csv": manifest_csv_path.as_posix(),
    }
    metadata_path = out_dir / "pack_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "manifest_path": manifest_csv_path,
        "metadata_path": metadata_path,
        "shard_paths": shard_paths,
        "num_images": n_total,
        "total_bytes": total_bytes,
        "manifest_df": exported_manifest,
        "metadata": metadata,
    }


def unpack_tar_shards(
    shard_paths: Sequence[str | Path],
    dest_dir: str | Path,
) -> Path:
    """Safely extract ``.tar`` shard(s) into ``dest_dir`` (rejecting any path-traversal members)."""
    dest = Path(dest_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)

    for shard in shard_paths:
        with tarfile.open(shard, mode="r") as tf:
            for member in tf.getmembers():
                target = (dest / member.name).resolve()
                if not str(target).startswith(str(dest)):
                    raise ValueError(f"Unsafe tar member path rejected: {member.name}")
            tf.extractall(path=dest)

    return dest / "manifest.csv"


# ==============================================================================
# 3. CLI Entrypoint
# ==============================================================================


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 1.3: Optionally apply 1.3x aligned face crop (224x224 PNG) & pack .tar shards for Colab Pro."
    )
    parser.add_argument(
        "--config",
        default="configs/datasets.yaml",
        help="Path to datasets YAML configuration.",
    )
    parser.add_argument(
        "--subset",
        choices=["fast_debug", "dev", "full"],
        default="dev",
        help="Stratified subset preset to pack (default: dev = 12,000 images, ~1.2 GB raw).",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Optional existing manifest CSV to pack (otherwise built from --subset).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output folder for .tar shard(s) + manifest.csv.",
    )
    parser.add_argument(
        "--face-crop",
        action="store_true",
        help="Apply aligned face cropping (1.3x margin -> 224x224 PNG) before packing.",
    )
    parser.add_argument(
        "--crop-margin",
        type=float,
        default=1.3,
        help="Face bounding-box expansion margin (default: 1.3).",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=224,
        help="Output square PNG size when --face-crop is enabled (default: 224).",
    )
    parser.add_argument(
        "--detector",
        choices=["ffhq_aligned", "auto", "mtcnn", "opencv"],
        default="ffhq_aligned",
        help="Face bounding-box detector backend (default: ffhq_aligned).",
    )
    parser.add_argument(
        "--images-per-shard",
        type=int,
        default=0,
        help="Max images per .tar shard (0 = pack into a single .tar file).",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed override.")
    parser.add_argument(
        "--paired",
        action="store_true",
        help="Enable paired train mode (match XXXXX.png from DFG_FFHQ_ROOT for train fakes only).",
    )
    parser.add_argument(
        "--paired-ffhq-root",
        default=None,
        help="Explicit FFHQ 256x256 root directory for paired train mode.",
    )
    parser.add_argument(
        "--check-stats",
        action="store_true",
        help="Run and save statistical representativeness report alongside the packed shards.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    cfg = load_yaml_config(args.config)

    full_df: pd.DataFrame | None = None
    if args.manifest:
        subset_df = load_manifest(args.manifest)
    else:
        subset_df, full_df = build_subset_manifest(
            subset=args.subset,
            config_path=args.config,
            seed=args.seed,
            paired_ffhq_root=args.paired_ffhq_root,
            paired_mode=args.paired,
            config=cfg,
        )

    margin_tag = str(args.crop_margin).replace(".", "p")
    variant_tag = (
        f"{args.subset}_facecrop_{margin_tag}x_{args.image_size}"
        if args.face_crop
        else f"{args.subset}_raw_256"
    )
    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else Path(cfg["paths"]["shards_root"]) / f"step01_hqreenact_{variant_tag}"
    )

    result = pack_subset_to_tar_shards(
        manifest_df=subset_df,
        output_dir=out_dir,
        subset_name=variant_tag,
        face_crop=args.face_crop,
        crop_margin=args.crop_margin,
        image_size=args.image_size,
        detector=args.detector,
        images_per_shard=args.images_per_shard,
        show_progress=True,
    )

    print(
        f"[Step 1.3 OK] Packed {result['num_images']} images into {len(result['shard_paths'])} shard(s) "
        f"({result['metadata']['total_mb']:.2f} MB) -> {out_dir}"
    )
    print(f"[Step 1.3 OK] Standalone manifest: {result['manifest_path']}")
    print(
        "  [Colab Pro Hint] Upload the .tar shard(s) to Google Drive, then unpack to /content/ SSD:\n"
        f"    !mkdir -p /content/datasets && tar -xf /content/drive/MyDrive/sy23_gend/shards/{out_dir.name}/hqreenact_*.tar -C /content/datasets"
    )

    if args.check_stats and full_df is not None:
        report = check_subset_representativeness(
            subset_df,
            full_df,
            image_size=args.image_size,
            seed=int(args.seed if args.seed is not None else cfg["hqreenact"].get("seed", 42)),
        )
        print("\n" + format_representativeness_report(report))
        (out_dir / "representativeness.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
