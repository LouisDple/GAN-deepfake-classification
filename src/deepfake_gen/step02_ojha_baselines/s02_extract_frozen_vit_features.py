"""Step 2.2 — Frozen ViT-L/14 Feature Extraction & Resumable .npy Cache.

================================================================================
PURPOSE IN THE CROSS-GENERATOR PIPELINE (STEP 2)
================================================================================
Extracts frozen, L2-normalized 1024-d CLS embeddings for every image in a Step 1
manifest (e.g. ``dev`` = 12,000 images) under ``clean`` or any GenD Sec. 4.6
degradation condition (``jpeg_q80``, ``jpeg_q40``, ``blur_sigma_1``, ``resize_112``...).

Why caching to ``.npy`` is a huge win on Google Colab Pro:
  - A ``12,000 x 1024`` ``float16`` feature matrix weighs only **~24 MB**!
  - Extracting features ONCE on Colab Pro GPU (``L4``/``A100`` in ``bfloat16``)
    takes ~1–2 minutes and auto-saves/resumes directly to synced Google Drive.
  - Once cached, ALL downstream Step 2.3/2.4 evaluations (``6x6`` transfer matrix,
    Nested LOAO, Cross-Family, Cosine k-NN ``k=1,3,5,9``, Linear Probing) run in
    **seconds** on either Colab or your local Ubuntu CPU without ever re-reading images!

================================================================================
WHERE TO RUN (LOCAL CPU vs. GOOGLE COLAB PRO)
================================================================================
- **LOCAL LINUX CPU:** Only run with ``--backbone dummy_cpu`` or ``--dry-run --max-batches 2``
  for smoke tests. Do NOT run full ``clip_vit_l14`` / ``dinov2_vit_l14`` extraction on CPU!
- **GOOGLE COLAB PRO (L4 / A100 GPU):** Recommended for ``clip_vit_l14`` and
  ``dinov2_vit_l14`` (auto-uses native ``bfloat16`` on L4/A100, ``float16`` on T4).

================================================================================
HOW TO EXECUTE IN YOUR UBUNTU TERMINAL (SIMPLE COMMANDS)
================================================================================
Run ``source .venv/bin/activate`` once in your terminal, then:

1. Local CPU smoke test (zero downloads, 2 batches, writes nothing):
     python3 src/deepfake_gen/step02_ojha_baselines/s02_extract_frozen_vit_features.py --manifest runs/step01_data_preparation/manifests/hqreenact_fast_debug_zero_leakage_manifest.csv --backbone dummy_cpu --device cpu --dry-run --max-batches 2

2. On Google Colab Pro GPU (extract clean CLIP ViT-L/14 features for dev):
     python3 src/deepfake_gen/step02_ojha_baselines/s02_extract_frozen_vit_features.py --manifest /content/manifest_colab.csv --root-dir /content/drive/MyDrive/sy23/projet/githubrepo --backbone clip_vit_l14 --degradation clean

================================================================================
CLI OPTIONS
================================================================================
  --manifest PATH        Step 1 manifest CSV (required)
  --root-dir PATH        Optional root directory resolving relative manifest image paths
  --backbone NAME        clip_vit_l14 | dinov2_vit_l14 | dummy_cpu (default: clip_vit_l14)
  --subset-tag STR       Tag used in cache filename (default: inferred from manifest name)
  --degradation NAME     clean | blur_sigma_<f> | jpeg_q<int> | resize_<int> (default: clean)
  --output-dir PATH      Cache output directory (default: runs/step02_ojha_baselines/features)
  --batch-size INT       Batch size (default: 128 on GPU, 32 on dummy/CPU)
  --num-workers INT      DataLoader workers on PyTorch (default: 2)
  --device NAME          auto | cpu | cuda (default: auto)
  --dtype NAME           auto | bfloat16 | float16 | float32 (default: auto)
  --save-dtype NAME      float16 (default, ~24 MB) | float32
  --force                Re-extract even if a valid complete cache already exists
  --dry-run              Run --max-batches batches without saving files
  --max-batches INT      Limit batches when --dry-run is set (default: 2)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from tqdm import tqdm

from deepfake_gen.step01_data_preparation.s01_build_zero_leakage_manifest_and_protocols import (
    load_manifest,
)
from deepfake_gen.step01_data_preparation.s02_augmentations_and_degradation_suite import (
    get_eval_degradation,
)
from deepfake_gen.step01_data_preparation.s04_pytorch_dataset_and_paired_batch_sampler import (
    HQReenactDataset,
)
from deepfake_gen.step02_ojha_baselines.s01_vision_backbone_loader import (
    BACKBONE_SPECS,
    HAS_TORCH,
    get_backbone_spec,
    load_vision_backbone,
)
from deepfake_gen.utils.io import detect_runtime_env, load_yaml_config


def compute_manifest_signature(
    df: pd.DataFrame,
    backbone_name: str,
    degradation: str,
) -> str:
    """Deterministic MD5 signature ensuring cached .npy features match exact row order & settings."""
    h = hashlib.md5()
    h.update(f"{backbone_name}|{degradation}|{len(df)}\n".encode("utf-8"))
    for p, lbl, atk, sp in zip(
        df["path"].astype(str),
        df["label"].astype(int),
        df["attack"].astype(str),
        df["split"].astype(str),
    ):
        # Use only the suffix after 'data/' if present so Ubuntu & Colab paths yield the same hash.
        norm_p = p.replace("\\", "/")
        for marker in ("data/datasetfake256/", "data/real_256/"):
            if marker in norm_p:
                norm_p = norm_p[norm_p.index(marker) :]
                break
        h.update(f"{norm_p}|{lbl}|{atk}|{sp}\n".encode("utf-8"))
    return h.hexdigest()


def feature_cache_paths(
    output_dir: str | Path,
    backbone_name: str,
    subset_tag: str,
    degradation: str,
) -> tuple[Path, Path]:
    """Return canonical ``(npy_path, meta_json_path)`` for a feature cache entry."""
    out = Path(output_dir)
    deg_clean = degradation.strip().lower().replace(".", "p")
    stem = f"{backbone_name}_{subset_tag}_{deg_clean}"
    return out / f"{stem}_feats.npy", out / f"{stem}_meta.json"


def load_cached_features(
    npy_path: str | Path,
    meta_path: str | Path | None = None,
    expected_signature: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load cached L2-normalized features as float32 array and verify optional signature."""
    npy = Path(npy_path)
    if not npy.is_file():
        raise FileNotFoundError(f"Feature cache file not found: {npy}")
    meta: dict[str, Any] = {}
    if meta_path is not None and Path(meta_path).is_file():
        meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        if expected_signature and meta.get("signature") != expected_signature:
            raise ValueError(
                f"Feature cache signature mismatch for {npy.name}: "
                f"expected {expected_signature}, found {meta.get('signature')}."
            )
    feats = np.asarray(np.load(npy), dtype=np.float32)
    return feats, meta


def extract_features_to_cache(
    manifest: pd.DataFrame | str | Path,
    backbone_name: str = "clip_vit_l14",
    output_dir: str | Path = "runs/step02_ojha_baselines/features",
    subset_tag: str = "dev",
    degradation: str = "clean",
    root_dir: str | Path | None = None,
    batch_size: int = 128,
    num_workers: int = 2,
    device: str = "auto",
    dtype: Literal["auto", "bfloat16", "float16", "float32"] = "auto",
    save_dtype: Literal["float16", "float32"] = "float16",
    force: bool = False,
    dry_run: bool = False,
    max_batches: int = 2,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Extract L2-normalized frozen CLS features into a resumable ``.npy`` cache."""
    df = manifest.reset_index(drop=True) if isinstance(manifest, pd.DataFrame) else load_manifest(manifest)
    n_total = len(df)
    spec = get_backbone_spec(backbone_name)
    sig = compute_manifest_signature(df, backbone_name=spec.name, degradation=degradation)

    out_dir = Path(output_dir)
    npy_path, meta_path = feature_cache_paths(out_dir, spec.name, subset_tag, degradation)

    # Fast cache hit check (skip extraction if already 100% complete for the same manifest signature).
    if (not dry_run) and (not force) and npy_path.is_file() and meta_path.is_file():
        existing_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            existing_meta.get("signature") == sig
            and int(existing_meta.get("done", 0)) == n_total
            and existing_meta.get("complete") is True
        ):
            return {
                "status": "cache_hit",
                "npy_path": npy_path,
                "meta_path": meta_path,
                "num_images": n_total,
                "feature_dim": spec.feature_dim,
                "elapsed_s": 0.0,
                "meta": existing_meta,
            }

    # Check partial resume point.
    start_idx = 0
    if (not dry_run) and (not force) and npy_path.is_file() and meta_path.is_file():
        existing_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if existing_meta.get("signature") == sig and 0 < int(existing_meta.get("done", 0)) < n_total:
            start_idx = int(existing_meta["done"])

    deg_tfm = get_eval_degradation(degradation, image_size=spec.image_size)
    use_torch_path = HAS_TORCH and spec.name != "dummy_cpu"
    env = detect_runtime_env()

    backbone = load_vision_backbone(
        backbone_name=spec.name,
        device=device,
        pretrained=True,
        freeze=True,
    )

    resolved_device = (
        ("cuda" if (use_torch_path and env["cuda_available"]) else "cpu")
        if device == "auto"
        else device
    )
    resolved_dtype = env["recommended_dtype"] if dtype == "auto" else dtype
    if resolved_device == "cpu":
        resolved_dtype = "float32"

    np_save_dtype = np.float16 if save_dtype == "float16" else np.float32
    memmap_feats = None
    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        if start_idx == 0:
            memmap_feats = np.lib.format.open_memmap(
                npy_path, mode="w+", dtype=np_save_dtype, shape=(n_total, spec.feature_dim)
            )
        else:
            memmap_feats = np.load(npy_path, mmap_mode="r+")

    sub_df = df.iloc[start_idx:].reset_index(drop=True)
    ds = HQReenactDataset(
        manifest=sub_df,
        root_dir=root_dir,
        transform=deg_tfm,
        return_metadata=False,
        output_format="torch" if use_torch_path else "numpy",
        norm_mean=spec.mean,
        norm_std=spec.std,
        verify_files=False,
    )

    t0 = time.perf_counter()
    processed = start_idx
    batches_run = 0

    def _write_progress(done_count: int, complete: bool) -> dict[str, Any]:
        meta_obj = {
            "backbone": spec.name,
            "subset_tag": subset_tag,
            "degradation": degradation,
            "feature_dim": spec.feature_dim,
            "num_images": n_total,
            "done": int(done_count),
            "complete": bool(complete),
            "save_dtype": save_dtype,
            "compute_dtype": resolved_dtype,
            "device": resolved_device,
            "signature": sig,
        }
        if not dry_run:
            meta_path.write_text(json.dumps(meta_obj, indent=2), encoding="utf-8")
        return meta_obj

    pbar = tqdm(
        total=n_total,
        initial=start_idx,
        desc=f"Extract {spec.name} [{degradation}]",
        unit="img",
        disable=not show_progress,
    )

    try:
        if use_torch_path:
            import torch  # type: ignore[import-not-found]
            from torch.utils.data import DataLoader  # type: ignore[import-not-found]

            amp_dtype = (
                torch.bfloat16
                if resolved_dtype == "bfloat16"
                else (torch.float16 if resolved_dtype == "float16" else torch.float32)
            )
            use_amp = resolved_device == "cuda" and amp_dtype != torch.float32
            dl = DataLoader(
                ds,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers if resolved_device == "cuda" else 0,
                pin_memory=(resolved_device == "cuda"),
            )
            with torch.inference_mode():
                for imgs, _ in dl:
                    imgs = imgs.to(resolved_device, non_blocking=True)
                    if use_amp:
                        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                            feats_t = backbone.extract_features(imgs, l2_normalize=True)
                    else:
                        feats_t = backbone.extract_features(imgs, l2_normalize=True)
                    feats_np = feats_t.float().cpu().numpy()
                    bs = len(feats_np)
                    if memmap_feats is not None:
                        memmap_feats[processed : processed + bs] = feats_np.astype(np_save_dtype)
                    processed += bs
                    batches_run += 1
                    pbar.update(bs)
                    if (not dry_run) and batches_run % 5 == 0 and memmap_feats is not None:
                        memmap_feats.flush()
                        _write_progress(processed, complete=False)
                    if dry_run and batches_run >= max_batches:
                        break
        else:
            # Pure NumPy batched path (used by dummy_cpu locally without PyTorch).
            n_rem = len(ds)
            for offset in range(0, n_rem, batch_size):
                end = min(n_rem, offset + batch_size)
                batch_imgs = np.stack([ds[i][0] for i in range(offset, end)], axis=0)
                feats_np = backbone.extract_features(batch_imgs, l2_normalize=True)
                bs = len(feats_np)
                if memmap_feats is not None:
                    memmap_feats[processed : processed + bs] = feats_np.astype(np_save_dtype)
                processed += bs
                batches_run += 1
                pbar.update(bs)
                if (not dry_run) and batches_run % 5 == 0 and memmap_feats is not None:
                    memmap_feats.flush()
                    _write_progress(processed, complete=False)
                if dry_run and batches_run >= max_batches:
                    break
    finally:
        pbar.close()

    elapsed = time.perf_counter() - t0
    if memmap_feats is not None:
        memmap_feats.flush()
    final_meta = _write_progress(processed, complete=(not dry_run and processed == n_total))

    return {
        "status": "dry_run" if dry_run else "extracted",
        "npy_path": None if dry_run else npy_path,
        "meta_path": None if dry_run else meta_path,
        "num_images": n_total,
        "processed": processed,
        "feature_dim": spec.feature_dim,
        "elapsed_s": round(elapsed, 2),
        "meta": final_meta,
    }


def _infer_subset_tag(manifest_path: str | Path) -> str:
    stem = Path(manifest_path).stem
    for tag in ("fast_debug", "dev", "full"):
        if tag in stem:
            return tag
    return "custom"


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 2.2: Extract frozen L2-normalized ViT-L/14 CLS features into resumable .npy cache."
    )
    parser.add_argument("--manifest", required=True, help="Step 1 manifest CSV path.")
    parser.add_argument("--root-dir", default=None, help="Root folder resolving relative image paths.")
    parser.add_argument(
        "--config",
        default="configs/exp_ojha_baseline.yaml",
        help="Experiment YAML config (default: configs/exp_ojha_baseline.yaml).",
    )
    parser.add_argument(
        "--backbone",
        choices=sorted(BACKBONE_SPECS.keys()),
        default="clip_vit_l14",
        help="Backbone name (default: clip_vit_l14).",
    )
    parser.add_argument("--subset-tag", default=None, help="Cache tag (e.g. fast_debug, dev, full).")
    parser.add_argument(
        "--degradation",
        default="clean",
        help="Evaluation degradation: clean | jpeg_q80 | jpeg_q40 | blur_sigma_1 | resize_112 | ...",
    )
    parser.add_argument("--output-dir", default=None, help="Output folder for .npy feature caches.")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size override.")
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader workers override.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--dtype",
        choices=["auto", "bfloat16", "float16", "float32"],
        default="auto",
    )
    parser.add_argument("--save-dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--force", action="store_true", help="Ignore existing cache and re-extract.")
    parser.add_argument("--dry-run", action="store_true", help="Run --max-batches batches without saving.")
    parser.add_argument("--max-batches", type=int, default=2, help="Batches to run in --dry-run mode.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    cfg = load_yaml_config(args.config)
    ext_cfg = cfg["extraction"]

    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else Path(cfg["experiment"]["runs_dir"]) / "features"
    )
    subset_tag = args.subset_tag or _infer_subset_tag(args.manifest)
    batch_size = int(
        args.batch_size
        if args.batch_size is not None
        else (32 if args.backbone == "dummy_cpu" else ext_cfg.get("batch_size", 128))
    )
    num_workers = int(
        args.num_workers if args.num_workers is not None else ext_cfg.get("num_workers", 2)
    )

    env = detect_runtime_env()
    if args.backbone != "dummy_cpu" and (not env["cuda_available"]) and (not args.dry_run):
        print(
            "[WARNING — COLAB PRO GPU RECOMMENDED] Extracting real ViT-L/14 features on local CPU is very slow.\n"
            "  Run on Google Colab Pro (L4/A100 GPU) or use '--backbone dummy_cpu' / '--dry-run' locally."
        )

    res = extract_features_to_cache(
        manifest=args.manifest,
        backbone_name=args.backbone,
        output_dir=out_dir,
        subset_tag=subset_tag,
        degradation=args.degradation,
        root_dir=args.root_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        device=args.device,
        dtype=args.dtype,
        save_dtype=args.save_dtype,
        force=args.force,
        dry_run=args.dry_run,
        max_batches=args.max_batches,
        show_progress=True,
    )

    if res["status"] == "cache_hit":
        print(f"[Step 2.2 CACHE HIT] Reusing complete cache: {res['npy_path']} ({res['num_images']} x {res['feature_dim']})")
    elif res["status"] == "dry_run":
        print(
            f"[Step 2.2 DRY RUN OK] Processed {res['processed']}/{res['num_images']} images "
            f"({args.backbone}, {args.degradation}) in {res['elapsed_s']:.2f}s (no files written)."
        )
    else:
        size_mb = Path(res["npy_path"]).stat().st_size / (1024 ** 2)
        print(
            f"[Step 2.2 OK] Extracted {res['num_images']} x {res['feature_dim']} features "
            f"in {res['elapsed_s']:.1f}s ({size_mb:.2f} MB) -> {res['npy_path']}"
        )


if __name__ == "__main__":
    main()
