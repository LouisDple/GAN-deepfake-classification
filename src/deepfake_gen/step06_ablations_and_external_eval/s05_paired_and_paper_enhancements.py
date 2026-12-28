"""Step 6.5 — Paper-Faithful Enhancements: Paired FFHQ Training, SLERP, Ojha-Exact 768d+Aug & Multi-Layer CLIP.

================================================================================
PURPOSE IN STEP 6
================================================================================
Exploits every remaining high-leverage technique directly verified from the
project's four reference papers (GenD 2025, Unlocking CLIP 2025, Ojha CVPR 2023,
UCF-Net) that was NOT yet activated in Steps 2–4:

  1. **True Paired Real-Fake Training (GenD Sec. 4.4) via Public FFHQ-256:**
     Automatically fetches ONLY the exact unique ``source_id`` FFHQ-256 PNGs
     referenced by the ``train`` fakes (``4,200`` images out of ``70,000``) from
     the ungated HuggingFace mirror ``merkol/ffhq-256`` (with graceful fallback
     to ``marcosv/ffhq-dataset``), verifies 0% subject overlap into ``val/test``
     via Step 1's ``build_paired_train_manifest`` + ``verify_zero_subject_leakage``,
     and applies identity pairing to BOTH GenD and Ojha training!
  2. **Hyperspherical SLERP Latent Augmentation (Yermakov et al., 2025 Sec. 3.6):**
     Applies differentiable same-class Spherical Linear Interpolation on the L2
     hypersphere during GenD training to smooth inter-generator manifolds.
  3. **Multi-Family HQReenact Training (GenD Sec. 4.5 & BIOSIG Exp 9):**
     Trains on ALL 5 diverse Warping + Latent generators
     (``DaGAN, MCNet, MRFA, TPSMM, HyperReenact`` -> unseen ``val/test = LIA``)
     instead of only 1 or 4 generators from a single family.
  4. **Ojha-Exact (CVPR 2023 Sec. 4 & 5) + Multi-Layer Hierarchical CLIP:**
     - **768-d CLIP projection** (keeping ``visual.proj`` intact, exact Ojha CVPR 2023)
       vs. **1024-d pre-projection CLS** vs. **Multi-Layer CLIP (``L12+L18+L24``, 3072-d)**
     - **Wang/Ojha Blur+JPEG (``p=0.5``) training augmentations** (`1 clean + 2 aug`
       passes on the frozen backbone) + **Paired FFHQ real-fake training bank**!
     - Exports portable ``.joblib`` bundles so Step 6.3 evaluates every single
       enhanced model zero-shot on fair-crop DF40 Tier 5 with 95% bootstrap CIs!

================================================================================
WHERE TO RUN
================================================================================
- **LOCAL LINUX CPU:** ``--backbone dummy_cpu --dry-run --device cpu --no-download``
  runs all pairing, Ojha-Aug, SLERP, and multi-family codepaths deterministically
  in < 5 seconds without PyTorch or downloads.
- **GOOGLE COLAB PRO (L4 / A100 GPU):** Runs end-to-end in ~12–15 minutes with
  automatic resumable checkpoints on Google Drive.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import gc
import json
import os
import shutil
import time
import urllib.request
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from PIL import Image

from deepfake_gen.step01_data_preparation.s01_build_zero_leakage_manifest_and_protocols import (
    apply_protocol_fold,
    build_paired_train_manifest,
    load_manifest,
    verify_zero_subject_leakage,
)
from deepfake_gen.step01_data_preparation.s02_augmentations_and_degradation_suite import (
    Resize,
    build_train_augmentations,
    get_eval_degradation,
)
from deepfake_gen.step01_data_preparation.s04_pytorch_dataset_and_paired_batch_sampler import (
    HQReenactDataset,
    build_dataloader,
)
from deepfake_gen.step02_ojha_baselines.s01_vision_backbone_loader import (
    DummyCPUBackbone,
    get_backbone_spec,
    l2_normalize_numpy,
    load_vision_backbone,
)
from deepfake_gen.step02_ojha_baselines.s03_ojha_cosine_knn_and_linear_probe import (
    LinearProbeClassifier,
)
from deepfake_gen.step03_gend_training.s03_train_gend_colab_trainer import (
    resolve_protocol_fold,
    resolve_training_precision,
    train_gend_fold,
)
from deepfake_gen.step03_gend_training.s04_evaluate_gend_checkpoints import (
    evaluate_gend_checkpoint,
)
from deepfake_gen.step06_ablations_and_external_eval.s01_biosig_classifiers_and_naive_cnn import (
    BiosigRBFSVCClassifier,
    _fit_and_calibrate_any,
    load_biosig_model_bundle,
    score_biosig_model_bundle,
)
from deepfake_gen.utils.io import load_yaml_config, resolve_repo_root, seed_everything
from deepfake_gen.utils.metrics import compute_detection_metrics

try:
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

IMAGE_EXTS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
FEATURE_MODES: tuple[str, ...] = ("cls_1024", "proj_768", "multilayer_l12_18_24")
DEFAULT_ENH_DEGRADATIONS: tuple[str, ...] = (
    "clean",
    "jpeg_q40",
    "blur_sigma_2",
    "resize_64",
)
MULTILAYER_CLIP_LAYERS: tuple[int, int, int] = (12, 18, 24)


def _feature_dim_for_mode(feature_mode: str, base_dim: int = 1024) -> int:
    m = str(feature_mode).strip().lower()
    if m == "proj_768":
        return 768
    if m == "multilayer_l12_18_24":
        return 3 * int(base_dim)
    if m == "cls_1024":
        return int(base_dim)
    raise ValueError(f"Unknown feature_mode '{feature_mode}'. Expected one of {FEATURE_MODES}.")


def _cleanup_gpu() -> None:
    gc.collect()
    if HAS_TORCH and torch.cuda.is_available():
        torch.cuda.empty_cache()


# ==============================================================================
# 1. Public FFHQ-256 Paired Source Fetcher & Zero-Leakage Paired Manifest Builder
# ==============================================================================


def _existing_ffhq_stems(ffhq_dir: Path) -> set[str]:
    if not ffhq_dir.is_dir():
        return set()
    stems: set[str] = set()
    for p in ffhq_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            stems.add(p.stem)
    return stems


def _download_ffhq_via_hf_datasets(
    needed_ids: set[int],
    ffhq_dir: Path,
    repo_id: str = "merkol/ffhq-256",
) -> int:
    """Stream public ungated ``merkol/ffhq-256`` and write ONLY ``needed_ids`` PNGs."""
    from datasets import load_dataset  # type: ignore[import-not-found]

    if not needed_ids:
        return 0
    max_needed = max(needed_ids)
    remaining = set(needed_ids)
    ffhq_dir.mkdir(parents=True, exist_ok=True)
    resampling = getattr(Image, "Resampling", Image).BICUBIC

    print(
        f"[Step 6.5 FFHQ Fetch] Streaming {repo_id} to save {len(remaining)} exact train source_ids "
        f"(max_id={max_needed:05d}) -> {ffhq_dir}",
        flush=True,
    )
    ds = load_dataset(repo_id, split="train", streaming=True)
    saved = 0
    t0 = time.perf_counter()
    for idx, sample in enumerate(ds):
        if idx > max_needed or not remaining:
            break
        if idx not in remaining:
            continue
        img = sample.get("image")
        if img is None:
            continue
        if not isinstance(img, Image.Image):
            img = Image.fromarray(np.asarray(img))
        img_rgb = img.convert("RGB")
        if img_rgb.size != (256, 256):
            img_rgb = img_rgb.resize((256, 256), resample=resampling)
        out_path = ffhq_dir / f"{idx:05d}.png"
        tmp_path = ffhq_dir / f".tmp_{idx:05d}.png"
        img_rgb.save(tmp_path, format="PNG")
        tmp_path.replace(out_path)
        remaining.discard(idx)
        saved += 1
        if saved % 500 == 0 or not remaining:
            elapsed = time.perf_counter() - t0
            print(
                f"  [FFHQ Fetch] Saved {saved}/{len(needed_ids)} paired sources "
                f"(row={idx:05d}, {elapsed:.1f}s)",
                flush=True,
            )
    return saved


def _download_single_marcosv_ffhq(
    idx: int,
    ffhq_dir: Path,
    repo_id: str = "marcosv/ffhq-dataset",
) -> bool:
    part = (idx // 10000) + 1
    fname = f"{idx:05d}.png"
    out_path = ffhq_dir / fname
    if out_path.is_file():
        return True
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/Part{part}/{fname}"
    tmp_path = ffhq_dir / f".tmp_{fname}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "deepfake-gen-research/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        with open(tmp_path, "wb") as f:
            f.write(data)
        resampling = getattr(Image, "Resampling", Image).BICUBIC
        with Image.open(tmp_path) as im:
            rgb = im.convert("RGB")
            if rgb.size != (256, 256):
                rgb = rgb.resize((256, 256), resample=resampling)
            rgb.save(out_path, format="PNG")
        tmp_path.unlink(missing_ok=True)
        return True
    except Exception:
        tmp_path.unlink(missing_ok=True)
        return False


def _download_ffhq_via_fallback_urls(
    needed_ids: set[int],
    ffhq_dir: Path,
    repo_id: str = "marcosv/ffhq-dataset",
    max_workers: int = 8,
) -> int:
    """Fallback direct HTTP fetcher from ``marcosv/ffhq-dataset`` (resized bicubic to 256x256)."""
    if not needed_ids:
        return 0
    ffhq_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[Step 6.5 FFHQ Fallback] Fetching {len(needed_ids)} FFHQ images via {repo_id} "
        f"(workers={max_workers}) -> {ffhq_dir}",
        flush=True,
    )
    saved = 0
    ordered = sorted(needed_ids)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_download_single_marcosv_ffhq, idx, ffhq_dir, repo_id): idx for idx in ordered}
        for i, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
            if fut.result():
                saved += 1
            if i % 500 == 0 or i == len(ordered):
                print(f"  [FFHQ Fallback] Progress {i}/{len(ordered)} (saved={saved})", flush=True)
    return saved


def prepare_paired_ffhq_manifest(
    manifest: str | Path | pd.DataFrame,
    ffhq_dir: str | Path,
    output_dir: str | Path,
    repo_id: str = "merkol/ffhq-256",
    fallback_repo_id: str = "marcosv/ffhq-dataset",
    allow_download: bool = True,
    datasets_config: str | Path = "configs/datasets.yaml",
) -> dict[str, Any]:
    """Fetch exact train-only FFHQ source PNGs & build a verified zero-leakage paired manifest.

    Guarantees:
      - NEVER fetches or replaces any ``val`` or ``test`` identity.
      - Resumes instantaneously if all needed ``source_id`` PNGs already exist in ``ffhq_dir``.
      - Uses Step 1's ``build_paired_train_manifest(..., replace_train_reals=True)`` and
        ``verify_zero_subject_leakage(paired_df)``.
    """
    df = manifest.copy() if isinstance(manifest, pd.DataFrame) else load_manifest(manifest)
    verify_zero_subject_leakage(df)

    ffhq_path = Path(ffhq_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_fakes = df[(df["split"] == "train") & (df["label"] == 1)]
    needed_stems = sorted({str(s).strip() for s in train_fakes["source_id"].astype(str) if str(s).strip()})

    # Strict guardrail: assert none of needed_stems appear in val/test before downloading.
    val_test = df[df["split"].isin(["val", "test"])]
    protected = {str(s) for s in val_test["source_id"].astype(str) if str(s)} | {
        str(s) for s in val_test["target_id"].astype(str) if str(s)
    }
    overlap = set(needed_stems) & protected
    if overlap:
        raise ValueError(f"Leakage detected: {len(overlap)} train source_ids also appear in val/test!")

    existing_stems = _existing_ffhq_stems(ffhq_path)
    missing_stems = [s for s in needed_stems if s not in existing_stems]
    n_downloaded = 0

    if missing_stems and allow_download:
        needed_ints = {int(s) for s in missing_stems if s.isdigit()}
        if needed_ints:
            try:
                n_downloaded = _download_ffhq_via_hf_datasets(needed_ints, ffhq_path, repo_id=repo_id)
            except Exception as exc:
                print(
                    f"[Step 6.5 FFHQ Warning] HF datasets streaming failed ({type(exc).__name__}: {exc}); "
                    f"falling back to direct URL download from {fallback_repo_id}.",
                    flush=True,
                )
                n_downloaded = _download_ffhq_via_fallback_urls(
                    needed_ints, ffhq_path, repo_id=fallback_repo_id
                )

    existing_after = _existing_ffhq_stems(ffhq_path)
    matched_stems = [s for s in needed_stems if s in existing_after]
    if not matched_stems:
        raise FileNotFoundError(
            f"No paired FFHQ source images found in {ffhq_path} (needed {len(needed_stems)} IDs, "
            f"allow_download={allow_download})."
        )

    paired_df = build_paired_train_manifest(
        df,
        ffhq_root=ffhq_path,
        config_path=datasets_config,
        replace_train_reals=True,
        require_all=False,
    )
    verify_zero_subject_leakage(paired_df)

    paired_manifest_csv = out_dir / "paired_ffhq_manifest.csv"
    paired_df.to_csv(paired_manifest_csv, index=False)

    n_train_fakes_orig = int(len(train_fakes))
    n_train_fakes_paired = int(((paired_df["split"] == "train") & (paired_df["label"] == 1)).sum())
    n_train_reals_paired = int(((paired_df["split"] == "train") & (paired_df["label"] == 0)).sum())
    stats = {
        "ffhq_dir": ffhq_path.as_posix(),
        "paired_manifest_csv": paired_manifest_csv.as_posix(),
        "repo_id": repo_id,
        "n_unique_train_source_ids": int(len(needed_stems)),
        "n_already_present": int(len(needed_stems) - len(missing_stems)),
        "n_newly_downloaded": int(n_downloaded),
        "n_matched_unique_ids": int(len(matched_stems)),
        "match_rate_pct": round(100.0 * len(matched_stems) / max(1, len(needed_stems)), 2),
        "n_train_fakes_orig": n_train_fakes_orig,
        "n_train_fakes_paired": n_train_fakes_paired,
        "n_train_reals_paired": n_train_reals_paired,
        "zero_leakage_verified": True,
    }
    stats_path = out_dir / "paired_ffhq_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return {
        "paired_df": paired_df,
        "paired_manifest_csv": paired_manifest_csv,
        "stats": stats,
    }


# ==============================================================================
# 2. Enhanced Frozen Feature Extractor (1024-d CLS, Ojha-Exact 768-d, Multi-Layer)
# ==============================================================================


class _EnhancedFeatureExtractor:
    """Unified frozen ViT feature extractor supporting ``cls_1024``, ``proj_768``, and ``multilayer_l12_18_24``."""

    def __init__(
        self,
        backbone_name: str,
        feature_mode: str = "cls_1024",
        device: str = "auto",
        seed: int = 42,
    ) -> None:
        self.backbone_name = str(backbone_name).strip().lower()
        self.feature_mode = str(feature_mode).strip().lower()
        if self.feature_mode not in FEATURE_MODES:
            raise ValueError(f"Unsupported feature_mode '{feature_mode}'. Expected {FEATURE_MODES}.")
        self.spec = get_backbone_spec(self.backbone_name)
        self.feature_dim = _feature_dim_for_mode(self.feature_mode, base_dim=self.spec.feature_dim)
        self.seed = int(seed)
        self.is_dummy = self.backbone_name == "dummy_cpu" or (not HAS_TORCH)
        self.device = "cpu"
        self._dummy_models: list[DummyCPUBackbone] = []
        self._wrapper: Any = None
        self._proj_visual: Any = None
        self._proj_backend: str = ""
        self._hooks: list[Any] = []
        self._captured: dict[int, Any] = {}
        self._blocks: list[Any] = []
        self._post_ln: Any = None
        self._batch_first_hint: bool = True

        if self.is_dummy:
            if self.feature_mode == "proj_768":
                self._dummy_models = [DummyCPUBackbone(feature_dim=768, seed=self.seed + 768)]
            elif self.feature_mode == "multilayer_l12_18_24":
                self._dummy_models = [
                    DummyCPUBackbone(feature_dim=self.spec.feature_dim, seed=self.seed + l)
                    for l in MULTILAYER_CLIP_LAYERS
                ]
            else:
                self._dummy_models = [DummyCPUBackbone(feature_dim=self.spec.feature_dim, seed=self.seed)]
            return

        resolved_dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.device = resolved_dev

        if self.feature_mode == "proj_768":
            if self.backbone_name != "clip_vit_l14":
                raise ValueError("feature_mode='proj_768' is only defined for clip_vit_l14 (or dummy_cpu).")
            try:
                import open_clip  # type: ignore[import-not-found]

                full_model = open_clip.create_model(self.spec.model_id, pretrained=self.spec.pretrained)
                visual = full_model.visual
                # Keep visual.proj intact -> exact Ojha (CVPR 2023) 768-d projected CLIP representation!
                if hasattr(visual, "output_tokens"):
                    visual.output_tokens = False
                for p in visual.parameters():
                    p.requires_grad = False
                visual.eval().to(self.device)
                self._proj_visual = visual
                self._proj_backend = "open_clip"
            except ImportError:
                from transformers import CLIPModel  # type: ignore[import-not-found]

                full_hf = CLIPModel.from_pretrained(self.spec.hf_fallback)
                for p in full_hf.parameters():
                    p.requires_grad = False
                full_hf.eval().to(self.device)
                self._proj_visual = full_hf
                self._proj_backend = "hf_clip"
        else:
            self._wrapper = load_vision_backbone(
                self.backbone_name, device=self.device, pretrained=True, freeze=True
            )
            self._wrapper.eval()
            if self.feature_mode == "multilayer_l12_18_24":
                enc = self._wrapper.encoder
                backend = str(getattr(self._wrapper, "backend", ""))
                if backend == "open_clip":
                    self._blocks = list(enc.transformer.resblocks)
                    self._post_ln = getattr(enc, "ln_post", None)
                    self._batch_first_hint = bool(getattr(enc.transformer, "batch_first", False))
                elif backend == "timm_dinov2":
                    self._blocks = list(enc.blocks)
                    self._post_ln = getattr(enc, "norm", None)
                    self._batch_first_hint = True
                elif backend == "hf_clip":
                    self._blocks = list(enc.vision_model.encoder.layers)
                    self._post_ln = getattr(enc.vision_model, "post_layernorm", None)
                    self._batch_first_hint = True
                elif backend == "hf_dinov2":
                    self._blocks = list(enc.encoder.layer)
                    self._post_ln = getattr(enc, "layernorm", None)
                    self._batch_first_hint = True
                else:
                    raise ValueError(f"Unsupported backend '{backend}' for multilayer_l12_18_24.")

                n_blocks = len(self._blocks)
                for req_l in MULTILAYER_CLIP_LAYERS:
                    idx0 = min(n_blocks, max(1, int(req_l))) - 1

                    def _make_hook(lk: int):
                        def _hook(_mod: Any, _inp: Any, output: Any) -> None:
                            self._captured[lk] = output

                        return _hook

                    self._hooks.append(self._blocks[idx0].register_forward_hook(_make_hook(req_l)))

    def close(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._captured.clear()
        self._wrapper = None
        self._proj_visual = None
        _cleanup_gpu()

    def extract_batch(self, x: Any) -> np.ndarray:
        if self.is_dummy:
            if self.feature_mode == "multilayer_l12_18_24":
                parts = [m.extract_features(x, l2_normalize=True) for m in self._dummy_models]
                cat = np.concatenate(parts, axis=-1).astype(np.float32)
                return l2_normalize_numpy(cat)
            return np.asarray(self._dummy_models[0].extract_features(x, l2_normalize=True), dtype=np.float32)

        dev_is_cuda = str(self.device).startswith("cuda")
        amp_dtype = (
            torch.bfloat16
            if (dev_is_cuda and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        autocast_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=True)
            if dev_is_cuda
            else contextlib.nullcontext()
        )
        imgs = x.to(device=self.device, non_blocking=dev_is_cuda)
        bs = int(imgs.shape[0])

        with torch.no_grad():
            if self.feature_mode == "proj_768":
                with autocast_ctx:
                    if self._proj_backend == "open_clip":
                        out = self._proj_visual(imgs)
                        feat = out[0] if isinstance(out, tuple) else out
                    else:
                        feat = self._proj_visual.get_image_features(pixel_values=imgs)
                feat = F.normalize(feat.float(), p=2, dim=-1)
                return feat.cpu().numpy().astype(np.float32)

            if self.feature_mode == "cls_1024":
                with autocast_ctx:
                    feat = self._wrapper.extract_features(imgs, l2_normalize=True)
                return feat.float().cpu().numpy().astype(np.float32)

            # multilayer_l12_18_24
            self._captured.clear()
            with autocast_ctx:
                _ = self._wrapper.forward_cls(imgs)
            backend = str(getattr(self._wrapper, "backend", ""))
            layer_vecs: list[np.ndarray] = []
            for req_l in MULTILAYER_CLIP_LAYERS:
                hidden = self._captured[req_l]
                t = hidden[0] if isinstance(hidden, (tuple, list)) else hidden
                if backend == "open_clip":
                    if t.shape[0] != bs and t.shape[1] == bs:
                        t = t.transpose(0, 1)
                    elif t.shape[0] == bs and t.shape[1] == bs and not self._batch_first_hint:
                        t = t.transpose(0, 1)
                elif t.shape[0] != bs and t.shape[1] == bs:
                    t = t.transpose(0, 1)
                if self._post_ln is not None:
                    t = self._post_ln(t.to(dtype=next(self._post_ln.parameters()).dtype))
                cls_t = F.normalize(t[:, 0, :].float(), p=2, dim=-1)
                layer_vecs.append(cls_t.cpu().numpy().astype(np.float32))
            cat = np.concatenate(layer_vecs, axis=-1).astype(np.float32)
            return l2_normalize_numpy(cat)


def _extract_features_with_instance(
    extractor: _EnhancedFeatureExtractor,
    df: pd.DataFrame,
    root_dir: str | Path | None = None,
    transform: Any = None,
    batch_size: int = 64,
    num_workers: int = 0,
) -> np.ndarray:
    spec = extractor.spec
    tfm = transform if transform is not None else Resize(size=spec.image_size)
    out_fmt = "numpy" if extractor.is_dummy else "torch"
    ds = HQReenactDataset(
        manifest=df,
        root_dir=root_dir,
        transform=tfm,
        output_format=out_fmt,
        norm_mean=spec.mean,
        norm_std=spec.std,
    )
    chunks: list[np.ndarray] = []
    if extractor.is_dummy:
        for start in range(0, len(ds), max(1, batch_size)):
            end = min(len(ds), start + max(1, batch_size))
            arr = np.stack([ds[i]["image"] for i in range(start, end)], axis=0).astype(np.float32)
            chunks.append(extractor.extract_batch(arr))
    else:
        loader = build_dataloader(
            ds,
            batch_size=max(1, batch_size),
            shuffle=False,
            paired=False,
            drop_last=False,
            num_workers=num_workers,
            pin_memory=str(extractor.device).startswith("cuda"),
        )
        for batch in loader:
            chunks.append(extractor.extract_batch(batch["image"]))
    return np.concatenate(chunks, axis=0).astype(np.float32)


def extract_enhanced_external_features(
    backbone_name: str,
    feature_mode: str,
    df: pd.DataFrame,
    cache_path: str | Path | None = None,
    root_dir: str | Path | None = None,
    transform: Any = None,
    batch_size: int = 64,
    device: str = "auto",
    seed: int = 42,
) -> np.ndarray:
    """Extract (and optionally cache) L2-normalized features for ``cls_1024`` / ``proj_768`` / ``multilayer_l12_18_24``.

    Called directly by ``s03_external_dataset_builder_and_eval.py`` when evaluating Step 6.5
    Ojha-Exact 768-d & Multi-Layer `.joblib` bundles zero-shot on DF40 Tier 5.
    """
    spec = get_backbone_spec(backbone_name)
    exp_dim = _feature_dim_for_mode(feature_mode, base_dim=spec.feature_dim)
    cpath = Path(cache_path) if cache_path is not None else None
    if cpath is not None and cpath.is_file():
        arr = np.load(cpath)
        if arr.shape == (len(df), exp_dim):
            return arr.astype(np.float32, copy=False)

    extractor = _EnhancedFeatureExtractor(
        backbone_name=backbone_name, feature_mode=feature_mode, device=device, seed=seed
    )
    try:
        feats = _extract_features_with_instance(
            extractor=extractor,
            df=df,
            root_dir=root_dir,
            transform=transform,
            batch_size=batch_size,
            num_workers=0 if extractor.is_dummy else 2,
        )
    finally:
        extractor.close()

    if cpath is not None:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        np.save(cpath, feats)
    return feats


# ==============================================================================
# 3. Ojha-Exact (CVPR 2023) 768-d / Multi-Layer + Blur/JPEG Aug + Paired Training
# ==============================================================================


def _build_ojha_exact_train_augmentation(image_size: int = 224, seed: int = 42):
    """Exact Wang et al. (2020) / Ojha (CVPR 2023 Sec. 4) Blur+JPEG (p=0.5) + HFlip augmentation."""
    return build_train_augmentations(
        image_size=int(image_size),
        hflip_p=0.5,
        affine_p=0.0,
        blur_p=0.5,
        color_jitter_p=0.0,
        jpeg_p=0.5,
        jpeg_quality=(30, 100),
        seed=seed,
    )


def _export_portable_sklearn_bundle(
    path: Path,
    fitted_clf: Any,
    thr_val: float,
    backbone: str,
    feature_mode: str,
    protocol: str,
    fold_name: str,
    setup: str,
    classifier_tag: str,
    extra_meta: dict[str, Any] | None = None,
) -> None:
    est = getattr(fitted_clf, "_clf", None)
    if est is None:
        est = getattr(fitted_clf, "model_", None)
    if est is None:
        est = fitted_clf
    payload: dict[str, Any] = {
        "stage": "Step 6.5 Paper Enhancement",
        "setup": setup,
        "classifier_tag": classifier_tag,
        "backbone": backbone,
        "feature_mode": feature_mode,
        "protocol": protocol,
        "fold_name": fold_name,
        "thr_val": float(thr_val),
        "sklearn_estimator": est,
    }
    if extra_meta:
        payload.update(extra_meta)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, path, compress=3)


def run_ojha_enhanced_paired_and_aug(
    paired_manifest_df: pd.DataFrame,
    output_dir: str | Path,
    backbone: str = "clip_vit_l14",
    root_dir: str | Path | None = None,
    feature_modes: Sequence[str] = ("proj_768", "cls_1024", "multilayer_l12_18_24"),
    n_aug_passes: int = 2,
    degradations: Sequence[str] = DEFAULT_ENH_DEGRADATIONS,
    datasets_config: str | Path = "configs/datasets.yaml",
    batch_size: int = 64,
    device: str = "auto",
    resume: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Train & evaluate Ojha-Exact (768-d / 1024-d / Multi-Layer) + Blur/JPEG Aug + Paired FFHQ.

    Evaluates on strictly unseen ``LIA`` test images under ``multi_family_hq`` (``all_5_to_lia``,
    trained on all 5 diverse Warping+Latent generators with Paired FFHQ reals + Ojha Blur/JPEG
    augmented frozen features) and exports portable ``.joblib`` bundles for Step 6.3 DF40 Tier 5.
    """
    seed_everything(seed)
    out_dir = Path(output_dir)
    models_dir = out_dir / "ojha_enhanced_models"
    feat_cache_dir = out_dir / "feature_cache"
    models_dir.mkdir(parents=True, exist_ok=True)
    feat_cache_dir.mkdir(parents=True, exist_ok=True)

    p_res = out_dir / "ojha_enhanced_results.csv"
    p_deg = out_dir / "ojha_enhanced_degradation_robustness.csv"

    expected_bundles = [
        models_dir / f"{backbone}__{fm}__all_5_to_lia__{clf_tag}.joblib"
        for fm in feature_modes
        for clf_tag in ("ojha_lp", "biosig_rbf_svc")
    ]
    if resume and p_res.is_file() and p_deg.is_file() and all(bp.is_file() for bp in expected_bundles):
        valid = True
        for bp in expected_bundles:
            try:
                b = load_biosig_model_bundle(bp)
                dim = _feature_dim_for_mode(str(b.get("feature_mode", "cls_1024")))
                _ = score_biosig_model_bundle(b, np.zeros((2, dim), dtype=np.float32))
            except Exception:
                valid = False
                break
        if valid:
            print(
                f"[Step 6.5 Ojha-Enh RESUME] Verified & reusing {len(expected_bundles)} bundles in {models_dir}",
                flush=True,
            )
            return {
                "results_df": pd.read_csv(p_res),
                "degradation_df": pd.read_csv(p_deg),
                "models_dir": models_dir,
            }

    fold = resolve_protocol_fold("multi_family_hq", fold_name="all_5_to_lia", datasets_config=datasets_config)
    splits = apply_protocol_fold(paired_manifest_df, fold, real_policy="matched_attack")
    tr_df = splits["train"].reset_index(drop=True)
    va_df = splits["val"].reset_index(drop=True)
    te_df = splits["test"].reset_index(drop=True)

    y_tr_base = tr_df["label"].to_numpy(dtype=np.int64)
    y_va = va_df["label"].to_numpy(dtype=np.int64)
    y_te = te_df["label"].to_numpy(dtype=np.int64)

    mode_labels = {
        "proj_768": "E1: Ojha-Exact 768d + Aug + Paired",
        "cls_1024": "E2: Ojha 1024d + Aug + Paired",
        "multilayer_l12_18_24": "E3: Multi-Layer CLIP (L12+18+24) + Aug + Paired",
    }

    res_rows: list[dict[str, Any]] = []
    deg_rows: list[dict[str, Any]] = []

    for fm in feature_modes:
        print(
            f"\n--- [Step 6.5 Ojha-Enhanced | backbone={backbone} | mode={fm} | "
            f"protocol=multi_family_hq/all_5_to_lia | paired=True | aug_passes={n_aug_passes}] ---",
            flush=True,
        )
        extractor = _EnhancedFeatureExtractor(
            backbone_name=backbone, feature_mode=fm, device=device, seed=seed
        )
        num_w = 0 if extractor.is_dummy else 2
        img_sz = extractor.spec.image_size
        try:
            # 1) Clean + n_aug_passes Wang/Ojha Blur+JPEG (p=0.5) augmented passes on Paired train set
            x_tr_parts: list[np.ndarray] = []
            y_tr_parts: list[np.ndarray] = []

            clean_tr_cache = feat_cache_dir / f"{backbone}_{fm}_train_clean.npy"
            if clean_tr_cache.is_file():
                x_tr_clean = np.load(clean_tr_cache)
                if x_tr_clean.shape != (len(tr_df), extractor.feature_dim):
                    x_tr_clean = _extract_features_with_instance(
                        extractor, tr_df, root_dir=root_dir, transform=Resize(size=img_sz),
                        batch_size=batch_size, num_workers=num_w,
                    )
                    np.save(clean_tr_cache, x_tr_clean)
            else:
                x_tr_clean = _extract_features_with_instance(
                    extractor, tr_df, root_dir=root_dir, transform=Resize(size=img_sz),
                    batch_size=batch_size, num_workers=num_w,
                )
                np.save(clean_tr_cache, x_tr_clean)
            x_tr_parts.append(x_tr_clean)
            y_tr_parts.append(y_tr_base)

            for aug_i in range(max(0, int(n_aug_passes))):
                aug_cache = feat_cache_dir / f"{backbone}_{fm}_train_ojha_aug_{aug_i}.npy"
                if aug_cache.is_file():
                    x_aug = np.load(aug_cache)
                    if x_aug.shape != (len(tr_df), extractor.feature_dim):
                        x_aug = _extract_features_with_instance(
                            extractor, tr_df, root_dir=root_dir,
                            transform=_build_ojha_exact_train_augmentation(img_sz, seed=seed + 100 + aug_i),
                            batch_size=batch_size, num_workers=num_w,
                        )
                        np.save(aug_cache, x_aug)
                else:
                    x_aug = _extract_features_with_instance(
                        extractor, tr_df, root_dir=root_dir,
                        transform=_build_ojha_exact_train_augmentation(img_sz, seed=seed + 100 + aug_i),
                        batch_size=batch_size, num_workers=num_w,
                    )
                    np.save(aug_cache, x_aug)
                x_tr_parts.append(x_aug)
                y_tr_parts.append(y_tr_base)

            X_tr_aug = np.concatenate(x_tr_parts, axis=0).astype(np.float32)
            y_tr_aug = np.concatenate(y_tr_parts, axis=0).astype(np.int64)

            # 2) Clean unseen val (LIA) features
            val_cache = feat_cache_dir / f"{backbone}_{fm}_val_clean.npy"
            if val_cache.is_file() and np.load(val_cache).shape == (len(va_df), extractor.feature_dim):
                X_va = np.load(val_cache)
            else:
                X_va = _extract_features_with_instance(
                    extractor, va_df, root_dir=root_dir, transform=Resize(size=img_sz),
                    batch_size=batch_size, num_workers=num_w,
                )
                np.save(val_cache, X_va)

            # 3) Unseen test (LIA) features across clean + Sec. 4.6 degradations
            te_feats_by_deg: dict[str, np.ndarray] = {}
            for deg in degradations:
                deg_cache = feat_cache_dir / f"{backbone}_{fm}_test_{deg}.npy"
                if deg_cache.is_file() and np.load(deg_cache).shape == (len(te_df), extractor.feature_dim):
                    te_feats_by_deg[deg] = np.load(deg_cache)
                else:
                    tfm_deg = (
                        Resize(size=img_sz)
                        if deg == "clean"
                        else get_eval_degradation(deg, image_size=img_sz)
                    )
                    arr = _extract_features_with_instance(
                        extractor, te_df, root_dir=root_dir, transform=tfm_deg,
                        batch_size=batch_size, num_workers=num_w,
                    )
                    np.save(deg_cache, arr)
                    te_feats_by_deg[deg] = arr
        finally:
            extractor.close()

        # 4) Fit both Ojha Linear Probe AND BIOSIG RBF-SVC on augmented paired bank
        base_lbl = mode_labels.get(fm, f"Ojha-Enh ({fm})")
        clf_specs = [
            ("ojha_lp", f"{base_lbl} [LP]", LinearProbeClassifier(c_grid=(0.01, 0.1, 1.0, 10.0), seed=seed)),
            ("biosig_rbf_svc", f"{base_lbl} [RBF-SVC]", BiosigRBFSVCClassifier(c_grid=(0.1, 1.0, 10.0), seed=seed)),
        ]
        for clf_tag, setup_lbl, clf in clf_specs:
            fit_info = _fit_and_calibrate_any(clf, X_tr_aug, y_tr_aug, X_va, y_va)
            thr_val = float(fit_info["thr_val"])

            bundle_path = models_dir / f"{backbone}__{fm}__all_5_to_lia__{clf_tag}.joblib"
            _export_portable_sklearn_bundle(
                path=bundle_path,
                fitted_clf=clf,
                thr_val=thr_val,
                backbone=backbone,
                feature_mode=fm,
                protocol="multi_family_hq",
                fold_name="all_5_to_lia",
                setup=setup_lbl,
                classifier_tag=clf_tag,
                extra_meta={
                    "paired": True,
                    "n_aug_passes": int(n_aug_passes),
                    "n_train_rows": int(len(X_tr_aug)),
                    "val_AUROC": float(fit_info["val_AUROC"]),
                    "val_D_EER_pct": float(fit_info["val_D_EER_pct"]),
                },
            )

            for deg in degradations:
                sc_te = clf.predict_scores(te_feats_by_deg[deg])
                m_te = compute_detection_metrics(y_te, sc_te, threshold=thr_val)
                row = {
                    "exp_id": f"ojha_{fm}_{clf_tag}",
                    "stage": "Step 6.5 Paper Enhancement",
                    "setup": setup_lbl,
                    "classifier": clf_tag,
                    "backbone": backbone,
                    "feature_mode": fm,
                    "protocol": "multi_family_hq",
                    "fold_name": "all_5_to_lia",
                    "paired": True,
                    "use_slerp": False,
                    "face_crop": False,
                    "use_augmentations": True,
                    "degradation": deg,
                    "n_train": int(len(X_tr_aug)),
                    "n_test": int(len(y_te)),
                    "val_AUROC": float(fit_info["val_AUROC"]),
                    "thr_val": thr_val,
                    "AUROC": float(m_te["AUROC"]),
                    "AP": float(m_te["AP"]),
                    "D_EER_pct": float(m_te["D_EER_pct"]),
                    "Err_pct": float(m_te["Err_pct"]),
                    "FPR_pct": float(m_te["FPR_pct"]),
                    "FNR_pct": float(m_te["FNR_pct"]),
                }
                deg_rows.append(row)
                if deg == "clean":
                    res_rows.append(row)

    res_df = pd.DataFrame(res_rows)
    deg_df = pd.DataFrame(deg_rows)
    res_df.to_csv(p_res, index=False)
    deg_df.to_csv(p_deg, index=False)
    print(
        f"[Step 6.5 Ojha-Enh OK] Fitted {len(expected_bundles)} enhanced models "
        f"(Clean={len(res_df)} rows, Deg={len(deg_df)} rows) -> {models_dir}",
        flush=True,
    )
    return {"results_df": res_df, "degradation_df": deg_df, "models_dir": models_dir}


# ==============================================================================
# 4. GenD Paired FFHQ + SLERP + Multi-Family (5-Generator) Training Suite
# ==============================================================================


def run_gend_paired_slerp_and_multifamily(
    paired_manifest_csv: str | Path,
    output_dir: str | Path,
    primary_backbone: str = "clip_vit_l14",
    secondary_backbone: str | None = "dinov2_vit_l14",
    root_dir: str | Path | None = None,
    step03_runs_dir: str | Path | None = None,
    epochs: int = 20,
    batch_size: int = 128,
    slerp_p: float = 0.5,
    logit_scale_init: float = 10.0,
    degradations: Sequence[str] = DEFAULT_ENH_DEGRADATIONS,
    datasets_config: str | Path = "configs/datasets.yaml",
    device: str = "auto",
    resume: bool = True,
    dry_run: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Train & evaluate paper-faithful GenD enhancements (Paired FFHQ + SLERP + 5-Gen Multi-Family).

    Experiments:
      1. ``P1_gend_paired_slerp_cf`` (``primary_backbone``, ``cross_family`` both folds):
         Direct 1-to-1 controlled comparison against Step 3 Unpaired GenD!
      2. ``P2_gend_paired_slerp_5gen`` (``primary_backbone`` + optional ``secondary_backbone``,
         ``multi_family_hq/all_5_to_lia``): Full 5-generator Paired + SLERP GenD (+ CLIP+DINOv2 Ensemble!)
      3. ``P3_ln_ce_paired_5gen`` (``primary_backbone``, ``multi_family_hq/all_5_to_lia``, ``ln_ce_only``):
         Step 6 degradation champion upgraded with Paired FFHQ + 5-generator diversity!
    """
    seed_everything(seed)
    out_dir = Path(output_dir)
    ckpt_root = out_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    eval_cache_path = out_dir / "gend_enhancements_eval_cache.json"
    eval_cache: dict[str, list[dict[str, Any]]] = {}
    if resume and eval_cache_path.is_file():
        try:
            eval_cache = json.loads(eval_cache_path.read_text(encoding="utf-8"))
        except Exception:
            eval_cache = {}

    jobs: list[dict[str, Any]] = [
        {
            "exp_id": "P1_gend_paired_slerp_cf",
            "setup": "P1: Full GenD + Paired FFHQ + SLERP (cross_family)",
            "backbone": primary_backbone,
            "ablation": "full_gend",
            "protocol": "cross_family",
            "fold_name": "warping_to_latent",
            "paired": True,
            "use_slerp": True,
            "logit_scale_init": float(logit_scale_init),
        },
        {
            "exp_id": "P1_gend_paired_slerp_cf",
            "setup": "P1: Full GenD + Paired FFHQ + SLERP (cross_family)",
            "backbone": primary_backbone,
            "ablation": "full_gend",
            "protocol": "cross_family",
            "fold_name": "latent_to_warping",
            "paired": True,
            "use_slerp": True,
            "logit_scale_init": float(logit_scale_init),
        },
        {
            "exp_id": "P2_gend_paired_slerp_5gen",
            "setup": "P2: Full GenD + Paired FFHQ + SLERP (5-Gen Multi-Family)",
            "backbone": primary_backbone,
            "ablation": "full_gend",
            "protocol": "multi_family_hq",
            "fold_name": "all_5_to_lia",
            "paired": True,
            "use_slerp": True,
            "logit_scale_init": float(logit_scale_init),
        },
        {
            "exp_id": "P3_ln_ce_paired_5gen",
            "setup": "P3: LN-Only + CE + Paired FFHQ (5-Gen Multi-Family)",
            "backbone": primary_backbone,
            "ablation": "ln_ce_only",
            "protocol": "multi_family_hq",
            "fold_name": "all_5_to_lia",
            "paired": True,
            "use_slerp": False,
            "logit_scale_init": None,
        },
    ]
    if secondary_backbone and secondary_backbone != primary_backbone:
        jobs.append(
            {
                "exp_id": "P2_gend_paired_slerp_5gen",
                "setup": "P2: Full GenD + Paired FFHQ + SLERP (5-Gen Multi-Family)",
                "backbone": secondary_backbone,
                "ablation": "full_gend",
                "protocol": "multi_family_hq",
                "fold_name": "all_5_to_lia",
                "paired": True,
                "use_slerp": True,
                "logit_scale_init": float(logit_scale_init),
            }
        )

    paired_df = load_manifest(paired_manifest_csv)
    eff_epochs = 1 if dry_run else int(epochs)
    all_deg_rows: list[dict[str, Any]] = []
    all_clean_rows: list[dict[str, Any]] = []

    for job in jobs:
        exp_id = str(job["exp_id"])
        bb = str(job["backbone"])
        abl = str(job["ablation"])
        proto = str(job["protocol"])
        fld = str(job["fold_name"])
        fold_dir = ckpt_root / exp_id / bb / proto / fld
        best_ckpt = fold_dir / "best_crossgen.pt"

        print(
            f"\n--- [Step 6.5 {exp_id} ({abl}) | backbone={bb} | {proto}/{fld} | "
            f"paired={job['paired']} | slerp={job['use_slerp']}] ---",
            flush=True,
        )
        train_gend_fold(
            manifest_path=paired_manifest_csv,
            output_dir=fold_dir,
            backbone=bb,
            ablation=abl,
            protocol=proto,  # type: ignore[arg-type]
            fold_name=fld,
            root_dir=root_dir,
            datasets_config=datasets_config,
            epochs=eff_epochs,
            batch_size=int(batch_size),
            logit_scale_init=job["logit_scale_init"],
            face_crop=True,
            use_augmentations=True,
            use_slerp=bool(job["use_slerp"]),
            slerp_p=float(slerp_p),
            paired=bool(job["paired"]),
            device=device,
            resume=resume,
            dry_run=dry_run,
            max_steps=2,
            seed=seed,
        )
        _cleanup_gpu()

        cache_key = f"{exp_id}|{bb}|{proto}|{fld}|{','.join(degradations)}"
        ckpt_mtime = best_ckpt.stat().st_mtime if best_ckpt.is_file() else 0.0
        cached_rows = eval_cache.get(cache_key)
        if (
            resume
            and isinstance(cached_rows, list)
            and len(cached_rows) == len(degradations)
            and abs(float(cached_rows[0].get("_ckpt_mtime", -1.0)) - ckpt_mtime) < 1e-3
        ):
            job_rows = cached_rows
            print(f"  [Step 6.5 Eval RESUME] Reusing cached degradation eval for {cache_key}", flush=True)
        else:
            ev = evaluate_gend_checkpoint(
                checkpoint_path=best_ckpt,
                manifest=paired_df,
                root_dir=root_dir,
                degradations=list(degradations),
                batch_size=64,
                device=device,
                dry_run=dry_run,
                max_batches=2 if dry_run else 0,
                seed=seed,
            )
            _cleanup_gpu()
            job_rows = []
            for r in ev["degradation_rows"]:
                row = {
                    "exp_id": exp_id,
                    "stage": "Step 6.5 Paper Enhancement",
                    "setup": str(job["setup"]),
                    "classifier": abl,
                    "backbone": bb,
                    "feature_mode": "peft_ln",
                    "protocol": proto,
                    "fold_name": fld,
                    "paired": bool(job["paired"]),
                    "use_slerp": bool(job["use_slerp"]),
                    "face_crop": True,
                    "use_augmentations": True,
                    "degradation": str(r["degradation"]),
                    "n_train": int(r.get("n_train", 0)),
                    "n_test": int(r.get("n_test", 0)),
                    "val_AUROC": float(r.get("val_AUROC", float("nan"))),
                    "thr_val": float(r.get("thr_val", 0.0)),
                    "AUROC": float(r["AUROC"]),
                    "AP": float(r["AP"]),
                    "D_EER_pct": float(r["D_EER_pct"]),
                    "Err_pct": float(r["Err_pct"]),
                    "FPR_pct": float(r["FPR_pct"]),
                    "FNR_pct": float(r["FNR_pct"]),
                    "_ckpt_mtime": ckpt_mtime,
                }
                job_rows.append(row)
            eval_cache[cache_key] = job_rows
            eval_cache_path.write_text(json.dumps(eval_cache, indent=2), encoding="utf-8")

        for row in job_rows:
            clean_row = {k: v for k, v in row.items() if k != "_ckpt_mtime"}
            all_deg_rows.append(clean_row)
            if clean_row["degradation"] == "clean":
                all_clean_rows.append(clean_row)

    res_df = pd.DataFrame(all_clean_rows)
    deg_df = pd.DataFrame(all_deg_rows)
    p_res = out_dir / "gend_enhancements_results.csv"
    p_deg = out_dir / "gend_enhancements_degradation_robustness.csv"
    res_df.to_csv(p_res, index=False)
    deg_df.to_csv(p_deg, index=False)

    # Controlled Unpaired (Step 3) vs Paired+SLERP (P1) delta table on exact cross_family folds
    delta_rows: list[dict[str, Any]] = []
    if step03_runs_dir is not None and Path(step03_runs_dir).is_dir() and not deg_df.empty:
        s3_parts = []
        for p in sorted(Path(step03_runs_dir).rglob("gend_degradation_robustness.csv")):
            try:
                d = pd.read_csv(p)
                if not d.empty:
                    s3_parts.append(d)
            except Exception:
                pass
        if s3_parts:
            s3_deg = pd.concat(s3_parts, ignore_index=True)
            s3_cf = s3_deg[
                (s3_deg["protocol"].astype(str) == "cross_family")
                & (s3_deg["backbone"].astype(str) == primary_backbone)
                & (s3_deg["ablation"].astype(str) == "full_gend")
            ]
            p1_cf = deg_df[deg_df["exp_id"] == "P1_gend_paired_slerp_cf"]
            for deg in degradations:
                u_sub = s3_cf[s3_cf["degradation"].astype(str) == deg]
                p_sub = p1_cf[p1_cf["degradation"].astype(str) == deg]
                if u_sub.empty or p_sub.empty:
                    continue
                u_eer = float(u_sub["D_EER_pct"].mean())
                p_eer = float(p_sub["D_EER_pct"].mean())
                u_err = float(u_sub["Err_pct"].mean())
                p_err = float(p_sub["Err_pct"].mean())
                delta_rows.append(
                    {
                        "backbone": primary_backbone,
                        "protocol": "cross_family",
                        "degradation": deg,
                        "unpaired_D_EER_pct": round(u_eer, 3),
                        "paired_slerp_D_EER_pct": round(p_eer, 3),
                        "delta_D_EER_pts": round(p_eer - u_eer, 3),
                        "unpaired_Err_pct": round(u_err, 3),
                        "paired_slerp_Err_pct": round(p_err, 3),
                        "delta_Err_pts": round(p_err - u_err, 3),
                    }
                )
    delta_df = pd.DataFrame(delta_rows)
    delta_df.to_csv(out_dir / "paired_vs_unpaired_delta.csv", index=False)

    return {"results_df": res_df, "degradation_df": deg_df, "delta_df": delta_df}


# ==============================================================================
# 5. Master Step 6.5 Orchestrator & CLI
# ==============================================================================


def run_step06_paper_enhancements(
    manifest: str | Path,
    ffhq_dir: str | Path,
    output_dir: str | Path,
    primary_backbone: str = "clip_vit_l14",
    secondary_backbone: str | None = "dinov2_vit_l14",
    root_dir: str | Path | None = None,
    step03_runs_dir: str | Path | None = None,
    ffhq_repo_id: str = "merkol/ffhq-256",
    n_ojha_aug_passes: int = 2,
    epochs: int = 20,
    batch_size: int = 128,
    slerp_p: float = 0.5,
    logit_scale_init: float = 10.0,
    degradations: Sequence[str] = DEFAULT_ENH_DEGRADATIONS,
    allow_download: bool = True,
    device: str = "auto",
    resume: bool = True,
    dry_run: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """End-to-end Step 6.5 runner combining FFHQ pairing, Ojha-Aug 768d/Multi-Layer, and Paired+SLERP GenD."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prep = prepare_paired_ffhq_manifest(
        manifest=manifest,
        ffhq_dir=ffhq_dir,
        output_dir=out_dir,
        repo_id=ffhq_repo_id,
        allow_download=allow_download,
    )
    print(
        f"[Step 6.5 Paired Manifest Ready] matched={prep['stats']['n_matched_unique_ids']}/"
        f"{prep['stats']['n_unique_train_source_ids']} ({prep['stats']['match_rate_pct']:.1f}%) "
        f"| train={prep['stats']['n_train_fakes_paired']} fake + {prep['stats']['n_train_reals_paired']} paired real "
        f"-> {prep['paired_manifest_csv']}",
        flush=True,
    )

    ojha_modes: tuple[str, ...] = (
        ("proj_768", "cls_1024", "multilayer_l12_18_24")
        if primary_backbone in ("clip_vit_l14", "dummy_cpu")
        else ("cls_1024", "multilayer_l12_18_24")
    )
    ojha_res = run_ojha_enhanced_paired_and_aug(
        paired_manifest_df=prep["paired_df"],
        output_dir=out_dir,
        backbone=primary_backbone,
        root_dir=root_dir,
        feature_modes=ojha_modes,
        n_aug_passes=1 if dry_run else int(n_ojha_aug_passes),
        degradations=degradations,
        batch_size=min(64, int(batch_size)),
        device=device,
        resume=resume,
        seed=seed,
    )

    gend_res = run_gend_paired_slerp_and_multifamily(
        paired_manifest_csv=prep["paired_manifest_csv"],
        output_dir=out_dir,
        primary_backbone=primary_backbone,
        secondary_backbone=None if primary_backbone == "dummy_cpu" else secondary_backbone,
        root_dir=root_dir,
        step03_runs_dir=step03_runs_dir,
        epochs=epochs,
        batch_size=batch_size,
        slerp_p=slerp_p,
        logit_scale_init=logit_scale_init,
        degradations=degradations,
        device=device,
        resume=resume,
        dry_run=dry_run,
        seed=seed,
    )

    # Combine unified Step 6.5 summary CSVs for s04 report ingestion
    comb_res = pd.concat(
        [d for d in (ojha_res["results_df"], gend_res["results_df"]) if not d.empty],
        ignore_index=True,
    )
    comb_deg = pd.concat(
        [d for d in (ojha_res["degradation_df"], gend_res["degradation_df"]) if not d.empty],
        ignore_index=True,
    )
    p_comb_res = out_dir / "paper_enhancements_results.csv"
    p_comb_deg = out_dir / "paper_enhancements_degradation_robustness.csv"
    comb_res.to_csv(p_comb_res, index=False)
    comb_deg.to_csv(p_comb_deg, index=False)

    summary = {
        "primary_backbone": primary_backbone,
        "secondary_backbone": None if primary_backbone == "dummy_cpu" else secondary_backbone,
        "pairing_stats": prep["stats"],
        "n_ojha_models": int(len(ojha_res["results_df"])),
        "n_gend_models": int(len(gend_res["results_df"])),
        "artifacts": {
            "paired_manifest_csv": prep["paired_manifest_csv"].as_posix(),
            "results_csv": p_comb_res.as_posix(),
            "degradation_csv": p_comb_deg.as_posix(),
            "paired_vs_unpaired_delta_csv": (out_dir / "paired_vs_unpaired_delta.csv").as_posix(),
            "ojha_models_dir": ojha_res["models_dir"].as_posix(),
        },
    }
    (out_dir / "paper_enhancements_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 6.5: Paired FFHQ Training, Hyperspherical SLERP, Ojha-Exact 768d+Aug & Multi-Layer CLIP."
    )
    parser.add_argument("--config", default="configs/exp_step06_ablations_external.yaml")
    parser.add_argument("--manifest", required=True, help="Step 1 zero-leakage manifest CSV.")
    parser.add_argument("--root-dir", default=None, help="Root directory resolving relative manifest paths.")
    parser.add_argument("--ffhq-dir", default="data/ffhq_256", help="Directory for paired FFHQ-256 source PNGs.")
    parser.add_argument("--ffhq-repo-id", default="merkol/ffhq-256", help="Public HuggingFace FFHQ-256 dataset ID.")
    parser.add_argument("--step03-runs-dir", default=None, help="Optional Step 3 runs dir for unpaired vs paired delta.")
    parser.add_argument("--output-dir", default=None, help="Destination root (default: <step06_runs_dir>/paper_enhancements).")
    parser.add_argument("--backbone", default="clip_vit_l14")
    parser.add_argument("--secondary-backbone", default="dinov2_vit_l14")
    parser.add_argument("--no-secondary", action="store_true", help="Skip secondary backbone on multi-family GenD.")
    parser.add_argument("--n-ojha-aug-passes", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--slerp-p", type=float, default=None)
    parser.add_argument("--no-download", action="store_true", help="Do not download missing FFHQ PNGs from HuggingFace.")
    parser.add_argument("--no-resume", action="store_true", help="Refit all Step 6.5 models from scratch.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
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
    enh_cfg = cfg.get("paper_enhancements", {})

    out_dir = Path(
        args.output_dir
        or (Path(paths_cfg.get("step06_runs_dir", "runs/step06_ablations_and_external_eval")) / "paper_enhancements")
    )
    sec_bb = None if args.no_secondary else str(args.secondary_backbone or enh_cfg.get("secondary_backbone", "dinov2_vit_l14"))
    summary = run_step06_paper_enhancements(
        manifest=args.manifest,
        ffhq_dir=args.ffhq_dir,
        output_dir=out_dir,
        primary_backbone=str(args.backbone),
        secondary_backbone=sec_bb,
        root_dir=args.root_dir,
        step03_runs_dir=args.step03_runs_dir or paths_cfg.get("step03_runs_dir"),
        ffhq_repo_id=str(args.ffhq_repo_id or enh_cfg.get("ffhq_hf_repo", "merkol/ffhq-256")),
        n_ojha_aug_passes=int(args.n_ojha_aug_passes if args.n_ojha_aug_passes is not None else enh_cfg.get("n_ojha_aug_passes", 2)),
        epochs=int(args.epochs if args.epochs is not None else enh_cfg.get("epochs", 20)),
        batch_size=int(args.batch_size if args.batch_size is not None else enh_cfg.get("batch_size", 128)),
        slerp_p=float(args.slerp_p if args.slerp_p is not None else enh_cfg.get("slerp_p", 0.5)),
        logit_scale_init=float(enh_cfg.get("logit_scale_init", 10.0)),
        degradations=tuple(enh_cfg.get("degradations", DEFAULT_ENH_DEGRADATIONS)),
        allow_download=(not args.no_download),
        device=args.device,
        resume=(not args.no_resume),
        dry_run=args.dry_run,
        seed=args.seed,
    )
    print(
        f"[Step 6.5 COMPLETE] Ojha-Enh={summary['n_ojha_models']} | "
        f"GenD-Enh={summary['n_gend_models']} -> {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
