"""Step 6.3 — Lightweight External Cross-Dataset Benchmark (Tier 5: HQReenact -> DF40 / Celeb-DF v2).

================================================================================
PURPOSE IN STEP 6 (CONTROLLED ABLATIONS & EXTERNAL BENCHMARK)
================================================================================
Fills the empirical **Tier 5** gap identified in our critical audit by evaluating
**ALL** HQReenact-trained models zero-shot (zero retraining on external data!) on
a statistically solid, lightweight external face deepfake benchmark with **95%
stratified bootstrap confidence intervals**:

  - **Default verified public dataset (``df40_val_hf``, Apache-2.0, 588 MB zip):**
      https://huggingface.co/datasets/pujanpaudel/deepfake_face_classification/resolve/main/val.zip
      Contains 1,606 real + 1,606 DF40 fake RGB PNGs (already 256x256 face crops
      spanning Face-Swapping, Face-Reenactment, Entire Face Synthesis, Face Editing).
      Directly mirrors **BIOSIG 2026 Exp 9 (HQReenact -> DF40: OpenCLIP SVC 29.08%,
      DINOv2 SVC 38.78%)**!
  - Also supports ANY custom external directory (``real/`` + ``fake/``,
    ``Celeb-real/`` + ``Celeb-synthesis/``) or custom manifest CSV.

Evaluates zero-shot (reporting BOTH threshold-free ``D-EER (%)`` with 95% CI AND
frozen-HQReenact-threshold ``Err (%)`` to separate representation quality from
threshold drift):
  1. Step 2 Ojha (Linear Probe, Cosine k-NN k9) & Step 6 BIOSIG (RBF-SVC, RF-1000T)
  2. Step 6 Baseline 0 (Naive Classic ResNet-50 CNN, raw 256, no aug)
  3. Step 3 Full GenD (CLIP, DINOv2)
  4. Step 6 Controlled Ablations & LoRA Q/V (A2 Frozen LP+aug, A3 LN+CE, A4-raw,
     O1 LoRA Q/V, NC FFT neg control)
  5. Step 4 / Step 6 Ensembles (50/50 Prob, Temp-Scaled 50/50, Z-Score 50/50, Rank 50/50)

================================================================================
HOW TO EXECUTE IN YOUR UBUNTU TERMINAL / GOOGLE COLAB PRO
================================================================================
1. Download & prepare lightweight 2,000-image balanced external DF40 sample:
     python3 -m deepfake_gen.step06_ablations_and_external_eval.s03_external_dataset_builder_and_eval --prepare-only --preset df40_val_hf --external-dir /content/external_df40 --n-samples 2000

2. Evaluate ALL HQReenact-trained models zero-shot on the external benchmark (GPU):
     python3 -m deepfake_gen.step06_ablations_and_external_eval.s03_external_dataset_builder_and_eval --preset df40_val_hf --external-dir /content/external_df40 --n-samples 2000 --manifest /content/manifest_colab.csv --root-dir /content --device cuda
"""

from __future__ import annotations

import argparse
import contextlib
import json
import time
import urllib.request
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from PIL import Image

from deepfake_gen.step01_data_preparation.s01_build_zero_leakage_manifest_and_protocols import (
    IMAGE_EXTS,
    apply_protocol_fold,
    load_manifest,
)
from deepfake_gen.step01_data_preparation.s02_augmentations_and_degradation_suite import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    get_eval_degradation,
)
from deepfake_gen.step01_data_preparation.s04_pytorch_dataset_and_paired_batch_sampler import (
    HQReenactDataset,
)
from deepfake_gen.step02_ojha_baselines.s01_vision_backbone_loader import (
    get_backbone_spec,
    load_vision_backbone,
)
from deepfake_gen.step03_gend_training.s02_gend_layernorm_classifier import (
    build_gend_model,
    infer_logit_scale_init_from_checkpoint,
    load_lightweight_checkpoint,
)
from deepfake_gen.step03_gend_training.s03_train_gend_colab_trainer import (
    _extract_state_dict_from_ckpt,
    _is_numpy_dummy_model,
    build_gend_eval_transform,
    logits_to_fake_scores,
    resolve_protocol_fold,
    resolve_training_precision,
)
from deepfake_gen.step04_05_final_evaluation.s01_ensemble_gend_models import (
    combine_ensemble_probabilities,
    compute_softmax_fake_probs,
)
from deepfake_gen.step06_ablations_and_external_eval.s01_biosig_classifiers_and_naive_cnn import (
    DummyCPUCNNModel,
    load_biosig_model_bundle,
    load_naive_cnn_checkpoint,
    score_biosig_model_bundle,
)
from deepfake_gen.step06_ablations_and_external_eval.s02_controlled_ablations_lora_and_calibration import (
    DummyCPULoRAGenDModel,
    build_lora_gend_model,
    combine_calibrated_ensemble,
)
from deepfake_gen.utils.io import load_yaml_config, resolve_repo_root, seed_everything
from deepfake_gen.utils.metrics import compute_detection_metrics

try:
    import torch  # type: ignore[import-not-found]

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    torch = None  # type: ignore[assignment]

DF40_VAL_HF_URL = (
    "https://huggingface.co/datasets/pujanpaudel/deepfake_face_classification/resolve/main/val.zip"
)


# ==============================================================================
# 1. Stratified Bootstrap 95% Confidence Intervals (AUROC & D-EER %)
# ==============================================================================


def compute_bootstrap_ci(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    n_bootstrap: int = 1000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Compute stratified bootstrap CIs for ``AUROC`` and ``D_EER_pct`` preserving class balance."""
    y = np.asarray(y_true, dtype=np.int64).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    idx_real = np.flatnonzero(y == 0)
    idx_fake = np.flatnonzero(y == 1)
    if len(idx_real) < 2 or len(idx_fake) < 2 or n_bootstrap < 10:
        return {
            "AUROC_ci_low": float("nan"),
            "AUROC_ci_high": float("nan"),
            "D_EER_ci_low": float("nan"),
            "D_EER_ci_high": float("nan"),
        }

    rng = np.random.default_rng(int(seed))
    n_r, n_f = len(idx_real), len(idx_fake)
    aucs = np.empty(int(n_bootstrap), dtype=np.float64)
    eers = np.empty(int(n_bootstrap), dtype=np.float64)

    for b in range(int(n_bootstrap)):
        br = idx_real[rng.integers(0, n_r, size=n_r)]
        bf = idx_fake[rng.integers(0, n_f, size=n_f)]
        idx_b = np.concatenate([br, bf])
        m = compute_detection_metrics(y[idx_b], s[idx_b], threshold=None)
        aucs[b] = float(m["AUROC"])
        eers[b] = float(m["D_EER_pct"])

    alpha = 0.5 * (1.0 - float(ci_level))
    lo_q, hi_q = 100.0 * alpha, 100.0 * (1.0 - alpha)
    return {
        "AUROC_ci_low": float(np.percentile(aucs, lo_q)),
        "AUROC_ci_high": float(np.percentile(aucs, hi_q)),
        "D_EER_ci_low": float(np.percentile(eers, lo_q)),
        "D_EER_ci_high": float(np.percentile(eers, hi_q)),
    }


# ==============================================================================
# 2. Public Lightweight External Dataset Downloader & Balanced Manifest Builder
# ==============================================================================


def _find_real_fake_dirs(root: Path, real_subdir: str | None = None, fake_subdir: str | None = None) -> tuple[Path, Path]:
    if real_subdir and fake_subdir:
        r_p = root / real_subdir
        f_p = root / fake_subdir
        if r_p.is_dir() and f_p.is_dir():
            return r_p, f_p

    candidates = [
        ("val/real", "val/fake"),
        ("test/real", "test/fake"),
        ("real", "fake"),
        ("Real", "Fake"),
        ("Celeb-real", "Celeb-synthesis"),
        ("0", "1"),
    ]
    for r_rel, f_rel in candidates:
        r_p = root / r_rel
        f_p = root / f_rel
        if r_p.is_dir() and f_p.is_dir():
            return r_p, f_p
    raise FileNotFoundError(
        f"Could not locate real/fake image subdirectories inside '{root}'. "
        "Expected e.g. 'val/real' & 'val/fake', 'real' & 'fake', or 'Celeb-real' & 'Celeb-synthesis'."
    )


def _download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[Step 6.3] Downloading public external archive -> {dest} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "deepfake-gen-step06/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out_f:
        total = int(resp.headers.get("Content-Length", 0))
        downloaded = 0
        last_pct = -10
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out_f.write(chunk)
            downloaded += len(chunk)
            if total > 0:
                pct = int(100 * downloaded / total)
                if pct >= last_pct + 20:
                    print(f"  ... {pct:3d}% ({downloaded / (1024**2):.1f} / {total / (1024**2):.1f} MB)")
                    last_pct = pct
    tmp.replace(dest)
    return dest


def prepare_external_dataset(
    external_dir: str | Path,
    output_dir: str | Path,
    preset: str = "df40_val_hf",
    download_url: str | None = None,
    external_manifest: str | Path | None = None,
    n_samples: int = 2000,
    allow_download: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Download (if needed), verify, and sample a balanced lightweight external benchmark."""
    ext_root = Path(external_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(seed))

    if external_manifest is not None and Path(external_manifest).is_file():
        raw_df = pd.read_csv(external_manifest)
        if not {"path", "label"}.issubset(raw_df.columns):
            raise ValueError("Custom external_manifest must contain 'path' and 'label' columns.")
        raw_df["label"] = raw_df["label"].astype(int)
        source_name = Path(external_manifest).stem
    else:
        ext_root.mkdir(parents=True, exist_ok=True)
        # Try finding existing real/fake dirs first before downloading
        try:
            r_dir, f_dir = _find_real_fake_dirs(ext_root)
        except FileNotFoundError:
            url = download_url or (DF40_VAL_HF_URL if preset == "df40_val_hf" else "")
            if not url or not allow_download:
                raise FileNotFoundError(
                    f"External images not found in '{ext_root}' and download disabled/unavailable. "
                    f"Public DF40 archive URL: {DF40_VAL_HF_URL}"
                )
            zip_path = ext_root / "val.zip"
            if not zip_path.is_file():
                _download_file(url, zip_path)
            print(f"[Step 6.3] Extracting {zip_path} -> {ext_root} ...")
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(ext_root)
            r_dir, f_dir = _find_real_fake_dirs(ext_root)

        real_files = sorted(p for p in r_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        fake_files = sorted(p for p in f_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        rows = [
            {"path": p.as_posix(), "label": 0, "attack": preset, "family": "external_real", "split": "test"}
            for p in real_files
        ] + [
            {"path": p.as_posix(), "label": 1, "attack": preset, "family": "external_fake", "split": "test"}
            for p in fake_files
        ]
        raw_df = pd.DataFrame(rows)
        source_name = preset

    real_df = raw_df[raw_df["label"] == 0].reset_index(drop=True)
    fake_df = raw_df[raw_df["label"] == 1].reset_index(drop=True)
    if real_df.empty or fake_df.empty:
        raise ValueError(f"External dataset must contain both real ({len(real_df)}) and fake ({len(fake_df)}) images.")

    n_per_class = min(len(real_df), len(fake_df), max(1, int(n_samples) // 2))
    r_idx = sorted(rng.choice(len(real_df), size=n_per_class, replace=False).tolist())
    f_idx = sorted(rng.choice(len(fake_df), size=n_per_class, replace=False).tolist())
    sub_df = pd.concat([real_df.iloc[r_idx], fake_df.iloc[f_idx]], ignore_index=True)

    # Ensure standard manifest columns exist for HQReenactDataset compatibility
    for col, default_val in (
        ("attack", source_name),
        ("family", "external"),
        ("split", "test"),
        ("source_id", ""),
        ("target_id", ""),
        ("subject_group", ""),
        ("pair_id", ""),
        ("is_paired_real", False),
        ("paired_real_path", ""),
    ):
        if col not in sub_df.columns:
            sub_df[col] = default_val

    # Quick resolution spot-check on 16 images
    sample_sizes: list[tuple[int, int]] = []
    for p_str in sub_df["path"].astype(str).iloc[:16]:
        try:
            with Image.open(p_str) as im:
                sample_sizes.append(im.size)
        except Exception:
            continue

    manifest_csv = out_dir / "external_manifest.csv"
    sub_df.to_csv(manifest_csv, index=False)
    info = {
        "dataset_name": source_name,
        "preset": preset,
        "download_url": download_url or (DF40_VAL_HF_URL if preset == "df40_val_hf" else ""),
        "n_pool_real": int(len(real_df)),
        "n_pool_fake": int(len(fake_df)),
        "n_sampled_total": int(len(sub_df)),
        "n_sampled_real": int(n_per_class),
        "n_sampled_fake": int(n_per_class),
        "sample_resolutions": sorted({f"{w}x{h}" for w, h in sample_sizes}),
        "manifest_csv": manifest_csv.as_posix(),
    }
    info_json = out_dir / "external_dataset_info.json"
    info_json.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return {"manifest_df": sub_df, "manifest_csv": manifest_csv, "info": info}


# ==============================================================================
# 3. Universal Zero-Shot External Evaluator (Steps 2, 3, 4 & 6 Models)
# ==============================================================================


def _extract_frozen_embeddings_for_df(
    backbone_name: str,
    df: pd.DataFrame,
    cache_path: Path,
    batch_size: int = 64,
    device: str = "auto",
) -> np.ndarray:
    if cache_path.is_file():
        arr = np.asarray(np.load(cache_path), dtype=np.float32)
        if len(arr) == len(df):
            return arr

    bb = load_vision_backbone(backbone_name, device=device, pretrained=True)
    spec = bb.spec
    is_dummy = backbone_name.strip().lower() == "dummy_cpu"
    tfm = get_eval_degradation("clean", image_size=spec.image_size)
    ds = HQReenactDataset(
        manifest=df,
        root_dir=None,
        transform=tfm,
        output_format="numpy" if is_dummy else "torch",
        norm_mean=spec.mean,
        norm_std=spec.std,
    )
    feats_list: list[np.ndarray] = []
    if is_dummy:
        for start in range(0, len(ds), max(1, batch_size)):
            items = [ds[i] for i in range(start, min(len(ds), start + batch_size))]
            x_np = np.stack([it["image"] for it in items], axis=0).astype(np.float32)
            emb = bb.extract_features(x_np, l2_normalize=True)
            feats_list.append(np.asarray(emb, dtype=np.float32))
    else:
        from deepfake_gen.step01_data_preparation.s04_pytorch_dataset_and_paired_batch_sampler import (
            build_dataloader,
        )

        bb.eval()
        dev = str(next(bb.parameters()).device)
        loader = build_dataloader(
            ds, batch_size=max(1, batch_size), shuffle=False, paired=False, drop_last=False, num_workers=0, pin_memory=dev.startswith("cuda")
        )
        with torch.no_grad():
            for batch in loader:
                imgs = batch["image"].to(device=dev, non_blocking=dev.startswith("cuda"))
                cls = bb.forward_cls(imgs).float()
                cls = cls / torch.clamp(cls.norm(p=2, dim=-1, keepdim=True), min=1e-12)
                feats_list.append(cls.cpu().numpy().astype(np.float32))

    feats = np.concatenate(feats_list, axis=0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, feats.astype(np.float16))
    del bb
    if HAS_TORCH and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return feats


def _predict_gend_or_lora_logits(
    ckpt_path: Path,
    eval_df: pd.DataFrame,
    root_dir: str | Path | None,
    batch_size: int,
    precision: dict[str, Any],
    seed: int = 42,
    face_crop_override: bool | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    payload = load_lightweight_checkpoint(ckpt_path, map_location=precision["device"])
    meta = dict(payload.get("metadata", {}))
    bb = str(meta["backbone"])
    abl = str(meta.get("ablation", "full_gend"))
    fc = bool(meta.get("face_crop", False)) if face_crop_override is None else bool(face_crop_override)
    margin = float(meta.get("crop_margin", 1.3))
    ls_init = infer_logit_scale_init_from_checkpoint(payload)
    spec = get_backbone_spec(bb)
    img_size = int(meta.get("image_size", spec.image_size))

    if abl == "lora_qv":
        model = build_lora_gend_model(
            backbone_name=bb,
            rank=int(meta.get("lora_rank", 4)),
            alpha=float(meta.get("lora_alpha", 8.0)),
            logit_scale_init=ls_init,
            device=precision["device"],
            pretrained=True,
            seed=seed,
        )
    else:
        model = build_gend_model(
            backbone_name=bb,
            ablation=abl,
            num_classes=2,
            device=precision["device"],
            pretrained=True,
            seed=seed,
            logit_scale_init=ls_init,
        )
    model.load_trainable_state_dict(_extract_state_dict_from_ckpt(payload))
    is_dummy = _is_numpy_dummy_model(model) or isinstance(model, DummyCPULoRAGenDModel)
    if not is_dummy:
        model.eval()

    tfm = build_gend_eval_transform(image_size=img_size, face_crop=fc, crop_margin=margin, degradation="clean")
    ds = HQReenactDataset(
        manifest=eval_df,
        root_dir=root_dir,
        transform=tfm,
        output_format="numpy" if is_dummy else "torch",
        norm_mean=spec.mean,
        norm_std=spec.std,
    )

    if is_dummy:
        ys, lgs = [], []
        for start in range(0, len(ds), max(1, batch_size)):
            items = [ds[i] for i in range(start, min(len(ds), start + batch_size))]
            x_np = np.stack([it["image"] for it in items], axis=0).astype(np.float32)
            y_np = np.asarray([int(it["label"]) for it in items], dtype=np.int64)
            logits, _ = model.forward(x_np)
            ys.append(y_np)
            lgs.append(np.asarray(logits, dtype=np.float64))
        return np.concatenate(ys, axis=0), np.concatenate(lgs, axis=0), meta

    from deepfake_gen.step01_data_preparation.s04_pytorch_dataset_and_paired_batch_sampler import (
        build_dataloader,
    )

    dev = precision["device"]
    amp_enabled = bool(precision["amp_enabled"] and dev.startswith("cuda"))
    amp_dtype = torch.bfloat16 if precision["dtype"] == "bfloat16" else torch.float16
    loader = build_dataloader(
        ds, batch_size=max(1, batch_size), shuffle=False, paired=False, drop_last=False, num_workers=0, pin_memory=dev.startswith("cuda")
    )
    ys_t, lgs_t = [], []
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
            lgs_t.append(logits.detach().float().cpu().numpy().astype(np.float64))
    del model
    if HAS_TORCH and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.concatenate(ys_t, axis=0), np.concatenate(lgs_t, axis=0), meta


def _predict_cnn_on_external(
    ckpt_path: Path,
    eval_df: pd.DataFrame,
    batch_size: int,
    precision: dict[str, Any],
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    model, meta = load_naive_cnn_checkpoint(ckpt_path, device=precision["device"], seed=seed)
    img_size = int(meta.get("image_size", 224))
    is_dummy = isinstance(model, DummyCPUCNNModel)
    tfm = get_eval_degradation("clean", image_size=img_size)
    ds = HQReenactDataset(
        manifest=eval_df,
        root_dir=None,
        transform=tfm,
        output_format="numpy" if is_dummy else "torch",
        norm_mean=IMAGENET_MEAN,
        norm_std=IMAGENET_STD,
    )
    if is_dummy:
        ys, ss = [], []
        for start in range(0, len(ds), max(1, batch_size)):
            items = [ds[i] for i in range(start, min(len(ds), start + batch_size))]
            x_np = np.stack([it["image"] for it in items], axis=0).astype(np.float32)
            y_np = np.asarray([int(it["label"]) for it in items], dtype=np.int64)
            ys.append(y_np)
            ss.append(logits_to_fake_scores(model.forward(x_np)))
        return np.concatenate(ys, axis=0), np.concatenate(ss, axis=0), meta

    from deepfake_gen.step01_data_preparation.s04_pytorch_dataset_and_paired_batch_sampler import (
        build_dataloader,
    )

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
                logits = model(imgs)
            ys_t.append(lbls)
            ss_t.append(logits_to_fake_scores(logits.detach().float().cpu().numpy()))
    return np.concatenate(ys_t, axis=0), np.concatenate(ss_t, axis=0), meta


def evaluate_all_models_on_external(
    external_manifest_df: pd.DataFrame,
    output_dir: str | Path,
    dataset_name: str = "df40_val_hf",
    hq_manifest: str | Path | None = None,
    hq_root_dir: str | Path | None = None,
    biosig_models_dir: str | Path | None = None,
    naive_cnn_dir: str | Path | None = None,
    step03_runs_dir: str | Path | None = None,
    step06_ablations_dir: str | Path | None = None,
    step06_enhancements_dir: str | Path | None = None,
    datasets_config: str | Path = "configs/datasets.yaml",
    dataset_is_face_cropped: bool = True,
    n_bootstrap: int = 1000,
    batch_size: int = 64,
    device: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate all available HQReenact-trained models zero-shot on the external benchmark (Tier 5).

    When ``dataset_is_face_cropped=True`` (e.g. ``df40_val_hf`` already-cropped faces),
    disables the fixed FFHQ 1.3x crop on external inference so ``face_crop=True`` models
    are NOT double-cropped while still keeping their native FFHQ crop during HQ validation.
    """
    seed_everything(seed)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    y_ext = external_manifest_df["label"].to_numpy(dtype=np.int64)
    precision = resolve_training_precision(
        device=device, requested_dtype="auto", effective_batch_size=batch_size, t4_micro_batch_size=batch_size
    )
    hq_df = load_manifest(hq_manifest) if (hq_manifest is not None and Path(hq_manifest).is_file()) else None
    ext_fc_override: bool | None = False if dataset_is_face_cropped else None
    rows: list[dict[str, Any]] = []

    def _record_row(
        stage: str,
        method: str,
        backbone: str,
        fold_name: str,
        face_crop: bool,
        scores: np.ndarray,
        thr_val: float,
        external_face_crop_applied: bool = False,
    ) -> None:
        m_frozen = compute_detection_metrics(y_ext, scores, threshold=thr_val)
        ci = compute_bootstrap_ci(y_ext, scores, n_bootstrap=n_bootstrap, ci_level=0.95, seed=seed)
        rows.append(
            {
                "dataset": dataset_name,
                "stage": stage,
                "method": method,
                "backbone": backbone,
                "fold_name": fold_name,
                "face_crop": bool(face_crop),
                "external_face_crop_applied": bool(external_face_crop_applied),
                "n_external": int(len(y_ext)),
                "AUROC": float(m_frozen["AUROC"]),
                "AUROC_ci_low": ci["AUROC_ci_low"],
                "AUROC_ci_high": ci["AUROC_ci_high"],
                "AP": float(m_frozen["AP"]),
                "D_EER_pct": float(m_frozen["D_EER_pct"]),
                "D_EER_ci_low": ci["D_EER_ci_low"],
                "D_EER_ci_high": ci["D_EER_ci_high"],
                "Err_frozen_thr_pct": float(m_frozen["Err_pct"]),
                "FPR_frozen_thr_pct": float(m_frozen["FPR_pct"]),
                "FNR_frozen_thr_pct": float(m_frozen["FNR_pct"]),
                "thr_val": float(thr_val),
            }
        )

    # 1) Frozen Step 2 Ojha + Step 6 BIOSIG (RBF-SVC, RF-1000T) models
    if biosig_models_dir is not None and Path(biosig_models_dir).is_dir():
        bundles = sorted(Path(biosig_models_dir).glob("*.joblib"))
        ext_feats_by_bb: dict[str, np.ndarray] = {}
        for bp in bundles:
            b = load_biosig_model_bundle(bp)
            bb = str(b["backbone"])
            if bb not in ext_feats_by_bb:
                cache_p = out_dir / f"external_features_{dataset_name}_{bb}.npy"
                ext_feats_by_bb[bb] = _extract_frozen_embeddings_for_df(
                    bb, external_manifest_df, cache_p, batch_size=batch_size, device=precision["device"]
                )
            scores = score_biosig_model_bundle(b, ext_feats_by_bb[bb])
            _record_row(
                stage=str(b["stage"]),
                method=str(b["setup"]),
                backbone=bb,
                fold_name=str(b["fold_name"]),
                face_crop=False,
                scores=scores,
                thr_val=float(b["thr_val"]),
            )

    # 2) Baseline 0 Naive CNN checkpoints
    if naive_cnn_dir is not None and Path(naive_cnn_dir).is_dir():
        for ckpt_p in sorted(Path(naive_cnn_dir).rglob("best_cnn.pt")):
            _, scores, meta = _predict_cnn_on_external(ckpt_p, external_manifest_df, batch_size, precision, seed=seed)
            arch = str(meta.get("arch", "resnet50"))
            _record_row(
                stage="Step 6 Baseline 0 (Naive CNN)",
                method=f"B0: Naive {arch} (raw 256, no aug)",
                backbone=arch,
                fold_name=str(meta.get("fold_name", "unknown")),
                face_crop=False,
                scores=scores,
                thr_val=float(meta.get("thr_val", 0.0)),
            )

    # 3) Step 3 GenD checkpoints + Zero-Cost Multi-Backbone Ensembles (Prob 50/50 + Temp/Z-Score/Rank/UCF-Entropy!)
    step03_cache_by_fold: dict[str, dict[str, dict[str, Any]]] = {}
    if step03_runs_dir is not None and Path(step03_runs_dir).is_dir():
        for ckpt_p in sorted(Path(step03_runs_dir).rglob("best_crossgen.pt")):
            _, logits_ext, meta = _predict_gend_or_lora_logits(
                ckpt_p, external_manifest_df, None, batch_size, precision, seed=seed, face_crop_override=ext_fc_override
            )
            bb = str(meta["backbone"])
            abl = str(meta.get("ablation", "full_gend"))
            fld = str(meta.get("fold_name", "unknown"))
            scores_ext = logits_to_fake_scores(logits_ext)
            probs_ext = compute_softmax_fake_probs(logits_ext)
            raw_thr = meta.get("thr_val")
            if raw_thr is None:
                raw_thr = meta.get("best_thr_val")
            thr_val = float(raw_thr) if raw_thr is not None else 0.0
            trained_fc = bool(meta.get("face_crop", True))
            _record_row(
                stage="Step 3 GenD",
                method=f"Setup 4: Full GenD ({abl})",
                backbone=bb,
                fold_name=fld,
                face_crop=trained_fc,
                scores=scores_ext,
                thr_val=thr_val,
                external_face_crop_applied=(trained_fc if ext_fc_override is None else bool(ext_fc_override)),
            )
            step03_cache_by_fold.setdefault(fld, {})[bb] = {
                "ckpt_path": ckpt_p,
                "scores_ext": scores_ext,
                "probs_ext": probs_ext,
                "meta": meta,
            }

    # Build paired Step 4 + Step 6 Calibrated Ensembles zero-shot on external!
    for fld, bb_map in sorted(step03_cache_by_fold.items()):
        if len(bb_map) < 2:
            continue
        bbs = sorted(bb_map.keys())
        bb_a, bb_b = bbs[0], bbs[1]
        pa, pb = bb_map[bb_a]["probs_ext"], bb_map[bb_b]["probs_ext"]
        sa, sb = bb_map[bb_a]["scores_ext"], bb_map[bb_b]["scores_ext"]
        p_eq = combine_ensemble_probabilities([pa, pb], [0.5, 0.5])

        # Calibrate ensemble threshold on HQ unseen val (keeping native HQ face_crop!)
        thr_eq = 0.5
        if hq_df is not None:
            proto = str(bb_map[bb_a]["meta"].get("protocol", "cross_family"))
            fold_obj = resolve_protocol_fold(proto, fold_name=fld, datasets_config=datasets_config)
            val_df = apply_protocol_fold(hq_df, fold_obj, real_policy="matched_attack")["val"]
            y_va, lg_va_a, _ = _predict_gend_or_lora_logits(bb_map[bb_a]["ckpt_path"], val_df, hq_root_dir, batch_size, precision, seed=seed, face_crop_override=None)
            _, lg_va_b, _ = _predict_gend_or_lora_logits(bb_map[bb_b]["ckpt_path"], val_df, hq_root_dir, batch_size, precision, seed=seed, face_crop_override=None)
            va_pa, va_pb = compute_softmax_fake_probs(lg_va_a), compute_softmax_fake_probs(lg_va_b)
            va_sa, va_sb = logits_to_fake_scores(lg_va_a), logits_to_fake_scores(lg_va_b)
            from deepfake_gen.utils.metrics import calibrate_eer_threshold

            _, thr_eq = calibrate_eer_threshold(y_va, combine_ensemble_probabilities([va_pa, va_pb], [0.5, 0.5]))
            for cal_m, cal_lbl in (
                ("temp_prob_50_50", "O2: Ensemble Temp-Scaled (50/50)"),
                ("entropy_weighted", "O2: Ensemble Uncertainty-Weighted (UCF)"),
                ("zscore_50_50", "O2: Ensemble Z-Score (50/50)"),
                ("rank_50_50", "O2: Ensemble Rank Fusion (50/50)"),
            ):
                cal_out = combine_calibrated_ensemble(sa, sb, va_sa, va_sb, y_va, method=cal_m)
                _record_row(
                    stage="Step 6 Calibrated Ensemble",
                    method=cal_lbl,
                    backbone=f"{bb_a}+{bb_b}",
                    fold_name=fld,
                    face_crop=True,
                    scores=cal_out["scores"],
                    thr_val=float(cal_out["thr_val"]),
                    external_face_crop_applied=(not dataset_is_face_cropped),
                )

        _record_row(
            stage="Step 4 Ensemble",
            method="Step 4 GenD Ensemble (50/50)",
            backbone=f"{bb_a}+{bb_b}",
            fold_name=fld,
            face_crop=True,
            scores=p_eq,
            thr_val=float(thr_eq),
            external_face_crop_applied=(not dataset_is_face_cropped),
        )

    # 4) Step 6 Controlled Ablations & LoRA Q/V checkpoints
    if step06_ablations_dir is not None and Path(step06_ablations_dir).is_dir():
        for ckpt_p in sorted(Path(step06_ablations_dir).rglob("best_crossgen.pt")):
            _, logits_ext, meta = _predict_gend_or_lora_logits(
                ckpt_p, external_manifest_df, None, batch_size, precision, seed=seed, face_crop_override=ext_fc_override
            )
            bb = str(meta["backbone"])
            abl = str(meta.get("ablation", "unknown"))
            fld = str(meta.get("fold_name", "unknown"))
            aid = ckpt_p.parents[3].name if len(ckpt_p.parents) >= 4 else abl
            scores_ext = logits_to_fake_scores(logits_ext)
            raw_thr = meta.get("thr_val")
            if raw_thr is None:
                raw_thr = meta.get("best_thr_val")
            thr_val = float(raw_thr) if raw_thr is not None else 0.0
            trained_fc = bool(meta.get("face_crop", True))
            _record_row(
                stage="Step 6 Controlled Ablation",
                method=f"{aid} ({abl})",
                backbone=bb,
                fold_name=fld,
                face_crop=trained_fc,
                scores=scores_ext,
                thr_val=thr_val,
                external_face_crop_applied=(trained_fc if ext_fc_override is None else bool(ext_fc_override)),
            )

    # 5) Step 6.5 Paper-Faithful Enhancements (Paired FFHQ + SLERP + Multi-Family GenD + Ojha-Aug 768d/Multi-Layer)
    if step06_enhancements_dir is not None and Path(step06_enhancements_dir).is_dir():
        enh_root = Path(step06_enhancements_dir)
        # 5a) Enhanced neural checkpoints (Paired + SLERP + Multi-Family GenD)
        enh_cache_by_tag: dict[str, dict[str, dict[str, Any]]] = {}
        for ckpt_p in sorted(enh_root.rglob("best_crossgen.pt")):
            _, logits_ext, meta = _predict_gend_or_lora_logits(
                ckpt_p, external_manifest_df, None, batch_size, precision, seed=seed, face_crop_override=ext_fc_override
            )
            bb = str(meta["backbone"])
            abl = str(meta.get("ablation", "full_gend"))
            fld = str(meta.get("fold_name", "unknown"))
            exp_id = ckpt_p.parents[3].name if len(ckpt_p.parents) >= 4 else abl
            scores_ext = logits_to_fake_scores(logits_ext)
            probs_ext = compute_softmax_fake_probs(logits_ext)
            raw_thr = meta.get("thr_val") if meta.get("thr_val") is not None else meta.get("best_thr_val")
            thr_val = float(raw_thr) if raw_thr is not None else 0.0
            trained_fc = bool(meta.get("face_crop", True))
            _record_row(
                stage="Step 6.5 Paper Enhancement",
                method=f"{exp_id} ({abl})",
                backbone=bb,
                fold_name=fld,
                face_crop=trained_fc,
                scores=scores_ext,
                thr_val=thr_val,
                external_face_crop_applied=(trained_fc if ext_fc_override is None else bool(ext_fc_override)),
            )
            enh_cache_by_tag.setdefault(f"{exp_id}|{fld}", {})[bb] = {
                "ckpt_path": ckpt_p,
                "scores_ext": scores_ext,
                "probs_ext": probs_ext,
                "meta": meta,
                "exp_id": exp_id,
                "fold_name": fld,
            }

        # Paired/Multi-Family CLIP+DINOv2 Ensembles (50/50 + UCF Entropy + Rank!)
        for tag, bb_map in sorted(enh_cache_by_tag.items()):
            if len(bb_map) < 2:
                continue
            bbs = sorted(bb_map.keys())
            bb_a, bb_b = bbs[0], bbs[1]
            pa, pb = bb_map[bb_a]["probs_ext"], bb_map[bb_b]["probs_ext"]
            sa, sb = bb_map[bb_a]["scores_ext"], bb_map[bb_b]["scores_ext"]
            exp_id = bb_map[bb_a]["exp_id"]
            fld = bb_map[bb_a]["fold_name"]
            p_eq = combine_ensemble_probabilities([pa, pb], [0.5, 0.5])
            thr_eq = 0.5
            if hq_df is not None:
                proto = str(bb_map[bb_a]["meta"].get("protocol", "cross_family"))
                fold_obj = resolve_protocol_fold(proto, fold_name=fld, datasets_config=datasets_config)
                val_df = apply_protocol_fold(hq_df, fold_obj, real_policy="matched_attack")["val"]
                y_va, lg_va_a, _ = _predict_gend_or_lora_logits(bb_map[bb_a]["ckpt_path"], val_df, hq_root_dir, batch_size, precision, seed=seed, face_crop_override=None)
                _, lg_va_b, _ = _predict_gend_or_lora_logits(bb_map[bb_b]["ckpt_path"], val_df, hq_root_dir, batch_size, precision, seed=seed, face_crop_override=None)
                va_pa, va_pb = compute_softmax_fake_probs(lg_va_a), compute_softmax_fake_probs(lg_va_b)
                va_sa, va_sb = logits_to_fake_scores(lg_va_a), logits_to_fake_scores(lg_va_b)
                from deepfake_gen.utils.metrics import calibrate_eer_threshold

                _, thr_eq = calibrate_eer_threshold(y_va, combine_ensemble_probabilities([va_pa, va_pb], [0.5, 0.5]))
                for cal_m, cal_lbl in (
                    ("entropy_weighted", f"{exp_id} Ensemble UCF-Entropy"),
                    ("rank_50_50", f"{exp_id} Ensemble Rank Fusion"),
                ):
                    cal_out = combine_calibrated_ensemble(sa, sb, va_sa, va_sb, y_va, method=cal_m)
                    _record_row(
                        stage="Step 6.5 Paper Enhancement",
                        method=cal_lbl,
                        backbone=f"{bb_a}+{bb_b}",
                        fold_name=fld,
                        face_crop=True,
                        scores=cal_out["scores"],
                        thr_val=float(cal_out["thr_val"]),
                        external_face_crop_applied=(not dataset_is_face_cropped),
                    )
            _record_row(
                stage="Step 6.5 Paper Enhancement",
                method=f"{exp_id} Ensemble (50/50)",
                backbone=f"{bb_a}+{bb_b}",
                fold_name=fld,
                face_crop=True,
                scores=p_eq,
                thr_val=float(thr_eq),
                external_face_crop_applied=(not dataset_is_face_cropped),
            )

        # 5b) Enhanced Ojha / Multi-Layer / 768-d projected frozen sklearn bundles
        from deepfake_gen.step06_ablations_and_external_eval.s05_paired_and_paper_enhancements import (
            extract_enhanced_external_features,
        )

        ext_enh_feats: dict[str, np.ndarray] = {}
        for bp in sorted(enh_root.rglob("*.joblib")):
            b = load_biosig_model_bundle(bp)
            feat_mode = str(b.get("feature_mode", "cls_1024"))
            bb = str(b["backbone"])
            fk = f"{bb}__{feat_mode}"
            if fk not in ext_enh_feats:
                cache_p = out_dir / f"external_features_{dataset_name}_{bb}_{feat_mode}.npy"
                ext_enh_feats[fk] = extract_enhanced_external_features(
                    backbone_name=bb,
                    feature_mode=feat_mode,
                    df=external_manifest_df,
                    cache_path=cache_p,
                    batch_size=batch_size,
                    device=precision["device"],
                )
            scores = score_biosig_model_bundle(b, ext_enh_feats[fk])
            _record_row(
                stage=str(b.get("stage", "Step 6.5 Paper Enhancement")),
                method=str(b["setup"]),
                backbone=bb,
                fold_name=str(b["fold_name"]),
                face_crop=False,
                scores=scores,
                thr_val=float(b["thr_val"]),
                external_face_crop_applied=False,
            )

    res_df = pd.DataFrame(rows)
    p_csv = out_dir / "external_eval_results.csv"
    res_df.to_csv(p_csv, index=False)

    # Aggregated mean summary across folds per (stage, method, backbone)
    agg_rows: list[dict[str, Any]] = []
    if not res_df.empty:
        for (st, meth, bb), grp in res_df.groupby(["stage", "method", "backbone"], sort=False):
            agg_rows.append(
                {
                    "dataset": dataset_name,
                    "stage": st,
                    "method": meth,
                    "backbone": bb,
                    "n_folds": int(len(grp)),
                    "n_external": int(grp["n_external"].iloc[0]),
                    "AUROC_mean": float(grp["AUROC"].mean()),
                    "AUROC_ci_low_mean": float(grp["AUROC_ci_low"].mean()),
                    "AUROC_ci_high_mean": float(grp["AUROC_ci_high"].mean()),
                    "D_EER_pct_mean": float(grp["D_EER_pct"].mean()),
                    "D_EER_ci_low_mean": float(grp["D_EER_ci_low"].mean()),
                    "D_EER_ci_high_mean": float(grp["D_EER_ci_high"].mean()),
                    "Err_frozen_thr_pct_mean": float(grp["Err_frozen_thr_pct"].mean()),
                    "FPR_frozen_thr_pct_mean": float(grp["FPR_frozen_thr_pct"].mean()),
                    "FNR_frozen_thr_pct_mean": float(grp["FNR_frozen_thr_pct"].mean()),
                }
            )
    agg_df = pd.DataFrame(agg_rows)
    p_agg = out_dir / "external_eval_summary.csv"
    agg_df.to_csv(p_agg, index=False)

    summary = {
        "dataset": dataset_name,
        "n_external": int(len(y_ext)),
        "n_bootstrap": int(n_bootstrap),
        "n_evaluated_fold_models": int(len(res_df)),
        "n_unique_methods": int(len(agg_df)),
        "artifacts": {
            "per_fold_csv": p_csv.as_posix(),
            "summary_csv": p_agg.as_posix(),
        },
    }
    p_json = out_dir / "external_eval_summary.json"
    p_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {"per_fold_df": res_df, "summary_df": agg_df, "summary": summary}


# ==============================================================================
# 4. CLI Entrypoint
# ==============================================================================


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 6.3: Lightweight External Cross-Dataset Benchmark (Tier 5) with 95% Bootstrap CIs."
    )
    parser.add_argument("--config", default="configs/exp_step06_ablations_external.yaml")
    parser.add_argument("--preset", default="df40_val_hf", help="Preset dataset (default: df40_val_hf).")
    parser.add_argument("--external-dir", default=None, help="Directory holding/receiving external dataset.")
    parser.add_argument("--external-manifest", default=None, help="Optional custom CSV manifest (path,label).")
    parser.add_argument("--n-samples", type=int, default=2000, help="Balanced total external images (default: 2000).")
    parser.add_argument("--n-bootstrap", type=int, default=1000, help="Bootstrap resamples for 95%% CI (default: 1000).")
    parser.add_argument("--no-download", action="store_true", help="Disable automatic public HuggingFace download.")
    parser.add_argument("--prepare-only", action="store_true", help="Only download/prepare external_manifest.csv.")
    parser.add_argument("--manifest", default=None, help="Step 1 HQReenact manifest (for ensemble val calibration).")
    parser.add_argument("--root-dir", default=None, help="Root resolving HQReenact manifest paths.")
    parser.add_argument("--biosig-models-dir", default=None)
    parser.add_argument("--naive-cnn-dir", default=None)
    parser.add_argument("--step03-runs-dir", default=None)
    parser.add_argument("--step06-ablations-dir", default=None)
    parser.add_argument("--step06-enhancements-dir", default=None)
    parser.add_argument("--no-external-is-cropped", action="store_true", help="Keep FFHQ face_crop on external images (default: disable double-crop when preset is_face_cropped=true).")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    cfg_p = Path(args.config)
    if not cfg_p.is_absolute():
        cfg_p = resolve_repo_root() / cfg_p
    cfg = load_yaml_config(cfg_p) if cfg_p.is_file() else {}
    paths_cfg = cfg.get("paths", {})
    ext_cfg = cfg.get("external_benchmark", {})
    preset_cfg = ext_cfg.get("presets", {}).get(args.preset, {})

    base_out = Path(args.output_dir or (Path(paths_cfg.get("step06_runs_dir", "runs/step06_ablations_and_external_eval")) / "external_eval"))
    ext_dir = Path(args.external_dir or paths_cfg.get("external_data_root", "data/external_df40"))
    step06_root = Path(paths_cfg.get("step06_runs_dir", "runs/step06_ablations_and_external_eval"))

    prep = prepare_external_dataset(
        external_dir=ext_dir,
        output_dir=base_out,
        preset=args.preset,
        download_url=preset_cfg.get("download_url") or None,
        external_manifest=args.external_manifest,
        n_samples=int(args.n_samples),
        allow_download=(not args.no_download),
        seed=args.seed,
    )
    print(
        f"[Step 6.3 Dataset Ready] {prep['info']['dataset_name']} | "
        f"{prep['info']['n_sampled_real']} real + {prep['info']['n_sampled_fake']} fake "
        f"-> {prep['manifest_csv']}"
    )
    if args.prepare_only:
        return

    ext_is_cropped = False if args.no_external_is_cropped else bool(preset_cfg.get("is_face_cropped", True))
    res = evaluate_all_models_on_external(
        external_manifest_df=prep["manifest_df"],
        output_dir=base_out,
        dataset_name=prep["info"]["dataset_name"],
        hq_manifest=args.manifest,
        hq_root_dir=args.root_dir,
        biosig_models_dir=args.biosig_models_dir or (step06_root / "biosig_classifiers" / "biosig_models"),
        naive_cnn_dir=args.naive_cnn_dir or (step06_root / "naive_cnn"),
        step03_runs_dir=args.step03_runs_dir or paths_cfg.get("step03_runs_dir", "runs/step03_gend_training"),
        step06_ablations_dir=args.step06_ablations_dir or (step06_root / "ablations"),
        step06_enhancements_dir=args.step06_enhancements_dir or (step06_root / "paper_enhancements"),
        dataset_is_face_cropped=ext_is_cropped,
        n_bootstrap=int(args.n_bootstrap),
        batch_size=int(args.batch_size),
        device=args.device,
        seed=args.seed,
    )
    print(
        f"[Step 6.3 External Eval OK] Evaluated {res['summary']['n_evaluated_fold_models']} fold models "
        f"({res['summary']['n_unique_methods']} unique methods) on {res['summary']['n_external']} images -> {base_out}"
    )


if __name__ == "__main__":
    main()
