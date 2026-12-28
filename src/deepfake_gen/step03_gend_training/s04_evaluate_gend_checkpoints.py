"""Step 3.4 — GenD Checkpoint Cross-Generator Evaluator, Sec. 4.6 Robustness & Ablation Table.

================================================================================
PURPOSE IN THE CROSS-GENERATOR PIPELINE (STEP 3)
================================================================================
Evaluates one or more trained Step 3 lightweight checkpoints (``best_crossgen.pt``,
``< 1 MB``) on strictly unseen test generators across HQReenact protocols and
GenD Sec. 4.6 degradations, then automatically merges Step 2 Ojha baseline CSVs
when present to produce the publication-ready **GenD Table 6 Ablation Comparison**:

  - ``Setup 1: Ojha LP`` (Step 2 frozen ViT-L/14 Linear Probe)
  - ``Setup 2: Ojha Cosine k-NN`` (Step 2 frozen ViT-L/14 best Cosine k-NN)
  - ``Setup 3: GenD LN+CE`` (Step 3 LayerNorm + Cross-Entropy without L2/UA)
  - ``Setup 4: Full GenD LN+L2+UA`` (Step 3 LayerNorm + L2-CLS + Alignment + Uniformity)

Strict Evaluation Discipline:
  - Always applies the **frozen validation-calibrated threshold ``thr_val``**
    stored inside each checkpoint's metadata (calibrated strictly on the held-out
    unseen validation generator during Step 3.3 — NEVER re-calibrated on test or
    on degraded test images!).
  - Matches training preprocessing automatically (e.g. applies aligned 1.3x face
    cropping before Sec. 4.6 degradations whenever checkpoint ``face_crop=True``).
  - For ``one_to_five``, evaluates all 6 test attacks via ``get_attack_eval_mask``
    (marking ``is_unseen = (test_attack != train_attack)``) for ``clean``, and
    evaluates the fold's 5 unseen test attacks across all requested degradations.

Outputs written into ``<output-dir>``:
  - ``gend_test_results.csv``
  - ``gend_degradation_robustness.csv``
  - ``gend_ablation_comparison.csv``
  - ``gend_step03_summary.md``
  - ``gend_degradation_comparison.png`` (optional when ``matplotlib`` is installed
    and ``--no-plots`` is unset)

================================================================================
WHERE TO RUN (LOCAL CPU vs. GOOGLE COLAB PRO)
================================================================================
- **LOCAL LINUX CPU:** Evaluate ``dummy_cpu`` checkpoints instantaneously via
  ``--dry-run --device cpu --max-batches 2``.
- **GOOGLE COLAB PRO (L4 / A100 GPU):** Evaluate trained ``clip_vit_l14`` or
  ``dinov2_vit_l14`` checkpoints in mixed precision right after Step 3.3 training.

================================================================================
HOW TO EXECUTE IN YOUR UBUNTU TERMINAL (SIMPLE COMMANDS)
================================================================================
Run ``source .venv/bin/activate`` once in your terminal, then:

1. Evaluate a single trained checkpoint across clean + JPEG Q40 on local CPU:
     python3 src/deepfake_gen/step03_gend_training/s04_evaluate_gend_checkpoints.py --checkpoint runs/step03_gend_training/dummy_cpu/full_gend/cross_family/warping_to_latent/best_crossgen.pt --manifest runs/step01_data_preparation/manifests/hqreenact_fast_debug_zero_leakage_manifest.csv --degradations clean,jpeg_q40 --output-dir runs/step03_gend_training/results/dummy_cpu --device cpu --dry-run --max-batches 2 --no-plots

2. Discover and evaluate all trained CLIP GenD checkpoints against Step 2 Ojha baselines:
     python3 src/deepfake_gen/step03_gend_training/s04_evaluate_gend_checkpoints.py --runs-dir runs/step03_gend_training --manifest /content/manifest_colab.csv --root-dir /content --config configs/exp_gend_clip.yaml --backbone clip_vit_l14 --protocol cross_family --step02-results-dir runs/step02_ojha_baselines/results --output-dir runs/step03_gend_training/results/clip_vit_l14

================================================================================
CLI OPTIONS
================================================================================
  --checkpoint PATH         Explicit path to a saved best_crossgen.pt checkpoint
  --runs-dir PATH           Root directory to recursively discover best_crossgen.pt files
  --manifest PATH           Step 1 zero-leakage manifest CSV (required)
  --root-dir PATH           Optional root directory resolving relative manifest paths
  --config PATH             Optional Step 3 YAML config
  --backbone NAME           Optional filter: clip_vit_l14 | dinov2_vit_l14 | dummy_cpu
  --protocol NAME           Optional filter: cross_family | nested_loao | one_to_five
  --fold NAME               Optional fold_name filter when discovering under --runs-dir
  --degradations STR        Comma- (or space-) separated GenD Sec. 4.6 degradations
                            (default: clean,jpeg_q80,jpeg_q60,jpeg_q40,blur_sigma_1,blur_sigma_2,resize_112,resize_64)
  --step02-results-dir PATH Step 2 Ojha results root for side-by-side Table 6 comparison
                            (default: runs/step02_ojha_baselines/results)
  --output-dir PATH         Destination directory for CSVs, Markdown summary, and PNG plot
  --batch-size INT          Evaluation mini-batch size (default: 64)
  --device NAME             auto | cpu | cuda (default: auto)
  --no-plots                Disable optional matplotlib PNG plot generation
  --dry-run                 Evaluate capped balanced slices for instant smoke checks
  --max-batches INT         Max evaluation batches per split/degradation (0 = all; default under --dry-run = 2)
  --seed INT                Deterministic random seed (default: 42)
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd

from deepfake_gen.step01_data_preparation.s01_build_zero_leakage_manifest_and_protocols import (
    apply_protocol_fold,
    get_attack_eval_mask,
    get_protocol_folds,
    load_manifest,
)
from deepfake_gen.step01_data_preparation.s04_pytorch_dataset_and_paired_batch_sampler import (
    HQReenactDataset,
)
from deepfake_gen.step02_ojha_baselines.s01_vision_backbone_loader import (
    BACKBONE_SPECS,
    get_backbone_spec,
)
from deepfake_gen.step03_gend_training.s02_gend_layernorm_classifier import (
    build_gend_model,
    infer_logit_scale_init_from_checkpoint,
    load_lightweight_checkpoint,
)
from deepfake_gen.step03_gend_training.s03_train_gend_colab_trainer import (
    _evaluate_model_on_dataset,
    _extract_state_dict_from_ckpt,
    _is_numpy_dummy_model,
    _load_step03_config,
    build_gend_eval_transform,
    resolve_protocol_fold,
    resolve_training_precision,
    select_stratified_indices,
)
from deepfake_gen.utils.io import seed_everything
from deepfake_gen.utils.metrics import compute_detection_metrics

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

# Canonical GenD Table 6 setup labels & display order.
_ABLATION_TO_SETUP: dict[str, str] = {
    "linear_probe": "Setup 1 (PyTorch): GenD Linear Probe",
    "ln_ce_only": "Setup 3: GenD LN+CE",
    "full_gend": "Setup 4: Full GenD LN+L2+UA",
    "fft_neg_control": "Neg Control: Full Fine-Tuning (FFT)",
}

_SETUP_SORT_ORDER: dict[str, int] = {
    "Setup 1: Ojha LP": 10,
    "Setup 1 (PyTorch): GenD Linear Probe": 15,
    "Setup 2: Ojha Cosine k-NN": 20,
    "Setup 3: GenD LN+CE": 30,
    "Setup 4: Full GenD LN+L2+UA": 40,
    "Neg Control: Full Fine-Tuning (FFT)": 50,
}


# ==============================================================================
# 1. Checkpoint Discovery & Degradation Parsing
# ==============================================================================


def _parse_degradations_arg(raw_items: Sequence[str] | str | None) -> list[str]:
    if raw_items is None:
        return list(DEFAULT_DEGRADATIONS)
    items = [raw_items] if isinstance(raw_items, str) else list(raw_items)
    parsed: list[str] = []
    seen: set[str] = set()
    for item in items:
        for tok in str(item).split(","):
            deg = tok.strip()
            if deg and deg not in seen:
                parsed.append(deg)
                seen.add(deg)
    return parsed or ["clean"]


def discover_gend_checkpoints(
    checkpoint: str | Path | None = None,
    runs_dir: str | Path | None = None,
    backbone: str | None = None,
    protocol: str | None = None,
    fold: str | None = None,
) -> list[Path]:
    """Resolve explicit ``--checkpoint`` or discover ``best_crossgen.pt`` under ``--runs-dir``."""
    if checkpoint is not None:
        ckpt_path = Path(checkpoint)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")
        return [ckpt_path]

    if runs_dir is None:
        raise ValueError("Provide either --checkpoint or --runs-dir to locate Step 3 checkpoints.")

    root = Path(runs_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Step 3 runs directory not found: {root}")

    candidates = sorted(root.rglob("best_crossgen.pt"))
    matched: list[Path] = []
    for p in candidates:
        try:
            payload = load_lightweight_checkpoint(p, map_location="cpu")
            meta = payload.get("metadata", {})
        except Exception:
            continue
        if backbone and str(meta.get("backbone", "")) != str(backbone):
            continue
        if protocol and str(meta.get("protocol", "")) != str(protocol):
            continue
        if fold and str(meta.get("fold_name", "")) != str(fold):
            continue
        matched.append(p)

    if not matched:
        raise FileNotFoundError(
            f"No matching 'best_crossgen.pt' checkpoints found under {root} "
            f"(filters: backbone={backbone}, protocol={protocol}, fold={fold})."
        )
    return matched


def _setup_name_for_ablation(ablation: str) -> str:
    return _ABLATION_TO_SETUP.get(str(ablation), f"GenD ({ablation})")


# ==============================================================================
# 2. Single-Checkpoint Unseen Cross-Generator & Sec. 4.6 Evaluator
# ==============================================================================


def _eval_slice(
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
    thr_val: float,
    max_samples: int,
    seed: int,
) -> tuple[dict[str, float], int]:
    """Evaluate a loaded model on one manifest slice under ``degradation`` with frozen ``thr_val``."""
    work_df = eval_df
    if max_samples > 0 and len(eval_df) > max_samples:
        idx = select_stratified_indices(
            eval_df["label"].to_numpy(dtype=np.int64),
            max_samples=max_samples,
            seed=seed,
        )
        work_df = eval_df.iloc[idx].reset_index(drop=True)

    is_dummy = _is_numpy_dummy_model(model)
    tfm = build_gend_eval_transform(
        image_size=image_size,
        face_crop=face_crop,
        crop_margin=crop_margin,
        degradation=degradation,
    )
    ds = HQReenactDataset(
        manifest=work_df,
        root_dir=root_dir,
        transform=tfm,
        output_format="numpy" if is_dummy else "torch",
        norm_mean=spec.mean,
        norm_std=spec.std,
    )
    y_true, scores = _evaluate_model_on_dataset(
        model=model,
        dataset=ds,
        batch_size=batch_size,
        precision=precision,
        num_workers=0,
    )
    metrics = compute_detection_metrics(y_true, scores, threshold=thr_val)
    return metrics, len(work_df)


def evaluate_gend_checkpoint(
    checkpoint_path: str | Path,
    manifest: pd.DataFrame | str | Path,
    root_dir: str | Path | None = None,
    degradations: Sequence[str] = DEFAULT_DEGRADATIONS,
    datasets_config: str | Path = "configs/datasets.yaml",
    batch_size: int = 64,
    device: str = "auto",
    dry_run: bool = False,
    max_batches: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate one saved Step 3 checkpoint on unseen test generators & Sec. 4.6 degradations.

    Uses the **frozen validation-calibrated threshold ``thr_val``** stored inside the
    checkpoint metadata — NEVER re-calibrates thresholds on unseen or degraded test data.
    """
    seed_everything(seed)
    ckpt_p = Path(checkpoint_path)
    ckpt_size_kb = round(ckpt_p.stat().st_size / 1024.0, 2)

    df = manifest if isinstance(manifest, pd.DataFrame) else load_manifest(manifest)
    precision = resolve_training_precision(
        device=device,
        requested_dtype="auto",
        effective_batch_size=batch_size,
        t4_micro_batch_size=batch_size,
    )

    payload = load_lightweight_checkpoint(ckpt_p, map_location=precision["device"])
    meta = dict(payload.get("metadata", {}))

    backbone = str(meta["backbone"])
    ablation = str(meta.get("ablation", "full_gend"))
    protocol: Literal["cross_family", "nested_loao", "one_to_five", "multi_family_hq"] = meta["protocol"]
    fold_name = str(meta["fold_name"])
    real_policy: Literal["matched_attack", "all_split"] = meta.get("real_policy", "matched_attack")
    face_crop = bool(meta.get("face_crop", False))
    crop_margin = float(meta.get("crop_margin", 1.3))
    spec = get_backbone_spec(backbone)
    image_size = int(meta.get("image_size", spec.image_size))
    epoch = int(meta.get("epoch", 0))
    trainable_pct = float(meta.get("parameter_summary", {}).get("trainable_pct", np.nan))

    if "thr_val" not in meta or meta["thr_val"] is None:
        raise ValueError(
            f"Checkpoint {ckpt_p} is missing frozen validation threshold 'thr_val' in metadata."
        )
    thr_val = float(meta["thr_val"])
    val_auroc = float(meta.get("val_AUROC", meta.get("best_val_auroc", np.nan)))
    val_ap = float(meta.get("val_AP", np.nan))
    val_eer_pct = float(meta.get("val_D_EER_pct", np.nan))

    # Rebuild model & load trainable LN + linear head parameters from <1 MB checkpoint.
    ckpt_logit_scale_init = infer_logit_scale_init_from_checkpoint(payload)
    model = build_gend_model(
        backbone_name=backbone,
        ablation=ablation,
        num_classes=2,
        device=precision["device"],
        pretrained=True,
        seed=seed,
        logit_scale_init=ckpt_logit_scale_init,
    )
    model.load_trainable_state_dict(_extract_state_dict_from_ckpt(payload))
    if not _is_numpy_dummy_model(model):
        model.eval()

    fold = resolve_protocol_fold(protocol, fold_name=fold_name, datasets_config=datasets_config)
    splits = apply_protocol_fold(df, fold, real_policy=real_policy)
    fold_test_df = splits["test"]

    eff_max_batches = int(max_batches)
    if dry_run and eff_max_batches <= 0:
        eff_max_batches = 2
    max_samples = (eff_max_batches * max(1, int(batch_size))) if eff_max_batches > 0 else 0
    if dry_run and max_samples > 0:
        max_samples = min(max_samples, 32)

    deg_list = _parse_degradations_arg(degradations)
    setup_label = _setup_name_for_ablation(ablation)
    test_rows: list[dict[str, Any]] = []
    deg_rows: list[dict[str, Any]] = []

    # 1) Clean unseen test evaluation (including full 6-attack sweep for one_to_five).
    clean_fold_metrics: dict[str, float] | None = None
    clean_fold_n = 0
    if protocol == "one_to_five":
        all_attacks = [
            f.train_attacks[0] for f in get_protocol_folds("one_to_five", config_path=datasets_config)
        ]
        train_atk = fold.train_attacks[0]
        val_atk = fold.val_attacks[0]
        for test_atk in all_attacks:
            m_te = get_attack_eval_mask(df, attack=test_atk, split="test", real_policy=real_policy)
            atk_df = df.loc[m_te].reset_index(drop=True)
            metrics, n_eval = _eval_slice(
                model=model,
                eval_df=atk_df,
                root_dir=root_dir,
                spec=spec,
                image_size=image_size,
                face_crop=face_crop,
                crop_margin=crop_margin,
                degradation="clean",
                batch_size=batch_size,
                precision=precision,
                thr_val=thr_val,
                max_samples=max_samples,
                seed=seed,
            )
            test_rows.append(
                {
                    "checkpoint": ckpt_p.as_posix(),
                    "backbone": backbone,
                    "ablation": ablation,
                    "setup": setup_label,
                    "protocol": protocol,
                    "fold_name": fold.fold_name,
                    "train_attacks": ",".join(fold.train_attacks),
                    "val_attacks": ",".join(fold.val_attacks),
                    "test_attack": test_atk,
                    "is_unseen": bool(test_atk != train_atk),
                    "is_val_attack": bool(test_atk == val_atk),
                    "degradation": "clean",
                    "epoch": epoch,
                    "n_test": n_eval,
                    **metrics,
                    "val_AUROC": val_auroc,
                    "val_AP": val_ap,
                    "val_D_EER_pct": val_eer_pct,
                    "thr_val": thr_val,
                    "face_crop": face_crop,
                    "ckpt_size_kb": ckpt_size_kb,
                    "trainable_pct": trainable_pct,
                }
            )
    else:
        clean_fold_metrics, clean_fold_n = _eval_slice(
            model=model,
            eval_df=fold_test_df,
            root_dir=root_dir,
            spec=spec,
            image_size=image_size,
            face_crop=face_crop,
            crop_margin=crop_margin,
            degradation="clean",
            batch_size=batch_size,
            precision=precision,
            thr_val=thr_val,
            max_samples=max_samples,
            seed=seed,
        )
        test_rows.append(
            {
                "checkpoint": ckpt_p.as_posix(),
                "backbone": backbone,
                "ablation": ablation,
                "setup": setup_label,
                "protocol": protocol,
                "fold_name": fold.fold_name,
                "train_attacks": ",".join(fold.train_attacks),
                "val_attacks": ",".join(fold.val_attacks),
                "test_attack": ",".join(fold.test_attacks),
                "is_unseen": True,
                "is_val_attack": False,
                "degradation": "clean",
                "epoch": epoch,
                "n_test": clean_fold_n,
                **clean_fold_metrics,
                "val_AUROC": val_auroc,
                "val_AP": val_ap,
                "val_D_EER_pct": val_eer_pct,
                "thr_val": thr_val,
                "face_crop": face_crop,
                "ckpt_size_kb": ckpt_size_kb,
                "trainable_pct": trainable_pct,
            }
        )

    # 2) GenD Sec. 4.6 degradation robustness sweep on the fold's unseen test split.
    for deg in deg_list:
        if deg == "clean" and clean_fold_metrics is not None:
            metrics, n_eval = clean_fold_metrics, clean_fold_n
        else:
            metrics, n_eval = _eval_slice(
                model=model,
                eval_df=fold_test_df,
                root_dir=root_dir,
                spec=spec,
                image_size=image_size,
                face_crop=face_crop,
                crop_margin=crop_margin,
                degradation=deg,
                batch_size=batch_size,
                precision=precision,
                thr_val=thr_val,
                max_samples=max_samples,
                seed=seed,
            )
        deg_rows.append(
            {
                "checkpoint": ckpt_p.as_posix(),
                "backbone": backbone,
                "ablation": ablation,
                "setup": setup_label,
                "protocol": protocol,
                "fold_name": fold.fold_name,
                "test_attacks": ",".join(fold.test_attacks),
                "degradation": deg,
                "epoch": epoch,
                "n_test": n_eval,
                **metrics,
                "clean_val_AUROC": val_auroc,
                "clean_val_D_EER_pct": val_eer_pct,
                "thr_val": thr_val,
                "face_crop": face_crop,
            }
        )

    del model
    gc.collect()
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass

    return {
        "checkpoint": ckpt_p,
        "metadata": meta,
        "test_rows": test_rows,
        "degradation_rows": deg_rows,
    }


# ==============================================================================
# 3. Step 2 Ojha Baseline Loader & GenD Table 6 Ablation Comparison
# ==============================================================================


def _load_step02_csvs(
    step02_results_dir: str | Path | None,
    backbone: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Load available Step 2 Ojha CSVs for side-by-side comparison (graceful if absent)."""
    if step02_results_dir is None:
        return {}
    base = Path(step02_results_dir)
    if not base.is_dir():
        return {}

    search_dirs: list[Path] = []
    if backbone and (base / backbone).is_dir():
        search_dirs.append(base / backbone)
    search_dirs.append(base)

    file_candidates: dict[str, tuple[str, ...]] = {
        "cross_family": ("ojha_cross_family_results.csv", "ojha_cross_family.csv"),
        "nested_loao": ("ojha_nested_loao_results.csv", "ojha_nested_loao.csv"),
        "one_to_five": (
            "ojha_one_to_five_6x6_matrix.csv",
            "ojha_one_to_five_results.csv",
            "ojha_one_to_five.csv",
        ),
        "degradation": ("ojha_degradation_robustness.csv",),
    }

    loaded: dict[str, pd.DataFrame] = {}
    for key, names in file_candidates.items():
        for d in search_dirs:
            found = False
            for fname in names:
                p = d / fname
                if p.is_file():
                    try:
                        df_part = pd.read_csv(p)
                        if not df_part.empty:
                            loaded[key] = df_part
                            found = True
                            break
                    except (OSError, pd.errors.EmptyDataError):
                        continue
            if found:
                break
    return loaded


def _safe_mean(df: pd.DataFrame, col: str) -> float:
    if col not in df.columns or df[col].dropna().empty:
        return float("nan")
    return float(df[col].astype(float).mean())


def _safe_std(df: pd.DataFrame, col: str) -> float:
    if col not in df.columns or df[col].dropna().empty:
        return float("nan")
    return float(df[col].astype(float).std(ddof=0))


def _filter_unseen_rows(df: pd.DataFrame) -> pd.DataFrame:
    if "is_unseen" not in df.columns:
        return df
    mask = df["is_unseen"].astype(str).str.lower().isin({"true", "1"})
    return df[mask] if mask.any() else df


def build_ablation_comparison_table(
    gend_test_df: pd.DataFrame,
    step02_results_dir: str | Path | None = None,
    backbone: str | None = None,
) -> pd.DataFrame:
    """Build side-by-side GenD Table 6 comparison merging Step 2 Ojha & Step 3 GenD runs.

    Compares up to 4 canonical setups per evaluated protocol:
      - ``Setup 1: Ojha LP`` (from Step 2 CSVs when present)
      - ``Setup 2: Ojha Cosine k-NN`` (best k from Step 2 CSVs when present)
      - ``Setup 3: GenD LN+CE`` (Step 3 ``ln_ce_only``)
      - ``Setup 4: Full GenD LN+L2+UA`` (Step 3 ``full_gend``)
    """
    rows: list[dict[str, Any]] = []
    if gend_test_df.empty:
        return pd.DataFrame(
            columns=[
                "setup",
                "source",
                "backbone",
                "protocol",
                "method_detail",
                "n_eval_rows",
                "AUROC_mean",
                "AUROC_std",
                "AP_mean",
                "D_EER_pct_mean",
                "Err_pct_mean",
                "FPR_pct_mean",
                "FNR_pct_mean",
                "delta_AUROC_vs_ojha_lp",
            ]
        )

    inferred_backbone = backbone or str(gend_test_df["backbone"].iloc[0])
    protocols = list(dict.fromkeys(gend_test_df["protocol"].astype(str).tolist()))

    # 1) Add Step 2 Ojha baselines (Setup 1: LP, Setup 2: best Cosine k-NN) for matching protocols.
    step02_dfs = _load_step02_csvs(step02_results_dir, backbone=inferred_backbone)
    for proto in protocols:
        s2_df = step02_dfs.get(proto)
        if s2_df is None or s2_df.empty or "classifier" not in s2_df.columns:
            continue
        if "backbone" in s2_df.columns:
            bb_match = s2_df[s2_df["backbone"].astype(str) == inferred_backbone]
            if not bb_match.empty:
                s2_df = bb_match
        unseen_s2 = _filter_unseen_rows(s2_df)

        # Setup 1: Ojha Linear Probe
        lp_part = unseen_s2[unseen_s2["classifier"].astype(str) == "linear_probe"]
        if not lp_part.empty:
            rows.append(
                {
                    "setup": "Setup 1: Ojha LP",
                    "source": "step02_ojha",
                    "backbone": inferred_backbone,
                    "protocol": proto,
                    "method_detail": "linear_probe",
                    "n_eval_rows": int(len(lp_part)),
                    "AUROC_mean": _safe_mean(lp_part, "AUROC"),
                    "AUROC_std": _safe_std(lp_part, "AUROC"),
                    "AP_mean": _safe_mean(lp_part, "AP"),
                    "D_EER_pct_mean": _safe_mean(lp_part, "D_EER_pct"),
                    "Err_pct_mean": _safe_mean(lp_part, "Err_pct"),
                    "FPR_pct_mean": _safe_mean(lp_part, "FPR_pct"),
                    "FNR_pct_mean": _safe_mean(lp_part, "FNR_pct"),
                }
            )

        # Setup 2: Best Ojha Cosine k-NN
        knn_clfs = [
            c
            for c in dict.fromkeys(unseen_s2["classifier"].astype(str).tolist())
            if c.startswith("cosine_knn")
        ]
        if knn_clfs:
            best_knn_name = max(
                knn_clfs,
                key=lambda c: _safe_mean(unseen_s2[unseen_s2["classifier"] == c], "AUROC"),
            )
            knn_part = unseen_s2[unseen_s2["classifier"].astype(str) == best_knn_name]
            rows.append(
                {
                    "setup": "Setup 2: Ojha Cosine k-NN",
                    "source": "step02_ojha",
                    "backbone": inferred_backbone,
                    "protocol": proto,
                    "method_detail": best_knn_name,
                    "n_eval_rows": int(len(knn_part)),
                    "AUROC_mean": _safe_mean(knn_part, "AUROC"),
                    "AUROC_std": _safe_std(knn_part, "AUROC"),
                    "AP_mean": _safe_mean(knn_part, "AP"),
                    "D_EER_pct_mean": _safe_mean(knn_part, "D_EER_pct"),
                    "Err_pct_mean": _safe_mean(knn_part, "Err_pct"),
                    "FPR_pct_mean": _safe_mean(knn_part, "FPR_pct"),
                    "FNR_pct_mean": _safe_mean(knn_part, "FNR_pct"),
                }
            )

    # 2) Add Step 3 GenD evaluated setups (Setup 3: LN+CE, Setup 4: Full GenD, etc.).
    for (proto, bb, ablation), grp in gend_test_df.groupby(
        ["protocol", "backbone", "ablation"], sort=False
    ):
        unseen_grp = _filter_unseen_rows(grp)
        setup_label = _setup_name_for_ablation(str(ablation))
        rows.append(
            {
                "setup": setup_label,
                "source": "step03_gend",
                "backbone": str(bb),
                "protocol": str(proto),
                "method_detail": str(ablation),
                "n_eval_rows": int(len(unseen_grp)),
                "AUROC_mean": _safe_mean(unseen_grp, "AUROC"),
                "AUROC_std": _safe_std(unseen_grp, "AUROC"),
                "AP_mean": _safe_mean(unseen_grp, "AP"),
                "D_EER_pct_mean": _safe_mean(unseen_grp, "D_EER_pct"),
                "Err_pct_mean": _safe_mean(unseen_grp, "Err_pct"),
                "FPR_pct_mean": _safe_mean(unseen_grp, "FPR_pct"),
                "FNR_pct_mean": _safe_mean(unseen_grp, "FNR_pct"),
            }
        )

    out_df = pd.DataFrame(rows)
    if out_df.empty:
        return out_df

    # Compute delta AUROC vs Setup 1 Ojha LP per (protocol, backbone).
    lp_ref: dict[tuple[str, str], float] = {}
    for r in out_df.itertuples(index=False):
        if r.setup == "Setup 1: Ojha LP" and np.isfinite(r.AUROC_mean):
            lp_ref[(str(r.protocol), str(r.backbone))] = float(r.AUROC_mean)

    deltas: list[float] = []
    for r in out_df.itertuples(index=False):
        ref = lp_ref.get((str(r.protocol), str(r.backbone)))
        if ref is not None and np.isfinite(r.AUROC_mean):
            deltas.append(float(r.AUROC_mean) - ref)
        else:
            deltas.append(float("nan"))
    out_df["delta_AUROC_vs_ojha_lp"] = deltas

    out_df["_order"] = out_df["setup"].map(lambda s: _SETUP_SORT_ORDER.get(str(s), 99))
    out_df = (
        out_df.sort_values(by=["protocol", "backbone", "_order", "setup"], kind="mergesort")
        .drop(columns=["_order"])
        .reset_index(drop=True)
    )
    return out_df


# ==============================================================================
# 4. Publication-Ready Markdown Report & Optional Matplotlib Plot
# ==============================================================================


def _fmt_num(val: Any, digits: int = 2) -> str:
    try:
        f = float(val)
        if not np.isfinite(f):
            return "-"
        return f"{f:.{digits}f}"
    except (TypeError, ValueError):
        return "-"


def render_step03_summary_markdown(
    gend_test_df: pd.DataFrame,
    gend_deg_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    backbone: str | None = None,
    step02_results_dir: str | Path | None = None,
) -> str:
    """Render concise Markdown summary report for Step 3 GenD evaluation & Table 6 ablations."""
    bb_label = backbone or (
        str(gend_test_df["backbone"].iloc[0]) if not gend_test_df.empty else "unknown"
    )
    n_ckpts = (
        int(gend_test_df["checkpoint"].nunique())
        if (not gend_test_df.empty and "checkpoint" in gend_test_df.columns)
        else 0
    )
    has_step02 = (not ablation_df.empty) and bool((ablation_df["source"] == "step02_ojha").any())

    lines: list[str] = [
        f"# Step 3 — GenD LayerNorm-Only PEFT Evaluation Summary (`{bb_label}`)",
        "",
        f"- **Backbone:** `{bb_label}`",
        f"- **Evaluated checkpoints:** {n_ckpts}",
        f"- **Step 2 Ojha baseline merge:** {'Yes (`' + str(step02_results_dir) + '`)' if has_step02 else 'Not present (Step 3 only)'}",
        "- **Threshold discipline:** All fixed-threshold metrics (`Err_%`, `FPR_%`, `FNR_%`) use each checkpoint's **frozen validation-calibrated `thr_val`** (calibrated strictly on held-out unseen `val` generator, never on test or degraded images).",
        "",
        "## 1. GenD Table 6 Ablation Comparison (Unseen Cross-Generator Mean)",
        "",
        "| Protocol | Setup | Detail | Unseen AUROC | Δ vs Ojha LP | AP | D-EER (%) | Err (%) | FPR (%) | FNR (%) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for r in ablation_df.itertuples(index=False):
        delta_str = (
            f"{float(r.delta_AUROC_vs_ojha_lp):+.4f}"
            if np.isfinite(r.delta_AUROC_vs_ojha_lp)
            else "-"
        )
        lines.append(
            f"| `{r.protocol}` | **{r.setup}** | `{r.method_detail}` | "
            f"{_fmt_num(r.AUROC_mean, 4)} | {delta_str} | {_fmt_num(r.AP_mean, 4)} | "
            f"{_fmt_num(r.D_EER_pct_mean, 2)} | {_fmt_num(r.Err_pct_mean, 2)} | "
            f"{_fmt_num(r.FPR_pct_mean, 2)} | {_fmt_num(r.FNR_pct_mean, 2)} |"
        )

    lines.extend(
        [
            "",
            "## 2. Per-Fold Unseen Test Results (Clean, Frozen `thr_val`)",
            "",
            "| Protocol | Fold | Ablation | Test Generator(s) | Unseen | AUROC | AP | D-EER (%) | Err (%) | FPR (%) | FNR (%) | `thr_val` | Ckpt (KB) | Trainable (%) |",
            "| --- | --- | --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in gend_test_df.itertuples(index=False):
        lines.append(
            f"| `{r.protocol}` | `{r.fold_name}` | `{r.ablation}` | `{r.test_attack}` | "
            f"{'Yes' if bool(r.is_unseen) else 'No'} | {_fmt_num(r.AUROC, 4)} | "
            f"{_fmt_num(r.AP, 4)} | {_fmt_num(r.D_EER_pct, 2)} | {_fmt_num(r.Err_pct, 2)} | "
            f"{_fmt_num(r.FPR_pct, 2)} | {_fmt_num(r.FNR_pct, 2)} | {_fmt_num(r.thr_val, 4)} | "
            f"{_fmt_num(getattr(r, 'ckpt_size_kb', np.nan), 1)} | "
            f"{_fmt_num(getattr(r, 'trainable_pct', np.nan), 4)} |"
        )

    if not gend_deg_df.empty:
        lines.extend(
            [
                "",
                "## 3. Degradation Robustness (GenD Sec. 4.6 — Frozen Clean `thr_val`)",
                "",
                "| Degradation | Protocol | Setup | Mean AUROC | Mean D-EER (%) | Mean Err (%) | Mean FPR (%) | Mean FNR (%) |",
                "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        deg_order = list(dict.fromkeys(gend_deg_df["degradation"].astype(str).tolist()))
        for deg in deg_order:
            sub_d = gend_deg_df[gend_deg_df["degradation"].astype(str) == deg]
            for (proto, setup), grp in sub_d.groupby(["protocol", "setup"], sort=False):
                lines.append(
                    f"| `{deg}` | `{proto}` | {setup} | {_fmt_num(_safe_mean(grp, 'AUROC'), 4)} | "
                    f"{_fmt_num(_safe_mean(grp, 'D_EER_pct'), 2)} | "
                    f"{_fmt_num(_safe_mean(grp, 'Err_pct'), 2)} | "
                    f"{_fmt_num(_safe_mean(grp, 'FPR_pct'), 2)} | "
                    f"{_fmt_num(_safe_mean(grp, 'FNR_pct'), 2)} |"
                )

    lines.append("")
    return "\n".join(lines)


def save_gend_plots(
    out_dir: str | Path,
    gend_deg_df: pd.DataFrame,
    step02_deg_df: pd.DataFrame | None = None,
    backbone: str = "",
) -> list[Path]:
    """Save optional degradation comparison PNG chart (guarded by ``try: import matplotlib``)."""
    if gend_deg_df.empty:
        return []
    try:
        import matplotlib  # type: ignore[import-not-found]

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore[import-not-found]
    except ImportError:
        print("[Step 3.4 INFO] matplotlib not installed; skipping optional PNG plots.")
        return []

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    degs = list(dict.fromkeys(gend_deg_df["degradation"].astype(str).tolist()))
    x_idx = np.arange(len(degs))

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))

    # Plot Step 3 GenD setups.
    for setup in dict.fromkeys(gend_deg_df["setup"].astype(str).tolist()):
        sub = gend_deg_df[gend_deg_df["setup"].astype(str) == setup]
        aucs = [_safe_mean(sub[sub["degradation"] == d], "AUROC") for d in degs]
        fnrs = [_safe_mean(sub[sub["degradation"] == d], "FNR_pct") for d in degs]
        axes[0].plot(x_idx, aucs, marker="o", linewidth=2.0, label=setup)
        axes[1].plot(x_idx, fnrs, marker="s", linewidth=2.0, label=setup)

    # Overlay Step 2 Ojha LP & best Cosine k-NN degradation curves when available.
    if step02_deg_df is not None and not step02_deg_df.empty and "classifier" in step02_deg_df.columns:
        s2_filt = step02_deg_df
        protocols_in_gend = set(gend_deg_df["protocol"].astype(str).unique())
        if "protocol" in s2_filt.columns:
            matched_p = s2_filt[s2_filt["protocol"].astype(str).isin(protocols_in_gend)]
            if not matched_p.empty:
                s2_filt = matched_p

        overlay_specs = [("linear_probe", "Setup 1: Ojha LP")]
        knn_names = [
            c
            for c in dict.fromkeys(s2_filt["classifier"].astype(str).tolist())
            if c.startswith("cosine_knn")
        ]
        if knn_names:
            best_knn = max(
                knn_names,
                key=lambda c: _safe_mean(s2_filt[s2_filt["classifier"] == c], "AUROC"),
            )
            overlay_specs.append((best_knn, f"Setup 2: Ojha ({best_knn})"))

        for clf_key, label in overlay_specs:
            sub_s2 = s2_filt[s2_filt["classifier"].astype(str) == clf_key]
            if sub_s2.empty:
                continue
            aucs = [_safe_mean(sub_s2[sub_s2["degradation"] == d], "AUROC") for d in degs]
            fnrs = [_safe_mean(sub_s2[sub_s2["degradation"] == d], "FNR_pct") for d in degs]
            if any(np.isfinite(aucs)):
                axes[0].plot(x_idx, aucs, marker="^", linestyle="--", alpha=0.85, label=label)
                axes[1].plot(x_idx, fnrs, marker="v", linestyle="--", alpha=0.85, label=label)

    title_prefix = f"{backbone} | " if backbone else ""
    axes[0].set_title(f"{title_prefix}Unseen Cross-Generator AUROC vs Degradation")
    axes[0].set_ylabel("Mean Unseen AUROC")
    axes[0].set_ylim(0.45, 1.02)
    axes[1].set_title(f"{title_prefix}Unseen Cross-Generator FNR (%) (Frozen Clean thr_val)")
    axes[1].set_ylabel("Mean Unseen FNR (%)")
    axes[1].set_ylim(0.0, 100.0)

    for ax in axes:
        ax.set_xticks(x_idx)
        ax.set_xticklabels(degs, rotation=35, ha="right", fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8)

    fig.tight_layout()
    plot_path = dest / "gend_degradation_comparison.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return [plot_path]


# ==============================================================================
# 5. CLI Entrypoint
# ==============================================================================


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 3.4: Evaluate saved Step 3 GenD checkpoints on unseen test generators & Sec. 4.6 degradations."
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Explicit path to a saved best_crossgen.pt checkpoint.",
    )
    parser.add_argument(
        "--runs-dir",
        default=None,
        help="Directory to recursively discover best_crossgen.pt checkpoints.",
    )
    parser.add_argument("--manifest", required=True, help="Step 1 zero-leakage manifest CSV path.")
    parser.add_argument(
        "--root-dir",
        default=None,
        help="Optional root directory resolving relative manifest paths.",
    )
    parser.add_argument("--config", default=None, help="Optional Step 3 YAML configuration.")
    parser.add_argument(
        "--backbone",
        choices=sorted(BACKBONE_SPECS.keys()),
        default=None,
        help="Optional backbone filter when discovering checkpoints.",
    )
    parser.add_argument(
        "--protocol",
        choices=["cross_family", "nested_loao", "one_to_five", "multi_family_hq"],
        default=None,
        help="Optional protocol filter when discovering checkpoints.",
    )
    parser.add_argument(
        "--fold",
        default=None,
        help="Optional fold name filter when discovering checkpoints.",
    )
    parser.add_argument(
        "--degradations",
        nargs="+",
        default=None,
        help="Comma- or space-separated Sec. 4.6 degradations (default from YAML or full 8-condition suite).",
    )
    parser.add_argument(
        "--step02-results-dir",
        default=None,
        help="Step 2 Ojha results root for Table 6 comparison (default: runs/step02_ojha_baselines/results).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output folder for CSVs, Markdown summary, and optional PNG plot.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Evaluation mini-batch size (default: 64).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Compute device (default: auto).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Disable optional matplotlib PNG chart generation.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Evaluate capped balanced slices for instant smoke checks.",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=0,
        help="Max batches per split/degradation (0 = all; defaults to 2 under --dry-run).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed (default: 42).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    cfg = _load_step03_config(args.config, backbone=args.backbone or "clip_vit_l14")

    runs_dir = args.runs_dir
    if args.checkpoint is None and runs_dir is None:
        runs_dir = cfg.get("paths", {}).get("step03_runs_root", "runs/step03_gend_training")

    ckpts = discover_gend_checkpoints(
        checkpoint=args.checkpoint,
        runs_dir=runs_dir,
        backbone=args.backbone,
        protocol=args.protocol,
        fold=args.fold,
    )

    cfg_degs = cfg.get("evaluation", {}).get("degradations", DEFAULT_DEGRADATIONS)
    degradations = (
        _parse_degradations_arg(args.degradations)
        if args.degradations is not None
        else _parse_degradations_arg(cfg_degs)
    )

    df = load_manifest(args.manifest)
    all_test_rows: list[dict[str, Any]] = []
    all_deg_rows: list[dict[str, Any]] = []
    for ckpt_p in ckpts:
        res = evaluate_gend_checkpoint(
            checkpoint_path=ckpt_p,
            manifest=df,
            root_dir=args.root_dir,
            degradations=degradations,
            batch_size=args.batch_size,
            device=args.device,
            dry_run=args.dry_run,
            max_batches=args.max_batches,
            seed=args.seed,
        )
        all_test_rows.extend(res["test_rows"])
        all_deg_rows.extend(res["degradation_rows"])

    gend_test_df = pd.DataFrame(all_test_rows)
    gend_deg_df = pd.DataFrame(all_deg_rows)
    inferred_backbone = args.backbone or str(gend_test_df["backbone"].iloc[0])

    step02_dir = (
        args.step02_results_dir
        if args.step02_results_dir is not None
        else cfg.get("paths", {}).get("step02_results_root", "runs/step02_ojha_baselines/results")
    )
    ablation_df = build_ablation_comparison_table(
        gend_test_df=gend_test_df,
        step02_results_dir=step02_dir,
        backbone=inferred_backbone,
    )

    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        base_runs = cfg.get("paths", {}).get("step03_runs_root", "runs/step03_gend_training")
        out_dir = Path(base_runs) / "results" / inferred_backbone
    out_dir.mkdir(parents=True, exist_ok=True)

    p_test = out_dir / "gend_test_results.csv"
    p_deg = out_dir / "gend_degradation_robustness.csv"
    p_abl = out_dir / "gend_ablation_comparison.csv"
    p_md = out_dir / "gend_step03_summary.md"

    gend_test_df.to_csv(p_test, index=False)
    gend_deg_df.to_csv(p_deg, index=False)
    ablation_df.to_csv(p_abl, index=False)

    summary_md = render_step03_summary_markdown(
        gend_test_df=gend_test_df,
        gend_deg_df=gend_deg_df,
        ablation_df=ablation_df,
        backbone=inferred_backbone,
        step02_results_dir=step02_dir,
    )
    p_md.write_text(summary_md, encoding="utf-8")

    plot_paths: list[Path] = []
    if not args.no_plots:
        step02_deg_df = _load_step02_csvs(step02_dir, backbone=inferred_backbone).get("degradation")
        plot_paths = save_gend_plots(
            out_dir=out_dir,
            gend_deg_df=gend_deg_df,
            step02_deg_df=step02_deg_df,
            backbone=inferred_backbone,
        )

    print(
        f"[Step 3.4 OK] Evaluated {len(ckpts)} checkpoint(s) for '{inferred_backbone}' "
        f"across degradations={degradations} -> {out_dir}"
    )
    print(f"  - Unseen test results : {p_test} ({len(gend_test_df)} rows)")
    print(f"  - Degradation suite   : {p_deg} ({len(gend_deg_df)} rows)")
    print(f"  - Table 6 ablation    : {p_abl} ({len(ablation_df)} rows)")
    print(f"  - Markdown summary    : {p_md}")
    if plot_paths:
        print(f"  - Saved PNG plots     : {[p.name for p in plot_paths]}")


if __name__ == "__main__":
    main()
