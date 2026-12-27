"""Step 5 — Final Master Cross-Generator Scoreboard, Tiered HQReenact BIOSIG 2026 Benchmark & Figures.

================================================================================
PURPOSE IN THE CROSS-GENERATOR PIPELINE (STEPS 4 & 5)
================================================================================
Aggregates ALL synced results across the entire project into a transparent,
defense-ready publication package under ``runs/step04_05_final_evaluation/scoreboard/``:

  1. **Protocol-Matched & Master Cross-Generator Scoreboard (``final_master_scoreboard.csv``):**
     - Highlights a strict **Protocol-Matched `cross_family` Direct Comparison**
       (Step 2 Ojha vs. Step 3 GenD vs. Step 4 Ensemble on the exact same 2 folds,
       explicitly documenting preprocessing asymmetry: raw 256x256 vs. face_crop 1.3x + aug,
       training sample counts, `logit_scale`, and Val-Tuned weights).
     - Unifies all Step 2 (`one_to_five`, `nested_loao`, `cross_family`), Step 3 GenD,
       and Step 4 Zero-Cost Probability Ensembles (`50/50` & `Val-Tuned`).
  2. **Tiered Closest-Conditions Benchmark vs. Original HQReenact Paper
     (``final_vs_hqreenact_paper_comparison.csv``):**
     Separates verbatim ``Facereenactment_Dataset.pdf`` (BIOSIG 2026, Tables 1–3 & Figs. 4–5)
     and project metrics into **5 non-conflated difficulty tiers**:
       - **Tier 1 — Intra-Dataset (Seen Generators):** Paper Exp 2 (`OpenCLIP SVC 0.19%`,
         `DINOv2 SVC 0.03%`) vs. our closest match: Step 2 `1->5` In-Domain Diagonal
         (`train == test`, `CLIP LP 0.17%`, `DINOv2 LP 0.56%`).
       - **Tier 2 — Unseen Generator Intra-HQReenact (Clean 256x256, 0-Leakage):**
         Not evaluated in the original paper (strictly harder than Exp 2, strictly easier
         than external cross-dataset / zero-shot).
       - **Tier 3 — Degraded Unseen Generators (`JPEG q40` / `Blur σ=2`):**
         Shortcut-disrupted domain shift inside HQReenact.
       - **Tier 4 — External Cross-Dataset INTO HQReenact & Zero-Shot SOTA:**
         Paper Exp 5 (`DF40 -> HQ`), Exp 7 (`DFF -> HQ`), Exp 10 (`DF40+DFF -> HQ`),
         `Effort (ICML 2025)` (`4.15–7.07%`, mean `5.03%`) & `DeiTFake (2026)` (`40.85%`).
       - **Tier 5 — External Cross-Dataset OUT OF HQReenact:**
         Paper Exp 8 (`HQ -> DFF`: `33.53–48.64%`), Exp 9 (`HQ -> DF40`: `29.08–38.78%`),
         Exp 11 (`DF40+HQ -> DFF`), Exp 12 (`DFF+HQ -> DF40`).
     - **Honest Per-Generator Table (Section 2.2):** Reports `Coverage` (`6/6`, `5/6`, `1/6`)
       and `4-Warp Pooled` (`latent_to_warping`), never reporting a 1-generator score as a
       6-generator mean. Automatically uses ``ensemble_per_generator_results.csv`` when present.
  3. **Protocol-Isolated GenD Sec. 4.6 Degradation Robustness (``final_degradation_comparison.csv``):**
     Separates `cross_family` (protocol-matched across Steps 2, 3, 4) from `nested_loao`
     (Step 2 only) — preventing protocol mixing and NaN gaps in ``fig02``.
  4. **Calibrated Multi-Layer Patch-CAM Evolution (`L6 -> L12 -> L18 -> L24`):**
     Reports both raw `58%`-box `CAM_bord_%` (noting its exact `66.32%` uniform baseline),
     face-aligned `CAM_bord_face_%` (when available), and **Area-Normalized Facial Focus Ratio
     (`C/B`, `1.00x = uniform`, `>1.0x = face focus`)** directly comparable to Phase 1/2 (`0.40x`).
  5. **Defense-Ready Report & 4 Clean Publication Figures:**
     - ``final_master_scoreboard.md``
     - ``fig01_cross_generator_comparison.png`` (5-tier regime-separated comparison)
     - ``fig02_degradation_robustness_curves.png`` (strictly protocol-matched `cross_family`)
     - ``fig03_patch_cam_layer_evolution_border_energy.png`` (Border % vs Uniform + Focus Ratio `C/B`)
     - ``fig04_per_generator_eer_vs_hqreenact_paper.png`` (6/6 generators + Cross-Family panel)

================================================================================
WHERE TO RUN (LOCAL CPU vs. GOOGLE COLAB PRO)
================================================================================
- **LOCAL LINUX CPU:** Runs in ~1 second directly on synced CSVs (zero PyTorch required).
- **GOOGLE COLAB PRO:** Automatically executed as Step 5.4 at the end of
  ``colab/04_step04_05_ensemble_patchcam_and_scoreboard_v2.ipynb``.

================================================================================
HOW TO EXECUTE IN YOUR UBUNTU TERMINAL (SIMPLE COMMANDS)
================================================================================
Run ``source .venv/bin/activate`` once in your terminal, then:

1. Rebuild the full final scoreboard & HQReenact paper benchmark locally on Ubuntu CPU:
     python3 src/deepfake_gen/step04_05_final_evaluation/s04_build_final_cross_generator_scoreboard.py --config configs/eval_cross_generator.yaml --output-dir runs/step04_05_final_evaluation/scoreboard

2. Build CSV & Markdown tables only without matplotlib figures:
     python3 src/deepfake_gen/step04_05_final_evaluation/s04_build_final_cross_generator_scoreboard.py --config configs/eval_cross_generator.yaml --output-dir runs/step04_05_final_evaluation/scoreboard --no-plots

================================================================================
CLI OPTIONS
================================================================================
  --config PATH              Step 4-5 YAML config (default: configs/eval_cross_generator.yaml)
  --step02-results-dir PATH  Step 2 Ojha results root (default from YAML)
  --step03-results-dir PATH  Step 3 GenD runs/results root (default from YAML)
  --ensemble-dir PATH        Step 4.1 ensemble output directory (default from YAML)
  --patch-cam-dir PATH       Step 4.2 Patch-CAM output directory (default from YAML)
  --paired-ffhq-dir PATH     Step 4.3 optional FFHQ paired directory (default from YAML)
  --output-dir PATH          Scoreboard destination folder
  --no-plots                 Disable optional matplotlib PNG figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from deepfake_gen.step04_05_final_evaluation.s02_patch_cam_border_diagnostics import (
    PHASE1_DIAGNOSTIC_WORST_FOCUS_RATIO,
    uniform_border_baseline_pct,
)
from deepfake_gen.utils.io import load_yaml_config, resolve_repo_root

CANONICAL_GENERATORS: tuple[str, ...] = (
    "DaGAN",
    "HyperReenact",
    "LIA",
    "MCNet",
    "MRFA",
    "TPSMM",
)

TIER_LABELS: dict[int, str] = {
    1: "Tier 1 — Intra-Dataset (Seen Generators)",
    2: "Tier 2 — Unseen Generator Intra-HQ (Clean, 0-Leak)",
    3: "Tier 3 — Degraded Unseen Gen (JPEG q40 / Blur σ=2)",
    4: "Tier 4 — External Cross-Dataset INTO HQ & Zero-Shot",
    5: "Tier 5 — External Cross-Dataset OUT OF HQ (Paper)",
}

# Exact fallback BIOSIG 2026 numbers (mirrors configs/eval_cross_generator.yaml verbatim).
DEFAULT_BIOSIG2026_PAPER_REF: dict[str, Any] = {
    "citation": "HQReenact: A High-Resolution Face-Reenactment Dataset for Improved Manipulation Detection (BIOSIG 2026, Facereenactment_Dataset.pdf)",
    "metric": "D_EER_pct",
    "dataset_protocol_note": (
        "The original BIOSIG 2026 paper evaluates on GPEN1024-upscaled 1024x1024 HQReenact images "
        "(69,627 total, with 361 failed HyperReenact renders removed) across four distinct regimes: "
        "(1) Intra-dataset Exp 2 (all 6 generators seen: 0.19% OpenCLIP SVC, 0.03% DINOv2 SVC); "
        "(2) Cross-dataset external INTO HQReenact (Exp 5 DF40->HQ, Exp 7 DFF->HQ, Exp 10 DF40+DFF->HQ); "
        "(3) Cross-dataset external OUT OF HQReenact (Exp 8 HQ->DFF: 33.53-48.64%, Exp 9 HQ->DF40: 29.08-38.78%, plus Exp 11-12); "
        "(4) Zero-shot pre-trained SOTA detectors with zero HQReenact training (Effort ICML 2025 Fig. 4: 4.15-7.07%, mean 5.03%; "
        "DeiTFake 2026 Fig. 5: 38.24-47.13%, mean 40.85%). "
        "By contrast, our study operates on raw non-upscaled 256x256 PNGs (not_upscaled/, 12,000-image zero-leakage dev split, "
        "retaining 6.67% collapsed HyperReenact noise renders in test and a strong raw-blur shortcut lap_var AUC=0.981) "
        "and evaluates unseen-generator generalization INSIDE HQReenact (1->5, Nested LOAO, Cross-Family) plus GenD Sec. 4.6 "
        "degradation stress tests. Intra-HQReenact unseen-generator scores are strictly harder than Paper Exp 2, yet strictly "
        "easier than zero-shot Effort or external cross-dataset Exp 5/7/8/9/10 and are therefore grouped into 5 explicit difficulty tiers."
    ),
    "intra_dataset_exp2": {
        "openclip_rf_100t": 1.63,
        "openclip_rf_500t": 1.42,
        "openclip_rf_1000t": 1.39,
        "openclip_svc": 0.19,
        "dinov2_rf_100t": 0.80,
        "dinov2_rf_500t": 0.76,
        "dinov2_rf_1000t": 0.77,
        "dinov2_svc": 0.03,
    },
    "cross_dataset_to_hqreenact": {
        "df40_to_hqreenact": {
            "openclip_rf_100t": 12.17,
            "openclip_rf_500t": 11.29,
            "openclip_rf_1000t": 11.31,
            "openclip_svc": 4.60,
            "dinov2_rf_100t": 26.26,
            "dinov2_rf_500t": 25.54,
            "dinov2_rf_1000t": 25.48,
            "dinov2_svc": 22.73,
        },
        "dff_to_hqreenact": {
            "openclip_rf_100t": 14.35,
            "openclip_rf_500t": 12.99,
            "openclip_rf_1000t": 12.78,
            "openclip_svc": 14.09,
            "dinov2_rf_100t": 36.62,
            "dinov2_rf_500t": 35.36,
            "dinov2_rf_1000t": 35.09,
            "dinov2_svc": 45.17,
        },
        "df40_dff_to_hqreenact": {
            "openclip_rf_100t": 11.86,
            "openclip_rf_500t": 10.59,
            "openclip_rf_1000t": 10.47,
            "openclip_svc": 6.53,
            "dinov2_rf_100t": 31.42,
            "dinov2_rf_500t": 28.64,
            "dinov2_rf_1000t": 28.24,
            "dinov2_svc": 29.73,
        },
    },
    "cross_dataset_from_hqreenact": {
        "hqreenact_to_dff_exp8": {
            "openclip_rf_100t": 34.07,
            "openclip_rf_500t": 33.53,
            "openclip_rf_1000t": 33.63,
            "openclip_svc": 40.20,
            "dinov2_rf_100t": 48.97,
            "dinov2_rf_500t": 48.73,
            "dinov2_rf_1000t": 48.64,
            "dinov2_svc": 48.19,
        },
        "hqreenact_to_df40_exp9": {
            "openclip_rf_100t": 30.39,
            "openclip_rf_500t": 29.31,
            "openclip_rf_1000t": 29.14,
            "openclip_svc": 29.08,
            "dinov2_rf_100t": 38.92,
            "dinov2_rf_500t": 38.41,
            "dinov2_rf_1000t": 38.28,
            "dinov2_svc": 38.78,
        },
        "df40_hqreenact_to_dff_exp11": {
            "openclip_rf_1000t": 31.91,
            "openclip_svc": 28.89,
            "dinov2_rf_1000t": 45.10,
            "dinov2_svc": 41.10,
        },
        "dff_hqreenact_to_df40_exp12": {
            "openclip_rf_1000t": 31.54,
            "openclip_svc": 28.37,
            "dinov2_rf_1000t": 40.78,
            "dinov2_svc": 30.49,
        },
    },
    "sota_per_generator_eer_pct": {
        "effort_icml2025": {
            "DaGAN": 4.19,
            "HyperReenact": 4.24,
            "LIA": 7.07,
            "MCNet": 4.15,
            "MRFA": 5.22,
            "TPSMM": 5.33,
            "mean": 5.03,
        },
        "deitfake_2026": {
            "DaGAN": 38.24,
            "HyperReenact": 47.13,
            "LIA": 42.47,
            "MCNet": 38.80,
            "MRFA": 38.36,
            "TPSMM": 40.09,
            "mean": 40.85,
        },
    },
}


# ==============================================================================
# 1. Safe CSV/JSON Discovery & Aggregation Helpers
# ==============================================================================


def _read_concat_csvs(root: str | Path | None, filename: str) -> pd.DataFrame:
    if root is None:
        return pd.DataFrame()
    base = Path(root)
    if not base.is_dir():
        return pd.DataFrame()
    parts: list[pd.DataFrame] = []
    for p in sorted(base.rglob(filename)):
        try:
            df = pd.read_csv(p)
            if not df.empty:
                df = df.copy()
                df["_source_csv"] = p.as_posix()
                parts.append(df)
        except (OSError, pd.errors.EmptyDataError):
            continue
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def _read_json_map_by_filename(root: str | Path | None, filename: str) -> list[dict[str, Any]]:
    if root is None:
        return []
    base = Path(root)
    if not base.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(base.rglob(filename)):
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                payload["_source_json"] = p.as_posix()
                out.append(payload)
        except Exception:
            continue
    return out


def _safe_mean(df: pd.DataFrame, col: str) -> float:
    if df.empty or col not in df.columns or df[col].dropna().empty:
        return float("nan")
    return float(df[col].astype(float).mean())


def _safe_std(df: pd.DataFrame, col: str) -> float:
    if df.empty or col not in df.columns or df[col].dropna().empty:
        return float("nan")
    return float(df[col].astype(float).std(ddof=0))


def _safe_sum_int(df: pd.DataFrame, col: str) -> int | None:
    if df.empty or col not in df.columns or df[col].dropna().empty:
        return None
    return int(round(float(df[col].astype(float).sum())))


def _filter_unseen(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "is_unseen" not in df.columns:
        return df
    mask = df["is_unseen"].astype(str).str.lower().isin({"true", "1"})
    return df[mask] if mask.any() else df


def _filter_in_domain(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "is_unseen" not in df.columns:
        return pd.DataFrame()
    mask = df["is_unseen"].astype(str).str.lower().isin({"false", "0"})
    return df[mask]


def _fmt(val: Any, digits: int = 2) -> str:
    try:
        f = float(val)
        if not np.isfinite(f):
            return "-"
        return f"{f:.{digits}f}"
    except (TypeError, ValueError):
        return "-"


def _focus_ratio_from_border_pct(bord_pct: float, uniform_bord_pct: float) -> float:
    """Convert raw border % and uniform area border % into area-normalized Focus Ratio C/B."""
    if not (np.isfinite(bord_pct) and np.isfinite(uniform_bord_pct)):
        return float("nan")
    b = float(np.clip(bord_pct, 0.0, 100.0)) / 100.0
    u = float(np.clip(uniform_bord_pct, 1e-4, 99.9999)) / 100.0
    c_density = (1.0 - b) / max(1.0 - u, 1e-9)
    b_density = b / max(u, 1e-9)
    if b_density <= 1e-12:
        return float("inf") if c_density > 0.0 else 1.0
    return float(c_density / b_density)


def _select_best_knn_classifier(df: pd.DataFrame) -> str | None:
    if df.empty or "classifier" not in df.columns:
        return None
    knns = [c for c in dict.fromkeys(df["classifier"].astype(str).tolist()) if c.startswith("cosine_knn")]
    if not knns:
        return None
    return max(knns, key=lambda c: _safe_mean(df[df["classifier"].astype(str) == c], "AUROC"))


def _dedup_latest(df: pd.DataFrame, subset_cols: list[str]) -> pd.DataFrame:
    if df.empty:
        return df
    present = [c for c in subset_cols if c in df.columns]
    if not present:
        return df
    return df.drop_duplicates(subset=present, keep="last").reset_index(drop=True)


# ==============================================================================
# 2. Load All Project Results (Step 2 + Step 3 + Step 4 Ensemble + Patch-CAM)
# ==============================================================================


def load_all_project_results(
    step02_results_dir: str | Path | None = None,
    step03_results_dir: str | Path | None = None,
    ensemble_dir: str | Path | None = None,
    patch_cam_dir: str | Path | None = None,
    paired_ffhq_dir: str | Path | None = None,
    step06_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Discover and load all available CSV/JSON artifacts from Steps 2, 3, 4, and optional Step 6."""
    s2_cross = _dedup_latest(
        _read_concat_csvs(step02_results_dir, "ojha_cross_family_results.csv"),
        ["backbone", "protocol", "fold_name", "classifier"],
    )
    s2_loao = _dedup_latest(
        _read_concat_csvs(step02_results_dir, "ojha_nested_loao_results.csv"),
        ["backbone", "protocol", "fold_name", "classifier"],
    )
    s2_1to5 = _dedup_latest(
        _read_concat_csvs(step02_results_dir, "ojha_one_to_five_6x6_matrix.csv"),
        ["backbone", "protocol", "classifier", "train_attack", "test_attack"],
    )
    s2_deg = _dedup_latest(
        _read_concat_csvs(step02_results_dir, "ojha_degradation_robustness.csv"),
        ["backbone", "protocol", "fold_name", "classifier", "degradation"],
    )

    s3_test = _dedup_latest(
        _read_concat_csvs(step03_results_dir, "gend_test_results.csv"),
        ["backbone", "ablation", "protocol", "fold_name", "test_attack", "degradation"],
    )
    s3_deg = _dedup_latest(
        _read_concat_csvs(step03_results_dir, "gend_degradation_robustness.csv"),
        ["backbone", "ablation", "protocol", "fold_name", "degradation"],
    )
    s3_train_summaries: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for pay in _read_json_map_by_filename(step03_results_dir, "train_summary.json"):
        key = (
            str(pay.get("backbone", "")),
            str(pay.get("ablation", "full_gend")),
            str(pay.get("protocol", "")),
            str(pay.get("fold_name", "")),
        )
        s3_train_summaries[key] = pay

    ens_test = _dedup_latest(
        _read_concat_csvs(ensemble_dir, "ensemble_test_results.csv"),
        ["model_name", "backbone", "ablation", "protocol", "fold_name", "test_attack", "degradation"],
    )
    ens_per_gen = _dedup_latest(
        _read_concat_csvs(ensemble_dir, "ensemble_per_generator_results.csv"),
        ["model_name", "backbone", "ablation", "protocol", "fold_name", "test_attack", "degradation"],
    )
    ens_deg = _dedup_latest(
        _read_concat_csvs(ensemble_dir, "ensemble_degradation_robustness.csv"),
        ["model_name", "backbone", "ablation", "protocol", "fold_name", "degradation"],
    )
    ens_summary: dict[str, Any] = {}
    if ensemble_dir is not None:
        es_p = Path(ensemble_dir) / "ensemble_summary.json"
        if es_p.is_file():
            try:
                ens_summary = json.loads(es_p.read_text(encoding="utf-8"))
            except Exception:
                ens_summary = {}

    cam_evo = _read_concat_csvs(patch_cam_dir, "patch_cam_layer_evolution.csv")
    cam_sum = _read_concat_csvs(patch_cam_dir, "patch_cam_summary.csv")
    paired_comp = _read_concat_csvs(paired_ffhq_dir, "paired_vs_unpaired_comparison.csv")
    s6_ext = _read_concat_csvs(step06_dir, "external_eval_summary.csv")
    s6_bio_indom = _read_concat_csvs(step06_dir, "biosig_classifiers_in_domain_results.csv")

    paired_status: dict[str, Any] = {}
    if paired_ffhq_dir is not None:
        st_p = Path(paired_ffhq_dir) / "paired_ffhq_status.json"
        if st_p.is_file():
            try:
                paired_status = json.loads(st_p.read_text(encoding="utf-8"))
            except Exception:
                paired_status = {}

    return {
        "step02_cross_family": s2_cross,
        "step02_nested_loao": s2_loao,
        "step02_one_to_five": s2_1to5,
        "step02_degradation": s2_deg,
        "step03_test": s3_test,
        "step03_degradation": s3_deg,
        "step03_train_summaries": s3_train_summaries,
        "ensemble_test": ens_test,
        "ensemble_per_generator": ens_per_gen,
        "ensemble_degradation": ens_deg,
        "ensemble_summary": ens_summary,
        "patch_cam_evolution": cam_evo,
        "patch_cam_summary": cam_sum,
        "paired_comparison": paired_comp,
        "paired_status": paired_status,
        "step06_external": s6_ext,
        "step06_biosig_in_domain": s6_bio_indom,
    }


# ==============================================================================
# 3. Table Builders (Master Scoreboard, Tiered BIOSIG 2026 Comparison, Degradations)
# ==============================================================================


def _describe_step03_context(
    train_summaries: dict[tuple[str, str, str, str], dict[str, Any]],
    backbone: str,
    ablation: str,
    protocol: str,
    fold_name: str | None = None,
) -> tuple[str, str]:
    """Return ``(preprocessing_note, training_note)`` from Step 3 ``train_summary.json`` if present."""
    if fold_name is not None:
        pay = train_summaries.get((backbone, ablation, protocol, fold_name))
        if pay is None:
            return "face_crop 1.3x + aug", ""
        fc = bool(pay.get("face_crop", True))
        margin = float(pay.get("crop_margin", 1.3))
        pre = f"face_crop {margin:.1f}x + aug" if fc else "raw 256 + aug"
        ls_init = pay.get("logit_scale_init")
        ls_val = pay.get("logit_scale")
        ls_txt = f"scale={float(ls_val):.1f}" if ls_val is not None else (f"scale_init={float(ls_init):.0f}" if ls_init else "scale=1.0 fixed")
        n_tr = pay.get("n_train")
        steps = pay.get("global_step")
        bits = [ls_txt]
        if n_tr is not None:
            bits.append(f"n_tr={int(n_tr)}")
        if steps is not None:
            bits.append(f"steps={int(steps)}")
        return pre, ", ".join(bits)

    matched = [
        v for (bb, abl, pr, _), v in train_summaries.items()
        if bb == backbone and abl == ablation and pr == protocol
    ]
    if not matched:
        return "face_crop 1.3x + aug", ""
    all_fc = all(bool(m.get("face_crop", True)) for m in matched)
    pre = "face_crop 1.3x + aug" if all_fc else "mixed preproc"
    scales = sorted({f"{float(m.get('logit_scale_init', 1.0)):.0f}" for m in matched})
    note = f"logit_scale_init={'/'.join(scales)}" if len(scales) > 1 else f"logit_scale_init={scales[0]}"
    return pre, note


def build_master_scoreboard_df(
    data: dict[str, Any],
    paper_ref: dict[str, Any],
) -> pd.DataFrame:
    """Build unified Step 2 -> Step 3 -> Step 4 master scoreboard with transparent context."""
    effort_mean = float(
        paper_ref.get("sota_per_generator_eer_pct", {})
        .get("effort_icml2025", {})
        .get("mean", 5.03)
    )
    train_summaries = data.get("step03_train_summaries", {})
    rows: list[dict[str, Any]] = []

    def _append_summary(
        stage: str,
        method: str,
        backbone: str,
        protocol: str,
        fold_scope: str,
        df_slice: pd.DataFrame,
        preprocessing: str = "",
        notes: str = "",
    ) -> None:
        if df_slice.empty:
            return
        eer_m = _safe_mean(df_slice, "D_EER_pct")
        n_tot = _safe_sum_int(df_slice, "n_test")
        rows.append(
            {
                "stage": stage,
                "method": method,
                "backbone": backbone,
                "protocol": protocol,
                "fold_scope": fold_scope,
                "preprocessing": preprocessing,
                "n_eval_rows": int(len(df_slice)),
                "n_test_total": n_tot if n_tot is not None else float("nan"),
                "AUROC_mean": _safe_mean(df_slice, "AUROC"),
                "AUROC_std": _safe_std(df_slice, "AUROC"),
                "AP_mean": _safe_mean(df_slice, "AP"),
                "D_EER_pct_mean": eer_m,
                "Err_pct_mean": _safe_mean(df_slice, "Err_pct"),
                "FPR_pct_mean": _safe_mean(df_slice, "FPR_pct"),
                "FNR_pct_mean": _safe_mean(df_slice, "FNR_pct"),
                "val_D_EER_pct_mean": _safe_mean(df_slice, "val_D_EER_pct"),
                "delta_D_EER_vs_effort_pct": (eer_m - effort_mean) if np.isfinite(eer_m) else float("nan"),
                "notes": notes,
            }
        )

    # 1) Step 2 Ojha Baselines (Linear Probe & Best Cosine k-NN)
    for proto_key, df_key in [
        ("cross_family", "step02_cross_family"),
        ("nested_loao", "step02_nested_loao"),
        ("one_to_five", "step02_one_to_five"),
    ]:
        df_p = _filter_unseen(data[df_key])
        if df_p.empty:
            continue
        for bb, grp in df_p.groupby("backbone", sort=True):
            lp_df = grp[grp["classifier"].astype(str) == "linear_probe"]
            _append_summary(
                "Step 2 Ojha",
                "Setup 1: Ojha LP",
                str(bb),
                proto_key,
                "all_unseen_folds",
                lp_df,
                preprocessing="raw 256 (no aug)",
                notes="frozen feat + L2 LR",
            )
            if proto_key == "cross_family" and "fold_name" in lp_df.columns:
                for fld, f_grp in lp_df.groupby("fold_name", sort=True):
                    _append_summary(
                        "Step 2 Ojha (Fold)",
                        "Setup 1: Ojha LP",
                        str(bb),
                        proto_key,
                        str(fld),
                        f_grp,
                        preprocessing="raw 256 (no aug)",
                    )
            best_knn = _select_best_knn_classifier(grp)
            if best_knn:
                knn_df = grp[grp["classifier"].astype(str) == best_knn]
                _append_summary(
                    "Step 2 Ojha",
                    f"Setup 2: Ojha ({best_knn})",
                    str(bb),
                    proto_key,
                    "all_unseen_folds",
                    knn_df,
                    preprocessing="raw 256 (no aug)",
                    notes="frozen feat + cosine k-NN",
                )

    # 2) Step 3 GenD Models (overall per protocol + individual cross_family folds)
    s3_unseen = _filter_unseen(data["step03_test"])
    if not s3_unseen.empty:
        for (proto, bb, abl), grp in s3_unseen.groupby(["protocol", "backbone", "ablation"], sort=True):
            setup_lbl = str(grp["setup"].iloc[0]) if "setup" in grp.columns else f"Step 3 GenD ({abl})"
            pre_all, note_all = _describe_step03_context(train_summaries, str(bb), str(abl), str(proto), None)
            _append_summary(
                "Step 3 GenD",
                setup_lbl,
                str(bb),
                str(proto),
                "all_unseen_folds",
                grp,
                preprocessing=pre_all,
                notes=note_all,
            )
            if str(proto) == "cross_family":
                for fld, f_grp in grp.groupby("fold_name", sort=True):
                    pre_f, note_f = _describe_step03_context(train_summaries, str(bb), str(abl), str(proto), str(fld))
                    _append_summary(
                        "Step 3 GenD (Fold)",
                        setup_lbl,
                        str(bb),
                        str(proto),
                        str(fld),
                        f_grp,
                        preprocessing=pre_f,
                        notes=note_f,
                    )

    # 3) Step 4 GenD Probability Ensembles (50/50 & Val-Tuned)
    ens_unseen = _filter_unseen(data["ensemble_test"])
    if not ens_unseen.empty:
        ens_only = ens_unseen[ens_unseen["model_name"].astype(str).str.startswith("gend_ensemble")]
        for (proto, bb, mname), grp in ens_only.groupby(["protocol", "backbone", "model_name"], sort=True):
            setup_lbl = str(grp["setup"].iloc[0]) if "setup" in grp.columns else str(mname)
            w_desc = ""
            if "weight_a" in grp.columns and "weight_b" in grp.columns:
                w_pairs = sorted({f"{float(r.weight_a):.2f}/{float(r.weight_b):.2f}" for r in grp.itertuples(index=False)})
                w_desc = "w=" + ",".join(w_pairs)
            _append_summary(
                "Step 4 Ensemble",
                setup_lbl,
                str(bb),
                str(proto),
                "all_unseen_folds",
                grp,
                preprocessing="face_crop 1.3x + aug",
                notes=w_desc,
            )
            if str(proto) == "cross_family":
                for fld, f_grp in grp.groupby("fold_name", sort=True):
                    w_f = ""
                    if "weight_a" in f_grp.columns and "weight_b" in f_grp.columns:
                        w_f = f"w={float(f_grp['weight_a'].iloc[0]):.2f}/{float(f_grp['weight_b'].iloc[0]):.2f}"
                    _append_summary(
                        "Step 4 Ensemble (Fold)",
                        setup_lbl,
                        str(bb),
                        str(proto),
                        str(fld),
                        f_grp,
                        preprocessing="face_crop 1.3x + aug",
                        notes=w_f,
                    )

    cols = [
        "stage",
        "method",
        "backbone",
        "protocol",
        "fold_scope",
        "preprocessing",
        "n_eval_rows",
        "n_test_total",
        "AUROC_mean",
        "AUROC_std",
        "AP_mean",
        "D_EER_pct_mean",
        "Err_pct_mean",
        "FPR_pct_mean",
        "FNR_pct_mean",
        "val_D_EER_pct_mean",
        "delta_D_EER_vs_effort_pct",
        "notes",
    ]
    return pd.DataFrame(rows, columns=cols)


def build_hqreenact_paper_comparison_df(
    data: dict[str, Any],
    paper_ref: dict[str, Any],
) -> pd.DataFrame:
    """Build 5-tier regime-matched D-EER (%) comparison against verbatim BIOSIG 2026 paper tables."""
    rows: list[dict[str, Any]] = []
    effort_dict = paper_ref.get("sota_per_generator_eer_pct", {}).get("effort_icml2025", {})
    deit_dict = paper_ref.get("sota_per_generator_eer_pct", {}).get("deitfake_2026", {})
    effort_mean = float(effort_dict.get("mean", 5.03))

    def _add_overall(
        tier_rank: int,
        source: str,
        method: str,
        backbone: str,
        eval_regime: str,
        resolution_protocol: str,
        eer_pct: float,
        auroc: float = float("nan"),
        fnr_pct: float = float("nan"),
        err_pct: float = float("nan"),
    ) -> None:
        rows.append(
            {
                "comparison_scope": "overall",
                "tier_rank": int(tier_rank),
                "difficulty_tier": TIER_LABELS[int(tier_rank)],
                "generator": "ALL_MEAN",
                "source": source,
                "method": method,
                "backbone": backbone,
                "eval_regime": eval_regime,
                "resolution_protocol": resolution_protocol,
                "D_EER_pct": float(eer_pct),
                "Err_pct": float(err_pct),
                "AUROC": float(auroc),
                "FNR_pct": float(fnr_pct),
                "delta_D_EER_vs_effort_pct": float(eer_pct) - effort_mean if np.isfinite(eer_pct) else float("nan"),
            }
        )

    # ------------------------------------------------------------------
    # TIER 1: Intra-Dataset (Seen Generators) — Paper Exp 2 vs Step 2 In-Domain Diagonal
    # ------------------------------------------------------------------
    intra = paper_ref.get("intra_dataset_exp2", {})
    if intra:
        _add_overall(1, "BIOSIG 2026 Paper (Tab. 2 Exp 2)", "OpenCLIP + RF (1000T)", "OpenCLIP", "Intra-dataset (all 6 seen)", "GPEN1024-upscaled", intra.get("openclip_rf_1000t", 1.39))
        _add_overall(1, "BIOSIG 2026 Paper (Tab. 2 Exp 2)", "OpenCLIP + SVC", "OpenCLIP", "Intra-dataset (all 6 seen)", "GPEN1024-upscaled", intra.get("openclip_svc", 0.19))
        _add_overall(1, "BIOSIG 2026 Paper (Tab. 3 Exp 2)", "DINOv2 + RF (1000T)", "DINOv2", "Intra-dataset (all 6 seen)", "GPEN1024-upscaled", intra.get("dinov2_rf_1000t", 0.77))
        _add_overall(1, "BIOSIG 2026 Paper (Tab. 3 Exp 2)", "DINOv2 + SVC", "DINOv2", "Intra-dataset (all 6 seen)", "GPEN1024-upscaled", intra.get("dinov2_svc", 0.03))

    # Closest project match to Exp 2: Step 2 1->5 In-Domain Diagonal (is_unseen == False, train == test)
    s2_in_dom = _filter_in_domain(data["step02_one_to_five"])
    if not s2_in_dom.empty:
        for bb, grp in s2_in_dom.groupby("backbone", sort=True):
            lp = grp[grp["classifier"].astype(str) == "linear_probe"]
            if not lp.empty:
                _add_overall(
                    1,
                    "Ours (Step 2 In-Domain Diag)",
                    "Ojha Linear Probe (train==test, 6 gens)",
                    str(bb),
                    "Intra-dataset seen-gen (closest to Exp 2)",
                    "not_upscaled 256x256 (0-leak)",
                    _safe_mean(lp, "D_EER_pct"),
                    _safe_mean(lp, "AUROC"),
                    _safe_mean(lp, "FNR_pct"),
                    _safe_mean(lp, "Err_pct"),
                )
            bk = _select_best_knn_classifier(grp)
            if bk:
                knn = grp[grp["classifier"].astype(str) == bk]
                _add_overall(
                    1,
                    "Ours (Step 2 In-Domain Diag)",
                    f"Ojha {bk} (train==test, 6 gens)",
                    str(bb),
                    "Intra-dataset seen-gen (closest to Exp 2)",
                    "not_upscaled 256x256 (0-leak)",
                    _safe_mean(knn, "D_EER_pct"),
                    _safe_mean(knn, "AUROC"),
                    _safe_mean(knn, "FNR_pct"),
                    _safe_mean(knn, "Err_pct"),
                )

    # Optional Step 6 BIOSIG-exact RBF-SVC & RF-1000T in-domain rows
    s6_bio_in = data.get("step06_biosig_in_domain", pd.DataFrame())
    if not s6_bio_in.empty and {"setup", "backbone"}.issubset(s6_bio_in.columns):
        for (setup, bb), grp in s6_bio_in.groupby(["setup", "backbone"], sort=True):
            _add_overall(
                1,
                "Ours (Step 6 BIOSIG Exact)",
                f"{setup} (train==test, 6 gens)",
                str(bb),
                "Intra-dataset seen-gen (exact BIOSIG clf)",
                "not_upscaled 256x256 (0-leak)",
                _safe_mean(grp, "D_EER_pct"),
                _safe_mean(grp, "AUROC"),
                _safe_mean(grp, "FNR_pct"),
                _safe_mean(grp, "Err_pct"),
            )

    # ------------------------------------------------------------------
    # TIER 2: Unseen Generator Intra-HQReenact (Clean 256x256, 0-Leakage)
    # ------------------------------------------------------------------
    for proto_label, df_key in [
        ("Nested LOAO (Unseen 4->1->1)", "step02_nested_loao"),
        ("One-to-Five (Unseen 1->5)", "step02_one_to_five"),
        ("Cross-Family (Warp <-> Latent)", "step02_cross_family"),
    ]:
        df_s2 = _filter_unseen(data[df_key])
        if df_s2.empty:
            continue
        for bb, grp in df_s2.groupby("backbone", sort=True):
            lp = grp[grp["classifier"].astype(str) == "linear_probe"]
            if not lp.empty:
                _add_overall(
                    2,
                    "Ours (Step 2 Ojha)",
                    "Ojha Linear Probe",
                    str(bb),
                    proto_label,
                    "not_upscaled 256x256 (raw, 0-leak)",
                    _safe_mean(lp, "D_EER_pct"),
                    _safe_mean(lp, "AUROC"),
                    _safe_mean(lp, "FNR_pct"),
                    _safe_mean(lp, "Err_pct"),
                )
            bk = _select_best_knn_classifier(grp)
            if bk:
                knn = grp[grp["classifier"].astype(str) == bk]
                _add_overall(
                    2,
                    "Ours (Step 2 Ojha)",
                    f"Ojha {bk}",
                    str(bb),
                    proto_label,
                    "not_upscaled 256x256 (raw, 0-leak)",
                    _safe_mean(knn, "D_EER_pct"),
                    _safe_mean(knn, "AUROC"),
                    _safe_mean(knn, "FNR_pct"),
                    _safe_mean(knn, "Err_pct"),
                )

    s3_unseen = _filter_unseen(data["step03_test"])
    if not s3_unseen.empty:
        for (proto, bb, abl), grp in s3_unseen.groupby(["protocol", "backbone", "ablation"], sort=True):
            setup = str(grp["setup"].iloc[0]) if "setup" in grp.columns else f"GenD ({abl})"
            _add_overall(
                2,
                "Ours (Step 3 GenD)",
                setup,
                str(bb),
                f"{proto} (Unseen Mean)",
                "not_upscaled 256x256 (face_crop 1.3x + aug)",
                _safe_mean(grp, "D_EER_pct"),
                _safe_mean(grp, "AUROC"),
                _safe_mean(grp, "FNR_pct"),
                _safe_mean(grp, "Err_pct"),
            )

    ens_unseen = _filter_unseen(data["ensemble_test"])
    if not ens_unseen.empty:
        ens_only = ens_unseen[ens_unseen["model_name"].astype(str).str.startswith("gend_ensemble")]
        for (proto, bb, mname), grp in ens_only.groupby(["protocol", "backbone", "model_name"], sort=True):
            setup = str(grp["setup"].iloc[0]) if "setup" in grp.columns else str(mname)
            _add_overall(
                2,
                "Ours (Step 4 Ensemble)",
                setup,
                str(bb),
                f"{proto} (Unseen Mean)",
                "not_upscaled 256x256 (face_crop 1.3x + aug)",
                _safe_mean(grp, "D_EER_pct"),
                _safe_mean(grp, "AUROC"),
                _safe_mean(grp, "FNR_pct"),
                _safe_mean(grp, "Err_pct"),
            )

    # ------------------------------------------------------------------
    # TIER 3: Degraded Unseen Generators (JPEG q40 & Blur σ=2 on cross_family)
    # ------------------------------------------------------------------
    for stress_deg, stress_lbl in (("jpeg_q40", "JPEG q40"), ("blur_sigma_2", "Blur σ=2")):
        s2_d = data["step02_degradation"]
        if not s2_d.empty and {"protocol", "classifier", "degradation"}.issubset(s2_d.columns):
            sub_s2 = s2_d[
                (s2_d["protocol"].astype(str) == "cross_family")
                & (s2_d["classifier"].astype(str) == "linear_probe")
                & (s2_d["degradation"].astype(str) == stress_deg)
            ]
            for bb, grp in sub_s2.groupby("backbone", sort=True):
                _add_overall(
                    3,
                    f"Ours (Step 2 @ {stress_lbl})",
                    f"Ojha LP ({stress_lbl})",
                    str(bb),
                    f"cross_family + {stress_lbl} (frozen thr)",
                    "not_upscaled 256x256 (raw, 0-leak)",
                    _safe_mean(grp, "D_EER_pct"),
                    _safe_mean(grp, "AUROC"),
                    _safe_mean(grp, "FNR_pct"),
                    _safe_mean(grp, "Err_pct"),
                )

        s3_d = data["step03_degradation"]
        if not s3_d.empty and {"protocol", "degradation"}.issubset(s3_d.columns):
            sub_s3 = s3_d[
                (s3_d["protocol"].astype(str) == "cross_family")
                & (s3_d["degradation"].astype(str) == stress_deg)
            ]
            for (bb, abl), grp in sub_s3.groupby(["backbone", "ablation"], sort=True):
                setup = str(grp["setup"].iloc[0]) if "setup" in grp.columns else f"GenD ({abl})"
                _add_overall(
                    3,
                    f"Ours (Step 3 @ {stress_lbl})",
                    f"{setup} ({stress_lbl})",
                    str(bb),
                    f"cross_family + {stress_lbl} (frozen thr)",
                    "not_upscaled 256x256 (face_crop 1.3x + aug)",
                    _safe_mean(grp, "D_EER_pct"),
                    _safe_mean(grp, "AUROC"),
                    _safe_mean(grp, "FNR_pct"),
                    _safe_mean(grp, "Err_pct"),
                )

        ens_d = data["ensemble_degradation"]
        if not ens_d.empty and {"protocol", "model_name", "degradation"}.issubset(ens_d.columns):
            sub_e = ens_d[
                (ens_d["protocol"].astype(str) == "cross_family")
                & (ens_d["model_name"].astype(str) == "gend_ensemble_50_50")
                & (ens_d["degradation"].astype(str) == stress_deg)
            ]
            if not sub_e.empty:
                bb = str(sub_e["backbone"].iloc[0])
                _add_overall(
                    3,
                    f"Ours (Step 4 @ {stress_lbl})",
                    f"GenD Ensemble 50/50 ({stress_lbl})",
                    bb,
                    f"cross_family + {stress_lbl} (frozen thr)",
                    "not_upscaled 256x256 (face_crop 1.3x + aug)",
                    _safe_mean(sub_e, "D_EER_pct"),
                    _safe_mean(sub_e, "AUROC"),
                    _safe_mean(sub_e, "FNR_pct"),
                    _safe_mean(sub_e, "Err_pct"),
                )

    # ------------------------------------------------------------------
    # TIER 4: External Cross-Dataset INTO HQReenact & Zero-Shot SOTA (Paper)
    # ------------------------------------------------------------------
    cross_ds = paper_ref.get("cross_dataset_to_hqreenact", {})
    df40 = cross_ds.get("df40_to_hqreenact", {})
    dff = cross_ds.get("dff_to_hqreenact", {})
    both = cross_ds.get("df40_dff_to_hqreenact", {})
    if df40:
        _add_overall(4, "BIOSIG 2026 Paper (Tab. 2 Exp 5)", "DF40 -> HQReenact OpenCLIP + RF (1000T)", "OpenCLIP", "Cross-dataset external -> HQ", "GPEN1024-upscaled", df40.get("openclip_rf_1000t", 11.31))
        _add_overall(4, "BIOSIG 2026 Paper (Tab. 2 Exp 5)", "DF40 -> HQReenact OpenCLIP + SVC", "OpenCLIP", "Cross-dataset external -> HQ", "GPEN1024-upscaled", df40.get("openclip_svc", 4.60))
        _add_overall(4, "BIOSIG 2026 Paper (Tab. 3 Exp 5)", "DF40 -> HQReenact DINOv2 + RF (1000T)", "DINOv2", "Cross-dataset external -> HQ", "GPEN1024-upscaled", df40.get("dinov2_rf_1000t", 25.48))
        _add_overall(4, "BIOSIG 2026 Paper (Tab. 3 Exp 5)", "DF40 -> HQReenact DINOv2 + SVC", "DINOv2", "Cross-dataset external -> HQ", "GPEN1024-upscaled", df40.get("dinov2_svc", 22.73))
    if dff:
        _add_overall(4, "BIOSIG 2026 Paper (Tab. 2 Exp 7)", "DFF -> HQReenact OpenCLIP + RF (1000T)", "OpenCLIP", "Cross-dataset external -> HQ", "GPEN1024-upscaled", dff.get("openclip_rf_1000t", 12.78))
        _add_overall(4, "BIOSIG 2026 Paper (Tab. 2 Exp 7)", "DFF -> HQReenact OpenCLIP + SVC", "OpenCLIP", "Cross-dataset external -> HQ", "GPEN1024-upscaled", dff.get("openclip_svc", 14.09))
        _add_overall(4, "BIOSIG 2026 Paper (Tab. 3 Exp 7)", "DFF -> HQReenact DINOv2 + RF (1000T)", "DINOv2", "Cross-dataset external -> HQ", "GPEN1024-upscaled", dff.get("dinov2_rf_1000t", 35.09))
        _add_overall(4, "BIOSIG 2026 Paper (Tab. 3 Exp 7)", "DFF -> HQReenact DINOv2 + SVC", "DINOv2", "Cross-dataset external -> HQ", "GPEN1024-upscaled", dff.get("dinov2_svc", 45.17))
    if both:
        _add_overall(4, "BIOSIG 2026 Paper (Tab. 2 Exp 10)", "DF40+DFF -> HQReenact OpenCLIP + RF (1000T)", "OpenCLIP", "Cross-dataset external -> HQ", "GPEN1024-upscaled", both.get("openclip_rf_1000t", 10.47))
        _add_overall(4, "BIOSIG 2026 Paper (Tab. 2 Exp 10)", "DF40+DFF -> HQReenact OpenCLIP + SVC", "OpenCLIP", "Cross-dataset external -> HQ", "GPEN1024-upscaled", both.get("openclip_svc", 6.53))
        _add_overall(4, "BIOSIG 2026 Paper (Tab. 3 Exp 10)", "DF40+DFF -> HQReenact DINOv2 + RF (1000T)", "DINOv2", "Cross-dataset external -> HQ", "GPEN1024-upscaled", both.get("dinov2_rf_1000t", 28.24))
        _add_overall(4, "BIOSIG 2026 Paper (Tab. 3 Exp 10)", "DF40+DFF -> HQReenact DINOv2 + SVC", "DINOv2", "Cross-dataset external -> HQ", "GPEN1024-upscaled", both.get("dinov2_svc", 29.73))

    if effort_dict:
        _add_overall(4, "BIOSIG 2026 Paper (Fig. 4 SOTA)", "Effort (ICML 2025)", "CLIP-SVD", "Zero-shot SOTA (no HQ training)", "GPEN1024-upscaled", effort_dict.get("mean", 5.03))
    if deit_dict:
        _add_overall(4, "BIOSIG 2026 Paper (Fig. 5 SOTA)", "DeiTFake (2026)", "DeiT", "Zero-shot SOTA (no HQ training)", "GPEN1024-upscaled", deit_dict.get("mean", 40.85))

    # ------------------------------------------------------------------
    # TIER 5: External Cross-Dataset OUT OF HQReenact (Paper Exp 8, 9, 11, 12)
    # ------------------------------------------------------------------
    from_hq = paper_ref.get("cross_dataset_from_hqreenact", {})
    exp8 = from_hq.get("hqreenact_to_dff_exp8", {})
    exp9 = from_hq.get("hqreenact_to_df40_exp9", {})
    exp11 = from_hq.get("df40_hqreenact_to_dff_exp11", {})
    exp12 = from_hq.get("dff_hqreenact_to_df40_exp12", {})
    if exp8:
        _add_overall(5, "BIOSIG 2026 Paper (Tab. 2 Exp 8)", "HQReenact -> DFF OpenCLIP + RF (1000T)", "OpenCLIP", "Cross-dataset HQ -> external DFF", "GPEN1024 -> DFF", exp8.get("openclip_rf_1000t", 33.63))
        _add_overall(5, "BIOSIG 2026 Paper (Tab. 2 Exp 8)", "HQReenact -> DFF OpenCLIP + SVC", "OpenCLIP", "Cross-dataset HQ -> external DFF", "GPEN1024 -> DFF", exp8.get("openclip_svc", 40.20))
        _add_overall(5, "BIOSIG 2026 Paper (Tab. 3 Exp 8)", "HQReenact -> DFF DINOv2 + RF (1000T)", "DINOv2", "Cross-dataset HQ -> external DFF", "GPEN1024 -> DFF", exp8.get("dinov2_rf_1000t", 48.64))
        _add_overall(5, "BIOSIG 2026 Paper (Tab. 3 Exp 8)", "HQReenact -> DFF DINOv2 + SVC", "DINOv2", "Cross-dataset HQ -> external DFF", "GPEN1024 -> DFF", exp8.get("dinov2_svc", 48.19))
    if exp9:
        _add_overall(5, "BIOSIG 2026 Paper (Tab. 2 Exp 9)", "HQReenact -> DF40 OpenCLIP + RF (1000T)", "OpenCLIP", "Cross-dataset HQ -> external DF40", "GPEN1024 -> DF40", exp9.get("openclip_rf_1000t", 29.14))
        _add_overall(5, "BIOSIG 2026 Paper (Tab. 2 Exp 9)", "HQReenact -> DF40 OpenCLIP + SVC", "OpenCLIP", "Cross-dataset HQ -> external DF40", "GPEN1024 -> DF40", exp9.get("openclip_svc", 29.08))
        _add_overall(5, "BIOSIG 2026 Paper (Tab. 3 Exp 9)", "HQReenact -> DF40 DINOv2 + RF (1000T)", "DINOv2", "Cross-dataset HQ -> external DF40", "GPEN1024 -> DF40", exp9.get("dinov2_rf_1000t", 38.28))
        _add_overall(5, "BIOSIG 2026 Paper (Tab. 3 Exp 9)", "HQReenact -> DF40 DINOv2 + SVC", "DINOv2", "Cross-dataset HQ -> external DF40", "GPEN1024 -> DF40", exp9.get("dinov2_svc", 38.78))
    if exp11:
        _add_overall(5, "BIOSIG 2026 Paper (Tab. 2 Exp 11)", "DF40+HQ -> DFF OpenCLIP + SVC", "OpenCLIP", "Cross-dataset joint -> DFF", "GPEN1024+DF40 -> DFF", exp11.get("openclip_svc", 28.89))
        _add_overall(5, "BIOSIG 2026 Paper (Tab. 3 Exp 11)", "DF40+HQ -> DFF DINOv2 + SVC", "DINOv2", "Cross-dataset joint -> DFF", "GPEN1024+DF40 -> DFF", exp11.get("dinov2_svc", 41.10))
    if exp12:
        _add_overall(5, "BIOSIG 2026 Paper (Tab. 2 Exp 12)", "DFF+HQ -> DF40 OpenCLIP + SVC", "OpenCLIP", "Cross-dataset joint -> DF40", "GPEN1024+DFF -> DF40", exp12.get("openclip_svc", 28.37))
        _add_overall(5, "BIOSIG 2026 Paper (Tab. 3 Exp 12)", "DFF+HQ -> DF40 DINOv2 + SVC", "DINOv2", "Cross-dataset joint -> DF40", "GPEN1024+DFF -> DF40", exp12.get("dinov2_svc", 30.49))

    # Optional Step 6 Empirical External Cross-Dataset (Tier 5: HQReenact -> External DF40)
    s6_ext = data.get("step06_external", pd.DataFrame())
    if not s6_ext.empty and {"method", "backbone", "D_EER_pct_mean"}.issubset(s6_ext.columns):
        for r in s6_ext.itertuples(index=False):
            ds_name = str(getattr(r, "dataset", "external"))
            _add_overall(
                5,
                f"Ours (Step 6 External: {r.stage})",
                f"HQ -> {ds_name}: {r.method}",
                str(r.backbone),
                f"Zero-shot HQReenact -> {ds_name} (n={int(getattr(r, 'n_external', 0))})",
                "not_upscaled 256 -> external 256",
                float(r.D_EER_pct_mean),
                float(getattr(r, "AUROC_mean", float("nan"))),
                float(getattr(r, "FNR_frozen_thr_pct_mean", float("nan"))),
                float(getattr(r, "Err_frozen_thr_pct_mean", float("nan"))),
            )

    # ------------------------------------------------------------------
    # PER-GENERATOR 6-ATTACK D-EER (%) COMPARISON
    # ------------------------------------------------------------------
    def _add_per_gen(
        tier_rank: int,
        generator: str,
        source: str,
        method: str,
        backbone: str,
        eval_regime: str,
        resolution_protocol: str,
        eer_pct: float,
        auroc: float = float("nan"),
        fnr_pct: float = float("nan"),
        err_pct: float = float("nan"),
    ) -> None:
        ref_eff = float(effort_dict.get(generator, effort_mean))
        rows.append(
            {
                "comparison_scope": "per_generator",
                "tier_rank": int(tier_rank),
                "difficulty_tier": TIER_LABELS[int(tier_rank)],
                "generator": generator,
                "source": source,
                "method": method,
                "backbone": backbone,
                "eval_regime": eval_regime,
                "resolution_protocol": resolution_protocol,
                "D_EER_pct": float(eer_pct),
                "Err_pct": float(err_pct),
                "AUROC": float(auroc),
                "FNR_pct": float(fnr_pct),
                "delta_D_EER_vs_effort_pct": float(eer_pct) - ref_eff if np.isfinite(eer_pct) else float("nan"),
            }
        )

    for gen in CANONICAL_GENERATORS:
        if gen in effort_dict:
            _add_per_gen(4, gen, "BIOSIG 2026 Paper (Fig. 4)", "Effort (ICML 2025)", "CLIP-SVD", "Zero-shot SOTA", "GPEN1024-upscaled", float(effort_dict[gen]))
        if gen in deit_dict:
            _add_per_gen(4, gen, "BIOSIG 2026 Paper (Fig. 5)", "DeiTFake (2026)", "DeiT", "Zero-shot SOTA", "GPEN1024-upscaled", float(deit_dict[gen]))

    # Step 2 Nested LOAO per-generator unseen D-EER (%)
    s2_loao = data["step02_nested_loao"]
    if not s2_loao.empty and "test_attack" in s2_loao.columns:
        for bb, grp in s2_loao.groupby("backbone", sort=True):
            lp = grp[grp["classifier"].astype(str) == "linear_probe"]
            for gen in CANONICAL_GENERATORS:
                sub = lp[lp["test_attack"].astype(str) == gen]
                if not sub.empty:
                    _add_per_gen(
                        2,
                        gen,
                        "Ours (Step 2 Ojha)",
                        "Ojha Linear Probe (Nested LOAO)",
                        str(bb),
                        "Nested LOAO unseen",
                        "not_upscaled 256x256 (0-leak)",
                        _safe_mean(sub, "D_EER_pct"),
                        _safe_mean(sub, "AUROC"),
                        _safe_mean(sub, "FNR_pct"),
                        _safe_mean(sub, "Err_pct"),
                    )

    # Step 2 1->5 per-generator unseen D-EER (%)
    s2_1to5 = _filter_unseen(data["step02_one_to_five"])
    if not s2_1to5.empty and "test_attack" in s2_1to5.columns:
        for bb, grp in s2_1to5.groupby("backbone", sort=True):
            lp = grp[grp["classifier"].astype(str) == "linear_probe"]
            for gen in CANONICAL_GENERATORS:
                sub = lp[lp["test_attack"].astype(str) == gen]
                if not sub.empty:
                    _add_per_gen(
                        2,
                        gen,
                        "Ours (Step 2 Ojha)",
                        "Ojha Linear Probe (1->5 Unseen)",
                        str(bb),
                        "1->5 unseen mean",
                        "not_upscaled 256x256 (0-leak)",
                        _safe_mean(sub, "D_EER_pct"),
                        _safe_mean(sub, "AUROC"),
                        _safe_mean(sub, "FNR_pct"),
                        _safe_mean(sub, "Err_pct"),
                    )

    # Prefer zero-extra-cost ensemble_per_generator_results.csv when present (5/6 generators in cross_family!)
    ens_pg = _filter_unseen(data.get("ensemble_per_generator", pd.DataFrame()))
    covered_s3_keys: set[tuple[str, str]] = set()
    covered_ens_keys: set[tuple[str, str]] = set()
    if not ens_pg.empty and "test_attack" in ens_pg.columns:
        for (proto, bb, mname), grp in ens_pg.groupby(["protocol", "backbone", "model_name"], sort=True):
            is_ens = str(mname).startswith("gend_ensemble")
            setup = str(grp["setup"].iloc[0]) if "setup" in grp.columns else str(mname)
            src = "Ours (Step 4 Ensemble)" if is_ens else "Ours (Step 3 GenD)"
            for gen in CANONICAL_GENERATORS:
                sub = grp[grp["test_attack"].astype(str) == gen]
                if not sub.empty:
                    _add_per_gen(
                        2,
                        gen,
                        src,
                        f"{setup} ({proto})",
                        str(bb),
                        f"{proto} unseen",
                        "not_upscaled 256x256 (face_crop 1.3x + aug)",
                        _safe_mean(sub, "D_EER_pct"),
                        _safe_mean(sub, "AUROC"),
                        _safe_mean(sub, "FNR_pct"),
                        _safe_mean(sub, "Err_pct"),
                    )
            if is_ens:
                covered_ens_keys.add((str(proto), str(mname)))
            else:
                covered_s3_keys.add((str(proto), str(bb)))

    # Step 3 GenD fallback per-generator rows (single-attack test_attack matches)
    if not s3_unseen.empty and "test_attack" in s3_unseen.columns:
        for (proto, bb, abl), grp in s3_unseen.groupby(["protocol", "backbone", "ablation"], sort=True):
            if (str(proto), str(bb)) in covered_s3_keys:
                continue
            setup = str(grp["setup"].iloc[0]) if "setup" in grp.columns else f"GenD ({abl})"
            for gen in CANONICAL_GENERATORS:
                sub = grp[grp["test_attack"].astype(str) == gen]
                if not sub.empty:
                    _add_per_gen(
                        2,
                        gen,
                        "Ours (Step 3 GenD)",
                        f"{setup} ({proto})",
                        str(bb),
                        f"{proto} unseen",
                        "not_upscaled 256x256 (face_crop 1.3x + aug)",
                        _safe_mean(sub, "D_EER_pct"),
                        _safe_mean(sub, "AUROC"),
                        _safe_mean(sub, "FNR_pct"),
                        _safe_mean(sub, "Err_pct"),
                    )

    # Step 4 Ensemble fallback per-generator rows
    if not ens_unseen.empty and "test_attack" in ens_unseen.columns:
        ens_only = ens_unseen[ens_unseen["model_name"].astype(str).str.startswith("gend_ensemble")]
        for (proto, bb, mname), grp in ens_only.groupby(["protocol", "backbone", "model_name"], sort=True):
            if (str(proto), str(mname)) in covered_ens_keys:
                continue
            setup = str(grp["setup"].iloc[0]) if "setup" in grp.columns else str(mname)
            for gen in CANONICAL_GENERATORS:
                sub = grp[grp["test_attack"].astype(str) == gen]
                if not sub.empty:
                    _add_per_gen(
                        2,
                        gen,
                        "Ours (Step 4 Ensemble)",
                        f"{setup} ({proto})",
                        str(bb),
                        f"{proto} unseen",
                        "not_upscaled 256x256 (face_crop 1.3x + aug)",
                        _safe_mean(sub, "D_EER_pct"),
                        _safe_mean(sub, "AUROC"),
                        _safe_mean(sub, "FNR_pct"),
                        _safe_mean(sub, "Err_pct"),
                    )

    return pd.DataFrame(rows)


def build_degradation_comparison_df(data: dict[str, Any]) -> pd.DataFrame:
    """Merge Step 2 Ojha, Step 3 GenD, and Step 4 Ensemble Sec. 4.6 degradation curves."""
    rows: list[dict[str, Any]] = []

    def _add_rows(df: pd.DataFrame, stage: str, series_fn: Any) -> None:
        if df.empty or "degradation" not in df.columns:
            return
        work = df.copy()
        work["_series"] = [series_fn(r) for r in work.itertuples(index=False)]
        for (series_name, bb, proto, deg), grp in work.groupby(
            ["_series", "backbone", "protocol", "degradation"], sort=False
        ):
            rows.append(
                {
                    "stage": stage,
                    "series": str(series_name),
                    "backbone": str(bb),
                    "protocol": str(proto),
                    "degradation": str(deg),
                    "n_folds": int(len(grp)),
                    "AUROC_mean": _safe_mean(grp, "AUROC"),
                    "AP_mean": _safe_mean(grp, "AP"),
                    "D_EER_pct_mean": _safe_mean(grp, "D_EER_pct"),
                    "Err_pct_mean": _safe_mean(grp, "Err_pct"),
                    "FPR_pct_mean": _safe_mean(grp, "FPR_pct"),
                    "FNR_pct_mean": _safe_mean(grp, "FNR_pct"),
                }
            )

    # Step 2 Ojha LP & Best k-NN per backbone
    s2_deg = data["step02_degradation"]
    if not s2_deg.empty and "classifier" in s2_deg.columns:
        keep_parts: list[pd.DataFrame] = []
        for bb, grp in s2_deg.groupby("backbone", sort=True):
            lp = grp[grp["classifier"].astype(str) == "linear_probe"]
            if not lp.empty:
                keep_parts.append(lp)
            bk = _select_best_knn_classifier(grp)
            if bk:
                keep_parts.append(grp[grp["classifier"].astype(str) == bk])
        if keep_parts:
            _add_rows(
                pd.concat(keep_parts, ignore_index=True),
                "Step 2 Ojha",
                lambda r: f"Ojha {r.classifier} ({r.backbone})",
            )

    # Step 3 GenD
    s3_deg = data["step03_degradation"]
    if not s3_deg.empty:
        _add_rows(
            s3_deg,
            "Step 3 GenD",
            lambda r: f"{getattr(r, 'setup', r.ablation)} ({r.backbone})",
        )

    # Step 4 Ensemble (50/50 & Val-Tuned only to avoid duplicating Step 3 individuals)
    ens_deg = data["ensemble_degradation"]
    if not ens_deg.empty:
        ens_only = ens_deg[ens_deg["model_name"].astype(str).str.startswith("gend_ensemble")]
        if not ens_only.empty:
            _add_rows(
                ens_only,
                "Step 4 Ensemble",
                lambda r: f"{getattr(r, 'setup', r.model_name)}",
            )

    cols = [
        "stage",
        "series",
        "backbone",
        "protocol",
        "degradation",
        "n_folds",
        "AUROC_mean",
        "AP_mean",
        "D_EER_pct_mean",
        "Err_pct_mean",
        "FPR_pct_mean",
        "FNR_pct_mean",
    ]
    return pd.DataFrame(rows, columns=cols)


def _lookup_pooled_l2w_eer(data: dict[str, Any], source: str, method: str, backbone: str) -> float:
    """Return pooled ``latent_to_warping`` D-EER (%) for partial cross_family rows in Table 2.2."""
    if "Step 3" in source:
        df = data.get("step03_test", pd.DataFrame())
        if not df.empty and {"fold_name", "backbone"}.issubset(df.columns):
            sub = df[(df["fold_name"].astype(str) == "latent_to_warping") & (df["backbone"].astype(str) == backbone)]
            if not sub.empty:
                return _safe_mean(sub, "D_EER_pct")
    if "Step 4" in source:
        df = data.get("ensemble_test", pd.DataFrame())
        if not df.empty and {"fold_name", "setup"}.issubset(df.columns):
            base_setup = method.split(" (cross_family)")[0]
            sub = df[(df["fold_name"].astype(str) == "latent_to_warping") & (df["setup"].astype(str) == base_setup)]
            if not sub.empty:
                return _safe_mean(sub, "D_EER_pct")
    return float("nan")


# ==============================================================================
# 4. Defense-Ready Markdown Report Renderer
# ==============================================================================


def render_final_scoreboard_markdown(
    data: dict[str, Any],
    master_df: pd.DataFrame,
    paper_df: pd.DataFrame,
    deg_df: pd.DataFrame,
    patch_cam_evo_df: pd.DataFrame,
    patch_cam_sum_df: pd.DataFrame,
    paired_comp_df: pd.DataFrame,
    paired_status: dict[str, Any],
    paper_ref: dict[str, Any],
    saved_plots: list[Path],
) -> str:
    """Render transparent, regime-separated Markdown final report with all tables and caveats."""
    lines: list[str] = [
        "# Final Cross-Generator Deepfake Detection Scoreboard (HQReenact)",
        "",
        "Comprehensive, protocol-matched synthesis across **Step 2 (Ojha UniversalFakeDetect Frozen ViT-L/14)**, "
        "**Step 3 (GenD LayerNorm-Only PEFT ~0.034% + L2 Alignment & Uniformity)**, "
        "**Step 4 (Zero-Cost CLIP + DINOv2 Probability Ensembling & Optional FFHQ Pairing)**, "
        "**Step 5 (Strategic Multi-Layer `L6 -> L12 -> L18 -> L24` Face Patch-CAM Proof)**, and "
        "**Original HQReenact Paper Benchmarks (BIOSIG 2026)** grouped strictly by difficulty tier.",
        "",
        "## 1. Master Cross-Generator Scoreboard (Unseen Generators, Frozen Clean `thr_val`)",
        "",
    ]

    # --- Section 1.1: Strict Protocol-Matched cross_family Head-to-Head ---
    cf_rows = (
        master_df[
            (master_df["protocol"].astype(str) == "cross_family")
            & (master_df["fold_scope"].astype(str) == "all_unseen_folds")
        ]
        if not master_df.empty
        else pd.DataFrame()
    )
    if not cf_rows.empty:
        lines.extend(
            [
                "### 1.1 Protocol-Matched `cross_family` Direct Comparison (Same 2 Folds: `w2l` n=300 & `l2w` n=1200)",
                "",
                "> **Preprocessing Note:** Step 2 Ojha runs on **raw 256×256 PNGs without augmentations** "
                "(retaining background & `lap_var=0.981` blur cues), whereas Step 3 GenD & Step 4 Ensemble run on "
                "**`face_crop=True (1.3x)` + strong blur/JPEG/affine augmentations** (deliberately destroying raw shortcuts).",
                "",
                "| Stage | Method | Backbone | Preproc | Clean AUROC | Clean D-EER (%) | Clean Err (%) | `JPEG q40` Err (%) | `Blur σ=2` Err (%) | `Resize 64` Err (%) | Notes |",
                "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )

        cf_deg = (
            deg_df[deg_df["protocol"].astype(str) == "cross_family"]
            if not deg_df.empty
            else pd.DataFrame()
        )

        def _deg_err_for_row(stage: str, method: str, bb: str, deg_name: str) -> float:
            if cf_deg.empty:
                return float("nan")
            sub = cf_deg[(cf_deg["degradation"].astype(str) == deg_name) & (cf_deg["backbone"].astype(str) == bb)]
            if sub.empty:
                return float("nan")
            if "Ojha LP" in method:
                sub = sub[sub["series"].astype(str).str.contains("linear_probe")]
            elif "cosine_knn" in method:
                sub = sub[sub["series"].astype(str).str.contains("cosine_knn")]
            elif "Step 3" in stage:
                sub = sub[sub["stage"].astype(str) == "Step 3 GenD"]
            elif "50/50" in method:
                sub = sub[sub["series"].astype(str).str.contains("50/50")]
            elif "Val-Tuned" in method:
                sub = sub[sub["series"].astype(str).str.contains("Val-Tuned")]
            return _safe_mean(sub, "Err_pct_mean")

        for r in cf_rows.itertuples(index=False):
            j40 = _deg_err_for_row(str(r.stage), str(r.method), str(r.backbone), "jpeg_q40")
            b2 = _deg_err_for_row(str(r.stage), str(r.method), str(r.backbone), "blur_sigma_2")
            r64 = _deg_err_for_row(str(r.stage), str(r.method), str(r.backbone), "resize_64")
            lines.append(
                f"| {r.stage} | **{r.method}** | `{r.backbone}` | {r.preprocessing or '-'} | "
                f"{_fmt(r.AUROC_mean, 4)} | {_fmt(r.D_EER_pct_mean, 2)} | {_fmt(r.Err_pct_mean, 2)} | "
                f"{_fmt(j40, 2)} | {_fmt(b2, 2)} | {_fmt(r64, 2)} | {r.notes or '-'} |"
            )
        lines.append("")

    # --- Section 1.2: Full Master Scoreboard Across All Protocols ---
    lines.extend(["### 1.2 Complete Multi-Protocol Scoreboard (Clean Test, Unweighted Fold Mean)", ""])
    if master_df.empty:
        lines.append("_No Step 2 / Step 3 / Step 4 result CSVs found yet._")
    else:
        lines.extend(
            [
                "| Stage | Method | Backbone | Protocol | Scope | Preproc | `n_test` | Unseen AUROC | AP | D-EER (%) | Err (%) | FPR (%) | FNR (%) | Notes |",
                "| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for r in master_df.itertuples(index=False):
            nt_s = f"{int(r.n_test_total)}" if np.isfinite(r.n_test_total) else "-"
            lines.append(
                f"| {r.stage} | **{r.method}** | `{r.backbone}` | `{r.protocol}` | `{r.fold_scope}` | "
                f"{r.preprocessing or '-'} | {nt_s} | "
                f"{_fmt(r.AUROC_mean, 4)} | {_fmt(r.AP_mean, 4)} | {_fmt(r.D_EER_pct_mean, 2)} | "
                f"{_fmt(r.Err_pct_mean, 2)} | {_fmt(r.FPR_pct_mean, 2)} | {_fmt(r.FNR_pct_mean, 2)} | {r.notes or '-'} |"
            )

    # --- Section 2: Tiered Comparison vs Original HQReenact BIOSIG 2026 Paper ---
    lines.extend(
        [
            "",
            "## 2. Tiered Comparison vs. Original HQReenact Paper (BIOSIG 2026 — `Facereenactment_Dataset.pdf`)",
            "",
            "To prevent invalid apples-to-oranges comparisons, all benchmarks are strictly separated into **5 difficulty tiers** "
            "from easiest (Tier 1: intra-dataset seen generators) to hardest (Tier 5: external cross-dataset out of HQReenact).",
            "",
            "### 2.1 Regime-Separated Overall D-EER (%) Benchmark (Lower is Better)",
            "",
        ]
    )
    overall_paper = (
        paper_df[paper_df["comparison_scope"] == "overall"].copy()
        if not paper_df.empty
        else pd.DataFrame()
    )
    if not overall_paper.empty:
        for t_rank in sorted(overall_paper["tier_rank"].astype(int).unique().tolist()):
            sub_t = overall_paper[overall_paper["tier_rank"].astype(int) == t_rank]
            lines.extend(
                [
                    f"#### {TIER_LABELS.get(t_rank, f'Tier {t_rank}')}",
                    "",
                    "| Source | Method | Backbone | Evaluation Regime | Resolution / Split | D-EER (%) | Err (%) | AUROC |",
                    "| --- | --- | --- | --- | --- | ---: | ---: | ---: |",
                ]
            )
            for r in sub_t.itertuples(index=False):
                lines.append(
                    f"| {r.source} | **{r.method}** | `{r.backbone}` | {r.eval_regime} | {r.resolution_protocol} | "
                    f"**{_fmt(r.D_EER_pct, 2)}** | {_fmt(r.Err_pct, 2)} | {_fmt(r.AUROC, 4)} |"
                )
            if t_rank == 5 and not any("Ours" in str(src) for src in sub_t["source"].tolist()):
                lines.append(
                    "| Ours (Steps 2–4) | _External DF40 / DFF transfer_ | `CLIP / DINOv2` | Cross-dataset HQ -> DF40 / DFF | "
                    "Not evaluated locally yet — run Step 6 (`run_step06.py`) | `-` | `-` | `-` |"
                )
            lines.append("")

    # --- Section 2.2: Honest Per-Generator 6-Attack Pivot Table ---
    per_gen = (
        paper_df[paper_df["comparison_scope"] == "per_generator"].copy()
        if not paper_df.empty
        else pd.DataFrame()
    )
    if not per_gen.empty:
        lines.extend(
            [
                "### 2.2 Per-Generator D-EER (%) Breakdown Across All 6 HQReenact Generators (With Explicit Coverage)",
                "",
                "> **Coverage Transparency:** A 6-generator mean is reported **only** when all 6/6 generators are evaluated "
                "individually. Partial `cross_family` rows explicitly display `Coverage` and the pooled `latent_to_warping` "
                "(4 warping attacks) D-EER so a 1-generator score (`HyperReenact`) is never mistaken for a 6-generator average.",
                "",
                "| Source | Method | Backbone | Coverage | DaGAN | HyperReenact | LIA | MCNet | MRFA | TPSMM | 4-Warp Pooled | 6-Gen Mean D-EER (%) |",
                "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for (src, meth, bb), grp in per_gen.groupby(["source", "method", "backbone"], sort=False):
            g_map = {str(r.generator): float(r.D_EER_pct) for r in grp.itertuples(index=False)}
            vals = [g_map.get(g, float("nan")) for g in CANONICAL_GENERATORS]
            finite_vals = [v for v in vals if np.isfinite(v)]
            n_cov = len(finite_vals)
            cov_str = f"{n_cov}/6" if n_cov >= 5 else f"{n_cov}/6 (partial)"
            pooled_l2w = float("nan")
            if n_cov < 5 and "cross_family" in str(meth):
                pooled_l2w = _lookup_pooled_l2w_eer(data, str(src), str(meth), str(bb))
            mean_cell = f"**{_fmt(float(np.mean(finite_vals)), 2)}**" if n_cov == 6 else (
                f"_{_fmt(float(np.mean(finite_vals)), 2)} (5-gen)_" if n_cov == 5 else "_n/a (partial)_"
            )
            cells = " | ".join(_fmt(v, 2) for v in vals)
            lines.append(
                f"| {src} | **{meth}** | `{bb}` | {cov_str} | {cells} | {_fmt(pooled_l2w, 2)} | {mean_cell} |"
            )

    note_txt = str(
        paper_ref.get(
            "dataset_protocol_note",
            DEFAULT_BIOSIG2026_PAPER_REF["dataset_protocol_note"],
        )
    ).strip()
    lines.extend(
        [
            "",
            "> **Methodological Protocol Comparison Note:** " + note_txt,
        ]
    )

    # --- Section 3: Protocol-Isolated GenD Sec. 4.6 Degradation Robustness ---
    lines.extend(
        [
            "",
            "## 3. GenD Sec. 4.6 Degradation Robustness (Frozen Clean `thr_val`, Protocol-Isolated)",
            "",
        ]
    )
    if deg_df.empty:
        lines.append("_No degradation evaluation CSVs found yet._")
    else:
        protocols_present = list(dict.fromkeys(deg_df["protocol"].astype(str).tolist()))
        # Put cross_family first so matched comparison leads.
        protocols_ordered = [p for p in ("cross_family", "nested_loao", "one_to_five") if p in protocols_present]
        for p in protocols_present:
            if p not in protocols_ordered:
                protocols_ordered.append(p)

        for p_idx, proto_name in enumerate(protocols_ordered, start=1):
            sub_p = deg_df[deg_df["protocol"].astype(str) == proto_name]
            scope_note = (
                "Matched Step 2 Ojha vs. Step 3 GenD vs. Step 4 Ensemble on identical 2 folds"
                if proto_name == "cross_family"
                else "Step 2 Ojha 6-fold reference (kept strictly separate from cross_family)"
            )
            lines.extend(
                [
                    f"### 3.{p_idx} Protocol: `{proto_name}` ({scope_note})",
                    "",
                    "| Degradation | Stage | Model Series | AUROC | D-EER (%) | Err (%) | FPR (%) | FNR (%) |",
                    "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            deg_order = list(dict.fromkeys(sub_p["degradation"].astype(str).tolist()))
            for deg in deg_order:
                sub = sub_p[sub_p["degradation"].astype(str) == deg]
                for r in sub.itertuples(index=False):
                    lines.append(
                        f"| `{r.degradation}` | {r.stage} | **{r.series}** | "
                        f"{_fmt(r.AUROC_mean, 4)} | {_fmt(r.D_EER_pct_mean, 2)} | "
                        f"{_fmt(r.Err_pct_mean, 2)} | {_fmt(r.FPR_pct_mean, 2)} | {_fmt(r.FNR_pct_mean, 2)} |"
                    )
            lines.append("")

    # --- Section 4: Multi-Layer Face Patch-CAM Evolution (Calibrated vs Phase 1/2) ---
    lines.extend(
        [
            "## 4. Strategic Multi-Layer Face Patch-CAM Evolution (`L6 -> L12 -> L18 -> L24`, Calibrated vs. Phase 1/2)",
            "",
        ]
    )
    if patch_cam_evo_df.empty:
        lines.append(
            "_Patch-CAM diagnostics not yet executed. Run `s02_patch_cam_border_diagnostics.py` "
            "(or Colab Cell 4 in `colab/04_step04_05_ensemble_patchcam_and_scoreboard_v2.ipynb`) to populate "
            "face-overlay heatmaps and `L6 -> L12 -> L18 -> L24` `CAM_bord_%` evolution._"
        )
    else:
        all_evo = patch_cam_evo_df[patch_cam_evo_df["attack"].astype(str) == "ALL"]
        layers = sorted({int(l) for l in all_evo["layer"].tolist()})
        has_face_aligned = "cam_bord_face_pct_mean" in all_evo.columns and "face_focus_ratio_mean" in all_evo.columns
        unif_58 = uniform_border_baseline_pct(224, 0.58)
        unif_face = (
            float(all_evo["uniform_bord_face_pct"].iloc[0])
            if "uniform_bord_face_pct" in all_evo.columns
            else unif_58
        )

        lines.extend(
            [
                f"> **Metric Calibration Note (Why Raw `58%` Border % Looks High):** A 58% central square covers only `33.68%` of image area, "
                f"so a **uniform map scores `{unif_58:.2f}%` `CAM_bord_%`**, NOT 50%! Furthermore, Step 3 checkpoints use `face_crop=True (1.3x)`, "
                "which zooms the anatomical face to `76.9%` (`59.2%` area, uniform border `40.48%`); evaluating a fixed `58%` box on a cropped face "
                "counts `43.15%` of the face (forehead, chin, jaw, cheeks) as border. **Area-Normalized Facial Focus Ratio (`C/B`)** removes this box-area bias: "
                f"`1.00x = uniform`, `>1.00x = facial focus`, `<1.00x = border overfit` (Phase 1/2 CLIP Fake & DINOv2 Real = `{PHASE1_DIAGNOSTIC_WORST_FOCUS_RATIO:.2f}x` = `83%` bord).",
                "",
            ]
        )

        header_l = " | ".join(f"L{l} CAM_bord (%)" for l in layers)
        sep_l = " | ".join("---:" for _ in layers)
        extra_hdr = (
            f" | L{layers[-1]} Face-Box Bord (%) | L{layers[-1]} Focus C/B | L{layers[-1]} [CLS]-Cosine Bord (%)"
            if has_face_aligned
            else f" | L{layers[-1]} Focus C/B (58% box) | L{layers[-1]} [CLS]-Cosine Bord (%)"
        )
        extra_sep = " | ---: | ---: | ---:" if has_face_aligned else " | ---: | ---:"

        lines.extend(
            [
                f"| Model Tag | Stage | Backbone | {header_l}{extra_hdr} |",
                f"| --- | --- | --- | {sep_l}{extra_sep} |",
            ]
        )
        for (tag, stage, bb), grp in all_evo.groupby(["model_tag", "stage", "backbone"], sort=False):
            stage_disp = "Frozen Backbone (Before)" if str(stage) == "frozen_before" else "**GenD LN-Tuned (After)**"
            l_vals = []
            for l_idx in layers:
                s = grp[grp["layer"] == l_idx]
                l_vals.append(_fmt(float(s["cam_bord_pct_mean"].iloc[0]), 2) if not s.empty else "-")
            last_s = grp[grp["layer"] == layers[-1]]
            attn_last = _fmt(float(last_s["attn_bord_pct_mean"].iloc[0]), 2) if not last_s.empty else "-"
            if has_face_aligned and not last_s.empty:
                face_b = _fmt(float(last_s["cam_bord_face_pct_mean"].iloc[0]), 2)
                fr_val = float(last_s["face_focus_ratio_mean"].iloc[0])
                lines.append(
                    f"| `{tag}` | {stage_disp} | `{bb}` | {' | '.join(l_vals)} | **{face_b}** | **{fr_val:.2f}x** | {attn_last} |"
                )
            else:
                last_b = float(last_s["cam_bord_pct_mean"].iloc[0]) if not last_s.empty else float("nan")
                fr_58 = _focus_ratio_from_border_pct(last_b, unif_58)
                lines.append(
                    f"| `{tag}` | {stage_disp} | `{bb}` | {' | '.join(l_vals)} | **{fr_58:.2f}x** | {attn_last} |"
                )

        # Show Real vs Fake split if available (direct mirror of Phase 1/2 diagnostic)
        rf_evo = patch_cam_evo_df[
            (patch_cam_evo_df["attack"].astype(str).isin({"ALL_REAL", "ALL_FAKE"}))
            & (patch_cam_evo_df["stage"].astype(str) == "gend_after")
            & (patch_cam_evo_df["layer"] == layers[-1])
        ]
        if not rf_evo.empty:
            lines.extend(
                [
                    "",
                    f"**REAL vs. FAKE Spatial Focus Breakdown at Final Layer `L{layers[-1]}` (Mirroring Phase 1/2 Diagnostic):**",
                    "",
                    "| Model Tag | Subset | `CAM_bord_%` (58% box) | `CAM_bord_face_%` | Focus Ratio `C/B` | Status vs. Uniform (`1.00x`) |",
                    "| --- | --- | ---: | ---: | ---: | --- |",
                ]
            )
            for r in rf_evo.itertuples(index=False):
                cb_v = float(getattr(r, "face_focus_ratio_mean", float("nan")))
                fb_v = float(getattr(r, "cam_bord_face_pct_mean", float("nan")))
                status = "Face-focused" if (np.isfinite(cb_v) and cb_v >= 1.0) else "Border-heavy"
                lines.append(
                    f"| `{r.model_tag}` | `{r.attack}` | {_fmt(r.cam_bord_pct_mean, 2)} | "
                    f"{_fmt(fb_v, 2)} | **{cb_v:.2f}x** | {status} |"
                )

        if not patch_cam_sum_df.empty:
            lines.extend(
                [
                    "",
                    f"**Quantitative Summary (vs. Uniform `{unif_face:.1f}%` & Phase 1/2 Worst Focus Ratio `{PHASE1_DIAGNOSTIC_WORST_FOCUS_RATIO:.2f}x`):**",
                    "",
                ]
            )
            for r in patch_cam_sum_df.itertuples(index=False):
                if hasattr(r, "final_face_focus_ratio_mean") and np.isfinite(getattr(r, "final_face_focus_ratio_mean")):
                    lines.append(
                        f"- `{r.model_tag}`: face-box `CAM_bord = {_fmt(r.final_cam_bord_face_pct_mean, 2)}%` "
                        f"(uniform `{_fmt(r.uniform_bord_face_pct, 1)}%`), **Focus Ratio `C/B = {float(r.final_face_focus_ratio_mean):.2f}x`** "
                        f"(Real `{float(r.final_real_focus_ratio_mean):.2f}x` | Fake `{float(r.final_fake_focus_ratio_mean):.2f}x`, "
                        f"Δ vs Phase 1 `0.40x` = `{float(r.delta_focus_vs_phase1_040x):+.2f}x`; "
                        f"legacy 58% `CAM_bord = {_fmt(r.final_cam_bord_pct_mean, 2)}%`, Δ vs Frozen = `{float(r.delta_gend_vs_frozen_final_pct):+.2f}%`)."
                    )
                else:
                    fr_58 = _focus_ratio_from_border_pct(float(r.final_cam_bord_pct_mean), unif_58)
                    lines.append(
                        f"- `{r.model_tag}`: legacy 58% `CAM_bord = {_fmt(r.final_cam_bord_pct_mean, 2)}%` "
                        f"(uniform `{unif_58:.2f}%`, **58%-box Focus Ratio `C/B = {fr_58:.2f}x`** vs Phase 1 `0.40x`, "
                        f"Δ vs Frozen same-head = `{float(r.delta_gend_vs_frozen_final_pct):+.2f}%`; "
                        "re-run `s02` on Colab GPU to add exact `76.9%` face-cropped box & Real/Fake signed splits)."
                    )

    # --- Section 5: Optional Phase 4 Exp A (FFHQ Paired Training) ---
    lines.extend(["", "## 5. Optional Phase 4 Exp A — FFHQ Paired Training Status", ""])
    if not paired_comp_df.empty:
        lines.extend(
            [
                "| Backbone | Protocol | Fold | Unpaired AUROC | Paired AUROC | Δ AUROC | Unpaired D-EER (%) | Paired D-EER (%) | Δ D-EER (%) |",
                "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in paired_comp_df.itertuples(index=False):
            lines.append(
                f"| `{r.backbone}` | `{r.protocol}` | `{r.fold_name}` | "
                f"{_fmt(r.unpaired_AUROC, 4)} | {_fmt(r.paired_AUROC, 4)} | {float(r.delta_AUROC):+.4f} | "
                f"{_fmt(r.unpaired_D_EER_pct, 2)} | {_fmt(r.paired_D_EER_pct, 2)} | {float(r.delta_D_EER_pct):+.2f} |"
            )
    else:
        st = paired_status.get("status", "skipped_no_ffhq_root")
        note = paired_status.get("availability", {}).get(
            "note",
            "Optional FFHQ 256x256 paired training is disabled/skipped; set `DFG_FFHQ_ROOT` and pass `--enable-ffhq-paired` to run Phase 4 Exp A.",
        )
        lines.append(f"- **Status:** `{st}` — {note}")

    if saved_plots:
        lines.extend(["", "## 6. Generated Publication Figures", ""])
        for p in saved_plots:
            lines.append(f"- `{p.name}`")

    lines.append("")
    return "\n".join(lines)


# ==============================================================================
# 5. Publication Figures (4 Clean, Regime-Transparent Matplotlib Charts)
# ==============================================================================


def _short_series_label(s: str) -> str:
    return (
        s.replace("Setup 4: Full GenD LN+L2+UA", "GenD Full")
        .replace("Step 4 GenD Ensemble", "Ensemble")
        .replace("clip_vit_l14", "CLIP")
        .replace("dinov2_vit_l14", "DINOv2")
        .replace("linear_probe", "LP")
        .replace("cosine_knn_k", "kNN-k")
    )


def save_final_scoreboard_figures(
    out_dir: Path,
    data: dict[str, Any],
    master_df: pd.DataFrame,
    paper_df: pd.DataFrame,
    deg_df: pd.DataFrame,
    patch_cam_evo_df: pd.DataFrame,
    paper_ref: dict[str, Any],
) -> list[Path]:
    """Generate 4 clean publication figures when ``matplotlib`` is installed."""
    try:
        import matplotlib  # type: ignore[import-not-found]

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore[import-not-found]
        from matplotlib.patches import Patch  # type: ignore[import-not-found]
    except ImportError:
        print("[Step 5 INFO] matplotlib not installed; skipping PNG figure generation.")
        return []

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # ------------------------------------------------------------------
    # Fig 01: 5-Tier Regime-Separated Cross-Generator D-EER (%) Comparison
    # ------------------------------------------------------------------
    overall = (
        paper_df[paper_df["comparison_scope"] == "overall"].copy()
        if not paper_df.empty
        else pd.DataFrame()
    )
    if not overall.empty:
        # Select concise, representative rows per tier (avoiding redundant RF/kNN clutter while keeping all 5 tiers!)
        selected_rows: list[Any] = []
        for r in overall.itertuples(index=False):
            t = int(r.tier_rank)
            m = str(r.method)
            s = str(r.source)
            if t == 1:
                if "SVC" in m or ("Linear Probe" in m):
                    selected_rows.append(r)
            elif t == 2:
                if ("cosine_knn" in m) or ("Val-Tuned" in m):
                    continue
                if "One-to-Five" in str(r.eval_regime):
                    continue
                selected_rows.append(r)
            elif t == 3:
                if "JPEG q40" in m:
                    selected_rows.append(r)
            elif t == 4:
                if ("Effort" in m) or ("DF40 -> HQReenact" in m and "SVC" in m) or ("DF40+DFF -> HQReenact OpenCLIP + SVC" in m):
                    selected_rows.append(r)
            elif t == 5:
                if ("HQReenact -> DF40" in m and "SVC" in m) or ("HQReenact -> DFF OpenCLIP + SVC" in m):
                    selected_rows.append(r)

        if selected_rows:
            tier_colors = {
                1: "#4c72b0",
                2: "#2ca02c",
                3: "#ff7f0e",
                4: "#9467bd",
                5: "#c44e52",
            }
            # Build y positions with visual tier gaps
            y_positions: list[float] = []
            labels: list[str] = []
            eers: list[float] = []
            val_annotations: list[str] = []
            colors: list[str] = []
            hatches: list[str] = []
            tier_headers: list[tuple[float, str]] = []
            dividers: list[float] = []

            cur_y = 0.0
            prev_tier: int | None = None
            for r in selected_rows:
                t = int(r.tier_rank)
                if prev_tier is not None and t != prev_tier:
                    dividers.append(cur_y + 0.15)
                    cur_y += 0.85
                if prev_tier != t:
                    tier_headers.append((cur_y - 0.55, TIER_LABELS[t]))
                    cur_y += 0.45
                prev_tier = t

                is_paper = "BIOSIG" in str(r.source)
                short_m = _short_series_label(str(r.method))
                short_bb = _short_series_label(str(r.backbone))
                reg_tag = ""
                if t == 2:
                    if "Nested LOAO" in str(r.eval_regime):
                        reg_tag = " [LOAO]"
                    elif "Cross-Family" in str(r.eval_regime) or "cross_family" in str(r.eval_regime):
                        reg_tag = " [Cross-Fam]"
                prefix = "[Paper] " if is_paper else "[Ours] "
                labels.append(f"{prefix}{short_m} ({short_bb}){reg_tag}")
                v_eer = float(r.D_EER_pct)
                v_err = float(getattr(r, "Err_pct", float("nan")))
                eers.append(v_eer)
                if t == 3 and np.isfinite(v_err):
                    val_annotations.append(f"{v_eer:.2f}% (frozen Err: {v_err:.1f}%)")
                else:
                    val_annotations.append(f"{v_eer:.2f}%")
                colors.append(tier_colors[t])
                hatches.append("///" if is_paper else "")
                y_positions.append(cur_y)
                cur_y += 0.85

            fig_h = max(6.2, 0.42 * len(labels) + 2.6)
            fig, ax = plt.subplots(figsize=(12.6, fig_h))
            max_eer = max(eers) if eers else 10.0
            x_lim = max(47.0, max_eer * 1.18)

            for y_p, v, ann, col, ht in zip(y_positions, eers, val_annotations, colors, hatches):
                ax.barh(
                    y_p,
                    v,
                    height=0.66,
                    color=col,
                    edgecolor="#222222",
                    linewidth=0.7,
                    hatch=ht,
                    alpha=0.86 if not ht else 0.65,
                )
                ax.text(v + 0.45, y_p, ann, va="center", fontsize=8.1, fontweight="bold" if not ht else "normal")

            for d_y in dividers:
                ax.axhline(d_y, color="#999999", linestyle="--", linewidth=0.9, alpha=0.65)
            for h_y, h_txt in tier_headers:
                ax.text(
                    x_lim * 0.99,
                    h_y + 0.35,
                    h_txt,
                    ha="right",
                    va="center",
                    fontsize=8.3,
                    fontweight="bold",
                    color="#333333",
                    bbox={"boxstyle": "round,pad=0.2", "facecolor": "#f5f5f5", "edgecolor": "#cccccc", "alpha": 0.9},
                )

            ax.set_yticks(y_positions)
            ax.set_yticklabels(labels, fontsize=8.4)
            ax.invert_yaxis()
            ax.set_xlim(0.0, x_lim)
            ax.set_xlabel("Detection Equal Error Rate — D-EER (%) (Lower is Better — Grouped Strictly by Evaluation Tier)", fontsize=9.5)
            ax.set_title(
                "Regime-Separated D-EER (%): BIOSIG 2026 HQReenact Paper (Hatched) vs. Ours (Solid)",
                fontsize=11.5,
                fontweight="bold",
                pad=12,
            )
            ax.grid(True, axis="x", linestyle="--", alpha=0.35)
            legend_elems = [
                Patch(facecolor="#aaaaaa", edgecolor="#222222", hatch="///", alpha=0.65, label="BIOSIG 2026 Paper (GPEN1024)"),
                Patch(facecolor="#2ca02c", edgecolor="#222222", alpha=0.86, label="Ours (not_upscaled 256×256, 0-Leakage)"),
            ]
            ax.legend(handles=legend_elems, loc="lower right", fontsize=8.5, framealpha=0.95)
            fig.tight_layout()
            p1 = out_dir / "fig01_cross_generator_comparison.png"
            fig.savefig(p1, dpi=150)
            plt.close(fig)
            saved.append(p1)

    # ------------------------------------------------------------------
    # Fig 02: Protocol-Isolated GenD Sec. 4.6 Degradation Curves (NO Mixing!)
    # ------------------------------------------------------------------
    if not deg_df.empty:
        # Strictly isolate to a single protocol (prefer cross_family where Steps 2, 3, 4 coexist!)
        protos = set(deg_df["protocol"].astype(str).unique().tolist())
        chosen_proto = "cross_family" if "cross_family" in protos else sorted(protos)[0]
        deg_iso = deg_df[deg_df["protocol"].astype(str) == chosen_proto].copy()

        # Keep clean high-signal series (LP + GenD + Ensemble 50/50 & Val-Tuned; skip noisy kNN clutter if LP present)
        series_all = list(dict.fromkeys(deg_iso["series"].astype(str).tolist()))
        series_list = [s for s in series_all if "cosine_knn" not in s] or series_all

        blur_order = ["clean", "blur_sigma_0.5", "blur_sigma_1", "blur_sigma_1.5", "blur_sigma_2", "blur_sigma_3"]
        jpeg_order = ["clean", "jpeg_q100", "jpeg_q80", "jpeg_q60", "jpeg_q40", "jpeg_q20"]
        resize_order = ["clean", "resize_224", "resize_112", "resize_64"]

        avail_degs = set(deg_iso["degradation"].astype(str).unique().tolist())
        panels = [
            ("Gaussian Blur (σ)", [d for d in blur_order if d in avail_degs]),
            ("JPEG Compression Quality", [d for d in jpeg_order if d in avail_degs]),
            ("Downscale-Upscale Resize", [d for d in resize_order if d in avail_degs]),
        ]
        panels = [(t, ds) for t, ds in panels if len(ds) >= 2]
        if panels:
            fig, axes = plt.subplots(2, len(panels), figsize=(4.9 * len(panels), 8.2), squeeze=False)
            palette = [
                "#1f77b4",
                "#17becf",
                "#2ca02c",
                "#98df8a",
                "#ff7f0e",
                "#d62728",
                "#9467bd",
                "#8c564b",
            ]
            color_map = {s: palette[i % len(palette)] for i, s in enumerate(series_list)}

            for col_i, (p_title, degs) in enumerate(panels):
                x_all = np.arange(len(degs))
                ax_auc = axes[0, col_i]
                ax_err = axes[1, col_i]
                for s_name in series_list:
                    sub_s = deg_iso[deg_iso["series"].astype(str) == s_name]
                    aucs = [_safe_mean(sub_s[sub_s["degradation"] == d], "AUROC_mean") for d in degs]
                    errs = [_safe_mean(sub_s[sub_s["degradation"] == d], "Err_pct_mean") for d in degs]
                    is_ojha = s_name.startswith("Ojha")
                    is_ens50 = "50/50" in s_name
                    ls = "--" if is_ojha else ("-" if is_ens50 else "-.")
                    lw = 1.7 if is_ojha else (2.6 if is_ens50 else 1.9)
                    mk = "^" if is_ojha else ("o" if is_ens50 else "s")
                    lbl = _short_series_label(s_name)

                    # Filter finite points so 8-deg Step 2/3 series connect cleanly on 14-deg axes (NO NaN breaks!)
                    valid_a = [(xi, yi) for xi, yi in zip(x_all, aucs) if np.isfinite(yi)]
                    if valid_a:
                        ax_auc.plot(
                            [p[0] for p in valid_a],
                            [p[1] for p in valid_a],
                            marker=mk,
                            linestyle=ls,
                            linewidth=lw,
                            markersize=5.5,
                            color=color_map[s_name],
                            label=lbl,
                        )
                    valid_e = [(xi, yi) for xi, yi in zip(x_all, errs) if np.isfinite(yi)]
                    if valid_e:
                        ax_err.plot(
                            [p[0] for p in valid_e],
                            [p[1] for p in valid_e],
                            marker=mk,
                            linestyle=ls,
                            linewidth=lw,
                            markersize=5.5,
                            color=color_map[s_name],
                            label=lbl,
                        )

                ax_auc.set_title(f"{p_title} — Unseen AUROC", fontsize=9.8, fontweight="bold")
                ax_auc.set_xticks(x_all)
                ax_auc.set_xticklabels(degs, rotation=32, ha="right", fontsize=8)
                ax_auc.set_ylim(0.50, 1.02)
                ax_auc.grid(True, linestyle="--", alpha=0.35)
                if col_i == 0:
                    ax_auc.set_ylabel("Mean Unseen AUROC")

                ax_err.set_title(f"{p_title} — Error (%) @ Frozen thr_val", fontsize=9.8, fontweight="bold")
                ax_err.set_xticks(x_all)
                ax_err.set_xticklabels(degs, rotation=32, ha="right", fontsize=8)
                ax_err.set_ylim(0.0, 55.0)
                ax_err.grid(True, linestyle="--", alpha=0.35)
                if col_i == 0:
                    ax_err.set_ylabel("Mean Error (%) — Lower is Better")

            handles, lbls = axes[0, 0].get_legend_handles_labels()
            fig.legend(
                handles,
                lbls,
                loc="lower center",
                ncol=min(3, max(1, len(lbls))),
                fontsize=8.3,
                framealpha=0.95,
                bbox_to_anchor=(0.5, 0.01),
            )
            fig.suptitle(
                f"GenD Sec. 4.6 Degradation Stress Tests (Protocol-Matched: {chosen_proto}, Frozen Clean thr_val)",
                fontsize=11.5,
                fontweight="bold",
                y=0.985,
            )
            fig.tight_layout(rect=[0.0, 0.09, 1.0, 0.94])
            p2 = out_dir / "fig02_degradation_robustness_curves.png"
            fig.savefig(p2, dpi=150)
            plt.close(fig)
            saved.append(p2)

    # ------------------------------------------------------------------
    # Fig 03: Patch-CAM Border % vs Uniform Baseline + Facial Focus Ratio C/B
    # ------------------------------------------------------------------
    if not patch_cam_evo_df.empty:
        all_evo = patch_cam_evo_df[patch_cam_evo_df["attack"].astype(str) == "ALL"].copy()
        if not all_evo.empty:
            layers = sorted({int(l) for l in all_evo["layer"].tolist()})
            x = np.arange(len(layers))
            has_face = "cam_bord_face_pct_mean" in all_evo.columns and "face_focus_ratio_mean" in all_evo.columns
            unif_58 = uniform_border_baseline_pct(224, 0.58)
            unif_ref = (
                float(all_evo["uniform_bord_face_pct"].iloc[0])
                if has_face and "uniform_bord_face_pct" in all_evo.columns
                else unif_58
            )
            col_b = "cam_bord_face_pct_mean" if has_face else "cam_bord_pct_mean"

            fig, (ax_b, ax_r) = plt.subplots(1, 2, figsize=(13.6, 5.2))

            # Left panel: Border % vs exact uniform baseline (NOT misleading 55-81% band!)
            ax_b.axhline(
                unif_ref,
                color="#333333",
                linestyle=":",
                linewidth=1.7,
                label=f"Uniform Map Baseline ({unif_ref:.1f}%)",
            )
            ax_b.axhspan(0.0, unif_ref, color="#2ca02c", alpha=0.07, label="Face-Focused (< Uniform)")
            ax_b.axhspan(unif_ref, 100.0, color="#d62728", alpha=0.07, label="Border-Heavy (> Uniform)")

            # Right panel: Area-Normalized Facial Focus Ratio (C/B) vs Phase 1/2 (0.40x)
            ax_r.axhline(1.0, color="#333333", linestyle=":", linewidth=1.7, label="Uniform Map (1.00x)")
            ax_r.axhline(
                PHASE1_DIAGNOSTIC_WORST_FOCUS_RATIO,
                color="#d62728",
                linestyle="-.",
                linewidth=1.8,
                label=f"Phase 1/2 Border Overfit ({PHASE1_DIAGNOSTIC_WORST_FOCUS_RATIO:.2f}x = 83% bord)",
            )
            ax_r.axhspan(1.0, 2.4, color="#2ca02c", alpha=0.07)
            ax_r.axhspan(0.0, 1.0, color="#d62728", alpha=0.07)

            tags_order = list(dict.fromkeys(all_evo["model_tag"].astype(str).tolist()))
            tag_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2"]
            t_cmap = {t: tag_colors[i % len(tag_colors)] for i, t in enumerate(tags_order)}

            for (tag, stage), grp in all_evo.groupby(["model_tag", "stage"], sort=False):
                ys_b = [
                    float(grp[grp["layer"] == l][col_b].iloc[0])
                    if not grp[grp["layer"] == l].empty
                    else float("nan")
                    for l in layers
                ]
                if has_face:
                    ys_r = [
                        float(grp[grp["layer"] == l]["face_focus_ratio_mean"].iloc[0])
                        if not grp[grp["layer"] == l].empty
                        else float("nan")
                        for l in layers
                    ]
                else:
                    ys_r = [_focus_ratio_from_border_pct(v, unif_58) for v in ys_b]

                is_f = str(stage) == "frozen_before"
                short_tag = (
                    str(tag)
                    .replace("clip_vit_l14_full_gend_", "CLIP ")
                    .replace("dinov2_vit_l14_full_gend_", "DINOv2 ")
                    .replace("warping_to_latent", "w2l")
                    .replace("latent_to_warping", "l2w")
                )
                lbl = f"{short_tag} ({'Frozen' if is_f else 'GenD'})"
                ax_b.plot(
                    x,
                    ys_b,
                    marker="s" if is_f else "o",
                    linestyle="--" if is_f else "-",
                    linewidth=1.5 if is_f else 2.3,
                    alpha=0.65 if is_f else 0.98,
                    color=t_cmap[str(tag)],
                    label=lbl,
                )
                ax_r.plot(
                    x,
                    ys_r,
                    marker="s" if is_f else "o",
                    linestyle="--" if is_f else "-",
                    linewidth=1.5 if is_f else 2.3,
                    alpha=0.65 if is_f else 0.98,
                    color=t_cmap[str(tag)],
                    label=lbl,
                )

            box_lbl = "Face-Aligned Box" if has_face else "Legacy 58% Box (note: face_crop 1.3x)"
            ax_b.set_title(f"1. Patch-CAM Border % ({box_lbl})", fontsize=10.2, fontweight="bold")
            ax_b.set_xticks(x)
            ax_b.set_xticklabels([f"L{l}" for l in layers])
            ax_b.set_xlabel("Strategic ViT Layer Depth")
            ax_b.set_ylabel("Peripheral Border Energy CAM_bord_%")
            ax_b.set_ylim(20.0, 95.0)
            ax_b.text(
                0.02,
                0.96,
                f"Dotted line = Uniform map ({unif_ref:.1f}%)\nGreen < Uniform (face focus) | Red > Uniform (border)",
                transform=ax_b.transAxes,
                ha="left",
                va="top",
                fontsize=7.6,
                color="#333333",
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.9},
            )
            ax_b.grid(True, linestyle="--", alpha=0.35)

            ax_r.set_title("2. Area-Normalized Facial Focus Ratio (C/B)", fontsize=10.2, fontweight="bold")
            ax_r.set_xticks(x)
            ax_r.set_xticklabels([f"L{l}" for l in layers])
            ax_r.set_xlabel("Strategic ViT Layer Depth")
            ax_r.set_ylabel("Center / Border Energy Density Ratio (C/B)")
            ax_r.set_ylim(0.0, 2.2)
            ax_r.grid(True, linestyle="--", alpha=0.35)

            handles_r, labels_r = ax_r.get_legend_handles_labels()
            fig.legend(
                handles_r,
                labels_r,
                loc="lower center",
                ncol=4,
                fontsize=7.8,
                framealpha=0.95,
                bbox_to_anchor=(0.5, 0.01),
            )
            fig.suptitle(
                "Patch-CAM Spatial Evolution (L6 -> L24): Border Energy vs. Uniform & Facial Focus Ratio (C/B) vs. Phase 1/2",
                fontsize=11.0,
                fontweight="bold",
                y=0.98,
            )
            fig.tight_layout(rect=[0.0, 0.13, 1.0, 0.93])
            p3 = out_dir / "fig03_patch_cam_layer_evolution_border_energy.png"
            fig.savefig(p3, dpi=150)
            plt.close(fig)
            saved.append(p3)

    # ------------------------------------------------------------------
    # Fig 04: Honest Per-Generator D-EER (%) — Full 6/6 Models + Cross-Family Panel
    # ------------------------------------------------------------------
    per_gen = (
        paper_df[paper_df["comparison_scope"] == "per_generator"].copy()
        if not paper_df.empty
        else pd.DataFrame()
    )
    if not per_gen.empty:
        zoomed = per_gen[~per_gen["method"].astype(str).str.contains("DeiTFake")].copy()
        full_series: list[tuple[str, str, str]] = []
        partial_cf_series: list[tuple[str, str, str]] = []

        for (src, meth, bb), grp in zoomed.groupby(["source", "method", "backbone"], sort=False):
            n_cov = grp["generator"].nunique()
            if n_cov >= 5:
                full_series.append((str(src), str(meth), str(bb)))
            elif "cross_family" in str(meth):
                if "Val-Tuned" not in str(meth):
                    partial_cf_series.append((str(src), str(meth), str(bb)))

        has_cf_panel = len(partial_cf_series) > 0
        if has_cf_panel:
            fig, (ax_main, ax_cf) = plt.subplots(
                1, 2, figsize=(14.0, 5.8), gridspec_kw={"width_ratios": [2.35, 1.0]}
            )
        else:
            fig, ax_main = plt.subplots(figsize=(12.0, 5.6))
            ax_cf = None

        if full_series:
            x = np.arange(len(CANONICAL_GENERATORS))
            n_s = len(full_series)
            width = min(0.82 / max(1, n_s), 0.18)
            for idx_s, (src, meth, bb) in enumerate(full_series):
                sub = zoomed[(zoomed["source"] == src) & (zoomed["method"] == meth) & (zoomed["backbone"] == bb)]
                g_map = {str(r.generator): float(r.D_EER_pct) for r in sub.itertuples(index=False)}
                vals = [g_map.get(g, 0.0) for g in CANONICAL_GENERATORS]
                mask_present = [g in g_map for g in CANONICAL_GENERATORS]
                offset = (idx_s - (n_s - 1) / 2.0) * width
                is_paper = "BIOSIG" in src
                bars = ax_main.bar(
                    x + offset,
                    vals,
                    width=width * 0.90,
                    label=f"{_short_series_label(meth)} ({_short_series_label(bb)})",
                    alpha=0.88 if not is_paper else 0.72,
                    hatch="//" if is_paper else None,
                    edgecolor="#222222",
                    linewidth=0.6,
                )
                for bar, v, ok in zip(bars, vals, mask_present):
                    if ok:
                        ax_main.text(
                            bar.get_x() + bar.get_width() / 2.0,
                            v + 0.14,
                            f"{v:.2f}",
                            ha="center",
                            va="bottom",
                            fontsize=6.8,
                            rotation=90,
                        )
            max_main = float(zoomed[zoomed["method"].isin([m for _, m, _ in full_series])]["D_EER_pct"].max())
            ax_main.set_ylim(0.0, max(9.0, max_main * 1.22))
            ax_main.set_xticks(x)
            ax_main.set_xticklabels(list(CANONICAL_GENERATORS), fontsize=9.3)
            ax_main.set_ylabel("D-EER (%) — Lower is Better")
            ax_main.set_title("A. Full 6-Generator Models (Paper Zero-Shot vs. Step 2 Unseen)", fontsize=10.2, fontweight="bold")
            ax_main.grid(True, axis="y", linestyle="--", alpha=0.35)
            ax_main.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.12),
                ncol=2,
                fontsize=7.8,
                framealpha=0.95,
            )

        if has_cf_panel and ax_cf is not None:
            cf_labels = ["HyperReenact\n(w2l, n=300)", "4-Warp Pooled\n(l2w, n=1200)"]
            x_cf = np.arange(2)
            n_cf = len(partial_cf_series)
            w_cf = min(0.75 / max(1, n_cf), 0.24)
            cf_max = 2.0
            for idx_c, (src, meth, bb) in enumerate(partial_cf_series):
                sub = zoomed[(zoomed["source"] == src) & (zoomed["method"] == meth) & (zoomed["backbone"] == bb)]
                hr_val = float(sub[sub["generator"] == "HyperReenact"]["D_EER_pct"].iloc[0]) if not sub[sub["generator"] == "HyperReenact"].empty else 0.0
                l2w_val = _lookup_pooled_l2w_eer(data, src, meth, bb)
                vals_c = [hr_val, l2w_val if np.isfinite(l2w_val) else 0.0]
                cf_max = max(cf_max, max(vals_c))
                offset = (idx_c - (n_cf - 1) / 2.0) * w_cf
                short_l = f"{_short_series_label(meth.replace(' (cross_family)', ''))} ({_short_series_label(bb)})"
                bars_c = ax_cf.bar(
                    x_cf + offset,
                    vals_c,
                    width=w_cf * 0.90,
                    label=short_l,
                    alpha=0.90,
                    edgecolor="#222222",
                    linewidth=0.6,
                )
                for bar, v in zip(bars_c, vals_c):
                    ax_cf.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        v + 0.18,
                        f"{v:.2f}",
                        ha="center",
                        va="bottom",
                        fontsize=7.3,
                        rotation=90,
                    )
            ax_cf.set_ylim(0.0, max(12.5, cf_max * 1.22))
            ax_cf.set_xticks(x_cf)
            ax_cf.set_xticklabels(cf_labels, fontsize=8.8)
            ax_cf.set_title("B. Cross-Family GenD & Ensemble\n(Partial Coverage: 2 Folds)", fontsize=10.2, fontweight="bold")
            ax_cf.grid(True, axis="y", linestyle="--", alpha=0.35)
            ax_cf.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.14),
                ncol=1,
                fontsize=7.5,
                framealpha=0.95,
            )

        fig.suptitle(
            "Per-Generator Unseen D-EER (%): Effort (BIOSIG 2026) vs. Ours (Coverage Explicitly Separated)",
            fontsize=11.3,
            fontweight="bold",
            y=0.98,
        )
        fig.tight_layout(rect=[0.0, 0.08, 1.0, 0.93])
        p4 = out_dir / "fig04_per_generator_eer_vs_hqreenact_paper.png"
        fig.savefig(p4, dpi=150)
        plt.close(fig)
        saved.append(p4)

    return saved


# ==============================================================================
# 6. End-to-End Scoreboard Builder & CLI
# ==============================================================================


def build_final_scoreboard(
    output_dir: str | Path,
    config_path: str | Path | None = "configs/eval_cross_generator.yaml",
    step02_results_dir: str | Path | None = None,
    step03_results_dir: str | Path | None = None,
    ensemble_dir: str | Path | None = None,
    patch_cam_dir: str | Path | None = None,
    paired_ffhq_dir: str | Path | None = None,
    step06_dir: str | Path | None = None,
    save_plots: bool = True,
) -> dict[str, Any]:
    """Build all final CSV tables, Markdown report, and optional PNG charts."""
    cfg: dict[str, Any] = {}
    if config_path is not None:
        cp = Path(config_path)
        if not cp.is_absolute():
            cp = resolve_repo_root() / cp
        if cp.is_file():
            cfg = load_yaml_config(cp)

    paths_cfg = cfg.get("paths", {})
    paper_ref = cfg.get("paper_reference_hqreenact_biosig2026", DEFAULT_BIOSIG2026_PAPER_REF)

    s2_dir = step02_results_dir or paths_cfg.get("step02_results_root", "runs/step02_ojha_baselines/results")
    s3_dir = step03_results_dir or paths_cfg.get("step03_runs_root", "runs/step03_gend_training")
    base_45 = Path(paths_cfg.get("step04_05_runs_root", "runs/step04_05_final_evaluation"))
    ens_d = ensemble_dir or (base_45 / "ensemble")
    cam_d = patch_cam_dir or (base_45 / "patch_cam")
    ffhq_d = paired_ffhq_dir or (base_45 / "paired_ffhq")
    s6_d = step06_dir or (Path(paths_cfg.get("runs_root", "runs")) / "step06_ablations_and_external_eval")

    data = load_all_project_results(
        step02_results_dir=s2_dir,
        step03_results_dir=s3_dir,
        ensemble_dir=ens_d,
        patch_cam_dir=cam_d,
        paired_ffhq_dir=ffhq_d,
        step06_dir=s6_d,
    )

    master_df = build_master_scoreboard_df(data, paper_ref=paper_ref)
    paper_df = build_hqreenact_paper_comparison_df(data, paper_ref=paper_ref)
    deg_df = build_degradation_comparison_df(data)

    out_p = Path(output_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    p_master = out_p / "final_master_scoreboard.csv"
    p_paper = out_p / "final_vs_hqreenact_paper_comparison.csv"
    p_deg = out_p / "final_degradation_comparison.csv"
    p_md = out_p / "final_master_scoreboard.md"

    master_df.to_csv(p_master, index=False)
    paper_df.to_csv(p_paper, index=False)
    deg_df.to_csv(p_deg, index=False)

    saved_plots: list[Path] = []
    if save_plots:
        saved_plots = save_final_scoreboard_figures(
            out_dir=out_p,
            data=data,
            master_df=master_df,
            paper_df=paper_df,
            deg_df=deg_df,
            patch_cam_evo_df=data["patch_cam_evolution"],
            paper_ref=paper_ref,
        )

    md_text = render_final_scoreboard_markdown(
        data=data,
        master_df=master_df,
        paper_df=paper_df,
        deg_df=deg_df,
        patch_cam_evo_df=data["patch_cam_evolution"],
        patch_cam_sum_df=data["patch_cam_summary"],
        paired_comp_df=data["paired_comparison"],
        paired_status=data["paired_status"],
        paper_ref=paper_ref,
        saved_plots=saved_plots,
    )
    p_md.write_text(md_text, encoding="utf-8")

    return {
        "master_df": master_df,
        "paper_df": paper_df,
        "degradation_df": deg_df,
        "markdown_path": p_md,
        "plots": saved_plots,
        "artifacts": {
            "master_csv": p_master.as_posix(),
            "paper_comparison_csv": p_paper.as_posix(),
            "degradation_csv": p_deg.as_posix(),
            "scoreboard_md": p_md.as_posix(),
            "plots": [p.as_posix() for p in saved_plots],
        },
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 5: Build final cross-generator master scoreboard, tiered HQReenact BIOSIG 2026 comparison & figures."
    )
    parser.add_argument(
        "--config",
        default="configs/eval_cross_generator.yaml",
        help="Step 4-5 YAML configuration (default: configs/eval_cross_generator.yaml).",
    )
    parser.add_argument("--step02-results-dir", default=None, help="Step 2 Ojha results root.")
    parser.add_argument("--step03-results-dir", default=None, help="Step 3 GenD runs/results root.")
    parser.add_argument("--ensemble-dir", default=None, help="Step 4.1 ensemble output folder.")
    parser.add_argument("--patch-cam-dir", default=None, help="Step 4.2 Patch-CAM output folder.")
    parser.add_argument("--paired-ffhq-dir", default=None, help="Step 4.3 optional FFHQ paired folder.")
    parser.add_argument("--step06-dir", default=None, help="Optional Step 6 runs directory (BIOSIG & Tier 5 external).")
    parser.add_argument("--output-dir", default=None, help="Scoreboard destination directory.")
    parser.add_argument("--no-plots", action="store_true", help="Skip optional matplotlib PNG figures.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    cfg_p = Path(args.config)
    if not cfg_p.is_absolute():
        cfg_p = resolve_repo_root() / cfg_p
    cfg = load_yaml_config(cfg_p) if cfg_p.is_file() else {}
    out_dir = args.output_dir or (
        Path(cfg.get("paths", {}).get("step04_05_runs_root", "runs/step04_05_final_evaluation"))
        / "scoreboard"
    )

    res = build_final_scoreboard(
        output_dir=out_dir,
        config_path=args.config,
        step02_results_dir=args.step02_results_dir,
        step03_results_dir=args.step03_results_dir,
        ensemble_dir=args.ensemble_dir,
        patch_cam_dir=args.patch_cam_dir,
        paired_ffhq_dir=args.paired_ffhq_dir,
        step06_dir=args.step06_dir,
        save_plots=(not args.no_plots),
    )
    arts = res["artifacts"]
    print(f"[Step 5 OK] Built final cross-generator scoreboard & tiered HQReenact BIOSIG 2026 benchmark -> {out_dir}")
    print(f"  - Master scoreboard CSV : {arts['master_csv']} ({len(res['master_df'])} rows)")
    print(f"  - Paper comparison CSV  : {arts['paper_comparison_csv']} ({len(res['paper_df'])} rows)")
    print(f"  - Degradation CSV       : {arts['degradation_csv']} ({len(res['degradation_df'])} rows)")
    print(f"  - Markdown report       : {arts['scoreboard_md']}")
    if res["plots"]:
        print(f"  - Saved PNG figures     : {[p.name for p in res['plots']]}")


if __name__ == "__main__":
    main()
