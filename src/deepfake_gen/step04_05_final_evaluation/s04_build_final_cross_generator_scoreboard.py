"""Step 5 — Final Master Cross-Generator Scoreboard, HQReenact BIOSIG 2026 Benchmark & Figures.

================================================================================
PURPOSE IN THE CROSS-GENERATOR PIPELINE (STEPS 4 & 5)
================================================================================
Aggregates ALL synced results across the entire project into a defense-ready
publication package under ``runs/step04_05_final_evaluation/scoreboard/``:

  1. **Master Cross-Generator Scoreboard (``final_master_scoreboard.csv``):**
     Unifies Step 2 Ojha baselines (Linear Probe & Best Cosine k-NN), Step 3
     GenD LN-Tuning (``Setup 3 LN+CE`` & ``Setup 4 Full GenD`` across ``CLIP``
     and ``DINOv2``), and Step 4 Zero-Cost Probability Ensembles (``50/50`` &
     ``Val-Tuned``) across ``one_to_five``, ``nested_loao``, and ``cross_family``.
  2. **Direct Benchmark vs. Original HQReenact Paper (``final_vs_hqreenact_paper_comparison.csv``):**
     Compares overall AND per-generator (``DaGAN, HyperReenact, LIA, MCNet, MRFA,
     TPSMM``) D-EER (%) verbatim against ``Facereenactment_Dataset.pdf`` (BIOSIG 2026):
       - Intra-dataset Exp 2 (``OpenCLIP+SVC 0.19%``, ``DINOv2+SVC 0.03%``)
       - Cross-dataset ``DF40 -> HQReenact`` (``OpenCLIP+SVC 4.60%``, ``DINOv2+SVC 22.73%``)
       - Cross-dataset ``DFF -> HQReenact`` (``14.09% / 45.17%``) & ``DF40+DFF`` (``6.53% / 29.73%``)
       - Zero-shot SOTA ``Effort (ICML 2025)`` (``4.15%–7.07%``, mean ``5.03%``) &
         ``DeiTFake (2026)`` (``38.24%–47.13%``, mean ``40.85%``)
     Includes an explicit **Methodological Protocol Comparison Note** detailing
     GPEN1024-upscaled vs. non-upscaled 256x256 zero-leakage unseen-generator splits.
  3. **GenD Sec. 4.6 Degradation Robustness (``final_degradation_comparison.csv``):**
     Compares Frozen Ojha vs. GenD LN-Tuned vs. GenD Ensemble across Gaussian
     blur, JPEG compression, and downscale-upscale resize under frozen clean ``thr_val``.
  4. **Strategic Multi-Layer Patch-CAM Proof (``L6 -> L12 -> L18 -> L24``):**
     Integrates ``CAM_bord_%`` and ``Attn_bord_%`` layer evolution (Frozen Before
     vs. GenD After vs. Phase 2 ``55-81%`` background-border baseline).
  5. **Defense-Ready Report & Figures:**
     - ``final_master_scoreboard.md``
     - ``fig01_cross_generator_comparison.png``
     - ``fig02_degradation_robustness_curves.png`` (GenD Fig. 5 multi-panel)
     - ``fig03_patch_cam_layer_evolution_border_energy.png``
     - ``fig04_per_generator_eer_vs_hqreenact_paper.png``

================================================================================
WHERE TO RUN (LOCAL CPU vs. GOOGLE COLAB PRO)
================================================================================
- **LOCAL LINUX CPU:** Runs in ~1 second directly on your synced Drive CSVs
  (zero GPU / zero PyTorch required!).
- **GOOGLE COLAB PRO:** Automatically executed as Step 5.4 at the end of
  ``colab/04_step04_05_ensemble_patchcam_and_scoreboard.ipynb`` (where
  ``matplotlib`` is preinstalled to render all high-DPI PNG figures).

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

from deepfake_gen.utils.io import load_yaml_config, resolve_repo_root

CANONICAL_GENERATORS: tuple[str, ...] = (
    "DaGAN",
    "HyperReenact",
    "LIA",
    "MCNet",
    "MRFA",
    "TPSMM",
)

# Default fallback BIOSIG 2026 numbers (mirrors configs/eval_cross_generator.yaml verbatim).
DEFAULT_BIOSIG2026_PAPER_REF: dict[str, Any] = {
    "citation": "HQReenact Face Reenactment Dataset Paper (BIOSIG 2026, Facereenactment_Dataset.pdf)",
    "metric": "D_EER_pct",
    "dataset_protocol_note": (
        "The original BIOSIG 2026 paper evaluates on GPEN1024-upscaled HQReenact images in "
        "(a) intra-dataset splits where all 6 reenactment generators appear in training (Tables 2-3 Exp 2), "
        "(b) cross-dataset transfer from DF40 / DFF into HQReenact (Tables 2-3 Exp 5/7/10), and "
        "(c) zero-shot pre-trained SOTA detectors (Effort ICML 2025 Fig. 4, DeiTFake 2026 Fig. 5). "
        "By contrast, our study operates on stricter non-upscaled 256x256 PNGs (not_upscaled/) "
        "with connected-component zero source/target FFHQ subject leakage across unseen-generator "
        "1->5, Nested LOAO, and Cross-Family splits plus GenD Sec. 4.6 degradation stress tests."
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
            "openclip_rf_1000t": 11.31,
            "openclip_svc": 4.60,
            "dinov2_rf_1000t": 25.48,
            "dinov2_svc": 22.73,
        },
        "dff_to_hqreenact": {
            "openclip_svc": 14.09,
            "dinov2_svc": 45.17,
        },
        "df40_dff_to_hqreenact": {
            "openclip_svc": 6.53,
            "dinov2_svc": 29.73,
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
# 1. Safe CSV Discovery & Aggregation Helpers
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


def _safe_mean(df: pd.DataFrame, col: str) -> float:
    if df.empty or col not in df.columns or df[col].dropna().empty:
        return float("nan")
    return float(df[col].astype(float).mean())


def _safe_std(df: pd.DataFrame, col: str) -> float:
    if df.empty or col not in df.columns or df[col].dropna().empty:
        return float("nan")
    return float(df[col].astype(float).std(ddof=0))


def _filter_unseen(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "is_unseen" not in df.columns:
        return df
    mask = df["is_unseen"].astype(str).str.lower().isin({"true", "1"})
    return df[mask] if mask.any() else df


def _fmt(val: Any, digits: int = 2) -> str:
    try:
        f = float(val)
        if not np.isfinite(f):
            return "-"
        return f"{f:.{digits}f}"
    except (TypeError, ValueError):
        return "-"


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
) -> dict[str, Any]:
    """Discover and load all available CSV/JSON artifacts from Steps 2, 3, and 4."""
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

    ens_test = _dedup_latest(
        _read_concat_csvs(ensemble_dir, "ensemble_test_results.csv"),
        ["model_name", "backbone", "ablation", "protocol", "fold_name", "test_attack", "degradation"],
    )
    ens_deg = _dedup_latest(
        _read_concat_csvs(ensemble_dir, "ensemble_degradation_robustness.csv"),
        ["model_name", "backbone", "ablation", "protocol", "fold_name", "degradation"],
    )

    cam_evo = _read_concat_csvs(patch_cam_dir, "patch_cam_layer_evolution.csv")
    cam_sum = _read_concat_csvs(patch_cam_dir, "patch_cam_summary.csv")
    paired_comp = _read_concat_csvs(paired_ffhq_dir, "paired_vs_unpaired_comparison.csv")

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
        "ensemble_test": ens_test,
        "ensemble_degradation": ens_deg,
        "patch_cam_evolution": cam_evo,
        "patch_cam_summary": cam_sum,
        "paired_comparison": paired_comp,
        "paired_status": paired_status,
    }


# ==============================================================================
# 3. Table Builders (Master Scoreboard, BIOSIG 2026 Comparison, Degradations)
# ==============================================================================


def build_master_scoreboard_df(
    data: dict[str, Any],
    paper_ref: dict[str, Any],
) -> pd.DataFrame:
    """Build unified Step 2 -> Step 3 -> Step 4 master scoreboard across all protocols."""
    effort_mean = float(
        paper_ref.get("sota_per_generator_eer_pct", {})
        .get("effort_icml2025", {})
        .get("mean", 5.03)
    )
    rows: list[dict[str, Any]] = []

    def _append_summary(
        stage: str,
        method: str,
        backbone: str,
        protocol: str,
        fold_scope: str,
        df_slice: pd.DataFrame,
    ) -> None:
        if df_slice.empty:
            return
        eer_m = _safe_mean(df_slice, "D_EER_pct")
        rows.append(
            {
                "stage": stage,
                "method": method,
                "backbone": backbone,
                "protocol": protocol,
                "fold_scope": fold_scope,
                "n_eval_rows": int(len(df_slice)),
                "AUROC_mean": _safe_mean(df_slice, "AUROC"),
                "AUROC_std": _safe_std(df_slice, "AUROC"),
                "AP_mean": _safe_mean(df_slice, "AP"),
                "D_EER_pct_mean": eer_m,
                "Err_pct_mean": _safe_mean(df_slice, "Err_pct"),
                "FPR_pct_mean": _safe_mean(df_slice, "FPR_pct"),
                "FNR_pct_mean": _safe_mean(df_slice, "FNR_pct"),
                "delta_D_EER_vs_effort_pct": (eer_m - effort_mean) if np.isfinite(eer_m) else float("nan"),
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
            _append_summary("Step 2 Ojha", "Setup 1: Ojha LP", str(bb), proto_key, "all_unseen_folds", lp_df)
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
                )

    # 2) Step 3 GenD Models (overall per protocol + individual cross_family folds for clarity!)
    s3_unseen = _filter_unseen(data["step03_test"])
    if not s3_unseen.empty:
        for (proto, bb, abl), grp in s3_unseen.groupby(["protocol", "backbone", "ablation"], sort=True):
            setup_lbl = str(grp["setup"].iloc[0]) if "setup" in grp.columns else f"Step 3 GenD ({abl})"
            _append_summary("Step 3 GenD", setup_lbl, str(bb), str(proto), "all_unseen_folds", grp)
            if str(proto) == "cross_family":
                for fld, f_grp in grp.groupby("fold_name", sort=True):
                    _append_summary("Step 3 GenD (Fold)", setup_lbl, str(bb), str(proto), str(fld), f_grp)

    # 3) Step 4 GenD Probability Ensembles (50/50 & Val-Tuned)
    ens_unseen = _filter_unseen(data["ensemble_test"])
    if not ens_unseen.empty:
        ens_only = ens_unseen[ens_unseen["model_name"].astype(str).str.startswith("gend_ensemble")]
        for (proto, bb, mname), grp in ens_only.groupby(["protocol", "backbone", "model_name"], sort=True):
            setup_lbl = str(grp["setup"].iloc[0]) if "setup" in grp.columns else str(mname)
            _append_summary("Step 4 Ensemble", setup_lbl, str(bb), str(proto), "all_unseen_folds", grp)
            if str(proto) == "cross_family":
                for fld, f_grp in grp.groupby("fold_name", sort=True):
                    _append_summary("Step 4 Ensemble (Fold)", setup_lbl, str(bb), str(proto), str(fld), f_grp)

    cols = [
        "stage",
        "method",
        "backbone",
        "protocol",
        "fold_scope",
        "n_eval_rows",
        "AUROC_mean",
        "AUROC_std",
        "AP_mean",
        "D_EER_pct_mean",
        "Err_pct_mean",
        "FPR_pct_mean",
        "FNR_pct_mean",
        "delta_D_EER_vs_effort_pct",
    ]
    return pd.DataFrame(rows, columns=cols)


def build_hqreenact_paper_comparison_df(
    data: dict[str, Any],
    paper_ref: dict[str, Any],
) -> pd.DataFrame:
    """Build direct D-EER (%) comparison against verbatim BIOSIG 2026 HQReenact paper tables."""
    rows: list[dict[str, Any]] = []
    effort_dict = paper_ref.get("sota_per_generator_eer_pct", {}).get("effort_icml2025", {})
    deit_dict = paper_ref.get("sota_per_generator_eer_pct", {}).get("deitfake_2026", {})
    effort_mean = float(effort_dict.get("mean", 5.03))

    def _add_overall(
        source: str,
        method: str,
        backbone: str,
        eval_regime: str,
        resolution_protocol: str,
        eer_pct: float,
        auroc: float = float("nan"),
        fnr_pct: float = float("nan"),
    ) -> None:
        rows.append(
            {
                "comparison_scope": "overall",
                "generator": "ALL_MEAN",
                "source": source,
                "method": method,
                "backbone": backbone,
                "eval_regime": eval_regime,
                "resolution_protocol": resolution_protocol,
                "D_EER_pct": float(eer_pct),
                "AUROC": float(auroc),
                "FNR_pct": float(fnr_pct),
                "delta_D_EER_vs_effort_pct": float(eer_pct) - effort_mean if np.isfinite(eer_pct) else float("nan"),
            }
        )

    # --- A. Verbatim BIOSIG 2026 Overall Benchmarks ---
    intra = paper_ref.get("intra_dataset_exp2", {})
    if intra:
        _add_overall("BIOSIG 2026 Paper (Tab. 2 Exp 2)", "OpenCLIP + RF (1000T)", "OpenCLIP", "Intra-dataset (all 6 seen)", "GPEN1024-upscaled", intra.get("openclip_rf_1000t", 1.39))
        _add_overall("BIOSIG 2026 Paper (Tab. 2 Exp 2)", "OpenCLIP + SVC", "OpenCLIP", "Intra-dataset (all 6 seen)", "GPEN1024-upscaled", intra.get("openclip_svc", 0.19))
        _add_overall("BIOSIG 2026 Paper (Tab. 3 Exp 2)", "DINOv2 + RF (1000T)", "DINOv2", "Intra-dataset (all 6 seen)", "GPEN1024-upscaled", intra.get("dinov2_rf_1000t", 0.77))
        _add_overall("BIOSIG 2026 Paper (Tab. 3 Exp 2)", "DINOv2 + SVC", "DINOv2", "Intra-dataset (all 6 seen)", "GPEN1024-upscaled", intra.get("dinov2_svc", 0.03))

    cross_ds = paper_ref.get("cross_dataset_to_hqreenact", {})
    df40 = cross_ds.get("df40_to_hqreenact", {})
    dff = cross_ds.get("dff_to_hqreenact", {})
    both = cross_ds.get("df40_dff_to_hqreenact", {})
    if df40:
        _add_overall("BIOSIG 2026 Paper (Tab. 2 Exp 5)", "DF40 -> HQReenact OpenCLIP + SVC", "OpenCLIP", "Cross-dataset external", "GPEN1024-upscaled", df40.get("openclip_svc", 4.60))
        _add_overall("BIOSIG 2026 Paper (Tab. 3 Exp 5)", "DF40 -> HQReenact DINOv2 + SVC", "DINOv2", "Cross-dataset external", "GPEN1024-upscaled", df40.get("dinov2_svc", 22.73))
    if dff:
        _add_overall("BIOSIG 2026 Paper (Tab. 2 Exp 7)", "DFF -> HQReenact OpenCLIP + SVC", "OpenCLIP", "Cross-dataset external", "GPEN1024-upscaled", dff.get("openclip_svc", 14.09))
        _add_overall("BIOSIG 2026 Paper (Tab. 3 Exp 7)", "DFF -> HQReenact DINOv2 + SVC", "DINOv2", "Cross-dataset external", "GPEN1024-upscaled", dff.get("dinov2_svc", 45.17))
    if both:
        _add_overall("BIOSIG 2026 Paper (Tab. 2 Exp 10)", "DF40+DFF -> HQReenact OpenCLIP + SVC", "OpenCLIP", "Cross-dataset external", "GPEN1024-upscaled", both.get("openclip_svc", 6.53))
        _add_overall("BIOSIG 2026 Paper (Tab. 3 Exp 10)", "DF40+DFF -> HQReenact DINOv2 + SVC", "DINOv2", "Cross-dataset external", "GPEN1024-upscaled", both.get("dinov2_svc", 29.73))

    if effort_dict:
        _add_overall("BIOSIG 2026 Paper (Fig. 4 SOTA)", "Effort (ICML 2025)", "CLIP-SVD", "Zero-shot SOTA (6-gen mean)", "GPEN1024-upscaled", effort_dict.get("mean", 5.03))
    if deit_dict:
        _add_overall("BIOSIG 2026 Paper (Fig. 5 SOTA)", "DeiTFake (2026)", "DeiT", "Zero-shot SOTA (6-gen mean)", "GPEN1024-upscaled", deit_dict.get("mean", 40.85))

    # --- B. Our Models (Overall Unseen Cross-Generator Mean) ---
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
                    "Ours (Step 2 Ojha)",
                    "Ojha Linear Probe",
                    str(bb),
                    proto_label,
                    "not_upscaled 256x256 (0-leak)",
                    _safe_mean(lp, "D_EER_pct"),
                    _safe_mean(lp, "AUROC"),
                    _safe_mean(lp, "FNR_pct"),
                )
            bk = _select_best_knn_classifier(grp)
            if bk:
                knn = grp[grp["classifier"].astype(str) == bk]
                _add_overall(
                    "Ours (Step 2 Ojha)",
                    f"Ojha {bk}",
                    str(bb),
                    proto_label,
                    "not_upscaled 256x256 (0-leak)",
                    _safe_mean(knn, "D_EER_pct"),
                    _safe_mean(knn, "AUROC"),
                    _safe_mean(knn, "FNR_pct"),
                )

    s3_unseen = _filter_unseen(data["step03_test"])
    if not s3_unseen.empty:
        for (proto, bb, abl), grp in s3_unseen.groupby(["protocol", "backbone", "ablation"], sort=True):
            setup = str(grp["setup"].iloc[0]) if "setup" in grp.columns else f"GenD ({abl})"
            _add_overall(
                "Ours (Step 3 GenD)",
                setup,
                str(bb),
                f"{proto} (Unseen Mean)",
                "not_upscaled 256x256 (0-leak)",
                _safe_mean(grp, "D_EER_pct"),
                _safe_mean(grp, "AUROC"),
                _safe_mean(grp, "FNR_pct"),
            )

    ens_unseen = _filter_unseen(data["ensemble_test"])
    if not ens_unseen.empty:
        ens_only = ens_unseen[ens_unseen["model_name"].astype(str).str.startswith("gend_ensemble")]
        for (proto, bb, mname), grp in ens_only.groupby(["protocol", "backbone", "model_name"], sort=True):
            setup = str(grp["setup"].iloc[0]) if "setup" in grp.columns else str(mname)
            _add_overall(
                "Ours (Step 4 Ensemble)",
                setup,
                str(bb),
                f"{proto} (Unseen Mean)",
                "not_upscaled 256x256 (0-leak)",
                _safe_mean(grp, "D_EER_pct"),
                _safe_mean(grp, "AUROC"),
                _safe_mean(grp, "FNR_pct"),
            )

    # --- C. Per-Generator 6-Attack D-EER (%) Comparison vs Effort & DeiTFake ---
    def _add_per_gen(
        generator: str,
        source: str,
        method: str,
        backbone: str,
        eval_regime: str,
        resolution_protocol: str,
        eer_pct: float,
        auroc: float = float("nan"),
        fnr_pct: float = float("nan"),
    ) -> None:
        ref_eff = float(effort_dict.get(generator, effort_mean))
        rows.append(
            {
                "comparison_scope": "per_generator",
                "generator": generator,
                "source": source,
                "method": method,
                "backbone": backbone,
                "eval_regime": eval_regime,
                "resolution_protocol": resolution_protocol,
                "D_EER_pct": float(eer_pct),
                "AUROC": float(auroc),
                "FNR_pct": float(fnr_pct),
                "delta_D_EER_vs_effort_pct": float(eer_pct) - ref_eff if np.isfinite(eer_pct) else float("nan"),
            }
        )

    for gen in CANONICAL_GENERATORS:
        if gen in effort_dict:
            _add_per_gen(gen, "BIOSIG 2026 Paper (Fig. 4)", "Effort (ICML 2025)", "CLIP-SVD", "Zero-shot SOTA", "GPEN1024-upscaled", float(effort_dict[gen]))
        if gen in deit_dict:
            _add_per_gen(gen, "BIOSIG 2026 Paper (Fig. 5)", "DeiTFake (2026)", "DeiT", "Zero-shot SOTA", "GPEN1024-upscaled", float(deit_dict[gen]))

    # Step 2 Nested LOAO per-generator unseen D-EER (%)
    s2_loao = data["step02_nested_loao"]
    if not s2_loao.empty and "test_attack" in s2_loao.columns:
        for bb, grp in s2_loao.groupby("backbone", sort=True):
            lp = grp[grp["classifier"].astype(str) == "linear_probe"]
            for gen in CANONICAL_GENERATORS:
                sub = lp[lp["test_attack"].astype(str) == gen]
                if not sub.empty:
                    _add_per_gen(
                        gen,
                        "Ours (Step 2 Ojha)",
                        "Ojha Linear Probe (Nested LOAO)",
                        str(bb),
                        "Nested LOAO unseen",
                        "not_upscaled 256x256 (0-leak)",
                        _safe_mean(sub, "D_EER_pct"),
                        _safe_mean(sub, "AUROC"),
                        _safe_mean(sub, "FNR_pct"),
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
                        gen,
                        "Ours (Step 2 Ojha)",
                        "Ojha Linear Probe (1->5 Unseen)",
                        str(bb),
                        "1->5 unseen mean",
                        "not_upscaled 256x256 (0-leak)",
                        _safe_mean(sub, "D_EER_pct"),
                        _safe_mean(sub, "AUROC"),
                        _safe_mean(sub, "FNR_pct"),
                    )

    # Step 3 GenD per-generator rows (single-attack test_attack matches, e.g. HyperReenact or Nested LOAO)
    if not s3_unseen.empty and "test_attack" in s3_unseen.columns:
        for (proto, bb, abl), grp in s3_unseen.groupby(["protocol", "backbone", "ablation"], sort=True):
            setup = str(grp["setup"].iloc[0]) if "setup" in grp.columns else f"GenD ({abl})"
            for gen in CANONICAL_GENERATORS:
                sub = grp[grp["test_attack"].astype(str) == gen]
                if not sub.empty:
                    _add_per_gen(
                        gen,
                        "Ours (Step 3 GenD)",
                        f"{setup} ({proto})",
                        str(bb),
                        f"{proto} unseen",
                        "not_upscaled 256x256 (0-leak)",
                        _safe_mean(sub, "D_EER_pct"),
                        _safe_mean(sub, "AUROC"),
                        _safe_mean(sub, "FNR_pct"),
                    )

    # Step 4 Ensemble per-generator rows
    if not ens_unseen.empty and "test_attack" in ens_unseen.columns:
        ens_only = ens_unseen[ens_unseen["model_name"].astype(str).str.startswith("gend_ensemble")]
        for (proto, bb, mname), grp in ens_only.groupby(["protocol", "backbone", "model_name"], sort=True):
            setup = str(grp["setup"].iloc[0]) if "setup" in grp.columns else str(mname)
            for gen in CANONICAL_GENERATORS:
                sub = grp[grp["test_attack"].astype(str) == gen]
                if not sub.empty:
                    _add_per_gen(
                        gen,
                        "Ours (Step 4 Ensemble)",
                        f"{setup} ({proto})",
                        str(bb),
                        f"{proto} unseen",
                        "not_upscaled 256x256 (0-leak)",
                        _safe_mean(sub, "D_EER_pct"),
                        _safe_mean(sub, "AUROC"),
                        _safe_mean(sub, "FNR_pct"),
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


# ==============================================================================
# 4. Defense-Ready Markdown Report Renderer
# ==============================================================================


def render_final_scoreboard_markdown(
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
    """Render publication-grade Markdown final report with all tables and framing notes."""
    lines: list[str] = [
        "# Final Cross-Generator Deepfake Detection Scoreboard (HQReenact)",
        "",
        "Comprehensive synthesis across **Step 2 (Ojha UniversalFakeDetect Frozen ViT-L/14)**, "
        "**Step 3 (GenD LayerNorm-Only PEFT ~0.03% + L2 Alignment & Uniformity)**, "
        "**Step 4 (Zero-Cost CLIP + DINOv2 Probability Ensembling & Optional FFHQ Pairing)**, "
        "**Step 5 (Strategic Multi-Layer `L6 -> L12 -> L18 -> L24` Face Patch-CAM Proof)**, and "
        "**Original HQReenact Paper Benchmarks (BIOSIG 2026)**.",
        "",
        "## 1. Master Cross-Generator Scoreboard (Unseen Generators, Frozen Clean `thr_val`)",
        "",
    ]

    if master_df.empty:
        lines.append("_No Step 2 / Step 3 / Step 4 result CSVs found yet._")
    else:
        lines.extend(
            [
                "| Stage | Method | Backbone | Protocol | Scope | Unseen AUROC | AP | D-EER (%) | Δ vs Effort (5.03%) | Err (%) | FPR (%) | FNR (%) |",
                "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in master_df.itertuples(index=False):
            delta_str = (
                f"{float(r.delta_D_EER_vs_effort_pct):+.2f}%"
                if np.isfinite(r.delta_D_EER_vs_effort_pct)
                else "-"
            )
            lines.append(
                f"| {r.stage} | **{r.method}** | `{r.backbone}` | `{r.protocol}` | `{r.fold_scope}` | "
                f"{_fmt(r.AUROC_mean, 4)} | {_fmt(r.AP_mean, 4)} | {_fmt(r.D_EER_pct_mean, 2)} | "
                f"{delta_str} | {_fmt(r.Err_pct_mean, 2)} | {_fmt(r.FPR_pct_mean, 2)} | {_fmt(r.FNR_pct_mean, 2)} |"
            )

    # --- Section 2: Direct Comparison vs Original HQReenact BIOSIG 2026 Paper ---
    lines.extend(
        [
            "",
            "## 2. Direct Comparison vs. Original HQReenact Paper (BIOSIG 2026 — `Facereenactment_Dataset.pdf`)",
            "",
            "### 2.1 Overall D-EER (%) Benchmark (Lower is Better)",
            "",
            "| Source | Method | Backbone | Evaluation Regime | Resolution / Split | D-EER (%) | Δ vs Effort (5.03%) | Unseen AUROC |",
            "| --- | --- | --- | --- | --- | ---: | ---: | ---: |",
        ]
    )
    overall_paper = paper_df[paper_df["comparison_scope"] == "overall"] if not paper_df.empty else pd.DataFrame()
    for r in overall_paper.itertuples(index=False):
        delta_s = (
            f"{float(r.delta_D_EER_vs_effort_pct):+.2f}%"
            if np.isfinite(r.delta_D_EER_vs_effort_pct)
            else "-"
        )
        lines.append(
            f"| {r.source} | **{r.method}** | `{r.backbone}` | {r.eval_regime} | {r.resolution_protocol} | "
            f"**{_fmt(r.D_EER_pct, 2)}** | {delta_s} | {_fmt(r.AUROC, 4)} |"
        )

    # Per-generator 6-attack pivot table
    per_gen = paper_df[paper_df["comparison_scope"] == "per_generator"] if not paper_df.empty else pd.DataFrame()
    if not per_gen.empty:
        lines.extend(
            [
                "",
                "### 2.2 Per-Generator D-EER (%) Breakdown Across All 6 HQReenact Generators",
                "",
                "| Source | Method | Backbone | DaGAN | HyperReenact | LIA | MCNet | MRFA | TPSMM | Mean D-EER (%) |",
                "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for (src, meth, bb), grp in per_gen.groupby(["source", "method", "backbone"], sort=False):
            g_map = {str(r.generator): float(r.D_EER_pct) for r in grp.itertuples(index=False)}
            vals = [g_map.get(g, float("nan")) for g in CANONICAL_GENERATORS]
            finite_vals = [v for v in vals if np.isfinite(v)]
            mean_v = float(np.mean(finite_vals)) if finite_vals else float("nan")
            cells = " | ".join(_fmt(v, 2) for v in vals)
            lines.append(f"| {src} | **{meth}** | `{bb}` | {cells} | **{_fmt(mean_v, 2)}** |")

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

    # --- Section 3: GenD Sec. 4.6 Degradation Robustness ---
    lines.extend(
        [
            "",
            "## 3. GenD Sec. 4.6 Degradation Robustness (Frozen Clean `thr_val`)",
            "",
        ]
    )
    if deg_df.empty:
        lines.append("_No degradation evaluation CSVs found yet._")
    else:
        lines.extend(
            [
                "| Degradation | Stage | Model Series | Protocol | AUROC | D-EER (%) | Err (%) | FPR (%) | FNR (%) |",
                "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        deg_order = list(dict.fromkeys(deg_df["degradation"].astype(str).tolist()))
        for deg in deg_order:
            sub = deg_df[deg_df["degradation"].astype(str) == deg]
            for r in sub.itertuples(index=False):
                lines.append(
                    f"| `{r.degradation}` | {r.stage} | **{r.series}** | `{r.protocol}` | "
                    f"{_fmt(r.AUROC_mean, 4)} | {_fmt(r.D_EER_pct_mean, 2)} | "
                    f"{_fmt(r.Err_pct_mean, 2)} | {_fmt(r.FPR_pct_mean, 2)} | {_fmt(r.FNR_pct_mean, 2)} |"
                )

    # --- Section 4: Multi-Layer Face Patch-CAM Evolution (L6 -> L12 -> L18 -> L24) ---
    lines.extend(
        [
            "",
            "## 4. Strategic Multi-Layer Face Patch-CAM Evolution (`L6 -> L12 -> L18 -> L24`, Phase 2 Baseline: `55–81%`)",
            "",
        ]
    )
    if patch_cam_evo_df.empty:
        lines.append(
            "_Patch-CAM diagnostics not yet executed. Run `s02_patch_cam_border_diagnostics.py` "
            "(or Colab Cell 4 in `colab/04_step04_05_ensemble_patchcam_and_scoreboard.ipynb`) to populate "
            "face-overlay heatmaps and `L6 -> L12 -> L18 -> L24` `CAM_bord_%` evolution._"
        )
    else:
        all_evo = patch_cam_evo_df[patch_cam_evo_df["attack"].astype(str) == "ALL"]
        layers = sorted({int(l) for l in all_evo["layer"].tolist()})
        header_l = " | ".join(f"L{l} CAM_bord (%)" for l in layers)
        sep_l = " | ".join("---:" for _ in layers)
        lines.extend(
            [
                f"| Model Tag | Stage | Backbone | {header_l} | Final L{layers[-1]} Attn_bord (%) |",
                f"| --- | --- | --- | {sep_l} | ---: |",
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
            lines.append(f"| `{tag}` | {stage_disp} | `{bb}` | {' | '.join(l_vals)} | {attn_last} |")

        if not patch_cam_sum_df.empty:
            lines.extend(["", "**Quantitative Border-Energy Reduction Summary (vs. Phase 2 `55–81%` background-overfitting baseline):**", ""])
            for r in patch_cam_sum_df.itertuples(index=False):
                lines.append(
                    f"- `{r.model_tag}`: final `CAM_bord_% = {_fmt(r.final_cam_bord_pct_mean, 2)}%` "
                    f"(Δ vs Frozen same-head = `{float(r.delta_gend_vs_frozen_final_pct):+.2f}%`, "
                    f"Δ depth `L_last - L_first` = `{float(r.delta_depth_gend_Llast_minus_Lfirst_pct):+.2f}%`, "
                    f"Δ vs Phase 2 mid 68% = `{float(r.delta_vs_phase2_mid68_pct):+.2f}%`)."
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
# 5. Publication Figures (4 Matplotlib Charts, Gracefully Guarded)
# ==============================================================================


def save_final_scoreboard_figures(
    out_dir: Path,
    master_df: pd.DataFrame,
    paper_df: pd.DataFrame,
    deg_df: pd.DataFrame,
    patch_cam_evo_df: pd.DataFrame,
    paper_ref: dict[str, Any],
) -> list[Path]:
    """Generate 4 publication figures when ``matplotlib`` is installed."""
    try:
        import matplotlib  # type: ignore[import-not-found]

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore[import-not-found]
    except ImportError:
        print("[Step 5 INFO] matplotlib not installed; skipping PNG figure generation.")
        return []

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # --- Fig 01: Overall Cross-Generator D-EER (%) Comparison vs BIOSIG 2026 Paper ---
    overall = paper_df[paper_df["comparison_scope"] == "overall"].copy() if not paper_df.empty else pd.DataFrame()
    if not overall.empty:
        # Keep representative cross-dataset / zero-shot / unseen models (skip extreme 40%+ DeiTFake distortion if desired, or plot all capped clearly)
        sel = overall[
            overall["source"].str.contains("Ours|Fig\\. 4|Exp 5", regex=True)
        ].copy()
        if not sel.empty:
            labels = [
                f"{r.method}\n({r.backbone}, {r.eval_regime.split('(')[0].strip()})"
                for r in sel.itertuples(index=False)
            ]
            eers = [float(r.D_EER_pct) for r in sel.itertuples(index=False)]
            colors = [
                "#7f7f7f"
                if "BIOSIG" in str(r.source)
                else ("#1f77b4" if "Step 2" in str(r.source) else ("#2ca02c" if "Step 3" in str(r.source) else "#ff7f0e"))
                for r in sel.itertuples(index=False)
            ]
            fig, ax = plt.subplots(figsize=(11.5, max(4.5, 0.48 * len(labels) + 1.5)))
            y_pos = np.arange(len(labels))
            bars = ax.barh(y_pos, eers, color=colors, edgecolor="black", alpha=0.88)
            ax.invert_yaxis()
            ax.set_yticks(y_pos)
            ax.set_yticklabels(labels, fontsize=8.5)
            ax.set_xlabel("Detection Equal Error Rate — D-EER (%) (Lower is Better)")
            ax.set_title("Overall Cross-Generator D-EER (%): BIOSIG 2026 Benchmarks vs. Ours (Steps 2–4)", fontweight="bold")
            effort_ref = float(
                paper_ref.get("sota_per_generator_eer_pct", {}).get("effort_icml2025", {}).get("mean", 5.03)
            )
            ax.axvline(effort_ref, color="#d62728", linestyle="--", linewidth=1.6, label=f"Effort ICML 2025 Mean ({effort_ref:.2f}%)")
            for bar, v in zip(bars, eers):
                ax.text(v + 0.25, bar.get_y() + bar.get_height() / 2.0, f"{v:.2f}%", va="center", fontsize=8)
            ax.grid(True, axis="x", linestyle="--", alpha=0.35)
            ax.legend(fontsize=8.5)
            fig.tight_layout()
            p1 = out_dir / "fig01_cross_generator_comparison.png"
            fig.savefig(p1, dpi=150)
            plt.close(fig)
            saved.append(p1)

    # --- Fig 02: GenD Fig. 5 Multi-Panel Degradation Robustness Curves ---
    if not deg_df.empty:
        blur_order = ["clean", "blur_sigma_0.5", "blur_sigma_1", "blur_sigma_1.5", "blur_sigma_2", "blur_sigma_3"]
        jpeg_order = ["clean", "jpeg_q100", "jpeg_q80", "jpeg_q60", "jpeg_q40", "jpeg_q20"]
        resize_order = ["clean", "resize_224", "resize_112", "resize_64"]

        avail_degs = set(deg_df["degradation"].astype(str).unique().tolist())
        panels = [
            ("Gaussian Blur (σ)", [d for d in blur_order if d in avail_degs]),
            ("JPEG Compression Quality", [d for d in jpeg_order if d in avail_degs]),
            ("Downscale-Upscale Resize", [d for d in resize_order if d in avail_degs]),
        ]
        panels = [(t, ds) for t, ds in panels if len(ds) >= 2]
        if panels:
            fig, axes = plt.subplots(2, len(panels), figsize=(4.6 * len(panels), 7.6), squeeze=False)
            series_list = list(dict.fromkeys(deg_df["series"].astype(str).tolist()))
            for col_i, (p_title, degs) in enumerate(panels):
                x = np.arange(len(degs))
                ax_auc = axes[0, col_i]
                ax_err = axes[1, col_i]
                for s_name in series_list:
                    sub_s = deg_df[deg_df["series"].astype(str) == s_name]
                    aucs = [_safe_mean(sub_s[sub_s["degradation"] == d], "AUROC_mean") for d in degs]
                    errs = [_safe_mean(sub_s[sub_s["degradation"] == d], "Err_pct_mean") for d in degs]
                    is_ojha = s_name.startswith("Ojha")
                    ls = "--" if is_ojha else "-"
                    lw = 1.6 if is_ojha else 2.2
                    mk = "^" if is_ojha else "o"
                    if any(np.isfinite(aucs)):
                        ax_auc.plot(x, aucs, marker=mk, linestyle=ls, linewidth=lw, label=s_name)
                    if any(np.isfinite(errs)):
                        ax_err.plot(x, errs, marker=mk, linestyle=ls, linewidth=lw, label=s_name)
                ax_auc.set_title(f"{p_title} — Unseen AUROC", fontsize=10, fontweight="bold")
                ax_auc.set_xticks(x)
                ax_auc.set_xticklabels(degs, rotation=30, ha="right", fontsize=8)
                ax_auc.set_ylim(0.5, 1.02)
                ax_auc.grid(True, linestyle="--", alpha=0.35)
                if col_i == 0:
                    ax_auc.set_ylabel("Mean Unseen AUROC")

                ax_err.set_title(f"{p_title} — Error (%) @ Frozen Clean thr_val", fontsize=10, fontweight="bold")
                ax_err.set_xticks(x)
                ax_err.set_xticklabels(degs, rotation=30, ha="right", fontsize=8)
                ax_err.set_ylim(0.0, 55.0)
                ax_err.grid(True, linestyle="--", alpha=0.35)
                if col_i == 0:
                    ax_err.set_ylabel("Mean Error (%) — Lower is Better")
                if col_i == len(panels) - 1:
                    ax_auc.legend(fontsize=7.5, loc="lower left")

            fig.suptitle("GenD Sec. 4.6 Degradation Stress Tests: Frozen Ojha vs. GenD LN-Tuned vs. Ensemble", fontsize=11.5, fontweight="bold")
            fig.tight_layout(rect=[0, 0, 1, 0.95])
            p2 = out_dir / "fig02_degradation_robustness_curves.png"
            fig.savefig(p2, dpi=150)
            plt.close(fig)
            saved.append(p2)

    # --- Fig 03: Strategic Layer Patch-CAM Border-Energy Evolution ---
    if not patch_cam_evo_df.empty:
        all_evo = patch_cam_evo_df[patch_cam_evo_df["attack"].astype(str) == "ALL"]
        if not all_evo.empty:
            layers = sorted({int(l) for l in all_evo["layer"].tolist()})
            x = np.arange(len(layers))
            fig, ax = plt.subplots(figsize=(8.6, 5.0))
            ax.axhspan(55.0, 81.0, color="#d62728", alpha=0.14, label="Phase 2 Baseline Border Focus (55–81%)")
            for (tag, stage), grp in all_evo.groupby(["model_tag", "stage"], sort=False):
                ys = [
                    float(grp[grp["layer"] == l]["cam_bord_pct_mean"].iloc[0])
                    if not grp[grp["layer"] == l].empty
                    else float("nan")
                    for l in layers
                ]
                is_f = str(stage) == "frozen_before"
                ax.plot(
                    x,
                    ys,
                    marker="s" if is_f else "o",
                    linestyle="--" if is_f else "-",
                    linewidth=1.7 if is_f else 2.3,
                    label=f"{tag} ({'Frozen Before' if is_f else 'GenD After'})",
                )
            ax.set_xticks(x)
            ax.set_xticklabels([f"L{l}" for l in layers])
            ax.set_xlabel("Strategic ViT-L/14 Transformer Layer Depth")
            ax.set_ylabel("Peripheral Border Energy CAM_bord_% (Lower = Stronger Facial Focus)")
            ax.set_title("Strategic Layer Evolution (L6 -> L24): Facial Focus vs. Background Border Energy", fontweight="bold")
            ax.set_ylim(0.0, 100.0)
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.legend(fontsize=8)
            fig.tight_layout()
            p3 = out_dir / "fig03_patch_cam_layer_evolution_border_energy.png"
            fig.savefig(p3, dpi=150)
            plt.close(fig)
            saved.append(p3)

    # --- Fig 04: Per-Generator D-EER (%) Bar Chart vs Effort (BIOSIG 2026) ---
    per_gen = paper_df[paper_df["comparison_scope"] == "per_generator"].copy() if not paper_df.empty else pd.DataFrame()
    if not per_gen.empty:
        # Exclude DeiTFake (~40% EER) from the zoomed chart so 0-10% precision is crystal-clear
        zoomed = per_gen[~per_gen["method"].astype(str).str.contains("DeiTFake")].copy()
        series_keys = list(dict.fromkeys(
            (str(r.method), str(r.backbone)) for r in zoomed.itertuples(index=False)
        ))
        if series_keys:
            x = np.arange(len(CANONICAL_GENERATORS))
            n_s = len(series_keys)
            width = min(0.8 / max(1, n_s), 0.18)
            fig, ax = plt.subplots(figsize=(11.5, 5.2))
            for idx_s, (meth, bb) in enumerate(series_keys):
                sub = zoomed[(zoomed["method"] == meth) & (zoomed["backbone"] == bb)]
                g_map = {str(r.generator): float(r.D_EER_pct) for r in sub.itertuples(index=False)}
                vals = [g_map.get(g, 0.0) for g in CANONICAL_GENERATORS]
                mask_present = [g in g_map for g in CANONICAL_GENERATORS]
                offset = (idx_s - (n_s - 1) / 2.0) * width
                bars = ax.bar(
                    x + offset,
                    vals,
                    width=width * 0.92,
                    label=f"{meth} ({bb})",
                    alpha=0.9,
                )
                for bar, v, ok in zip(bars, vals, mask_present):
                    if ok:
                        ax.text(
                            bar.get_x() + bar.get_width() / 2.0,
                            v + 0.12,
                            f"{v:.2f}",
                            ha="center",
                            va="bottom",
                            fontsize=6.8,
                            rotation=90,
                        )
            ax.set_xticks(x)
            ax.set_xticklabels(list(CANONICAL_GENERATORS), fontsize=9.5)
            ax.set_ylabel("Detection Equal Error Rate — D-EER (%) (Lower is Better)")
            ax.set_title("Per-Generator Unseen D-EER (%): Effort (BIOSIG 2026) vs. Ours Across All 6 HQReenact Generators", fontweight="bold")
            ax.grid(True, axis="y", linestyle="--", alpha=0.35)
            ax.legend(fontsize=7.8, ncol=2)
            fig.tight_layout()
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

    data = load_all_project_results(
        step02_results_dir=s2_dir,
        step03_results_dir=s3_dir,
        ensemble_dir=ens_d,
        patch_cam_dir=cam_d,
        paired_ffhq_dir=ffhq_d,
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
            master_df=master_df,
            paper_df=paper_df,
            deg_df=deg_df,
            patch_cam_evo_df=data["patch_cam_evolution"],
            paper_ref=paper_ref,
        )

    md_text = render_final_scoreboard_markdown(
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
        description="Step 5: Build final cross-generator master scoreboard, HQReenact BIOSIG 2026 comparison & figures."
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
        save_plots=(not args.no_plots),
    )
    arts = res["artifacts"]
    print(f"[Step 5 OK] Built final cross-generator scoreboard & HQReenact BIOSIG 2026 benchmark -> {out_dir}")
    print(f"  - Master scoreboard CSV : {arts['master_csv']} ({len(res['master_df'])} rows)")
    print(f"  - Paper comparison CSV  : {arts['paper_comparison_csv']} ({len(res['paper_df'])} rows)")
    print(f"  - Degradation CSV       : {arts['degradation_csv']} ({len(res['degradation_df'])} rows)")
    print(f"  - Markdown report       : {arts['scoreboard_md']}")
    if res["plots"]:
        print(f"  - Saved PNG figures     : {[p.name for p in res['plots']]}")


if __name__ == "__main__":
    main()
