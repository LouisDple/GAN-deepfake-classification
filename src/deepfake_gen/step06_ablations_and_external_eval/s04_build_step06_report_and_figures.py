"""Step 6.4 — Controlled Ablation Ladder, Tier 5 External Benchmark Report & Publication Figures.

================================================================================
PURPOSE IN STEP 6
================================================================================
Synthesizes ALL Step 6 artifacts (plus Step 2–4 reference baselines) into:
  - ``step06_ablation_and_external_report.md`` (causal ablation ladder isolating
    foundation ViT, face_crop+aug, LayerNorm PEFT, hyperspherical L2+UA, LoRA Q/V,
    FFT negative control, BIOSIG-exact RBF-SVC/RF-1000T, post-hoc calibration, and
    empirical Tier 5 External DF40 zero-shot transfer with 95% bootstrap CIs)
  - ``step06_causal_ablation_ladder.csv``
  - ``fig05_controlled_ablation_ladder.png`` (Clean vs JPEG q40 vs Blur σ=2)
  - ``fig06_external_cross_dataset_tier5_with_ci.png`` (Tier 5 HQReenact -> DF40
    with 95% bootstrap error bars vs BIOSIG 2026 Exp 9 reference lines)
  - ``fig07_calibration_and_patchcam_lora_vs_ln.png`` (Post-hoc calibration &
    LN-only vs LoRA Q/V Patch-CAM Focus Ratio C/B comparison)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from deepfake_gen.utils.io import load_yaml_config, resolve_repo_root


def _safe_read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except (OSError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def _safe_mean(df: pd.DataFrame, col: str) -> float:
    if df.empty or col not in df.columns or df[col].dropna().empty:
        return float("nan")
    return float(df[col].astype(float).mean())


def _fmt(val: Any, digits: int = 2) -> str:
    try:
        f = float(val)
        return f"{f:.{digits}f}" if np.isfinite(f) else "-"
    except (TypeError, ValueError):
        return "-"


def build_causal_ablation_ladder_df(
    step06_dir: Path,
    step02_results_dir: Path | None = None,
    step03_runs_dir: Path | None = None,
    step04_05_runs_dir: Path | None = None,
) -> pd.DataFrame:
    """Assemble the unified 1-variable-at-a-time causal ablation ladder on cross_family."""
    rows: list[dict[str, Any]] = []

    def _add_from_deg_df(
        order_idx: int,
        stage: str,
        method: str,
        backbone: str,
        preproc: str,
        df_deg: pd.DataFrame,
    ) -> None:
        if df_deg.empty:
            return
        c_sub = df_deg[df_deg["degradation"].astype(str) == "clean"]
        j_sub = df_deg[df_deg["degradation"].astype(str) == "jpeg_q40"]
        b_sub = df_deg[df_deg["degradation"].astype(str) == "blur_sigma_2"]
        r_sub = df_deg[df_deg["degradation"].astype(str) == "resize_64"]
        rows.append(
            {
                "order": order_idx,
                "stage": stage,
                "method": method,
                "backbone": backbone,
                "preprocessing": preproc,
                "clean_AUROC": _safe_mean(c_sub, "AUROC"),
                "clean_D_EER_pct": _safe_mean(c_sub, "D_EER_pct"),
                "clean_Err_pct": _safe_mean(c_sub, "Err_pct"),
                "jpeg_q40_D_EER_pct": _safe_mean(j_sub, "D_EER_pct"),
                "jpeg_q40_Err_pct": _safe_mean(j_sub, "Err_pct"),
                "jpeg_q40_FPR_pct": _safe_mean(j_sub, "FPR_pct"),
                "blur_s2_Err_pct": _safe_mean(b_sub, "Err_pct"),
                "resize_64_Err_pct": _safe_mean(r_sub, "Err_pct"),
            }
        )

    # B0: Naive CNN
    cnn_deg = _safe_read_csv(step06_dir / "naive_cnn" / "naive_cnn_degradation_robustness.csv")
    if not cnn_deg.empty:
        for (setup, bb), grp in cnn_deg.groupby(["setup", "backbone"], sort=False):
            _add_from_deg_df(0, "Step 6 Baseline 0", str(setup), str(bb), "raw 256 (no aug)", grp)

    # B1: BIOSIG-exact RBF-SVC & RF-1000T + exported Step 2 LP
    bio_deg = _safe_read_csv(step06_dir / "biosig_classifiers" / "biosig_classifiers_degradation_robustness.csv")
    if not bio_deg.empty:
        for (stage, setup, bb), grp in bio_deg.groupby(["stage", "setup", "backbone"], sort=False):
            if "BIOSIG" in str(setup):
                _add_from_deg_df(1, str(stage), str(setup), str(bb), "raw 256 (no aug)", grp)

    # A1: Step 2 Ojha LP (from Step 2 CSVs)
    if step02_results_dir is not None and step02_results_dir.is_dir():
        s2_parts = [_safe_read_csv(p) for p in sorted(step02_results_dir.rglob("ojha_degradation_robustness.csv"))]
        s2_parts = [d for d in s2_parts if not d.empty]
        if s2_parts:
            s2_deg = pd.concat(s2_parts, ignore_index=True)
            s2_cf = s2_deg[(s2_deg["protocol"].astype(str) == "cross_family") & (s2_deg["classifier"].astype(str) == "linear_probe")]
            for bb, grp in s2_cf.groupby("backbone", sort=True):
                _add_from_deg_df(2, "Step 2 Ojha", "A1: Ojha Linear Probe", str(bb), "raw 256 (no aug)", grp)

    # Step 6 Controlled Ablations (A2, A3, A4-raw, O1-LoRA, NC-FFT)
    abl_deg = _safe_read_csv(step06_dir / "ablations" / "ablation_ladder_degradation_robustness.csv")
    if not abl_deg.empty:
        order_map = {
            "A2_frozen_lp_crop_aug": 3,
            "A3_ln_ce_only": 4,
            "A4_full_gend_raw": 6,
            "O1_lora_qv_gend": 7,
            "NC_fft_neg_control": 8,
        }
        for (aid, setup, bb), grp in abl_deg.groupby(["ablation_id", "setup", "backbone"], sort=False):
            fc = bool(grp["face_crop"].iloc[0]) if "face_crop" in grp.columns else True
            aug = bool(grp["use_augmentations"].iloc[0]) if "use_augmentations" in grp.columns else True
            pre = "face_crop 1.3x + aug" if (fc and aug) else ("raw 256 (no aug)" if not (fc or aug) else f"fc={fc},aug={aug}")
            _add_from_deg_df(order_map.get(str(aid), 6), "Step 6 Ablation", str(setup), str(bb), pre, grp)

    # A4: Step 3 Full GenD (from Step 3 CSVs)
    if step03_runs_dir is not None and step03_runs_dir.is_dir():
        s3_parts = [_safe_read_csv(p) for p in sorted(step03_runs_dir.rglob("gend_degradation_robustness.csv"))]
        s3_parts = [d for d in s3_parts if not d.empty]
        if s3_parts:
            s3_deg = pd.concat(s3_parts, ignore_index=True)
            s3_cf = s3_deg[s3_deg["protocol"].astype(str) == "cross_family"]
            for (bb, abl), grp in s3_cf.groupby(["backbone", "ablation"], sort=True):
                _add_from_deg_df(5, "Step 3 GenD", f"A4: Full GenD ({abl})", str(bb), "face_crop 1.3x + aug", grp)

    # Step 6.5 Paper-Faithful Enhancements on cross_family (Paired FFHQ + SLERP controlled comparison!)
    enh_deg = _safe_read_csv(step06_dir / "paper_enhancements" / "paper_enhancements_degradation_robustness.csv")
    if not enh_deg.empty and "protocol" in enh_deg.columns:
        enh_cf = enh_deg[enh_deg["protocol"].astype(str) == "cross_family"]
        for (eid, setup, bb), grp in enh_cf.groupby(["exp_id", "setup", "backbone"], sort=False):
            _add_from_deg_df(6, "Step 6.5 Enhancement", str(setup), str(bb), "paired FFHQ + SLERP + crop/aug", grp)

    # Step 4 Ensemble 50/50
    if step04_05_runs_dir is not None:
        ens_deg = _safe_read_csv(step04_05_runs_dir / "ensemble" / "ensemble_degradation_robustness.csv")
        if not ens_deg.empty:
            e50 = ens_deg[(ens_deg["protocol"].astype(str) == "cross_family") & (ens_deg["model_name"].astype(str) == "gend_ensemble_50_50")]
            if not e50.empty:
                _add_from_deg_df(9, "Step 4 Ensemble", "Step 4 GenD Ensemble (50/50)", str(e50["backbone"].iloc[0]), "face_crop 1.3x + aug", e50)

    df_out = pd.DataFrame(rows)
    if not df_out.empty:
        df_out = df_out.sort_values(by=["order", "backbone", "method"], kind="mergesort").reset_index(drop=True)
    return df_out


def save_step06_figures(
    out_dir: Path,
    ladder_df: pd.DataFrame,
    ext_sum_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    patchcam_lora_df: pd.DataFrame,
) -> list[Path]:
    """Generate 3 publication PNG figures for Step 6 when matplotlib is installed."""
    try:
        import matplotlib  # type: ignore[import-not-found]

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore[import-not-found]
    except ImportError:
        return []

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # Fig 05: Controlled Causal Ablation Ladder (Clean vs JPEG q40 vs Blur σ=2 Err %)
    if not ladder_df.empty:
        # Prefer primary CLIP + naive CNN + Ensemble rows for uncluttered causal comparison
        sel = ladder_df[
            ladder_df["backbone"].astype(str).str.contains(r"clip|resnet|dummy|\+", regex=True)
        ].copy()
        if sel.empty:
            sel = ladder_df.copy()
        labels = [
            f"{r.method}\n({str(r.backbone).replace('clip_vit_l14', 'CLIP').replace('dinov2_vit_l14', 'DINOv2')})"
            for r in sel.itertuples(index=False)
        ]
        y = np.arange(len(labels))
        h = 0.26
        fig, ax = plt.subplots(figsize=(12.2, max(5.2, 0.55 * len(labels) + 2.0)))
        c_vals = [float(r.clean_Err_pct) if np.isfinite(r.clean_Err_pct) else 0.0 for r in sel.itertuples(index=False)]
        j_vals = [float(r.jpeg_q40_Err_pct) if np.isfinite(r.jpeg_q40_Err_pct) else 0.0 for r in sel.itertuples(index=False)]
        b_vals = [float(r.blur_s2_Err_pct) if np.isfinite(r.blur_s2_Err_pct) else 0.0 for r in sel.itertuples(index=False)]

        ax.barh(y - h, c_vals, height=h, label="Clean Err (%)", color="#4c72b0", edgecolor="#222222", linewidth=0.5)
        ax.barh(y, j_vals, height=h, label="JPEG q40 Err (%) @ Frozen thr_val", color="#dd8452", edgecolor="#222222", linewidth=0.5)
        ax.barh(y + h, b_vals, height=h, label="Blur σ=2 Err (%) @ Frozen thr_val", color="#55a868", edgecolor="#222222", linewidth=0.5)

        for idx, (cv, jv, bv) in enumerate(zip(c_vals, j_vals, b_vals)):
            ax.text(cv + 0.4, idx - h, f"{cv:.1f}%", va="center", fontsize=7.5)
            ax.text(jv + 0.4, idx, f"{jv:.1f}%", va="center", fontsize=7.5, fontweight="bold")
            ax.text(bv + 0.4, idx + h, f"{bv:.1f}%", va="center", fontsize=7.5)

        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8.3)
        ax.invert_yaxis()
        ax.set_xlim(0.0, max(38.0, max(c_vals + j_vals + b_vals + [10.0]) * 1.18))
        ax.set_xlabel("Frozen-Threshold Classification Error (%) — Lower is Better")
        ax.set_title("Step 6 Causal Ablation Ladder (Same Zero-Leakage cross_family Split)", fontsize=11.5, fontweight="bold")
        ax.grid(True, axis="x", linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", fontsize=8.5)
        fig.tight_layout()
        p5 = out_dir / "fig05_controlled_ablation_ladder.png"
        fig.savefig(p5, dpi=150)
        plt.close(fig)
        saved.append(p5)

    # Fig 06: Tier 5 External Cross-Dataset D-EER (%) with 95% Bootstrap CIs vs BIOSIG Exp 9
    if not ext_sum_df.empty:
        ext_s = ext_sum_df.sort_values("D_EER_pct_mean", ascending=True).reset_index(drop=True)
        labels = [
            f"{r.method} ({str(r.backbone).replace('clip_vit_l14', 'CLIP').replace('dinov2_vit_l14', 'DINOv2')})"
            for r in ext_s.itertuples(index=False)
        ]
        y = np.arange(len(labels))
        eers = ext_s["D_EER_pct_mean"].to_numpy(dtype=float)
        lo = np.maximum(0.0, eers - ext_s["D_EER_ci_low_mean"].to_numpy(dtype=float))
        hi = np.maximum(0.0, ext_s["D_EER_ci_high_mean"].to_numpy(dtype=float) - eers)
        err_bars = np.vstack([np.nan_to_num(lo, nan=0.0), np.nan_to_num(hi, nan=0.0)])

        colors = [
            "#d62728"
            if "CNN" in str(r.stage)
            else (
                "#9467bd"
                if "Enhancement" in str(r.stage)
                else (
                    "#2ca02c"
                    if "GenD" in str(r.stage) or "Ensemble" in str(r.stage)
                    else ("#ff7f0e" if "Ablation" in str(r.stage) else "#4c72b0")
                )
            )
            for r in ext_s.itertuples(index=False)
        ]
        fig, ax = plt.subplots(figsize=(12.2, max(4.8, 0.48 * len(labels) + 2.0)))
        ax.barh(y, eers, xerr=err_bars, capsize=3.5, color=colors, edgecolor="#222222", alpha=0.86, ecolor="#222222")
        ax.axvline(29.08, color="#1f77b4", linestyle="--", linewidth=1.6, label="BIOSIG 2026 Exp 9: HQ->DF40 OpenCLIP+SVC (29.08%)")
        ax.axvline(38.78, color="#9467bd", linestyle="-.", linewidth=1.6, label="BIOSIG 2026 Exp 9: HQ->DF40 DINOv2+SVC (38.78%)")
        for idx, (v, hi_e) in enumerate(zip(eers, err_bars[1])):
            ax.text(v + hi_e + 0.6, idx, f"{v:.2f}%", va="center", fontsize=8.2, fontweight="bold")
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8.3)
        ax.invert_yaxis()
        ax.set_xlim(0.0, max(55.0, float(np.nanmax(eers + err_bars[1])) * 1.15))
        ax.set_xlabel("Zero-Shot External D-EER (%) with 95% Bootstrap CI — Lower is Better")
        ax.set_title("Tier 5 Empirical External Generalization (HQReenact -> External DF40, Zero Retraining)", fontsize=11.3, fontweight="bold")
        ax.grid(True, axis="x", linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", fontsize=8.2)
        fig.tight_layout()
        p6 = out_dir / "fig06_external_cross_dataset_tier5_with_ci.png"
        fig.savefig(p6, dpi=150)
        plt.close(fig)
        saved.append(p6)

    # Fig 07: Post-Hoc Calibration Comparison (+ Optional Patch-CAM LN vs LoRA C/B)
    if (not cal_df.empty) or (not patchcam_lora_df.empty):
        n_panels = int(not cal_df.empty) + int(not patchcam_lora_df.empty)
        fig, axes = plt.subplots(1, n_panels, figsize=(6.8 * n_panels, 4.8), squeeze=False)
        p_idx = 0
        if not cal_df.empty:
            ax0 = axes[0, p_idx]
            p_idx += 1
            sub_j = cal_df[cal_df["degradation"].astype(str).isin(["clean", "jpeg_q40", "blur_sigma_2", "resize_64"])]
            piv = sub_j.pivot_table(index="degradation", columns="calibration_method", values="Err_pct", aggfunc="mean")
            degs = [d for d in ("clean", "jpeg_q40", "blur_sigma_2", "resize_64") if d in piv.index]
            piv = piv.loc[degs]
            x = np.arange(len(degs))
            methods = list(piv.columns)
            w = min(0.8 / max(1, len(methods)), 0.22)
            for i_m, m_name in enumerate(methods):
                off = (i_m - (len(methods) - 1) / 2.0) * w
                vals = piv[m_name].to_numpy(dtype=float)
                ax0.bar(x + off, vals, width=w * 0.92, label=m_name, edgecolor="#222222", linewidth=0.5)
            ax0.set_xticks(x)
            ax0.set_xticklabels(degs, fontsize=8.5)
            ax0.set_ylabel("Mean Frozen-Threshold Err (%) — Lower is Better")
            ax0.set_title("Post-Hoc Calibration & Fusion on Frozen CLIP+DINOv2", fontsize=10.0, fontweight="bold")
            ax0.grid(True, axis="y", linestyle="--", alpha=0.35)
            ax0.legend(fontsize=7.8)

        if not patchcam_lora_df.empty:
            ax1 = axes[0, p_idx]
            sub_l = patchcam_lora_df[(patchcam_lora_df["attack"] == "ALL") & (patchcam_lora_df["stage"] == "gend_after")]
            if not sub_l.empty and "face_focus_ratio_mean" in sub_l.columns:
                layers = sorted({int(l) for l in sub_l["layer"].tolist()})
                x = np.arange(len(layers))
                ax1.axhline(1.0, color="#333333", linestyle=":", label="Uniform (1.00x)")
                ax1.axhline(0.40, color="#d62728", linestyle="-.", label="Phase 1 Border Overfit (0.40x)")
                for tag, grp in sub_l.groupby("model_tag", sort=False):
                    ys = [float(grp[grp["layer"] == l]["face_focus_ratio_mean"].iloc[0]) if not grp[grp["layer"] == l].empty else float("nan") for l in layers]
                    ax1.plot(x, ys, marker="o", linewidth=2.2, label=str(tag))
                ax1.set_xticks(x)
                ax1.set_xticklabels([f"L{l}" for l in layers])
                ax1.set_ylabel("Facial Focus Ratio C/B (>1.0x = Face Focus)")
                ax1.set_title("Patch-CAM Spatial Focus: LN-Only vs. LoRA Q/V vs. FFT", fontsize=10.0, fontweight="bold")
                ax1.grid(True, linestyle="--", alpha=0.35)
                ax1.legend(fontsize=7.5)

        fig.tight_layout()
        p7 = out_dir / "fig07_calibration_and_patchcam_lora_vs_ln.png"
        fig.savefig(p7, dpi=150)
        plt.close(fig)
        saved.append(p7)

    return saved


def build_step06_report(
    step06_dir: str | Path,
    step02_results_dir: str | Path | None = None,
    step03_runs_dir: str | Path | None = None,
    step04_05_runs_dir: str | Path | None = None,
    save_plots: bool = True,
) -> dict[str, Any]:
    """Build Step 6 causal ablation report, Tier 5 external summary & publication figures."""
    s6 = Path(step06_dir)
    rep_dir = s6 / "report"
    rep_dir.mkdir(parents=True, exist_ok=True)

    ladder_df = build_causal_ablation_ladder_df(
        step06_dir=s6,
        step02_results_dir=Path(step02_results_dir) if step02_results_dir else None,
        step03_runs_dir=Path(step03_runs_dir) if step03_runs_dir else None,
        step04_05_runs_dir=Path(step04_05_runs_dir) if step04_05_runs_dir else None,
    )
    bio_indom_df = _safe_read_csv(s6 / "biosig_classifiers" / "biosig_classifiers_in_domain_results.csv")
    ext_sum_df = _safe_read_csv(s6 / "external_eval" / "external_eval_summary.csv")
    cal_df = _safe_read_csv(s6 / "calibration" / "posthoc_calibration_results.csv")
    pc_lora_df = _safe_read_csv(s6 / "patch_cam_ablations" / "patch_cam_layer_evolution.csv")
    enh_deg_df = _safe_read_csv(s6 / "paper_enhancements" / "paper_enhancements_degradation_robustness.csv")
    paired_delta_df = _safe_read_csv(s6 / "paper_enhancements" / "paired_vs_unpaired_delta.csv")

    p_ladder = rep_dir / "step06_causal_ablation_ladder.csv"
    ladder_df.to_csv(p_ladder, index=False)

    saved_plots = (
        save_step06_figures(rep_dir, ladder_df, ext_sum_df, cal_df, pc_lora_df) if save_plots else []
    )

    lines = [
        "# Step 6 — Controlled Ablation Ladder, BIOSIG-Exact Classifiers & External Tier 5 Benchmark",
        "",
        "Scientific attribution isolating every design choice (Naive CNN, BIOSIG RBF-SVC/RF-1000T, "
        "Frozen ViT + `face_crop/aug`, LayerNorm PEFT, L2+UA Hyperspherical Loss, LoRA Q/V Attention PEFT, "
        "Full Fine-Tuning Negative Control, Post-Hoc Calibration) on the exact same zero-leakage `cross_family` split, "
        "followed by zero-shot external transfer (`Tier 5: HQReenact -> External DF40`) with 95% bootstrap CIs.",
        "",
        "## 1. Controlled 1-Variable-at-a-Time Causal Ablation Ladder (`cross_family`, Frozen `thr_val`)",
        "",
    ]
    if ladder_df.empty:
        lines.append("_No Step 6 ablation or baseline CSVs found yet._")
    else:
        lines.extend(
            [
                "| Stage | Method | Backbone | Preproc | Clean AUROC | Clean D-EER (%) | Clean Err (%) | `JPEG q40` D-EER (%) | `JPEG q40` Err (%) | `JPEG q40` FPR (%) | `Blur σ=2` Err (%) | `Resize 64` Err (%) |",
                "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in ladder_df.itertuples(index=False):
            lines.append(
                f"| {r.stage} | **{r.method}** | `{r.backbone}` | {r.preprocessing} | "
                f"{_fmt(r.clean_AUROC, 4)} | {_fmt(r.clean_D_EER_pct, 2)} | {_fmt(r.clean_Err_pct, 2)} | "
                f"{_fmt(r.jpeg_q40_D_EER_pct, 2)} | **{_fmt(r.jpeg_q40_Err_pct, 2)}** | {_fmt(r.jpeg_q40_FPR_pct, 2)} | "
                f"{_fmt(r.blur_s2_Err_pct, 2)} | {_fmt(r.resize_64_Err_pct, 2)} |"
            )

    lines.extend(["", "## 2. BIOSIG 2026 Exact Classifier Match (Tier 1 In-Domain `train == test`, 6 Generators)", ""])
    if bio_indom_df.empty:
        lines.append("_Run Step 6.1 (`--mode biosig`) on CPU to populate exact RBF-SVC & RF-1000T in-domain rows._")
    else:
        lines.extend(
            [
                "| Classifier | Backbone | Our `not_upscaled` 256 D-EER (%) | Our AUROC | BIOSIG 2026 Paper Exp 2 (`GPEN1024`) D-EER (%) |",
                "| --- | --- | ---: | ---: | ---: |",
            ]
        )
        paper_ref_map = {
            ("biosig_rbf_svc", "clip_vit_l14"): "0.19",
            ("biosig_rf_1000t", "clip_vit_l14"): "1.39",
            ("biosig_rbf_svc", "dinov2_vit_l14"): "0.03",
            ("biosig_rf_1000t", "dinov2_vit_l14"): "0.77",
        }
        for (clf, setup, bb), grp in bio_indom_df.groupby(["classifier", "setup", "backbone"], sort=True):
            pref = paper_ref_map.get((str(clf), str(bb)), "-")
            lines.append(
                f"| **{setup}** | `{bb}` | **{_fmt(_safe_mean(grp, 'D_EER_pct'), 2)}** | "
                f"{_fmt(_safe_mean(grp, 'AUROC'), 4)} | {pref} |"
            )

    lines.extend(["", "## 3. Empirical Tier 5 External Cross-Dataset Generalization (`HQReenact -> External`, 95% Bootstrap CI)", ""])
    if ext_sum_df.empty:
        lines.append(
            "_External Tier 5 evaluation not yet executed. Run Step 6.3 (`s03_external_dataset_builder_and_eval.py`) "
            "or `colab/05_step06_ablations_and_external_benchmark.ipynb` using the public DF40 archive "
            "`https://huggingface.co/datasets/pujanpaudel/deepfake_face_classification/resolve/main/val.zip`._"
        )
    else:
        lines.extend(
            [
                "> **Reference BIOSIG 2026 Exp 9 (`HQReenact -> DF40`):** OpenCLIP + SVC = `29.08%`, OpenCLIP + RF (1000T) = `29.14%`, DINOv2 + SVC = `38.78%`, DINOv2 + RF (1000T) = `38.28%`.",
                "",
                "| Stage | Method | Backbone | `n_ext` | AUROC [95% CI] | **D-EER (%) [95% CI]** | Frozen-thr Err (%) | Frozen FPR (%) | Frozen FNR (%) |",
                "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in ext_sum_df.sort_values("D_EER_pct_mean", ascending=True).itertuples(index=False):
            lines.append(
                f"| {r.stage} | **{r.method}** | `{r.backbone}` | {int(r.n_external)} | "
                f"{_fmt(r.AUROC_mean, 4)} [{_fmt(r.AUROC_ci_low_mean, 3)}, {_fmt(r.AUROC_ci_high_mean, 3)}] | "
                f"**{_fmt(r.D_EER_pct_mean, 2)}** [{_fmt(r.D_EER_ci_low_mean, 2)}, {_fmt(r.D_EER_ci_high_mean, 2)}] | "
                f"{_fmt(r.Err_frozen_thr_pct_mean, 2)} | {_fmt(r.FPR_frozen_thr_pct_mean, 2)} | {_fmt(r.FNR_frozen_thr_pct_mean, 2)} |"
            )

    lines.extend(["", "## 4. Zero-Cost Post-Hoc Calibration Benchmark (Temperature Scaling / Z-Score / Rank Fusion)", ""])
    if cal_df.empty:
        lines.append("_Post-hoc calibration not yet executed._")
    else:
        lines.extend(
            [
                "| Classifier Family | Calibration / Fusion | Clean Err (%) | `JPEG q40` Err (%) | `JPEG q40` FPR (%) | `Blur σ=2` Err (%) | `Resize 64` Err (%) |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for (fam, cm), grp in cal_df.groupby(["family", "calibration_method"], sort=False):
            c_e = _safe_mean(grp[grp["degradation"] == "clean"], "Err_pct")
            j_e = _safe_mean(grp[grp["degradation"] == "jpeg_q40"], "Err_pct")
            j_f = _safe_mean(grp[grp["degradation"] == "jpeg_q40"], "FPR_pct")
            b_e = _safe_mean(grp[grp["degradation"] == "blur_sigma_2"], "Err_pct")
            r_e = _safe_mean(grp[grp["degradation"] == "resize_64"], "Err_pct")
            lines.append(
                f"| {fam} | `{cm}` | {_fmt(c_e, 2)} | **{_fmt(j_e, 2)}** | {_fmt(j_f, 2)} | {_fmt(b_e, 2)} | {_fmt(r_e, 2)} |"
            )

    if not pc_lora_df.empty:
        lines.extend(["", "## 5. Spatial Focus Comparison: LayerNorm-Only vs. LoRA Q/V vs. FFT (Patch-CAM Focus Ratio `C/B`)", ""])
        sub_l = pc_lora_df[(pc_lora_df["attack"] == "ALL") & (pc_lora_df["stage"] == "gend_after")]
        if not sub_l.empty:
            last_l = max(int(l) for l in sub_l["layer"].tolist())
            fin = sub_l[sub_l["layer"] == last_l]
            lines.extend(
                [
                    f"| Model Tag | L{last_l} Face-Box Bord (%) | L{last_l} Focus Ratio `C/B` | Legacy 58% Bord (%) |",
                    "| --- | ---: | ---: | ---: |",
                ]
            )
            for r in fin.itertuples(index=False):
                fb = getattr(r, "cam_bord_face_pct_mean", float("nan"))
                fr = getattr(r, "face_focus_ratio_mean", float("nan"))
                lines.append(f"| `{r.model_tag}` | {_fmt(fb, 2)} | **{_fmt(fr, 2)}x** | {_fmt(r.cam_bord_pct_mean, 2)} |")

    if not enh_deg_df.empty:
        lines.extend(
            [
                "",
                "## 5b. Step 6.5 Paper-Faithful Enhancements (Paired FFHQ + SLERP + Multi-Family 5-Gen + Ojha-Exact 768-d / Multi-Layer)",
                "",
                "| Setup | Backbone | Protocol | Paired | SLERP | Clean AUROC | Clean D-EER (%) | Clean Err (%) | `JPEG q40` Err (%) | `Blur σ=2` Err (%) | `Resize 64` Err (%) |",
                "| --- | --- | --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for (setup, bb, proto), grp in enh_deg_df.groupby(["setup", "backbone", "protocol"], sort=False):
            c_sub = grp[grp["degradation"] == "clean"]
            j_sub = grp[grp["degradation"] == "jpeg_q40"]
            b_sub = grp[grp["degradation"] == "blur_sigma_2"]
            r_sub = grp[grp["degradation"] == "resize_64"]
            p_flag = "Yes" if bool(grp["paired"].iloc[0]) else "No"
            s_flag = "Yes" if bool(grp["use_slerp"].iloc[0]) else "No"
            lines.append(
                f"| **{setup}** | `{bb}` | `{proto}` | {p_flag} | {s_flag} | "
                f"{_fmt(_safe_mean(c_sub, 'AUROC'), 4)} | {_fmt(_safe_mean(c_sub, 'D_EER_pct'), 2)} | "
                f"{_fmt(_safe_mean(c_sub, 'Err_pct'), 2)} | **{_fmt(_safe_mean(j_sub, 'Err_pct'), 2)}** | "
                f"{_fmt(_safe_mean(b_sub, 'Err_pct'), 2)} | {_fmt(_safe_mean(r_sub, 'Err_pct'), 2)} |"
            )

    if not paired_delta_df.empty:
        lines.extend(
            [
                "",
                "### Controlled Unpaired (Step 3) vs. Paired FFHQ + SLERP (Step 6.5 `P1`) Delta on `cross_family`",
                "",
                "| Degradation | Unpaired D-EER (%) | Paired+SLERP D-EER (%) | Δ D-EER (pts) | Unpaired Err (%) | Paired+SLERP Err (%) | Δ Err (pts) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in paired_delta_df.itertuples(index=False):
            lines.append(
                f"| `{r.degradation}` | {_fmt(r.unpaired_D_EER_pct, 2)} | {_fmt(r.paired_slerp_D_EER_pct, 2)} | "
                f"**{r.delta_D_EER_pts:+.2f}** | {_fmt(r.unpaired_Err_pct, 2)} | {_fmt(r.paired_slerp_Err_pct, 2)} | "
                f"**{r.delta_Err_pts:+.2f}** |"
            )

    if saved_plots:
        lines.extend(["", "## 6. Generated Step 6 Figures", ""])
        for p in saved_plots:
            lines.append(f"- `{p.name}`")
    lines.append("")

    p_md = rep_dir / "step06_ablation_and_external_report.md"
    p_md.write_text("\n".join(lines), encoding="utf-8")
    return {
        "ladder_df": ladder_df,
        "markdown_path": p_md,
        "plots": saved_plots,
        "artifacts": {
            "ladder_csv": p_ladder.as_posix(),
            "report_md": p_md.as_posix(),
            "plots": [p.as_posix() for p in saved_plots],
        },
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 6.4: Build Controlled Ablation & Tier 5 External Report.")
    parser.add_argument("--config", default="configs/exp_step06_ablations_external.yaml")
    parser.add_argument("--step06-dir", default=None)
    parser.add_argument("--step02-results-dir", default=None)
    parser.add_argument("--step03-runs-dir", default=None)
    parser.add_argument("--step04-05-runs-dir", default=None)
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    cfg_p = Path(args.config)
    if not cfg_p.is_absolute():
        cfg_p = resolve_repo_root() / cfg_p
    cfg = load_yaml_config(cfg_p) if cfg_p.is_file() else {}
    paths_cfg = cfg.get("paths", {})

    res = build_step06_report(
        step06_dir=args.step06_dir or paths_cfg.get("step06_runs_dir", "runs/step06_ablations_and_external_eval"),
        step02_results_dir=args.step02_results_dir or paths_cfg.get("step02_results_dir", "runs/step02_ojha_baselines/results"),
        step03_runs_dir=args.step03_runs_dir or paths_cfg.get("step03_runs_dir", "runs/step03_gend_training"),
        step04_05_runs_dir=args.step04_05_runs_dir or paths_cfg.get("step04_05_runs_dir", "runs/step04_05_final_evaluation"),
        save_plots=(not args.no_plots),
    )
    print(f"[Step 6.4 Report OK] Markdown -> {res['artifacts']['report_md']} | Figures -> {[p.name for p in res['plots']]}")


if __name__ == "__main__":
    main()
