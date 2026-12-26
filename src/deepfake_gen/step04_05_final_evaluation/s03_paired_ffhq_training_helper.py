"""Step 4.3 — Optional Toggleable Phase 4 Exp A: FFHQ Paired Training Helper & Comparison.

================================================================================
PURPOSE IN THE CROSS-GENERATOR PIPELINE (STEPS 4 & 5)
================================================================================
Implements **GenD Sec. 4.4 / Phase 4 Exp A** as a strictly toggleable, zero-risk
module:

  1. **FFHQ Availability Check (``check_ffhq_availability``):**
     Checks ``DFG_FFHQ_ROOT`` (or ``--ffhq-root``) for public FFHQ 256x256
     source images (``XXXXX.png``) matching the ``train`` fakes in the Step 1
     manifest while confirming ZERO overlap with ``val`` / ``test`` subject IDs.
  2. **Zero-Leakage Paired Manifest Builder (``prepare_paired_training_manifest``):**
     Calls Step 1's ``build_paired_train_manifest`` to pair train fakes 1:1 with
     their exact FFHQ source identity ``XXXXX.png`` while leaving ``val`` and
     ``test`` strictly untouched and subject-disjoint.
  3. **Unpaired vs. Paired Comparison (``compare_unpaired_vs_paired_results``):**
     When both unpaired and paired Step 3 result directories exist, compiles
     ``paired_vs_unpaired_comparison.csv`` (delta AUROC, delta D-EER %, delta
     FNR %, plus optional Patch-CAM ``CAM_bord_%`` delta).
  4. **Graceful Self-Contained Skip:**
     When ``DFG_FFHQ_ROOT`` is absent (default), writes a clear
     ``paired_ffhq_status.json`` (``status = "skipped_no_ffhq_root"``) so Steps
     4 & 5 run 100% self-contained inside HQReenact without error.

================================================================================
WHERE TO RUN (LOCAL CPU vs. GOOGLE COLAB PRO)
================================================================================
- **LOCAL LINUX CPU:** Instant availability check, paired manifest generation,
  and CSV comparison (pure Python / pandas, zero GPU needed).
- **GOOGLE COLAB PRO (L4 / A100 GPU):** If you download FFHQ 256x256 to Drive
  and set ``DFG_FFHQ_ROOT``, pass ``--enable-ffhq-paired`` to build the paired
  manifest and then run Step 3 with ``--paired``!

================================================================================
HOW TO EXECUTE IN YOUR UBUNTU TERMINAL (SIMPLE COMMANDS)
================================================================================
Run ``source .venv/bin/activate`` once in your terminal, then:

1. Check FFHQ availability gracefully (skips cleanly if FFHQ is not installed):
     python3 src/deepfake_gen/step04_05_final_evaluation/s03_paired_ffhq_training_helper.py --manifest runs/step01_data_preparation/manifests/hqreenact_dev_zero_leakage_manifest.csv --output-dir runs/step04_05_final_evaluation/paired_ffhq

2. Build a zero-leakage paired training manifest when FFHQ 256x256 is available:
     python3 src/deepfake_gen/step04_05_final_evaluation/s03_paired_ffhq_training_helper.py --manifest runs/step01_data_preparation/manifests/hqreenact_dev_zero_leakage_manifest.csv --ffhq-root /path/to/ffhq_256 --enable-ffhq-paired --output-dir runs/step04_05_final_evaluation/paired_ffhq

================================================================================
CLI OPTIONS
================================================================================
  --config PATH              Step 4-5 YAML config (default: configs/eval_cross_generator.yaml)
  --manifest PATH            Step 1 zero-leakage manifest CSV (required)
  --ffhq-root PATH           Path to FFHQ 256x256 directory (default: DFG_FFHQ_ROOT or YAML)
  --enable-ffhq-paired       Build paired manifest if FFHQ root exists
  --require-all              Fail if any train fake lacks an FFHQ XXXXX.png match
  --unpaired-results PATH    Optional Step 3 unpaired results directory
  --paired-results PATH      Optional Step 3 paired results directory
  --patch-cam-summary PATH   Optional Step 4.2 patch_cam_summary.csv for border-energy delta
  --output-dir PATH          Destination folder (default: runs/step04_05_final_evaluation/paired_ffhq)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from deepfake_gen.step01_data_preparation.s01_build_zero_leakage_manifest_and_protocols import (
    IMAGE_EXTS,
    build_paired_train_manifest,
    load_manifest,
    save_manifest,
    verify_zero_subject_leakage,
)
from deepfake_gen.utils.io import load_yaml_config, resolve_repo_root


def _resolve_ffhq_root(
    ffhq_root: str | Path | None,
    config_path: str | Path = "configs/eval_cross_generator.yaml",
) -> Path:
    if ffhq_root is not None and str(ffhq_root).strip():
        p = Path(ffhq_root)
        return p if p.is_absolute() else (resolve_repo_root() / p)
    env_val = os.environ.get("DFG_FFHQ_ROOT", "").strip()
    if env_val:
        p = Path(env_val)
        return p if p.is_absolute() else (resolve_repo_root() / p)
    cand = Path(config_path)
    if not cand.is_absolute():
        cand = resolve_repo_root() / cand
    if cand.is_file():
        cfg = load_yaml_config(cand)
        raw = cfg.get("paths", {}).get("ffhq_256_root", "data/ffhq_256")
        p = Path(raw)
        return p if p.is_absolute() else (resolve_repo_root() / p)
    return resolve_repo_root() / "data" / "ffhq_256"


def check_ffhq_availability(
    manifest: pd.DataFrame | str | Path,
    ffhq_root: str | Path | None = None,
    config_path: str | Path = "configs/eval_cross_generator.yaml",
) -> dict[str, Any]:
    """Check whether ``ffhq_root`` exists and how many ``train`` fakes have matching ``XXXXX.png``."""
    df = manifest if isinstance(manifest, pd.DataFrame) else load_manifest(manifest)
    resolved_root = _resolve_ffhq_root(ffhq_root, config_path=config_path)

    train_fakes = df[(df["split"] == "train") & (df["label"] == 1)]
    val_test = df[df["split"].isin(["val", "test"])]
    protected_ids = {v for v in val_test["source_id"].astype(str) if v} | {
        v for v in val_test["target_id"].astype(str) if v
    }
    n_train_fakes = int(len(train_fakes))

    if not resolved_root.is_dir():
        return {
            "available": False,
            "status": "skipped_no_ffhq_root",
            "ffhq_root": resolved_root.as_posix(),
            "n_ffhq_files_indexed": 0,
            "n_train_fakes": n_train_fakes,
            "n_matched": 0,
            "match_rate_pct": 0.0,
            "n_protected_overlap": 0,
            "per_attack_matched": {},
            "note": (
                "Optional Phase 4 Exp A skipped cleanly because FFHQ 256x256 directory "
                f"does not exist at '{resolved_root.as_posix()}'. Set DFG_FFHQ_ROOT or "
                "pass --ffhq-root /path/to/ffhq_256 --enable-ffhq-paired whenever ready."
            ),
        }

    ffhq_stems: set[str] = set()
    for p in resolved_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            ffhq_stems.add(p.stem)

    n_matched = 0
    n_protected_overlap = 0
    per_attack: dict[str, dict[str, int]] = {}
    for atk, grp in train_fakes.groupby("attack", sort=True):
        src_ids = grp["source_id"].astype(str).tolist()
        matched_here = sum(1 for sid in src_ids if sid in ffhq_stems)
        overlap_here = sum(1 for sid in src_ids if (sid in ffhq_stems and sid in protected_ids))
        n_matched += matched_here
        n_protected_overlap += overlap_here
        per_attack[str(atk)] = {
            "n_train_fakes": int(len(src_ids)),
            "n_matched": int(matched_here),
        }

    match_rate = (100.0 * n_matched / n_train_fakes) if n_train_fakes > 0 else 0.0
    available = n_matched > 0 and n_protected_overlap == 0
    status = "ready" if available else ("leakage_risk" if n_protected_overlap > 0 else "no_matching_ids")
    return {
        "available": bool(available),
        "status": status,
        "ffhq_root": resolved_root.as_posix(),
        "n_ffhq_files_indexed": int(len(ffhq_stems)),
        "n_train_fakes": n_train_fakes,
        "n_matched": int(n_matched),
        "match_rate_pct": round(float(match_rate), 2),
        "n_protected_overlap": int(n_protected_overlap),
        "per_attack_matched": per_attack,
        "note": (
            f"Matched {n_matched}/{n_train_fakes} train fakes ({match_rate:.1f}%) with "
            f"{n_protected_overlap} val/test ID overlaps."
        ),
    }


def prepare_paired_training_manifest(
    manifest: pd.DataFrame | str | Path,
    ffhq_root: str | Path,
    output_manifest: str | Path,
    replace_train_reals: bool = True,
    require_all: bool = False,
) -> dict[str, Any]:
    """Build & save a zero-leakage FFHQ paired training manifest (train fakes only)."""
    df = manifest if isinstance(manifest, pd.DataFrame) else load_manifest(manifest)
    paired_df = build_paired_train_manifest(
        df=df,
        ffhq_root=ffhq_root,
        replace_train_reals=replace_train_reals,
        require_all=require_all,
    )
    verify_zero_subject_leakage(paired_df)
    out_p = save_manifest(paired_df, output_manifest)

    train_sub = paired_df[paired_df["split"] == "train"]
    n_train_fakes = int((train_sub["label"] == 1).sum())
    n_train_paired_reals = int(((train_sub["label"] == 0) & (train_sub["is_paired_real"])).sum())
    n_val = int((paired_df["split"] == "val").sum())
    n_test = int((paired_df["split"] == "test").sum())

    return {
        "status": "paired_manifest_created",
        "paired_manifest_csv": out_p.as_posix(),
        "ffhq_root": Path(ffhq_root).as_posix(),
        "n_total": int(len(paired_df)),
        "n_train_fakes": n_train_fakes,
        "n_train_paired_reals": n_train_paired_reals,
        "n_val_untouched": n_val,
        "n_test_untouched": n_test,
        "zero_subject_leakage_verified": True,
        "recommended_step03_command": (
            f"python3 run_step03.py --backbone clip_vit_l14 --ablation full_gend "
            f"--protocol cross_family --manifest {out_p.as_posix()} --face-crop --paired --resume"
        ),
    }


def _safe_mean(df: pd.DataFrame, col: str) -> float:
    if col not in df.columns or df[col].dropna().empty:
        return float("nan")
    return float(df[col].astype(float).mean())


def compare_unpaired_vs_paired_results(
    unpaired_results_dir: str | Path | None,
    paired_results_dir: str | Path | None,
    output_dir: str | Path,
    patch_cam_summary_csv: str | Path | None = None,
) -> dict[str, Any]:
    """Compare unpaired vs. FFHQ-paired Step 3 results when both directories exist."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    comp_csv = out_dir / "paired_vs_unpaired_comparison.csv"

    if unpaired_results_dir is None or paired_results_dir is None:
        return {
            "status": "skipped_no_paired_runs",
            "comparison_csv": None,
            "n_rows": 0,
            "note": "No paired Step 3 results directory supplied; comparison table skipped.",
        }

    unp_p = Path(unpaired_results_dir)
    par_p = Path(paired_results_dir)
    unp_files = sorted(unp_p.rglob("gend_test_results.csv")) if unp_p.is_dir() else []
    par_files = sorted(par_p.rglob("gend_test_results.csv")) if par_p.is_dir() else []
    if not unp_files or not par_files:
        return {
            "status": "skipped_no_paired_runs",
            "comparison_csv": None,
            "n_rows": 0,
            "note": (
                f"Expected gend_test_results.csv in both unpaired ({unp_p}) and paired ({par_p})."
            ),
        }

    unp_df = pd.concat([pd.read_csv(f) for f in unp_files], ignore_index=True)
    par_df = pd.concat([pd.read_csv(f) for f in par_files], ignore_index=True)

    cam_map: dict[str, float] = {}
    if patch_cam_summary_csv is not None and Path(patch_cam_summary_csv).is_file():
        try:
            cam_df = pd.read_csv(patch_cam_summary_csv)
            if "model_tag" in cam_df.columns and "final_cam_bord_pct_mean" in cam_df.columns:
                for r in cam_df.itertuples(index=False):
                    cam_map[str(r.model_tag)] = float(r.final_cam_bord_pct_mean)
        except Exception:
            pass

    rows: list[dict[str, Any]] = []
    group_cols = ["backbone", "protocol", "fold_name"]
    for key, u_grp in unp_df.groupby(group_cols, sort=True):
        bb, proto, fld = key
        p_grp = par_df[
            (par_df["backbone"] == bb)
            & (par_df["protocol"] == proto)
            & (par_df["fold_name"] == fld)
        ]
        if p_grp.empty:
            continue
        u_auc, p_auc = _safe_mean(u_grp, "AUROC"), _safe_mean(p_grp, "AUROC")
        u_eer, p_eer = _safe_mean(u_grp, "D_EER_pct"), _safe_mean(p_grp, "D_EER_pct")
        u_fnr, p_fnr = _safe_mean(u_grp, "FNR_pct"), _safe_mean(p_grp, "FNR_pct")
        rows.append(
            {
                "backbone": str(bb),
                "protocol": str(proto),
                "fold_name": str(fld),
                "unpaired_AUROC": u_auc,
                "paired_AUROC": p_auc,
                "delta_AUROC": p_auc - u_auc,
                "unpaired_D_EER_pct": u_eer,
                "paired_D_EER_pct": p_eer,
                "delta_D_EER_pct": p_eer - u_eer,
                "unpaired_FNR_pct": u_fnr,
                "paired_FNR_pct": p_fnr,
                "delta_FNR_pct": p_fnr - u_fnr,
                "unpaired_CAM_bord_pct": cam_map.get(f"{bb}_unpaired", float("nan")),
                "paired_CAM_bord_pct": cam_map.get(f"{bb}_paired", float("nan")),
            }
        )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(comp_csv, index=False)
    return {
        "status": "comparison_written" if not out_df.empty else "no_matching_folds",
        "comparison_csv": comp_csv.as_posix(),
        "n_rows": int(len(out_df)),
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 4.3: Optional FFHQ paired training manifest builder & unpaired-vs-paired comparison."
    )
    parser.add_argument(
        "--config",
        default="configs/eval_cross_generator.yaml",
        help="Step 4-5 YAML configuration.",
    )
    parser.add_argument("--manifest", required=True, help="Step 1 zero-leakage manifest CSV.")
    parser.add_argument("--ffhq-root", default=None, help="Path to FFHQ 256x256 folder.")
    parser.add_argument(
        "--enable-ffhq-paired",
        action="store_true",
        help="Build paired zero-leakage training manifest if FFHQ root exists.",
    )
    parser.add_argument(
        "--require-all",
        action="store_true",
        help="Raise an error if any train fake lacks a matching FFHQ XXXXX.png image.",
    )
    parser.add_argument("--unpaired-results", default=None, help="Step 3 unpaired results directory.")
    parser.add_argument("--paired-results", default=None, help="Step 3 paired results directory.")
    parser.add_argument("--patch-cam-summary", default=None, help="Optional Patch-CAM summary CSV.")
    parser.add_argument(
        "--output-dir",
        default="runs/step04_05_final_evaluation/paired_ffhq",
        help="Destination directory for status JSON, paired manifest, and comparison CSV.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    avail = check_ffhq_availability(
        manifest=args.manifest,
        ffhq_root=args.ffhq_root,
        config_path=args.config,
    )
    manifest_info: dict[str, Any] | None = None

    if args.enable_ffhq_paired and avail["available"]:
        stem = Path(args.manifest).stem.replace("_zero_leakage_manifest", "")
        out_manifest = out_dir / f"{stem}_paired_zero_leakage_manifest.csv"
        manifest_info = prepare_paired_training_manifest(
            manifest=args.manifest,
            ffhq_root=avail["ffhq_root"],
            output_manifest=out_manifest,
            replace_train_reals=True,
            require_all=args.require_all,
        )
    elif args.enable_ffhq_paired and not avail["available"]:
        print(f"[Step 4.3 INFO] --enable-ffhq-paired requested, but {avail['note']}")

    comp_info = compare_unpaired_vs_paired_results(
        unpaired_results_dir=args.unpaired_results,
        paired_results_dir=args.paired_results,
        output_dir=out_dir,
        patch_cam_summary_csv=args.patch_cam_summary,
    )

    payload = {
        "enabled": bool(args.enable_ffhq_paired),
        "status": (
            manifest_info["status"]
            if manifest_info is not None
            else avail["status"]
        ),
        "availability": avail,
        "paired_manifest": manifest_info,
        "comparison": comp_info,
    }
    status_path = out_dir / "paired_ffhq_status.json"
    status_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(
        f"[Step 4.3 OK] FFHQ paired helper status='{payload['status']}' | "
        f"matched={avail['n_matched']}/{avail['n_train_fakes']} ({avail['match_rate_pct']:.1f}%) -> {status_path}"
    )


if __name__ == "__main__":
    main()
