"""Minimal standalone helper to extract CLIP ViT-L/14 (1024-d) features and score/fit BIOSIG RBF-SVC.

Reuses the exact backbone loader, preprocessing, RBF-SVC model, and metrics from ``deepfake_gen``.

Examples:
  1) Score a CSV manifest (columns: path, label) with an existing .joblib RBF-SVC bundle:
       python3 handoff_partner/eval_clip_svc_helper.py \\
         --mode score \\
         --model clip_vit_l14_warping_to_latent_biosig_rbf_svc.joblib \\
         --manifest handoff_partner/df40_external_2000_split.csv \\
         --root-dir data/external_df40 \\
         --backbone clip_vit_l14

  2) Fit & evaluate CLIP ViT-L/14 + BIOSIG RBF-SVC on a custom train/val/test manifest:
       python3 handoff_partner/eval_clip_svc_helper.py \\
         --mode fit-eval \\
         --manifest handoff_partner/hqreenact_dev_12000_split.csv \\
         --root-dir . \\
         --backbone clip_vit_l14 \\
         --protocol cross_family \\
         --fold warping_to_latent \\
         --save-model runs/partner_svc_out/clip_svc.joblib
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from deepfake_gen.step01_data_preparation.s01_build_zero_leakage_manifest_and_protocols import (
    apply_protocol_fold,
    load_manifest,
)
from deepfake_gen.step06_ablations_and_external_eval.s05_paired_and_paper_enhancements import (
    extract_enhanced_external_features,
)
from deepfake_gen.step03_gend_training.s03_train_gend_colab_trainer import (
    resolve_protocol_fold,
)
from deepfake_gen.step06_ablations_and_external_eval.s01_biosig_classifiers_and_naive_cnn import (
    BiosigRBFSVCClassifier,
    _fit_and_calibrate_any,
    load_biosig_model_bundle,
    score_biosig_model_bundle,
)
from deepfake_gen.utils.metrics import compute_detection_metrics


def _load_any_manifest(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "path" not in df.columns or "label" not in df.columns:
        raise ValueError(f"Manifest {path} must contain at least 'path' and 'label' columns.")
    if "split" in df.columns and "attack" in df.columns:
        return load_manifest(path)
    df["label"] = df["label"].astype(int)
    for col, default in (
        ("attack", "custom"),
        ("family", "custom"),
        ("split", "test"),
        ("source_id", ""),
        ("target_id", ""),
        ("subject_group", ""),
        ("pair_id", ""),
        ("is_paired_real", False),
        ("paired_real_path", ""),
    ):
        if col not in df.columns:
            df[col] = default
    return df


def _extract_embeddings(
    df: pd.DataFrame,
    backbone: str,
    root_dir: str | Path | None,
    batch_size: int,
    device: str,
    seed: int,
) -> np.ndarray:
    feats = extract_enhanced_external_features(
        backbone_name=backbone,
        feature_mode="cls_1024",
        df=df,
        root_dir=root_dir,
        batch_size=batch_size,
        device=device,
        seed=seed,
    )
    return np.asarray(feats, dtype=np.float32)


def run_score(args: argparse.Namespace) -> dict[str, Any]:
    bundle = load_biosig_model_bundle(args.model)
    backbone = args.backbone or str(bundle.get("backbone", "clip_vit_l14"))
    df = _load_any_manifest(args.manifest)
    if args.split and "split" in df.columns:
        df = df[df["split"].astype(str) == str(args.split)].reset_index(drop=True)
    if df.empty:
        raise ValueError("No rows left to evaluate after filtering.")

    X = _extract_embeddings(df, backbone, args.root_dir, args.batch_size, args.device, args.seed)
    scores = score_biosig_model_bundle(bundle, X)
    y = df["label"].to_numpy(dtype=np.int64)
    thr_val = float(bundle.get("thr_val", 0.0))

    out: dict[str, Any] = {
        "mode": "score",
        "model": str(args.model),
        "backbone": backbone,
        "n_samples": int(len(y)),
        "thr_val": thr_val,
        "n_pred_fake_at_thr": int((scores >= thr_val).sum()),
        "pred_fake_rate_pct": round(100.0 * float((scores >= thr_val).mean()), 3),
    }
    if len(np.unique(y)) >= 2:
        metrics = compute_detection_metrics(y, scores, threshold=thr_val)
        out["metrics"] = {k: round(float(v), 4) for k, v in metrics.items()}
    else:
        only_cls = int(y[0])
        err_rate = float(((scores >= thr_val).astype(np.int64) != y).mean()) * 100.0
        out["single_class"] = only_cls
        out["error_rate_at_thr_pct"] = round(err_rate, 3)

    if args.save_scores_csv:
        sc_df = df.copy()
        sc_df["score_fake"] = scores
        sc_df["pred_at_thr"] = (scores >= thr_val).astype(int)
        Path(args.save_scores_csv).parent.mkdir(parents=True, exist_ok=True)
        sc_df.to_csv(args.save_scores_csv, index=False)
        out["scores_csv"] = str(args.save_scores_csv)
    return out


def run_fit_eval(args: argparse.Namespace) -> dict[str, Any]:
    df = _load_any_manifest(args.manifest)
    if args.protocol:
        fold = resolve_protocol_fold(args.protocol, fold_name=args.fold)
        splits = apply_protocol_fold(df, fold, real_policy="matched_attack")
        tr_df, va_df, te_df = splits["train"], splits["val"], splits["test"]
        fold_label = f"{args.protocol}/{fold.fold_name}"
    else:
        if "split" not in df.columns:
            raise ValueError("Manifest must contain a 'split' column (train/val/test) when --protocol is omitted.")
        tr_df = df[df["split"] == "train"].reset_index(drop=True)
        va_df = df[df["split"] == "val"].reset_index(drop=True)
        te_df = df[df["split"] == "test"].reset_index(drop=True)
        fold_label = "manifest_split"

    X_tr = _extract_embeddings(tr_df, args.backbone, args.root_dir, args.batch_size, args.device, args.seed)
    X_va = _extract_embeddings(va_df, args.backbone, args.root_dir, args.batch_size, args.device, args.seed)
    X_te = _extract_embeddings(te_df, args.backbone, args.root_dir, args.batch_size, args.device, args.seed)
    y_tr = tr_df["label"].to_numpy(dtype=np.int64)
    y_va = va_df["label"].to_numpy(dtype=np.int64)
    y_te = te_df["label"].to_numpy(dtype=np.int64)

    clf = BiosigRBFSVCClassifier(c_grid=(0.1, 1.0, 10.0), seed=args.seed)
    fit_info = _fit_and_calibrate_any(clf, X_tr, y_tr, X_va, y_va)
    thr_val = float(fit_info["thr_val"])
    te_scores = clf.predict_scores(X_te)
    te_metrics = compute_detection_metrics(y_te, te_scores, threshold=thr_val)

    out: dict[str, Any] = {
        "mode": "fit-eval",
        "backbone": args.backbone,
        "fold": fold_label,
        "n_train": int(len(y_tr)),
        "n_val": int(len(y_va)),
        "n_test": int(len(y_te)),
        "best_C": fit_info["best_c"],
        "val_AUROC": round(float(fit_info["val_AUROC"]), 4),
        "val_D_EER_pct": round(float(fit_info["val_D_EER_pct"]), 3),
        "thr_val": thr_val,
        "test_metrics": {k: round(float(v), 4) for k, v in te_metrics.items()},
    }

    if args.save_model:
        out_p = Path(args.save_model)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "stage": "Partner Custom Fit",
            "setup": "BIOSIG RBF-SVC",
            "backbone": args.backbone,
            "fold_name": fold_label,
            "thr_val": thr_val,
            "sklearn_estimator": clf._clf,
        }
        joblib.dump(payload, out_p, compress=3)
        out["saved_model"] = out_p.as_posix()
    return out


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Score or fit/eval CLIP ViT-L/14 + BIOSIG RBF-SVC on any CSV manifest.")
    p.add_argument("--mode", choices=["score", "fit-eval"], required=True)
    p.add_argument("--manifest", required=True, help="CSV manifest with at least 'path' and 'label' columns.")
    p.add_argument("--root-dir", default=None, help="Root folder resolving relative image paths in --manifest.")
    p.add_argument("--model", default=None, help="Path to a saved .joblib RBF-SVC bundle (required in --mode score).")
    p.add_argument("--backbone", default="clip_vit_l14", help="Backbone name (clip_vit_l14, dinov2_vit_l14, dummy_cpu).")
    p.add_argument("--split", default=None, help="Optional split filter (train/val/test) in --mode score.")
    p.add_argument("--protocol", choices=["cross_family", "nested_loao", "one_to_five", "multi_family_hq"], default=None)
    p.add_argument("--fold", default=None, help="Fold name within --protocol (default: first fold).")
    p.add_argument("--save-model", default=None, help="Optional output path to save fitted .joblib bundle.")
    p.add_argument("--save-scores-csv", default=None, help="Optional output CSV with per-image scores.")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    if args.mode == "score":
        if not args.model:
            raise SystemExit("--model is required when --mode score is selected.")
        res = run_score(args)
    else:
        res = run_fit_eval(args)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
