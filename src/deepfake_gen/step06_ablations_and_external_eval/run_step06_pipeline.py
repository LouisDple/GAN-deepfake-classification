"""Master Step 6 Orchestrator — Controlled Ablation Ladder, LoRA Q/V, Calibration & Tier 5 External Eval.

Execution order:
  [1] s01 (mode=biosig)    : Exact BIOSIG 2026 RBF-SVC & RF-1000T on cached Step 2 features (CPU < 1 min)
  [2] s01 (mode=cnn)       : Baseline 0 Naive ResNet-50 CNN on raw 256x256, no aug (GPU)
  [3] s02 (mode=ablations) : Controlled 1-variable-at-a-time ablations + LoRA Q/V + FFT neg control (GPU)
  [4] s02 (mode=calibrate) : Zero-cost Post-Hoc Calibration benchmark (CPU < 5 s)
  [5] s05 (enhancements)   : Step 6.5 Paper-Faithful Enhancements (Paired FFHQ + SLERP + Multi-Family + Ojha-Aug 768d/Multi-Layer) (GPU)
  [6] s03 (external eval)  : Public DF40 Tier 5 zero-shot external evaluation (fair crop, no double-crop) with 95% bootstrap CIs (GPU)
  [7] Step 4.2 Patch-CAM   : Optional spatial focus C/B comparison (LN-only vs LoRA Q/V vs FFT)
  [8] s04 (Step 6 report)  : Build Step 6 Markdown report, causal CSV & fig05-fig07
  [9] Step 5.4 Scoreboard  : Refresh final_master_scoreboard.md so Tier 5 includes empirical external rows
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from deepfake_gen.utils.io import detect_runtime_env, load_yaml_config, resolve_repo_root

_STEP6_MODS = {
    "s01": "deepfake_gen.step06_ablations_and_external_eval.s01_biosig_classifiers_and_naive_cnn",
    "s02": "deepfake_gen.step06_ablations_and_external_eval.s02_controlled_ablations_lora_and_calibration",
    "s03": "deepfake_gen.step06_ablations_and_external_eval.s03_external_dataset_builder_and_eval",
    "s04": "deepfake_gen.step06_ablations_and_external_eval.s04_build_step06_report_and_figures",
    "s05": "deepfake_gen.step06_ablations_and_external_eval.s05_paired_and_paper_enhancements",
    "patchcam": "deepfake_gen.step04_05_final_evaluation.s02_patch_cam_border_diagnostics",
    "step05": "deepfake_gen.step04_05_final_evaluation.s04_build_final_cross_generator_scoreboard",
}


def _load_cfg(config_path: str | Path) -> dict[str, Any]:
    p = Path(config_path)
    if not p.is_absolute():
        p = resolve_repo_root() / p
    return load_yaml_config(p) if p.is_file() else {}


def build_step06_commands(
    args: argparse.Namespace,
) -> tuple[list[tuple[str, list[str]]], dict[str, Path]]:
    """Build exact ordered commands for Step 6."""
    cfg = _load_cfg(args.config)
    paths_cfg = cfg.get("paths", {})
    runs_root = Path(paths_cfg.get("runs_root", "runs"))

    manifest_csv = (
        Path(args.manifest)
        if args.manifest
        else runs_root / "step01_data_preparation" / "manifests" / f"hqreenact_{args.subset}_zero_leakage_manifest.csv"
    )
    step02_feat_dir = Path(args.step02_features_dir or paths_cfg.get("step02_features_dir", runs_root / "step02_ojha_baselines" / "features"))
    step02_res_dir = Path(args.step02_results_dir or paths_cfg.get("step02_results_dir", runs_root / "step02_ojha_baselines" / "results"))
    step03_dir = Path(args.step03_runs_dir or paths_cfg.get("step03_runs_dir", runs_root / "step03_gend_training"))
    step04_05_dir = Path(args.step04_05_runs_dir or paths_cfg.get("step04_05_runs_dir", runs_root / "step04_05_final_evaluation"))
    out_root = Path(args.output_root or paths_cfg.get("step06_runs_dir", runs_root / "step06_ablations_and_external_eval"))
    ext_dir = Path(args.external_dir or paths_cfg.get("external_data_root", "data/external_df40"))
    ffhq_dir = Path(getattr(args, "ffhq_dir", None) or paths_cfg.get("ffhq_256_root", "data/ffhq_256"))

    py = sys.executable
    steps: list[tuple[str, list[str]]] = []

    # [1] BIOSIG-exact RBF-SVC & RF-1000T on cached Step 2 .npy features (CPU-friendly!)
    if not getattr(args, "skip_biosig", False):
        cmd_bio = [
            py, "-m", _STEP6_MODS["s01"],
            "--config", str(args.config),
            "--mode", "biosig",
            "--manifest", manifest_csv.as_posix(),
            "--features-dir", step02_feat_dir.as_posix(),
            "--subset-tag", str(args.subset),
            "--output-dir", out_root.as_posix(),
            "--seed", str(args.seed),
        ]
        if getattr(args, "rf_estimators", None) is not None:
            cmd_bio.extend(["--rf-estimators", str(args.rf_estimators)])
        steps.append(("Step 6.1a — BIOSIG-Exact RBF-SVC & RF-1000T on Cached Features (CPU)", cmd_bio))

    # [2] Baseline 0 Naive CNN (ResNet-50)
    if (not args.cpu_only) and (not getattr(args, "skip_cnn", False)):
        cmd_cnn = [
            py, "-m", _STEP6_MODS["s01"],
            "--config", str(args.config),
            "--mode", "cnn",
            "--arch", str(getattr(args, "cnn_arch", "resnet50")),
            "--manifest", manifest_csv.as_posix(),
            "--output-dir", out_root.as_posix(),
            "--device", str(args.device),
            "--seed", str(args.seed),
        ]
        if args.root_dir:
            cmd_cnn.extend(["--root-dir", str(args.root_dir)])
        if args.dry_run:
            cmd_cnn.append("--dry-run")
        steps.append((f"Step 6.1b — Baseline 0 Naive CNN ({getattr(args, 'cnn_arch', 'resnet50')}, raw 256, no aug)", cmd_cnn))

    # [3] Controlled Ablation Ladder + LoRA Q/V + FFT
    if (not args.cpu_only) and (not getattr(args, "skip_ablations", False)):
        cmd_abl = [
            py, "-m", _STEP6_MODS["s02"],
            "--config", str(args.config),
            "--mode", "ablations",
            "--manifest", manifest_csv.as_posix(),
            "--backbone", str(args.backbone),
            "--lora-rank", str(getattr(args, "lora_rank", 4)),
            "--output-dir", out_root.as_posix(),
            "--device", str(args.device),
            "--seed", str(args.seed),
        ]
        if args.root_dir:
            cmd_abl.extend(["--root-dir", str(args.root_dir)])
        if getattr(args, "ablation_ids", None):
            cmd_abl.extend(["--ablation-ids", *[str(a) for a in args.ablation_ids]])
        if args.dry_run:
            cmd_abl.append("--dry-run")
        steps.append((f"Step 6.2a — Controlled Ablation Ladder & LoRA Q/V ({args.backbone})", cmd_abl))

    # [4] Zero-cost Post-Hoc Calibration benchmark (CPU)
    if not getattr(args, "skip_calibration", False):
        cmd_cal = [
            py, "-m", _STEP6_MODS["s02"],
            "--config", str(args.config),
            "--mode", "calibrate",
            "--manifest", manifest_csv.as_posix(),
            "--features-dir", step02_feat_dir.as_posix(),
            "--biosig-models-dir", (out_root / "biosig_classifiers" / "biosig_models").as_posix(),
            "--output-dir", out_root.as_posix(),
            "--seed", str(args.seed),
        ]
        steps.append(("Step 6.2b — Zero-Cost Post-Hoc Calibration Benchmark (CPU)", cmd_cal))

    # [4b] Step 6.5 Paper-Faithful Enhancements (Paired FFHQ + SLERP + Multi-Family + Ojha-Aug 768d/Multi-Layer)
    if (not args.cpu_only) and (not getattr(args, "skip_enhancements", False)):
        cmd_enh = [
            py, "-m", _STEP6_MODS["s05"],
            "--config", str(args.config),
            "--manifest", manifest_csv.as_posix(),
            "--ffhq-dir", ffhq_dir.as_posix(),
            "--ffhq-repo-id", str(getattr(args, "ffhq_repo_id", "merkol/ffhq-256")),
            "--step03-runs-dir", step03_dir.as_posix(),
            "--output-dir", (out_root / "paper_enhancements").as_posix(),
            "--backbone", str(args.backbone),
            "--secondary-backbone", str(getattr(args, "secondary_backbone", "dinov2_vit_l14")),
            "--device", str(args.device),
            "--seed", str(args.seed),
        ]
        if args.root_dir:
            cmd_enh.extend(["--root-dir", str(args.root_dir)])
        if args.dry_run:
            cmd_enh.append("--dry-run")
        steps.append((f"Step 6.2c — Paper Enhancements: Paired FFHQ + SLERP + Ojha-Aug 768d/Multi-Layer ({args.backbone})", cmd_enh))

    # [5] Lightweight External Cross-Dataset Tier 5 Eval (DF40 / Celeb-DF, Fair Crop — No Double-Crop!)
    if (not args.cpu_only) and (not getattr(args, "skip_external", False)):
        cmd_ext = [
            py, "-m", _STEP6_MODS["s03"],
            "--config", str(args.config),
            "--preset", str(getattr(args, "external_preset", "df40_val_hf")),
            "--external-dir", ext_dir.as_posix(),
            "--n-samples", str(getattr(args, "external_n_samples", 2000)),
            "--n-bootstrap", str(getattr(args, "n_bootstrap", 1000)),
            "--manifest", manifest_csv.as_posix(),
            "--biosig-models-dir", (out_root / "biosig_classifiers" / "biosig_models").as_posix(),
            "--naive-cnn-dir", (out_root / "naive_cnn").as_posix(),
            "--step03-runs-dir", step03_dir.as_posix(),
            "--step06-ablations-dir", (out_root / "ablations").as_posix(),
            "--step06-enhancements-dir", (out_root / "paper_enhancements").as_posix(),
            "--output-dir", (out_root / "external_eval").as_posix(),
            "--device", str(args.device),
            "--seed", str(args.seed),
        ]
        if args.root_dir:
            cmd_ext.extend(["--root-dir", str(args.root_dir)])
        if getattr(args, "external_manifest", None):
            cmd_ext.extend(["--external-manifest", str(args.external_manifest)])
        steps.append((f"Step 6.3 — Tier 5 External Cross-Dataset Eval ({getattr(args, 'external_preset', 'df40_val_hf')})", cmd_ext))

    # [6] Patch-CAM comparison on Step 6 LoRA Q/V checkpoints (GPU; skip if ablations skipped & none exist)
    lora_ckpt_root = out_root / "ablations" / "checkpoints" / "O1_lora_qv_gend"
    can_run_pc = (not getattr(args, "skip_ablations", False)) or lora_ckpt_root.is_dir()
    if (not args.cpu_only) and (not getattr(args, "skip_patch_cam", False)) and can_run_pc:
        cmd_pc = [
            py, "-m", _STEP6_MODS["patchcam"],
            "--runs-dir", (out_root / "ablations" / "checkpoints").as_posix(),
            "--manifest", manifest_csv.as_posix(),
            "--backbone", str(args.backbone),
            "--ablation", "lora_qv",
            "--protocol", "cross_family",
            "--curated-attacks", "auto",
            "--output-dir", (out_root / "patch_cam_ablations").as_posix(),
            "--device", str(args.device),
            "--seed", str(args.seed),
        ]
        if args.root_dir:
            cmd_pc.extend(["--root-dir", str(args.root_dir)])
        if args.no_plots:
            cmd_pc.append("--no-plots")
        if args.dry_run:
            cmd_pc.append("--dry-run")
        steps.append(("Step 6.3b — Patch-CAM Spatial Focus Verification on LoRA Q/V", cmd_pc))

    # [7] Step 6 Report & Figures (CPU)
    cmd_rep = [
        py, "-m", _STEP6_MODS["s04"],
        "--config", str(args.config),
        "--step06-dir", out_root.as_posix(),
        "--step02-results-dir", step02_res_dir.as_posix(),
        "--step03-runs-dir", step03_dir.as_posix(),
        "--step04-05-runs-dir", step04_05_dir.as_posix(),
    ]
    if args.no_plots:
        cmd_rep.append("--no-plots")
    steps.append(("Step 6.4 — Build Step 6 Causal Ablation & Tier 5 Report + Figures", cmd_rep))

    # [8] Refresh Step 5 Master Scoreboard with Empirical Tier 5 External Results (CPU)
    cmd_s5 = [
        py, "-m", _STEP6_MODS["step05"],
        "--step02-results-dir", step02_res_dir.as_posix(),
        "--step03-results-dir", step03_dir.as_posix(),
        "--ensemble-dir", (step04_05_dir / "ensemble").as_posix(),
        "--patch-cam-dir", (step04_05_dir / "patch_cam").as_posix(),
        "--paired-ffhq-dir", (step04_05_dir / "paired_ffhq").as_posix(),
        "--step06-dir", out_root.as_posix(),
        "--output-dir", (step04_05_dir / "scoreboard").as_posix(),
    ]
    if args.no_plots:
        cmd_s5.append("--no-plots")
    steps.append(("Step 6.5 — Refresh Master Scoreboard (Step 5) with Empirical Tier 5 Rows", cmd_s5))

    outputs = {
        "output_root": out_root,
        "report_md": out_root / "report" / "step06_ablation_and_external_report.md",
        "ladder_csv": out_root / "report" / "step06_causal_ablation_ladder.csv",
        "external_csv": out_root / "external_eval" / "external_eval_summary.csv",
        "scoreboard_md": step04_05_dir / "scoreboard" / "final_master_scoreboard.md",
    }
    return steps, outputs


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Step 6 Controlled Ablations, BIOSIG Classifiers, LoRA Q/V & External Tier 5 Pipeline."
    )
    parser.add_argument("--config", default="configs/exp_step06_ablations_external.yaml")
    parser.add_argument("--subset", choices=["fast_debug", "dev", "full"], default="dev")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--root-dir", default=None)
    parser.add_argument("--step02-features-dir", default=None)
    parser.add_argument("--step02-results-dir", default=None)
    parser.add_argument("--step03-runs-dir", default=None)
    parser.add_argument("--step04-05-runs-dir", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--backbone", default="clip_vit_l14")
    parser.add_argument("--secondary-backbone", default="dinov2_vit_l14")
    parser.add_argument("--cnn-arch", default="resnet50")
    parser.add_argument("--lora-rank", type=int, default=4)
    parser.add_argument("--rf-estimators", type=int, default=None)
    parser.add_argument("--ablation-ids", nargs="+", default=None)
    parser.add_argument("--ffhq-dir", default=None, help="Directory for paired FFHQ-256 train source PNGs.")
    parser.add_argument("--ffhq-repo-id", default="merkol/ffhq-256", help="Public HF dataset ID for paired FFHQ-256.")
    parser.add_argument("--external-preset", default="df40_val_hf")
    parser.add_argument("--external-dir", default=None)
    parser.add_argument("--external-manifest", default=None)
    parser.add_argument("--external-n-samples", type=int, default=2000)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--cpu-only", action="store_true", help="Run CPU-only steps (BIOSIG SVC/RF + Calibration + Reports).")
    parser.add_argument("--skip-biosig", action="store_true")
    parser.add_argument("--skip-cnn", action="store_true")
    parser.add_argument("--skip-ablations", action="store_true")
    parser.add_argument("--skip-calibration", action="store_true")
    parser.add_argument("--skip-enhancements", action="store_true")
    parser.add_argument("--skip-external", action="store_true")
    parser.add_argument("--skip-patch-cam", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    env = detect_runtime_env()
    print("=" * 80)
    print("STEP 6 PIPELINE — CONTROLLED ABLATIONS, BIOSIG CLASSIFIERS & TIER 5 EXTERNAL EVAL")
    print("=" * 80)
    print(f"Runtime : {'Colab' if env['in_colab'] else 'Local'} | CUDA={env['cuda_available']} | cpu_only={args.cpu_only}")
    env_sub = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"),
    }
    steps, outputs = build_step06_commands(args)
    out_root = outputs["output_root"]
    log_path = out_root / "step06_pipeline_last.log"
    t0 = time.perf_counter()
    log_lines: list[str] = []

    def _emit(msg: str, end: str = "\n") -> None:
        print(msg, end=end, flush=True)
        log_lines.append(msg + end)

    for i, (label, cmd) in enumerate(steps, start=1):
        _emit(f"\n>>> [{i}/{len(steps)}] {label}")
        _emit(f"    Command: {' '.join(cmd)}")
        if args.dry_run:
            continue
        ts = time.perf_counter()
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env_sub,
        )
        assert proc.stdout is not None
        step_tail: list[str] = []
        for line in proc.stdout:
            print(line, end="", flush=True)
            log_lines.append(line)
            step_tail.append(line)
            if len(step_tail) > 80:
                step_tail.pop(0)
        rc = proc.wait()
        if rc != 0:
            try:
                out_root.mkdir(parents=True, exist_ok=True)
                log_path.write_text("".join(log_lines), encoding="utf-8")
                sys.stderr.write(
                    f"\n[STEP 6 FAILED] Step [{i}/{len(steps)}] ({label}) exited with code {rc}.\n"
                    f"Full log saved to: {log_path}\n"
                    f"--- Last output ---\n{''.join(step_tail[-40:])}\n"
                )
                sys.stderr.flush()
            except OSError:
                pass
            raise subprocess.CalledProcessError(rc, cmd)
        _emit(f"<<< [{i}/{len(steps)}] Finished in {time.perf_counter() - ts:.2f}s")
    if args.dry_run:
        print("\n[DRY RUN] No sub-commands were executed.", flush=True)
    else:
        try:
            out_root.mkdir(parents=True, exist_ok=True)
            log_path.write_text("".join(log_lines), encoding="utf-8")
        except OSError:
            pass
        print(f"\n[STEP 6 COMPLETE] Succeeded in {time.perf_counter() - t0:.2f}s -> {outputs['report_md']}", flush=True)


if __name__ == "__main__":
    main()
