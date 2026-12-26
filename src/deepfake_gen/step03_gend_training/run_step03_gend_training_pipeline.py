"""Master Step 3 Orchestrator — Runs Steps 3.1 -> 3.2 -> 3.3 -> 3.4 in Strict Order.

================================================================================
WHAT THIS ORCHESTRATOR DOES (IN EXACT EXECUTION ORDER)
================================================================================
  [1] s01_gend_hyperspherical_losses.py
      -> Self-checks GenD hyperspherical losses (CE + 0.1*L_align + 0.5*L_uniform)
         with float32 pairwise distances and edge-case stability.
  [2] s02_gend_layernorm_classifier.py
      -> Verifies GenD LayerNorm-only PEFT parameter budget (~0.03% trainable params)
         and forward CLS shape (B, 1024) for the requested backbone & ablation.
  [3] s03_train_gend_colab_trainer.py (one run per selected fold; skipped if --skip-train)
      -> Trains GenD with Adam (weight_decay=0), cosine cyclic LR (1e-5 -> 3e-4 -> 1e-5),
         automatic Colab Pro bfloat16 (or T4 fp16 + gradient checkpointing), strict
         unseen-generator validation checkpointing (<1 MB last.pt & best_crossgen.pt),
         and automatic --resume support.
  [4] s04_evaluate_gend_checkpoints.py
      -> Evaluates saved <1 MB best_crossgen.pt checkpoints on unseen test generators
         and GenD Sec. 4.6 degradations (clean, JPEG, blur, resize), comparing Setup 3/4
         side-by-side against Step 2 Ojha baselines in gend_step03_summary.md.

================================================================================
LOCAL CPU vs. GOOGLE COLAB PRO GPU WARNINGS
================================================================================
- **LOCAL LINUX CPU (Recommended ONLY for --dry-run / dummy_cpu / --skip-train):**
  Always validate locally first with ``--backbone dummy_cpu --dry-run --device cpu --max-steps 2``
  before pushing to GitHub.
- **GOOGLE COLAB PRO GPU (MANDATORY for real CLIP ViT-L/14 & DINOv2 ViT-L/14 training):**
  Training 20 epochs of ViT-L/14 on 12,000 images takes ~5–15 minutes per fold on
  Colab Pro L4/A100 in native ``bfloat16`` (vs. many hours on CPU). Open
  ``colab/03_step03_gend_training.ipynb`` which unpacks ``DRIVE_PROJECT_DIR/data.tar.gz``
  to fast local ``/content/data/`` SSD and saves lightweight ``<1 MB`` checkpoints to Drive.

================================================================================
HOW TO EXECUTE IN YOUR UBUNTU TERMINAL (SIMPLE COMMANDS)
================================================================================
1. Instant local CPU smoke test (zero downloads, zero GPU):
     python3 run_step03.py --backbone dummy_cpu --subset fast_debug --dry-run --device cpu --max-steps 2

2. Full GenD training on Google Colab Pro (CLIP ViT-L/14, Cross-Family, dev):
     python3 run_step03.py --backbone clip_vit_l14 --ablation full_gend --protocol cross_family --subset dev --face-crop --resume

3. GenD Setup 3 ablation (LayerNorm + CE only, without L2 norm / UA loss):
     python3 run_step03.py --backbone clip_vit_l14 --ablation ln_ce_only --protocol cross_family --subset dev --face-crop --resume

4. Re-evaluate already-trained <1 MB checkpoints without retraining:
     python3 run_step03.py --backbone clip_vit_l14 --protocol cross_family --subset dev --skip-train

================================================================================
CLI OPTIONS
================================================================================
  --config PATH              Experiment YAML config (auto-selected per backbone if omitted)
  --backbone NAME            clip_vit_l14 (default) | dinov2_vit_l14 | dummy_cpu
  --ablation MODE            full_gend (default) | ln_ce_only | linear_probe | fft_neg_control
  --protocol NAME            cross_family (default) | nested_loao | one_to_five
  --folds NAME [NAME ...]    Specific folds to train/eval (default: all folds of --protocol)
  --subset NAME              fast_debug | dev (default) | full
  --manifest PATH            Step 1 manifest CSV override
  --root-dir PATH            Root folder resolving relative manifest paths (e.g. /content on Colab)
  --runs-dir PATH            Step 3 runs root (default: runs/step03_gend_training)
  --step02-results-dir PATH  Step 2 Ojha results root for Table 6 comparison
  --degradations DEG [...]   Sec. 4.6 evaluation degradations (default from YAML)
  --epochs INT               Override training epochs (default from YAML: 20)
  --batch-size INT           Override effective batch size (default from YAML: 128)
  --logit-scale-init FLOAT   Optional learnable cosine logit scale (e.g. 10.0; default: None = exact 1.0)
  --face-crop                Apply aligned 1.3x face crop -> 224x224 during train & eval
  --paired                   Enable Step 1 PairedBatchSampler (Phase 4 FFHQ paired training)
  --device NAME              auto (default) | cpu | cuda
  --resume                   Resume each fold from <fold_dir>/last.pt if present
  --skip-train               Skip s03 training and run s04 evaluation on saved checkpoints
  --no-plots                 Disable matplotlib PNG plot generation in s04
  --dry-run                  Preview ordered commands & run --dry-run smoke flags without full training
  --max-steps INT            Max mini-batches per epoch under --dry-run (default: 2)
  --seed INT                 Deterministic random seed (default: 42)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from deepfake_gen.step01_data_preparation.s01_build_zero_leakage_manifest_and_protocols import (
    get_protocol_folds,
)
from deepfake_gen.step02_ojha_baselines.s01_vision_backbone_loader import BACKBONE_SPECS
from deepfake_gen.step03_gend_training.s02_gend_layernorm_classifier import ABLATION_MODES
from deepfake_gen.step03_gend_training.s03_train_gend_colab_trainer import (
    default_config_for_backbone,
)
from deepfake_gen.utils.io import detect_runtime_env, load_yaml_config

_STEP_MODULES = {
    "s01": "deepfake_gen.step03_gend_training.s01_gend_hyperspherical_losses",
    "s02": "deepfake_gen.step03_gend_training.s02_gend_layernorm_classifier",
    "s03": "deepfake_gen.step03_gend_training.s03_train_gend_colab_trainer",
    "s04": "deepfake_gen.step03_gend_training.s04_evaluate_gend_checkpoints",
}


def _resolve_degradations(raw_degs: list[str] | None, cfg: dict[str, Any]) -> list[str]:
    if raw_degs:
        out: list[str] = []
        for item in raw_degs:
            for token in str(item).split(","):
                clean = token.strip()
                if clean and clean not in out:
                    out.append(clean)
        return out
    return list(
        cfg.get("evaluation", {}).get(
            "degradations",
            [
                "clean",
                "jpeg_q80",
                "jpeg_q60",
                "jpeg_q40",
                "blur_sigma_1",
                "blur_sigma_2",
                "resize_112",
                "resize_64",
            ],
        )
    )


def build_step03_commands(
    args: argparse.Namespace,
) -> tuple[list[tuple[str, list[str]]], dict[str, Path]]:
    """Construct the exact ordered list of ``(step_label, argv)`` commands for Step 3."""
    cfg_path = args.config or default_config_for_backbone(args.backbone)
    cfg = load_yaml_config(cfg_path)

    runs_root = Path(cfg.get("paths", {}).get("runs_root", "runs"))
    step03_dir = (
        Path(args.runs_dir)
        if args.runs_dir
        else Path(cfg.get("paths", {}).get("step03_runs_root", runs_root / "step03_gend_training"))
    )
    step02_results_dir = (
        Path(args.step02_results_dir)
        if args.step02_results_dir
        else Path(
            cfg.get("paths", {}).get(
                "step02_results_root", runs_root / "step02_ojha_baselines" / "results"
            )
        )
    )

    manifest_csv = (
        Path(args.manifest)
        if args.manifest
        else runs_root
        / "step01_data_preparation"
        / "manifests"
        / f"hqreenact_{args.subset}_zero_leakage_manifest.csv"
    )

    all_protocol_folds = get_protocol_folds(args.protocol)
    valid_fold_names = [f.fold_name for f in all_protocol_folds]
    if args.folds:
        selected_folds: list[str] = []
        for item in args.folds:
            for tok in str(item).split(","):
                name = tok.strip()
                if not name:
                    continue
                if name not in valid_fold_names:
                    raise ValueError(
                        f"Unknown fold '{name}' for protocol '{args.protocol}'. "
                        f"Expected one of {valid_fold_names}."
                    )
                if name not in selected_folds:
                    selected_folds.append(name)
    else:
        selected_folds = valid_fold_names

    degradations = _resolve_degradations(args.degradations, cfg)
    eval_out_dir = step03_dir / "results" / args.backbone / args.protocol

    py = sys.executable
    steps: list[tuple[str, list[str]]] = []

    # Step 3.1: Hyperspherical loss self-check
    cmd_s01 = [
        py,
        "-m",
        _STEP_MODULES["s01"],
        "--seed",
        str(args.seed),
    ]
    steps.append(("Step 3.1 — GenD Hyperspherical Losses Self-Check (fp32 L_align + L_uniform)", cmd_s01))

    # Step 3.2: LayerNorm classifier & ~0.03% parameter budget check
    s02_backbone = "dummy_cpu" if (args.dry_run and args.device == "cpu" and args.backbone != "dummy_cpu") else args.backbone
    cmd_s02 = [
        py,
        "-m",
        _STEP_MODULES["s02"],
        "--backbone",
        str(s02_backbone),
        "--ablation",
        str(args.ablation),
        "--device",
        str(args.device),
    ]
    if getattr(args, "logit_scale_init", None) is not None:
        cmd_s02.extend(["--logit-scale-init", str(args.logit_scale_init)])
    steps.append((f"Step 3.2 — GenD LayerNorm Classifier Check ({s02_backbone}, {args.ablation})", cmd_s02))

    # Step 3.3: Train one fold at a time (skipped when --skip-train is set)
    fold_dirs: list[Path] = []
    if not args.skip_train:
        for fold_name in selected_folds:
            fold_dir = step03_dir / "checkpoints" / args.backbone / args.ablation / args.protocol / fold_name
            fold_dirs.append(fold_dir)
            cmd_s03 = [
                py,
                "-m",
                _STEP_MODULES["s03"],
                "--config",
                str(cfg_path),
                "--manifest",
                manifest_csv.as_posix(),
                "--backbone",
                str(args.backbone),
                "--ablation",
                str(args.ablation),
                "--protocol",
                str(args.protocol),
                "--fold",
                str(fold_name),
                "--output-dir",
                fold_dir.as_posix(),
                "--device",
                str(args.device),
                "--seed",
                str(args.seed),
            ]
            if args.root_dir:
                cmd_s03.extend(["--root-dir", str(args.root_dir)])
            if args.epochs is not None:
                cmd_s03.extend(["--epochs", str(args.epochs)])
            if args.batch_size is not None:
                cmd_s03.extend(["--batch-size", str(args.batch_size)])
            if getattr(args, "logit_scale_init", None) is not None:
                cmd_s03.extend(["--logit-scale-init", str(args.logit_scale_init)])
            if args.face_crop:
                cmd_s03.append("--face-crop")
            if args.paired:
                cmd_s03.append("--paired")
            if args.resume:
                cmd_s03.append("--resume")
            if args.dry_run:
                cmd_s03.extend(["--dry-run", "--max-steps", str(args.max_steps)])
            steps.append(
                (f"Step 3.3 — Train GenD ({args.backbone} | {args.ablation} | {args.protocol}/{fold_name})", cmd_s03)
            )

    # Step 3.4: Evaluate saved <1 MB checkpoints on unseen test generators & Sec. 4.6 degradations
    cmd_s04 = [
        py,
        "-m",
        _STEP_MODULES["s04"],
        "--runs-dir",
        step03_dir.as_posix(),
        "--manifest",
        manifest_csv.as_posix(),
        "--config",
        str(cfg_path),
        "--backbone",
        str(args.backbone),
        "--protocol",
        str(args.protocol),
        "--degradations",
        ",".join(degradations),
        "--step02-results-dir",
        step02_results_dir.as_posix(),
        "--output-dir",
        eval_out_dir.as_posix(),
        "--device",
        str(args.device),
        "--seed",
        str(args.seed),
    ]
    if args.root_dir:
        cmd_s04.extend(["--root-dir", str(args.root_dir)])
    if args.no_plots:
        cmd_s04.append("--no-plots")
    if args.dry_run:
        cmd_s04.extend(["--dry-run", "--max-batches", str(args.max_steps)])
    steps.append(
        (f"Step 3.4 — Evaluate GenD Checkpoints & Compare vs Step 2 ({args.backbone} | {args.protocol})", cmd_s04)
    )

    outputs: dict[str, Path] = {
        "manifest_csv": manifest_csv,
        "step03_runs_dir": step03_dir,
        "eval_out_dir": eval_out_dir,
        "summary_md": eval_out_dir / "gend_step03_summary.md",
        "ablation_csv": eval_out_dir / "gend_ablation_comparison.csv",
    }
    if fold_dirs:
        outputs["first_fold_dir"] = fold_dirs[0]
    return steps, outputs


def _print_environment_and_colab_warnings(args: argparse.Namespace) -> None:
    env = detect_runtime_env()
    print("=" * 80)
    print("STEP 3 PIPELINE — GEND CORE (LN-TUNING ~0.03% + L2 ALIGNMENT & UNIFORMITY)")
    print("=" * 80)
    print(
        f"Runtime detected : {'Google Colab' if env['in_colab'] else 'Local machine'} | "
        f"CUDA={env['cuda_available']} | GPU={env['gpu_name'] or 'None (CPU-only)'} | "
        f"Recommended dtype={env['recommended_dtype']}"
    )
    print(
        f"Configuration    : backbone={args.backbone} | ablation={args.ablation} | "
        f"protocol={args.protocol} | subset={args.subset} | face_crop={args.face_crop} | "
        f"resume={args.resume} | skip_train={args.skip_train}"
    )

    is_real_backbone = args.backbone != "dummy_cpu"
    if (not env["cuda_available"]) and is_real_backbone and (not args.skip_train) and (not args.dry_run):
        print(
            "\n[WARNING — COLAB PRO GPU REQUIRED FOR REAL VIT-L/14 TRAINING]\n"
            f"  You selected '--backbone {args.backbone}' on a CPU-only machine!\n"
            "  Training 20 epochs of ViT-L/14 on 12,000 images takes hours on CPU vs. ~5–15 min\n"
            "  on Google Colab Pro L4/A100 in native bfloat16.\n"
            "  Recommended workflow:\n"
            "    1. Test locally with: python3 run_step03.py --backbone dummy_cpu --subset fast_debug --dry-run --device cpu --max-steps 2\n"
            "    2. Train real CLIP/DINOv2 on Colab Pro using: colab/03_step03_gend_training.ipynb"
        )
    elif args.backbone == "dummy_cpu":
        print(
            "\n[INFO — LOCAL CPU SMOKE MODE] Using lightweight 'dummy_cpu' model (zero downloads, zero GPU)."
        )
    print("=" * 80)


def _print_colab_handoff_banner(args: argparse.Namespace, outputs: dict[str, Path]) -> None:
    print("\n" + "=" * 80)
    print("[COLAB PRO HANDOFF — STEP 3 GEND TRAINING & <1 MB CHECKPOINT SYNC]")
    print("=" * 80)
    print(
        "1. Open colab/03_step03_gend_training.ipynb on Google Colab Pro (L4 24 GB or A100 40 GB).\n"
        "2. Cell 3 unpacks your existing DRIVE_PROJECT_DIR/data.tar.gz directly to local /content/data/\n"
        "   SSD (~20s once per session) so all 20 epochs train at maximum GPU speed.\n"
        "3. Cell 4 trains with --resume and writes ONLY trainable LayerNorm + linear head weights\n"
        "   (<1 MB last.pt & best_crossgen.pt) + CSVs/Markdown directly to synced Google Drive:\n"
        f"     Runs folder : {outputs['step03_runs_dir']}\n"
        f"     Summary MD  : {outputs['summary_md']}\n"
        "4. Compare Setup 3 (--ablation ln_ce_only) vs Setup 4 (--ablation full_gend) directly\n"
        "   against your Step 2 Ojha baselines (especially jpeg_q40 & blur_sigma_2!)."
    )
    print("=" * 80)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Step 3 GenD pipeline (s01 -> s02 -> s03 -> s04) in strict order."
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Experiment YAML config (default: exp_gend_dino.yaml for dinov2 else exp_gend_clip.yaml).",
    )
    parser.add_argument(
        "--backbone",
        choices=sorted(BACKBONE_SPECS.keys()),
        default="clip_vit_l14",
        help="Vision backbone (default: clip_vit_l14; use dummy_cpu for local CPU dry-runs).",
    )
    parser.add_argument(
        "--ablation",
        choices=list(ABLATION_MODES),
        default="full_gend",
        help="GenD ablation setup (default: full_gend).",
    )
    parser.add_argument(
        "--protocol",
        choices=["cross_family", "nested_loao", "one_to_five"],
        default="cross_family",
        help="Cross-generator protocol (default: cross_family).",
    )
    parser.add_argument(
        "--folds",
        nargs="+",
        default=None,
        help="Optional subset of fold names within --protocol (default: all folds of protocol).",
    )
    parser.add_argument(
        "--subset",
        choices=["fast_debug", "dev", "full"],
        default="dev",
        help="Step 1 subset preset (default: dev = 12,000 images).",
    )
    parser.add_argument("--manifest", default=None, help="Explicit Step 1 manifest CSV path.")
    parser.add_argument(
        "--root-dir",
        default=None,
        help="Root directory resolving relative manifest paths (e.g. /content after unpacking data.tar.gz).",
    )
    parser.add_argument(
        "--runs-dir",
        default=None,
        help="Override Step 3 runs directory (default: runs/step03_gend_training).",
    )
    parser.add_argument(
        "--step02-results-dir",
        default=None,
        help="Override Step 2 Ojha results root for side-by-side Table 6 ablation comparison.",
    )
    parser.add_argument(
        "--degradations",
        nargs="+",
        default=None,
        help="Sec. 4.6 evaluation degradations (default from YAML).",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override total training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override effective batch size.")
    parser.add_argument(
        "--logit-scale-init",
        type=float,
        default=None,
        help="Optional learnable cosine logit scale init (e.g. 10.0; default: None = exact 1.0).",
    )
    parser.add_argument(
        "--face-crop",
        action="store_true",
        help="Apply aligned 1.3x face crop -> 224x224 during training & evaluation.",
    )
    parser.add_argument(
        "--paired",
        action="store_true",
        help="Enable Step 1 PairedBatchSampler (GenD Sec. 4.4 paired training).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Compute device (default: auto).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from <fold_dir>/last.pt if it exists.",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Skip Step 3.3 training and evaluate already-saved checkpoints in Step 3.4.",
    )
    parser.add_argument("--no-plots", action="store_true", help="Disable PNG plot generation in s04.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print ordered commands & Colab warnings without launching full training.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=2,
        help="Max mini-batches per epoch under --dry-run (default: 2).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed (default: 42).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    _print_environment_and_colab_warnings(args)

    steps, outputs = build_step03_commands(args)
    t_total = time.perf_counter()

    for idx, (label, cmd) in enumerate(steps, start=1):
        print(f"\n>>> [{idx}/{len(steps)}] {label}")
        print(f"    Command: {' '.join(cmd)}")
        if args.dry_run:
            continue
        t0 = time.perf_counter()
        subprocess.run(cmd, check=True)
        print(f"<<< [{idx}/{len(steps)}] Finished in {time.perf_counter() - t0:.2f}s")

    if args.dry_run:
        print("\n[DRY RUN] No sub-commands were executed.")
    else:
        print(f"\n[STEP 3 COMPLETE] All {len(steps)} sub-steps succeeded in {time.perf_counter() - t_total:.2f}s.")
        print(f"  Step 3 runs  : {outputs['step03_runs_dir']}")
        print(f"  Summary MD   : {outputs['summary_md']}")
        print(f"  Ablation CSV : {outputs['ablation_csv']}")

    _print_colab_handoff_banner(args, outputs)


if __name__ == "__main__":
    main()
