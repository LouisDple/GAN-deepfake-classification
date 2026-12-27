"""Master Steps 4 & 5 Orchestrator — Runs s01 -> s02 -> s03 -> s04 in Strict Order.

================================================================================
WHAT THIS ORCHESTRATOR DOES (IN EXACT EXECUTION ORDER)
================================================================================
  [1] s01_ensemble_gend_models.py (skipped if --skip-gpu-eval or --skip-ensemble)
      -> Zero-cost probability ensembling of paired Step 3 <1 MB checkpoints
         (GenD-CLIP + GenD-DINOv2), calibrating 50/50 and optional val-tuned
         weights strictly on held-out unseen val, then evaluating clean +
         GenD Sec. 4.6 degradations on unseen test.
  [2] s02_patch_cam_border_diagnostics.py (skipped if --skip-gpu-eval or --skip-patch-cam)
      -> Hooks strategic ViT-L/14 transformer layers (L6 -> L12 -> L18 -> L24)
         to produce face-overlay Patch-CAM heatmaps & quantitative CAM_bord_%
         and Attn_bord_% evolution comparing Frozen Backbone (Before) vs.
         GenD LN-Tuned (After) against Phase 2's 55-81% background baseline.
  [3] s03_paired_ffhq_training_helper.py
      -> Optional toggleable Phase 4 Exp A (FFHQ paired training manifest &
         unpaired-vs-paired comparison). Gracefully writes status JSON and
         skips if DFG_FFHQ_ROOT is not present.
  [4] s04_build_final_cross_generator_scoreboard.py
      -> Merges Step 2 Ojha + Step 3 GenD + Step 4 Ensemble + Step 5 Patch-CAM
         + verbatim HQReenact BIOSIG 2026 paper benchmarks (Tables 2-3 & Figs 4-5)
         into final_master_scoreboard.md, CSVs, and 4 publication PNG figures.

================================================================================
LOCAL CPU vs. GOOGLE COLAB PRO GPU WARNINGS
================================================================================
- **LOCAL LINUX CPU:**
  1. Preview ordered pipeline commands instantaneously:
       python3 run_step04_05.py --dry-run --device cpu
  2. Rebuild the full final scoreboard & HQReenact BIOSIG 2026 comparison table
     locally in ~1 second from your already-synced Step 2 & Step 3 Drive CSVs:
       python3 run_step04_05.py --skip-gpu-eval
- **GOOGLE COLAB PRO (L4 / A100 GPU):**
  Open ``colab/04_step04_05_ensemble_patchcam_and_scoreboard_v2.ipynb`` to run
  Steps 4.1 (Ensemble) + 4.2 (Multi-Layer Face Patch-CAM) + 4.3 (FFHQ Helper) +
  5.4 (Master Scoreboard & 4 High-DPI Figures) on your existing ``data.tar.gz``
  unpacked to local ``/content/data/`` SSD (~2–4 minutes total on L4!).

================================================================================
HOW TO EXECUTE IN YOUR UBUNTU TERMINAL (SIMPLE COMMANDS)
================================================================================
1. Preview the exact ordered pipeline commands on local CPU:
     python3 run_step04_05.py --dry-run --device cpu

2. Rebuild the final Markdown/CSV scoreboard & BIOSIG 2026 paper benchmark locally on CPU:
     python3 run_step04_05.py --skip-gpu-eval

3. Full GPU run on Google Colab Pro (after unpacking data.tar.gz to /content/data/):
     python3 run_step04_05.py --manifest /content/manifest_colab.csv --root-dir /content --protocol cross_family

================================================================================
CLI OPTIONS
================================================================================
  --config PATH              Step 4-5 YAML config (default: configs/eval_cross_generator.yaml)
  --subset NAME              Step 1 subset preset for default manifest path (default: dev)
  --manifest PATH            Step 1 zero-leakage manifest CSV override
  --root-dir PATH            Root folder resolving relative manifest paths (e.g. /content)
  --step02-results-dir PATH  Step 2 Ojha results root
  --step03-runs-dir PATH     Step 3 GenD runs root (checkpoints + results)
  --output-root PATH         Step 4-5 output root (default: runs/step04_05_final_evaluation)
  --backbones A B            Two backbones to ensemble (default: clip_vit_l14 dinov2_vit_l14)
  --ablation MODE            Ablation filter for s01/s02 (default: full_gend)
  --protocol NAME            Protocol filter for s01/s02 (default: cross_family)
  --fold NAME                Optional single fold filter
  --degradations DEG [...]   Sec. 4.6 degradations for s01 (default from YAML)
  --layers STR               Strategic Patch-CAM layers (default: 6,12,18,24)
  --n-patch-cam-images INT   Balanced test faces for s02 (default: 24)
  --curated-attacks STR      Patch-CAM individual overlays: 'auto' (default, lean 9 PNGs) | 'all' | CSV list
  --no-adapt-center-frac     Keep fixed 58% box in s02 even when face_crop=True
  --ffhq-root PATH           Optional FFHQ 256x256 directory for s03
  --enable-ffhq-paired       Enable paired manifest creation in s03 when FFHQ root exists
  --device NAME              auto | cpu | cuda (default: auto)
  --skip-gpu-eval            Skip s01 (Ensemble) & s02 (Patch-CAM) and run s03 + s04 locally on CPU
  --skip-ensemble            Skip only s01 (Ensemble)
  --skip-patch-cam           Skip only s02 (Patch-CAM)
  --no-plots                 Disable matplotlib PNG plot generation in s02 & s04
  --dry-run                  Print ordered commands & runtime warnings without executing
  --max-batches INT          Max batches under --dry-run (default: 2)
  --seed INT                 Deterministic seed (default: 42)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from deepfake_gen.utils.io import detect_runtime_env, load_yaml_config, resolve_repo_root

_STEP_MODULES = {
    "s01": "deepfake_gen.step04_05_final_evaluation.s01_ensemble_gend_models",
    "s02": "deepfake_gen.step04_05_final_evaluation.s02_patch_cam_border_diagnostics",
    "s03": "deepfake_gen.step04_05_final_evaluation.s03_paired_ffhq_training_helper",
    "s04": "deepfake_gen.step04_05_final_evaluation.s04_build_final_cross_generator_scoreboard",
}


def _load_cfg(config_path: str | Path) -> dict[str, Any]:
    p = Path(config_path)
    if not p.is_absolute():
        p = resolve_repo_root() / p
    return load_yaml_config(p) if p.is_file() else {}


def _resolve_degradations(raw_degs: list[str] | None, cfg: dict[str, Any]) -> list[str]:
    if raw_degs:
        out: list[str] = []
        for item in raw_degs:
            for tok in str(item).split(","):
                t = tok.strip()
                if t and t not in out:
                    out.append(t)
        return out
    return list(
        cfg.get("degradations", {}).get(
            "fast_degradations",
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


def build_step04_05_commands(
    args: argparse.Namespace,
) -> tuple[list[tuple[str, list[str]]], dict[str, Path]]:
    """Construct the exact ordered list of ``(step_label, argv)`` commands for Steps 4 & 5."""
    cfg = _load_cfg(args.config)
    paths_cfg = cfg.get("paths", {})
    ens_cfg = cfg.get("ensemble", {})
    pc_cfg = cfg.get("patch_cam", {})

    runs_root = Path(paths_cfg.get("runs_root", "runs"))
    step02_dir = Path(
        args.step02_results_dir
        or paths_cfg.get("step02_results_root", runs_root / "step02_ojha_baselines" / "results")
    )
    step03_dir = Path(
        args.step03_runs_dir
        or paths_cfg.get("step03_runs_root", runs_root / "step03_gend_training")
    )
    out_root = Path(
        args.output_root
        or paths_cfg.get("step04_05_runs_root", runs_root / "step04_05_final_evaluation")
    )
    manifest_csv = (
        Path(args.manifest)
        if args.manifest
        else runs_root
        / "step01_data_preparation"
        / "manifests"
        / f"hqreenact_{args.subset}_zero_leakage_manifest.csv"
    )

    ensemble_dir = out_root / "ensemble"
    patch_cam_dir = out_root / "patch_cam"
    paired_dir = out_root / "paired_ffhq"
    scoreboard_dir = out_root / "scoreboard"

    backbones = list(args.backbones or ens_cfg.get("backbones", ["clip_vit_l14", "dinov2_vit_l14"]))
    ablation = str(args.ablation or ens_cfg.get("ablation", "full_gend"))
    degradations = _resolve_degradations(args.degradations, cfg)
    layers_str = (
        str(args.layers)
        if args.layers is not None
        else ",".join(str(l) for l in pc_cfg.get("strategic_layers", [6, 12, 18, 24]))
    )
    n_cam = int(
        args.n_patch_cam_images
        if args.n_patch_cam_images is not None
        else pc_cfg.get("n_images", 24)
    )

    py = sys.executable
    steps: list[tuple[str, list[str]]] = []

    # Step 4.1: Zero-cost GenD-CLIP + GenD-DINOv2 Probability Ensembling
    if (not args.skip_gpu_eval) and (not args.skip_ensemble):
        cmd_s01 = [
            py,
            "-m",
            _STEP_MODULES["s01"],
            "--config",
            str(args.config),
            "--runs-dir",
            step03_dir.as_posix(),
            "--manifest",
            manifest_csv.as_posix(),
            "--backbones",
            str(backbones[0]),
            str(backbones[1]),
            "--ablation",
            ablation,
            "--protocol",
            str(args.protocol),
            "--degradations",
            ",".join(degradations),
            "--output-dir",
            ensemble_dir.as_posix(),
            "--device",
            str(args.device),
            "--seed",
            str(args.seed),
        ]
        if args.root_dir:
            cmd_s01.extend(["--root-dir", str(args.root_dir)])
        if args.fold:
            cmd_s01.extend(["--fold", str(args.fold)])
        if args.dry_run:
            cmd_s01.extend(["--dry-run", "--max-batches", str(args.max_batches)])
        steps.append(
            (f"Step 4.1 — Zero-Cost GenD Probability Ensembling ({backbones[0]} + {backbones[1]})", cmd_s01)
        )

    # Step 4.2: Strategic Multi-Layer Face-Overlay Patch-CAM & CAM_bord_% Evolution
    if (not args.skip_gpu_eval) and (not args.skip_patch_cam):
        cmd_s02 = [
            py,
            "-m",
            _STEP_MODULES["s02"],
            "--config",
            str(args.config),
            "--runs-dir",
            step03_dir.as_posix(),
            "--manifest",
            manifest_csv.as_posix(),
            "--ablation",
            ablation,
            "--protocol",
            str(args.protocol),
            "--layers",
            layers_str,
            "--n-images",
            str(n_cam),
            "--output-dir",
            patch_cam_dir.as_posix(),
            "--device",
            str(args.device),
            "--seed",
            str(args.seed),
        ]
        if args.root_dir:
            cmd_s02.extend(["--root-dir", str(args.root_dir)])
        if args.fold:
            cmd_s02.extend(["--fold", str(args.fold)])
        curated_atks = getattr(args, "curated_attacks", None)
        if curated_atks is not None:
            cmd_s02.extend(["--curated-attacks", str(curated_atks)])
        if getattr(args, "no_adapt_center_frac", False):
            cmd_s02.append("--no-adapt-center-frac")
        if args.no_plots:
            cmd_s02.append("--no-plots")
        if args.dry_run:
            cmd_s02.append("--dry-run")
        steps.append(
            (f"Step 4.2 — Strategic Multi-Layer Face Patch-CAM (L{layers_str}, n={n_cam})", cmd_s02)
        )

    # Step 4.3: Optional Toggleable Phase 4 Exp A (FFHQ Paired Training Helper)
    if manifest_csv.is_file() or not args.skip_gpu_eval or args.dry_run:
        cmd_s03 = [
            py,
            "-m",
            _STEP_MODULES["s03"],
            "--config",
            str(args.config),
            "--manifest",
            manifest_csv.as_posix(),
            "--output-dir",
            paired_dir.as_posix(),
        ]
        if args.ffhq_root:
            cmd_s03.extend(["--ffhq-root", str(args.ffhq_root)])
        if args.enable_ffhq_paired:
            cmd_s03.append("--enable-ffhq-paired")
        steps.append(("Step 4.3 — Optional Phase 4 Exp A (FFHQ Paired Helper)", cmd_s03))

    # Step 5.4: Final Master Scoreboard, HQReenact BIOSIG 2026 Comparison & Publication Figures
    cmd_s04 = [
        py,
        "-m",
        _STEP_MODULES["s04"],
        "--config",
        str(args.config),
        "--step02-results-dir",
        step02_dir.as_posix(),
        "--step03-results-dir",
        step03_dir.as_posix(),
        "--ensemble-dir",
        ensemble_dir.as_posix(),
        "--patch-cam-dir",
        patch_cam_dir.as_posix(),
        "--paired-ffhq-dir",
        paired_dir.as_posix(),
        "--output-dir",
        scoreboard_dir.as_posix(),
    ]
    if args.no_plots:
        cmd_s04.append("--no-plots")
    steps.append(("Step 5.4 — Build Final Master Scoreboard, BIOSIG 2026 Benchmark & Figures", cmd_s04))

    outputs: dict[str, Path] = {
        "manifest_csv": manifest_csv,
        "output_root": out_root,
        "ensemble_dir": ensemble_dir,
        "patch_cam_dir": patch_cam_dir,
        "paired_dir": paired_dir,
        "scoreboard_dir": scoreboard_dir,
        "scoreboard_md": scoreboard_dir / "final_master_scoreboard.md",
        "master_csv": scoreboard_dir / "final_master_scoreboard.csv",
        "paper_csv": scoreboard_dir / "final_vs_hqreenact_paper_comparison.csv",
    }
    return steps, outputs


def _print_environment_and_warnings(args: argparse.Namespace) -> None:
    env = detect_runtime_env()
    print("=" * 80)
    print("STEPS 4 & 5 PIPELINE — ENSEMBLING, MULTI-LAYER PATCH-CAM & FINAL SCOREBOARD")
    print("=" * 80)
    print(
        f"Runtime detected : {'Google Colab' if env['in_colab'] else 'Local machine'} | "
        f"CUDA={env['cuda_available']} | GPU={env['gpu_name'] or 'None (CPU-only)'}"
    )
    print(
        f"Configuration    : protocol={args.protocol} | ablation={args.ablation} | "
        f"skip_gpu_eval={args.skip_gpu_eval} | enable_ffhq_paired={args.enable_ffhq_paired}"
    )
    if (not env["cuda_available"]) and (not args.skip_gpu_eval) and (not args.dry_run):
        print(
            "\n[WARNING — COLAB PRO GPU RECOMMENDED FOR STEPS 4.1 (ENSEMBLE) & 4.2 (PATCH-CAM)]\n"
            "  Evaluating paired ViT-L/14 checkpoints across 8–14 degradations and extracting\n"
            "  multi-layer spatial heatmaps takes ~2–4 minutes on Google Colab Pro L4/A100\n"
            "  (vs. very slow or unavailable on CPU-only Ubuntu without PyTorch).\n"
            "  Recommended workflows:\n"
            "    - Rebuild scoreboard locally right now : python3 run_step04_05.py --skip-gpu-eval\n"
            "    - Run full GPU Ensemble + Patch-CAM    : colab/04_step04_05_ensemble_patchcam_and_scoreboard_v2.ipynb"
        )
    elif args.skip_gpu_eval:
        print(
            "\n[INFO — LOCAL CPU SCOREBOARD MODE] Skipping GPU evaluation (s01/s02) and "
            "rebuilding the final scoreboard & BIOSIG 2026 benchmark from synced CSVs."
        )
    print("=" * 80)


def _print_colab_handoff_banner(outputs: dict[str, Path]) -> None:
    print("\n" + "=" * 80)
    print("[COLAB PRO HANDOFF — STEPS 4 & 5 FINAL EVALUATION & DEFENSE FIGURES]")
    print("=" * 80)
    print(
        "1. Open colab/04_step04_05_ensemble_patchcam_and_scoreboard_v2.ipynb on Colab Pro (L4 / A100).\n"
        "2. Cell 3 reuses your existing DRIVE_PROJECT_DIR/data.tar.gz -> /content/data/ SSD.\n"
        "3. Cell 4 runs Ensembling (CLIP+DINOv2), Multi-Layer Face Patch-CAM (L6->L12->L18->L24),\n"
        "   and Final Scoreboard vs. Original HQReenact Paper (BIOSIG 2026) straight to synced Drive:\n"
        f"     Scoreboard MD   : {outputs['scoreboard_md']}\n"
        f"     BIOSIG 2026 CSV : {outputs['paper_csv']}\n"
        f"     Face Heatmaps   : {outputs['patch_cam_dir']}"
    )
    print("=" * 80)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Steps 4 & 5 final evaluation pipeline (s01 -> s02 -> s03 -> s04) in strict order."
    )
    parser.add_argument(
        "--config",
        default="configs/eval_cross_generator.yaml",
        help="Step 4-5 YAML configuration (default: configs/eval_cross_generator.yaml).",
    )
    parser.add_argument(
        "--subset",
        choices=["fast_debug", "dev", "full"],
        default="dev",
        help="Step 1 subset preset for default manifest path (default: dev).",
    )
    parser.add_argument("--manifest", default=None, help="Explicit Step 1 manifest CSV path.")
    parser.add_argument(
        "--root-dir",
        default=None,
        help="Root directory resolving relative manifest paths (e.g. /content on Colab).",
    )
    parser.add_argument("--step02-results-dir", default=None, help="Step 2 Ojha results root.")
    parser.add_argument("--step03-runs-dir", default=None, help="Step 3 GenD runs root.")
    parser.add_argument("--output-root", default=None, help="Steps 4-5 output root directory.")
    parser.add_argument(
        "--backbones",
        nargs=2,
        default=None,
        help="Two backbones to ensemble (default: clip_vit_l14 dinov2_vit_l14).",
    )
    parser.add_argument("--ablation", default="full_gend", help="Ablation filter (default: full_gend).")
    parser.add_argument(
        "--protocol",
        choices=["cross_family", "nested_loao", "one_to_five"],
        default="cross_family",
        help="Cross-generator protocol filter (default: cross_family).",
    )
    parser.add_argument("--fold", default=None, help="Optional fold filter.")
    parser.add_argument("--degradations", nargs="+", default=None, help="Sec. 4.6 degradations for s01.")
    parser.add_argument("--layers", default=None, help="Comma-separated strategic layers (default: 6,12,18,24).")
    parser.add_argument("--n-patch-cam-images", type=int, default=None, help="Balanced test faces for s02 (default: 24).")
    parser.add_argument(
        "--curated-attacks",
        default=None,
        help="Patch-CAM individual overlay selection: 'auto' (1 unseen target/fold, lean output) | 'all' | comma list.",
    )
    parser.add_argument(
        "--no-adapt-center-frac",
        action="store_true",
        help="Disable automatic 1.3x face-crop box adaptation in s02.",
    )
    parser.add_argument("--ffhq-root", default=None, help="Optional FFHQ 256x256 path for s03.")
    parser.add_argument("--enable-ffhq-paired", action="store_true", help="Enable FFHQ paired manifest generation.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="Compute device.")
    parser.add_argument("--skip-gpu-eval", action="store_true", help="Skip s01 & s02 and rebuild scoreboard locally on CPU.")
    parser.add_argument("--skip-ensemble", action="store_true", help="Skip only s01.")
    parser.add_argument("--skip-patch-cam", action="store_true", help="Skip only s02.")
    parser.add_argument("--no-plots", action="store_true", help="Disable matplotlib PNG figures.")
    parser.add_argument("--dry-run", action="store_true", help="Print ordered commands without executing.")
    parser.add_argument("--max-batches", type=int, default=2, help="Max batches under --dry-run (default: 2).")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed (default: 42).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    _print_environment_and_warnings(args)

    steps, outputs = build_step04_05_commands(args)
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
        print(f"\n[STEPS 4 & 5 COMPLETE] All {len(steps)} sub-steps succeeded in {time.perf_counter() - t_total:.2f}s.")
        print(f"  Master Scoreboard MD : {outputs['scoreboard_md']}")
        print(f"  Master CSV           : {outputs['master_csv']}")
        print(f"  BIOSIG 2026 Comp CSV : {outputs['paper_csv']}")

    _print_colab_handoff_banner(outputs)


if __name__ == "__main__":
    main()
