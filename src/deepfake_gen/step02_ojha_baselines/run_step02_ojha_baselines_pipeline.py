"""Master Step 2 Orchestrator — Runs Steps 2.1 -> 2.2 -> 2.4 in Strict Order.

================================================================================
WHAT THIS ORCHESTRATOR DOES (IN EXACT EXECUTION ORDER)
================================================================================
Runs the complete UniversalFakeDetect (Ojha et al., CVPR 2023) frozen ViT-L/14
baseline pipeline on HQReenact across all requested backbones and degradations:

  [Step 2.1] s01_vision_backbone_loader.py
             -> Verifies each requested vision backbone loads cleanly and emits
                unit-norm 1024-d pre-projection CLS tokens. (Skipped when
                ``--skip-extract`` is set.)
  [Step 2.2] s02_extract_frozen_vit_features.py
             -> For every ``(backbone x degradation)`` pair, extracts frozen
                L2-normalized 1024-d CLS features into a resumable ``.npy`` cache
                (~24 MB float16 for ``dev`` = 12,000 images). Automatically
                reuses complete caches unless ``--force-extract`` is passed.
                (Skipped when ``--skip-extract`` is set.)
  [Step 2.4] s04_evaluate_ojha_cross_generator_protocols.py
             -> Uses ``s03_ojha_cosine_knn_and_linear_probe.py`` (Cosine k-NN
                with ``k=1,3,5,9`` + Linear Probing with strictly val-calibrated
                ``C`` and ``thr_val``) on cached ``.npy`` features across:
                  * ``6x6`` Single-Generator Transfer (``one_to_five``)
                  * Nested Leave-One-Attack-Out (``nested_loao``)
                  * Cross-Family Transfer (``Warping <-> HyperReenact``)
                  * GenD Sec. 4.6 Degradation Robustness (blur, JPEG, resize)
                Saves CSVs, ``ojha_step02_summary.md``, and optional PNG plots.

================================================================================
LOCAL CPU vs. GOOGLE COLAB PRO WARNINGS
================================================================================
- **WARNING — DO NOT EXTRACT REAL ViT-L/14 FEATURES ON LOCAL CPU:**
  Running ``clip_vit_l14`` or ``dinov2_vit_l14`` over 12,000 images x 8
  degradations (96,000 forward passes) on local CPU takes hours.
  Run extraction on **Google Colab Pro (L4 24 GB / A100 40 GB GPU in bfloat16)**
  using ``colab/02_step02_ojha_baselines_no_tar.ipynb`` (~2–5 min total!).
- **LOCAL UBUNTU CPU WORKFLOW (FAST & SUPPORTED):**
  1. Preview commands & verify wiring instantly with ``dummy_cpu`` + ``--dry-run``:
       python3 run_step02.py --backbones dummy_cpu --subset fast_debug --dry-run
  2. Once Colab Pro saves ``.npy`` feature caches (~24 MB each) to Google Drive
     and they auto-sync to your Ubuntu machine, re-run Step 2.4 evaluation
     locally in seconds with ``--skip-extract``:
       python3 run_step02.py --subset dev --skip-extract

================================================================================
HOW TO EXECUTE IN YOUR UBUNTU TERMINAL (SIMPLE SINGLE-LINE COMMANDS)
================================================================================
1. Local CPU preview (no downloads, no GPU, prints ordered commands & warnings):
     python3 run_step02.py --backbones dummy_cpu --subset fast_debug --dry-run

2. Local CPU fast smoke run with dummy_cpu on fast_debug (clean + jpeg_q40):
     python3 run_step02.py --backbones dummy_cpu --subset fast_debug --degradations clean jpeg_q40 --device cpu --no-plots

3. Local CPU re-evaluation on already-cached .npy features synced from Colab Pro:
     python3 run_step02.py --subset dev --skip-extract

4. Full GPU run on Google Colab Pro (CLIP ViT-L/14 + DINOv2 ViT-L/14, all degradations):
     python3 run_step02.py --subset dev --backbones clip_vit_l14 dinov2_vit_l14

5. Show all available CLI options:
     python3 run_step02.py --help

================================================================================
CLI OPTIONS
================================================================================
  --config PATH            Step 2 YAML config (default: configs/exp_ojha_baseline.yaml)
  --subset NAME            Preset: fast_debug | dev (default) | full
  --manifest PATH          Step 1 manifest CSV (default: runs/step01_data_preparation/manifests/hqreenact_<subset>_zero_leakage_manifest.csv)
  --root-dir PATH          Optional root directory resolving relative manifest image paths
  --backbones NAME [...]   Backbones to run (default: clip_vit_l14 dinov2_vit_l14)
  --degradations STR [...] Degradations to extract/evaluate (default: from YAML config)
  --runs-dir PATH          Override Step 2 output folder (default: runs/step02_ojha_baselines)
  --batch-size INT         Batch size override for feature extraction
  --device NAME            Target device: auto (default) | cpu | cuda
  --skip-extract           Skip s01 & s02 and run s04 directly on cached .npy features
  --force-extract          Ignore existing .npy feature caches and re-extract
  --no-plots               Skip saving PNG heatmaps and degradation curves in s04
  --dry-run                Print ordered commands & Colab warnings without executing them
  --max-batches INT        Batches recorded for s02 --dry-run (default: 2)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from deepfake_gen.step02_ojha_baselines.s01_vision_backbone_loader import BACKBONE_SPECS
from deepfake_gen.utils.io import detect_runtime_env, load_yaml_config

_STEP_MODULES = {
    "s01": "deepfake_gen.step02_ojha_baselines.s01_vision_backbone_loader",
    "s02": "deepfake_gen.step02_ojha_baselines.s02_extract_frozen_vit_features",
    "s03": "deepfake_gen.step02_ojha_baselines.s03_ojha_cosine_knn_and_linear_probe",
    "s04": "deepfake_gen.step02_ojha_baselines.s04_evaluate_ojha_cross_generator_protocols",
}

_DEFAULT_BACKBONES = ["clip_vit_l14", "dinov2_vit_l14"]


def _flatten_str_list(items: list[str]) -> list[str]:
    """Flatten optional comma-separated entries while preserving order and uniqueness."""
    out: list[str] = []
    seen: set[str] = set()
    for raw in items:
        for part in str(raw).split(","):
            tok = part.strip()
            if tok and tok not in seen:
                out.append(tok)
                seen.add(tok)
    return out


def _resolve_default_manifest(cfg: dict, subset: str) -> Path:
    """Resolve default Step 1 manifest path respecting DFG_RUNS_ROOT if configured."""
    datasets_cfg_path = cfg.get("experiment", {}).get("datasets_config", "configs/datasets.yaml")
    runs_root = Path("runs")
    if datasets_cfg_path and Path(datasets_cfg_path).is_file():
        ds_cfg = load_yaml_config(datasets_cfg_path)
        runs_root = Path(ds_cfg.get("paths", {}).get("runs_root", "runs"))
    return (
        runs_root
        / "step01_data_preparation"
        / "manifests"
        / f"hqreenact_{subset}_zero_leakage_manifest.csv"
    )


def _resolve_backbones_and_degradations(
    args: argparse.Namespace, cfg: dict
) -> tuple[list[str], list[str]]:
    backbones = _flatten_str_list(list(args.backbones or _DEFAULT_BACKBONES))
    for bb in backbones:
        if bb not in BACKBONE_SPECS:
            raise ValueError(
                f"Unknown backbone '{bb}'. Expected one of {sorted(BACKBONE_SPECS.keys())}."
            )

    raw_degs = args.degradations
    if raw_degs:
        degradations = _flatten_str_list(list(raw_degs))
    else:
        degradations = _flatten_str_list(
            list(cfg.get("extraction", {}).get("degradations", ["clean"]))
        )
    if not degradations:
        degradations = ["clean"]
    return backbones, degradations


def build_step02_commands(
    args: argparse.Namespace,
) -> tuple[list[tuple[str, list[str]]], dict[str, Path]]:
    """Construct the exact ordered list of ``(step_label, argv)`` commands for Step 2.

    Execution order:
      1. ``s01`` (backbone loader check) for each backbone (skipped if ``--skip-extract``)
      2. ``s02`` (frozen ViT feature extraction) for each backbone x degradation (skipped if ``--skip-extract``)
      3. ``s04`` (Ojha cross-generator & degradation evaluation) for each backbone
    """
    cfg = load_yaml_config(args.config)
    backbones, degradations = _resolve_backbones_and_degradations(args, cfg)

    runs_dir = (
        Path(args.runs_dir)
        if args.runs_dir
        else Path(cfg.get("experiment", {}).get("runs_dir", "runs/step02_ojha_baselines"))
    )
    features_dir = runs_dir / "features"
    results_dir = runs_dir / "results"

    manifest_csv = (
        Path(args.manifest)
        if args.manifest
        else _resolve_default_manifest(cfg, str(args.subset))
    )

    py = sys.executable
    steps: list[tuple[str, list[str]]] = []

    if not args.skip_extract:
        # Step 2.1: Verify each vision backbone loads cleanly
        for bb in backbones:
            cmd_s01 = [
                py,
                "-m",
                _STEP_MODULES["s01"],
                "--backbone",
                bb,
                "--device",
                str(args.device),
            ]
            steps.append((f"Step 2.1 — Verify Vision Backbone ({bb})", cmd_s01))

        # Step 2.2: Extract frozen L2-normalized CLS features for each backbone x degradation
        for bb in backbones:
            for deg in degradations:
                cmd_s02 = [
                    py,
                    "-m",
                    _STEP_MODULES["s02"],
                    "--manifest",
                    manifest_csv.as_posix(),
                ]
                if args.root_dir:
                    cmd_s02.extend(["--root-dir", str(args.root_dir)])
                cmd_s02.extend(
                    [
                        "--config",
                        str(args.config),
                        "--backbone",
                        bb,
                        "--subset-tag",
                        str(args.subset),
                        "--degradation",
                        deg,
                        "--output-dir",
                        features_dir.as_posix(),
                    ]
                )
                if args.batch_size is not None:
                    cmd_s02.extend(["--batch-size", str(args.batch_size)])
                cmd_s02.extend(["--device", str(args.device)])
                if args.force_extract:
                    cmd_s02.append("--force")
                if args.dry_run:
                    cmd_s02.extend(["--dry-run", "--max-batches", str(args.max_batches)])
                steps.append(
                    (f"Step 2.2 — Extract Frozen ViT Features ({bb} | {deg})", cmd_s02)
                )

    # Step 2.4: Cross-generator protocols (6x6, Nested LOAO, Cross-Family) + Degradation Robustness
    deg_csv_arg = ",".join(degradations)
    for bb in backbones:
        cmd_s04 = [
            py,
            "-m",
            _STEP_MODULES["s04"],
            "--manifest",
            manifest_csv.as_posix(),
            "--features-dir",
            features_dir.as_posix(),
            "--backbone",
            bb,
            "--subset-tag",
            str(args.subset),
            "--output-dir",
            results_dir.as_posix(),
            "--config",
            str(args.config),
            "--degradations",
            deg_csv_arg,
        ]
        if args.no_plots:
            cmd_s04.append("--no-plots")
        steps.append(
            (f"Step 2.4 — Evaluate Ojha Cross-Generator Protocols ({bb})", cmd_s04)
        )

    outputs: dict[str, Path] = {
        "manifest_csv": manifest_csv,
        "runs_dir": runs_dir,
        "features_dir": features_dir,
        "results_dir": results_dir,
    }
    for bb in backbones:
        outputs[f"summary_md_{bb}"] = results_dir / bb / "ojha_step02_summary.md"
    return steps, outputs


def _print_environment_and_colab_warnings(
    args: argparse.Namespace,
    backbones: list[str],
    degradations: list[str],
) -> None:
    env = detect_runtime_env()
    real_backbones = [bb for bb in backbones if bb != "dummy_cpu"]
    running_on_cpu = (not env["cuda_available"]) or (args.device == "cpu")

    print("=" * 80)
    print("STEP 2 PIPELINE — OJHA (UNIVERSALFAKEDETECT) FROZEN ViT-L/14 BASELINES")
    print("=" * 80)
    print(
        f"Runtime detected : {'Google Colab' if env['in_colab'] else 'Local machine'} | "
        f"CUDA={env['cuda_available']} | GPU={env['gpu_name'] or 'None (CPU-only)'}"
    )
    print(
        f"Configuration    : subset={args.subset} | backbones={backbones} | "
        f"degradations={len(degradations)} ({', '.join(degradations)})"
    )
    print(
        f"Execution flags  : device={args.device} | skip_extract={args.skip_extract} | "
        f"force_extract={args.force_extract} | no_plots={args.no_plots} | dry_run={args.dry_run}"
    )

    if real_backbones and running_on_cpu and (not args.skip_extract) and (not args.dry_run):
        print(
            "\n[WARNING — LOCAL CPU DETECTED FOR REAL ViT-L/14 EXTRACTION]\n"
            f"  You requested real ViT-L/14 backbone(s) ({', '.join(real_backbones)}) on CPU\n"
            "  without '--skip-extract' and without '--dry-run'.\n"
            "  Extracting 12,000+ images across multiple degradations on CPU will take HOURS!\n"
            "  Recommended Google Colab Pro GPU workflow:\n"
            "    1. Open colab/02_step02_ojha_baselines_no_tar.ipynb on Colab Pro (L4 / A100 GPU).\n"
            "    2. For instant local CPU checks, use '--backbones dummy_cpu --subset fast_debug --dry-run'.\n"
            "    3. After Colab Pro syncs cached .npy files back to Drive, re-run evaluation locally\n"
            "       in seconds using: python3 run_step02.py --subset dev --skip-extract"
        )
    elif real_backbones and running_on_cpu and args.dry_run and (not args.skip_extract):
        print(
            "\n[WARNING — COLAB PRO GPU REQUIRED FOR ACTUAL EXTRACTION]\n"
            f"  This is a '--dry-run' preview on CPU. To run real {', '.join(real_backbones)}\n"
            "  feature extraction quickly in bfloat16, launch colab/02_step02_ojha_baselines_no_tar.ipynb\n"
            "  on Google Colab Pro (L4 24 GB / A100 40 GB GPU)."
        )
    elif args.skip_extract:
        print(
            "\n[INFO — CACHED EVALUATION MODE (--skip-extract)]\n"
            "  Skipping Steps 2.1 & 2.2 and running Step 2.4 directly on cached .npy features\n"
            "  (fast on local Ubuntu CPU or Colab — no GPU required)."
        )
    print("=" * 80)


def _print_colab_handoff_banner(
    args: argparse.Namespace,
    backbones: list[str],
    outputs: dict[str, Path],
) -> None:
    print("\n" + "=" * 80)
    print("[COLAB PRO GPU HANDOFF — ZERO-.TAR STEP 2 WORKFLOW]")
    print("=" * 80)
    print(
        "1. Launch Step 2 feature extraction + evaluation on Google Colab Pro (L4 / A100 GPU):\n"
        "     Notebook : colab/02_step02_ojha_baselines_no_tar.ipynb\n"
        "   Uses your synced Google Drive data/ & Step 1 manifest directly (ZERO .tar needed)\n"
        "   and saves resumable ~24 MB float16 .npy feature caches directly to Drive."
    )
    print(
        f"2. Step 2 outputs folder (auto-synced between Colab Pro and Ubuntu):\n"
        f"     Features : {outputs['features_dir']}\n"
        f"     Results  : {outputs['results_dir']}"
    )
    for bb in backbones:
        print(f"     Summary  : {outputs[f'summary_md_{bb}']}")
    print(
        "3. Once .npy caches are synced back to Ubuntu, you can re-run or tweak Step 2.4\n"
        "   evaluations locally on CPU in seconds:\n"
        f"     python3 run_step02.py --subset {args.subset} --skip-extract"
    )
    print("=" * 80)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Step 2 Ojha frozen ViT-L/14 baseline scripts (s01 -> s02 -> s04) in strict order."
    )
    parser.add_argument(
        "--config",
        default="configs/exp_ojha_baseline.yaml",
        help="Step 2 experiment YAML config (default: configs/exp_ojha_baseline.yaml).",
    )
    parser.add_argument(
        "--subset",
        choices=["fast_debug", "dev", "full"],
        default="dev",
        help="Stratified HQReenact subset preset (default: dev = 12,000 images).",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help=(
            "Optional Step 1 manifest CSV path "
            "(default: runs/step01_data_preparation/manifests/hqreenact_<subset>_zero_leakage_manifest.csv)."
        ),
    )
    parser.add_argument(
        "--root-dir",
        default=None,
        help="Optional root directory resolving relative image paths in the manifest.",
    )
    parser.add_argument(
        "--backbones",
        nargs="+",
        default=list(_DEFAULT_BACKBONES),
        help="Vision backbones to run: clip_vit_l14 dinov2_vit_l14 dummy_cpu (default: clip_vit_l14 dinov2_vit_l14).",
    )
    parser.add_argument(
        "--degradations",
        nargs="+",
        default=None,
        help="Degradations to extract and evaluate (default: loaded from YAML config).",
    )
    parser.add_argument(
        "--runs-dir",
        default=None,
        help="Override Step 2 output directory (default: runs/step02_ojha_baselines).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Optional batch size override for s02 feature extraction.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Target device for s01/s02 (default: auto).",
    )
    parser.add_argument(
        "--skip-extract",
        action="store_true",
        help="Skip s01 & s02 and run s04 directly on existing cached .npy feature files.",
    )
    parser.add_argument(
        "--force-extract",
        action="store_true",
        help="Re-extract .npy feature caches even if complete caches already exist.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip saving PNG heatmaps and degradation curves in s04.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print ordered commands and Colab Pro warnings without executing them.",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=2,
        help="Max batches forwarded to s02 in --dry-run mode (default: 2).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    cfg = load_yaml_config(args.config)
    backbones, degradations = _resolve_backbones_and_degradations(args, cfg)

    _print_environment_and_colab_warnings(args, backbones, degradations)
    steps, outputs = build_step02_commands(args)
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
        print("\n[DRY RUN] No commands were executed.")
    else:
        print(
            f"\n[STEP 2 COMPLETE] All {len(steps)} sub-steps succeeded in "
            f"{time.perf_counter() - t_total:.2f}s."
        )
        print(f"  Manifest CSV : {outputs['manifest_csv']}")
        print(f"  Features Dir : {outputs['features_dir']}")
        print(f"  Results Dir  : {outputs['results_dir']}")
        for bb in backbones:
            print(f"  Summary MD   : {outputs[f'summary_md_{bb}']}")

    _print_colab_handoff_banner(args, backbones, outputs)


if __name__ == "__main__":
    main()
