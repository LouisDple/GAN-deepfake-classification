"""Master Step 1 Orchestrator — Runs Steps 1.1 -> 1.2 -> 1.3 -> 1.4 in Strict Order.

================================================================================
WHAT THIS ORCHESTRATOR DOES (IN EXACT EXECUTION ORDER)
================================================================================
  [1/4] s01_build_zero_leakage_manifest_and_protocols.py
        -> Scans data/datasetfake256/not_upscaled/ & data/real_256/, enforces zero
           subject leakage across source (XXXXX) and target (YYYYY) FFHQ IDs, builds
           the stratified subset (fast_debug / dev / full), verifies all 3 cross-
           generator protocols, and runs the statistical representativeness check.
  [2/4] s02_augmentations_and_degradation_suite.py
        -> Verifies all 5 GenD training augmentations and all 14 GenD Sec. 4.6
           evaluation degradations (blur sigma, JPEG quality, resize 224/112/64).
  [3/4] s03_face_crop_and_pack_colab_tar_shards.py
        -> Optionally applies aligned 1.3x face cropping (-> 224x224 PNG) and packs
           the subset into uncompressed .tar shard(s) + manifest.csv for 10–15s
           Google Colab Pro /content/ unpacking. (Skippable via --skip-pack.)
  [4/4] s04_pytorch_dataset_and_paired_batch_sampler.py
        -> Sanity-checks HQReenactDataset (and PairedBatchSampler when --paired is
           set) end-to-end on the generated manifest.

================================================================================
LOCAL CPU vs. GOOGLE COLAB PRO WARNINGS
================================================================================
- **RUN THIS STEP 1 PIPELINE LOCALLY ON CPU** for ``fast_debug`` (~30s) and ``dev``
  (~30s raw / ~4 min with ``--face-crop``), then upload the resulting ``.tar`` shard
  to Google Drive (``/MyDrive/sy23_gend/shards/``).
- **WARNING FOR ``--subset full``:** Packing all ~69,988 images produces ~7.2 GB
  raw (~4.5 GB cropped) and takes ~20+ minutes with ``--face-crop``. Only run
  ``full`` for optional final verification.
- **WARNING FOR GOOGLE COLAB PRO (NEXT STEPS):** Do NOT run Step 2+ ViT-L/14
  feature extraction or GenD training on local CPU! Unpack your Step 1 ``.tar``
  shard onto Colab Pro's local ``/content/datasets/`` SSD and run Steps 2–5 on
  Colab Pro (L4 24 GB / A100 40 GB in native ``bfloat16``).

================================================================================
HOW TO EXECUTE IN YOUR UBUNTU TERMINAL (SIMPLE COMMANDS)
================================================================================
First, open a terminal in the repo root (optional: ``source .venv/bin/activate``).

1. Fast end-to-end test (1,200 images, ~30 seconds total):
     python3 run_step01.py --subset fast_debug --face-crop

2. Full Step 1 build for Colab Pro (12,000 images, 1.3x face crop -> ~770 MB .tar):
     python3 run_step01.py --subset dev --face-crop

3. Build dev manifest + checks WITHOUT packing .tar shards yet:
     python3 run_step01.py --subset dev --skip-pack

4. Preview exact commands without running anything:
     python3 run_step01.py --subset dev --face-crop --dry-run

(You can also run this file directly after ``source .venv/bin/activate``:
  python3 src/deepfake_gen/step01_data_preparation/run_step01_data_preparation_pipeline.py --subset fast_debug)

================================================================================
CLI OPTIONS
================================================================================
  --config PATH             Datasets YAML config (default: configs/datasets.yaml)
  --subset NAME             Preset: fast_debug | dev (default) | full
  --face-crop               Enable 1.3x aligned face cropping -> 224x224 PNG during Step 1.3
  --crop-margin FLOAT       Face crop margin when --face-crop is set (default: 1.3)
  --image-size INT          Target resolution (default: 224)
  --detector NAME           Face detector: ffhq_aligned (default) | auto | mtcnn | opencv
  --images-per-shard INT    Max images per .tar shard (0 = single .tar file)
  --skip-pack               Skip Step 1.3 (.tar shard packing)
  --skip-stats              Skip statistical representativeness check in Step 1.1
  --paired                  Enable Phase 4 FFHQ paired train mode (train fakes only)
  --paired-ffhq-root PATH   Explicit FFHQ 256x256 directory for paired train mode
  --seed INT                Deterministic random seed (default: 42)
  --runs-dir PATH           Override Step 1 runs output folder
  --shards-dir PATH         Override Step 1 shards output folder
  --dry-run                 Print the ordered commands & Colab warnings without running them
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from deepfake_gen.utils.io import detect_runtime_env, load_yaml_config

_STEP_MODULES = {
    "s01": "deepfake_gen.step01_data_preparation.s01_build_zero_leakage_manifest_and_protocols",
    "s02": "deepfake_gen.step01_data_preparation.s02_augmentations_and_degradation_suite",
    "s03": "deepfake_gen.step01_data_preparation.s03_face_crop_and_pack_colab_tar_shards",
    "s04": "deepfake_gen.step01_data_preparation.s04_pytorch_dataset_and_paired_batch_sampler",
}


def build_step01_commands(args: argparse.Namespace) -> tuple[list[tuple[str, list[str]]], dict[str, Path]]:
    """Construct the exact ordered list of ``(step_label, argv)`` commands for Step 1."""
    cfg = load_yaml_config(args.config)
    runs_dir = (
        Path(args.runs_dir)
        if args.runs_dir
        else Path(cfg["paths"]["runs_root"]) / "step01_data_preparation"
    )
    shards_root = Path(args.shards_dir) if args.shards_dir else Path(cfg["paths"]["shards_root"])

    paired_active = bool(args.paired or args.paired_ffhq_root)
    suffix = f"{args.subset}_paired" if paired_active else args.subset
    manifest_csv = runs_dir / "manifests" / f"hqreenact_{suffix}_zero_leakage_manifest.csv"
    stats_json = runs_dir / "reports" / f"hqreenact_{suffix}_representativeness_report.json"
    aug_json = runs_dir / "reports" / "augmentations_and_degradations_verification.json"

    margin_tag = str(args.crop_margin).replace(".", "p")
    variant_tag = (
        f"{suffix}_facecrop_{margin_tag}x_{args.image_size}"
        if args.face_crop
        else f"{suffix}_raw_256"
    )
    shard_out_dir = shards_root / f"step01_hqreenact_{variant_tag}"

    py = sys.executable

    # Step 1.1: Zero-leakage manifest + protocols + optional stats check
    cmd_s01 = [
        py,
        "-m",
        _STEP_MODULES["s01"],
        "--config",
        str(args.config),
        "--subset",
        str(args.subset),
        "--output",
        manifest_csv.as_posix(),
        "--seed",
        str(args.seed),
        "--verify-protocols",
    ]
    if not args.skip_stats:
        cmd_s01.extend(["--check-stats", "--stats-json", stats_json.as_posix()])
    if args.paired:
        cmd_s01.append("--paired")
    if args.paired_ffhq_root:
        cmd_s01.extend(["--paired-ffhq-root", str(args.paired_ffhq_root)])

    # Step 1.2: GenD training augmentations & Sec. 4.6 evaluation degradation verification
    cmd_s02 = [
        py,
        "-m",
        _STEP_MODULES["s02"],
        "--manifest",
        manifest_csv.as_posix(),
        "--image-size",
        str(args.image_size),
        "--seed",
        str(args.seed),
        "--output-json",
        aug_json.as_posix(),
    ]

    # Step 1.3: Optional aligned 1.3x face crop & Colab .tar shard packing
    cmd_s03 = [
        py,
        "-m",
        _STEP_MODULES["s03"],
        "--config",
        str(args.config),
        "--subset",
        str(args.subset),
        "--manifest",
        manifest_csv.as_posix(),
        "--output-dir",
        shard_out_dir.as_posix(),
        "--crop-margin",
        str(args.crop_margin),
        "--image-size",
        str(args.image_size),
        "--detector",
        str(args.detector),
        "--images-per-shard",
        str(args.images_per_shard),
        "--seed",
        str(args.seed),
    ]
    if args.face_crop:
        cmd_s03.append("--face-crop")

    # Step 1.4: HQReenactDataset (+ PairedBatchSampler if --paired) sanity verification
    cmd_s04 = [
        py,
        "-m",
        _STEP_MODULES["s04"],
        "--manifest",
        manifest_csv.as_posix(),
        "--split",
        "train",
        "--image-size",
        str(args.image_size),
        "--num-samples",
        "16",
    ]
    if paired_active:
        cmd_s04.extend(["--paired", "--batch-size", "8"])

    steps: list[tuple[str, list[str]]] = [
        ("Step 1.1 — Zero-Leakage Manifest, Protocols & Representativeness Check", cmd_s01),
        ("Step 1.2 — GenD Training Augmentations & Sec. 4.6 Degradation Suite Check", cmd_s02),
    ]
    if not args.skip_pack:
        steps.append(("Step 1.3 — Aligned Face Crop & Colab .tar Shard Packing", cmd_s03))
    steps.append(("Step 1.4 — HQReenactDataset & Batch Sampling Verification", cmd_s04))

    outputs = {
        "manifest_csv": manifest_csv,
        "stats_json": stats_json,
        "aug_json": aug_json,
        "shard_out_dir": shard_out_dir,
    }
    return steps, outputs


def _print_environment_and_colab_warnings(args: argparse.Namespace) -> None:
    env = detect_runtime_env()
    print("=" * 80)
    print("STEP 1 PIPELINE — HQREENACT ZERO-LEAKAGE DATA PREPARATION & COLAB SHARDING")
    print("=" * 80)
    print(
        f"Runtime detected : {'Google Colab' if env['in_colab'] else 'Local machine'} | "
        f"CUDA={env['cuda_available']} | GPU={env['gpu_name'] or 'None (CPU-only)'}"
    )
    print(
        f"Configuration    : subset={args.subset} | face_crop={args.face_crop} | "
        f"skip_pack={args.skip_pack} | paired={bool(args.paired or args.paired_ffhq_root)}"
    )

    if env["in_colab"] and not args.skip_pack:
        print(
            "\n[WARNING — COLAB DETECTED] You are running Step 1 packing inside Google Colab.\n"
            "  Reading 70,000 individual PNGs directly from Google Drive FUSE is very slow.\n"
            "  It is strongly recommended to run Step 1 packing ONCE locally on CPU, upload\n"
            "  the .tar shard to Drive, and only UNPACK the .tar onto /content/ in Colab."
        )
    if args.subset == "full" and not args.skip_pack:
        print(
            "\n[WARNING — HEAVY FULL PRESET] '--subset full' packs all ~69,988 images\n"
            "  (~7.2 GB raw / ~4.5 GB cropped, ~20+ min with --face-crop).\n"
            "  Prefer '--subset dev' (12,000 images, ~770 MB cropped / ~1.2 GB raw) for all\n"
            "  main experiments unless you specifically need final full-dataset verification."
        )
    if args.subset == "dev" and args.face_crop and not args.skip_pack:
        print(
            "\n[INFO — CPU TIMING] Packing 12,000 images with --face-crop takes ~3–4 minutes on\n"
            "  local CPU (~770 MB .tar output). Use '--subset fast_debug' for a ~25s smoke test."
        )
    print("=" * 80)


def _print_colab_handoff_banner(args: argparse.Namespace, outputs: dict[str, Path]) -> None:
    shard_dir = outputs["shard_out_dir"]
    print("\n" + "=" * 80)
    print("[COLAB PRO HANDOFF WARNING — WHAT MUST BE DONE IN GOOGLE COLAB PRO NEXT]")
    print("=" * 80)
    if args.skip_pack:
        print(
            "1. You ran with '--skip-pack'. Before moving to Colab Pro, re-run without\n"
            "   '--skip-pack' to generate fast .tar shard(s) (never stream raw PNGs over Drive FUSE)."
        )
    else:
        print(
            f"1. Upload the packed shard folder to Google Drive:\n"
            f"     Local folder : {shard_dir}\n"
            f"     Drive target : /MyDrive/sy23_gend/shards/{shard_dir.name}/\n"
            "2. At the start of your Google Colab Pro (L4 / A100) session, unpack to local SSD (~10–15s):\n"
            "     !mkdir -p /content/datasets\n"
            f"     !for f in /content/drive/MyDrive/sy23_gend/shards/{shard_dir.name}/*.tar; do tar -xf \"$f\" -C /content/datasets; done"
        )
    print(
        "3. WARNING: Steps 2–5 (CLIP ViT-L/14 & DINOv2-L feature extraction, GenD LN-tuning\n"
        "   in bfloat16, 6x6 transfer matrix & degradation curves) MUST be executed on\n"
        "   Google Colab Pro GPU (L4 24 GB / A100 40 GB) — NOT on local CPU."
    )
    print("=" * 80)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run all Step 1 scripts (s01 -> s02 -> s03 -> s04) in strict order."
    )
    parser.add_argument("--config", default="configs/datasets.yaml", help="Datasets YAML config.")
    parser.add_argument(
        "--subset",
        choices=["fast_debug", "dev", "full"],
        default="dev",
        help="Stratified subset preset (default: dev = 12,000 images).",
    )
    parser.add_argument(
        "--face-crop",
        action="store_true",
        help="Apply 1.3x aligned face cropping (-> 224x224 PNG) during Step 1.3 packing.",
    )
    parser.add_argument("--crop-margin", type=float, default=1.3, help="Face crop margin (default: 1.3).")
    parser.add_argument("--image-size", type=int, default=224, help="Target resolution (default: 224).")
    parser.add_argument(
        "--detector",
        choices=["ffhq_aligned", "auto", "mtcnn", "opencv"],
        default="ffhq_aligned",
        help="Face detector backend (default: ffhq_aligned).",
    )
    parser.add_argument(
        "--images-per-shard",
        type=int,
        default=0,
        help="Max images per .tar shard (0 = single .tar file).",
    )
    parser.add_argument("--skip-pack", action="store_true", help="Skip Step 1.3 (.tar shard packing).")
    parser.add_argument(
        "--skip-stats",
        action="store_true",
        help="Skip statistical representativeness check in Step 1.1.",
    )
    parser.add_argument("--paired", action="store_true", help="Enable paired train mode (DFG_FFHQ_ROOT).")
    parser.add_argument("--paired-ffhq-root", default=None, help="Explicit FFHQ 256x256 folder.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--runs-dir", default=None, help="Override Step 1 runs output folder.")
    parser.add_argument("--shards-dir", default=None, help="Override Step 1 shards output folder.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the exact ordered commands and warnings without executing them.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    _print_environment_and_colab_warnings(args)

    steps, outputs = build_step01_commands(args)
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
        print(f"\n[STEP 1 COMPLETE] All {len(steps)} sub-steps succeeded in {time.perf_counter() - t_total:.2f}s.")
        print(f"  Manifest CSV : {outputs['manifest_csv']}")
        if not args.skip_stats:
            print(f"  Stats Report : {outputs['stats_json']}")
        print(f"  Aug Report   : {outputs['aug_json']}")
        if not args.skip_pack:
            print(f"  Tar Shards   : {outputs['shard_out_dir']}")

    _print_colab_handoff_banner(args, outputs)


if __name__ == "__main__":
    main()
