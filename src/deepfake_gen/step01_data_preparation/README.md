# Step 1 — Zero-Leakage HQReenact Data Preparation & Colab Pro Sharding

This folder contains all Step 1 scripts in strict execution order. Every script includes top-of-file documentation explaining its scientific role, all CLI options, and whether to run it locally on CPU or on Google Colab Pro.

## Folder & File Organization (Execution Order)

| Order | File | Purpose | Where to Run |
| :---: | :--- | :--- | :--- |
| **1.1** | `s01_build_zero_leakage_manifest_and_protocols.py` | Scans `data/datasetfake256/not_upscaled/` & `data/real_256/`, enforces zero FFHQ subject leakage on BOTH `source` (`XXXXX`) and `target` (`YYYYY`) IDs, builds stratified subsets (`fast_debug` / `dev` / `full`), verifies the 3 cross-generator protocols (`one_to_five`, `nested_loao`, `cross_family`), runs the representativeness check, and supports optional FFHQ paired training. | **Local CPU** (~5–10s) |
| **1.2** | `s02_augmentations_and_degradation_suite.py` | Implements GenD training augmentations (hflip, affine, Gaussian blur, color jitter, JPEG compression) and the GenD Sec. 4.6 evaluation degradation suite (blur σ, JPEG quality, resize `224/112/64`) + CLI self-check. | **Local CPU** (<1s) & imported on **Colab Pro** |
| **1.3** | `s03_face_crop_and_pack_colab_tar_shards.py` | Optionally applies aligned `1.3×` face cropping (`→ 224×224` PNG) and packs the subset into uncompressed `.tar` shard(s) + `manifest.csv` for 10–15s Colab `/content/` unpacking. | **Pack on Local CPU** → **Unpack on Colab Pro** |
| **1.4** | `s04_pytorch_dataset_and_paired_batch_sampler.py` | Provides `HQReenactDataset`, `PairedBatchSampler` (50/50 paired mini-batches for GenD Sec. 4.4), and `build_dataloader` (CPU-safe locally, native PyTorch on Colab Pro) + CLI sanity check. | **Local CPU** (<1s) & imported on **Colab Pro** |
| **ALL** | `run_step01_data_preparation_pipeline.py` | **Master Step 1 Runner:** executes `s01 → s02 → s03 → s04` in order and prints Local CPU vs. Google Colab Pro warnings & handoff commands. | **Local CPU** |

## Quick Execution Commands (Ubuntu Terminal)

### Option 1 — Easiest (One Command from the Repo Root)
You do not even need to remember the virtual environment path (`run_step01.py` automatically uses `.venv/bin/python3` if needed):

```bash
# 1) Quick test (~30 seconds, 1,200 images, with 1.3x face cropping)
python3 run_step01.py --subset fast_debug --face-crop

# 2) Main dataset build for Colab Pro (12,000 images, ~770 MB .tar cropped)
python3 run_step01.py --subset dev --face-crop

# 3) Main dataset build WITHOUT cropping (12,000 raw 256x256 PNGs, ~1.2 GB .tar, ~20 seconds)
python3 run_step01.py --subset dev

# 4) Preview what will run without creating any files
python3 run_step01.py --subset dev --face-crop --dry-run

# 5) Show all options
python3 run_step01.py --help
```

### Option 2 — Running an Individual Script Manually
Activate the virtual environment once per terminal session, then run any script directly with `python3`:

```bash
source .venv/bin/activate
python3 src/deepfake_gen/step01_data_preparation/s01_build_zero_leakage_manifest_and_protocols.py --subset dev --check-stats --verify-protocols
```

## Outputs Produced

- `runs/step01_data_preparation/manifests/hqreenact_<subset>_zero_leakage_manifest.csv`
- `runs/step01_data_preparation/reports/hqreenact_<subset>_representativeness_report.json`
- `runs/step01_data_preparation/reports/augmentations_and_degradations_verification.json`
- `shards/step01_hqreenact_<subset>_facecrop_1p3x_224/` (or `_raw_256/`) containing `.tar` shard(s), `manifest.csv`, and `pack_metadata.json`.

> **Colab Pro Warning:** Run Step 1 packing locally on CPU, upload the generated `.tar` shard(s) to Google Drive, and unpack to `/content/datasets/` at the start of your Colab Pro session. **Do NOT run Steps 2–5 (ViT-L/14 feature extraction & GenD training) on local CPU**—run them on Colab Pro GPU (`L4` / `A100`).
