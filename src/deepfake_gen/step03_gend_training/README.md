# Step 3 — GenD (Yermakov et al., 2025) LayerNorm-Only PEFT & Hyperspherical Training

This folder implements Step 3 in strict execution order: GenD hyperspherical loss (`L = CE + alpha * L_align + beta * L_uniform` computed in `float32`), LayerNorm-only PEFT (`~0.03%` trainable parameters + linear head on L2-normalized 1024-d pre-projection CLS tokens for `CLIP ViT-L/14` and `DINOv2 ViT-L/14`), resumable `<1 MB` Colab Pro training (`bfloat16` on L4/A100, `float16 + GradScaler + gradient_checkpointing` on T4), and unseen-generator evaluation compared side-by-side against Step 2 Ojha baselines.

## Folder & File Organization (Execution Order)

| Order | File | Purpose | Where to Run |
| :---: | :--- | :--- | :--- |
| **3.1** | `s01_gend_hyperspherical_losses.py` | Implements `L_align`, `L_uniform`, and `GenDLoss` (`L = CE + 0.1 * L_align + 0.5 * L_uniform`) with pairwise squared distances strictly in `float32`, safe single-class/micro-batch edge handling, and NumPy + PyTorch support. | **Local CPU** or **Colab Pro** |
| **3.2** | `s02_gend_layernorm_classifier.py` | Implements `GenDClassifier` (freezing 99.97% of ViT-L/14 and unfreezing only `nn.LayerNorm` affine params + linear head), all 4 ablation modes (`full_gend`, `ln_ce_only`, `linear_probe`, `fft_neg_control`), `DummyCPUGenDModel`, and `<1 MB` lightweight checkpoint save/load helpers. | **Colab Pro GPU** (`clip`/`dinov2`) or **Local CPU** (`dummy_cpu`) |
| **3.3** | `s03_train_gend_colab_trainer.py` | Trains one cross-generator fold with `Adam` + 2-cycle cosine LR (`1e-5 <-> 3e-4`, 20 epochs), automatic `bfloat16`/`float16` precision & batch sizing, strict unseen-val-generator early stopping & `thr_val` calibration, and resumable `<1 MB` `last.pt` / `best_crossgen.pt` checkpoints. | **Google Colab Pro GPU** (`L4` / `A100`) or **Local CPU** (`dummy_cpu --dry-run`) |
| **3.4** | `s04_evaluate_gend_checkpoints.py` | Evaluates saved `best_crossgen.pt` checkpoints on strictly unseen test generators using frozen `thr_val` across GenD Sec. 4.6 degradations, merges Step 2 Ojha baseline CSVs into a GenD Table 6 ablation comparison, and writes `gend_step03_summary.md`, CSVs, and optional PNG plots. | **Colab Pro GPU** (real ViT-L/14) or **Local CPU** (`dummy_cpu`) |
| **ALL** | `run_step03_gend_training_pipeline.py` | **Master Step 3 Runner:** orchestrates `s01 -> s02 -> s03 (per fold) -> s04` in order, supports `--skip-train`, `--resume`, and `--dry-run`, and prints Local CPU vs. Google Colab Pro GPU warnings. | **Colab Pro GPU** (full) / **Local CPU** (`--dry-run`) |

## Quick Execution Commands (Ubuntu Terminal)

Use `run_step03.py` from the repository root (automatically activates `.venv/bin/python3` if needed):

```bash
# 1) Instant local CPU dry-run preview (zero downloads, prints ordered commands & Colab warnings)
python3 run_step03.py --backbone dummy_cpu --subset fast_debug --dry-run --device cpu --max-steps 2

# 2) Full GenD training (Setup 4: LN + L2 + L_align + L_uniform) on Google Colab Pro
python3 run_step03.py --backbone clip_vit_l14 --ablation full_gend --protocol cross_family --subset dev --face-crop --resume

# 3) GenD ablation (Setup 3: LN + CE only, without L2 normalization / hyperspherical loss)
python3 run_step03.py --backbone clip_vit_l14 --ablation ln_ce_only --protocol cross_family --subset dev --face-crop --resume

# 4) Full GenD training with DINOv2 ViT-L/14 backbone on Google Colab Pro
python3 run_step03.py --backbone dinov2_vit_l14 --ablation full_gend --protocol cross_family --subset dev --face-crop --resume

# 5) Re-evaluate already-saved <1 MB checkpoints without retraining (merges Step 2 Ojha CSVs)
python3 run_step03.py --backbone clip_vit_l14 --protocol cross_family --subset dev --skip-train

# 6) Show all CLI options
python3 run_step03.py --help
```

## Local CPU vs. Google Colab Pro Guidance

> **Warning — Do NOT train real ViT-L/14 GenD models (`clip_vit_l14` / `dinov2_vit_l14`) on local CPU!**
> Multi-epoch ViT-L/14 training over 12,000 images on CPU takes many hours/days, whereas **Google Colab Pro (`L4` 24 GB / `A100` 40 GB GPU in native `bfloat16`)** finishes in minutes using [colab/03_step03_gend_training.ipynb](../../../colab/03_step03_gend_training.ipynb).

- **On Google Colab Pro GPU (Recommended):** Open [colab/03_step03_gend_training.ipynb](../../../colab/03_step03_gend_training.ipynb). Cell 3 unpacks your pre-built `DRIVE_PROJECT_DIR/data.tar.gz` (7.2 GB) once onto fast local `/content/data/` SSD (~15–30s, skipped on re-runs), then Cell 4 runs `run_step03_gend_training_pipeline` with `--resume` so `<1 MB` checkpoints (`last.pt`, `best_crossgen.pt`), CSV metrics, plots, and `gend_step03_summary.md` save directly to Google Drive and auto-sync back to Ubuntu.
- **On Local Ubuntu CPU:** Use `python3 run_step03.py --backbone dummy_cpu --subset fast_debug --dry-run --device cpu --max-steps 2` for instant command/wiring checks and `.venv/bin/pytest -q` before pushing to GitHub.

## Output Folder Structure

All Step 3 outputs are saved under `runs/step03_gend_training/` (override with `--runs-dir` or `DFG_RUNS_ROOT`):

```text
runs/step03_gend_training/
├── checkpoints/
│   └── <backbone>/
│       └── <ablation>/                       # full_gend | ln_ce_only | linear_probe | fft_neg_control
│           └── <protocol>/                   # cross_family | nested_loao | one_to_five
│               └── <fold>/                   # e.g. warping_to_latent, latent_to_warping
│                   ├── last.pt               # Resumable <1 MB trainable LN + head + optimizer state
│                   ├── best_crossgen.pt      # Best unseen-val-generator <1 MB checkpoint + thr_val
│                   ├── history.csv           # Per-epoch train loss & unseen-val AUROC/AP/D-EER
│                   └── train_summary.json    # Fold metadata, trainable parameter budget & best epoch
└── results/
    └── <backbone>/
        └── <protocol>/
            ├── gend_test_results.csv            # Unseen test generator metrics at frozen thr_val
            ├── gend_degradation_robustness.csv  # GenD Sec. 4.6 blur/JPEG/resize sweep
            ├── gend_ablation_comparison.csv     # Side-by-side GenD Table 6 vs. Step 2 Ojha baselines
            ├── gend_step03_summary.md           # Readable Markdown summary report
            └── gend_degradation_comparison.png  # Optional degradation curve plot
```
