# Step 2 — UniversalFakeDetect (Ojha et al., CVPR 2023) Frozen ViT-L/14 Baselines

This folder implements Step 2 in strict execution order: frozen internet-scale ViT-L/14 feature extraction (`CLIP ViT-L/14` pre-projection 1024-d CLS token & `DINOv2 ViT-L/14` 1024-d CLS token), Cosine k-NN (`k=1, 3, 5, 9`), and Linear Probing evaluated across all mandatory cross-generator protocols (`6x6` Single-Generator Transfer, Nested LOAO, Cross-Family Transfer) and GenD Sec. 4.6 degradations.

## Folder & File Organization (Execution Order)

| Order | File | Purpose | Where to Run |
| :---: | :--- | :--- | :--- |
| **2.1** | `s01_vision_backbone_loader.py` | Unified loader for `clip_vit_l14` (pre-projection 1024-d CLS via `open_clip` / HF fallback), `dinov2_vit_l14` (`timm` / HF fallback), and `dummy_cpu` (zero-download deterministic 1024-d test encoder), plus LayerNorm-only PEFT hooks reused in Step 3. | **Colab Pro GPU** (`clip`/`dinov2`) or **Local CPU** (`dummy_cpu`) |
| **2.2** | `s02_extract_frozen_vit_features.py` | Extracts L2-normalized 1024-d frozen CLS embeddings into resumable `float16` `.npy` caches (~24 MB per 12,000-image `dev` degradation) with manifest-signature cache hits. | **Google Colab Pro GPU** (`L4` / `A100` in `bfloat16`) |
| **2.3** | `s03_ojha_cosine_knn_and_linear_probe.py` | Pure NumPy + scikit-learn implementation of `CosineKNNClassifier` (`k=1,3,5,9`, `class_margin` & `global_vote`) and `LinearProbeClassifier` (strictly val-calibrated `best_C` and `thr_val` via `calibrate_eer_threshold`). | **Local CPU** or **Colab Pro** (seconds) |
| **2.4** | `s04_evaluate_ojha_cross_generator_protocols.py` | Evaluates all classifiers on cached `.npy` features across `one_to_five` (6×6 matrix), `nested_loao` (4 train / 1 val / 1 test), `cross_family` (`Warping <-> HyperReenact`), and GenD Sec. 4.6 degradations; writes CSVs, `ojha_step02_summary.md`, and optional PNG plots. | **Local CPU** or **Colab Pro** (seconds) |
| **ALL** | `run_step02_ojha_baselines_pipeline.py` | **Master Step 2 Runner:** orchestrates `s01 -> s02 -> s04` in order, supports `--skip-extract` and `--dry-run`, and prints Local CPU vs. Google Colab Pro GPU warnings. | **Colab Pro GPU** (full) / **Local CPU** (`--dry-run` or `--skip-extract`) |

## Quick Execution Commands (Ubuntu Terminal)

Use `run_step02.py` from the repository root (automatically activates `.venv/bin/python3` if needed):

```bash
# 1) Instant local CPU dry-run preview (zero downloads, prints ordered commands & Colab warnings)
python3 run_step02.py --backbones dummy_cpu --subset fast_debug --dry-run

# 2) Local CPU end-to-end smoke test with dummy_cpu (no GPU required)
python3 run_step02.py --backbones dummy_cpu --subset fast_debug --degradations clean jpeg_q40 --device cpu --no-plots

# 3) Local CPU re-evaluation in seconds on .npy caches synced back from Google Colab Pro
python3 run_step02.py --subset dev --skip-extract

# 4) Full GPU run on Google Colab Pro (CLIP ViT-L/14 + DINOv2 ViT-L/14, all 8 YAML degradations)
python3 run_step02.py --subset dev --backbones clip_vit_l14 dinov2_vit_l14

# 5) Show all CLI options
python3 run_step02.py --help
```

## Local CPU vs. Google Colab Pro Guidance

> **Warning — Do NOT run real ViT-L/14 feature extraction (`clip_vit_l14` / `dinov2_vit_l14`) on local CPU!**
> Extracting 12,000 images × 8 degradations on CPU takes hours, whereas **Google Colab Pro (`L4` / `A100` GPU in native `bfloat16`)** finishes in a few minutes using the zero-`.tar` launcher [02_step02_ojha_baselines_no_tar.ipynb](../../../colab/02_step02_ojha_baselines_no_tar.ipynb).

- **On Google Colab Pro GPU:** Run [colab/02_step02_ojha_baselines_no_tar.ipynb](../../../colab/02_step02_ojha_baselines_no_tar.ipynb). Resumable `float16` `.npy` feature caches (~24 MB each), metric CSVs, plots, and `ojha_step02_summary.md` are written directly to synced Google Drive and automatically appear on your Ubuntu machine.
- **On Local Ubuntu CPU:** Use `--backbones dummy_cpu --dry-run` for wiring checks, run `.venv/bin/pytest -q`, and once `.npy` caches sync from Drive, re-run Step 2.4 evaluations locally in seconds with `python3 run_step02.py --subset dev --skip-extract`.

## Output Folder Structure

All Step 2 outputs are saved under `runs/step02_ojha_baselines/` (override with `--runs-dir` or `DFG_RUNS_ROOT`):

```text
runs/step02_ojha_baselines/
├── features/
│   ├── clip_vit_l14_dev_clean_feats.npy        # (12000, 1024) float16 (~24 MB)
│   ├── clip_vit_l14_dev_clean_meta.json        # manifest MD5 signature & resume status
│   ├── clip_vit_l14_dev_jpeg_q80_feats.npy
│   ├── ...
│   └── dinov2_vit_l14_dev_clean_feats.npy
└── results/
    ├── clip_vit_l14/
    │   ├── ojha_one_to_five_6x6_matrix.csv
    │   ├── ojha_nested_loao_results.csv
    │   ├── ojha_cross_family_results.csv
    │   ├── ojha_degradation_robustness.csv
    │   ├── ojha_step02_summary.md
    │   ├── heatmap_6x6_auroc_<clf>.png
    │   ├── heatmap_6x6_fnr_<clf>.png
    │   └── degradation_curves.png
    └── dinov2_vit_l14/
        └── ...
```
