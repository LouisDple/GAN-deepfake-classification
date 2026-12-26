# Steps 4 & 5 — Multi-Backbone Probability Ensembling, Multi-Layer Face Patch-CAM & Final Scoreboard

This package implements **Phase 4** and **Phase 5** of the HQReenact cross-generator deepfake detection pipeline, combining complementary Step 3 `<1 MB` GenD models (`CLIP ViT-L/14` + `DINOv2 ViT-L/14`), proving facial-feature evolution across strategic transformer depths (`L6 → L12 → L18 → L24`), and benchmarking all results directly against the original **HQReenact dataset paper (BIOSIG 2026, `Facereenactment_Dataset.pdf`)**.

## Module Execution Order

| Order | File | Purpose | Where to Run |
| :---: | :--- | :--- | :--- |
| **1** | `s01_ensemble_gend_models.py` | Zero-cost probability ensembling (`GenD-CLIP + GenD-DINOv2`), strict unseen-`val` threshold & optional weight tuning (`{0.0, 0.25, 0.5, 0.75, 1.0}`), clean + Sec. 4.6 degradations | Colab Pro GPU (or local CPU with `dummy_cpu`) |
| **2** | `s02_patch_cam_border_diagnostics.py` | Strategic multi-layer (`L6 → L12 → L18 → L24`) face-overlay Patch-CAM heatmaps + exact Phase 2e `CAM_bord_%` & `Attn_bord_%` comparing **Frozen Backbone (Before)** vs **GenD LN-Tuned (After)** | Colab Pro GPU (or local CPU with `dummy_cpu`) |
| **3** | `s03_paired_ffhq_training_helper.py` | Optional toggleable Phase 4 Exp A (FFHQ 256×256 paired training manifest & unpaired-vs-paired comparison; gracefully skips if `DFG_FFHQ_ROOT` is absent) | Local CPU or Colab Pro |
| **4** | `s04_build_final_cross_generator_scoreboard.py` | Master cross-generator scoreboard (`MD`/`CSV`), verbatim HQReenact BIOSIG 2026 comparison (`Effort`, `DeiTFake`, `OpenCLIP+SVC`, `DINOv2+SVC`), Sec. 4.6 degradation table, and 4 publication PNG figures | Local CPU (~1s) or Colab Pro |
| **All** | `run_step04_05_final_evaluation_pipeline.py` | Master orchestrator running `s01 → s02 → s03 → s04` in order (or via root launcher `python3 run_step04_05.py`) | Local CPU (`--dry-run` / `--skip-gpu-eval`) or Colab Pro |

## Simple Ubuntu Terminal Commands

Run from the repository root:

```bash
# 1. Preview all ordered Steps 4 & 5 commands locally (instant, zero GPU)
python3 run_step04_05.py --dry-run --device cpu

# 2. Rebuild the full final scoreboard & HQReenact BIOSIG 2026 comparison locally from synced Drive CSVs (~1s)
python3 run_step04_05.py --skip-gpu-eval

# 3. Full GPU pipeline on Google Colab Pro (recommended: open colab/04_step04_05_ensemble_patchcam_and_scoreboard.ipynb)
python3 run_step04_05.py --manifest /content/manifest_colab.csv --root-dir /content --protocol cross_family
```

## Outputs Written to `runs/step04_05_final_evaluation/`

- `ensemble/`: `ensemble_test_results.csv`, `ensemble_degradation_robustness.csv`, `ensemble_summary.json`
- `patch_cam/`: `patch_cam_layer_evolution.csv`, `patch_cam_per_image.csv`, `patch_cam_summary.csv`, `patch_cam_summary.json`, plus face-overlay `L6 → L24` grids (`face_heatmap_layer_evolution_*.png`), global mean spatial maps (`face_heatmap_global_mean_layers_*.png`), and `patch_cam_layer_evolution_curve.png`
- `paired_ffhq/`: `paired_ffhq_status.json` (plus optional paired manifest & `paired_vs_unpaired_comparison.csv` when FFHQ 256×256 is provided)
- `scoreboard/`: `final_master_scoreboard.md`, `final_master_scoreboard.csv`, `final_vs_hqreenact_paper_comparison.csv`, `final_degradation_comparison.csv`, and `fig01`–`fig04` high-DPI publication charts
