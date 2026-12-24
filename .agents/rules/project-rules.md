# Project Rules — Cross-Generator Deepfake Detection (`deepfake_gen`)

Follow these rules in every Antigravity CLI (`agy`) session on this repository.

## 1. Scientific Goal & Evaluation Discipline
- **Primary goal:** Maximize **cross-attack / cross-generator** deepfake classification on our **HQReenact** dataset (`data/datasetfake256/not_upscaled/` vs. `data/real_256/`, 256x256 PNG, no GPEN1024 upscaling).
- **6 generators across 2 families:**
  - Warping / motion-transfer (5): `DaGAN`, `LIA`, `MCNet`, `MRFA`, `TPSMM`
  - Latent StyleGAN2 / hypernetwork (1): `HyperReenact`
- **No external deepfake benchmarks required:** All primary training, validation, and testing stay inside `HQReenact`. (Only public `FFHQ 256x256`—HQReenact's own real-face source—is optionally used in Phase 4 for the GenD paired-training ablation.)
- **Never judge a model on within-generator (in-domain) HQReenact alone:** Within-generator scores saturate at `AUC = 1.000` due to pipeline/border shortcuts.
- **Mandatory cross-generator protocols:**
  1. **`6x6` Single-Generator Transfer (`1 -> 5`, Ojha et al. protocol):** Train on 1 generator, test on the 5 unseen generators.
  2. **Nested Leave-One-Attack-Out (`4 train / 1 val / 1 test`):** Hold out an unseen generator strictly for early stopping and threshold calibration (GenD Sec. 3.2), and evaluate on a separate unseen test generator.
  3. **Cross-Family Transfer (`Warping <-> HyperReenact`):** Transfer between the 5 warping models and StyleGAN2 `HyperReenact`.
  4. **Degradation Robustness (GenD Sec. 4.6):** Evaluate unseen-generator transfer under Gaussian blur, JPEG compression, and resize downsampling.
- **Mandatory metrics:** Always report `AUROC`, `AP`, `D-EER (%)`, and fixed-threshold `Err_%`, `FPR_%`, `FNR_%` (where the threshold is calibrated strictly on the held-out **validation generator**, never on the unseen test generator).
- **Spatial shortcut verification:** Track Patch-CAM border energy (`CAM_bord_%`) to verify reduced peripheral/background reliance compared to the Phase 2 baseline (`55-81%`).

## 2. Data Hygiene, Reduced Subset & Pairing Rules
- HQReenact fake filenames follow `XXXXX_to_YYYYY.png` where `XXXXX` is the target identity/background (`0/34,991` exist in `real_256/`) and `YYYYY` is the driving face (`34,991/34,991` exist in `real_256/`).
- **Stratified Working Subset (Default = `dev`, 12,000 images):** To keep Colab Pro iterations and Drive `.tar` transfers (~1.2 GB) fast while faithfully imitating the ~70k population, all data/training CLIs MUST support `--subset {fast_debug, dev, full}` from `configs/datasets.yaml`:
  - `fast_debug`: `100` fakes + `100` reals per attack (`1,200` total) for instant smoke tests.
  - `dev` *(default)*: `1,000` fakes + `1,000` reals per attack (`12,000` total → `8,400 train / 1,800 val / 1,800 test`, `150` test fakes per unseen generator, 2–4 min/run on L4/A100).
  - `full`: all ~70,000 images (optional final verification only).
- **Representativeness check:** Verify the `dev` subset mirrors the full ~70k pool in class balance, per-attack proportions, and low-level stats (`mean`, `std`, `lap_var`, `hf_ratio`).
- **Zero-leakage splits:** Splits (`train` / `val` / `test`) MUST be strictly disjoint across BOTH `source` (`XXXXX`) and `target` (`YYYYY`) FFHQ IDs—never split naively by filename.
- **Optional paired training rule (GenD Sec. 4.4):** When running the Phase 4 paired-training ablation using public `FFHQ 256x256` (`XXXXX.png`), only the ~4,200 matching training counterparts are needed, and paired reals are used **only for the training split**. Keep validation and test strictly subject-disjoint using original `real_256/`.

## 3. Model & Architecture Guardrails
- **UniversalFakeDetect baselines (Ojha et al. 2023):** Frozen internet-scale ViT-L encoders (`CLIP ViT-L/14`, `DINOv2/v3 ViT-L`) with Cosine k-NN (`k=1,3,5,9`) and Linear Probing.
- **GenD core (Yermakov et al. 2025):** Freeze 99.97% of the ViT-L backbone; unfreeze **only** `LayerNorm` affine parameters (`~0.03%` of params) + linear head `(D -> 2)` on the **L2-normalized pre-projection CLS token** (1024-d for CLIP ViT-L/14).
- **GenD loss:** `L = CE + alpha * L_align + beta * L_uniform` (default `alpha=0.1, beta=0.5`); always compute pairwise squared distances in `float32` for numerical stability under mixed precision.
- **Avoid FFT / LoRA** except as explicit negative-control ablations demonstrating sink-class overfitting.

## 4. Local CPU <-> Google Colab Pro Engineering Workflow
- **Local machine:** Linux CPU-only. Never assume CUDA is available locally; keep `src/deepfake_gen/` importable without heavy GPU-only imports at package root, and always include fast CPU `pytest` unit tests + `--dry-run --device cpu --max-steps 2` smoke tests.
- **Google Colab Pro (L4 24 GB / A100 40 GB):**
  - Default precision: native `bfloat16` on Ampere/Ada GPUs (`torch.cuda.is_bf16_supported()`), automatic fallback to `float16 + GradScaler + gradient_checkpointing` if a T4 is assigned.
  - Effective batch size: `128` (native on L4/A100, or micro-batch `>= 64` with grad accumulation on T4 so alignment/uniformity losses have sufficient in-batch pairs).
  - **Fast I/O:** Pack datasets as `.tar` shards on Drive and extract to local `/content/datasets/` at session start. Never stream tens of thousands of small PNGs directly over Google Drive FUSE.
  - **Lightweight checkpoints:** Save only trainable LN + linear head weights (`<1 MB`) + optimizer/scheduler state to Google Drive every epoch, and always support `--resume`.
- **Thin notebooks only:** All ML logic lives in `src/deepfake_gen/` and `configs/*.yaml`. Notebooks in `colab/` should only mount Drive, `git pull`, unpack `.tar` shards, and run CLI entrypoints.

## 5. Step-by-Step Folder Organization, Self-Documenting Scripts & Ordered Runners
Follow this convention for **every project step** (Step 1, Step 2, Step 3, Step 4, Step 5):
- **Explicit step folders:** Group each milestone under a clear, informative folder inside `src/deepfake_gen/` (e.g., `step01_data_preparation/`, `step02_ojha_baselines/`, `step03_gend_training/`, `step04_paired_and_ensembles/`, `step05_cross_generator_evaluation/`) plus a concise `README.md` inside each step folder.
- **Explicit, ordered filenames:** Name scripts with a sortable step prefix and descriptive snake_case purpose (e.g., `s01_build_zero_leakage_manifest_and_protocols.py`, `s02_augmentations_and_degradation_suite.py`, `s03_face_crop_and_pack_colab_tar_shards.py`, `s04_pytorch_dataset_and_paired_batch_sampler.py`).
- **Rich in-file commentaries & CLI usage docs:** Every script MUST include a clear top-of-file guide explaining its role, where to run it (Local CPU vs. Google Colab Pro), copy-paste CLI examples, and every CLI option, plus informative section banners and inline comments.
- **Ordered master runner script per step:** Every step folder MUST include a Python orchestrator (`run_step0X_<name>_pipeline.py`) plus a simple root-level launcher (`run_step0X.py`, auto-switching to `.venv/bin/python3` if needed) so the user can always run a plain Ubuntu `python3 run_step0X.py ...` command directly, with `--dry-run` support and explicit **Local CPU vs. Google Colab Pro warnings**.
- **Simple single-line `python3` commands in docs:** Always write plain, single-line Ubuntu `python3` commands in docstrings and READMEs (avoid long `python -m` paths or backslash line-continuations).
- **Explicit output paths:** Organize generated artifacts under descriptive step folders (e.g., `runs/step01_data_preparation/{manifests,reports}/` and `shards/step01_hqreenact_<subset>_<variant>/`).
