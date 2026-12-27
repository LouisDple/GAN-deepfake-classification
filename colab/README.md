# Google Colab Pro Launchers & Sync Protocol (`colab/`)

Every notebook in `colab/` follows the **Golden Rules for Google Colab Pro**:
1. **Thin notebooks only (strictly ≤ 5 cells):** Mount Drive + check GPU → `git pull` + `pip install -e .` → copy `.tar` shards to `/content/datasets/` & untar (~10–15s) → run ONE CLI command → verify outputs saved on Drive.
2. **Always test locally on CPU first:** Run `pytest` (and `--dry-run`) on Ubuntu before pushing to GitHub.
3. **Resumable lightweight checkpoints:** Future training steps save only trainable LN + linear head weights (`<1 MB`) + optimizer/scheduler state to Google Drive every epoch.

---

## Best Protocol: Combining GitHub + Synced Google Drive (No Conflicts, Zero Bloating)

Because your Ubuntu project folder (`/home/depelley-louis/Documents/MonDrive/sy23/projet/githubrepo`) is synced with Google Drive **and** connected to GitHub (`https://github.com/LouisDple/GAN-deepfake-classification.git`):

| What | Where it lives | Why |
| :--- | :--- | :--- |
| **Python code, YAML configs, unit tests, thin notebooks** (`src/`, `configs/`, `tests/`, `colab/`, `run_step01.py`, `run_step02.py`, `run_step03.py`, `run_step04_05.py`) | **GitHub** (`git push` / `git pull`) | Fast local SSD clone on Colab (`/content/GAN-deepfake-classification`), full version control, and zero Drive FUSE corruption of `.git/`. |
| **Dataset `.tar` shards, manifests, reports, CSV metrics, plots & `<1 MB` checkpoints** (`shards/`, `runs/`) | **Synced Google Drive** (`.gitignore`d from GitHub) | Never bloats GitHub, survives Colab disconnects, and **automatically syncs back to your Ubuntu machine** under `MonDrive/sy23/projet/githubrepo/{shards,runs}/`. |

---

## Available Colab Notebooks

| Step | Notebook | When to Use | `.tar` Needed? |
| :---: | :--- | :--- | :---: |
| **Step 1** | [01_step01_simple_no_tar.ipynb](01_step01_simple_no_tar.ipynb) *(Easiest — Start Here!)* | Runs directly on your synced Drive `data/` + `manifest.csv` (~1 MB) with zero `.tar` packing or `tar -xf`. | **No** |
| **Step 1** | [01_step01_data_preparation_and_verify.ipynb](01_step01_data_preparation_and_verify.ipynb) *(Optional High-Speed SSD Mode)* | Copies `.tar` shards to `/content/datasets/` for faster multi-epoch GPU training once you're ready for Step 3+. | Yes |
| **Step 2** | [02_step02_ojha_baselines_no_tar.ipynb](02_step02_ojha_baselines_no_tar.ipynb) *(Ojha Frozen ViT-L/14 Baselines)* | Extracts resumable `float16` `.npy` caches (~24 MB each) for `CLIP ViT-L/14` & `DINOv2 ViT-L/14` across all degradations and evaluates Cosine k-NN + Linear Probe on all 3 cross-generator protocols. | **No** |
| **Step 3** | [03_step03_gend_training.ipynb](03_step03_gend_training.ipynb) *(GenD Core — LN-Tuning + L2 UA)* | Unpacks your pre-built `DRIVE_PROJECT_DIR/data.tar.gz` (~7.2 GB) once to local `/content/data/` SSD (~20s) for fast 20-epoch `bfloat16` training, saving `<1 MB` resumable checkpoints (`last.pt`, `best_crossgen.pt`) + Table 6 ablation scoreboard vs. Step 2 directly to Drive. | Uses `data.tar.gz` |
| **Steps 4–5** | [04_step04_05_ensemble_patchcam_and_scoreboard_v2.ipynb](04_step04_05_ensemble_patchcam_and_scoreboard_v2.ipynb) *(Final Ensembling, L6→L24 Face Heatmaps & BIOSIG 2026 Scoreboard)* | Combines Step 3 `GenD-CLIP + GenD-DINOv2` via zero-cost probability ensembling, generates strategic multi-layer (`L6 → L12 → L18 → L24`) face-overlay Patch-CAM heatmaps + `CAM_bord_%` curves, and builds the final master scoreboard & 4 figures benchmarked verbatim against the original HQReenact paper (BIOSIG 2026). | Uses `data.tar.gz` |

---

## Exact Step-by-Step Workflow for Step 1 (Easiest Zero-`.tar` Path)

### A. On Your Ubuntu Machine (Takes ~5 seconds!)
```bash
# 1. Verify all CPU unit tests pass locally
.venv/bin/pytest -q

# 2. Generate the ~1 MB dev manifest + stats report (skipping .tar packing!)
python3 run_step01.py --subset dev --skip-pack

# 3. Push your tested code to GitHub (runs/ is gitignored and auto-syncs via Drive in ~1 second)
git add src/ configs/ tests/ colab/ run_step01.py .agents/ README.md pyproject.toml requirements.txt
git commit -m "Step 1: zero-leakage data preparation & Colab launchers"
git push origin main
```

### B. On Google Colab Pro (`L4` or `A100` GPU)
1. Open [01_step01_simple_no_tar.ipynb](01_step01_simple_no_tar.ipynb) in Google Colab.
2. Select **Runtime → Change runtime type → L4 GPU** (or **A100 GPU**).
3. Run **Cells 1 → 5** in order:
   - **Cell 1:** Mounts Google Drive, auto-detects your synced `githubrepo` folder, checks GPU.
   - **Cell 2:** Clones/pulls `main` from GitHub onto `/content/`, installs `pip install -q -e ".[dev]"`, runs `test_smoke.py`.
   - **Cell 3:** Reuses your synced `manifest.csv` directly (or builds it automatically if missing) — **no `.tar` anywhere**.
   - **Cell 4:** Runs one CLI command (`s04 --verify-all --max-verify-files 64`) checking zero leakage, all 3 protocols, 14 degradations, and a live PyTorch GPU `DataLoader` batch.
   - **Cell 5:** Confirms `runs/step01_data_preparation/reports/colab_step01_dev_notar_verification.json` is saved on Drive — which **automatically syncs back to your Ubuntu machine**.

> **Tip:** If you want to test unpushed local edits on Colab before `git push`, simply change `CODE_SOURCE = "drive"` in Cell 1 (it copies your synced code safely to `/content/` SSD without touching `.git` on Drive).

---

## Step 2 Workflow — Ojha Frozen ViT-L/14 Baselines (`CLIP` & `DINOv2`, Zero-`.tar`)

### A. Quick Local CPU Check on Ubuntu
```bash
# Preview ordered Step 2 commands & verify Colab handoff warnings locally (zero downloads)
python3 run_step02.py --backbones dummy_cpu --subset fast_debug --dry-run
```

### B. Run Feature Extraction & Evaluation on Google Colab Pro (`L4` or `A100` GPU)
1. Open [02_step02_ojha_baselines_no_tar.ipynb](02_step02_ojha_baselines_no_tar.ipynb) in Google Colab and select **L4 GPU** (or **A100 GPU**).
2. Run **Cells 1 → 5** in order:
   - **Cell 1:** Mounts Drive, auto-detects `githubrepo`, checks GPU (`bfloat16` on L4/A100), configures `SUBSET`, `BACKBONES`, and `DEGRADATIONS`.
   - **Cell 2:** Clones/pulls `main` onto `/content/`, installs `.[dev]`, `open-clip-torch`, `timm`, and `matplotlib`, and runs `tests/test_smoke.py`.
   - **Cell 3:** Reuses your synced Step 1 manifest CSV directly (no `.tar` anywhere) and normalizes paths into `/content/manifest_colab.csv`.
   - **Cell 4:** Runs one CLI command (`run_step02_ojha_baselines_pipeline`) executing `s01 -> s02 -> s04` and writing resumable `.npy` caches (~24 MB each), CSV metrics, plots, and `ojha_step02_summary.md` directly to Drive.
   - **Cell 5:** Displays each backbone's `ojha_step02_summary.md` and lists all saved artifacts auto-synced back to Ubuntu.

### C. Fast Local Re-Evaluation on Ubuntu CPU (Using Synced `.npy` Caches)
Once Colab Pro finishes and Google Drive syncs `runs/step02_ojha_baselines/features/` back to your laptop, you can re-run Step 2.4 evaluation locally in seconds without a GPU:
```bash
python3 run_step02.py --subset dev --skip-extract
```

---

## Step 3 Workflow — GenD Core (LN-Tuning `~0.03%` + L2 Uniformity & Alignment, Fast `data.tar.gz` SSD)

### A. Quick Local CPU Check on Ubuntu
```bash
# Instant local CPU smoke preview (zero downloads, zero GPU)
python3 run_step03.py --backbone dummy_cpu --subset fast_debug --dry-run --device cpu --max-steps 2
```

### B. Train & Evaluate on Google Colab Pro (`L4` or `A100` GPU)
1. Open [03_step03_gend_training.ipynb](03_step03_gend_training.ipynb) in Google Colab and select **L4 GPU** (or **A100 GPU**).
2. Run **Cells 1 → 5** in order:
   - **Cell 1:** Mounts Drive, auto-detects `githubrepo`, checks GPU (`bfloat16` on L4/A100, `float16 + grad_ckpt` on T4), configures `BACKBONE` (`clip_vit_l14` / `dinov2_vit_l14`), `ABLATION` (`full_gend` / `ln_ce_only`), `PROTOCOL` (`cross_family` / `nested_loao` / `one_to_five`), and `FACE_CROP = True`.
   - **Cell 2:** Clones/pulls `main` onto `/content/`, installs `.[dev]`, `open-clip-torch`, `timm`, and `matplotlib`, and runs `tests/test_smoke.py`.
   - **Cell 3:** Copies your pre-built `DRIVE_PROJECT_DIR/data.tar.gz` to `/content/`, extracts once into `/content/data/` (skipped automatically on subsequent runs in the same session!), deletes the temporary `/content/data.tar.gz`, and prepares `/content/manifest_colab.csv`.
   - **Cell 4:** Runs one CLI command (`run_step03_gend_training_pipeline --root-dir /content --resume`) executing `s01 -> s02 -> s03 -> s04` and saving lightweight `<1 MB` checkpoints (`last.pt`, `best_crossgen.pt`), `history.csv`, and Table 6 comparison reports vs. Step 2 directly to Drive.
   - **Cell 5:** Verifies `<1 MB` checkpoint sizes and displays `gend_step03_summary.md` (auto-synced back to Ubuntu).

---

## Steps 4 & 5 Workflow — Ensembling, Strategic Multi-Layer Face Patch-CAM & Final Scoreboard

### A. Quick Local CPU Check & Scoreboard Rebuild on Ubuntu
```bash
# Preview ordered Steps 4 & 5 commands locally (instant, zero GPU)
python3 run_step04_05.py --dry-run --device cpu

# Rebuild final scoreboard & HQReenact BIOSIG 2026 benchmark locally from synced Drive CSVs (~1s)
python3 run_step04_05.py --skip-gpu-eval
```

### B. Full GPU Ensembling, L6→L24 Face Heatmaps & High-DPI Figures on Google Colab Pro
1. Open [04_step04_05_ensemble_patchcam_and_scoreboard_v2.ipynb](04_step04_05_ensemble_patchcam_and_scoreboard_v2.ipynb) in Google Colab and select **L4 GPU** (or **A100 GPU**).
2. Run **Cells 1 → 5** in order:
   - **Cell 1:** Mounts Drive, auto-detects `githubrepo`, configures `PROTOCOL`, `DEGRADATION_PRESET` (`"full"` = all 14 GenD Fig. 5 conditions), `PATCH_CAM_LAYERS = "6,12,18,24"`, and optional `RETRAIN_LATENT_TO_WARPING_LOGIT_SCALE = False`.
   - **Cell 2:** Clones/pulls `main` onto `/content/`, installs `.[dev]`, `open-clip-torch`, `timm`, and `matplotlib`, and runs `tests/test_smoke.py`.
   - **Cell 3:** Reuses your existing `DRIVE_PROJECT_DIR/data.tar.gz` unpacked to local `/content/data/` SSD (~20s once per session) and writes `/content/manifest_colab.csv`.
   - **Cell 4:** Runs `run_step04_05_final_evaluation_pipeline` executing `s01 (CLIP+DINOv2 Ensemble) -> s02 (L6->L24 Face-Overlay Patch-CAM) -> s03 (Optional FFHQ Paired Check) -> s04 (Final Scoreboard + BIOSIG 2026 Comparison + 4 Figures)` straight into Drive.
   - **Cell 5:** Displays `final_master_scoreboard.md`, all 4 scoreboard figures, and sample `L6 → L24` face-overlay heatmaps inline (auto-synced back to Ubuntu!).
