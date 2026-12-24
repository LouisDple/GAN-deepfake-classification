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
| **Python code, YAML configs, unit tests, thin notebooks** (`src/`, `configs/`, `tests/`, `colab/`, `run_step01.py`) | **GitHub** (`git push` / `git pull`) | Fast local SSD clone on Colab (`/content/GAN-deepfake-classification`), full version control, and zero Drive FUSE corruption of `.git/`. |
| **Dataset `.tar` shards, manifests, reports, CSV metrics, plots & `<1 MB` checkpoints** (`shards/`, `runs/`) | **Synced Google Drive** (`.gitignore`d from GitHub) | Never bloats GitHub, survives Colab disconnects, and **automatically syncs back to your Ubuntu machine** under `MonDrive/sy23/projet/githubrepo/{shards,runs}/`. |

---

<<<<<<< HEAD
<<<<<<< HEAD
## Available Step 1 Notebooks (Choose One)

| Notebook | When to Use | `.tar` Needed? |
| :--- | :--- | :---: |
| [01_step01_simple_no_tar.ipynb](01_step01_simple_no_tar.ipynb) *(Easiest — Start Here!)* | Runs directly on your synced Drive `data/` + `manifest.csv` (~1 MB) with zero `.tar` packing or `tar -xf`. | **No** |
| [01_step01_data_preparation_and_verify.ipynb](01_step01_data_preparation_and_verify.ipynb) *(Optional High-Speed SSD Mode)* | Copies `.tar` shards to `/content/datasets/` for faster multi-epoch GPU training once you're ready for Steps 2–3. | Yes |

---

## Exact Step-by-Step Workflow for Step 1 (Easiest Zero-`.tar` Path)

### A. On Your Ubuntu Machine (Takes ~5 seconds!)
=======
## Exact Step-by-Step Workflow for Step 1

### A. On Your Ubuntu Machine (Once)
>>>>>>> 4d514e3c4c319439a5d551f2b145bde5a19e7b22
=======
## Exact Step-by-Step Workflow for Step 1

### A. On Your Ubuntu Machine (Once)
>>>>>>> 4d514e3c4c319439a5d551f2b145bde5a19e7b22
```bash
# 1. Verify all CPU unit tests pass locally
.venv/bin/pytest -q

<<<<<<< HEAD
<<<<<<< HEAD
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
=======
=======
>>>>>>> 4d514e3c4c319439a5d551f2b145bde5a19e7b22
# 2. Build the default dev subset (12,000 images, 1.3x face crop -> ~770 MB .tar shard)
#    (Use --subset fast_debug first for a 30-second test!)
python3 run_step01.py --subset dev --face-crop

# 3. Push your tested code to GitHub (shards/ and runs/ are gitignored and auto-sync via Drive)
git add src/ configs/ tests/ colab/ run_step01.py .agents/ README.md pyproject.toml requirements.txt
git commit -m "Step 1: zero-leakage data preparation, sharding & Colab launcher"
git push origin main
```

Wait until Google Drive finishes syncing `shards/step01_hqreenact_dev_facecrop_1p3x_224/` (~770 MB).

### B. On Google Colab Pro (`L4` or `A100` GPU)
1. Open [01_step01_data_preparation_and_verify.ipynb](01_step01_data_preparation_and_verify.ipynb) in Google Colab (from GitHub or Google Drive).
2. Select **Runtime → Change runtime type → L4 GPU** (or **A100 GPU**).
3. Run **Cells 1 → 5** in order:
   - **Cell 1:** Mounts Google Drive, auto-detects your synced `githubrepo` folder, checks GPU (`L4`/`A100`), sets `DFG_*` env vars.
   - **Cell 2:** Clones/pulls `main` from GitHub onto fast `/content/` SSD, runs `pip install -q -e ".[dev]"`, runs `test_smoke.py`.
   - **Cell 3:** Copies `step01_hqreenact_dev_facecrop_1p3x_224/*.tar` from Drive to `/content/` and unpacks to `/content/datasets/` in ~10–15s.
   - **Cell 4:** Runs one CLI command (`s04_pytorch_dataset_and_paired_batch_sampler --verify-all`) checking zero leakage, all 3 protocols, all files, Sec. 4.6 degradations, and a live PyTorch GPU DataLoader batch.
   - **Cell 5:** Confirms `runs/step01_data_preparation/reports/colab_step01_*_verification.json` is saved on Drive — which **automatically syncs back to your Ubuntu machine**.
<<<<<<< HEAD
>>>>>>> 4d514e3c4c319439a5d551f2b145bde5a19e7b22
=======
>>>>>>> 4d514e3c4c319439a5d551f2b145bde5a19e7b22

> **Tip:** If you want to test unpushed local edits on Colab before `git push`, simply change `CODE_SOURCE = "drive"` in Cell 1 (it copies your synced code safely to `/content/` SSD without touching `.git` on Drive).
