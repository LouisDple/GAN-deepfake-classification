# Master Project Plan — Cross-Generator Deepfake Detection on HQReenact

> **Goal:** Achieve state-of-the-art **cross-attack / cross-generator** deepfake classification on your **HQReenact** dataset (generalizing from seen generation methods to **unseen** generation models and unseen generator families), grounded in **UniversalFakeDetect** (Ojha et al., CVPR 2023) and **GenD** (Yermakov et al., 2025), and engineered cleanly for **Google Colab Pro** + **Antigravity CLI (`agy`)**.
>
> **Confirmed Configuration:**
> - **Core Dataset (100% Self-Contained):** Your `HQReenact` dataset (`data/datasetfake256/not_upscaled/` vs. `data/real_256/`, 69,988 PNGs at 256×256, no GPEN1024 upscaling), covering **6 distinct face-reenactment generators** across **2 architectural families**:
>   - **Warping / Motion-Transfer family (5 generators):** `DaGAN`, `LIA`, `MCNet`, `MRFA`, `TPSMM`
>   - **Latent StyleGAN2 / Hypernetwork family (1 generator):** `HyperReenact`
> - **No External Deepfake Benchmarks Needed:** All primary training, cross-generator validation, and unseen-generator testing happen **inside HQReenact** via strict **1→5 (`6×6` transfer matrix)**, **nested LOAO (`4-train / 1-val / 1-test`)**, and **cross-family (`Warping ↔ HyperReenact`)** splits.
> - **Optional Source Pairing (Phase 4):** Only public **FFHQ 256×256** (the exact real-face source dataset from which HQReenact was generated) is optionally used in Phase 4 to test GenD Section 4.4's *paired vs. unpaired* training hypothesis on HQReenact itself.
> - **Compute:** **Google Colab Pro** (`L4 24 GB` / `A100 40 GB` with native `bfloat16` and batch size `128`, plus automatic `fp16 + gradient checkpointing` fallback for T4) + local Linux CPU + **Antigravity CLI (`agy`)**.

---

## 1. Executive Diagnosis: Why Models Work Within One Generator but Fail Cross-Generator

Your Phase 0–2 diagnostics in `RESUME_PROJET_POUR_LLM.md` already proved the exact failure mechanism—and direct inspection of your `data/` folder revealed the structural root cause:

### Direct Verification on Your `data/` Folder
Inspecting all 69,988 images in `data/` shows:
- Fake filenames follow `XXXXX_to_YYYYY.png` (e.g., `00000_to_46940.png`):
  - `XXXXX` (`00000`) is the **target identity & background** being reenacted.
  - `YYYYY` (`46940`) is the **driving face** providing the pose/expression.
- **`0 / 34,991`** of the `XXXXX` target identities exist in `data/real_256/`, whereas **`34,991 / 34,991`** of the `YYYYY` driving faces exist in `data/real_256/`.
- Moreover, the 6 generators leave **completely different low-level signatures**:
  - `MCNet` / `MRFA` / `DaGAN` / `TPSMM` are soft (`lap_var = 52–96`, low HF energy `0.0041–0.0066`).
  - `LIA` is sharper and higher-contrast (`lap_var = 112.2`, `std = 50.4`), sitting closest to the real cluster in UMAP.
  - `HyperReenact` (StyleGAN2 inversion) has a completely different high-frequency spectrum (`hf_ratio = 0.0498`, **4× higher than reals** and **8–10× higher than warping models**!), forming an isolated island in UMAP.

### Mapping Your Cross-Generator Failure Modes to the Two Research Papers

| Problem Observed in Your Repo (Phase 0–2) | Explanation from the Papers | Concrete Fix in the New Plan |
| :--- | :--- | :--- |
| **1. High within-generator accuracy (`AUC ≈ 1.0`), poor cross-generator transfer (especially `Warping ↔ HyperReenact` and `→ LIA`)** | **Ojha et al. Sec. 3.2 (Asymmetric "Sink-Class" Collapse):** A classifier trained on Generator A latches onto Generator A's low-level fingerprint (e.g., warping blur or StyleGAN2 HF grid) and turns the `real` class into a **sink class** hosting everything that lacks Generator A's fingerprint—including unseen Generator B fakes! | **1)** Never fully fine-tune a CNN/ViT (`FFT`) or LoRA.<br>**2)** Benchmark **Ojha's frozen internet-scale ViT-L/14** (`CLIP ViT-L/14`, `DINOv2/v3 ViT-L`) with **Cosine k-NN** & **Linear Probing**, then upgrade to **GenD LN-Tuning (`0.03%`) + Hyperspherical L2 Uniformity & Alignment**. |
| **2. Severe threshold shift on unseen generators (`12–40%` FNR on `HyperReenact` & `LIA` in LOAO despite high ROC-AUC)** | **Ojha et al. Tab. 2–3 + GenD Metric Learning:** Standard BCE linear probes drift in logit scale on OOD generators (in Ojha, LC drops to `66.6%` acc on DeepFakes while Cosine NN gets `84.5%`). Enforcing a **unit hypersphere** (`L2-norm + Alignment + Uniformity`) yields tighter, better-calibrated cross-generator boundaries. | Evaluate **both** threshold-free (**AUROC**, **AP**, **D-EER**) and fixed-threshold (**Err / FNR** calibrated strictly on a held-out *validation generator*, never on the test generator!); compare Cosine NN, Linear Probe, and GenD hyperspherical head. |
| **3. `55–81%` of Patch-CAM energy is on borders/background; `lap_var` alone gets `0.981` AUC** | **GenD Sec. 4.4 (Unpaired Shortcut Learning):** Because HQReenact is *subject-disjoint* (`0/34,991` real counterparts share the fake's background), models exploit background distortion and raw sharpness gaps (`real_256` vs. `not_upscaled` fakes) instead of generator-agnostic facial artifacts. | **1)** Apply **aligned tight face cropping (`1.3×` margin → `224×224`)** + **GenD anti-shortcut augmentations** (Gaussian blur, JPEG compression, affine/resize, color jitter) to kill raw sharpness/background shortcuts.<br>**2)** In Phase 4, test **GenD Paired Training** by pairing training fakes `XXXXX_to_YYYYY.png` with their exact real FFHQ `XXXXX.png` counterparts! |
| **4. In-domain validation saturates immediately (`AUC = 1.000`), hiding cross-generator overfitting** | **GenD Sec. 3.2 (Validation Blindness):** Validating on the same generators used for training gives zero signal about when the model starts overfitting to seen-generator fingerprints. | Use **Nested Cross-Generator Validation**: always hold out **at least one unseen generator as the validation attack** for early stopping & threshold calibration (e.g., `4 train attacks / 1 val attack / 1 unseen test attack`, or `1 train / 1 val / 4 unseen test`). |
| **5. Easy 5→1 LOAO on clean `not_upscaled` PNGs can still mask shortcut reliance** | **GenD Sec. 4.6 (Degradation Stress Test) + Ojha 1→N Protocol:** Testing a detector trained on **1 single generator** across the **5 unseen generators** (`6×6` transfer matrix) AND testing under **JPEG / Gaussian blur / resize** exposes whether the detector learned genuine deepfake cues or brittle low-level shortcuts. | Make the **`6×6` Cross-Generator Transfer Matrix (1→5)**, **Cross-Family Transfer (`Warping ↔ HyperReenact`)**, **Nested LOAO**, and **Degradation Robustness Curves** the official project scoreboard. |

---

## 2. What to Keep vs. What to Rebuild from Scratch

### Keep (Valuable Assets)
- **`docs/Rapport_Synthese_Phase0_1_2.md` & `docs/RESUME_PROJET_POUR_LLM.md`**: Keep as your **Phase 0–2 Diagnostic Evidence** (the `lap_var = 0.981` audit, UMAP generator islands, `HyperReenact`/`LIA` LOAO FNR shift, and `55–81%` Patch-CAM border discovery).
- **`data/datasetfake256/not_upscaled/` & `data/real_256/`**: Your complete 69,988-image HQReenact dataset across all 6 generation methods.
- **Proven diagnostic ideas**: Patch-CAM peripheral energy (`CAM_bord_%`), strict fixed-threshold FNR/Err metrics, and subject-disjoint splitting (upgraded to split on **both** `source` and `target` FFHQ IDs to eliminate the `1.4%` residual overlap).

### Archived & Rebuilt Cleanly
- Legacy `src/pyscriptphase1and2/` and old notebooks are archived safely under `archive/phase0_2_legacy/`.
- All new code lives in the clean modular package **`src/deepfake_gen/`** tested locally on CPU with `pytest`, while **`colab/`** contains thin 5-cell Colab Pro launchers (`git pull` → unpack `.tar` shards to `/content/` → run CLI → save lightweight `<1 MB` checkpoints to Drive).

---

## 3. Clean Repository Organization

```text
githubrepo/
├── .agents/
│   └── rules/
│       └── project-rules.md          # Persistent cross-generator + Colab Pro rules for Antigravity CLI
├── archive/
│   └── phase0_2_legacy/              # Archived Phase 0–2 scripts & notebooks (reference only)
├── configs/
│   ├── datasets.yaml                 # HQReenact paths, 6 generators (2 families), & cross-generator split protocols
│   ├── exp_ojha_baseline.yaml        # Frozen CLIP ViT-L/14 & DINOv2-L -> Cosine k-NN & Linear Probe
│   ├── exp_gend_clip.yaml            # GenD: CLIP ViT-L/14 + LN-Tuning + L2 + Alignment/Uniformity
│   ├── exp_gend_dino.yaml            # GenD: DINOv2-L / DINOv3-L + LN-Tuning + UA
│   └── eval_cross_generator.yaml     # 6x6 1->5 matrix + Nested LOAO + Degradation robustness suite
├── colab/
│   ├── 01_prepare_and_ojha.ipynb     # Thin launcher: pack/unpack shards + Ojha ViT-L/14 baselines
│   ├── 02_train_gend.ipynb           # Thin launcher: GenD LN-tuning in bf16 on L4/A100
│   └── 03_eval_cross_gen.ipynb       # Thin launcher: 6x6 transfer matrix + degradations + Patch-CAM
├── src/
│   └── deepfake_gen/
│       ├── __init__.py
│       ├── data/
│       │   ├── manifest.py           # Zero-leakage ID-disjoint split builder (source & target IDs) + cross-generator fold definitions + optional FFHQ pairing
│       │   ├── preprocess.py         # Aligned face cropper (1.3x margin -> 224x224 PNG) + fast .tar shard packer
│       │   ├── datasets.py           # PyTorch Dataset supporting unpaired & paired batches from local SSD
│       │   └── augmentations.py      # GenD train augmentations (blur, JPEG, affine, jitter, flip) + Sec. 4.6 degradation eval suite
│       ├── models/
│       │   ├── backbones.py          # Unified loader via open_clip / timm / HF (CLIP ViT-L/14, DINOv2-L/v3-L, PE_core L)
│       │   ├── ojha.py               # Frozen feature bank + Cosine k-NN (k=1,3,5,9) + Linear Probe
│       │   ├── gend.py               # GenD module: LN-only unfreezing (0.03%) + L2-norm CLS + linear head + grad checkpointing
│       │   └── losses.py             # Cross-Entropy + alpha * L_align + beta * L_uniform (fp32 distance math)
│       ├── engine/
│       │   ├── train.py              # CLI trainer (bf16 on L4/A100, fp16 fallback on T4, cosine cyclic LR, unseen-attack val checkpointing, --resume)
│       │   ├── evaluate.py           # 6x6 cross-generator matrix, nested LOAO, cross-family eval, & degradation curves
│       │   └── diagnostics.py        # Patch-CAM border energy (CAM_bord_%) + UMAP/t-SNE + threshold calibration analysis
│       └── utils/
│           ├── io.py                 # Env-aware paths, YAML ${ENV:default} loader, deterministic seeds, GPU dtype detection
│           └── metrics.py            # AUROC, AP, D-EER, APCER/BPCER, fixed-val-threshold Err/FPR/FNR
├── tests/                            # Fast CPU unit tests (`pytest`)
├── docs/                             # Diagnostic synthesis & experiment logs
├── pyproject.toml
└── requirements.txt
```

---

## 4. Technical Roadmap (5 Phases, Built for Colab Pro)

```mermaid
flowchart LR
    P1["Phase 1\nZero-Leakage Splits\n& Anti-Shortcut Data"] --> P2["Phase 2\nOjha Baselines\n(Frozen ViT-L/14)"]
    P2 --> P3["Phase 3\nGenD Core\n(LN-Tuning + L2 UA)"]
    P3 --> P4["Phase 4\nData Pairing (FFHQ)\n& Backbone Ablations"]
    P4 --> P5["Phase 5\n6x6 Transfer Matrix,\nRobustness & CAM"]
```

### Phase 1 — Zero-Leakage Splits, Cross-Generator Protocols & Anti-Shortcut Preprocessing
**Objective:** Build leak-free, non-saturating **cross-generator** benchmarks directly on your 69,988-image HQReenact dataset (`not_upscaled` 256×256).
1. **Zero-leakage subject splitting (`manifest.py`):**
   - Parse **both** `source` (`XXXXX`) and `target` (`YYYYY`) FFHQ IDs from `XXXXX_to_YYYYY.png` and enforce strict connected-component / ID-disjoint `train / val / test` partitions so no person ever appears across splits.
2. **Define the 3 Official Cross-Generator Evaluation Protocols (all inside HQReenact):**
   - **Protocol A — `6×6` Single-Generator Transfer Matrix (`1 → 5`, Ojha et al. setup):**
     Train on **1 generator** (plus real split), evaluate on all **6 generators** (1 in-domain diagonal + **5 unseen generators** off-diagonal). Especially diagnostic for **`HyperReenact ↔ Warping`** and **`Warping ↔ LIA`**!
   - **Protocol B — Nested Leave-One-Attack-Out (`4 train / 1 val / 1 test`):**
     For each held-out test generator $g_{\text{test}}$, hold out a *different* unseen generator $g_{\text{val}}$ purely for early stopping and threshold calibration (GenD Sec. 3.2), and train on the remaining 4 generators.
   - **Protocol C — Cross-Family Generalization (`Warping ↔ Latent StyleGAN2`):**
     - `5 Warping (DaGAN, LIA, MCNet, MRFA, TPSMM) → HyperReenact` (train on 4 warping, val on 1 warping, test on unseen `HyperReenact`)
     - `HyperReenact → 5 Warping` (train solely on StyleGAN2 `HyperReenact`, test on all 5 warping models!).
3. **Anti-shortcut preprocessing & fast Colab I/O (`preprocess.py`, `augmentations.py`):**
   - Optional aligned face crop (`1.3×` margin → `224×224` PNG, matching GenD Sec. 3.2) to cut background bias.
   - **GenD training augmentations** (`torchvision.transforms.v2`): random horizontal flip, random affine, **Gaussian blur**, color jitter, and **JPEG compression**—crucial for `not_upscaled` 256×256 so models cannot cheat via raw sharpness (`lap_var`).
   - Pack splits into `.tar` shards on Google Drive → extract to local Colab SSD (`/content/datasets/`) in ~20–30 seconds at session start.

---

### Phase 2 — UniversalFakeDetect Baselines (Ojha et al., CVPR 2023)
**Objective:** Reproduce Ojha et al.'s exact cross-generator paradigm on HQReenact using **frozen internet-scale ViT-L encoders**.
1. Extract L2-normalized penultimate CLS features with **`CLIP ViT-L/14`** (224×224, `openai/clip-vit-large-patch14` / `open_clip` `ViT-L-14`) and **`DINOv2 ViT-L/14`** (plus `DINOv3 ViT-L/16` or `PE_core L` if weights are available).
2. Benchmark both Ojha classifiers across **Protocol A (`6×6` 1→5 matrix)**, **Protocol B (Nested LOAO)**, and **Protocol C (Cross-Family)**:
   - **Cosine Nearest Neighbor (`NN`, $k \in \{1, 3, 5, 9\}$)** — naturally resists threshold shift on unseen generators (`HyperReenact`, `LIA`).
   - **Linear Probing (`LP`)** — single linear layer + CE on frozen features (**GenD Ablation Setup #1**).
3. **Stress-test under degradations** (JPEG `q=80,60,40`, Gaussian blur `σ=1.0,2.0`, resize `112,64`) to expose any remaining low-level shortcut reliance.
- **Go/No-Go Check:** Confirm `CLIP ViT-L/14` beats your Phase 2 `ViT-B/16` baselines on cross-generator transfer (`1→5` and `Warping ↔ HyperReenact`), and check whether Cosine NN dramatically cuts fixed-threshold FNR on `HyperReenact` and `LIA` compared to Linear Probing.

---

### Phase 3 — Core Method: GenD (LN-Tuning + Hyperspherical Metric Learning)
**Objective:** Implement **GenD** cleanly and verify the exact ablation ladder from GenD Table 6 on **cross-generator** transfer in HQReenact.
1. **Model (`src/deepfake_gen/models/gend.py`):**
   - Backbone: `CLIP ViT-L/14` (primary), then `DINOv2-L` / `DINOv3-L` / `PE_core L` (secondary).
   - Freeze 99.97% of parameters; unfreeze **only** all `nn.LayerNorm` affine weights & biases (`~0.03%`, ~100k params on ViT-L) + linear classifier $W \in \mathbb{R}^{D \times 2}, b \in \mathbb{R}^2$.
   - Take the **1024-d pre-projection CLS token** (matching GenD Sec. 3.1) → **L2-normalize** onto the unit hypersphere → linear head.
2. **Loss (`src/deepfake_gen/models/losses.py`):**
   $$\mathcal{L} = \mathcal{L}_{\text{CE}} + \alpha\,\mathcal{L}_{\text{align}} + \beta\,\mathcal{L}_{\text{uniform}} \quad (\alpha = 0.1,\; \beta = 0.5)$$
   - Pairwise squared distances computed in `float32` for numerical stability under mixed precision:
     - $\mathcal{L}_{\text{align}} = \text{mean}_{y_i = y_j, i \neq j} \|z_i - z_j\|_2^2$
     - $\mathcal{L}_{\text{uniform}} = \log\big(\text{mean}_{i \neq j} \exp(-2\|z_i - z_j\|_2^2)\big)$
3. **Training recipe optimized for Google Colab Pro (L4 24 GB / A100 40 GB):**
   - **Optimizer:** Adam ($\beta_1=0.9, \beta_2=0.999$, `weight_decay=0.0`).
   - **LR Schedule:** Cosine cyclic LR—1-epoch linear warm-up `1e-5 → 3e-4`, 9-epoch cosine decay to `1e-5`, max 2 cycles (20 epochs).
   - **Precision & VRAM (auto-detected):**
     - **Colab Pro L4 / A100 (default):** Native `bfloat16` (exact match to GenD Sec. 3.1), batch size `128` directly (~10–20 min per 20-epoch run!).
     - **T4 fallback:** Automatic `float16 + GradScaler + gradient_checkpointing`, micro-batch `64` × `grad_accum=2` (effective batch `128`).
   - **Checkpointing:** Save `last.pt` every epoch (LN + linear head only, `<1 MB`!) and `best_crossgen.pt` selected strictly on **held-out unseen-generator validation AUROC** (never on seen training generators!).
4. **Controlled Ablation Ladder (matching GenD Tab. 6 on cross-generator HQReenact):**
   - **Setup 1:** Frozen `CLIP ViT-L/14` + Linear Probe (Ojha)
   - **Setup 2:** Frozen `CLIP ViT-L/14` + Cosine NN (Ojha)
   - **Setup 3:** `CLIP ViT-L/14` + LN-Tuning + CE
   - **Setup 4 (Full GenD):** `CLIP ViT-L/14` + LN-Tuning + L2-Norm + CE + Alignment + Uniformity
   - *(Optional negative control)* Full Fine-Tuning (FFT) or rank-1 LoRA on 1 generator → demonstrate rapid sink-class collapse on unseen generators (verifying Ojha & GenD)!

---

### Phase 4 — Paired-Data Breakthrough (FFHQ) & Backbone Ensembling
**Objective:** Push cross-generator generalization to its ceiling using GenD's data-centric insight and complementary foundation backbones.
1. **Experiment A — Paired vs. Unpaired Training on HQReenact (Direct test of GenD Sec. 4.4):**
   - Download public **FFHQ 256×256** (the exact real dataset HQReenact was built from) to match training fakes `XXXXX_to_YYYYY.png` with their true real counterparts `XXXXX.png` (**same identity, same background**—used for the **training split only**, keeping validation and test strictly subject-disjoint using original `real_256`!).
   - Compare identical **GenD** models trained on **Unpaired HQReenact** vs. **Paired HQReenact** on the `6×6` cross-generator matrix, cross-family `Warping ↔ HyperReenact`, and `CAM_bord_%`!
   - *Expected breakthrough:* Paired training + blur/JPEG augmentations will force GenD to stop cheating on background/borders (`55–81%` → much lower) and focus on generator-agnostic facial forgery artifacts!
2. **Experiment B — Multi-Backbone Comparison & Zero-Cost Ensembling:**
   - Compare **GenD (`CLIP ViT-L/14`)** vs. **GenD (`DINOv2/v3 ViT-L`)** (and `PE_core L` if available).
   - Evaluate a **probability ensemble** (averaging softmax scores of `GenD-CLIP` + `GenD-DINO`), leveraging their complementary semantic vs. geometric representations.

---

### Phase 5 — Final Cross-Generator Scoreboard, Degradation Curves & Interpretability
**Objective:** Deliver an airtight, publication-quality evaluation directly proving cross-generator generalization on HQReenact:
1. **`6×6` Cross-Generator Transfer Heatmap (`1 → 5`):** Train on 1 generator (rows), test on all 6 generators (columns); report **mean unseen-generator AUROC ↑, AP ↑, D-EER % ↓, and fixed-val-threshold FNR % ↓** comparing Phase 2 baselines, Ojha NN/LP, GenD (Unpaired), GenD (Paired), and GenD Ensemble.
2. **Nested LOAO (`4-1-1`) & Cross-Family (`Warping ↔ HyperReenact`) Table:** Specifically highlighting fixed-threshold `FNR_thr_val_%` reduction on `HyperReenact` and `LIA` (solving the `12–40%` FNR failure from Phase 2b).
3. **Degradation Robustness Curves (GenD Fig. 5):** Unseen-generator AUROC & D-EER across Gaussian blur ($\sigma \in \{0, 0.5, 1.0, 1.5, 2.0, 3.0\}$), JPEG quality ($100 \to 20$), and resize ($224 \to 112 \to 64$).
4. **Spatial Shortcut Proof (Before vs. After):** Modernized Patch-CAM on your diagnostic images comparing **`CAM_bord_%`** before (Phase 2 frozen `ViT-B/16`: `55–81%` on background/borders) vs. after (**GenD `ViT-L/14`**).
5. *(Optional future extension only)* Zero-shot evaluation of your final HQReenact-trained GenD checkpoints on an external benchmark if you ever want to compare directly against HQReenact paper Tables 2–3.

---

## 5. Google Colab Pro + Antigravity CLI (`agy`) Workflow Guide

```mermaid
flowchart LR
    A["Local Linux + Antigravity CLI (agy)\nWrite code, YAML configs,\nrun CPU unit tests (pytest)"] -->|git push| B["GitHub Repo"]
    B -->|git pull| C["Google Colab Pro (L4 / A100)\nUnpack .tar to /content/,\nrun python -m deepfake_gen..."]
    C -->|save <1MB ckpts & CSVs| D["Google Drive\n/MyDrive/sy23_gend/"]
    D -->|sync CSV results| A
```

### Golden Rules for Google Colab Pro
1. **Thin notebooks only:** Each `.ipynb` in `colab/` has at most 5 cells: mount Drive + check GPU (`L4`/`A100`), `git pull` + `pip install -e .`, copy `.tar` shards from Drive to `/content/datasets/` and untar, run one CLI command (`!python -m deepfake_gen.engine.train ... --resume`), and verify CSVs/checkpoints saved to Drive.
2. **Always test locally on CPU first:** Run `.venv/bin/pytest` and a `--dry-run --device cpu --max-steps 2` smoke test locally before pushing to Colab Pro.
3. **Resumable lightweight checkpoints:** Save only trainable LN + linear head weights (`<1 MB`) + optimizer/scheduler state every epoch to Google Drive.

### Antigravity CLI (`agy`) Best Practices
Run `agy` from your repo root (`/home/depelley-louis/Documents/MonDrive/sy23/projet/githubrepo`). It automatically reads `.agents/rules/project-rules.md`.
- `/plan` before each milestone to review files & tests first.
- `/grill-me` if you want to refine a split design or hyperparameter choice interactively.
- `/fork` / `/resume` when testing an experimental idea (e.g., new backbone or loss weighting).
- `/diff` before every commit & push to Colab Pro.
- `/compact` between milestones to keep context crisp; `/learn` to save any PyTorch/Colab fixes permanently.
- `agy -p "<prompt>"` for fast one-shot scripts or summarizing new CSV results from Colab.

---

## 6. Copy-Pasteable Prompts for Antigravity CLI (`agy`)

### Prompt 0 — Rules & Clean Repo Skeleton *(DONE)*
Already executed and verified locally (`4 passed in 0.17s`).

### Prompt 1 — Zero-Leakage Splits, Cross-Generator Protocols, Face Crop & Data Packer
> Implement `src/deepfake_gen/data/manifest.py`, `preprocess.py`, `datasets.py`, and `augmentations.py`:
> 1. `manifest.py`: Scan `data/datasetfake256/not_upscaled/` and `data/real_256/` and build deterministic `train / val / test` splits where **no FFHQ subject ID** (neither `source` `XXXXX` nor `target` `YYYYY` in `XXXXX_to_YYYYY.png`) ever crosses split boundaries. Add clean helpers to generate manifests for our 3 cross-generator protocols:
>    - `one_to_five` (`6×6` transfer matrix: 1 train generator vs. 5 unseen test generators, with 1 held-out val generator),
>    - `nested_loao` (`4 train / 1 val / 1 test` generator splits),
>    - `cross_family` (`5 warping <-> HyperReenact`).
>    Also support optional `paired` train mode (matching `XXXXX.png` from `DFG_FFHQ_ROOT` for train fakes only, keeping val/test strictly subject-disjoint).
> 2. `preprocess.py`: Add a CLI tool to optionally apply aligned face cropping (`1.3×` margin → `224×224` PNG) and pack HQReenact splits into `.tar` shards + manifest CSV for fast Google Colab Pro `/content/` unpacking.
> 3. `augmentations.py`: Implement GenD training augmentations (random horizontal flip, random affine, Gaussian blur, color jitter, JPEG compression) AND the GenD Sec. 4.6 evaluation degradation suite (blur σ, JPEG quality, resize 224/112/64).
> 4. Write fast CPU unit tests in `tests/test_data.py` proving zero source/target identity leakage across splits, valid cross-generator fold masks (zero generator overlap between train/val/test), and paired batch sampling.

### Prompt 2 — UniversalFakeDetect Baselines (Ojha et al. 2023) + Colab Pro Launcher
> Implement Phase 2 (UniversalFakeDetect cross-generator baselines):
> 1. `src/deepfake_gen/models/backbones.py`: Unified loader for `CLIP ViT-L/14` (returning the **pre-projection 1024-d CLS token** for GenD and L2-normalized features for Ojha) and `DINOv2 ViT-L/14` (and optional `DINOv3 ViT-L/16` / `PE_core L`) via `open_clip` / `timm` / `transformers`, with gradient checkpointing toggle.
> 2. `src/deepfake_gen/models/ojha.py`: Frozen feature extraction to `.npy`, **Cosine k-NN** (`k=1,3,5,9`), and **Linear Probing (LP)** on L2-normalized features, with a runner that produces the full **`6×6` cross-generator transfer matrix** and **Nested LOAO** tables.
> 3. `src/deepfake_gen/utils/metrics.py`: Compute `AUROC`, `AP`, `D-EER (%)`, and fixed-threshold `Err_%`, `FPR_%`, `FNR_%` (threshold calibrated strictly on the held-out validation generator).
> 4. Create thin Colab Pro notebook `colab/01_prepare_and_ojha.ipynb` and CPU unit tests `tests/test_ojha.py`.

### Prompt 3 — GenD Model, Hyperspherical Losses & Colab Pro Trainer
> Implement Phase 3 (GenD: LN-Tuning + L2 Uniformity & Alignment):
> 1. `src/deepfake_gen/models/gend.py`: Build `GenDClassifier` wrapping our ViT-L backbone: freeze all parameters, unfreeze **only** `LayerNorm` affine parameters + linear head `(D -> 2)`, L2-normalize the CLS token before the linear head. Add a unit test asserting trainable params are ~0.03% of total params.
> 2. `src/deepfake_gen/models/losses.py`: Implement `GenDLoss = CE + alpha * L_align + beta * L_uniform` (default `alpha=0.1, beta=0.5`) with pairwise distances computed in `float32` for stability under `bfloat16`/`float16`. Unit test gradients and edge cases (e.g., single-class micro-batch).
> 3. `src/deepfake_gen/engine/train.py`: Clean CLI trainer with Adam (no weight decay), cosine cyclic LR (`1e-5 -> 3e-4 -> 1e-5`, 1-epoch warmup + 9-epoch decay × 2 cycles), automatic `bfloat16` on Colab Pro L4/A100 (`float16 + GradScaler + grad_checkpointing` fallback on T4), effective batch size 128, lightweight LN-only checkpoints (`<1 MB`), `--resume`, and checkpoint selection strictly on **held-out unseen-generator validation AUROC**.
> 4. Add `configs/exp_gend_clip.yaml`, `configs/exp_gend_dino.yaml`, `colab/02_train_gend.ipynb`, and a CPU `--dry-run --max-steps 2` test in `tests/test_train.py`.

### Prompt 4 — `6×6` Cross-Generator Benchmark, Degradation Curves & Patch-CAM Proof
> Implement Phase 4–5 evaluation and interpretability:
> 1. `src/deepfake_gen/engine/evaluate.py`: Given one or more checkpoints (supporting single models + probability ensembling of `GenD-CLIP` + `GenD-DINO`), compute the full **`6×6` cross-generator matrix (1→5)**, **Nested LOAO**, **Cross-Family (`Warping <-> HyperReenact`)**, and **GenD Sec. 4.6 degradation curves** (Gaussian blur, JPEG, resize). Export clean Markdown + CSV summary tables and matplotlib heatmaps/plots.
> 2. `src/deepfake_gen/engine/diagnostics.py`: Modernize the Phase 2e Patch-CAM border energy metric (`CAM_bord_%`) for `GenD` to compare peripheral/background reliance before (Phase 2 frozen ViT-B/16: 55–81%) vs. after (GenD ViT-L/14, unpaired & FFHQ-paired).
> 3. Add `colab/03_eval_cross_gen.ipynb` and unit tests `tests/test_eval.py`.

---

## 7. Execution Status

| Milestone | Status | Summary |
| :--- | :---: | :--- |
| **Prompt 0 — Rules & Clean Repo Skeleton** | `Done` | Created `.agents/rules/project-rules.md`, archived legacy code to `archive/phase0_2_legacy/`, scaffolded `src/deepfake_gen/`, verified `pip install -e ".[dev]"` & `pytest` locally. |
| **Prompt 1 — Zero-Leakage Splits, Cross-Gen Protocols & Packer** | `Next` | ID-disjoint splits on both `source` & `target`, `6×6` 1→5 & Nested LOAO manifests, optional FFHQ paired train builder, face cropper, `.tar` packer, GenD augmentations + degradation suite. |
| **Prompt 2 — Ojha Baselines (Frozen ViT-L/14)** | `Pending` | Unified `CLIP ViT-L/14` & `DINOv2/v3 ViT-L` loader, Cosine k-NN + Linear Probing on cross-generator protocols, Colab Pro notebook `01_prepare_and_ojha.ipynb`. |
| **Prompt 3 — GenD Core (LN-Tuning + L2 UA)** | `Pending` | `GenDClassifier` (0.03% trainable LN params), `GenDLoss` ($\alpha=0.1, \beta=0.5$), Colab Pro `bf16` trainer with `--resume` and unseen-generator validation checkpointing. |
| **Prompt 4 — `6×6` Matrix, Robustness & Patch-CAM** | `Pending` | Full cross-generator scoreboard (`1→5`, Nested LOAO, `Warping ↔ HyperReenact`), degradation curves, FFHQ paired vs. unpaired comparison, and before/after `CAM_bord_%`. |
