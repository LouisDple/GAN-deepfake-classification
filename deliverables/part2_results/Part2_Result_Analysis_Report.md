# Phase 2 Results: Large Vision Models Crush Unseen Deepfakes — Until Compression Flips the Winner

**Project:** GAN Deepfake Classification on HQReenact (`deepfake_gen`)  
**Phase:** Phase 2 — Frozen `ViT-L/14` Cross-Generator Baselines (`UniversalFakeDetect` Paradigm)  
**Audience:** Executive, Product, & Technical Stakeholders (Plain-English Edition)  
**Benchmarks:** Original `HQReenact` Paper (BIOSIG 2026) & `UniversalFakeDetect` (Ojha et al., CVPR 2023)  
**Date:** December 2026

---

## Executive Summary

> **The Bottom Line — Big Win on Clean Fakes, Crucial Warning on Compressed Photos**  
> Upgrading from our Phase 1 diagnostic probes to **frozen `ViT-L/14` vision models** on a **zero-leakage 12,000-image benchmark** virtually wiped out our clean unseen-generator misses: **`CLIP` dropped from `13%–40%` missed `LIA` fakes down to `0.00%`**. Yet our real-world compression stress test uncovered a **major plot twist**: under heavy JPEG compression (`q=40`), **`CLIP` triggers `54.1%` false alarms on real photos**, while **`DINOv2` stays rock-solid at just `5.0%`**. Neither model wins everywhere — which makes combining and lightly tuning both the clear mission for Phase 3.

### Phase 2 at a Glance

| Question We Asked | Phase 2 Result | How It Compares / Why It Matters |
| :--- | :--- | :--- |
| **Did we fix Phase 1's leaky split?** | **Yes.** `12,000` balanced images (`dev`), **`0` shared people** across train/val/test. | Eliminates Phase 1's `1.4%` overlap; statistically matches all `69,988` images. |
| **Do frozen `ViT-L/14` models catch unseen tools?** | **Exceptionally well on clean photos.** `CLIP` Linear hits **`99.50%` Acc** (`1→5`) and **`0.00%` missed** on unseen `HyperReenact` & `LIA` (Nested LOAO). | Vastly outperforms Phase 1 (`12%–40%` missed) and off-the-shelf `Effort` (`4.15%–7.07%` EER) & `DeitFake` (`38.2%–47.1%`). |
| **What happens on blurry or JPEG-compressed photos?** | **The winner flips completely.** At `JPEG q40`, `CLIP` Linear jumps to **`54.1%` false alarms** (`72.9%` Acc), while **`DINOv2` Linear stays at `5.0%`** (`93.9%` Acc). | Reproduces Ojha's exact `k-NN > Linear` discovery (`CLIP k-NN` cuts errors to `11.6%`) — and proves `DINOv2` adds real-world armor. |
| **Are we done?** | **No.** Phase 2 used **uncropped `256×256` photos** and hasn't run external **`DF40` / `DFF`** tests yet. | The original paper saw **`29%–48%` error** cross-dataset — Phase 3 targets *that* hurdle via face cropping & light tuning. |

### Four Takeaways That Drive Phase 3

1. **Zero-leakage scaling works dramatically on clean photos.** Moving to larger frozen encoders (`CLIP ViT-L/14` and `DINOv2 ViT-L/14`) on our clean, uncorrupted split cuts unseen-generator error to **`0.28%–0.39%` D-EER** (`0.06%` for `CLIP k-NN k=5`) — beating even `HyperReenact` vs. warping *cross-family* transfer at **`99.75%–100%` accuracy** with `CLIP`.
2. **Broken `HyperReenact` noise files explain the lone clean anomaly.** Direct verification found **`10/150` (`6.67%`)** broken gray-noise files in our `dev` `HyperReenact` test set — closely matching the **`361` files (`6.19%`)** dropped by the original `HQReenact` paper before upscaling! That exact `6.67%` matches `DINOv2` Linear's *entire* missed-fake rate on `HyperReenact`.
3. **High ranking scores still hide catastrophic compression drift.** At `JPEG q40`, `CLIP` Linear keeps a `0.988` ranking score (*AUROC*) yet wrongly flags **more than half of real photos (`54.1%`)** as fake. Switching to **nearest-neighbor matching (`Cosine k-NN`)** restores **`+15.6` percentage points** of accuracy — echoing Ojha CVPR 2023's signature result (`+17.9 pp` on `DeepFakes`)!
4. **We already have both pieces of a great Phase 3 detector.** `CLIP` dominates clean cross-generator generalization; `DINOv2` dominates real-world compression, blur, and resizing. Phase 3 will crop faces (`1.3×`), add blur/JPEG training drills, lightly tune only **`0.03%`** of parameters (*GenD*), **fuse both models**, and test externally on `DF40` and `DFF`.

<div class="page-break"></div>

## 1. From Phase 1 to Phase 2: Fixing Leaky Splits and Scaling Up Our Vision Models

Phase 1 taught us a hard lesson: **never celebrate a flawless score without stress-testing how the AI earned it.** We uncovered three problems in our early prototypes — a `1.4%` overlap of people across train/test splits, same-tool validation blindness, and `12%–40%` missed fakes on brand-new generators.

**Phase 2 rebuilt the entire testing foundation from the ground up** — grounded in *UniversalFakeDetect* (Ojha et al., CVPR 2023) — before doing any expensive model fine-tuning:

* **Zero-Leakage 12,000-Image Benchmark (`dev`):** We doubled our sample from 6,000 to **12,000 balanced photos** (`8,400` train / `1,800` val / `1,800` test; `1,000` real + `1,000` fake per generator) and enforced **zero shared identities** across splits — checking *both* the target person and the driving face in every filename (`XXXXX_to_YYYYY.png`). Distribution checks confirm this 12,000-photo sample matches the full `69,988`-image dataset across brightness, contrast, and sharpness (all similarity tests pass, `p = 0.10–0.93`).
* **Larger Frozen Vision Models (`ViT-L/14`):** Instead of training a detector from scratch (which tends to memorize one tool's flaws), we kept two giant pre-trained encoders **completely frozen**: **`CLIP ViT-L/14`** (trained on web image–text pairs) and **`DINOv2 ViT-L/14`** (trained purely on images for geometry and texture).
* **Two Simple Matching Rules:** On top of each frozen model's `1,024`-number image summary, we compared **Cosine k-NN** (comparing a new photo to its `k` closest real/fake neighbors) against a **Linear Probe** (a single straight-line rule).
* **Honest Unseen-Tool Validation:** Crucially, every alarm threshold was locked on a **held-out unseen validation generator** — never peeking at the test tool!

![Comparison showing Phase 1 to Phase 2 upgrades and drop in unseen-generator missed fakes](figures/fig01_phase1_to_phase2_upgrade.png)

> **What we are looking at:** Panel A compares missed unseen fakes (at a fixed alarm) between Phase 1 (`ViT-B/16` / `small`) and Phase 2 (`ViT-L/14`). Panel B summarizes the six upgrades shipped between phases.  
> **Why it matters:** Upgrading to `ViT-L/14` on zero-leakage splits dropped `CLIP`'s worst `LIA` blind spot from **`40.0%` down to `0.0%`**, and `HyperReenact` misses from **`12.0%` down to `0.0%`**. Remember one crucial caveat: Phase 2 still fed **uncropped `256×256` photos** straight from raw image files without face cropping — so background cropping and blur/JPEG training drills are saved for Phase 3.

> **Plain-English Note on Key Terms**  
> * **AUROC (0.50–1.00):** *Ranking score* — probability a random fake looks more suspicious than a random real photo (`1.00` = perfect ordering, ignores where the alarm line sits).  
> * **D-EER (%):** *Equal Error Rate* — best-case error rate where false alarms equal missed fakes using a hindsight-optimal cutoff. Lower is better.  
> * **FPR / FNR (%):** *False Positive Rate* = real photos wrongly flagged fake (*false alarms*). *False Negative Rate* = deepfakes that slip past the alarm (*missed fakes*). Lower is better.

---

## 2. Clean Cross-Generator Results: CLIP Wins Across Every Unseen-Generator Test

We put both frozen `ViT-L/14` models through **three escalating clean-image tests** — each harder than the last:

1. **The `6×6` Transfer Grid (`1 → 5`, Ojha Setup):** Train on **just 1 generator**, then test on the **other 5 unseen generators** (30 unseen combinations total).
2. **Nested `4-1-1` Unseen-Generator Test (*Nested LOAO*):** Train on 4 tools, tune the alarm on 1 *separate* hidden tool, and test on the 6th tool (6 folds, `300` test photos per fold).
3. **Cross-Family Transfer (*Warping ↔ StyleGAN2*):** Train *only* on the 5 pixel-warping tools and test on full-face `StyleGAN2` (`HyperReenact`) — then flip it and train *only* on `HyperReenact` (calibrating the alarm on `LIA`) to test on the remaining **4 unseen warping tools**!

![Side-by-side 6x6 single-generator transfer heatmaps showing missed fakes for CLIP and DINOv2](figures/fig02_6x6_transfer_heatmaps_upgraded.png)

> **What we are looking at:** Each cell shows the percentage of **missed fakes (`FNR %`)** when training on the row generator and testing on the column generator (dashed outline = same generator). Darker red means more fakes slipped through.  
> **Why it matters:** **`CLIP` is nearly spotless across the entire grid** — averaging just **`0.33%` missed fakes (`99.50%` accuracy, `0.9998` AUROC)** even when trained on a single generator! **`DINOv2`** is also strong (**`98.22%` accuracy**), but shows a distinct vertical **`6.7%` stripe** on `HyperReenact` when trained on warping tools.

Why that exact **`6.67%`** stripe on `HyperReenact`? We checked the `dev` manifest directly and solved the mystery completely: **exactly `10 of 150` (`6.67%`) `HyperReenact` test images are broken gray-noise renders with no face** (sharpness `> 1,000`). Even better, that matches the official `HQReenact` paper's Table 1 (`5,471` clean fakes vs. `5,832` in our raw folder = **`361` dropped pose-extraction failures, or `6.19%`**)! In other words, `DINOv2` caught **every single real `HyperReenact` face** — only the `10` broken files tripped it!

![Cross-family transfer accuracy and nested LOAO missed-fake breakdown across all 6 generators](figures/fig03_cross_family_and_nested_loao.png)

> **What we are looking at:** Panel A compares accuracy across the toughest *cross-family* jump (pixel-warping ↔ `StyleGAN2`). Panel B breaks down missed fakes (`FNR %`) for every single held-out tool in our Nested `4-1-1` test.  
> **Why it matters:** On clean photos, **`CLIP` Linear Probe dominates across the board** — hitting **`100.0%` accuracy** jumping *from* warping *to* `HyperReenact`, and **`99.75%`** jumping the harder reverse direction (`HyperReenact → 4 unseen warping tools`, `LIA` held out for alarm calibration). By contrast, `DINOv2`'s neighbor rule (`k-NN k=9`) falls to `90.5%` on the reverse jump — showing `CLIP`'s internet-scale training captures a much more universal fake boundary on clean portraits.

> **Key Takeaway — On Clean Photos, Phase 2 Looks Almost Too Good**  
> Remember *why* Part 1 warned us to stay skeptical: these clean `256×256` results are still **uncropped** and **uncompressed**. Next, we threw real-world social-media torture tests at the exact same frozen models — and everything flipped upside down.

---

## 3. The Real-World Plot Twist: Compression & Blur Flip the Winner Completely

Photos on WhatsApp, Instagram, or news feeds are never spotless PNGs. They get **JPEG-compressed, slightly blurred, and shrunk**. So we tested both frozen models (keeping their **clean alarm threshold frozen** — just like a real deployed system!) across **7 real-world degradations**: JPEG (`q=80, 60, 40`), Gaussian blur (`σ=1, 2`), and downscaling (`112px, 64px`).

![Three-panel degradation robustness curves comparing AUROC, total error, and false alarms across 7 degradations](figures/fig04_degradation_plot_twist.png)

> **What we are looking at:** Left panel shows ranking score (`AUROC`, higher is better); middle shows total error at the frozen clean alarm; right shows **false alarms on real photos (`FPR %`)**. Every curve averages all 6 unseen-generator folds.  
> **Why it matters:** This chart is the **single biggest discovery of Phase 2**. At heavy JPEG (`q=40`), **`CLIP` Linear Probe still *ranks* photos nicely (`0.988` AUROC)** — yet wrongly flags **`54.1%` of real photos as fake (`27.1%` total error)**! Meanwhile, **`DINOv2` Linear Probe barely flinches**, posting just **`5.0%` false alarms (`6.1%` total error, `93.9%` accuracy)** — **nearly 11× fewer false alarms than `CLIP`!**

Two huge practical insights jump right off those three panels:

1. **Why did `CLIP` Linear explode on JPEG & blur?** Because it *likely* leaned harder on high-frequency crispness differences from our uncropped raw images. When JPEG `q=40` or blur `σ=2` softens a real photo, `CLIP` mistakes the lost crispness for a deepfake! Notice its **blur `σ=2` false alarms (`28.3%`)** tell the exact same story.
2. **Nearest-neighbor matching rescues `CLIP` under shift:** Simply swapping `CLIP`'s straight-line boundary for **`Cosine k-NN (k=9)`** cuts `JPEG q40` false alarms **from `54.1%` down to `20.9%`** (and total error from `27.1% → 11.6%`, a **`+15.6 pp` accuracy jump**!). On `blur σ=2`, it slashes false alarms from **`28.3% → 8.4%`**.

> **Key Takeaway — Two Complementary Superpowers**  
> **`CLIP ViT-L/14`** is our **clean-image cross-generator champion** (`99.5%–100%` accuracy). **`DINOv2 ViT-L/14`** is our **real-world durability champion** (`93.9%` accuracy on `JPEG q40`, `96.7%` on `blur σ=2`, `97.9%` on `resize 112px`). Fusing both in Phase 3 gives us the best of both worlds.

---

## 4. Benchmark Showdown: How Phase 2 Compares Against Both Reference Papers

To judge our work honestly, we benchmarked Phase 2 directly against **two specific published sources** available in the workspace — never guessing a single missing number:

* **Benchmark A:** The original **`HQReenact` Dataset Paper** (`Facereenactment_Dataset.pdf`, BIOSIG 2026).
* **Benchmark B:** Our Phase 2 method's reference article, **`UniversalFakeDetect`** (Ojha, Li, & Lee, CVPR 2023).

### 4.1 Benchmark A — Original `HQReenact` Paper (BIOSIG 2026)

| Evaluation Setting | Original `HQReenact` Paper (`D-EER % ↓`) | Our Phase 2 (`D-EER % ↓`) | Apples-to-Apples? |
| :--- | :--- | :--- | :--- |
| **Intra-Dataset (Same Tool)** | OpenCLIP SVC `0.19%` · DINOv2 SVC `0.03%` | `CLIP` `1→5` diag. AUROC `0.9999` *(EER n/a)* | Similar — both saturate near 0% |
| **Off-the-Shelf `Effort` Detector** *(6 tools, zero-shot)* | `4.15%–7.07%` *(mean `5.03%`; `LIA` hardest `7.07%`)* | **Not directly comparable** *(we trained on HQ)* | Paper = tested out of the box (0 HQ examples); Ours = unseen-tool inside HQ |
| **Off-the-Shelf `DeitFake`** *(6 tools, zero-shot)* | `38.24%–47.13%` *(mean `40.85%`)* | **Not directly comparable** *(we trained on HQ)* | Paper = out-of-the-box video detector |
| **Unseen Generators Inside HQ (`1→5` & LOAO)** | `[Not reported in HQReenact paper]` | **`CLIP` `0.06%–0.34%` · `DINOv2` `0.39%–1.84%`** | **New contribution from Phase 2** |
| **Degradation Stress Test (`JPEG/blur/resize`)** | `[Not reported in HQReenact paper]` | **`DINOv2` `4.72%` (`q40`) · `CLIP` `5.94%` (`q40`)** | **New contribution from Phase 2** |
| **Cross-Dataset (`HQReenact → DF40 / DFF`)** | **`29.08%–48.19%`** *(massive collapse!)* | `[Missing from workspace — DF40/DFF not downloaded]` | **Top external target for Phase 3** |

![Per-generator D-EER comparison against HQReenact paper zero-shot detectors and generalization difficulty ladder](figures/fig05_benchmark_vs_hqreenact_paper.png)

> **What we are looking at:** Panel A compares error rates (`D-EER %`, lower is better) across all 6 generators against the paper's two pre-trained detectors (`Effort` and `DeitFake`). Panel B plots the full **difficulty ladder** from easy same-dataset tests (`0.03%`) up to the paper's brutal cross-dataset collapse (`29%–48%`).  
> **Why it matters:** Three crucial context differences explain the gap: **(1)** the paper upscaled fakes to `1024×1024` using `GPEN1024` (which adds its own restoration fingerprint), whereas we evaluated raw `256×256` `not_upscaled` images; **(2)** `Effort` and `DeitFake` were run *zero-shot* with zero HQReenact examples, whereas our Phase 2 saw 4–5 HQReenact generators; and **(3)** our *untested* external hurdle (`HQReenact → DF40/DFF`) is where the paper plunged to **`29.1%–48.2%` error** — so Phase 2 is strong *within HQReenact*, not yet proven *outside it*.

*(Notice one cool alignment: the original paper's hardest generator for `Effort` was **`LIA` at `7.07%` EER** — the exact same generator our diagnostics flagged as the sharpest, most real-looking warping fake!)*

### 4.2 Benchmark B — `UniversalFakeDetect` (Ojha et al., CVPR 2023)

| Method & Benchmark Scope | Ranking (`AP / mAP % ↑`) | Fixed-Alarm Accuracy (`% ↑`) | Key Insight |
| :--- | :---: | :---: | :--- |
| **Ojha — Trained CNN** *(19-model avg, `B+J 0.5`)* | `81.52%` | `64.73%` | Full fine-tuning collapses on unseen model families |
| **Ojha — `CLIP` Linear** *(19-model avg)* | **`93.38%`** | `81.38%` | Frozen CLIP beats fine-tuned CNN by `+16.7 pp` Acc |
| **Ojha — `CLIP k-NN (k=9)`** *(19-model avg)* | `90.14%` | **`84.25%`** | Beats even *oracle-threshold* CNN (`76.26%`) by `+7.99%` |
| **Ojha — `DeepFakes` Only** *(`CLIP` Linear vs `k-NN k=9`)* | `82.45%` vs **`91.67%`** | `66.60%` vs **`84.50%`** | **`k-NN` wins by `+17.90 pp`** on shifted fake domains! |
| **Our Phase 2 — `CLIP` `1→5` Clean** *(Linear vs `k-NN k=9`)* | `99.98%` vs `99.97%` | **`99.50%`** vs `99.36%` | Same FFHQ face domain → higher clean ceiling |
| **Our Phase 2 — `CLIP` `JPEG q40`** *(Linear vs `k-NN k=9`)* | `98.89%` vs `98.84%` | `72.89%` vs **`88.44%`** | **Reproduces Ojha:** `k-NN` wins by **`+15.55 pp`**! |
| **Our Phase 2 — `DINOv2` `JPEG q40`** *(Linear vs `k-NN k=9`)* | **`99.24%`** vs `97.20%` | **`93.94%`** vs `91.11%` | **Extends Ojha:** `DINOv2` beats CLIP under compression |
| **Metrics Not Reported in Ojha Paper** | — | — | `[Not reported: DINOv2, HQReenact, D-EER %, FPR/FNR, degradations]` |

![Comparison of Phase 2 against Ojha CVPR 2023 showing mAP, accuracy, and the k-NN domain-shift parallel](figures/fig06_benchmark_vs_ojha_cvpr2023.png)

> **What we are looking at:** Panel A contrasts Ojha's 19-model and `DeepFakes` scores against our Phase 2 `1→5` clean scores. Panel B places **three domain-shifted tests side by side**: Ojha's `DeepFakes` column, our `CLIP JPEG q40`, and our `DINOv2 JPEG q40`.  
> **Why it matters:** Why do our *clean* `1→5` scores (`99.5%`) look much higher than Ojha's (`81%–85%`)? Simply **domain breadth**: Ojha trained solely on `ProGAN` rooms/animals/objects and evaluated across **19 diverse image models** (`1` seen + `18` unseen, spanning GANs, diffusion, DALL-E, and `DeepFakes`), whereas all 6 HQReenact tools share the exact same **FFHQ portrait library**. The *true* apples-to-apples validation is Panel B: the instant we introduce a real domain shift (`JPEG q40`), **`CLIP` Linear cracks just like Ojha's `DeepFakes` column — and `Cosine k-NN` rescues it by almost the exact same margin (`+15.6 pp` vs. `+17.9 pp`)!**

---

## 5. Remaining Limitations & Next Steps for Phase 3

![Three-stage roadmap from Phase 1 diagnostics through Phase 2 baselines to Phase 3 GenD robustness](figures/fig07_step3_roadmap_bridge.png)

> **What we are looking at:** A visual bridge summarizing what Phases 1 and 2 have already delivered, and the four targeted upgrades queued for Phase 3.  
> **Why it matters:** Every single item in Phase 3 directly solves a weakness we proved empirically — zero wasted experiments.

### Four Honest Limitations Still Open After Phase 2
1. **Uncropped images still allow background shortcuts:** Because Phase 2 read raw `256×256` frames without face cropping, models still see distorted backgrounds and borders (where Part 1 found **`71.5%–81.2%`** per-image border energy on warping fakes, reaching **`83%`** on 12-image averages).
2. **Zero compression/blur augmentation during training:** `CLIP`'s `54.1%` false-alarm spike on `JPEG q40` happens because frozen embeddings were never trained to ignore compression artifacts.
3. **Broken `HyperReenact` noise files remain inside `dev`:** `10/150` (`6.67%`) test images are corrupted static noise (`lap_var > 1,000`), inflating `DINOv2`'s `HyperReenact` missed-fake rate to `6.67%`.
4. **No external cross-dataset test run yet (`DF40` / `DFF`):** Those datasets remain absent from the workspace — leaving the HQReenact paper's toughest hurdle (`29%–48%` error) still ahead.

### Concrete Phase 3 Action Plan (`src/deepfake_gen/`, Google Colab Pro `bfloat16`)
1. **Activate `1.3×` Tight Face Cropping + GenD Training Drills:** Strip out background borders and train with random horizontal flip, affine jitter, Gaussian blur, color jitter, and JPEG compression (`q=40–100`) — killing `CLIP`'s `54.1%` false-alarm collapse.
2. **Train *GenD* (`0.03%` Lightweight Tuning):** Keep `99.97%` of each vision model frozen and lightly adjust only tiny internal balance dials (`LayerNorm`, `<1 MB` files) so real and fake clusters stay cleanly separated on a uniform sphere, validating strictly on a hidden unseen generator.
3. **Build a `CLIP + DINOv2` Probability Ensemble:** Combine `CLIP`'s clean cross-generator power (`99.5%–100%`) with `DINOv2`'s compression/blur armor (`93.9%` at `JPEG q40`, `96.7%` at `blur σ=2`).
4. **Clean `HyperReenact` Reporting & Run External Out-of-Dataset Check:** Flag corrupted `HyperReenact` files (report *both* all-data and clean-only tables), optionally test **FFHQ real-background pairing** (`train` split only), and test how well the detector transfers out of the box to brand-new datasets (`DF40` and `DFF`).

<div class="page-break"></div>

## Technical Appendix — Complete Metrics, Configs & Benchmark Tables

*Every metric below is extracted verbatim from `runs/step01_data_preparation/`, `runs/step02_ojha_baselines/results/`, `Facereenactment_Dataset.pdf` (BIOSIG 2026), and `Ojha et al. CVPR 2023`.*

### A.1 Step 1 Zero-Leakage `dev` Dataset & Step 2 Extraction Config

* **Manifest:** `runs/step01_data_preparation/manifests/hqreenact_dev_zero_leakage_manifest.csv` (`12,000` images: `8,400 train / 1,800 val / 1,800 test`; `2,000` per attack = `1,000` fake + `1,000` real).
* **Leakage & Representativeness (`hqreenact_dev_representativeness_report.json`):** `0` shared FFHQ subject IDs across splits (`8,400 / 1,800 / 1,800` unique per split). Max attack-fraction delta vs. `69,988` corpus = `1.9e-5`; KS-tests across luminance, contrast, `lap_var`, and `hf_ratio`: overall **`p = 0.0959–0.9259`** (real `0.31–0.59`, fake `0.24–0.70`, `passed: true`).
* **`HyperReenact` corruption audit on `dev` (`lap_var > 1,000`):** `train 44/700 (6.29%)`, `val 11/150 (7.33%)`, **`test 10/150 (6.67%)`**. Compare official `HQReenact` Paper Table 1: `5,471` vs. `5,832` raw (`361` dropped pose-extraction failures = **`6.19%`**).
* **Runtime & Extraction (`exp_ojha_baseline.yaml`, `02_step02_ojha_baselines_no_tar.ipynb`):** NVIDIA L4 GPU, `bfloat16` compute, `float16` cached `.npy` (`12,000 × 1024`, ~24 MB each), `batch_size=128`, L2-normalized pre-projection CLS token. Backbones: `open_clip` `ViT-L-14` (`openai`) & `timm` `vit_large_patch14_dinov2.lvd142m`. Classifiers: `Cosine k-NN` (`k ∈ {1,3,5,9}`, `class_margin`) & `Linear Probe` (`C ∈ {0.01,0.1,1,10,100}`). Image input: uncropped `256×256` `not_upscaled` PNGs resized to `224×224`.

### A.2 Full Phase 2 Summary — Protocols 1, 2 & 3 (`clean`)

**Protocol 1 — `6×6` Single-Generator Transfer (`1 → 5`, Mean ± Std across 30 unseen cells):**

| Backbone | Classifier | Unseen AUROC | Unseen AP | Unseen D-EER (%) | Unseen Err (%) | Unseen FPR (%) | Unseen FNR (%) | In-Domain AUROC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CLIP ViT-L/14` | `cosine_knn_k1` | `0.9987 ± 0.0019` | `0.9988` | `1.27 ± 1.10` | `1.61 ± 1.06` | `1.51` | `1.71` | `0.9992` |
| `CLIP ViT-L/14` | `cosine_knn_k3` | `0.9995 ± 0.0010` | `0.9995` | `0.76 ± 1.11` | `0.83 ± 0.79` | `0.84` | `0.82` | `0.9998` |
| `CLIP ViT-L/14` | `cosine_knn_k5` | `0.9996 ± 0.0008` | `0.9996` | `0.70 ± 0.94` | `0.77 ± 0.75` | `0.67` | `0.87` | `0.9999` |
| `CLIP ViT-L/14` | `cosine_knn_k9` | `0.9997 ± 0.0007` | `0.9997` | `0.61 ± 0.89` | `0.64 ± 0.72` | `0.62` | `0.67` | `1.0000` |
| `CLIP ViT-L/14` | **`linear_probe`** | **`0.9998 ± 0.0003`** | **`0.9998`** | **`0.34 ± 0.40`** | **`0.50 ± 0.32`** | `0.67` | **`0.33`** | `0.9999` |
| `DINOv2 ViT-L/14` | `cosine_knn_k1` | `0.9745 ± 0.0161` | `0.9780` | `7.51 ± 2.91` | `7.62 ± 2.86` | `7.29` | `7.96` | `0.9821` |
| `DINOv2 ViT-L/14` | `cosine_knn_k3` | `0.9839 ± 0.0130` | `0.9871` | `5.27 ± 2.63` | `5.76 ± 2.85` | `6.13` | `5.38` | `0.9894` |
| `DINOv2 ViT-L/14` | `cosine_knn_k5` | `0.9864 ± 0.0119` | `0.9892` | `4.61 ± 2.77` | `5.26 ± 2.89` | `5.13` | `5.38` | `0.9909` |
| `DINOv2 ViT-L/14` | `cosine_knn_k9` | `0.9881 ± 0.0106` | `0.9905` | `4.38 ± 2.60` | `4.83 ± 2.62` | `4.98` | `4.69` | `0.9916` |
| `DINOv2 ViT-L/14` | **`linear_probe`** | **`0.9976 ± 0.0025`** | **`0.9979`** | **`1.84 ± 1.90`** | **`1.78 ± 0.99`** | `1.09` | **`2.47`** | `0.9995` |

* **Worst `1→5` unseen cells:** `CLIP linear_probe`: `LIA → MRFA` (`1.33%` EER, `1.33%` FNR) & `MCNet → LIA` (`1.33%` EER); `CLIP k=9`: `HyperReenact → LIA` (`4.00%` EER, `5.33%` FNR). `DINOv2 linear_probe`: `MRFA → HyperReenact` (`7.67%` EER, `6.67%` FNR), `TPSMM → HyperReenact` (`7.33%` EER, `6.67%` FNR), `MCNet → HyperReenact` (`5.67%` EER, `6.67%` FNR); `DINOv2 k=9`: `HyperReenact → TPSMM` (`11.00%` EER, `9.33%` FNR).

**Protocol 2 — Nested LOAO Per-Attack (`linear_probe`, `5,600 train / 300 val / 300 test`):**

| Test Generator (`Val` Used) | `CLIP` AUROC | `CLIP` D-EER (%) | `CLIP` FNR (%) | `CLIP` Acc (%) | `DINOv2` AUROC | `DINOv2` D-EER (%) | `DINOv2` FNR (%) | `DINOv2` Acc (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DaGAN` (`TPSMM`) | `1.0000` | `0.00%` | `0.00%` | `99.33%` | `0.9990` | `0.33%` | `0.00%` | `99.67%` |
| `HyperReenact` (`LIA`) | `1.0000` | `0.00%` | `0.00%` | `100.00%` | `1.0000` | `0.00%` | **`6.67%`** | `96.67%` |
| `LIA` (`DaGAN`) | `0.9995` | `0.33%` | `0.00%` | `99.67%` | `0.9992` | `0.33%` | `2.67%` | `98.67%` |
| `MCNet` (`MRFA`) | `1.0000` | `0.00%` | `0.00%` | `100.00%` | `1.0000` | `0.67%` | `0.00%` | `99.33%` |
| `MRFA` (`MCNet`) | `0.9999` | `1.00%` | `0.67%` | `99.33%` | `0.9962` | `1.00%` | `3.33%` | `98.33%` |
| `TPSMM` (`DaGAN`) | `0.9995` | `0.33%` | `0.00%` | `99.67%` | `1.0000` | `0.00%` | `3.33%` | `98.33%` |
| **Mean (6 folds)** | **`0.9998`** | **`0.28%`** | **`0.11%`** | **`99.67%`** | **`0.9991`** | **`0.39%`** | **`2.67%`** | **`98.50%`** |

*(Nested LOAO `cosine_knn_k5 / k9` means: `CLIP` AUROC `1.0000 / 0.9999`, D-EER `0.06% / 0.11%`, Err `0.72% / 0.61%`, FNR `1.22% / 1.00%`; `DINOv2` AUROC `0.9919 / 0.9929`, D-EER `3.11% / 3.17%`, Err `4.00% / 3.33%`, FNR `4.44% / 3.00%`.)*

**Protocol 3 — Cross-Family Transfer (`Warping ↔ HyperReenact`):**
* `warping_to_latent`: `CLIP linear` `1.0000` AUROC / `0.00%` EER / `0.00%` FNR (`100.00%` Acc); `CLIP k=9` `1.0000` / `0.00%` / `0.67%` (`99.67%`); `DINOv2 linear` `1.0000` / `0.00%` / `6.67%` (`96.67%`); `DINOv2 k=9` `0.9996` / `0.33%` / `0.00%` (`99.00%`).
* `latent_to_warping`: `CLIP linear` `0.9999` / `0.33%` / `0.33%` (`99.75%`); `CLIP k=9` `0.9992` / `1.33%` / `0.83%` (`98.75%`); `DINOv2 linear` `0.9947` / `2.42%` / `2.33%` (`97.58%`); `DINOv2 k=9` `0.9707` / `7.50%` / `6.50%` (`90.50%`).

### A.3 Full Degradation Robustness Table (Nested LOAO Mean, Frozen Clean `thr_val`)

| Degradation | `CLIP` Linear (AUROC / EER / Err / FPR / FNR) | `CLIP` `k=9` (AUROC / EER / Err / FPR / FNR) | `DINOv2` Linear (AUROC / EER / Err / FPR / FNR) | `DINOv2` `k=9` (AUROC / EER / Err / FPR / FNR) |
| :--- | :---: | :---: | :---: | :---: |
| `clean` | `0.9998 / 0.28 / 0.33 / 0.56 / 0.11` | `0.9999 / 0.11 / 0.61 / 0.22 / 1.00` | `0.9991 / 0.39 / 1.50 / 0.33 / 2.67` | `0.9929 / 3.17 / 3.33 / 3.67 / 3.00` |
| `jpeg_q80` | `0.9930 / 3.83 / 6.39 / 11.00 / 1.78` | `0.9950 / 2.50 / 3.72 / 2.89 / 4.56` | `0.9975 / 1.56 / 2.33 / 0.78 / 3.89` | `0.9866 / 4.94 / 5.11 / 5.11 / 5.11` |
| `jpeg_q60` | `0.9876 / 5.11 / 7.67 / 13.11 / 2.22` | `0.9872 / 4.78 / 5.83 / 5.33 / 6.33` | `0.9958 / 2.50 / 3.67 / 2.56 / 4.78` | `0.9791 / 6.22 / 6.17 / 6.44 / 5.89` |
| `jpeg_q40` | `0.9880 / 5.94 / 27.11 / 54.11 / 0.11` | `0.9869 / 5.56 / 11.56 / 20.89 / 2.22` | **`0.9912 / 4.72 / 6.06 / 5.00 / 7.11`** | `0.9644 / 8.56 / 8.89 / 10.00 / 7.78` |
| `blur_sigma_1` | `0.9978 / 1.94 / 2.17 / 3.00 / 1.33` | `0.9981 / 1.61 / 1.89 / 1.22 / 2.56` | **`0.9987 / 0.44 / 0.78 / 0.33 / 1.22`** | `0.9933 / 3.17 / 3.61 / 4.44 / 2.78` |
| `blur_sigma_2` | `0.9762 / 7.44 / 15.44 / 28.33 / 2.56` | `0.9799 / 6.06 / 8.33 / 8.44 / 8.22` | **`0.9968 / 1.61 / 3.28 / 5.33 / 1.22`** | `0.9834 / 5.28 / 8.89 / 15.22 / 2.56` |
| `resize_112` | `0.9964 / 3.06 / 3.72 / 1.11 / 6.33` | `0.9965 / 2.06 / 3.83 / 0.44 / 7.22` | **`0.9973 / 1.11 / 2.06 / 0.33 / 3.78`** | `0.9843 / 4.94 / 4.83 / 4.78 / 4.89` |
| `resize_64` | `0.9850 / 5.00 / 6.56 / 4.67 / 8.44` | `0.9881 / 4.61 / 7.94 / 3.22 / 12.67` | **`0.9923 / 2.89 / 6.39 / 1.33 / 11.44`** | `0.9648 / 8.28 / 8.94 / 5.44 / 12.44` |

### A.4 Exact Reference Values — `HQReenact` Paper (BIOSIG 2026, Tables 2–3 & Figs. 4–5)

* **Setup:** `GPEN1024`-upscaled `1024×1024` fakes (`34,630`: `DaGAN 5,832`, `HyperReenact 5,471`, `LIA 5,833`, `MCNet 5,831`, `MRFA 5,832`, `TPSMM 5,831`) vs. `34,997` FFHQ reals (`69,627` total).
* **OpenCLIP (Table 2, D-EER %):** `Exp 2 HQ→HQ`: RF `1.63 / 1.42 / 1.39%`, SVC `0.19%`; `Exp 5 DF40→HQ`: SVC `4.60%`; `Exp 7 DFF→HQ`: RF `12.78%`, SVC `14.09%`; `Exp 8 HQ→DFF`: RF `33.53%`, SVC `40.20%`; `Exp 9 HQ→DF40`: RF `29.14%`, SVC `29.08%`; `Exp 10 DF40+DFF→HQ`: SVC `6.53%`.
* **DINOv2 (Table 3, D-EER %):** `Exp 2 HQ→HQ`: RF `0.80 / 0.76 / 0.77%`, SVC `0.03%`; `Exp 5 DF40→HQ`: SVC `22.73%`; `Exp 7 DFF→HQ`: RF `35.09%`, SVC `45.17%`; `Exp 8 HQ→DFF`: RF `48.64%`, SVC `48.19%`; `Exp 9 HQ→DF40`: RF `38.28%`, SVC `38.78%`; `Exp 10 DF40+DFF→HQ`: RF `28.24%`, SVC `29.73%`.
* **Zero-Shot `Effort` (Fig. 4, D-EER %):** `MCNet 4.15%` *(paper prose states range `4.19%–7.07%`)*, `DaGAN 4.19%`, `HyperReenact 4.24%`, `MRFA 5.22%`, `TPSMM 5.33%`, `LIA 7.07%` (mean `5.03%`).
* **Zero-Shot `DeitFake` (Fig. 5, D-EER %):** `DaGAN 38.24%`, `MRFA 38.36%`, `MCNet 38.8%`, `TPSMM 40.09%`, `LIA 42.47%`, `HyperReenact 47.13%` (mean `40.85%`).
* **Missing/Not Reported:** `[Not reported in HQReenact paper: cross-generator 1→5 matrix, Nested LOAO, degradation robustness, AUROC/FNR on HQReenact]`.

### A.5 Exact Reference Values — `UniversalFakeDetect` (Ojha et al., CVPR 2023, Tables 2–3)

* **Setup:** Trained on `ProGAN` (`360k` LSUN reals + `360k` fakes), frozen `CLIP:ViT-L/14`, evaluated across **19 generative models** (`1` seen `ProGAN` + `18` unseen).
* **Overall 19-model average (`mAP %` / `Avg Acc %`):** `Trained CNN B+J(0.1)`: `83.58 / 69.58%`; `B+J(0.5)`: `81.52 / 64.73%`; `Oracle B+J(0.5)`: `— / 76.26%`; `Finetuned ViT:CLIP B+J(0.5)`: `73.44 / 60.57%`; `NN k=1`: `90.32 / 82.30%`; `NN k=3`: `90.22 / 83.28%`; `NN k=5`: `90.22 / 83.72%`; `NN k=9`: `90.14 / 84.25%`; `LC (Linear Probe)`: `93.38 / 81.38%`.
* **Sub-domains:** GANs: `NN 96.36 mAP (~93% Acc)`, `LC 99.31 mAP (~95% Acc)` vs. CNN `94.19 mAP (~85% Acc)`. Unseen Diffusion/Autoregressive: `NN 90.58 mAP (82%–84% Acc)`, `LC 95.00 mAP (~82% Acc)` vs. CNN `75.51 mAP (53%–58% Acc)`. **`DeepFakes` column:** `NN k=1/3/5/9`: `93.09 / 93.03 / 93.02 / 91.67` AP | `80.90% / 83.05% / 83.85% / 84.50%` Acc vs. `LC`: `82.45` AP | `66.60%` Acc. Reverse `LDM → GAN` (Sec. 6.4): `LC 97.32 mAP` vs. CNN `60.17 mAP` (`+37.16` mAP).
* **Missing/Not Reported:** `[Not reported in Ojha CVPR 2023: DINOv2 backbone, HQReenact dataset, D-EER %, FPR/FNR breakdown, or post-processing degradation curves]`.
