# Spotting AI-Generated Faces: What Actually Went Right (and Wrong) in Part 1

**Project:** GAN Deepfake Classification on HQReenact (`deepfake_gen`)  
**Audience:** Executive, Product, & Technical Stakeholders (Plain-English Edition)  
**Scope:** Part 1 Diagnostic Phase (Auditing Data, Testing Vision Models, & Finding Hidden Shortcuts)  
**Date:** December 2026

---

## Executive Summary

> **The Big Picture — Why "100% Accuracy" Was Actually Good News to Question**  
> Our first wave of AI detectors scored a seemingly flawless **100% ranking accuracy** (a perfect `1.0000` separation score — meaning every fake ranked above every real photo) on our deepfake test set. Instead of celebrating, we ran a series of stress tests to see *how* the models were getting every answer right. The verdict: **the models were cheating.** Before we spend time or budget training larger models in Part 2, we need to remove four hidden shortcuts and data flaws we uncovered.

### Part 1 at a Glance

| Question We Asked | What We Found | Why It Matters |
| :--- | :--- | :--- |
| **Was the test fair?** | **No.** Original real photos are **~5× sharper** than most fakes. A simple non-AI sharpness check alone gets **`0.981`** accuracy score. | An AI doesn't need to study faces to pass — it just spots blurrier images. |
| **Does it catch brand-new AI tools?** | **Not reliably.** When we hid one AI tool during training, **13%–40%** of fakes from the sharpest unseen tool (`LIA`) slipped past the alarm. | High scores on *familiar* fakes hide big blind spots on *new* deepfake generators. |
| **Are all deepfakes clean images?** | **No.** **`7.4%` (`37/500`)** of `HyperReenact` samples — and **`12.0%` (`9/75`)** of its test set — are **broken gray-noise images with no face**. | All 9 of CLIP's missed `HyperReenact` fakes were broken noise, skewing our results. |
| **What happens when we blur real photos to match?** | The sharpness cheat dies (`0.988 → 0.575`), yet the AI still scores near 100% by putting **`71.5%–83%`** of its decision weight on **borders and backgrounds**. | Real-world photos won't share our dataset's background clues, so we must crop tightly to the face. |

### Four Things You Should Take Away

1. **Perfect scores on easy benchmarks can fool any team.** Both vision AI models (`CLIP` and `DINOv2`) reached **100% separation** (`1.0000` ranking score, `0.000%` error) right in their earliest processing stage — matching a basic sharpness formula. That's a classic red flag for *shortcut learning* (relying on an accidental quirk instead of real forgery cues).
2. **Real-world alarms break on unfamiliar deepfake tools.** Even when a model *ranks* fakes above real photos, a fixed alarm threshold tuned on yesterday's blurrier fakes misses **13.3%–14.7%** of `LIA` fakes at the final processing stage — and up to **40.0%** at a middle stage (Layer 8).
3. **One headline number hid two totally different bugs.** Our two hardest unseen tools (`HyperReenact` and `LIA`) both caused ~12%–15% missed fakes, but for opposite reasons: `HyperReenact` contained **broken static-noise outputs** (all `66/66` clean faces were caught!), while `LIA` simply creates **sharper, more realistic faces** with **0%** broken files.
4. **Part 2 has a clear, practical fix list.** We will clean and lock our data splits (zero leakage), crop tightly around the face (`1.3×` margin) with blur/compression training drills, test strictly on *unseen* generators and degraded photos, and use lightweight tuning that stops models from memorizing backgrounds.

---

<div class="page-break"></div>

## 1. Why "100% Accuracy" Often Means a Broken Detector

Deepfake detection is a high-stakes game of cat and mouse. In our project, we study **face reenactment** — AI tools that copy a *driving* person's head pose and facial expression onto a *target* person's face.

On paper, detecting these fakes looks easy. In the academic reference study behind our dataset (**HQReenact**), standard detectors got near-perfect results (`0.03%–1.9%` error) when tested on the same AI tools they trained on — yet **collapsed to `30%–48%` error** (barely better than flipping a coin) on brand-new datasets.

**Our Part 1 mission** was to act like forensic detectives *before* training any heavy neural network. We tested **6,000 balanced photos** — 3,000 real portraits (from the public FFHQ face library) and 3,000 fakes created by **6 AI tools** across two families: 5 tools that bend and shift a photo's pixels (*motion-warping*) and 1 tool that rebuilds the entire face from an AI blueprint (*StyleGAN2*, used by `HyperReenact`). All images are **256×256 PNGs taken *before* any extra upscaling (`GPEN1024`, a face-restoration enhancer)** so we could inspect the raw generator behavior cleanly.

> **Key Takeaway — A Hidden Structural Quirk in the Data**  
> Every fake filename pairs a *target identity & background* with a *driving face*. In the full 69,988-image HQReenact dataset, **0 of 34,991** target identities appear in the real photo folders, while **34,991 of 34,991** driving faces do. That means **no real photo shares a fake's background** — opening a massive back door for shortcuts. *(Full source counts and split stats are in the Technical Appendix.)*

---

## 2. How We Stress-Tested Two Leading Vision Models Without Expensive Training

Instead of spending weeks training massive custom AI models from scratch, we took a fast, smart diagnostic approach: **freeze two world-class pre-trained vision models** and simply ask what they already "notice" inside each image.

* **CLIP (`ViT-B/16`):** Trained on hundreds of millions of web images paired with captions. It excels at high-level *meaning* ("what is this picture?").
* **DINOv2 (`small`):** Trained purely on images without text. It excels at *geometry, structure, and local texture*.

We extracted internal snapshots ("features") from **5 depths** inside each model — from **Layer 4** (simple textures like sharpness) to **Layer 12** (complex facial meaning) — and trained simple, fast scoring rules on top. To make sure we weren't fooled, we ran **five escalating stress tests**:

1. **The "No-AI" Fairness Audit:** Can simple stats (file size, brightness, contrast, sharpness) already separate real from fake?
2. **The Unseen-Generator Test (*Leave-One-Attack-Out*):** Hide one AI tool completely during training and alarm calibration, then see if the model still catches fakes from that brand-new tool.
3. **The 2D Map Check (*UMAP*):** Plot all images on a flat map so we can visually see which generators clump together and which float away alone.
4. **The Blur-Matched Real Test:** Gently blur the real photos so they match the average softness of the fakes — wiping out sharpness as a cheat code.
5. **The Heatmap Check (*Patch-CAM*):** Paint red over image areas that push the AI toward "FAKE" and blue over areas pushing toward "REAL" to verify *where* the model is actually looking.

> **Plain-English Guide to Our Three Scorecards**  
> * **Ranking Score (*ROC-AUC*, 0.50 to 1.00):** Measures whether fakes generally receive higher suspicion scores than real photos. *The catch:* it ignores where you set the alarm line, so it can read **1.00** even while a fixed alarm misses lots of fakes.  
> * **Best-Case Error (*D-EER*, %):** The error rate if you got to peek at the test answers and pick the perfect alarm line afterward. Always overly optimistic.  
> * **Fixed-Alarm Missed Fakes (*FNR@val-thr*, %):** Uses a real-world alarm threshold locked strictly on validation photos *before* seeing a new generator. **This is the number that matters in production.**

---

## 3. Finding 1 — Image Sharpness Gives Away Almost Every Fake Before AI Even Looks at the Face

Before running a single vision model, we checked basic photo measurements across **2,400 images** (200 per source). While image dimensions (`256×256`) and PNG file size told us virtually nothing (`0.500` and `0.529` separation scores), **image sharpness alone (`lap_var`, a measure of crisp edges) separated real photos from fakes with a `0.981` score** — nearly perfect!

A simple 4-rule non-AI classifier (using brightness, contrast, sharpness, and fine-detail energy) hit **`0.989`** — and **`0.998`** when file info (*metadata*, like PNG file size and dimensions) was added. Why? Original real portraits are roughly **5× sharper** (`472.5–543.4`) than the five motion-warping deepfakes (`52.3–112.2`).

![Simple sharpness checks vs blur-matched reals](figures/fig02_phase0_shortcut_audit.png)

> **What we are looking at:** Panel A compares how easily non-AI stats separate original real photos from fakes (red bars) versus after we blur real photos to match the fakes (green bars). Panel B compares the sharpness spread of every real folder and fake generator on a compressed powers-of-10 scale (so numbers from 10 to 3,000 fit clearly on one chart).  
> **Why it matters:** A `0.981–0.988` score from sharpness alone proves our dataset has a massive built-in cheat code. Blurring real photos knocks sharpness down to **`0.575`** (near a coin flip) — yet the simple 4-rule model still keeps **`0.788`**, meaning subtle frequency differences remain.

To see *why* fine-detail energy was so revealing, we also compared each generator's **frequency spectrum** (a breakdown showing broad shapes on the left and tiny pixel textures, or *high frequencies*, on the right):

![2D FFT radial energy spectrum comparing reals and 6 generators](figures/fig03_fft_radial_spectrum.png)

> **What we are looking at:** The left chart plots average energy from coarse shapes (left) to fine pixel details (right). The right chart shows the *gap* between each fake tool and real photos (`0` = identical to real, measured on a powers-of-10 *log* scale where `−1.0` means 10× less energy).  
> **Why it matters:** Every single fake generator drops **`0.7` to `1.1` log units** below real photos at high frequencies — that's **5× to 10× less crisp fine detail** (with `MCNet` and `MRFA` losing more than 10×). Notice that **`LIA` (purple)** stays closest to zero, foreshadowing why it is the hardest warping fake to catch.

<div class="takeaway-spacer"></div>

> **Key Takeaway**  
> Never trust a deepfake detector trained on raw HQReenact images without first testing whether a one-line sharpness formula can do the same job.

---

## 4. Finding 2 — The AI Aces Familiar Generators, But Misses Up to 40% of Fakes from Unseen Tools

When we tested CLIP and DINOv2 on the same generators they trained on, **every single setup hit `1.0000` ranking score and `0.000%` error — starting at Layer 4**, the shallowest texture layer we checked. Rather than celebrating, we immediately ran the **Unseen-Generator Test**: hide one AI tool completely from both training *and* alarm calibration, then measure how many of its **75 fakes** slip past the fixed alarm (compared against **450 real photos**).

Here is where the cracks broke wide open:

* **Hidden alarm failures:** At the final layer (`Layer 12`), CLIP still showed a flawless `1.0000` ranking score on `LIA` and `HyperReenact` — yet **missed `13.3%–14.7%` of `LIA` fakes** and **`12.0%` of `HyperReenact` fakes**. Even worse, at **Layer 8**, missed `LIA` fakes spiked to **`40.0%` for CLIP** and **`29.3%` for DINOv2**!
* **Why overall error looks deceptively tiny:** Because each test compares only `75` unseen fakes against `450` real photos (a `1:6` ratio), missing `9` fakes looks like just **`1.71%` total error (`9/525`)** — while actually failing **`12.0%` of the time** when a fake shows up.
* **Opposite "sweet spots" inside the two models:** Relying on the final layer (`Layer 12`) is a mistake. **CLIP works best at Layer 6** (`0.0%` best-case error across all 6 attacks and `0.0%` missed `LIA` fakes), while **DINOv2 works best at Layer 10** (`0.0%` best-case error across all 6 attacks; `0.0%` missed `HyperReenact` fakes, though `LIA` still misses `17.3%` on whole-image / `4.0%` on *patch-average*, which averages small image tiles).
* **Simple rules beat complex curved boundaries:** A simple straight-line classifier (*logistic regression*) generalized reliably to new generators. A curvy boundary (*RBF-SVC*, which wraps tight bubbles around training examples) locked too tightly around familiar fakes and dropped to **`2.33%` error** on unseen `HyperReenact` (**`3.89%`** with blur-matched reals).

![Missed fakes on unseen generators and error across model depth](figures/fig04_loao_threshold_shift_and_layers.png)

> **What we are looking at:** Panel A shows the percentage of unseen fakes that slipped past each model's fixed alarm threshold at the final layer. Panels B1 and B2 trace how error changes as we move deeper inside the model, from local textures (`L4`) to facial meaning (`L12`).  
> **Why it matters:** This chart proves that **ranking score alone hides serious real-world misses**, that **different vision models peak at different depths** (CLIP at Layer 6, DINOv2 at Layer 10), and that **combining both backbones** in Part 2 will cover each other's blind spots.

A flat 2D map (*UMAP*, which compresses high-dimensional AI features so humans can visualize clusters) explains *why* new generators surprise our alarm:

![2D UMAP map of CLIP and DINOv2 features at Layer 6 vs Layer 12](figures/fig05_umap_geometry_L6_vs_L12.png)

> **What we are looking at:** Each dot is one photo (2,496 balanced samples). Nearby dots look similar to the AI. Top row is CLIP; bottom row is DINOv2; left is mid-depth Layer 6; right is final Layer 12.  
> **Why it matters:** At **Layer 6**, real photos (dark slate) sit miles away from fakes — an extreme cluster-separation score (**`0.781` for CLIP and `0.921` for DINOv2** on a `−1` to `+1` grouping scale called *silhouette*) showing a low-level shortcut. Worse, **`HyperReenact` (orange)** and **`LIA` (purple)** break off into **lonely islands**. When either tool is hidden during training, an alarm tuned on the remaining clump naturally falls in the wrong place. By **Layer 12**, the AI reorganizes photos by pose and lighting, dropping cluster separation dramatically (`0.361` CLIP, `0.288` DINOv2).

*(Note: Training, validation, and test photos are evenly mixed inside every cluster, confirming no weird split bias caused these islands.)*

---

## 5. Finding 3 — Two Completely Different Culprits Behind Our Worst Misses

At first glance, `HyperReenact` (`12.0%` missed) and `LIA` (`13.3%–14.7%` missed) looked like similar failures. When we opened the actual image files, we discovered they were **nothing alike**:

| Unseen Generator | Missed Fakes (CLIP L12) | Broken Noise Files? | True Root Cause |
| :--- | :---: | :---: | :--- |
| **`HyperReenact`** | **`12.00%` (`9 / 75`)** | **YES — `7.4%` (`37/500`) of subset; `12.0%` (`9/75`) of test** | **Data Corruption:** Failed StyleGAN2 renders look like pure horizontal gray static with *no face*. Every clean face (**`66/66`**) was caught cleanly! |
| **`LIA`** | **`13.33%–14.67%`** *(up to **`40.0%`** at L8)* | **NO — `0 / 500` (`0%`)** | **Genuine Quality Shift:** `LIA` produces the sharpest, highest-contrast warping fakes, so its suspicion scores sit closer to real photos and fall under the alarm line. |

> **Key Takeaway — Always Open Your Error Cases**  
> Without inspecting the raw files, we would have blamed the AI for failing on `HyperReenact` — when in reality **100% (`9/9`) of its misses were broken static-noise images** (raw suspicion scores `−0.24` to `+0.87`, falling below the alarm cutoff of `1.509` where higher = more likely fake), while **100% (`66/66`) of clean faces were caught** (`+3.00` to `+8.83`). And on the clean faces alone, `HyperReenact` isn't even unusually sharp — its average sharpness (`77.6`) matches the warping tools!

---

## 6. Finding 4 — Even After Removing Blur, the AI Still Cheats by Staring at the Background

To test whether sharpness was the *only* shortcut, we created **3,000 blur-matched real photos** — gently softened and contrast-adjusted to mimic our training fakes. Our basic sharpness check collapsed instantly (`0.988 → 0.575`).

Yet when we tested our vision models on these blurred real photos, **a surprise popped out:** almost every setup *kept* scoring near 100% (`≤ 0.44%` error)! Only one specific view — **CLIP's patch-average view** (which averages small tiles across the image instead of relying on one global summary) — showed noticeable damage, jumping from **`1.56% → 9.33%` false alarms on real photos** at Layer 12.

![Blur-matched real photo stress test comparing CLIP patch-average vs whole-image views](figures/fig06_matched_reals_shortcut_test.png)

> **What we are looking at:** Four test setups comparing original photos ("Raw") against blur-matched reals ("Blurred"). Panel A shows false alarms (bars) and best-case error (dots) for CLIP's patch-average view. Panel B compares that against whole-image views and DINOv2.  
> **Why it matters:** Blur matching *did* hurt CLIP's patch-average view (**`1.6% → 4.2%` best-case error**, **`1.6% → 9.3%` false alarms**), proving it partly cheated using sharpness. The puzzle of why whole-image views barely moved sent us straight to **heatmap analysis** — where we uncovered the deeper culprit.

Our heatmap test paints **red** where the AI sees "FAKE" and **blue** where it sees "REAL," then measures what share of that decision energy falls **outside the central face box (`58% × 58%`)**. Because that outer border naturally covers **`66.4%`** of the image area, a fair model watching the whole photo evenly would score around `66%` (and a model focused on the face would score *much lower*).

![Spatial heatmap proof showing 71-83% border and background energy](figures/fig07_spatial_patchcam_shortcut.png)

> **What we are looking at:** Panel A plots how much of each model's Layer 12 decision energy falls in the outer border/background compared against the red dashed `66.4%` area baseline. Panel B averages heatmaps across 12 real photos and 12 deepfakes so random noise cancels out.  
> **Why it matters:** **CLIP puts `74.4%–81.2%` of its fake-detection energy on the borders and background** across all four classic warping tools — hitting **`83%`** on the 12-fake average! **DINOv2 flips symmetrically**, putting **`74.7%–77.5%`** of its real-photo energy on borders and corners (**`83%`** on average). Because warping tools distort the entire frame — *including the background* — and zero real photos share a fake's background, both models cheat spatially even after we kill global blur.

<div class="takeaway-spacer"></div>

> **Key Takeaway — Blur Fixing Isn't Enough Without Face Cropping**  
> Removing sharpness only solved half the shortcut problem. In Part 2, **tightly cropping faces** and **pairing real/fake training backgrounds** are essential so the AI is forced to inspect eyes, mouths, and skin — not the wall behind someone's head.

---

## 7. See It Yourself — Annotated Visual Gallery

Pictures make every diagnostic finding unmistakable. Here are three visual proofs straight from our test set.

![Grid of 10 representative real photos, blur-matched controls, and 6 deepfake generators](figures/fig01_dataset_sample_grid.png)

> **What we are looking at:** Top row shows a typical real portrait, its blur-matched twin, a naturally soft real photo that fooled our non-AI check, a clean `HyperReenact` face, and a broken `HyperReenact` noise file. Bottom row shows one sample from each of the 5 motion-warping generators.  
> **Why it matters:** You can see the softness gap *with the naked eye* between the crisp real portrait (`lap=464.3`) and the bottom row of warping fakes (`42.8–87.5`). You can also instantly spot why `HyperReenact`'s top-right noise sample skewed our statistics — there is literally no face inside it.

![Same real portrait before and after blur matching, comparing non-AI vs ViT heatmaps](figures/fig08_matched_real_visual_proof.png)

> **What we are looking at:** The exact same real person (`60078.png`) before blurring (top row, `lap=464`) and after blurring to match fakes (bottom row, `lap=81`). Red pushes the score toward FAKE; blue pushes toward REAL.  
> **Why it matters:** The simple sharpness checker **flips completely from `0.02` (real) to `1.00` (fake)** the moment we soften the photo — proving it was only measuring blur. Meanwhile, CLIP Layer 12 (`0.00 → 0.01`) and DINOv2 Layer 12 (`0.01 → 0.05`) barely blink, showing they rely on *non-blur* clues like background textures and corners.

![Four side-by-side case studies comparing input photo, local sharpness, CLIP heatmap, and DINOv2 heatmap](figures/fig09_case_studies_gallery.png)

> **What we are looking at:** Four key test cases, each showing the **original photo**, a **local sharpness map**, **CLIP's Layer 12 heatmap**, and **DINOv2's Layer 12 heatmap** (red = FAKE, blue = REAL). Notice what each card proves:  
> * **Soft Real (top-left):** Naturally blurry real photo (`lap=175.5`). Our simple non-AI check gets **fooled (`0.835` fake)**, yet CLIP (`0.029`) and DINOv2 (`0.003`) both get it right — leaning heavily on the orange wall around her head (DINOv2 `74.7%` border energy).  
> * **Broken `HyperReenact` (top-right):** Pure horizontal gray noise (`lap=2887`, fine-detail ratio `hf=0.772`). Caught only when `HyperReenact` is in training — **missed 9 out of 9 times** when held out as an unseen tool!  
> * **Hard `LIA` Fake (bottom-left):** Sharpest warping fake (`lap=87.5`). Look at the **cool blue (real-looking) patches** creeping across the woman's face in CLIP's heatmap (fake probability `P=0.927`), visually illustrating why `LIA` slips past fixed alarms `13%–40%` of the time.  
> * **Soft `MCNet` Fake (bottom-right):** Even though the child's **left eye is visibly distorted**, CLIP paints the **dark background corners bright red (`81.2%` border energy!)** instead of focusing solely on her face.

---

## 8. Our Part 2 Action Plan — Four Practical Fixes Tied Directly to What Broke

Every step of Part 2 addresses a specific weakness we proved in Part 1 — zero guesswork, and designed to run efficiently on **Google Colab Pro**:

| Step | What We Will Build | Part 1 Problem It Solves | How We Will Measure Success |
| :---: | :--- | :--- | :--- |
| **1. Clean Data & Fair Splits** *(Priority: Immediate)* | Block any person from appearing in both train and test (checking *both* target and driving IDs). Flag the `7.4%` broken `HyperReenact` noise images so we track clean vs. all-data scores separately. | Eliminates the `1.4%` leftover identity overlap and separates true AI errors from broken input files. | **0** shared IDs across splits (unit-tested); unconfounded `HyperReenact` benchmarks. |
| **2. Face Cropping & Anti-Shortcut Drills** *(Priority: High)* | Crop tightly around every face (`1.3×` margin) to strip out backgrounds. During training, randomly apply blur, JPEG compression, resizing, and color shifts to *both* real and fake photos. | Neutralizes the `0.981` sharpness cheat and slashes the **`71.5%–83%` background bias**. | Border heatmap energy drops well below the `66.4%` baseline; simple stats drop near `0.50`. |
| **3. Tougher, Honest Scoreboard** *(Priority: High)* | Replace the too-easy same-tool check with: **1-vs-5 unseen generator tests** (`6×6` transfer grid), **two-stage unseen-generator validation** (one hidden tool to tune the alarm, another to test it), **cross-family tests** (pixel-warping vs. full-face `StyleGAN2`), and **blur/JPEG stress tests**. | Kills "false victory" `100%` scores and exposes hidden alarm shifts early. | Meaningful test scores reporting *both* ranking accuracy and **fixed-alarm missed fakes (%)**. |
| **4. Upgraded Models & Real Background Pairing** *(Priority: Core)* | Upgrade to larger CLIP and DINOv2 models using nearest-neighbor similarity matching (which resists alarm drift), then lightly tune only **`0.03%`** of internal normalization settings so real and fake faces stay evenly spaced. Pair training fakes with the **exact same real-photo backgrounds**, combine both models' votes, and verify on external deepfake benchmarks (`DF40` / `DFF`). | Eliminates overfitting, fixes unseen-generator alarm drift, and breaks the zero-shared-background flaw. | Strongly reduced missed fakes on `LIA` and unseen generator families; verified out-of-dataset transfer. |

---

<div class="page-break"></div>

## Technical Appendix — Complete Reference Tables & Specifications

*This appendix consolidates all exact dataset counts, model settings, calibration parameters, and per-metric results referenced in the plain-English narrative above. Every number is preserved verbatim from verified Part 1 artifacts (`archive/phase0_2_legacy/pyscriptphase1and2/`).*

### A.1 Corpus Composition & Legacy Split Structure (`audit_sources.csv`, `subset_manifest.csv`)

All images are `256×256` RGB PNGs (`data/datasetfake256/not_upscaled/` vs. `data/real_256/`, pre-`GPEN1024`).

| Source / Generator | Class | Family | Full Corpus | Diagnostic Subset | Train / Val / Test |
| :--- | :---: | :--- | :---: | :---: | :---: |
| `DaGAN` | Fake (`1`) | Warping / Depth-Aware | 5,832 | 500 | 350 / 75 / 75 |
| `LIA` | Fake (`1`) | Warping / Latent Animator | 5,833 | 500 | 350 / 75 / 75 |
| `MCNet` | Fake (`1`) | Warping / Memory Comp. | 5,831 | 500 | 350 / 75 / 75 |
| `MRFA` | Fake (`1`) | Warping / Motion Repr. | 5,832 | 500 | 350 / 75 / 75 |
| `TPSMM` | Fake (`1`) | Warping / Thin-Plate Spline | 5,831 | 500 | 350 / 75 / 75 |
| `HyperReenact` | Fake (`1`) | Latent StyleGAN2 Inversion | 5,832 | 500 | 350 / 75 / 75 |
| `real_dagan` | Real (`0`) | Bona fide FFHQ | 5,833 | 500 | 350 / 75 / 75 |
| `real_hyperreenact` | Real (`0`) | Bona fide FFHQ | 5,833 | 500 | 350 / 75 / 75 |
| `real_lia` | Real (`0`) | Bona fide FFHQ | 5,833 | 500 | 350 / 75 / 75 |
| `real_mcnet` | Real (`0`) | Bona fide FFHQ | 5,833 | 500 | 350 / 75 / 75 |
| `real_mrfa` | Real (`0`) | Bona fide FFHQ | 5,832 | 500 | 350 / 75 / 75 |
| `real_tpsmm` | Real (`0`) | Bona fide FFHQ | 5,833 | 500 | 350 / 75 / 75 |
| **Total** | **50/50** | **5 Warping + 1 StyleGAN2** | **69,988** (34,991 / 34,997) | **6,000** (3,000 / 3,000) | **4,200 / 900 / 900** |

* **Structural pairing (`MASTER_PROJECT_PLAN.md`):** Fake filenames follow `XXXXX_to_YYYYY.png` (`XXXXX` = target/background, `YYYYY` = driving face); `0 / 34,991` targets appear in `real_256`, while `34,991 / 34,991` driving faces appear in `real_256`.
* **Legacy split hygiene:** Deterministic MD5 hash (`SEED=42`) used `group_regex = None` (full filename), leaving `120 / 8,750` (`1.4%`) raw FFHQ ID overlap across splits.

### A.2 Phase 0 Low-Level Image Statistics & Trivial Audit (`audit_summary.csv`, `audit_features.csv`, `audit_trivial_auc.csv`)

| Source | Class | File Size (KB) | `mean` | `std` | `lap_var` (mean / med) | `hf_ratio` (mean / med) | Collapsed (`hf > 0.1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MCNet` | Fake | 105.6 | 104.2 | 45.0 | 52.3 / 45.6 | 0.0041 / 0.0036 | 0 / 200 |
| `MRFA` | Fake | 102.3 | 108.2 | 48.2 | 63.8 / 52.7 | 0.0046 / 0.0042 | 0 / 200 |
| `TPSMM` | Fake | 110.6 | 105.1 | 45.8 | 87.8 / 68.4 | 0.0055 / 0.0051 | 0 / 200 |
| `DaGAN` | Fake | 105.4 | 100.5 | 44.0 | 96.1 / 71.6 | 0.0066 / 0.0056 | 0 / 200 |
| `LIA` | Fake | 121.4 | 110.3 | 50.4 | 112.2 / 100.5 | 0.0058 / 0.0052 | 0 / 200 |
| `HyperReenact` | Fake | 87.8 | 105.8 | 42.1 | 206.5 / 70.0 | 0.0498 / 0.0027 | **12 / 200 (6.0%)** |
| `real_*` (6 dirs) | Real | 105.7–108.1 | 111.7–117.9 | 57.1–59.2 | 472.5–543.4 / 409.6–473.4 | 0.0121–0.0133 / 0.0106–0.0117 | 0 / 1,200 |

* **Clean `HyperReenact` stats (exact `00_audit.py` preprocessing):** `export_subset/` (`n=463` clean): `mean lap_var = 77.6`, `median = 75.8`, `mean hf_ratio = 0.0031`. Phase 0 audit (`n=188` clean): `mean lap_var = 73.1`, `median = 68.5`, `mean hf_ratio = 0.0030`.
* **`HyperReenact` collapsed splits (`export_subset/`, `lap_var > 1,000`):** `24/350` (`6.86%`) train, `4/75` (`5.33%`) val, **`9/75` (`12.00%`)** test — total `37/500` (`7.4%`). `LIA` has `0/500` (`0%`).
* **Trivial ROC-AUC (`audit_trivial_auc.csv`):** `native_w/h = 0.500`, `file_kb = 0.529`, `mean = 0.598`, `std = 0.789`, `hf_ratio = 0.924`, `lap_var = 0.981`, `RF (4 gray stats) = 0.989`, `RF (content + meta) = 0.998`.

### A.3 Frozen ViT Feature Extraction & Phase 2a–2c Results

* **Backbones:** `openai/clip-vit-base-patch16` (`D = 768`) & `facebook/dinov2-small` (`D = 384`), resized to `224×224` bicubic, layers `{4, 6, 8, 10, 12}` × `{CLS, patch_moy}`, stored in `float16` `.npy` (`0` NaNs, `0` zeros, `0` failed images across `6,000` raw + `3,000` matched reals).
* **Probes:** `StandardScaler` + `logreg` / `svc_linear` / `svc_rbf`, `C ∈ {0.01, 0.1, 1.0, 10.0}` selected on `val`.
* **Phase 2a Intra-Dataset Best (`phase2_baselines_summary.csv`):** All 6 backbone×classifier pairs select **Layer 4 `CLS`** with `AUC_test = 1.0000`, `EER_test = 0.000%`, `Err_thr_val`: `0.111%` (CLIP logreg), `0.000%` (CLIP svc_linear/rbf, DINOv2 svc_rbf), `0.111%` (DINOv2 logreg), `0.222%` (DINOv2 svc_linear). Slight intra-dataset drop only at `CLIP L12 patch_moy` (`EER = 1.111%–1.778%`, `Err_thr_val = 1.111%–1.889%`; `DINOv2-s ≤ 0.444%` EER).

**Phase 2b Leave-One-Attack-Out — L12 `CLS` (`75` unseen fakes vs. `450` reals = `525` total):**

| Backbone | Classifier | Excluded Attack | `AUC` | `EER_%` | `Err_thr_val_%` | `FNR_thr_val_%` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `clip` | `logreg` | `DaGAN` / `MCNet` / `TPSMM` | `1.0000` | `0.000%` | `0.000%` | `0.00%` |
| `clip` | `logreg` | `MRFA` | `1.0000` | `0.000%` | `0.190%` | `1.33%` |
| `clip` | `logreg` | `HyperReenact` | `1.0000` | `0.000%` | `1.714%` | `12.00%` |
| `clip` | `logreg` | `LIA` | `1.0000` | `0.000%` | `1.905%` | `13.33%` |
| `clip` | `svc_linear` | `LIA` / `HyperReenact` | `1.0000` / `1.0000` | `0.000%` / `0.000%` | `2.095%` / `1.714%` | `14.67%` / `12.00%` |
| `clip` | `svc_rbf` | `HyperReenact` / `LIA` | `1.0000` / `1.0000` | `0.000%` / `0.000%` | `1.333%` / `0.762%` | `9.33%` / `5.33%` |
| `dino-s` | `logreg` | `HyperReenact` / `LIA` | `1.0000` / `0.9999` | `0.000%` / `0.111%` | `0.190%` / `0.571%` | `0.00%` / `2.67%` |
| `dino-s` | `svc_linear` | `HyperReenact` | `0.9999` | `1.000%` | `1.714%` | `12.00%` |
| `dino-s` | `svc_rbf` | `HyperReenact` | `0.9961` | `2.333%` | `1.714%` | `12.00%` |

* **1-to-1 `HyperReenact` LOAO attribution (`CLIP L12 CLS`, `thr_val = 1.509`):** `66/66` clean faces predicted fake (scores `+3.00` to `+8.83`); `9/9` collapsed noise images predicted real/missed (`−0.24` to `+0.87`).
* **Layer-wise LOAO highlights (`logreg`):** `CLIP L4 CLS HyperReenact`: `EER=9.444%` (`AUC=0.9791`); `DINOv2 L4 CLS HyperReenact`: `EER=11.556%` (`AUC=0.9724`); `DINOv2 L4/L6/L8 patch_moy HyperReenact`: `EER=6.000%` (`AUC=0.880–0.912`). `LIA` peak FNR at **L8 `CLS`**: `40.00%` (CLIP), `29.33%` (DINOv2-s). `CLIP L6 CLS`: `0.000%` EER all 6, `0.00%` `LIA` FNR. `CLIP L12 patch_moy`: `LIA EER=4.000%`, `MRFA 2.778%`, `HyperReenact 2.667%`, `TPSMM 2.667%`. `DINOv2-s L10`: `0.000%` EER all 6; `0.00%` `HyperReenact` FNR; `LIA` `17.333%` (`CLS`) / `4.000%` (`patch_moy`); `TPSMM` `4.000%` (`patch_moy`).
* **UMAP geometry (`phase2_umap_*_CLS.csv`, `N=2,496`, `1,248/1,248`, splits `1,730 train / 387 val / 379 test`):** Label silhouette scores — **CLIP:** `0.781` (L6) → `0.361` (L12); **DINOv2-s:** `0.921` (L6) → `0.288` (L12). *(Note: corrects older French draft notes that quoted preliminary t-SNE silhouettes `0.506/0.562` and unextracted paired embeddings.)*

### A.4 Matched Reals (`calibration.json`, `phase2_paired_*.csv`) & Spatial Heatmaps (`index_heatmaps.csv`)

* **Calibration (strictly on `train` fakes):** `blur_sigma = 0.7`, `target_lap_var = 66.16`, `mean = 107.53 ± 25.02`, `std = 45.22 ± 11.21`.
* **Trivial check (`raw → matched` AUC):** `lap_var` `0.988 → 0.575` (`−0.413`), `hf_ratio` `0.952 → 0.711` (`−0.241`), `std` `0.784 → 0.644` (`−0.140`), `mean` `0.602 → 0.555` (`−0.047`), `RF 4-stats` `0.987 → 0.788` (`−0.199`).
* **`CLIP patch_moy` (`logreg`, `Raw → Matched`):** `L8` `EER 0.222% → 1.333%`, `FPR 0.000% → 3.556%`, `Err 0.333% → 2.111%`; `L10` `EER 0.111% → 1.000%`, `FPR 0.000% → 5.333%`, `Err 0.333% → 3.000%`; `L12` `EER 1.556% → 4.222%`, `FPR 1.556% → 9.333%`, `Err 1.111% → 5.000%`. On LOAO with matched reals, `DINOv2-s svc_rbf HyperReenact` rises `EER 2.333% → 3.889%`.

| Diagnostic Image | Source / Type | `P_trivial` | `CLIP P_L12` | `CLIP CAM_bord L4 / L12` | `DINO P_L12` | `DINO CAM_bord L4 / L12` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `60078.png` | Typical Real (`real_dagan`) | `0.020` | `0.001` | `61.8% / 55.9%` | `0.015` | `72.7% / 77.5%` |
| `46349.png` | Soft Real (`real_tpsmm`, `lap=175.5`) | `0.835` | `0.029` | `55.9% / 62.4%` | `0.003` | `67.4% / 74.7%` |
| `08100_to_01467.png` | `HyperReenact` *(collapsed)* | `0.995` | `0.982` | `68.5% / 64.9%` | `0.999` | `55.1% / 55.9%` |
| `51625_to_29577.png` | `LIA` *(hard)* | `0.995` | `0.927` | `68.9% / 71.5%` | `0.972` | `55.6% / 58.1%` |
| `38918_to_04145.png` | `DaGAN` | `1.000` | `1.000` | `67.7% / 80.4%` | `1.000` | `53.4% / 55.6%` |
| `61345_to_08395.png` | `MCNet` | `1.000` | `1.000` | `71.7% / 81.2%` | `1.000` | `53.7% / 61.0%` |
| `69301_to_34499.png` | `MRFA` | `0.965` | `1.000` | `71.7% / 80.4%` | `1.000` | `57.0% / 57.4%` |
| `21968_to_35701.png` | `TPSMM` | `1.000` | `1.000` | `68.3% / 74.4%` | `1.000` | `54.2% / 56.5%` |

* **12-image spatial averages (`00_synthese_globale_vrai_vs_faux.png`):** `CLIP L12 Fake Patch-CAM = 83%` border energy; `DINOv2-s L12 Real Patch-CAM = 83%`; `[CLS]` attention L8/L12 = `72%–75%` (CLIP), `69%–74%` (DINOv2-s). Uniform-map baseline outside central `58%×58%` box = `1 − 0.58² = 66.36%`.

### A.5 Part 2 Technical Stack & Workspace Gaps Log

* **Planned stack (`src/deepfake_gen/`, `MASTER_PROJECT_PLAN.md`):** Dual-ID connected-component splits on `XXXXX` & `YYYYY`; `1.3×` aligned face crop → `224×224` + GenD augmentations (blur, JPEG, affine, jitter); `6×6` `1→5` matrix, Nested LOAO (`4-1-1`), Cross-Family (`Warping ↔ HyperReenact`); **Ojha** frozen `CLIP ViT-L/14` & `DINOv2-L` with Cosine k-Nearest Neighbors (`k-NN`) vs. Linear Probe; **GenD** `LayerNorm (LN)`-only tuning (`~0.03%` params) + L2-normalized pre-projection CLS + Cross-Entropy (`CE`) + alignment/uniformity loss (`CE + 0.1·L_align + 0.5·L_uniform`) on Colab Pro (`bfloat16`); FFHQ paired train (`XXXXX.png`, train split only); `DF40`/`DFF` zero-shot validation (external ref. `30%–48%` D-EER).
* **Open workspace gaps:** (1) `DF40`/`DFF` absent locally (`enabled: False` in legacy config); (2) no saved per-image logits/ROC plots from Part 1 (Part 2 should save `predictions.parquet`); (3) legacy `subset_manifest.csv` uses Colab Drive paths and `archive/.../venv/` is Windows — cleanly superseded by `src/deepfake_gen/`.
