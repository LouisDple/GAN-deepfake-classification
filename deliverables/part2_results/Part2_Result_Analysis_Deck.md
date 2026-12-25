# Phase 2 Results: Large Vision Models Crush Unseen Fakes — Until Compression Flips the Winner

**12-Slide Plain-English Presentation Deck**  
**Goal:** Visual-first walkthrough of Phase 2 results, real-world compression twist, and side-by-side comparisons against both reference papers.

---

## Slide 1 — Clean Unseen Fakes Solved — Then Compression Flipped Everything

**Subtitle:** Phase 2 Result Analysis — Frozen `ViT-L/14` Baselines on HQReenact

- **`0.0%` Missed** — Unseen `LIA` & `HyperReenact` with `CLIP`
- **`54.1%` False Alarms** — `CLIP` Linear cracks under heavy JPEG
- **`5.0%` False Alarms** — `DINOv2` stays rock-solid on JPEG

### Speaker Notes
Welcome back! Today we're sharing the results of Phase 2 — where we fixed the leaky splits from Phase 1 and stepped up to larger frozen vision models inspired by the Ojha CVPR 2023 paper. The headline is a classic two-part story: on clean photos, `CLIP` basically crushed every unseen generator test we threw at it. Then we stressed both models with real-world JPEG compression and blur — and the winner flipped completely! *If asked:* "Which model wins overall?" Neither one alone — and that's why combining both in Phase 3 is so exciting.

---

## Slide 2 — Context & Goal: Can Frozen Giants Catch Brand-New Deepfakes?

**Takeaway:** Zero-leakage data + honest unseen-tool tests before any expensive training.

| What We Built | Phase 2 Setup |
| :--- | :--- |
| **Fair Dataset** | 12,000 balanced PNGs (`0` shared people across splits) |
| **Frozen Vision Models** | `CLIP ViT-L/14` & `DINOv2 ViT-L/14` (never fine-tuned) |
| **2 Simple Matchers** | Straight-line rule (*Linear*) vs. closest neighbors (*k-NN*) |
| **3 Tough Protocols** | `1→5` grid, Nested `4-1-1`, Warping ↔ `StyleGAN2` |

- Alarm thresholds locked on separate hidden generators
- Still raw `256×256` — cropping comes in Phase 3

### Speaker Notes
Here is the game plan we executed on Google Colab Pro (NVIDIA L4 GPU). We doubled our sample to 12,000 balanced photos and verified zero identity overlap across train, validation, and test — completely eliminating the 1.4% overlap from Part 1. We kept both giant vision encoders totally frozen and ran three strict unseen-generator tests where the alarm threshold is always tuned on a *different* hidden tool. Note one important honesty flag: Phase 2 still fed uncropped 256×256 images straight from disk (`no_tar`), saving face cropping and training drills for Phase 3.

---

## Slide 3 — What Changed: Moving to `ViT-L/14` Wiped Out Part 1 Blind Spots

![Comparison showing Phase 1 to Phase 2 upgrades and drop in unseen-generator missed fakes](figures/fig01_phase1_to_phase2_upgrade.png)

- `CLIP` missed `LIA` fakes drop **`40.0% → 0.0%`**
- `CLIP` missed `HyperReenact` drop **`12.0% → 0.0%`**
- Zero identity leakage across all 12,000 images

### Speaker Notes
Look at those tall red bars from Part 1 disappearing on the left! By moving up to larger frozen `ViT-L/14` encoders on our clean zero-leakage 12,000-image benchmark, `CLIP` dropped from 40% missed `LIA` fakes at Layer 8 — and 13.3% at the final layer — straight down to zero! Same for `HyperReenact`. Notice that one amber bar for `DINOv2` at 6.7%: remember the broken gray-noise files we discovered in Part 1? We're about to see they explain that exact bar 100%! *If asked:* "How fast did this run?" Just a few minutes on an L4 GPU, caching tiny 24 MB feature files.

---

## Slide 4 — One Tool Can Catch All Five Unseen Generators on Clean Photos

![Side-by-side 6x6 single-generator transfer heatmaps showing missed fakes for CLIP and DINOv2](figures/fig02_6x6_transfer_heatmaps_upgraded.png)

- Train on **1 tool**, catch all **5 unseen tools**
- **`CLIP`**: **`99.50%` accuracy**, only **`0.33%`** missed fakes
- **`DINOv2`**: **`98.22%` accuracy**, **`6.7%`** `HyperReenact` stripe

### Speaker Notes
This is the `6×6` transfer grid borrowed directly from the Ojha CVPR 2023 paper. Every row trains on just *one* generator; every off-diagonal column tests on a completely *unseen* generator. Dark red means more missed fakes. On the left, `CLIP` is practically solid cream — 99.50% average accuracy even from a single training tool! On the right, look at that neat vertical 6.7% stripe down `HyperReenact` for `DINOv2`. We checked the files directly: **10 out of 150 (6.67%)** `HyperReenact` test images are broken static noise — almost the exact same **6.19%** (361 files) the original `HQReenact` paper dropped before upscaling!

---

## Slide 5 — Even Jumping Between Different AI Families Hits 99.8%–100%

![Cross-family transfer accuracy and nested LOAO missed-fake breakdown across all 6 generators](figures/fig03_cross_family_and_nested_loao.png)

- Warping → `StyleGAN2`: **`CLIP` hits `100.0%` accuracy**
- `StyleGAN2` → Warping: **`CLIP` hits `99.75%` accuracy**
- `DINOv2` `k-NN` slips to **`90.5%`** on reverse jump

### Speaker Notes
Here we push cross-generator difficulty to the max on clean photos. Panel A trains on all five pixel-warping tools and tests on full-face `StyleGAN2` (`HyperReenact`) — then flips it and trains *only* on `HyperReenact` (holding `LIA` for alarm calibration) to test on the other four warping tools! `CLIP` Linear barely breaks a sweat: 100% one way, 99.75% the reverse way. And Panel B shows every individual held-out tool in our Nested 4-1-1 test: `CLIP` stays virtually flat at zero, while `DINOv2` catches every single clean face except those 10 broken `HyperReenact` noise files. *If asked:* "Looks solved — why keep going?" Great question — watch what happens on Slide 6!

---

## Slide 6 — The Plot Twist: Heavy Compression & Blur Flip the Winner 10×

![Three-panel degradation robustness curves comparing AUROC, total error, and false alarms across 7 degradations](figures/fig04_degradation_plot_twist.png)

- At **`JPEG q40`**, `CLIP` Linear flags **`54.1%` real photos**
- **`DINOv2` Linear** flags just **`5.0%`** (**10.8× safer!**)
- `CLIP` **`k-NN (k=9)`** cuts false alarms **`54.1% → 20.9%`**

### Speaker Notes
This is the single biggest discovery of Phase 2. Real photos shared online get compressed and softened — so we froze our clean alarm thresholds and tested JPEG, blur, and resizing. Look at Panel A on the left: `CLIP`'s ranking score barely dips (`0.988`). You'd think everything is fine! Now look at Panel C on the right: **`CLIP` Linear shoots straight up to 54.1% false alarms on real photos at `JPEG q40`** — and 28.3% on blur! Meanwhile, the emerald `DINOv2` line hugs the bottom at **5.0% false alarms**! *If asked:* "Why did CLIP freak out?" Probably because compressing a sharp real photo makes it look softer — mimicking the blur gap from raw training images.

---

## Slide 7 — Benchmark A: vs. the Original `HQReenact` Paper (BIOSIG 2026)

![Per-generator D-EER comparison against HQReenact paper zero-shot detectors and generalization difficulty ladder](figures/fig05_benchmark_vs_hqreenact_paper.png)

- Paper zero-shot `Effort`: **`4.15%–7.07%`** EER (`DeitFake`: **`38%–47%`**)
- Our unseen-tool LOAO: **`0.28%–0.39%`** EER (inside HQ)
- External `DF40/DFF` still ahead: paper fell to **`29%–48%`**

### Speaker Notes
Now let's compare honestly against the original `HQReenact` dataset paper. On Panel A, our unseen-generator error rates sit way below the paper's two pre-trained detectors (`Effort` around 4–7% and `DeitFake` around 38–47%) — *with one super fair caveat*: those detectors were run zero-shot with no HQReenact training, and the paper upscaled fakes to 1024px with `GPEN1024`, whereas we used raw 256px images. Panel B shows the real difficulty ladder: the paper's brutal **`29%–48%` collapse** happened jumping *outside* HQReenact to `DF40` and `DFF` — which we haven't downloaded locally yet. Notice one neat confirmation: `LIA` was the hardest tool for `Effort` (7.07%), matching our own Part 1 diagnostics!

---

## Slide 8 — Benchmark B: Validating `UniversalFakeDetect` (Ojha CVPR 2023)

![Comparison of Phase 2 against Ojha CVPR 2023 showing mAP, accuracy, and the k-NN domain-shift parallel](figures/fig06_benchmark_vs_ojha_cvpr2023.png)

- Ojha 19-model avg: **`93.4%` ranking (Linear)**, **`84.3%` Acc (`k-NN`)**
- On shifted domains, **`k-NN` beats Linear** by **`+16–18 pp`**
- Our **`DINOv2`** beats CLIP on `JPEG q40` (**`93.9%` Acc**)

### Speaker Notes
Next, we benchmark against Ojha et al. (CVPR 2023) — the paper our Phase 2 method comes from. On Panel A, our clean `1→5` scores (`99.5%`) look much higher than Ojha's (`81–84%`), *not* because we broke math, but because Ojha evaluated across **19 diverse models** (1 seen + 18 unseen across rooms, animals, diffusion, DALL-E, `DeepFakes`) while all six HQReenact tools share the exact same portrait library! *(Note: `mAP` = average ranking precision, `LC` = linear classifier.)* Now look at **Panel B** — that's the magic moment. The second we introduce a real domain shift (`JPEG q40`), our `CLIP` behaves *exactly* like Ojha's `DeepFakes` column: Linear collapses, and `Cosine k-NN` rescues it by `+15.6` percentage points — nearly identical to Ojha's `+17.9`! And adding `DINOv2` pushes us even further, to **93.9% accuracy**.

---

## Slide 9 — Why Benchmark Differences Matter (Fair Apples-to-Apples Check)

**Takeaway:** Context explains every gap — no cherry-picking, no hidden caveats.

| Difference | Why It Changes Scores |
| :--- | :--- |
| **Raw `256px` vs. `GPEN1024`** | Upscaling adds a separate restoration fingerprint |
| **6 Portrait Tools vs. 19 Domains** | Same FFHQ faces make clean `1→5` easier than Ojha |
| **No `DF40/DFF` Yet Locally** | Paper's `29%–48%` external cliff remains untested |
| **No `DINOv2`/Degradations in Papers** | Phase 2 fills gaps neither paper reported |

- Every missing paper metric is flagged transparently
- Clean scores celebrate progress; stress tests keep us honest

### Speaker Notes
This slide is our scientific honesty check. Whenever you show a slide full of 99% numbers next to papers reporting 84% or 30%, smart reviewers rightly ask: *"Wait — is that apples-to-apples?"* Walk calmly down those four rows. First, we skipped `GPEN1024` upscaling so we don't cheat on restoration traces. Second, Ojha's 19-model spread is vastly harder than 6 portrait tools. Third, `DF40` and `DFF` aren't in our workspace yet — so we explicitly flag them as missing instead of pretending they're solved. Fourth, neither paper tested `DINOv2` under heavy JPEG/blur degradations, making that finding a genuine new contribution of our Phase 2!

---

## Slide 10 — What Still Needs Work: Four Honest Phase 2 Limitations

- **Uncropped Borders:** Background cues (`71.5%–81.2%` per image) still visible
- **Zero Compression Drills:** Models never trained on JPEG or blur
- **10 Broken Files:** `6.7%` `HyperReenact` test noise skews `DINOv2`
- **No External Test Yet:** `DF40` & `DFF` absent from workspace

### Speaker Notes
Let's be totally transparent about the four loose ends still sitting on the table after Phase 2. First, our fast `no_tar` run bypassed face cropping, so models can still peek at distorted backgrounds. Second, our frozen encoders never saw JPEG or blur during training, which is why `CLIP` panicked under `q=40`. Third, those 10 broken `HyperReenact` noise images are still inside our `dev` test split — inflating `DINOv2`'s missed-fake number to 6.7%. Fourth, until we download `DF40` and `DFF`, our hardest external generalization test is still ahead. Notice how *every single one* of these four limits maps straight into a clean fix in Phase 3!

---

## Slide 11 — Phase 3 Roadmap: Combining Clean Power & Real-World Armor

![Three-stage roadmap from Phase 1 diagnostics through Phase 2 baselines to Phase 3 GenD robustness](figures/fig07_step3_roadmap_bridge.png)

- **Crop + Drills:** `1.3×` face crop, random blur & JPEG
- **Light Tuning (*GenD*):** Tune only **`0.03%`** of `ViT-L/14`
- **Fuse Both Giants:** `CLIP` (clean) + `DINOv2` (degraded)

### Speaker Notes
Here is how all three phases lock together. Phase 1 caught our shortcuts; Phase 2 proved both frozen giants work amazingly well in *different* regimes. Now Phase 3 puts the pieces together on Colab Pro (`bfloat16`): crop tightly around faces with a `1.3×` margin so backgrounds vanish, add blur and JPEG training drills, lightly tune just `0.03%` of internal normalization parameters using the GenD recipe (`<1 MB` checkpoints!), and combine `CLIP` and `DINOv2` probabilities so we get 99.5%+ clean accuracy *and* rock-solid compression resistance. Plus, we'll flag broken `HyperReenact` files and finally test zero-shot on `DF40` and `DFF`!

---

## Slide 12 — Bottom Line: Phase 2 Proved What Works & Unblocked Phase 3

**Takeaway:** We now have verified, zero-leakage baselines and a crystal-clear path forward.

- **Clean Champion:** `CLIP ViT-L/14` Linear (`99.5%–100%` unseen)
- **Stress Champion:** `DINOv2 ViT-L/14` Linear (`93.9%` on `JPEG q40`)
- **Validated Literature:** Reproduces Ojha's exact `k-NN` stability win
- **Next Milestone:** `GenD` + Face Crop + `CLIP+DINOv2` + `DF40/DFF`

### Speaker Notes
To close on one crystal-clear takeaway: Phase 2 did everything a great baseline phase should do. We have verified, zero-leakage numbers on a 12,000-image benchmark, we discovered two complementary winners (`CLIP` for clean unseen generators, `DINOv2` for real-world compression and blur), we directly reproduced the core insight from Ojha CVPR 2023, and we know the exact four upgrades needed for Phase 3. Thank you — happy to take any questions or dive into the full appendix tables!
