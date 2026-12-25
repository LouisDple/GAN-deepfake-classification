# Spotting AI-Generated Faces: Part 1 Diagnostic Findings

**9-Slide Plain-English Presentation Deck**  
**Goal:** Visual-first, jargon-free story of what broke, why it happened, and how we fix it in Part 2.

---

## Slide 1 — Why "100% Accuracy" Is Actually a Warning Sign

**Subtitle:** Part 1 Diagnostic Review — Spotting AI-Generated Face Reenactments

- **98% Blur Shortcut** — A simple sharpness formula beats real AI
- **Up to 40% Missed** — Brand-new fake tools slip past the alarm
- **83% Border Focus** — AI stares at backgrounds, not faces

### Speaker Notes
Welcome everyone! Today I want to share a surprising story from Part 1 of our deepfake detection project. Early on, our test models scored what looked like a flawless 100% — and honestly, that made us suspicious. So instead of celebrating, we played detective and stress-tested them. These nine slides show you how the models cheated, what broke when we tested brand-new deepfake tools, and the four practical fixes we're rolling out in Part 2. *If asked:* "Is this a failed project?" Not at all — catching these shortcuts early saved us weeks of wasted GPU training!

---

## Slide 2 — What We Tested: 6,000 Real & Deepfake Faces

![Dataset sample grid showing reals, blur-matched controls, and 6 AI generators](figures/fig01_dataset_sample_grid.png)

- 6,000 balanced portraits from 6 deepfake AI tools
- Reals look visibly crisper than motion-warping fakes
- Top-right `HyperReenact` tile is pure broken noise

### Speaker Notes
Here is a quick peek at our test dataset — 3,000 real portraits (from the public FFHQ face library) and 3,000 fakes from six different AI generators, split evenly. Notice two things right away. First, compare the top-left real photo to the bottom row of fakes: even with the naked eye, the fakes look softer. Second, look at that red-bordered tile in the top right — that's supposed to be a `HyperReenact` fake, and it's just broken gray static! Hold onto that visual; it comes back in a huge way on Slide 5. *If asked:* "How big is the full dataset?" About 70,000 images (69,988 total); we audited a balanced 6,000-image sample first to move fast.

---

## Slide 3 — Our Models Scored 100% — Because the Data Was Too Easy

**Takeaway:** Flawless scores vanished the moment we ran realistic stress tests.

| Simple Check | What Happened | Plain-English Meaning |
| :--- | :---: | :--- |
| **Non-AI Sharpness Formula** | **98.1%** score | No AI needed to spot raw fakes |
| **AI on Familiar Generators** | **100%** (`0%` error) | Red flag — solved by a shortcut |
| **AI on Unseen `LIA` Tool** | **13%–40% missed** | Fixed alarm breaks on new tools |
| **AI Heatmap Focus** | **71.5%–83% border** | Staring at walls, not faces |

- Ranking scores hide missed fakes in real life
- Always check fixed alarms, not best-case guesses
- Never trust a flawless early test score

### Speaker Notes
This table tells the whole story in ten seconds. If we had stopped at row two — "our AI got 100%!" — we would have built a completely fragile detector. Once we ran real-world stress tests, we saw that a basic sharpness formula does almost the same job, a brand-new fake tool slips right past our alarm up to 40% of the time, and the AI spends most of its attention on the background. *If asked:* "How can ranking score be 100% while 40% of fakes are missed?" Picture grading on a curve versus a fixed pass/fail cutoff — every fake might still sit slightly above every real photo, yet fall below the cutoff set from older, blurrier fakes.

---

## Slide 4 — A Simple Sharpness Check Spots 98% of Raw Fakes

![Simple sharpness checks vs blur-matched reals and sharpness distributions](figures/fig02_phase0_shortcut_audit.png)

- Real photos average **5× sharper** than most fakes
- Blurring real photos kills the sharpness cheat (`0.988 → 0.575`)
- `HyperReenact` hides **6%** broken static-noise files

### Speaker Notes
Look at Panel A on the left first. That long red bar for sharpness hits almost 1.00 — meaning a one-line formula measuring crisp edges separates real from fake without any deep learning at all. Now look at the green bar right below it: when we gently blur the real photos to match the fakes, that sharpness cheat collapses to 0.575, basically a coin flip! On the right in Panel B, you can see that clean separation visually — real photos cluster way up around 500, fakes sit near 50–110, and that arrow points to `HyperReenact`'s weird tail of broken static noise above 1,000. *If asked:* "Are fine frequencies different too?" Yes — fakes carry 5× to 10× less fine pixel detail than real photos, which is why our simple 4-rule check still holds 0.788 after blurring.

---

## Slide 5 — On Brand-New Generators, Up to 40% of Fakes Slip Through

![Missed fakes on unseen generators and error across model depth](figures/fig04_loao_threshold_shift_and_layers.png)

- `HyperReenact` misses: **9/9** broken noise images (not faces!)
- `LIA` misses: **0%** broken — genuinely sharper fakes
- Opposite sweet spots: **CLIP Layer 6** vs. **DINOv2 Layer 10**

### Speaker Notes
This is our most important diagnostic slide. We hid one generator completely during training, locked our alarm threshold, and tested it cold. Look at those two tall clusters on the right of Panel A — `HyperReenact` and `LIA` both show around 12%–15% missed fakes, *but for completely different reasons*. On `HyperReenact`, our AI caught **66 out of 66 real faces** — every single miss was one of those broken gray-noise files we saw earlier! On `LIA`, there are zero broken files; it simply makes sharper, more convincing fakes that fool our alarm — peaking at **40% missed** in CLIP Layer 8! And on the right, notice that "final layer" isn't always best: CLIP peaks at Layer 6, while DINOv2 peaks at Layer 10. *If asked:* "Does DINOv2 Layer 10 also hit 0% missed on LIA?" No — 0% on `HyperReenact`, while `LIA` still misses 17.3% on the single whole-image summary or 4.0% when averaging small image tiles (*patch-average*).

---

## Slide 6 — Each AI Tool Forms Its Own Island on the Map

![2D UMAP map of CLIP and DINOv2 features at Layer 6 vs Layer 12](figures/fig05_umap_geometry_L6_vs_L12.png)

- At Layer 6, reals float miles away (shortcut gap!)
- `HyperReenact` and `LIA` form lonely, separate islands
- Deeper layers mix by pose and lighting instead

### Speaker Notes
This chart draws each photo as a single dot — dots close together look similar to the AI. Start on the top-left panel (CLIP Layer 6). Notice how cleanly all the dark real photos float off by themselves, completely separated from the fakes? That giant empty space is the visual fingerprint of a low-level shortcut. Better yet, notice those two isolated islands — purple `LIA` in the middle and orange `HyperReenact` far right. When you hide one of those islands during training, the alarm you drew around the main blob simply misses it! And look at that tiny red-arrowed dot in the corner — that's the broken noise file! *If asked:* "Are train and test mixed evenly?" Yes, completely interleaved across every cluster — no accidental split skew here.

---

## Slide 7 — Even Without Blur, the AI Stares at the Background

![Spatial heatmap proof showing 71-83% border and background energy](figures/fig07_spatial_patchcam_shortcut.png)

- Outer border naturally covers **66.4%** of each photo
- **CLIP** puts **74%–83%** of fake clues on borders
- **DINOv2** puts **75%–83%** of real clues on corners

### Speaker Notes
Here's the twist that surprised us most. After blurring real photos fixed the sharpness cheat, most whole-image AI scores *still* stayed near 100%! So we painted heatmaps to ask: *where on earth are you looking?* The red dashed line at 66.4% marks what a neutral model would score if it looked everywhere equally. Look at Panel A: CLIP pushes way past that line on every warping fake — up to 81.2% on `MCNet`, and 83% on the 12-fake average in Panel B! DINOv2 flips the mirror and puts 83% of its real-photo clues right on the edges and corners. Why? Because these face-swapping tools distort the whole picture including the wall behind the person, and no real photo shares a fake's background! *If asked:* "Did blurring affect any view?" Yes — CLIP's tile-averaged view (*patch-average*) jumped from 1.6% to 9.3% false alarms on blurred reals.

---

## Slide 8 — See It Yourself: Broken Noise, Hard Fakes & Background Clues

![Four side-by-side case studies comparing input photo, local sharpness, CLIP heatmap, and DINOv2 heatmap](figures/fig09_case_studies_gallery.png)

- **Soft Real:** Fools non-AI check; AI gets it right
- **HyperReenact:** Broken static noise — zero face inside
- **LIA:** Blue real-looking patches creep onto the face
- **MCNet:** Red fake glow lights up the dark wall

### Speaker Notes
Before wrapping up, just take five seconds per corner — this slide says it all without any math. Top-left is a naturally soft real photo: our simple sharpness rule wrongly yells "FAKE," while both AI models stay calm and get it right. Top-right is that infamous `HyperReenact` noise file with no face at all. Bottom-left is `LIA`, our hardest real-looking fake — notice the cool blue patches spreading over her face in CLIP's heatmap, pushing the AI toward "real." And bottom-right is `MCNet`: even though her left eye is visibly distorted, CLIP lights up the dark background wall bright red! That is exactly why face cropping matters so much. *If asked:* "What about the same real person before and after blurring?" We have that side-by-side proof in the full report (`fig08`) — the non-AI check flips from 0.02 to 1.00, while CLIP barely moves (0.00 to 0.01).

---

## Slide 9 — Four Practical Fixes for Part 2

**Takeaway:** Every upgrade directly fixes a shortcut or bug we proved in Part 1.

| Step | Action | What It Fixes |
| :---: | :--- | :--- |
| **1. Clean Data** | Zero shared IDs + flag broken noise files | `1.4%` overlap & `12%` corrupted test misses |
| **2. Crop Faces** | Tight `1.3×` face crop + blur/JPEG drills | `0.981` blur cheat & `71.5%–83%` border bias |
| **3. Tougher Tests** | Unseen `1→5` matrix & fixed-alarm metrics | Misleading `100%` scores & alarm drift |
| **4. Smarter Models** | Larger CLIP/DINOv2, light tuning & paired backgrounds | Island overfitting & zero shared backgrounds |

### Speaker Notes
Here is our clear, focused game plan for Part 2 — and every single row maps directly back to something we proved today. First, clean the data: zero person overlap between train and test, and flag those broken `HyperReenact` noise images so we track honest scores. Second, crop tightly around the face and train with random blur and JPEG compression so the AI cannot cheat using sharpness or walls. Third, ditch easy same-generator scores in favor of tough unseen-generator tests using fixed alarms. Fourth, scale up to larger CLIP and DINOv2 vision models with ultra-lightweight tuning (only 0.03% of parameters!) and true paired real/fake backgrounds. *If asked:* "What's still missing?" External datasets (`DF40` and `DFF`) aren't downloaded locally yet, so we'll build and prove everything inside HQReenact first, then test externally.
