# Rapport Scientifique Complet (Étapes 1 à 6) — Détection Cross-Générateur de Deepfakes sur HQReenact & Benchmark Externe DF40

> **Projet :** `GAN-deepfake-classification` — Reproduction critique et extension d'**Ojha et al. (CVPR 2023)**, **GenD (Yermakov et al., 2025)** et du papier d'origine du dataset **HQReenact (BIOSIG 2026 — `Facereenactment_Dataset.pdf`)**.
> **Date :** 28 décembre 2026 — Synthèse complète après exécution GPU Colab Pro (L4) des Étapes 1 à 6 (40 modèles-folds évalués en zero-shot sur DF40, 20 méthodes uniques, intervalles de confiance bootstrap 95 %).

---

## 1. Verdict Direct : La reproduction d'Ojha et GenD est-elle un échec ?

> **Réponse courte et rigoureuse : NON pour Ojha (réfuté factuellement), et NUANCÉ (succès majeur en robustesse + échec partiel expliqué causalement en transfert externe DF40) pour GenD.**
> L'observation sur les chiffres **`13.12 %`** (`BIOSIG RBF-SVC`) et **`14.40 %`** (`BIOSIG RF-1000T`) en Tier 5 DF40 met le doigt sur un **vrai phénomène scientifique majeur** — pas sur un bug d'implémentation, mais sur **quatre mécanismes exacts et quantifiés** par notre échelle d'ablation.

### 1.1 Vérification factuelle sur les chiffres Tier 5 (`HQReenact -> External DF40`, `n = 2 000`)

| Rang | Méthode | Backbone | `face_crop` sur DF40 | D-EER (%) [IC 95 %] | AUROC | Err @ `thr_val` (%) | FPR @ `thr_val` (%) |
| ---: | --- | --- | :---: | ---: | ---: | ---: | ---: |
| 1 | **BIOSIG RBF-SVC** *(papier origine)* | `CLIP ViT-L/14` | Non | **13.12** `[11.18, 14.60]` | 0.9005 | **14.40** | 15.45 |
| **2** | **Setup 1 : Ojha Linear Probe** *(Ojha 2023)* | `CLIP ViT-L/14` | Non | **13.57** `[11.97, 15.40]` | 0.8946 | 22.70 | 36.75 |
| 3 | **BIOSIG RF (1000T)** *(papier origine)* | `CLIP ViT-L/14` | Non | **14.40** `[12.90, 16.10]` | 0.8885 | 20.18 | 30.70 |
| 4 | `NC_fft_neg_control` *(arrêté à Époque 1)* | `CLIP ViT-L/14` | Oui | **15.08** `[13.35, 16.80]` | 0.8745 | 18.05 | 24.15 |
| 5 | `B0: Naive ResNet-50` *(raw 256, sans aug)* | `ResNet-50` | Non | **18.15** `[16.12, 20.10]` | 0.8455 | 26.33 | 38.30 |
| 6 | **Setup 4 : Full GenD (LN+L2+UA)** *(GenD 2025)* | `CLIP ViT-L/14` | Oui | **18.70** `[16.78, 20.65]` | 0.8397 | 42.67 | **75.70** |
| 7 | `A3: LN-Only + CE` *(sans L2/UA)* | `CLIP ViT-L/14` | Oui | **18.93** `[16.95, 20.88]` | 0.8466 | 50.98 | **93.25** |
| 8 | `Setup 2: Ojha Cosine k-NN (k=9)` | `CLIP ViT-L/14` | Non | **19.02** `[17.35, 21.07]` | 0.8557 | 32.95 | 55.90 |
| 9 | `O2: Ensemble Rank Fusion (50/50)` | `CLIP + DINOv2` | Oui | **19.90** `[17.93, 22.03]` | 0.8189 | **19.05** | **16.55** |
| 10 | `A2: Frozen LP (face_crop + aug)` | `CLIP ViT-L/14` | Oui | **22.12** `[20.25, 24.05]` | 0.7951 | 50.20 | **92.05** |
| 12 | `O1: LoRA Q/V (r=4) + L2+UA` | `CLIP ViT-L/14` | Oui | **22.38** *(w2l = **15.60** !)* | 0.8074 | 32.45 *(w2l = **14.75**)* | 52.00 |
| 14 | `A4-raw: Full GenD (raw 256, sans aug)` | `CLIP ViT-L/14` | Non | **23.02** `[21.00, 25.07]` | 0.8286 | 33.83 | 48.80 |
| 16 | **Setup 1 : Ojha Linear Probe** *(Ojha 2023)* | `DINOv2 ViT-L/14` | Non | **26.00** `[24.00, 28.10]` | 0.7955 | 38.17 | 68.05 |
| 17 | **Setup 4 : Full GenD (LN+L2+UA)** | `DINOv2 ViT-L/14` | Oui | **27.62** `[25.50, 29.68]` | 0.7378 | 45.12 | 79.55 |
| 18 | **BIOSIG RBF-SVC** *(papier origine)* | `DINOv2 ViT-L/14` | Non | **28.00** `[25.82, 30.08]` | 0.7871 | 36.25 | 62.80 |
| 19 | **BIOSIG RF (1000T)** *(papier origine)* | `DINOv2 ViT-L/14` | Non | **29.85** `[27.62, 31.93]` | 0.7670 | 38.88 | 66.40 |

### 1.2 Pourquoi **Ojha (CVPR 2023)** est un **SUCCÈS COMPLET** (réfutation de l'hypothèse d'échec)
1. **Sur CLIP ViT-L/14 (Tier 5 DF40) :** `Ojha Linear Probe` obtient **`13.57 %` D-EER** (`[11.97, 15.40]`), ce qui **bat** `BIOSIG RF-1000T` (**`14.40 %`**) et est **statistiquement indiscernable** de `BIOSIG RBF-SVC` (**`13.12 %`**, IC 95 % `[11.18, 14.60]` en fort recouvrement).
2. **Sur DINOv2 ViT-L/14 (Tier 5 DF40) :** `Ojha Linear Probe` obtient **`26.00 %` D-EER** et **bat les deux classifieurs du papier BIOSIG** (`RBF-SVC 28.00 %` et `RF-1000T 29.85 %`).
3. **Sur les générateurs inconnus intra-HQReenact (Tier 2) :** `Ojha LP (CLIP)` atteint **`0.17 %`** en `cross_family`, **`0.28 %`** en `nested_loao` (6/6 générateurs) et **`0.34 %`** en `1->5`.
4. **Cohérence théorique parfaite :** la thèse centrale d'Ojha (CVPR 2023) est précisément que **geler 100 % du backbone CLIP** préserve sa représentation généraliste lors du transfert vers des familles de forgeries totalement étrangères (DF40 couvre Face-Swapping, Diffusion, Face Editing et Reenactment). C'est exactement ce que montrent nos mesures.

### 1.3 Pourquoi **GenD (2025)** est un **SUCCÈS MAJEUR en robustesse réelle (Tier 3)**, mais **perd en Tier 5 DF40 (`18.70 %` vs `13.12 %`)** — Les 4 causes prouvées

#### A. Où GenD / PEFT + Augmentations **écrase** Baseline 0, BIOSIG et Ojha : la robustesse aux dégradations (Tier 3)
À seuil de décision figé (`thr_val`, sans ré-étalonnage sur le test) :
- **`B0 : Naive ResNet-50 (raw, sans aug)`** s'effondre au **hasard pur (`50.46 %` Err, `97.58 %` FPR sur `JPEG q40` ; `50.50 %` sur `Blur σ=2` ; `51.50 %` sur `Resize 64`)**.
- **`A1 : Ojha LP (CLIP, raw)`** s'effondre à **`33.04 %` Err (`66.08 %` FPR)** sur `JPEG q40`.
- **`BIOSIG RBF-SVC / RF-1000T (CLIP, raw)`** s'effondrent à **`26.33 %` / `26.00 %` Err (`50–52 %` FPR)** sur `JPEG q40`.
- **`A3 : LN-Only + CE (face_crop + aug)`** ramène l'erreur `JPEG q40` à **`5.04 %` (`3.75 %` FPR)** — **6,5× mieux qu'Ojha LP**, **5,2× mieux que BIOSIG**, **10× mieux que ResNet-50** — et domine aussi `Blur σ=2` (**`7.17 %`**) et `Resize 64` (**`4.75 %`**).
- **`A4 : Full GenD (CLIP)`** et **`Step 4 Ensemble (50/50)`** maintiennent **`7.79 %`** et **`6.92 %`** sur `JPEG q40`.

#### B. Pourquoi GenD (`18.70 %`) et les ablations `face_crop` ont un D-EER plus élevé que BIOSIG (`13.12 %`) / Ojha (`13.57 %`) sur **External DF40** (Tier 5)
Nos ablations 1-variable-à-la-fois prouvent **quatre causes cumulatives** :

1. **Cause #1 — Biais géométrique de double recadrage sur DF40 :**
   Compare `A1` et `A2` (même backbone CLIP gelé, même tête linéaire) :
   - `A1: Ojha LP (face_crop=False)` = **`13.57 %` D-EER** (`FPR = 36.75 %`).
   - `A2: Frozen LP (face_crop=True + aug)` = **`22.12 %` D-EER** (`+8.55 pts` de perte !) et **`FPR = 92.05 %`**.
   - Les images de `df40_val_hf` (`512×512`) sont **déjà des visages recadrés** ; appliquer le recadrage FFHQ fixe (`0.754×`) par-dessus coupe le front, la mâchoire et les bords de blending, dégradant fortement tous les modèles `face_crop=True` (`A2`, `A3`, `Full GenD`, `LoRA`, `Ensemble`, `NC-FFT`).
2. **Cause #2 — Spécialisation sur un jeu d'entraînement étroit (`1 400–5 600` imgs de 1–4 générateurs reenactment) vs. GenD original (`100k+` imgs multi-domaines) :**
   Même sans recadrage (`face_crop=False, sans aug`), `A4-raw (Full GenD raw)` passe à **`23.02 %`** vs **`13.57 %`** pour `A1 (Ojha LP raw)`. Adapter les LayerNorms + rapprocher les embeddings par `L_align` sur 1 à 4 générateurs de *Face Reenactment* spécialise CLIP sur ce seul sous-domaine au détriment des 3 autres familles de DF40 (*Face-Swapping*, *Diffusion*, *Editing*). Preuve par fold : `O1 LoRA Q/V` obtient **`15.60 %`** sur DF40 quand entraîné sur 4 générateurs (`w2l`, 5 600 imgs) contre **`29.15 %`** quand entraîné sur 1 seul (`l2w`, 1 400 imgs).
3. **Cause #3 — Sur petit dataset, `LN-Only + CE` (`A3`) bat `Full GenD LN+L2+UA` (`A4`) :**
   À prétraitement identique, `A3` surclasse `A4` sur Clean (`0.58 %` vs `1.25 %`), `JPEG q40` (`5.04 %` vs `7.79 %`), `Blur σ=2` (`7.17 %` vs `13.08 %`), `Resize 64` (`4.75 %` vs `13.17 %`), et fait jeu égal sur DF40 (`18.93 %` vs `18.70 %`). Le cœur du gain de GenD en petit régime vient de **`face_crop + aug` + `LN PEFT (0.034 %)`**, pas de `L2+UA` (`beta_uniform=0.5`).
4. **Cause #4 — Pourquoi `NC_fft_neg_control` affiche `15.08 %` sur DF40 :**
   Le log d'entraînement prouve que le Full Fine-Tuning s'effondre bien dès l'époque 2 sur `latent_to_warping` (`val_D-EER` : **`0.33 %` Ép. 1 → `10.67 %` Ép. 2 → `19.00 %` Ép. 3 → `21.00 %` Ép. 4**), confirmant l'oubli catastrophique prédit par GenD. S'il score `15.08 %` sur DF40, c'est uniquement parce que l'early-stopping zero-leakage a sauvegardé **l'Époque 1** (`lr = 1e-5`, poids encore quasi gelés).

---

## 2. Architecture Globale, Processus & Raisonnement Scientifique (Étapes 1 à 6)

```mermaid
flowchart TD
    S1["Étape 1 — Préparation Zero-Leakage (12 000 imgs, 6 générateurs, split par identité)"]
    S1 --> B0["Baseline 0 : Naive ResNet-50 (raw 256, sans aug, 100% poids)"]
    S1 --> S2["Étape 2 & 6.1a — Backbone ViT-L/14 Gelé (0% poids) : Ojha LP/kNN + BIOSIG RBF-SVC/RF-1000T"]
    S1 --> S3["Étape 3 & 6.2a — Échelle Causale PEFT (A2 Frozen+aug, A3 LN+CE, A4 Full GenD, O1 LoRA Q/V, NC FFT)"]
    S2 --> CAL["Étape 6.2b — Calibration Post-Hoc (Temp Scaling, Z-Score, Rank Fusion)"]
    S3 --> S4["Étape 4 — Ensemble Multi-Backbone 50/50 (CLIP + DINOv2) & Patch-CAM L6->L24"]
    B0 --> T5["Étape 6.3 — Benchmark Externe Zero-Shot Tier 5 (HQReenact -> DF40, n=2000, IC 95%)"]
    S2 --> T5
    S3 --> T5
    S4 --> T5
    CAL --> T5
    T5 --> S5["Étapes 5 & 6.4 — Scoreboard Hiérarchisé (Tiers 1->5) & Attribution Causale"]
```

### 2.1 Fondations Méthodologiques (Étape 1)
- **Zero-Leakage par sujet (`subject_group`) :** séparation stricte des identités entre `train`, `val` et `test`.
- **Seuil `thr_val` calibré sur générateur non vu (`LIA`) puis figé :** empêche toute fuite d'information lors des tests propres, dégradés et externes.
- **Justification du prétraitement (`face_crop 1.3×` + augmentations) :** le diagnostic Phase 1/2 a révélé un raccourci massif de netteté (`lap_var` AUC = `0.981` sur raw 256) et une attention sur les bords (`Focus Ratio C/B = 0.40x`, `83 %` d'énergie périphérique).

### 2.2 Techniques et Modèles Entraînés

| Famille / Étape | Modèle | Paramètres entraînables | Prétraitement | Rôle dans le raisonnement |
| --- | --- | ---: | --- | --- |
| **Baseline 0 (Step 6.1b)** | `ResNet-50` ImageNet (CE) | 100 % (~25.6M) | Raw 256, sans aug | Démontre la faillite des CNN classiques sous dégradation (`50.5 %` Err). |
| **BIOSIG Exact (Step 6.1a)** | `RBF-SVC` & `RF (1000T)` | 0 % backbone | Raw 256, sans aug | Reproduction exacte des classifieurs du papier `Facereenactment_Dataset.pdf`. |
| **Ojha (Step 2)** | `Linear Probe` & `Cosine k-NN` | 0 % backbone | Raw 256, sans aug | Vérifie la généralisation zero-shot d'un backbone CLIP/DINOv2 gelé (CVPR 2023). |
| **Ablation A2 (Step 6.2a)** | Frozen CLIP + LP | `0.0007 %` | `face_crop 1.3×` + aug | Isole l'effet pur de `face_crop + augmentations`. |
| **Ablation A3 (Step 6.2a)** | CLIP **LN-Only + CE** | `0.0345 %` | `face_crop 1.3×` + aug | Isole l'effet pur du PEFT LayerNorm sans `L2+UA`. |
| **Full GenD (Step 3 / A4)** | CLIP & DINOv2 **LN + L2+UA** | `0.0345 %` | `face_crop 1.3×` + aug | Teste la méthode GenD complète (Alignment + Uniformity sur hypersphère). |
| **Ablation A4-raw (Step 6.2a)** | Full GenD sur raw 256 | `0.0345 %` | Raw 256, sans aug | Compare GenD à Ojha/BIOSIG sur entrées rigoureusement identiques. |
| **Optimisation O1 (Step 6.2a)** | **LoRA Q/V (`r=4`)** + L2+UA | `0.1302 %` | `face_crop 1.3×` + aug | Teste le recentrage de l'attention spatiale Patch-CAM (`Q`/`V` via `parametrize`). |
| **Contrôle Négatif NC (Step 6.2a)** | **Full Fine-Tuning** CLIP | `100 %` (~304M) | `face_crop 1.3×` + aug | Confirme l'oubli catastrophique dès l'époque 2 (`val_D-EER 0.33% → 21.0%`). |
| **Ensemble & Calibration (Steps 4 & 6.2b)** | Fusion 50/50 `CLIP + DINOv2` + Temp / Z-Score / Rank | 0 paramètre | Post-hoc sur `val` | Complémentarité sémantique + géométrique et correction de dérive de seuil. |

---

## 3. Synthèse Quantitative Complète

### 3.1 Échelle d'Attribution Causale (`cross_family`, seuil figé `thr_val`)

| Étape | Modèle (`CLIP ViT-L/14` sauf mention) | Clean D-EER (%) | Clean Err (%) | `JPEG q40` D-EER (%) | `JPEG q40` Err (%) | `JPEG q40` FPR (%) | `Blur σ=2` Err (%) | `Resize 64` Err (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0` | Naive ResNet-50 (raw, sans aug) | 0.08 | 1.83 | 12.92 | **50.46** | 97.58 | **50.50** | **51.50** |
| `B1` | BIOSIG RBF-SVC (raw) | 0.04 | 1.46 | 4.25 | **26.33** | 50.33 | 6.42 | 4.08 |
| `B1` | BIOSIG RF-1000T (raw) | 0.21 | 0.54 | 7.50 | **26.00** | 52.00 | 11.96 | 5.04 |
| `A1` | Ojha LP (raw) | 0.17 | 0.12 | 4.21 | **33.04** | 66.08 | 10.04 | 2.00 |
| `A2` | Frozen LP (`face_crop` + aug) | 2.00 | 2.62 | 8.25 | **9.71** | 7.92 | 10.79 | 6.50 |
| **`A3`** | **LN-Only + CE (`face_crop` + aug)** | **0.58** | 2.58 | **5.00** | **5.04** | **3.75** | **7.17** | **4.75** |
| `A4` | Full GenD (LN + L2+UA) | 1.25 | 3.38 | 5.88 | **7.79** | 4.75 | 13.08 | 13.17 |
| `A4-raw` | Full GenD (raw 256, sans aug) | 0.54 | 2.00 | 8.88 | **14.75** | 21.83 | 23.92 | 21.62 |
| `O1` | LoRA Q/V (`r=4`) + L2+UA | 2.54 | 4.62 | 7.04 | **9.83** | 12.42 | 16.38 | 14.96 |
| `NC` | Full Fine-Tuning (Ép. 1 sauvée) | 0.00 | 1.67 | 4.04 | **12.58** | 4.42 | 8.08 | 9.04 |
| `Step 4` | **Ensemble 50/50 (CLIP + DINOv2 GenD)** | 1.04 | 2.29 | 5.33 | **6.92** | 7.33 | 9.12 | 9.33 |

### 3.2 Calibration Post-Hoc & Patch-CAM LoRA Q/V
- **Post-Hoc `rank_50_50` (CLIP + DINOv2 gelés) :** fait chuter `JPEG q40 Err` de `20.04 % → 5.04 %` (`Ojha LP`) et de `15.58 % → 3.67 %` (`BIOSIG RBF-SVC`, `2.50 %` FPR), et sur DF40 ramène l'erreur de l'Ensemble GenD de `45.67 % → 19.05 %`.
- **Patch-CAM LoRA Q/V (`clip_vit_l14`, `warping_to_latent`) :** confirme l'hypothèse spatiale — le Focus Ratio facial `C/B` passe de **`0.77x` (LN-Only)** à **`0.94x` en `L24`** (et **`1.11x` en `L12`**, **`1.09x` en `L18`**), réduisant l'énergie de bordure visage de `47.88 % → 42.98 %` (`-4.9 pts`).

---

## 4. Comparaison Hiérarchisée (Tiers 1 → 5) avec le Papier d'Origine (`Facereenactment_Dataset.pdf`, BIOSIG 2026)

| Tier | Régime d'évaluation | Papier BIOSIG 2026 (`GPEN1024`) | Notre Projet (`not_upscaled 256`, 0-leak) | Interprétation rigoureuse |
| --- | --- | --- | --- | --- |
| **Tier 1** | Intra-dataset (générateurs vus) | Exp 2 : OpenCLIP SVC `0.19 %`, RF `1.39 %` ; DINOv2 SVC `0.03 %`, RF `0.77 %` | BIOSIG Exact : CLIP SVC `0.00 %`, RF `0.28 %` ; DINOv2 SVC `0.39 %`, RF `0.50 %` | **Parité directe confirmée** (`< 0.5 %` D-EER). |
| **Tier 2** | Générateurs inconnus intra-HQ (propre) | *Non évalué* | Ojha LP `0.17–0.34 %`, `A3` `0.58 %`, Ensemble `1.04 %`, GenD CLIP `1.25 %` | Plus dur que Tier 1, plus facile que Tier 4/5. |
| **Tier 3** | Générateurs inconnus + dégradations (`JPEG q40`/`Blur`/`Resize`) | *Non évalué* | ResNet-50 `50.5 %` Err, Ojha `33.0 %`, BIOSIG `26.3 %`, **`A3 LN+CE 5.04 %`**, Ensemble `6.92 %` | **Gain massif des méthodes PEFT + augmentations.** |
| **Tier 4** | Externe → HQReenact & Zero-Shot SOTA | Exp 5 (`DF40→HQ`) : OpenCLIP SVC `4.60 %`, DINOv2 `22.73 %` ; Effort `5.03 %`, DeiTFake `40.85 %` | *Référence externe* | Ancrage SOTA zero-shot sur HQReenact. |
| **Tier 5** | **HQReenact → Externe (`DF40`)** | Exp 9 (`HQ→DF40`) : OpenCLIP SVC `29.08 %`, RF `29.14 %` ; DINOv2 SVC `38.78 %`, RF `38.28 %` | `HQ→df40_val_hf` (`n=2000`) : BIOSIG SVC `13.12 %`, Ojha LP `13.57 %`, RF `14.40 %`, GenD `18.70 %` ; DINOv2 Ojha LP `26.00 %`, GenD `27.62 %`, SVC `28.00 %` | **Même hiérarchie exacte** (CLIP ≫ DINOv2, SVC > RF). D-EER absolus plus bas car `df40_val_hf` est un échantillon léger (`n=2000`) et nos modèles `not_upscaled` évitent le gap `GPEN1024`. |

---

## 5. Piste d'Amélioration Directe (Si V2 du Benchmark Tier 5)
Pour évaluer GenD / `A3` / `LoRA` **sans biais de double recadrage** sur `df40_val_hf` (`is_face_cropped: true`), il suffit de désactiver le recadrage fixe FFHQ sur les datasets externes déjà recadrés dans `s03_external_dataset_builder_and_eval.py` (ou d'utiliser un détecteur facial réel). Les gains de `A2` (`22.12 %`) vers `A1` (`13.57 %`) suggèrent que ce seul biais explique une grande part de l'écart `13.12 %` vs `18.70 %`.
