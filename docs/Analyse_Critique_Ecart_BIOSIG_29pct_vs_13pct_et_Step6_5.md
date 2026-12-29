# Analyse Critique — Écart BIOSIG (`29 %` vs `13 %` D-EER) et Bilan des Améliorations Ojha / GenD (Step 6 & Step 6.5)

> **Projet :** `GAN-deepfake-classification` (SY23)  
> **Date :** 29 décembre 2026  
> **Sources empiriques vérifiées :**
> - Papier d'origine du dataset : *HQReenact: A High-Resolution Face-Reenactment Dataset for Improved Manipulation Detection* (BIOSIG 2026, Tables 2 & 3, Exp. 2 et Exp. 9)
> - Résultats Step 6 & Step 6.5 (Colab Pro L4, sans double recadrage externe) : `runs/step06_ablations_and_external_eval/report/step06_ablation_and_external_report.md`, `external_eval/external_eval_summary.csv`, `paper_enhancements/paper_enhancements_degradation_robustness.csv`, `paper_enhancements/paired_vs_unpaired_delta.csv`

---

## 1. Synthèse & Verdict sur les deux hypothèses posées

### Question 1 : *« Les résultats obtenus par BIOSIG sont d'environ 29 % de D-EER sur les images upscalées GPEN1024, contre 13 % sur nos images 256×256 en reproduisant les conditions de test pour notre dataset réduit — est-ce exact et comment l'expliquer ? »*

- **Verdict : PARTIELLEMENT EXACT — avec une nuance méthodologique majeure.**
- **Ce qui est exact :**
  - Dans **BIOSIG 2026** (Tab. 2–3, Exp. 9 `Train HQReenact GPEN1024 → Test DF40`), les auteurs rapportent **`29.08 %` D-EER** (`OpenCLIP + RBF-SVC`), **`29.14 %`** (`OpenCLIP + RF 1000T`), **`38.78 %`** (`DINOv2 + RBF-SVC`) et **`38.28 %`** (`DINOv2 + RF 1000T`).
  - Dans notre **Step 6** sur nos images `not_upscaled 256×256`, les mêmes classifieurs obtiennent **`13.12 %` D-EER** (`CLIP ViT-L/14 + RBF-SVC`), **`14.43 %`** (`CLIP + RF 1000T`), **`28.00 %`** (`DINOv2 + RBF-SVC`) et **`29.90 %`** (`DINOv2 + RF 1000T`) sur le jeu externe `df40_val_hf` (`n = 2 000`).
- **Ce qu'il faut nuancer :** cette baisse de ~16 points **ne vient pas uniquement** de l'absence de `GPEN1024` ni de la réduction du dataset d'entraînement. Le facteur n°1 vient du **jeu de test externe `df40_val_hf`**, dont la composition et l'encodage diffèrent du DF40 complet de BIOSIG.

### Question 2 : *« Pourquoi les modèles et méthodologies issus d'Ojha (CVPR 2023) et GenD (2025) ne donnent-ils pas de meilleures performances ? »*

- **Verdict : EXACT sur la D-EER brute de CLIP sur `df40_val_hf`, mais FAUX sur 3 autres axes décisifs (robustesse aux dégradations, backbone DINOv2 et calibration du seuil figé).**
- **Résumé chiffré après Step 6.5 (sans double recadrage externe, appariement FFHQ 100 % sur `4 200` paires, SLERP, 5 générateurs, Ojha-Aug 768-d / 1024-d / Multi-Couches) :**
  - Sur **CLIP + `df40_val_hf`**, `BIOSIG RBF-SVC` reste légèrement premier en D-EER pur (**`13.12 %`** `[11.18, 14.60]`), devant `Ojha LP` (`13.57 %`), `E2: Ojha 1024d + Aug + Paired [RBF-SVC]` (`13.90 %` `[12.15, 15.60]`, **statistiquement à égalité dans l'IC 95 %**), `P3: LN-Only + CE + Paired 5-Gen` (`14.70 %`) et `P2: Full GenD + Paired + SLERP 5-Gen` (`17.50 %`).
  - Sur **DINOv2 + `df40_val_hf`**, notre **Step 6.5 `P2` (Full GenD + Paired FFHQ + SLERP 5-Gen)** **bat toutes les baselines** : **`25.50 %` D-EER** contre `26.00 %` (`Ojha LP`), `28.00 %` (`BIOSIG RBF-SVC`) et `29.90 %` (`BIOSIG RF 1000T`).
  - Sur **images dégradées (`JPEG q40`, `Blur σ=2`, `Resize 64`)**, Ojha-Aug et GenD **écrasent** les baselines brutes BIOSIG/ResNet (`3.0–5.0 %` d'erreur contre `26.0–26.3 %` pour BIOSIG et `50.5 %` pour `ResNet-50`).

---

## 2. Pourquoi la D-EER passe-t-elle de `29.08 %` (BIOSIG) à `13.12 %` (notre projet) ?

Trois causes cumulées expliquent cet écart, classées par ordre d'impact :

| Rang | Cause identifiée | Mécanisme précis | Preuve empirique dans le projet |
| :---: | --- | --- | --- |
| **1** | **Différence de jeu de test externe (`df40_val_hf` vs DF40 complet de BIOSIG)** | BIOSIG évalue sur **31 485 images** (`17 067` vrais + `14 418` fakes, **40 algorithmes** homogènes). Notre échantillon léger public (`pujanpaudel/deepfake_face_classification`, `val.zip`, `512×512`) présente une asymétrie de sources/codecs : `val/real` contient de nombreuses frames `.png` sans perte, alors que `val/fake` contient des `.jpg` compressés. | Même un **`ResNet-50` naïf** entraîné **sans aucune augmentation** obtient **`18.15 %` D-EER** (`AUROC 0.8455`) sur `df40_val_hf`, et le contrôle négatif **`NC: Full Fine-Tuning`** descend à **`14.53 %`** (`12.25 %` sur `l2w`), alors qu'un ResNet naïf sur le DF40 complet à 40 attaques stagne vers `30–45 %`. |
| **2** | **Effet de l'upscaling `GPEN1024` vs nos images brutes `not_upscaled 256×256`** | Dans BIOSIG (Sec. 3.1), tous les fakes basse résolution sont restaurés en `1024×1024` par **`GPEN1024`**. GPEN lisse les artefacts propres aux 6 générateurs et les remplace par **son empreinte de restauration**. Un SVC entraîné sur `HQReenact-GPEN1024` sur-apprend l'indice *« passé par GPEN »* (`0.19 %` intra-dataset Exp. 2), qui n'existe pas dans DF40 (`29.08 %`). | Sur nos images **`not_upscaled 256×256`**, les artefacts natifs de génération (flou de warping, distorsions GAN, haute fréquence) restent intacts et se généralisent directement mieux aux fakes compressés de `df40_val_hf`. |
| **3** | **Backbone exact (`OpenAI CLIP ViT-L/14` vs `OpenCLIP` générique)** | BIOSIG utilise `OpenCLIP` (LAION) sans préciser la taille exacte du ViT. Notre pipeline emploie **OpenAI `CLIP ViT-L/14` pré-projection 1024-d**, reconnu depuis Ojha (2023) et GenD (2025) comme nettement plus discriminant pour les artefacts de synthèse faciale. | Même en intra-domaine Tier 1, notre `CLIP ViT-L/14 + SVC` atteint **`0.00 %` D-EER** (`AUROC 1.0000`) et `RF-1000T` **`0.28 %`** (contre `1.39 %` dans BIOSIG Exp. 2). |

---

## 3. Tableau comparatif consolidé (Step 6 + Step 6.5)

### 3.1 Robustesse sur générateurs inconnus (`HQReenact`) — Clean vs Dégradations (Seuil figé `thr_val`)

| Méthode | Protocole | Backbone | Clean D-EER (%) | Clean Err (%) | `JPEG q40` Err (%) | `JPEG q40` FPR (%) | `Blur σ=2` Err (%) | `Resize 64` Err (%) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0: Naive ResNet-50` *(raw, no aug)* | `cross_family` | `resnet50` | 0.08 | 1.83 | **50.46** | 97.58 | 50.50 | 51.50 |
| `A1: Ojha LP` *(raw, no aug)* | `cross_family` | `clip_vit_l14` | 0.17 | 0.12 | **33.04** | 66.08 | 10.04 | 2.00 |
| `BIOSIG RBF-SVC` *(raw, no aug)* | `cross_family` | `clip_vit_l14` | 0.04 | 1.46 | **26.33** | 50.33 | 6.42 | 4.08 |
| `BIOSIG RF (1000T)` *(raw, no aug)* | `cross_family` | `clip_vit_l14` | 0.21 | 0.54 | **26.00** | 52.00 | 11.96 | 5.04 |
| `A2: Frozen LP (face_crop + aug)` | `cross_family` | `clip_vit_l14` | 2.00 | 2.62 | **9.71** | 7.92 | 10.79 | 6.50 |
| `A4: Full GenD (L2 + UA)` *(Step 3)* | `cross_family` | `clip_vit_l14` | 1.25 | 3.38 | **7.79** | 4.75 | 13.08 | 13.17 |
| `P1: Full GenD + Paired FFHQ + SLERP` | `cross_family` | `clip_vit_l14` | 1.25 | 2.92 | **7.54** | 4.17 | 14.62 | 13.21 |
| `Step 4 GenD Ensemble (50/50)` | `cross_family` | `CLIP+DINOv2` | 1.04 | 2.29 | **6.92** | 7.33 | 9.12 | 9.33 |
| **`A3: LN-Only + CE (no L2/UA)`** | `cross_family` | `clip_vit_l14` | 0.58 | 2.58 | **5.04** | **3.75** | 7.17 | 4.75 |
| **`BIOSIG RBF-SVC + Rank Fusion`** | `cross_family` | `CLIP+DINOv2` | — | **1.13** | **3.67** | **2.50** | **2.17** | **1.96** |
| **`E1: Ojha-Exact 768d + Aug + Paired [LP]`** | `5-Gen → LIA` | `clip_vit_l14` | **0.00** | 0.33 | **3.00** | **0.00** | 8.33 | 8.33 |
| **`E2: Ojha 1024d + Aug + Paired [RBF-SVC]`** | `5-Gen → LIA` | `clip_vit_l14` | **0.00** | 0.33 | **4.00** | 2.67 | 9.00 | 8.33 |
| **`P2: Full GenD + Paired + SLERP (5-Gen)`** | `5-Gen → LIA` | `dinov2_vit_l14` | **0.00** | 0.33 | **3.33** | 3.33 | **3.33** | 8.00 |

### 3.2 Transfert externe zero-shot Tier 5 (`HQReenact → df40_val_hf`, `n = 2 000`, sans double recadrage)

| Rang | Méthode | Backbone | AUROC [IC 95 %] | **D-EER (%) [IC 95 %]** | Err @ `thr_val` (%) | FPR @ `thr_val` (%) |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 1 | **BIOSIG RBF-SVC** *(raw, no aug)* | `clip_vit_l14` | 0.9005 `[0.884, 0.917]` | **13.12** `[11.18, 14.60]` | **14.45** | 15.45 |
| 2 | **Setup 1: Ojha LP** *(raw, no aug)* | `clip_vit_l14` | 0.8946 `[0.878, 0.910]` | **13.57** `[11.97, 15.40]` | 22.70 | 36.75 |
| 3 | **E2: Ojha 1024d + Aug + Paired [RBF-SVC]** *(Step 6.5)* | `clip_vit_l14` | 0.8776 `[0.859, 0.896]` | **13.90** `[12.15, 15.60]` | 32.75 | 55.30 |
| 4 | **E2: Ojha 1024d + Aug + Paired [LP]** *(Step 6.5)* | `clip_vit_l14` | 0.8769 `[0.858, 0.896]` | **14.20** `[12.45, 15.80]` | 25.10 | 39.80 |
| 5 | **BIOSIG RF (1000T)** *(raw, no aug)* | `clip_vit_l14` | 0.8885 `[0.872, 0.905]` | **14.43** `[12.92, 16.05]` | 20.18 | 30.70 |
| 6 | `NC_fft_neg_control` *(Full Fine-Tuning)* | `clip_vit_l14` | 0.8865 `[0.870, 0.903]` | **14.53** `[12.85, 16.05]` | 17.27 | 21.55 |
| 7 | **P3: LN-Only + CE + Paired 5-Gen** *(Step 6.5)* | `clip_vit_l14` | 0.8887 `[0.870, 0.906]` | **14.70** `[13.30, 16.60]` | 39.00 | 70.10 |
| 8 | **E3: Multi-Layer CLIP (L12+18+24) + Aug + Paired [LP]** | `clip_vit_l14` | 0.8811 `[0.864, 0.898]` | **15.30** `[13.60, 16.70]` | **16.00** | **12.80** |
| 9 | **E1: Ojha-Exact 768d + Aug + Paired [LP]** *(Step 6.5)* | `clip_vit_l14` | 0.8692 `[0.850, 0.888]` | **15.30** `[13.85, 17.30]` | 21.80 | 32.50 |
| 10 | **E3: Multi-Layer CLIP (L12+18+24) + Aug + Paired [SVC]** | `clip_vit_l14` | 0.8660 `[0.848, 0.885]` | **15.90** `[14.15, 17.15]` | **15.65** | **13.10** |
| 12 | **P2: Full GenD + Paired + SLERP 5-Gen** *(Step 6.5)* | `clip_vit_l14` | 0.8571 `[0.837, 0.877]` | **17.50** `[15.80, 19.20]` | 34.85 | 58.10 |
| 13 | `B0: Naive ResNet-50` *(raw, no aug)* | `resnet50` | 0.8455 `[0.827, 0.865]` | **18.15** `[16.12, 20.10]` | 26.33 | 38.30 |
| 14 | `P1: Full GenD + Paired + SLERP (cross_family)` | `clip_vit_l14` | 0.8570 `[0.838, 0.876]` | **18.70** `[16.88, 20.68]` | 40.42 | 72.30 |
| 17 | `Setup 4: Full GenD` *(Step 3 Unpaired)* | `clip_vit_l14` | 0.8501 `[0.830, 0.870]` | **19.32** `[17.52, 21.25]` | 39.88 | 71.20 |
| 18 | `A3: LN-Only + CE` *(Step 6 Unpaired, 2 folds)* | `clip_vit_l14` | 0.8534 `[0.834, 0.873]` | **19.38** `[17.35, 21.40]` | 48.52 | 89.60 |
| 28 | `A2: Frozen LP (face_crop + aug)` | `clip_vit_l14` | 0.8024 `[0.781, 0.824]` | **23.65** `[21.70, 25.55]` | 47.20 | 87.10 |
| 29 | **P2: Full GenD + Paired + SLERP 5-Gen** *(Step 6.5)* | `dinov2_vit_l14` | 0.7804 `[0.759, 0.803]` | **25.50** `[23.30, 27.40]` | 37.40 | 59.20 |
| 30 | `Setup 1: Ojha LP` *(raw, no aug)* | `dinov2_vit_l14` | 0.7955 `[0.776, 0.816]` | **26.00** `[24.00, 28.10]` | 38.17 | 68.05 |
| 31 | `Setup 4: Full GenD` *(Step 3 Unpaired)* | `dinov2_vit_l14` | 0.7554 `[0.733, 0.778]` | **27.08** `[24.75, 29.18]` | 43.12 | 75.20 |
| 32 | `BIOSIG RBF-SVC` *(raw, no aug)* | `dinov2_vit_l14` | 0.7870 `[0.767, 0.807]` | **28.00** `[25.83, 30.08]` | 36.25 | 62.80 |
| 33 | `BIOSIG RF (1000T)` *(raw, no aug)* | `dinov2_vit_l14` | 0.7670 `[0.746, 0.789]` | **29.90** `[27.65, 31.93]` | 38.85 | 66.35 |

---

## 4. Les 4 raisons scientifiques qui expliquent pourquoi `BIOSIG RBF-SVC` reste devant en D-EER CLIP sur `df40_val_hf`

### 4.1 Compromis fondamental « Invariance aux dégradations vs Raccourcis de compression » (prouvé par `A1` vs `A2`)
En comparant deux modèles strictement identiques (CLIP figé + tête linéaire, **sans aucun double recadrage externe**) :
- **`A1: Ojha LP` (raw 256, sans aug, sans crop)** → **`13.57 %` D-EER** sur `df40_val_hf`, mais **`33.04 %` d'erreur** sur `JPEG q40`.
- **`A2: Frozen LP` (`face_crop 1.3×` + aug `Blur/JPEG`)** → **`23.65 %` D-EER** sur `df40_val_hf` (`+10.08 pts`), mais **`9.71 %` d'erreur** sur `JPEG q40`.

Deux phénomènes jouent ici :
1. **L'invariance JPEG/Blur supprime volontairement les indices de compression** : indispensable sur des images réelles compressées (`JPEG q40` : `3–5 %` d'erreur contre `26–50 %` sans augmentations), mais pénalisant sur `df40_val_hf` où les différences `.png` vs `.jpg` aident les modèles non augmentés.
2. **Décalage d'échelle d'entraînement (`face_crop 1.3×` FFHQ vs `512×512` DF40)** : même en désactivant le double recadrage à l'inférence externe, les modèles entraînés sur des portraits zoomés `1.3×` ont calibré leurs poids sur une échelle de visage différente de celle de `df40_val_hf`.

### 4.2 Sur-spécialisation de la perte hypersphérique GenD (`L2 + Alignment + Uniformity`) sur un corpus mono-tâche
Ce constat est répliqué **trois fois de manière indépendante** :
1. Sur dégradations `cross_family` : `A3 LN-Only + CE` (`5.04 %` JPEG q40, `7.17 %` Blur, `4.75 %` Resize 64) bat `A4 Full GenD` (`7.79 %`, `13.08 %`, `13.17 %`).
2. Sur `df40_val_hf` (protocole 5 générateurs apparié) : **`P3 LN-Only + CE` (`14.70 %` D-EER)** bat **`P2 Full GenD + SLERP` (`17.50 %` D-EER)** de **`-2.80 pts`**.
3. Dans l'ablation contrôlée `P1` (`paired_vs_unpaired_delta.csv`), l'ajout de `SLERP + Paired` à `Full GenD` ne réduit pas la D-EER dégradée sur `cross_family` (`+1.21 pts` sur JPEG q40, `+3.62 pts` sur Blur).

**Interprétation :** dans l'article GenD original (Yermakov et al., 2025), le modèle est entraîné sur **FaceForensics++** ou sur des mélanges multi-datasets combinant déjà **FaceSwap, DeepFakes, Face2Face et NeuralTextures** sur des vidéos *in-the-wild*. Dans notre projet, l'entraînement est **100 % mono-tâche (Face-Reenactment pur) sur un seul domaine studio (FFHQ)**. Forcer un alignement hypersphérique fort (`L_align`) spécialise les LayerNorms sur la signature *« Face-Reenactment sur FFHQ »* : les attaques très différentes de DF40 (Face-Swap, Diffusion, Editing) tombent en dehors de ce cluster serré. À l'inverse, **CLIP figé + RBF-SVC** conserve intact son espace sémantique universel et opère comme un détecteur d'anomalies autour des visages authentiques.

### 4.3 Ce que Step 6.5 a malgré tout **prouvé et amélioré concrètement**
L'étape 6.5 a validé **quatre résultats empiriques nets** :
1. **Diversité multi-familles (5 générateurs) + Appariement FFHQ améliore fortement tous les modèles PEFT en Tier 5 :**
   - `LN-Only + CE` (CLIP) : **`19.38 %` (`A3`) → `14.70 %` (`P3`)** (**`-4.68 pts`** de D-EER).
   - `Full GenD` (CLIP) : **`19.32 %` (Step 3) → `17.50 %` (`P2`)** (**`-1.82 pts`**).
   - `Full GenD` (DINOv2) : **`27.08 %` (Step 3) → `25.50 %` (`P2`)** (**`-1.58 pts`**) — **meilleur modèle DINOv2 global sur DF40** (devant `Ojha LP 26.00 %`, `BIOSIG SVC 28.00 %` et `RF 29.90 %`).
2. **CLIP 1024-d pré-projection (`E2 = 13.90 %`) bat Ojha-Exact 768-d (`E1 = 15.30 %`)** : la projection texte-image `1024 → 768` perd de l'information forensique utile (`-1.40 pts` en faveur du 1024-d, confirmant le choix de GenD).
3. **`E2: Ojha 1024d + Aug + Paired [RBF-SVC]` est le meilleur compromis global** : **`13.90 %` D-EER** sur DF40 (statistiquement équivalent à `BIOSIG RBF-SVC 13.12 %` au seuil de 95 %) tout en **divisant par 6,5× l'erreur `JPEG q40`** (`4.00 %` contre `26.33 %`).
4. **`E3: Multi-Layer CLIP (L12+18+24) + Aug + Paired` obtient la meilleure calibration de seuil hors-domaine** de tous les modèles CLIP (`Err @ thr_val = 15.65–16.00 %`, `FPR = 12.8–13.1 %` contre `58–89 %` pour les modèles GenD/A3).

### 4.4 Pourquoi l'appariement FFHQ (`Paired`, GenD Sec. 4.4) a un gain modeste en intra-HQReenact
Dans GenD (Sec. 4.4), l'appariement réel-fake sert principalement à casser les raccourcis de domaine lorsque les vrais et les fakes proviennent de sources différentes (ex. vrais CelebA vs fakes FFHQ/YouTube). Dans HQReenact, les vrais non-appariés (`data/real_256/`) et les fakes sont **déjà tous deux issus d'FFHQ** avec le même alignement et un ratio exact 50/50 par générateur : le biais intra-dataset corrigé par l'appariement y était donc déjà faible (`Δ clean D-EER = 0.00 pt` dans `paired_vs_unpaired_delta.csv`), et son bénéfice se manifeste surtout **en transfert externe hors-FFHQ** (`P1`/`P2`/`P3` sur DF40).

---

## 5. Conclusion scientifique à retenir (pour rapport / soutenance)

1. **Non, le projet n'est pas un échec de reproduction** : il met en évidence un **compromis fondamental (*no free lunch*)** entre performance brute sur benchmark externe propre, spécialisation mono-domaine et robustesse aux dégradations réelles.
2. **Pourquoi `29 % → 13 %` vs BIOSIG :** l'écart s'explique par (1) un benchmark externe `df40_val_hf` plus facile et biaisé en format (`.png`/`.jpg`) que le DF40 complet à 40 attaques, (2) la préservation des artefacts natifs en `256×256` sans lissage `GPEN1024`, et (3) l'usage d'OpenAI `CLIP ViT-L/14` 1024-d.
3. **Architecture recommandée issue de toutes les étapes (Steps 1 à 6.5) :**
   - **Meilleur compromis généralisation externe + robustesse JPEG/Blur :** **`E2: CLIP ViT-L/14 (1024-d) figé + Augmentations Blur/JPEG + Appariement FFHQ [RBF-SVC]`** (`13.90 %` D-EER DF40, `0.00 %` D-EER LIA, `4.00 %` Err JPEG q40) ou **`BIOSIG RBF-SVC + Rank Fusion (CLIP+DINOv2)`** (`3.67 %` JPEG q40, `2.17 %` Blur σ=2, `1.96 %` Resize 64).
   - **Meilleur modèle PEFT léger (0.034 % des poids) :** **`P3: LN-Only + CE + Paired FFHQ (5-Gen)`** (`14.70 %` D-EER DF40, `0.33 %` LIA clean, `5.33 %` JPEG q40), supérieur à la perte hypersphérique complète sur corpus mono-tâche.
   - **Meilleure calibration de seuil hors-domaine sans recalibration :** **`E3: Multi-Layer CLIP (L12+18+24) + Aug + Paired`** (`15.65 %` Err au seuil figé, `13.1 %` FPR sur DF40) et **`O2: Rank Fusion (CLIP+DINOv2)`** (`18.20–18.32 %` Err au seuil figé).
