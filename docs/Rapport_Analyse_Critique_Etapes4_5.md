# Rapport d'Analyse Critique — Étapes 4 & 5 (Scoreboard, Comparaison HQReenact BIOSIG 2026 & Paradoxe des Heatmaps)

> **Objet :** Éclaircir en français simple mais rigoureux pourquoi l'ancien scoreboard des étapes 4 et 5 paraissait opaque, établir une comparaison **juste et aux chiffres exacts** avec l'article original du dataset ([Facereenactment_Dataset.pdf](file:///home/depelley-louis/Documents/MonDrive/sy23/projet/Facereenactment_Dataset.pdf), BIOSIG 2026), résoudre la contradiction apparente sur les heatmaps (`CAM_bord_%` à `60–72%` face au diagnostic Phase 1 à `55–81%`), et documenter les améliorations apportées aux scripts.

---

## 1. Résumé Exécutif (5 Réponses Directes)

| Question / Incohérence constatée | Explication réelle (vérifiée dans le code, les CSV et le PDF) | Correctif appliqué dans le dépôt |
| --- | --- | --- |
| **1. Pourquoi le scoreboard semblait opaque ?** | Il mélangeait dans les mêmes tableaux/courbes des protocoles différents (`nested_loao` vs `cross_family`), des prétraitements différents (`raw 256` sans augmentations en Étape 2 vs `face_crop 1.3× + augmentations` en Étapes 3–4), et affichait une moyenne de `0.33%` calculée sur **1 seul générateur sur 6** (`HyperReenact`). | Nouvelle section **1.1 à protocole strictement identique (`cross_family`)**, colonne `Coverage` explicite (`1/6`, `5/6`, `6/6`), séparation stricte dans `fig02` et `fig04`, et découpage sans surcoût par générateur dans `s01`. |
| **2. Les résultats Étapes 3–4 sont-ils vraiment meilleurs que l'Étape 2 ?** | **Oui sur la compression JPEG** (`JPEG q40` : l'erreur figée de Ojha CLIP s'effondre à **`33.04%`** avec `66.08%` de faux positifs, contre **`6.92%`** pour l'Ensemble 50/50) et l'**Ensemble 50/50** bat chaque modèle GenD seul et `Val-Tuned`. **Non en clean pur / blur / resize**, car Ojha profite du raccourci de flou brut (`lap_var = 0.981`) volontairement détruit en Étape 3, et `GenD DINOv2` souffre sur le fold `latent_to_warping` (`val D-EER = 20.67%`). | Tableau transparent Clean + `JPEG q40` + `Blur σ=2` + `Resize 64` + détail par fold (`w2l` vs `l2w`) et par poids `Val-Tuned`. |
| **3. Pourquoi la comparaison avec l'article BIOSIG 2026 était biaisée ?** | L'article évalue des images **upscalées `1024×1024` par GPEN1024** (avec `361` échecs `HyperReenact` retirés) dans 3 régimes incomparables : *intra-dataset* (Exp 2), *cross-dataset externe* (Exp 5, 7, 8, 9, 10, 11, 12) et *zero-shot sans aucun entraînement HQReenact* (`Effort 5.03%`). Nos tests *unseen-generator* intra-HQ sont **plus durs qu'Exp 2** mais **nettement plus faciles qu'Effort ou Exp 5/8/9**. De plus, les expériences **Exp 8 (`HQ→DFF`) et Exp 9 (`HQ→DF40`)** de l'article étaient omises ! | Nouveau classement en **5 niveaux de difficulté** (`Tiers 1 à 5`) dans `s04` et `fig01`, incluant notre **diagonale in-domain Step 2** face à Exp 2 et **tous les chiffres exacts** de l'article (Tables 1–3 & Figs. 4–5). |
| **4. Pourquoi `CAM_bord` reste à `60.3–72.5%` comme en Phase 1 (`55–81%`) ?** | **3 biais de mesure + 1 vraie limite architecturale :** (a) une boîte de `58%` ne couvre que `33.68%` de la surface → une carte **uniforme vaut `66.32%`** (pas 50%) ; (b) `face_crop 1.3×` zoome le visage à `76.9%` → la boîte fixe `58%` classe **`43.15%` du visage lui-même** (front, menton, mâchoire) en « bord » ; (c) Étape 4.2 mélangeait Réel+Faux en `|CAM|` avec normalisation L2 par patch ; (d) **limite réelle** : le LayerNorm-only (`0.034%`) ne modifie pas les poids d'attention `Q/K/V`, donc **CLIP `w2l` L24 (`72.51%`, `C/B = 0.75×`) conserve réellement des coins/bords**, alors que **DINOv2 (`60.3–61.5%`, `C/B = 1.23–1.30×`) est bien centré sur le visage** (×3 meilleur que le `0.40×` de Phase 1). | Refonte complète de `s02` : boîte alignée visage (`76.9%` sur `face_crop 1.3×`), **Ratio de Focus Facial `C/B`** normalisé par l'aire (`1.00×` = uniforme, `0.40×` = Phase 1), cartes signées `coolwarm` (Bleu=VRAI, Rouge=FAUX) séparées Réel/Faux, et réduction à **9 PNG ciblés** au lieu de 29. |
| **5. Comment les scores JPEG progressent-ils si les heatmaps bougent peu ?** | GenD améliore la robustesse non pas en « déplaçant le regard spatial » du ViT, mais en **recalibrant canal par canal les statistiques de normalisation (`γ, β` des LayerNorms)** + `face_crop 1.3×` + augmentations JPEG/flou + fusion CLIP/DINOv2. | Explication détaillée en Section 4.5 + mise à jour de `fig03` avec les courbes de Focus Ratio `C/B`. |

---

## 2. Décodage de l'Opacité du Scoreboard (Étapes 2 → 3 → 4 → 5)

### 2.1 Les 4 défauts qui rendaient l'ancien scoreboard trompeur

1. **Une « moyenne » calculée sur 1 seul générateur sur 6 (ancien Tableau 2.2 & `fig04`) :**
   - En Étapes 3 et 4, seul le protocole `cross_family` a été exécuté :
     - Fold `warping_to_latent` (`w2l`) : entraîné sur 4 attaques warping (`DaGAN, MCNet, MRFA, TPSMM`, `n_train = 5 600`), validé sur `LIA` (`n_val = 300`), testé sur **`HyperReenact`** (`n_test = 300`).
     - Fold `latent_to_warping` (`l2w`) : entraîné sur `HyperReenact` uniquement (`n_train = 1 400`), validé sur `LIA` (`n_val = 300`), testé sur les **4 attaques warping regroupées** (`"DaGAN,MCNet,MRFA,TPSMM"`, `n_test = 1 200`).
   - L'ancien script `s04` filtrait `test_attack == nom_du_générateur` : il ne trouvait donc **que `HyperReenact`**, laissait les 5 autres colonnes à `-`, puis affichait ce seul chiffre dans la colonne **`Mean D-EER (%)`** (`0.67%` GenD CLIP, `1.33%` GenD DINOv2, `0.33%` Ensemble) — donnant l'illusion d'une moyenne globale sur 6 générateurs alors que le tableau 1 affichait `1.25%`, `6.13%` et `1.04%`.
2. **Mélange silencieux de protocoles et courbes cassées dans l'ancienne `fig02` :**
   - `final_degradation_comparison.csv` contient **deux protocoles** pour Step 2 Ojha (`nested_loao` sur 6 folds **et** `cross_family` sur 2 folds), mais un seul (`cross_family`) pour Steps 3 et 4.
   - L'ancienne `fig02` traçait chaque série sans filtrer `protocol`, faisant ainsi la **moyenne artificielle** des deux protocoles pour Ojha (ex. `Ojha CLIP LP` à `jpeg_q40` : `(27.11% + 33.04%) / 2 = 30.08%`) face à GenD/Ensemble en `cross_family` pur. De plus, Steps 2–3 avaient 8 dégradations (`fast`) contre 14 (`full`) pour Step 4, créant des trous `NaN` qui coupaient les lignes.
3. **Asymétrie cachée de prétraitement et d'entraînement :**
   - **Step 2 Ojha** utilise les **images brutes `256×256` sans recadrage ni augmentations** (`face_crop = False`) : le modèle linéaire peut donc exploiter l'arrière-plan et le raccourci de flou natif (`lap_var`, AUC trivial = `0.981` mesuré en Phase 1).
   - **Steps 3–4 GenD** activent **`face_crop = True` (`margin = 1.3×`, supprimant `43.15%` de la bordure externe)** et des **augmentations fortes** (flou gaussien, JPEG, affine, color jitter) : la tâche clean devient volontairement plus difficile, mais le détecteur résiste beaucoup mieux à la compression.
   - À l'intérieur même de `cross_family`, les deux folds ont des conditions très différentes mais étaient moyennés 50/50 sans pondération :
     - `w2l` : `n_train = 5 600` (4 attaques), `880` steps, `logit_scale = 1.0` (fixe), `n_test = 300`.
     - `l2w` : `n_train = 1 400` (`HyperReenact` seul, qui contient encore **`44/700 = 6.29%` de rendus corrompus en bruit gris** en train !), `220` steps, `logit_scale_init = 10.0` (appris à `10.32` pour CLIP et `10.38` pour DINOv2), `n_test = 1 200` (4× plus d'images test que `w2l`).
4. **Effet caché de `Val-Tuned` et expériences absentes :**
   - Sur `latent_to_warping`, `GenD DINOv2` obtient un `val D-EER = 20.67%` sur `LIA` (`val AUROC = 0.8756`). La recherche de poids `Val-Tuned` choisit donc **`w_clip = 1.00, w_dino = 0.00`** (elle supprime complètement DINOv2 → résultats strictement identiques à GenD CLIP seul). Sur `warping_to_latent`, elle choisit `0.50 / 0.50` (identique à l'Ensemble 50/50).
   - Par ailleurs, les expériences suivantes n'ont **pas** été exécutées en Étapes 3–4 : ablation `Setup 3 (LN+CE seul)`, protocoles `nested_loao` et `one_to_five` pour GenD, et entraînement apparié `paired_ffhq` (`skipped_no_ffhq_root`).

### 2.2 Comparaison honnête à protocole strictement identique (`cross_family`, 2 folds)

Tous les chiffres ci-dessous proviennent directement des CSV synchronisés ([ojha_cross_family_results.csv](file:///home/depelley-louis/Documents/MonDrive/sy23/projet/githubrepo/runs/step02_ojha_baselines/results/clip_vit_l14/ojha_cross_family_results.csv), [gend_test_results.csv](file:///home/depelley-louis/Documents/MonDrive/sy23/projet/githubrepo/runs/step03_gend_training/results/clip_vit_l14/cross_family/gend_test_results.csv), [ensemble_degradation_robustness.csv](file:///home/depelley-louis/Documents/MonDrive/sy23/projet/githubrepo/runs/step04_05_final_evaluation/ensemble/ensemble_degradation_robustness.csv)) sur les **exactement mêmes 2 folds** (`w2l` + `l2w`, moyenne des 2 folds, seuil `thr_val` calibré sur `LIA` clean et **figé**) :

| Étape & Méthode | Prétraitement | Clean AUROC | Clean D-EER (%) | Clean Err (%) | **`JPEG q40` D-EER / Err (%)** | **`JPEG q40` FPR (%)** | **`Blur σ=2` Err (%)** | **`Resize 64` Err (%)** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Step 2 — Ojha LP (CLIP)** | Brut `256×256` (sans aug) | `1.0000` | `0.17` | `0.12` | `4.21` / **`33.04`** | **`66.08`** | `10.04` | `2.00` |
| **Step 2 — Ojha kNN-k9 (CLIP)** | Brut `256×256` (sans aug) | `0.9996` | `0.67` | `0.79` | `5.17` / `16.92` | `33.50` | `9.29` | `4.00` |
| **Step 2 — Ojha LP (DINOv2)** | Brut `256×256` (sans aug) | `0.9974` | `1.21` | `2.88` | `9.12` / `9.62` | `13.83` | **`6.62`** | `5.38` |
| **Step 3 — Full GenD (CLIP)** | `face_crop 1.3×` + aug | `0.9987` | `1.25` | `3.38` | `5.88` / `7.79` | `4.75` | `13.08` | `13.17` |
| **Step 3 — Full GenD (DINOv2)** | `face_crop 1.3×` + aug | `0.9792` | `6.13` | `7.58` | `11.63` / `14.12` | `25.67` | `10.96` | `11.75` |
| **Step 4 — Ensemble GenD 50/50** | `face_crop 1.3×` + aug | **`0.9991`** | **`1.04`** | **`2.29`** | **`5.33` / `6.92`** | `7.33` | `9.12` | `9.33` |
| **Step 4 — Ensemble Val-Tuned** | `face_crop 1.3×` + aug | `0.9990` | `1.08` | `2.54` | `6.04` / **`6.79`** | `5.75` | `12.75` | `12.50` |

#### Détail indispensable par fold (`warping_to_latent` vs `latent_to_warping`)

| Fold (`n_train` → `n_test`) | Modèle | Clean D-EER / Err (%) | `JPEG q40` Err / FPR (%) | `Blur σ=2` Err (%) | `Blur σ=3` Err (%) | `Resize 64` Err (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **`w2l` (5600 → 300, test `HyperReenact`)** | Ojha LP (CLIP, brut) | `0.00` / `0.00` | `24.00` / `48.00` | `4.33` | `-` | `1.33` |
| `w2l` | GenD CLIP (`face_crop`) | `0.67` / `4.00` (`FNR 8.00`) | `6.33` / `0.00` | `4.67` | `15.33` | `6.00` |
| `w2l` | GenD DINOv2 (`face_crop`) | `1.33` / `1.33` (`FNR 0.67`) | **`4.00`** / `8.00` | **`2.00`** | `7.67` | **`2.33`** |
| `w2l` | **Ensemble 50/50** | **`0.33`** / `2.33` (`FNR 4.00`) | `4.33` / `2.00` | `4.00` | **`6.67`** | `4.67` |
| **`l2w` (1400 → 1200, test 4 warping)** | Ojha LP (CLIP, brut) | `0.33` / `0.25` | **`42.08` / `84.17`** | `15.75` | `-` | `2.67` |
| `l2w` | GenD CLIP (`face_crop`) | `1.83` / `2.75` | **`9.25`** / `9.50` | `21.50` | `30.83` | `20.33` |
| `l2w` | GenD DINOv2 (`face_crop`) | `10.92` / `13.83` (`FPR 21.50`) | `24.25` / `43.33` | `19.92` | `26.08` | `21.17` |
| `l2w` | **Ensemble 50/50** | **`1.75` / `2.25`** | `9.50` / `12.67` | **`14.25`** | **`23.83`** | **`14.00`** |

**Ce qu'il faut retenir de manière transparente :**
- **Vrai gain n°1 — Résistance au JPEG sous seuil réel figé :** Dès qu'une image est recompressée en `JPEG q40` (situation standard sur les réseaux sociaux), la sonde linéaire gelée `Ojha CLIP LP` **s'effondre** en déploiement (`Err = 33.04%`, `FPR = 66.08%`, jusqu'à **`84.17%` de faux positifs** sur `l2w` !). Son `D-EER` reste à `4.21%` uniquement parce que le D-EER recalibre le seuil *a posteriori* sur le test, ce qui est impossible en production. À l'inverse, **GenD CLIP (`7.79%`)** et **Ensemble 50/50 (`6.92%`, `FPR 7.33%`)** maintiennent un seuil stable.
- **Vrai gain n°2 — Synergie gratuite de l'Ensemble 50/50 :** Sans aucun réentraînement, l'Ensemble `50/50` bat chaque modèle GenD seul sur le Clean (`AUROC 0.9991`, `D-EER 1.04%`, `Err 2.29%`) et sur quasiment toutes les dégradations sévères (`Blur σ=2` : `9.12%` vs `13.08%`/`10.96%`, `Blur σ=3` : `15.25%` vs `18.75%` en `Val-Tuned`, `Resize 64` : `9.33%` vs `13.17%`/`11.75%`). Il surpasse aussi `Val-Tuned` partout dès qu'il y a du flou ou du redimensionnement, car `Val-Tuned` avait jeté DINOv2 sur `l2w`.
- **Limite honnête :** Sur le Clean brut, `Blur σ=2` et `Resize 64` en moyenne `cross_family`, **Ojha LP (DINOv2/CLIP)** reste devant GenD/Ensemble. Deux causes objectives : (1) Ojha travaille sans `face_crop` et exploite les indices bas-niveau non perturbés, et (2) sur `l2w`, GenD s'entraîne sur **1 seul générateur bruyant (`HyperReenact`, `n_train = 1 400`, `220` steps)**, ce qui dégrade fortement la calibration de seuil de `GenD DINOv2` (`FPR 21.5%` en clean, `34–46%` sous flou/resize).

---

## 3. Comparaison Rigoureuse avec l'Article Original HQReenact (`Facereenactment_Dataset.pdf`, BIOSIG 2026)

### 3.1 Pourquoi les chiffres bruts de l'article ne sont PAS directement comparables

L'audit complet des 12 pages de [Facereenactment_Dataset.pdf](file:///home/depelley-louis/Documents/MonDrive/sy23/projet/Facereenactment_Dataset.pdf) (Section 3.1, Table 1, Tables 2–3, Figs. 4–5) révèle **4 écarts structurels majeurs** avec notre protocole :

1. **Résolution et upscaling GPEN1024 :**
   - **Article (Table 1) :** `69 627` images (`34 630` fake + `34 997` bona fide FFHQ), générées en `224×244` puis **upscalées en `1024×1024` via `GPEN1024`** (un réseau de restauration faciale qui lisse ou ré-injecte des textures haute fréquence uniformes).
   - **Notre projet :** Images brutes **`not_upscaled/` en `256×256`** (`dev` = `12 000` images, 0 fuite d'identité source/cible). En Phase 1, l'audit a démontré que les fakes non-upscalés présentent un **écart massif de netteté** (`lap_var` AUC trivial = **`0.981`**, Random Forest sur 4 statistiques simples = **`0.989`**), rendant la séparation clean intra-HQReenact beaucoup plus facile que sur des images restaurées par GPEN1024 ou issues d'autres datasets.
2. **Nettoyage des rendus échoués `HyperReenact` :**
   - **Article (Sec. 3.1 & Table 1) :** Les auteurs ont supprimé **`361` échecs de pose (`6.19%`)** dans `HyperReenact` (`5 471` fakes conservés contre `5 832` pour `DaGAN`).
   - **Notre projet :** Le sous-ensemble `dev` conserve ces fichiers corrompus (images grises/bruitées) : `44/700` (`6.29%`) en train `HyperReenact` et `10/150` (`6.67%`) en test `HyperReenact`.
3. **Régimes d'évaluation incomparables (Intra vs Unseen-Gen vs Cross-Dataset vs Zero-Shot) :**
   - **Exp 2 (Tables 2–3)** : entraîné et testé sur HQReenact avec les **6 générateurs vus** (le plus facile).
   - **Nos tests Unseen-Generator (`LOAO`, `1→5`, `cross_family`)** : générateur(s) test **jamais vus**, mais toujours **à l'intérieur du même domaine HQReenact / FFHQ** → **strictement plus durs qu'Exp 2**, mais **strictement plus faciles que le transfert externe ou le zero-shot**.
   - **Effort (ICML 2025, Fig. 4) & DeiTFake (2026, Fig. 5)** : détecteurs **zero-shot pré-entraînés sur des données externes**, avec **0 image d'entraînement HQReenact** ! Comparer directement notre `0.33%` ou `1.04%` entraîné sur HQReenact au `5.03%` zero-shot d'Effort comme si c'était la même épreuve est méthodologiquement invalide.
   - **Exp 8 & Exp 9 (Tables 2–3, précédemment omises !)** : l'article montre que dès qu'on entraîne sur HQReenact et qu'on teste sur un **autre dataset** (`DFF` ou `DF40`), le D-EER bondit à **`29.08%–48.64%`** ! C'est un résultat fondamental de l'article qui manquait totalement à l'ancien scoreboard.

```mermaid
flowchart LR
    T1["Niveau 1 : Intra-Dataset<br/>6 générateurs vus<br/>Paper Exp 2 : 0.03–1.39%<br/>Notre Diag Step 2 : 0.17–0.56%"]
    T2["Niveau 2 : Unseen-Gen Intra-HQ<br/>Clean 256x256, 0-fuite<br/>(Absent de l'article)<br/>Nos modèles : 0.06–6.13%"]
    T3["Niveau 3 : Unseen-Gen Dégradé<br/>JPEG q40 / Blur σ=2<br/>Raccourcis perturbés<br/>Ensemble 50/50 : 5.33% (Err 6.9%)"]
    T4["Niveau 4 : Externe → HQ & 0-Shot<br/>0 entraînement HQReenact<br/>Exp 5 DF40→HQ : 4.60%<br/>Effort 0-shot : 5.03%"]
    T5["Niveau 5 : HQ → Externe<br/>Test sur DF40 / DFF<br/>Paper Exp 8/9 : 29.08–48.64%<br/>(Non évalué localement)"]
    T1 --> T2 --> T3 --> T4 --> T5
```

### 3.2 Tableau complet aux conditions les plus proches (5 Niveaux — Chiffres exacts de l'article)

Tous les chiffres « Article » ci-dessous sont recopiés **à l'identique** depuis [Facereenactment_Dataset.pdf](file:///home/depelley-louis/Documents/MonDrive/sy23/projet/Facereenactment_Dataset.pdf) (Tables 2–3, pp. 8–9 et Figs. 4–5, pp. 7–8) ; tous les chiffres « Projet » proviennent de nos CSV synchronisés (et du nouveau fichier [final_vs_hqreenact_paper_comparison.csv](file:///home/depelley-louis/Documents/MonDrive/sy23/projet/githubrepo/runs/step04_05_final_evaluation/scoreboard/final_vs_hqreenact_paper_comparison.csv)).

#### Niveau 1 — Intra-Dataset (Générateurs vus — **Comparaison la plus proche avec l'Article Exp 2**)

| Source | Méthode | Backbone | Condition | D-EER (%) | Err (%) | AUROC |
| --- | --- | --- | --- | ---: | ---: | ---: |
| **Article (Tab. 2 Exp 2)** | OpenCLIP + RF (100 / 500 / 1000T) | OpenCLIP | GPEN1024, 6 gens vus | `1.63 / 1.42 / 1.39` | `-` | `-` |
| **Article (Tab. 2 Exp 2)** | **OpenCLIP + SVC** | OpenCLIP | GPEN1024, 6 gens vus | **`0.19`** | `-` | `-` |
| **Article (Tab. 3 Exp 2)** | DINOv2 + RF (100 / 500 / 1000T) | DINOv2 | GPEN1024, 6 gens vus | `0.80 / 0.76 / 0.77` | `-` | `-` |
| **Article (Tab. 3 Exp 2)** | **DINOv2 + SVC** | DINOv2 | GPEN1024, 6 gens vus | **`0.03`** | `-` | `-` |
| **Projet (Step 2 Diagonale `1→5`)** | **Ojha Linear Probe (`train==test`, 6 gens)** | `clip_vit_l14` | `not_upscaled 256`, 0-fuite | **`0.17`** | `0.44` | `0.9999` |
| **Projet (Step 2 Diagonale `1→5`)** | Ojha `cosine_knn_k9` (`train==test`, 6 gens) | `clip_vit_l14` | `not_upscaled 256`, 0-fuite | `0.33` | `0.61` | `1.0000` |
| **Projet (Step 2 Diagonale `1→5`)** | **Ojha Linear Probe (`train==test`, 6 gens)** | `dinov2_vit_l14` | `not_upscaled 256`, 0-fuite | **`0.56`** | `1.00` | `0.9995` |
| **Projet (Step 2 Diagonale `1→5`)** | Ojha `cosine_knn_k9` (`train==test`, 6 gens) | `dinov2_vit_l14` | `not_upscaled 256`, 0-fuite | `2.78` | `3.89` | `0.9916` |

> **Analyse Niveau 1 :** À protocole comparable (*générateur vu*), nos sondes linéaires gelées **reproduisent exactement l'ordre de grandeur de l'article** (`0.17%` vs `0.19%` sur CLIP ; `0.56%` vs `0.03%` sur DINOv2 où la SVC RBF non-linéaire sur GPEN1024 est légèrement plus expressive que notre régression logistique linéaire avec split 0-fuite strict).

#### Niveau 2 — Unseen-Generator Intra-HQReenact (Clean `256×256`, 0-Fuite — **Protocole propre à notre projet, absent de l'article**)

| Source | Méthode | Backbone | Protocole | D-EER (%) | Err (%) | AUROC |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Projet (Step 2) | Ojha Linear Probe / `kNN-k5` | `clip_vit_l14` | `nested_loao` (4→1→1) | `0.28` / `0.06` | `0.33` / `0.72` | `0.9998` / `1.0000` |
| Projet (Step 2) | Ojha Linear Probe / `kNN-k9` | `dinov2_vit_l14` | `nested_loao` (4→1→1) | `0.39` / `3.17` | `1.50` / `3.33` | `0.9991` / `0.9929` |
| Projet (Step 2) | Ojha Linear Probe | `clip` / `dinov2` | `one_to_five` (1→5) | `0.34` / `1.84` | `0.50` / `1.78` | `0.9998` / `0.9976` |
| Projet (Step 2) | Ojha Linear Probe (brut) | `clip` / `dinov2` | `cross_family` (2 folds) | `0.17` / `1.21` | `0.12` / `2.88` | `1.0000` / `0.9974` |
| Projet (Step 3) | Full GenD (`face_crop 1.3×` + aug) | `clip` / `dinov2` | `cross_family` (2 folds) | `1.25` / `6.13` | `3.38` / `7.58` | `0.9987` / `0.9792` |
| Projet (Step 4) | **GenD Ensemble 50/50** (`face_crop`) | `clip+dinov2` | `cross_family` (2 folds) | **`1.04`** | **`2.29`** | **`0.9991`** |

#### Niveau 3 — Unseen-Generator Dégradé (`JPEG q40` / `Blur σ=2`, raccourcis bruts cassés)

| Source | Méthode | Backbone | Dégradation (`cross_family`) | D-EER (%) | **Err figée (%)** | AUROC |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Projet (Step 2) | Ojha LP (brut) | `clip_vit_l14` | `JPEG q40` | `4.21` | **`33.04`** (`FPR 66.08`) | `0.9932` |
| Projet (Step 2) | Ojha LP (brut) | `dinov2_vit_l14` | `JPEG q40` | `9.12` | `9.62` | `0.9787` |
| Projet (Step 3) | Full GenD | `clip` / `dinov2` | `JPEG q40` | `5.88` / `11.63` | `7.79` / `14.12` | `0.9820` / `0.9541` |
| Projet (Step 4) | **GenD Ensemble 50/50** | `clip+dinov2` | **`JPEG q40`** | **`5.33`** | **`6.92`** | **`0.9853`** |
| Projet (Step 4) | **GenD Ensemble 50/50** | `clip+dinov2` | `Blur σ=2` | `7.00` | `9.12` | `0.9797` |

#### Niveau 4 — Cross-Dataset Externe VERS HQReenact & SOTA Zero-Shot (Article Tables 2–3 Exp 5, 7, 10 & Figs. 4–5)

| Source (Article BIOSIG 2026) | Méthode | Backbone | Condition (0 image train HQ) | D-EER (%) |
| --- | --- | --- | --- | ---: |
| **Tab. 2 Exp 5** | `DF40 → HQReenact` OpenCLIP RF (100 / 500 / 1000T) | OpenCLIP | Cross-dataset externe | `12.17 / 11.29 / 11.31` |
| **Tab. 2 Exp 5** | **`DF40 → HQReenact` OpenCLIP + SVC** | OpenCLIP | Cross-dataset externe | **`4.60`** |
| **Tab. 3 Exp 5** | `DF40 → HQReenact` DINOv2 RF (1000T) / SVC | DINOv2 | Cross-dataset externe | `25.48` / `22.73` |
| **Tab. 2 Exp 7** | `DFF → HQReenact` OpenCLIP RF (1000T) / SVC | OpenCLIP | Cross-dataset externe | `12.78` / `14.09` |
| **Tab. 3 Exp 7** | `DFF → HQReenact` DINOv2 RF (1000T) / SVC | DINOv2 | Cross-dataset externe | `35.09` / `45.17` |
| **Tab. 2 Exp 10** | `DF40+DFF → HQReenact` OpenCLIP RF (1000T) / SVC | OpenCLIP | Cross-dataset externe | `10.47` / **`6.53`** |
| **Tab. 3 Exp 10** | `DF40+DFF → HQReenact` DINOv2 RF (1000T) / SVC | DINOv2 | Cross-dataset externe | `28.24` / `29.73` |
| **Fig. 4 (SOTA)** | **`Effort (ICML 2025)`** (`MCNet 4.15`, `DaGAN 4.19`, `HyperReenact 4.24`, `MRFA 5.22`, `TPSMM 5.33`, `LIA 7.07`) | CLIP-SVD | **Zero-shot (0 train HQ)** | **`5.03`** *(note : le texte p. 7 cite `4.19–7.07%` alors que la Fig. 4 affiche `MCNet 4.15%`)* |
| **Fig. 5 (SOTA)** | `DeiTFake (2026)` (`DaGAN 38.24` … `HyperReenact 47.13`) | DeiT | **Zero-shot (0 train HQ)** | `40.85` |

#### Niveau 5 — Cross-Dataset HORS DE HQReenact (Article Tables 2–3 Exp 8, 9, 11, 12 — **Oublié dans l'ancien scoreboard**)

| Source (Article BIOSIG 2026) | Méthode | OpenCLIP RF 1kT / SVC (%) | DINOv2 RF 1kT / SVC (%) | Statut dans notre projet |
| --- | --- | ---: | ---: | --- |
| **Tab. 2–3 Exp 8** | `HQReenact → DFF` | `33.63` / `40.20` | `48.64` / `48.19` | _Non évalué (DFF absent)_ |
| **Tab. 2–3 Exp 9** | `HQReenact → DF40` | `29.14` / **`29.08`** | `38.28` / `38.78` | _Non évalué (DF40 absent)_ |
| **Tab. 2–3 Exp 11** | `DF40+HQReenact → DFF` *(vs Exp 4 `30.31%`)* | `31.91` / **`28.89`** | `45.10` / `41.10` | _Non évalué_ |
| **Tab. 2–3 Exp 12** | `DFF+HQReenact → DF40` *(vs Exp 6 `34.16%`)* | `31.54` / **`28.37`** | `40.78` / `30.49` | _Non évalué_ |

> **Enseignement scientifique majeur :** Dans l'article, OpenCLIP surpasse systématiquement DINOv2 en généralisation hors-domaine (`4.60%` vs `22.73%` en Exp 5 ; `29.08%` vs `38.78%` en Exp 9). Nous retrouvons **exactement la même hiérarchie** dans notre transfert le plus difficile (`latent_to_warping` : GenD CLIP `1.83%` vs GenD DINOv2 `10.92%`). En revanche, nous ne pouvons **pas** prétendre « battre Effort (5.03%) » tant que nos modèles ne sont pas évalués en cross-dataset externe (`HQReenact → DF40/DFF`).

---

## 4. Résolution Complète du Paradoxe des Heatmaps (`CAM_bord` 60–72% vs Phase 1 55–81%)

C'était la contradiction la plus frappante : les scores de robustesse JPEG s'améliorent nettement, mais les heatmaps de l'Étape 4.2 affichent encore `CAM_bord_% = 60.29%–72.51%`, très proche de la bande d'alerte `55%–81%` du diagnostic Phase 1/2. **L'audit complet du code de Phase 1/2 (`08_phase2_heatmaps.py`) et d'Étape 4.2 (`s02_patch_cam_border_diagnostics.py`) résout totalement le paradoxe en 4 causes cumulées — 3 erreurs de métrique/protocole et 1 vraie limite architecturale.**

### 4.1 Cause n°1 — Le piège géométrique : une carte **parfaitement uniforme** vaut `66.32%`, PAS `50%` !

La fonction `border_energy_ratio(heat, center_frac=0.58)` découpe un carré central de côté `0.58 × 224 = 130 px` :
- **Surface du carré central :** `130² / 224² = 16 900 / 50 176 = 33.68%` seulement de l'image.
- **Surface de la zone « bord » :** `100% − 33.68% =` **`66.32%`** de l'image !

Conséquence mathématique immédiate : si un détecteur accorde une importance **parfaitement uniforme** partout, son `CAM_bord_%` vaut **`66.32%`** ! Un score de `60.29%` (DINOv2 `l2w`) ou `61.50%` (DINOv2 `w2l`) est donc **en dessous** de la référence uniforme (il se concentre déjà sur le centre), mais l'ancienne figure `fig03` le colorait dans une bande rouge « Phase 2 Border Overfit (55–81%) » !

Pour comparer honnêtement deux boîtes de tailles différentes, nous introduisons le **Ratio de Focus Facial normalisé par l'aire (`C/B`)** :

$$\text{Focus Ratio } (C/B) = \frac{\text{Énergie moyenne par pixel dans le visage}}{\text{Énergie moyenne par pixel hors du visage}} = \frac{(1 - b) / (1 - u)}{b / u}$$

où $b$ est la fraction d'énergie en bord et $u$ la fraction de surface du bord (`0.6632` pour `58%`).
- **`C/B = 1.00×`** : carte parfaitement uniforme (aucune préférence).
- **`C/B > 1.00×`** : **focus facial** (plus d'énergie par pixel sur le visage que sur le fond).
- **`C/B < 1.00×`** : **sur-apprentissage de bordure** (en Phase 1/2, `83%` de bord pour CLIP Fake et DINOv2 Real correspondait à **`C/B = 0.40×`**, soit 2.5× plus d'énergie par pixel dans le fond que sur le visage !).

### 4.2 Cause n°2 — Le bug du « double zoom » (`face_crop = True, margin = 1.3×` + boîte fixe `58%`)

- En **Phase 1/2**, les images n'étaient **pas recadrées** (`raw 256×256`). La boîte anatomique FFHQ du visage (`_FFHQ_ALIGNED_BOX_NORM`) occupe **`58%`** de la hauteur de l'image : `center_frac = 0.58` correspondait donc bien au visage.
- En **Étape 3/4**, tous les checkpoints GenD utilisent **`face_crop = True` avec `crop_margin = 1.3`** : l'image est d'abord zoomée sur un carré de côté `0.58 × 1.3 = 0.754` du portrait original (ce qui supprime déjà **`43.15%` de l'arrière-plan externe** avant même l'entrée dans le ViT !).
- Dans l'image recadrée qui entre dans le réseau, le visage anatomique n'occupe plus `58%` mais **`0.58 / 0.754 = 76.92%`** de la largeur/hauteur (**`59.17%`** de la surface, référence uniforme = **`40.48%`**).
- Or l'ancien `s02_patch_cam_border_diagnostics.py` continuait d'appliquer un carré fixe de **`58%`** sur cette image déjà zoomée ! Ce carré ne couvrait plus que **`43.73%`** du portrait original (`19.12%` d'aire) : **le front, les sourcils, le menton, la mâchoire, les joues latérales et la jonction visage/cheveux (`43.15%` de la surface du visage !)** étaient comptabilisés comme du « bord » !

```mermaid
flowchart TD
    A["Portrait FFHQ brut 256x256<br/>Visage = 58% (33.7% aire)<br/>Arrière-plan = 66.3% aire"] --> B["face_crop=True (margin 1.3x)<br/>Supprime 43.15% d'arrière-plan externe"]
    B --> C["Image recadrée 224x224 vue par GenD<br/>Vrai visage = 76.9% (59.2% aire)<br/>Uniforme bord visage = 40.5%"]
    C --> D["ANCIEN SCRIPT : boîte fixe 58%<br/>Ne couvre que le nez/yeux (43.7% portrait)<br/>→ 43.15% du VISAGE compté comme BORD !"]
    C --> E["NOUVEAU SCRIPT s02 : boîte alignée 76.9%<br/>+ Ratio normalisé C/B comparable à Phase 1 (0.40x)"]
```

### 4.3 Cause n°3 — 4 différences de calcul entre Phase 1/2 et Étape 4.2

| Élément | Diagnostic Phase 1/2 (`08_phase2_heatmaps.py`) | Ancien Étape 4.2 (`s02` avant refonte) | Effet sur les chiffres |
| --- | --- | --- | --- |
| **Séparation Réel / Faux** | Calculé **séparément** : `CLIP Fake = 83%` (`0.40×`) vs `CLIP Real = 56%` (`1.55×`) ; `DINO Real = 83%` (`0.40×`) vs `DINO Fake = 55%` (`1.61×`) | Moyenné sur **12 Réels + 12 Faux mélangés** en valeur absolue `|CAM|` | Masque l'asymétrie Réel/Faux et empêche de voir quels pixels poussent vers Réel vs Faux. |
| **Normalisation des patchs** | Patchs **non normalisés en L2** (`pat · w`) | **Normalisation L2 de chaque patch** avant projection `pat · (w_fake − w_real)` | Amplifie artificiellement les patchs d'arrière-plan peu activés (petite norme ramenée à `1.0`). |
| **Référence « Frozen Before »** | Vraie sonde linéaire entraînée sur backbone gelé | Tête GenD **greffée sur le backbone gelé** (sans ré-entraîner la tête → `p_fake` décalé à `0.42–0.49`) | Mesure le changement de projection des LayerNorms, pas un vrai modèle gelé calibré. |
| **Métrique `Attn_bord_%`** | Vraie attention multi-têtes (`out.attentions` softmax) | Cosinus `ReLU(cos([CLS], patch))` | N'est **pas** la matrice d'attention softmax (désormais renommée `[CLS]-to-Patch Cosine`). |

### 4.4 Cause n°4 — Ce qui N'EST PAS un bug : la vraie limite architecturale de GenD LN-only

Même en corrigeant la géométrie (`C/B` sur boîte `58%`, qui sous-estime encore le vrai focus sur visage recadré), les données réelles de `patch_cam_per_image.csv` (couche finale `L24`) révèlent un contraste **très net et scientifiquement cohérent** :

| Modèle (`L24`, `GenD After`, boîte `58%` historique) | `CAM_bord` Global (%) | `CAM_bord` **REAL** (`n=12`) | `CAM_bord` **FAKE** (`n=12`) | **Focus `C/B` Global** | **Focus `C/B` REAL / FAKE** | Verdict spatial réel |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Phase 1/2 Diagnostic (pire classe)** | — | `56.0%` (CLIP) / `83.0%` (DINO) | `83.0%` (CLIP) / `55.0%` (DINO) | — | **`0.40×`** (bord sévère) | Sur-apprentissage net de l'arrière-plan |
| **`DINOv2` `latent_to_warping`** | **`60.29%`** | `59.35%` | `61.24%` | **`1.30×`** | `1.35×` / `1.25×` | **Bien centré sur yeux/nez/joues** (×3.2 vs Phase 1) |
| **`DINOv2` `warping_to_latent`** | **`61.50%`** | `61.04%` | `61.95%` | **`1.23×`** | `1.26×` / `1.21×` | **Bien centré sur le visage** (×3.1 vs Phase 1) |
| **`CLIP` `latent_to_warping`** | **`62.68%`** | `63.37%` | `61.98%` | **`1.17×`** | `1.14×` / `1.21×` | **Centré sur le visage** (×2.9 vs Phase 1) |
| **`CLIP` `warping_to_latent`** | **`72.51%`** | `70.84%` | **`74.18%`** | **`0.75×`** | `0.81×` / **`0.69×`** | **Vrai biais périphérique / coins résiduel !** |

**Pourquoi les courbes `Frozen` et `GenD` sont-elles presque collées, et pourquoi `CLIP w2l` garde-t-il `72.51%` ?**
1. **GenD LayerNorm-only ne modifie que `0.034%` des paramètres (`104 450` sur `303 M`) :** seuls les vecteurs 1D `γ` et `β` (qui mettent à l'échelle les canaux *indépendamment pour chaque patch*) sont entraînés. **Zéro poids d'attention (`Q, K, V, proj`) et zéro MLP ne sont modifiés.** Il est donc mathématiquement normal que le routage spatial d'un bloc Transformer reste très proche du backbone pré-entraîné.
2. **Tokens « registres / artefacts de coin » dans CLIP ViT-L/14 :** les grands ViT pré-entraînés sans registres dédiés (Darcet et al., ICLR 2024) stockent de l'information globale dans des patchs de bord/coin à faible texture. Entraîné sur 4 attaques warping (`w2l`) où les cadres/bords de déformation restent partiellement visibles même après `face_crop 1.3×` (et **sans** l'entraînement apparié `paired_ffhq` de Phase 4 Exp A qui forcerait à ignorer le fond), la tête linéaire de `CLIP w2l` continue de lire ces patchs périphériques à la couche `L24` (`74.18%` sur les Fakes).

### 4.5 Réconciliation finale : pourquoi la robustesse JPEG explose-t-elle alors que les heatmaps spatiales changent peu ?

Il n'y a aucune contradiction :
- La fragilité d'`Ojha CLIP LP` sur `JPEG q40` (`Err = 33.04%`, `FPR = 66.08%`) venait d'un **décalage de distribution dans les canaux haute fréquence** (les vraies images recompressées en JPEG ressemblaient soudainement au flou/artefact des fakes aux yeux de la frontière linéaire gelée).
- En ré-ajustant les `LayerNorm` (`γ, β`) sous **augmentations JPEG + flou + `face_crop 1.3×` + perte d'alignement/uniformité L2**, GenD **recalibre les canaux de représentation et la géométrie de l'hypersphère** sans avoir besoin de réécrire les cartes d'attention spatiales. L'Ensemble 50/50 combine ensuite la robustesse sémantique/JPEG de CLIP avec l'ancrage facial géométrique de DINOv2 (`C/B = 1.23–1.30×`).

---

## 5. Modifications Apportées aux Scripts & Plan d'Exécution

### 5.1 Fichiers améliorés dans le dépôt

| Fichier | Améliorations clés livrées |
| --- | --- |
| [eval_cross_generator.yaml](file:///home/depelley-louis/Documents/MonDrive/sy23/projet/githubrepo/configs/eval_cross_generator.yaml) | Ajout exhaustif des chiffres exacts BIOSIG 2026 (Table 1, Tables 2–3 Exp 2/5/7/8/9/10/11/12 RF & SVC, Figs. 4–5), références Phase 1/2 (`0.40×` / `1.55×` / `1.61×`), `adapt_center_frac_to_face_crop: true`, et `curated_attacks: "auto"`. |
| [s02_patch_cam_border_diagnostics.py](file:///home/depelley-louis/Documents/MonDrive/sy23/projet/githubrepo/src/deepfake_gen/step04_05_final_evaluation/s02_patch_cam_border_diagnostics.py) | Boîte alignée visage (`58% → 76.9%` automatique sur `face_crop 1.3×`), **Focus Ratio `C/B`** normalisé par l'aire (`1.00×` uniforme, comparé au `0.40×` Phase 1), métrique pré-L2, lignes séparées `ALL_REAL` & `ALL_FAKE`, heatmaps signées `coolwarm` (Bleu=VRAI, Rouge=FAUX), synthèse globale 4×4 Réel vs Faux, courbe d'évolution en 3 panneaux, et **curation `auto` réduisant les sorties de 29 PNG à 9 PNG pertinents** (`1` courbe + `4` synthèses globales Réel/Faux + `4` overlays cibles *unseen* : `HyperReenact` pour `w2l` et `DaGAN` pour `l2w`). |
| [s01_ensemble_gend_models.py](file:///home/depelley-louis/Documents/MonDrive/sy23/projet/githubrepo/src/deepfake_gen/step04_05_final_evaluation/s01_ensemble_gend_models.py) | Export sans surcoût GPU de `ensemble_per_generator_results.csv` (découpe automatiquement les 4 générateurs de `latent_to_warping` → **5/6 générateurs individuels** au lieu de 1/6). |
| [s04_build_final_cross_generator_scoreboard.py](file:///home/depelley-louis/Documents/MonDrive/sy23/projet/githubrepo/src/deepfake_gen/step04_05_final_evaluation/s04_build_final_cross_generator_scoreboard.py) | Scoreboard refondu : Section 1.1 à protocole identique `cross_family`, Section 2 en **5 Tiers** (avec diagonale in-domain Step 2 vs Exp 2 et Exp 8/9/11/12), Section 2.2 avec colonne `Coverage` et `4-Warp Pooled` (fini la fausse moyenne 1/6), Section 3 isolée par protocole, Section 4 calibrée en `C/B`, et **4 nouvelles figures propres** (`fig01`–`fig04`). |
| [run_step04_05_final_evaluation_pipeline.py](file:///home/depelley-louis/Documents/MonDrive/sy23/projet/githubrepo/src/deepfake_gen/step04_05_final_evaluation/run_step04_05_final_evaluation_pipeline.py) & [04_step04_05_ensemble_patchcam_and_scoreboard_v2.ipynb](file:///home/depelley-louis/Documents/MonDrive/sy23/projet/githubrepo/colab/04_step04_05_ensemble_patchcam_and_scoreboard_v2.ipynb) | Exposition de `PATCH_CAM_CURATED_ATTACKS = "auto"` (`--curated-attacks`) et affichage ciblé de la courbe + synthèses globales signées + overlays curés. |
| [test_step04_05_final_evaluation.py](file:///home/depelley-louis/Documents/MonDrive/sy23/projet/githubrepo/tests/test_step04_05_final_evaluation.py) | Nouveaux tests unitaires vérifiant `C/B`, adaptation `1.3×`, curation `auto` (exactement 3 PNG par checkpoint), `ensemble_per_generator_results.csv`, Tiers 1–5 et couverture partielle (`38 passed, 0 warning`). |

### 5.2 Ce qui est déjà régénéré localement vs ce qui nécessite 1 passage rapide sur Colab Pro GPU

- **Déjà régénéré et vérifié localement sur CPU (`0` GPU requis) :**
  - [final_master_scoreboard.md](file:///home/depelley-louis/Documents/MonDrive/sy23/projet/githubrepo/runs/step04_05_final_evaluation/scoreboard/final_master_scoreboard.md)
  - [final_master_scoreboard.csv](file:///home/depelley-louis/Documents/MonDrive/sy23/projet/githubrepo/runs/step04_05_final_evaluation/scoreboard/final_master_scoreboard.csv), [final_vs_hqreenact_paper_comparison.csv](file:///home/depelley-louis/Documents/MonDrive/sy23/projet/githubrepo/runs/step04_05_final_evaluation/scoreboard/final_vs_hqreenact_paper_comparison.csv), [final_degradation_comparison.csv](file:///home/depelley-louis/Documents/MonDrive/sy23/projet/githubrepo/runs/step04_05_final_evaluation/scoreboard/final_degradation_comparison.csv)
  - Les 4 figures propres : [fig01](file:///home/depelley-louis/Documents/MonDrive/sy23/projet/githubrepo/runs/step04_05_final_evaluation/scoreboard/fig01_cross_generator_comparison.png), [fig02](file:///home/depelley-louis/Documents/MonDrive/sy23/projet/githubrepo/runs/step04_05_final_evaluation/scoreboard/fig02_degradation_robustness_curves.png), [fig03](file:///home/depelley-louis/Documents/MonDrive/sy23/projet/githubrepo/runs/step04_05_final_evaluation/scoreboard/fig03_patch_cam_layer_evolution_border_energy.png), [fig04](file:///home/depelley-louis/Documents/MonDrive/sy23/projet/githubrepo/runs/step04_05_final_evaluation/scoreboard/fig04_per_generator_eer_vs_hqreenact_paper.png).
- **Pour obtenir sur GPU les 9 nouvelles heatmaps signées (boîte `76.9%` + `C/B` exact + séparation Réel/Faux) et la décomposition 5/6 générateurs de `cross_family` (~2–4 min sur Colab Pro L4) :**
  1. Ouvrir [colab/04_step04_05_ensemble_patchcam_and_scoreboard_v2.ipynb](file:///home/depelley-louis/Documents/MonDrive/sy23/projet/githubrepo/colab/04_step04_05_ensemble_patchcam_and_scoreboard_v2.ipynb) (après `git push` ou avec `CODE_SOURCE = "drive"`).
  2. Nettoyer les anciens 29 PNG si souhaité (`rm -f "$DRIVE_PROJECT_DIR/runs/step04_05_final_evaluation/patch_cam/"*.png`), puis exécuter les cellules 1 à 5 (`PATCH_CAM_CURATED_ATTACKS = "auto"` est déjà activé par défaut).
  3. Le pipeline produira automatiquement les **9 PNG curés**, `ensemble_per_generator_results.csv` (qui enrichira automatiquement le Tableau 2.2 et `fig04` à 5/6 générateurs), et mettra à jour `final_master_scoreboard.md` sur Google Drive.
