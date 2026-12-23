# Briefing Complet du Projet — Détection de Deepfakes (*Face Reenactment* / HQReenact)

> **Usage de ce document :** Ce fichier synthétise l'état exact, complet et vérifié du projet au **stade actuel (fin de Phase 2)**. Il est conçu pour être fourni directement comme contexte à un LLM afin de **combiner ce projet existant avec un article de recherche externe** proposant une nouvelle idée ou méthode de détection de deepfakes.
>
> **Note pour le LLM destinataire :** Tous les chemins, structures de tenseurs, résultats numériques et limites décrits ci-dessous proviennent directement du code source et des CSV générés dans ce dépôt. Avant de proposer une intégration avec le papier fourni par l'utilisateur, respectez impérativement les constats diagnostiques de la **Section 4** et les contraintes/points d'accroche des **Sections 5 et 7** (en particulier : le jeu `HQReenact` intra-dataset sature déjà à `AUC = 1.000` à cause de biais de pipeline/bords ; tout apport du papier doit être conçu et évalué sur des régimes qui ne saturent pas).

---

## 1. Résumé exécutif & problématique scientifique

### 1.1 Contexte général
Projet universitaire (UE SY23) de **classification binaire Réel (*bona fide*, label `0`) vs Faux (*face reenactment*, label `1`)**, inspiré de l'article de référence sur **HQReenact**.

### 1.2 Le problème scientifique de départ (constaté dans l'article de référence)
- En **intra-dataset** sur `HQReenact`, des extracteurs fondation gelés (**OpenCLIP**, **DINOv2**) suivis d'un classifieur simple (`SVC`, `RandomForest`, `LogReg`) obtiennent des scores quasi parfaits (**D-EER de `0,03 %` à `1,9 %`**).
- En **cross-dataset** (`HQReenact → DF40` ou `HQReenact → DFF`), les performances s'effondrent (**D-EER de `30 %` à `48 %`**, proche du hasard).
- **Hypothèse centrale du projet :** les modèles apprennent des **raccourcis statistiques (*shortcuts*)** propres au pipeline de création de `HQReenact` (différences de netteté, de spectre haute fréquence, de contraste, ou de bords/fond entre les vrais FFHQ et les faux générés en 256×256 ou upscalés par GPEN1024), plutôt que de véritables traces généralisables de manipulation faciale.

### 1.3 Philosophie adoptée jusqu'ici
Plutôt que d'entraîner à l'aveugle un gros réseau de neurones de bout en bout, le projet suit une démarche **incrémentale, diagnostique et frugale** :
1. **Phase 0 (Audit)** : mesurer si un classifieur trivial (netteté, contraste, FFT) sépare déjà vrais et faux.
2. **Phase 1 (Sous-échantillon & cache d'embeddings)** : extraire **une seule fois** les embeddings multi-couches de backbones ViT gelés (`CLIP ViT-B/16`, `DINOv2-small`) et les stocker sur disque (`.npy`).
3. **Phase 2 (Baselines & diagnostic approfondi — TERMINÉE)** : probing couche par couche, évaluation par attaque, **Leave-One-Attack-Out (LOAO)**, visualisations **UMAP/t-SNE**, expérience de neutralisation de raccourci (**vrais appariés**), et **heatmaps d'attention / Patch-CAM**.
4. **Phases 3 & 4 (NON COMMENCÉES — C'est ici que la nouvelle idée du papier peut s'insérer)** : amélioration du détecteur (représentations, apprentissage/adaptation, réduction des biais) puis validation **cross-dataset** (`DF40`, `DFF`).

---

## 2. État actuel du dépôt, des données et de l'environnement

### 2.1 Arborescence du dépôt
Racine du dépôt Git : `githubrepo/`

```text
githubrepo/
├── README.md
├── data/                                    # Données brutes complètes (~70 000 images HQReenact, 256x256 PNG)
│   ├── datasetfake256/not_upscaled/         # 6 dossiers d'attaques : dagan, hyperreenact, lia, mcnet, mrfa, tpsmm
│   └── real_256/                            # 6 dossiers de vrais : DaGAN, Hyperreenact, LIA, MCNET, MRFA, TPSMM
├── docs/
│   ├── Rapport_Synthese_Phase0_1_2.md       # Rapport détaillé des Phases 0–2 (rédigé avant fin de 07 & 08)
│   └── RESUME_PROJET_POUR_LLM.md            # Ce document (état complet et à jour)
├── notebooks/
│   ├── plan.txt                             # Plan de travail initial (Phases 0 à 4)
│   ├── Colab_Phase0_1_2_Pipeline.ipynb      # Notebook Colab (utilise data/ complet)
│   ├── Colab_ExportSubset_Pipeline.ipynb    # Notebook Colab autonome (utilise uniquement export_subset/)
│   └── résultats_de_Colab_ExportSubset_Pipeline.ipynb
└── src/pyscriptphase1and2/                  # Cœur du code Python, caches et résultats
    ├── config.py                            # Configuration unique (chemins, datasets, couches, grille C)
    ├── common.py                            # Catalogue, split MD5 par sujet, métriques, chargement memmap, classifieurs
    ├── requirements.txt                     # Dépendances Python
    ├── 00_audit.py                          # Phase 0 : stats bas-niveau, FFT, classifieur trivial
    ├── 01_make_subset.py                    # Phase 1a : génération du sous-échantillon 6 000 images
    ├── 01b_export_subset.py                 # Export portable du sous-échantillon -> export_subset/
    ├── 02_extract_embeddings.py             # Phase 1b : extraction multi-couches CLIP / DINOv2 (CPU/CUDA, reprise)
    ├── 03_sanity_check.py                   # Phase 1c : vérification NaN/zéros + mini-probing
    ├── 04_phase2_baselines.py               # Phase 2a : LogReg, LinearSVC, RBF-SVC + probing couches (intra/cross)
    ├── 05_phase2_attacks_loao.py            # Phase 2b : par attaque + Leave-One-Attack-Out (LOAO) + LOAO par couche
    ├── 06_phase2_umap.py                    # Phase 2c : projections 2D UMAP / t-SNE + scores de silhouette
    ├── 07_phase2_paired_reals.py            # Phase 2d : génération & évaluation des « vrais appariés » (4 régimes + LOAO)
    ├── 08_phase2_heatmaps.py                # Phase 2e : cartes d'attention [CLS], Patch-CAM, netteté locale, occlusion RF
    ├── run_phase2.py                        # Orchestrateur 04 -> 05 -> 06 -> 07
    ├── subset_manifest.csv                  # Manifeste actif des 6 000 images (⚠️ chemins Colab Drive actuels)
    ├── export_subset/                       # Copie autonome des 6 000 images (train/val/test + manifest.csv relatif)
    ├── cache/                               # Embeddings .npy déjà extraits + dossier paired_reals/
    └── results/                             # Tous les CSV et figures PNG des Phases 0, 1 et 2 (dont heatmaps/)
```

### 2.2 Jeu de données utilisé (`HQReenact` — version `not_upscaled` 256×256)
- **Important :** Les images faux utilisées dans le projet proviennent de `datasetfake256/not_upscaled/` (**avant** l'étape d'upscaling GPEN1024 de l'article), face aux vrais de `real_256/`. Toutes les images sont des **PNG RGB 256×256**.
- **Volume complet dans `data/` (`audit_sources.csv`) :** 69 988 images au total :
  - **6 générateurs faux** (~5 832 images chacun, total 34 991 faux) :
    - **Famille *warping* / points clés / flot optique (5 méthodes) :** `DaGAN` (5 832), `LIA` (5 833), `MCNet` (5 831), `MRFA` (5 832), `TPSMM` (5 831).
    - **Famille *latente* / inversion StyleGAN2 (1 méthode) :** `HyperReenact` (5 832) — **comportement très atypique**.
  - **6 dossiers de vrais associés** (`real_dagan`, `real_hyperreenact`, `real_lia`, `real_mcnet`, `real_mrfa`, `real_tpsmm`, ~5 833 images chacun, total 34 997 vrais).
- **Sous-échantillon de travail (`subset_manifest.csv` et `export_subset/`) :**
  - **6 000 images** strictement équilibrées : **500 faux par attaque** (3 000 faux) + **500 vrais par source** (3 000 vrais).
  - **Splits 70 / 15 / 15** déterministes (`SEED = 42`, hachage MD5 de `group`) :
    - `train` : **4 200** (2 100 vrais + 2 100 faux, soit 350/attaque)
    - `val` : **900** (450 vrais + 450 faux, soit 75/attaque)
    - `test` : **900** (450 vrais + 450 faux, soit 75/attaque)
- **Datasets externes (`DF40`, `DFF`) :** Déclarés dans `config.py` (`enabled: False`), supportés nativement par `04_phase2_baselines.py` et `06_phase2_umap.py`, mais **pas encore téléchargés dans `data/`**.

### 2.3 Contraintes matérielles & pièges techniques à connaître
1. **Matériel hybride :**
   - Machine locale : **Linux, CPU uniquement (aucun GPU CUDA)**, ~8 Go de RAM visés au design.
   - Calculs lourds (extraction d'embeddings, éventuel fine-tuning) : **Google Colab GPU (T4 gratuit)** via `export_subset/` monté sur Google Drive.
2. **Chemins dans `subset_manifest.csv` :**
   - `subset_manifest.csv` contient actuellement des chemins Google Colab (`/content/drive/Othercomputers/.../export_subset/...`).
   - Les scripts qui lisent uniquement `cache/*.npy` ne sont pas gênés, mais tout script ouvrant les images brutes doit utiliser un résolveur de chemin vers `export_subset/<split>/<real|fake>/<attack>/<filename>` (comme `resolve_image_path()` dans `08_phase2_heatmaps.py`) ou `export_subset/manifest.csv` (chemins relatifs).
3. **Environnement virtuel :** Le dossier `src/pyscriptphase1and2/venv/` présent sur disque est un venv Windows synchronisé via Drive (`Lib/`, `Scripts/`), inutilisable tel quel sous Linux (recréer un venv Linux si besoin d'exécuter localement).
4. **Hygiène du split par sujet (`group_regex = None`) :**
   - Les vrais ont des noms de type `19557.png` et les faux de type `67997_to_65714.png` (`source_to_target`). Comme `group_regex = None`, le groupe est le nom de fichier complet.
   - Vérification effectuée sur les 6 000 images : sur 8 750 identifiants FFHQ bruts distincts, **120 (1,4 %)** apparaissent dans plus d'un split (faible fuite résiduelle d'identité, bonne à connaître si l'on veut un split 100 % disjoint par identité source ET cible).

---

## 3. Inventaire technique des caches & briques réutilisables

### 3.1 Caches d'embeddings déjà calculés (`src/pyscriptphase1and2/cache/`)
Tous les embeddings ont été extraits en **224×224 bicubique**, avec la normalisation propre à chaque modèle (`CLIP_MEAN/STD` pour CLIP, `ImageNet MEAN/STD` pour DINOv2), sur **5 couches (`4, 6, 8, 10, 12`)** et **2 poolings (`[CLS]` à l'indice 0, `patch_moy` = moyenne des patchs spatiaux à l'indice 1)** :

| Fichier | Tenseur `(N, L, 2, D)` | Dtype | Contenu |
| :--- | :---: | :---: | :--- |
| `clip_feats.npy` | `(6000, 5, 2, 768)` | `float16` | `openai/clip-vit-base-patch16` sur `subset_manifest.csv` (0 échec) |
| `clip_paired_real_feats.npy` | `(3000, 5, 2, 768)` | `float16` | Même modèle sur les 3 000 vrais appariés (`cache/paired_reals/`) |
| `dino-s_feats.npy` | `(6000, 5, 2, 384)` | `float16` | `facebook/dinov2-small` sur `subset_manifest.csv` (0 échec) |
| `dino-s_paired_real_feats.npy` | `(3000, 5, 2, 384)` | `float16` | Même modèle sur les 3 000 vrais appariés (`cache/paired_reals/`) |
| `paired_reals/` | 3 000 PNG + `calibration.json` | PNG | Vrais appariés auto-calibrés sur `train` (`blur_sigma=0.7`, `target_lap_var=66.16`, `mean=107.53±25.02`, `std=45.22±11.21`) |

> `02_extract_embeddings.py` supporte déjà aussi `dino-b` (`facebook/dinov2-base`, dim 768), non encore extrait.

### 3.2 API partagée (`common.py`)
- `load_cached_embeddings(model_name, layers=None)` → `(man_df, X_float32, layers_list, prog_dict)`
- `compute_metrics(y_true, scores, fixed_threshold=None)` → retourne :
  - `AUC` (ROC-AUC, indépendante du seuil)
  - `EER_%` (Equal Error Rate = D-EER, seuil optimisé a posteriori sur le jeu évalué)
  - `Err_thr_val_%`, `FPR_thr_val_%`, `FNR_thr_val_%` (taux d'erreur au **seuil fixe calibré à l'EER sur `val`** — métrique la plus réaliste)
  - `Err_thr0_%` (erreur au seuil fixe `0.0`)
- `make_classifier(clf_name, C)` et `fit_select_C(...)` : `StandardScaler` + `logreg` (`LogisticRegression` L2) / `svc_linear` (`LinearSVC`) / `svc_rbf` (`SVC(kernel='rbf')`), avec sélection de `C ∈ {0.01, 0.1, 1.0, 10.0}` sur `val`.

---

## 4. Résultats complets obtenus (Phases 0, 1 et 2a–2e)

### 4.1 Phase 0 — Audit (`00_audit.py`) : raccourci bas-niveau massif

#### Statistiques moyennes par source (`results/audit_summary.csv`, 200 images/source)
| Source | Classe | Poids (ko) | Luminance (`mean`) | Contraste (`std`) | Netteté (`lap_var`) | Énergie HF (`hf_ratio`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `DaGAN` | Faux | 105.4 | 100.5 | 44.0 | **96.1** | 0.0066 |
| **`HyperReenact`** | **Faux** | **87.8** | 105.8 | 42.1 | **206.5** | **0.0498** *(4× les vrais !)* |
| **`LIA`** | **Faux** | **121.4** | 110.3 | **50.4** | **112.2** | 0.0058 |
| `MCNet` | Faux | 105.6 | 104.2 | 45.0 | **52.3** | 0.0041 |
| `MRFA` | Faux | 102.3 | 108.2 | 48.2 | **63.8** | 0.0046 |
| `TPSMM` | Faux | 110.6 | 105.1 | 45.8 | **87.8** | 0.0055 |
| **`real_*` (6 dossiers)** | **Vrai** | 105.7–108.1 | 111.7–117.9 | **57.1–59.2** | **472.5–543.4** | **0.0121–0.0133** |

#### Classifieur trivial sans aucun réseau profond (`results/audit_trivial_auc.csv`)
| Feature / Modèle trivial | AUC (`HQReenact`) |
| :--- | :---: |
| Taille native (`native_w`, `native_h`) | `0.500` |
| Poids du fichier (`file_kb`) | `0.529` |
| Luminance seule (`mean`) | `0.598` |
| Contraste seul (`std`) | `0.789` |
| Ratio haute fréquence seul (`hf_ratio`) | **`0.924`** |
| **Netteté seule (`lap_var`)** | **`0.981`** |
| **Forêt aléatoire (4 stats gris 224×224)** | **`0.989`** |
| **Forêt aléatoire (contenu + métadonnées)** | **`0.998`** |

**Conclusion Phase 0 :** Les vrais bruts (`real_256`) sont ~5× plus nets et nettement plus contrastés que les faux `not_upscaled`, avec 5× à 10× plus d'énergie spectrale aux hautes fréquences radiales (sauf `HyperReenact`, qui produit de forts artefacts HF typiques de StyleGAN2). Un seul scalaire (`lap_var`) classe déjà à `98,1 %` d'AUC.

---

### 4.2 Phase 2a — Baselines & Probing couche par couche (`04_phase2_baselines.py`)
- **Saturation complète dès la couche 4 :** `CLIP` et `DINOv2-s` atteignent tous deux **`AUC_test = 1.0000`, `EER_test = 0.000%`, `Err_thr_val = 0.0%–0.222%`** dès `L4 CLS` avec `logreg`, `svc_linear` et `svc_rbf` (`phase2_baselines_summary.csv`).
- **Seule dégradation visible en intra-dataset :** `CLIP L12 patch_moy` (`EER = 1.11%–1.78%`, `Err_thr_val = 1.11%–1.89%`), alors que `DINOv2-s` reste sous `0.44%` même en `L12 patch_moy`.
- **Interprétation :** La perfection dès la couche 4 (très basse/texturale) confirme que l'intra-dataset `HQReenact` est trop facile et ne permet pas d'évaluer la vraie généralisation.

---

### 4.3 Phase 2b — Leave-One-Attack-Out (`05_phase2_attacks_loao.py`) : les vraies failles

Entraînement sur 5 attaques, calibration du seuil sur `val` (sans l'attaque exclue), test sur l'attaque exclue (`75` faux vs `450` vrais) :

#### LOAO en couche 12 `CLS` (`phase2_loao_clip.csv` & `phase2_loao_dino-s.csv`)
| Modèle | Classifieur | Attaque exclue | `AUC` | `EER_%` | `Err_thr_val_%` | **`FNR_thr_val_%` (faux ratés)** |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `clip` | `logreg` | `DaGAN` / `MCNet` / `TPSMM` | `1.0000` | `0.000%` | `0.000%` | `0.00%` |
| `clip` | `logreg` | **`HyperReenact`** | `1.0000` | `0.000%` | `1.714%` | **`12.00%`** |
| `clip` | `logreg` | **`LIA`** | `1.0000` | `0.000%` | `1.905%` | **`13.33%`** |
| `clip` | `svc_linear` | **`LIA`** | `1.0000` | `0.000%` | `2.095%` | **`14.67%`** |
| `dino-s` | `logreg` | `HyperReenact` / `LIA` | `1.0000` / `0.9999` | `0.000%` / `0.111%` | `0.190%` / `0.571%` | `0.00%` / `2.67%` |
| `dino-s` | `svc_linear` | **`HyperReenact`** | `0.9999` | `1.000%` | `1.714%` | **`12.00%`** |
| `dino-s` | `svc_rbf` | **`HyperReenact`** | **`0.9961`** | **`2.333%`** | `1.714%` | **`12.00%`** |

#### LOAO couche par couche (`phase2_loao_layers_*.csv`, `logreg`)
- **Couche 4 fragile sur `HyperReenact` :** `EER = 9.44%` (`CLIP L4 CLS`), `11.56%` (`DINO-s L4 CLS`), `6.00%` (`DINO-s L4/L6/L8 patch_moy`, `AUC = 0.880–0.912`).
- **Fort *threshold shift* sur `LIA` aux couches intermédiaires :** en `L8 CLS`, même avec `AUC = 1.000`, `FNR_thr_val_%` monte à **`40.0%` (CLIP)** et **`29.3%` (DINO-s)** !
- **Profils de profondeur complémentaires entre backbones :**
  - **CLIP :** meilleur en **couche 6** (`EER = 0.0%` sur toutes les attaques, `FNR = 0.0%` sur `LIA` en `L6 CLS`), puis **se dégrade en couche 12 `patch_moy`** (`EER = 1.0%–4.0%`).
  - **DINOv2-s :** meilleur en **couche 10** (`AUC = 1.000`, `EER = 0.0%`, `FNR = 0.0%` sur `HyperReenact` pour `CLS` et `patch_moy`).
- **Sur-apprentissage du noyau RBF :** `svc_rbf` est le moins bon en LOAO sur `HyperReenact` car il referme sa frontière autour des clusters vus ; un classifieur linéaire fortement régularisé (`logreg`) généralise mieux.

---

### 4.4 Phase 2c — Géométrie 2D UMAP / t-SNE (`06_phase2_umap.py`)
- **Chute du score de silhouette (label) avec la profondeur :**
  - `CLIP` : `0.506` (`L6`) → `0.358` (`L12`).
  - `DINOv2-s` : `0.562` (`L6`) → `0.248` (`L12`).
  - En `L6`, vrais et faux forment deux masses séparées par un grand vide (signature géométrique du biais bas-niveau). En `L12`, l'espace se réorganise par sémantique faciale.
- **Îlots d'attaques isolés :** `HyperReenact` forme un cluster totalement détaché sur toutes les projections, et `LIA` forme un second îlot proche de la frontière des vrais — expliquant mécaniquement les résultats LOAO.
- **Splits homogènes :** `train`, `val` et `test` sont parfaitement mélangés dans chaque cluster.

---

### 4.5 Phase 2d — Vrais simples vs Vrais appariés (`07_phase2_paired_reals.py`) — Résultats complets

Les 3 000 vrais appariés ont été générés (flou gaussien `sigma ≈ 0.7 ± 15%` + recalibrage affine luminance/contraste calibré uniquement sur le `train` des faux), et leurs embeddings `CLIP` et `DINOv2-s` ont été extraits sur Colab GPU.

#### 1. Contrôle trivial (`results/phase2_paired_trivial_check.csv`)
| Mesure triviale | AUC (`vrais_simples`) | AUC (`vrais_apparies`) | Effet |
| :--- | :---: | :---: | :--- |
| Netteté (`lap_var`) | `0.988` | **`0.575`** | Raccourci de netteté quasi neutralisé (`-0.413`) |
| Énergie HF (`hf_ratio`) | `0.952` | **`0.711`** | Réduit (`-0.241`), mais signal spectral résiduel |
| Contraste (`std`) | `0.784` | `0.644` | Réduit (`-0.140`) |
| Forêt aléatoire (4 stats gris) | `0.987` | **`0.788`** | **Biais résiduel non nul** (flou gaussien unique ≠ spectre hétérogène des 6 attaques) |

#### 2. Résultats sur embeddings ViT (`phase2_paired_comparison_*.csv` & `phase2_paired_loao_*.csv`)
- **Constat surprenant et crucial :**
  - Pour **`CLIP CLS` (L4–L12)** et **`DINOv2-s` (`CLS` et `patch_moy`, L4–L12)**, les scores **ne s'effondrent PAS** sur `vrais_apparies` : `simple→apparié` et `apparié→apparié` restent à **`AUC = 1.000`, `EER = 0.0%–0.33%`** !
  - **Seul `CLIP patch_moy` (couches hautes L8, L10, L12) accuse une chute nette en `simple→apparié`** (preuve qu'il s'appuyait partiellement sur la netteté locale) :
    - `CLIP L8 patch_moy` (`logreg`) : `EER` `0.222% → 1.333%`, `FPR_thr_val` `0.0% → 3.556%`, `Err_thr_val` `0.333% → 2.111%`.
    - `CLIP L10 patch_moy` (`logreg`) : `EER` `0.111% → 1.000%`, `FPR_thr_val` `0.0% → 5.333%`, `Err_thr_val` `0.333% → 3.000%`.
    - `CLIP L12 patch_moy` (`logreg`) : `EER` `1.556% → 4.222%`, `FPR_thr_val` `1.556% → 9.333%`, `Err_thr_val` `1.111% → 5.000%`.
  - **En LOAO (`L12 CLS`) sur `vrais_apparies` :** les performances restent très proches de `vrais_simples` (`CLIP logreg` : `Err_thr_val = 1.71%` sur `HyperReenact`, `2.29%` sur `LIA` ; `DINO-s svc_rbf` sur `HyperReenact` se dégrade de `EER = 2.33% → 3.89%`).
- **Pourquoi les ViT saturent-ils encore à ~100 % malgré la neutralisation de `lap_var` ?** La réponse est donnée par la Phase 2e ci-dessous !

---

### 4.6 Phase 2e — Heatmaps, Attention `[CLS]` & Patch-CAM (`08_phase2_heatmaps.py`) — Découverte majeure

`08_phase2_heatmaps.py` a mesuré la part (%) de l'énergie d'activation discriminative (Patch-CAM du probe linéaire) située en **PÉRIPHÉRIE / BORDS / FOND** (`CAM_bord_%`, hors de la boîte centrale du visage de `58% × 58%`) sur 10 figures diagnostiques (`results/heatmaps/index_heatmaps.csv`) :

| Image testée | Classe / Attaque | `P_trivial` | `CLIP P_L12` | **`CLIP CAM_bord L4 / L12`** | `DINO P_L12` | **`DINO CAM_bord L4 / L12`** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `60078.png` | Vrai typique (`real_dagan`) | `0.020` | `0.001` | `61.8% / 55.9%` | `0.015` | **`72.7% / 77.5%`** |
| `46349.png` | Vrai doux (`real_tpsmm`, `lap_var=175`) | **`0.835`** *(piégé!)* | `0.029` | `55.9% / 62.4%` | `0.003` | **`67.4% / 74.7%`** |
| `08100_to_01467.png` | Faux `HyperReenact` (difficile) | `0.995` | `0.982` | `68.5% / 64.9%` | `0.999` | `55.1% / 55.9%` |
| `51625_to_29577.png` | Faux `LIA` (difficile) | `0.995` | `0.927` | `68.9% / 71.5%` | `0.972` | `55.6% / 58.1%` |
| `38918_to_04145.png` | Faux `DaGAN` | `1.000` | `1.000` | `67.7% /` **`80.4%`** | `1.000` | `53.4% / 55.6%` |
| `61345_to_08395.png` | Faux `MCNet` | `1.000` | `1.000` | `71.7% /` **`81.2%`** | `1.000` | `53.7% / 61.0%` |
| `69301_to_34499.png` | Faux `MRFA` | `0.965` | `1.000` | `71.7% /` **`80.4%`** | `1.000` | `57.0% / 57.4%` |
| `21968_to_35701.png` | Faux `TPSMM` | `1.000` | `1.000` | `68.3% /` **`74.4%`** | `1.000` | `54.2% / 56.5%` |

**Double enseignement capital de la Phase 2e :**
1. **Les ViT ne se réduisent pas au seul flou global** : sur le *vrai doux* (`46349.png`, `lap_var=175.5`), le classifieur trivial se trompe (`P_trivial = 0.835`), alors que CLIP (`0.029`) et DINOv2-s (`0.003`) le classent correctement vrai.
2. **MAIS les modèles s'appuient massivement sur le FOND et les BORDS (`55 %` à `81 %` de l'énergie Patch-CAM hors du visage central !)** :
   - En *face reenactment* 256×256 (`DaGAN`, `MCNet`, `MRFA`, `TPSMM`, `LIA`), le générateur ré-encode ou déforme **l'arrière-plan et les bordures**, laissant des artefacts de fond/cadre/ré-échantillonnage très faciles à détecter pour CLIP (`74–81 %` sur les bords en L12) et DINOv2-s (`73–78 %` sur les bords des vrais).
   - **C'est probablement la cause principale de la saturation persistante à `100 %` sur `HQReenact` (même après flou gaussien `paired_reals`) ET du risque d'effondrement en cross-dataset (`DF40`/`DFF`) !**

---

## 5. Synthèse : Ce qui est acquis vs ce qui bloque encore

### Ce qui est acquis et fonctionnel
1. **Infrastructure propre, modulaire et reproductible** : scripts `00` à `08`, `common.py`, `config.py`, `export_subset/` autonome et notebooks Colab GPU opérationnels.
2. **Caches prêts à l'emploi** : 6 000 embeddings + 3 000 embeddings vrais appariés pour `CLIP ViT-B/16` et `DINOv2-small` sur 5 couches (`4, 6, 8, 10, 12`) × 2 poolings (`CLS`, `patch_moy`).
3. **Diagnostic scientifique complet** : raccourci netteté/HF quantifié (`lap_var` AUC `0.981`), biais spatial fond/bords mis en évidence (`55–81 %` d'énergie Patch-CAM en périphérie), attaques difficiles isolées (`HyperReenact` StyleGAN2 et `LIA`), complémentarité de profondeur prouvée (`CLIP L6` vs `DINOv2-s L10`), et fragilité du seuil fixe démontrée (`FNR = 12–40 %` en LOAO malgré `AUC = 1.0`).

### Les 5 verrous ouverts (où un nouveau papier peut créer un vrai gain !)
1. **Saturation d'évaluation sur `HQReenact` :** même avec `paired_reals` (flou gaussien + contraste), l'intra-dataset reste à `AUC = 1.000`. Il manque des bancs d'évaluation **discriminants** (cross-dataset `DF40`/`DFF`, robustesse aux post-traitements JPEG/flou/resize, splits plus durs comme *1-attaque→5-attaques* ou *warping ↔ StyleGAN2*, ou masquage du fond).
2. **Dépendance au fond et aux bords (`55–81 %` d'énergie périphérique) :** les représentations gelées actuelles exploitent fortement les bordures/l'arrière-plan au lieu de se concentrer sur les incohérences faciales intrinsèques.
3. **Décalage de seuil sur générateurs inconnus (`12–40 %` de FNR en LOAO)** : même quand le rangement ROC est bon, le seuil fixe ne transfère pas aux attaques de famille différente (`HyperReenact`, `LIA`).
4. **Appariement bas-niveau encore partiel (`RF = 0.788`, `hf_ratio = 0.711`)** : un simple flou gaussien ne reproduit ni les artefacts de ré-échantillonnage/compression, ni l'hétérogénéité spectrale entre générateurs.
5. **Cross-dataset (`DF40`, `DFF`) non encore exécuté** : les hooks existent dans `config.py` et `04_phase2_baselines.py`, mais les datasets externes restent à intégrer pour mesurer le vrai transfert (objectif ultime vs tableaux 2/3 de l'article de référence : réduire les `30–48 %` de D-EER).

---

## 6. Feuille de route initialement prévue (non implémentée)

Avant l'intégration d'un papier externe, les phases suivantes étaient envisagées dans `notebooks/plan.txt` et `docs/Rapport_Synthese_Phase0_1_2.md` :
- **Phase 3a (légère, sur embeddings en cache)** : concaténation multi-couches L2-normalisée (`CLIP L6/8/12`, `DINOv2 L8/10/12`, `CLS + patch_moy`), fusion précoce/tardive `CLIP + DINOv2` (+ ajout `dino-b` sur Colab), calibration de seuil/domaine (Platt, *worst-group* LOAO, centrage/CORAL), et tests de robustesse post-traitement (JPEG, flou, resize).
- **Phase 3b (adaptation du backbone sur Colab GPU)** : *LN-tuning* ou *LoRA* sur ViT-B/16 avec data augmentations anti-raccourci (flou/JPEG/resize/crop visage).
- **Phase 4 (validation cross-dataset)** : activer `DF40` et `DFF`, évaluer `HQReenact → DF40/DFF` et `HQReenact+DF40 → DFF` (et inversement), comparer aux tableaux 2/3 de l'article.

---

## 7. Guide pour le LLM destinataire : comment combiner ce projet avec un autre papier

### 7.1 Points d'intégration directs dans la base de code existante
Selon la nature de l'idée proposée par le papier externe, voici où elle s'insère le plus proprement sans tout réécrire :

| Type d'idée dans le papier externe | Où l'intégrer dans ce projet | Ce qu'il faut réutiliser |
| :--- | :--- | :--- |
| **Nouvelle représentation / feature** (fréquentielle, bruit/SRM, patchs locaux, sous-espaces, multi-couches, fusion de backbones) | Nouveau script `09_...` consommant `cache/*_feats.npy` ou nouvel extracteur basé sur `02_extract_embeddings.py` | `common.load_cached_embeddings()`, `subset_manifest.csv` / `export_subset/` |
| **Prétraitement / neutralisation de biais** (crop facial strict, masquage fond, augmentations fréquentielles, *blending* synthétique, *self-blended images*) | À la place ou en complément de `07_phase2_paired_reals.py` + avant extraction `02_extract_embeddings.py` | `export_subset/` (6 000 images déjà alignées et splittées), `resolve_image_path()` |
| **Adaptation légère / fine-tuning / nouvelle loss** (LoRA, LN-tuning, adaptateurs fréquentiels, apprentissage contrastif, *Effort/SVD*, *orthogonality*, *fairness/worst-group*) | Nouveau script d'entraînement PyTorch (exécuté sur **Colab GPU T4** via un notebook basé sur `Colab_ExportSubset_Pipeline.ipynb`) | `export_subset/manifest.csv` (`4200 train / 900 val / 900 test`), `common.compute_metrics()` |
| **Calibration / adaptation de domaine au test (*TTA / OOD*)** | Script post-extraction sur les embeddings ou logits (`10_...` / `11_...`) | `common.compute_metrics(y, scores, fixed_threshold=thr_val)` |

### 7.2 Règles strictes d'évaluation (pour éviter les conclusions trompeuses)
Pour juger honnêtement si la combinaison **(ce projet + idée du papier)** apporte un vrai gain :
1. **Ne jamais juger sur l'AUC/EER intra-dataset `HQReenact` seule** (elle est déjà à `1.000 / 0.0 %` pour nos baselines).
2. **Toujours rapporter :**
   - **LOAO complet** (les 6 attaques), avec un focus sur **`HyperReenact`** (StyleGAN2) et **`LIA`**, en rapportant **`AUC`**, **`EER_%`**, **`Err_thr_val_%`** et surtout **`FNR_thr_val_%`**.
   - **Splits plus exigeants** réalisables immédiatement sur le dataset actuel :
     - *Cross-famille* : entraîner sur les 5 attaques *warping* → tester sur `HyperReenact` (et inversement), ou *1-attaque → 5-attaques*.
   - **Diagnostic anti-raccourci** :
     - Évaluation sur **`vrais_apparies`** (`simple→apparié` et `apparié→apparié`).
     - Vérification spatiale **`CAM_bord_%`** via `08_phase2_heatmaps.py` (la nouvelle méthode réduit-elle la dépendance aux `55–81 %` d'énergie sur les bords/fond ?).
   - **Robustesse aux post-traitements** : test sous compression JPEG (`q=85, 70, 50`), flou gaussien et redimensionnement (qui brisent les raccourcis haute fréquence).
   - **Cross-dataset (`DF40`, `DFF`)** dès que les données externes sont ajoutées (seul juge final face aux `30–48 %` de D-EER de l'article).
3. **Respecter les contraintes matérielles :** code exécutable sur **Google Colab GPU T4 gratuit** (15 Go VRAM, sessions limitées) pour tout entraînement ou extraction, et léger sur CPU local pour les analyses/diagnostics.

### 7.3 Prompt suggéré pour démarrer avec l'autre LLM
> *« Voici le résumé complet de mon projet actuel de détection de deepfakes (`RESUME_PROJET_POUR_LLM.md`) et voici un article de recherche [joindre le PDF/texte du papier]. Analyse comment l'idée principale de cet article répond précisément aux 5 verrous diagnostiqués dans mon projet (biais fond/bords 55–81 %, raccourci netteté/HF, décalage de seuil LOAO sur HyperReenact/LIA, saturation intra-dataset, transfert cross-dataset DF40/DFF). Propose-moi ensuite une architecture concrète et réaliste (compatible Colab T4 + mon dépôt `src/pyscriptphase1and2/` et `export_subset/`) pour implémenter cette combinaison et un protocole d'ablation comparatif face à mes baselines Phase 2. »*
