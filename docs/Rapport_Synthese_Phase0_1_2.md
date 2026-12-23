 # Rapport méthodologique, technique et analytique — Détection de Deepfakes (*Face Reenactment*)

> **Périmètre couvert :** Phases 0, 1 et 2 (Audit des données, extraction d'embeddings gelés, baselines, diagnostic LOAO, projections UMAP/t-SNE et protocole « vrais appariés »).  
> **Objectif final du projet :** concevoir un classifieur **réel / faux** robuste, capable de généraliser à des **générateurs inconnus** (*Leave-One-Attack-Out*) et à des **datasets externes** (`DF40`, `DFF`) sans s'appuyer sur des biais artificiels de prétraitement.

---

## 1. Vue d'ensemble et philosophie du pipeline

Contrairement à une approche naïve qui entraînerait immédiatement un grand réseau de neurones de bout en bout (coûteux en calcul, lent à déboguer et très vulnérable aux raccourcis statistiques), le projet suit une démarche **incrémentale, diagnostique et frugale en calcul** :

1. **Auditer avant d'entraîner (Phase 0)** : vérifier si des statistiques élémentaires (netteté, contraste, spectre de Fourier) séparent déjà les vrais des faux.
2. **Extraire une seule fois, tester vite (Phase 1 → Phase 2)** : passer les images dans des **modèles fondation gelés** (*CLIP ViT-B/16*, *DINOv2-small*) et sauvegarder leurs représentations internes (plusieurs couches) sur disque (`.npy`). Tous les classifieurs légers (`LogReg`, `SVC`), diagnostics par attaque, LOAO et visualisations deviennent alors quasi instantanés.
3. **Mesurer ce qui compte vraiment (Phase 2)** : ne pas se contenter de l'accuracy intra-dataset, mais tester le **seuil fixe**, les **attaques non vues (LOAO)**, la **géométrie des couches** et la **chute sur vrais appariés** (mesure directe du raccourci).
4. **N'améliorer et n'entraîner qu'à bon escient (Phases 3 & 4)** : choisir les combinaisons de couches, d'ensembles, de calibration et éventuellement de *fine-tuning* léger (*LN-tuning / LoRA*) sur la base des diagnostics chiffrés de la Phase 2.

### Architecture logique du pipeline

```mermaid
flowchart TD
    A["Phase 0 : Audit (00_audit.py)<br/>Spectres FFT, netteté, classifieur trivial"] --> B["Phase 1a : Sous-échantillon par sujet<br/>(01_make_subset.py / 01b_export_subset.py)"]
    B --> C["Phase 1b : Extraction gelée multi-couches<br/>(02_extract_embeddings.py -> cache/*.npy)"]
    C --> D["Phase 1c : Contrôle d'intégrité<br/>(03_sanity_check.py)"]
    D --> E1["Phase 2a : Baselines & Probing couches<br/>(04_phase2_baselines.py)"]
    D --> E2["Phase 2b : Par attaque & LOAO<br/>(05_phase2_attacks_loao.py)"]
    D --> E3["Phase 2c : Géométrie UMAP / t-SNE<br/>(06_phase2_umap.py)"]
    D --> E4["Phase 2d : Vrais simples vs Vrais appariés<br/>(07_phase2_paired_reals.py)"]
    E1 & E2 & E3 & E4 --> F["Phase 3 : Amélioration légère<br/>Multi-couches, CLIP+DINOv2, calibration, LoRA/LN-tuning"]
    F --> G["Phase 4 : Validation Cross-Dataset<br/>HQReenact (apparié) <-> DF40 <-> DFF"]
```

### Cartographie des fichiers du projet

| Fichier | Rôle | Entrées | Sorties principales |
| :--- | :--- | :--- | :--- |
| [config.py](../src/pyscriptphase1and2/config.py) | Configuration unique (chemins, `SEED`, `DEFAULT_LAYERS`, `DATASETS`, `PHASE2_C_GRID`) | Variable d'env `HQ_DATA_ROOT` | — |
| [common.py](../src/pyscriptphase1and2/common.py) | Fonctions partagées : catalogue, split MD5 par sujet, métriques (`AUC`, `EER`, seuil fixe), chargement `memmap`, fabrique de classifieurs | Manifeste, `cache/*.npy` | Objets en mémoire |
| [00_audit.py](../src/pyscriptphase1and2/00_audit.py) | **Phase 0** : statistiques bas-niveau, spectres FFT, classifieur trivial | Dossiers images | `audit_*.csv`, `spectre_HQReenact.png` |
| [01_make_subset.py](../src/pyscriptphase1and2/01_make_subset.py) | **Phase 1a** : sous-échantillon équilibré (3 000 vrais + 3 000 faux), split 70/15/15 par sujet | Dossiers images | `subset_manifest.csv` |
| [01b_export_subset.py](../src/pyscriptphase1and2/01b_export_subset.py) | Utilitaire d'export autonome du sous-échantillon en dossiers + `manifest.csv` relatif | `subset_manifest.csv` | `export_subset/` |
| [02_extract_embeddings.py](../src/pyscriptphase1and2/02_extract_embeddings.py) | **Phase 1b** : extraction gelée (couches `4, 6, 8, 10, 12`, `CLS` + `patch_moy`), CPU ou GPU CUDA auto, reprise sur disque | `subset_manifest.csv` | `cache/<model>_feats.npy`, `*_progress.json` |
| [03_sanity_check.py](../src/pyscriptphase1and2/03_sanity_check.py) | **Phase 1c** : contrôle NaN/zéros/alignement + mini-probing logistique | `cache/<model>_feats.npy` | `results/sanity_<model>.csv` |
| [04_phase2_baselines.py](../src/pyscriptphase1and2/04_phase2_baselines.py) | **Phase 2a** : baselines `LogReg`, `LinearSVC`, `RBF-SVC` + probing couche par couche (intra & cross-dataset) | `cache/<model>_feats.npy` | `phase2_layer_probing_*.csv/.png`, `phase2_baselines_summary.csv` |
| [05_phase2_attacks_loao.py](../src/pyscriptphase1and2/05_phase2_attacks_loao.py) | **Phase 2b** : évaluation par attaque, **Leave-One-Attack-Out (LOAO)** et LOAO couche par couche | `cache/<model>_feats.npy` | `phase2_per_attack_*.csv`, `phase2_loao_*.csv`, `phase2_loao_layers_*.csv/.png` |
| [06_phase2_umap.py](../src/pyscriptphase1and2/06_phase2_umap.py) | **Phase 2c** : projection 2D UMAP (repli auto `t-SNE`) par label, par attaque et par dataset | `cache/<model>_feats.npy` | `phase2_umap_*.png`, `phase2_umap_*.csv` |
| [07_phase2_paired_reals.py](../src/pyscriptphase1and2/07_phase2_paired_reals.py) | **Phase 2d** : génération/chargement des **vrais appariés**, contrôle trivial et comparaison 4 régimes + LOAO | `subset_manifest.csv`, `cache/` | `cache/paired_reals/`, `phase2_paired_*.csv/.png` |
| [run_phase2.py](../src/pyscriptphase1and2/run_phase2.py) | Orchestrateur enchaînant `04` → `05` → `06` → `07` | `cache/` | Tous les résultats Phase 2 |
| [Colab_ExportSubset_Pipeline.ipynb](../notebooks/Colab_ExportSubset_Pipeline.ipynb) | Notebook Google Colab autonome (utilise uniquement `export_subset/` + GPU T4) | `export_subset/` | Exécution complète sur Colab |
| [Colab_Phase0_1_2_Pipeline.ipynb](../notebooks/Colab_Phase0_1_2_Pipeline.ipynb) | Notebook Google Colab complet (avec dossier `data/`) | `data/` + `src/` | Exécution complète sur Colab |

---

## 2. Concepts techniques clés (pour comprendre et interpréter les résultats)

### 2.1 Modèles fondation ViT gelés : CLIP vs DINOv2

Un **Vision Transformer (ViT)** découpe chaque image $224 \times 224$ en grille de petits patchs (ex. $16 \times 16$ pixels pour CLIP ViT-B/16, soit $14 \times 14 = 196$ patchs) transformés en vecteurs (*tokens*), auxquels on ajoute un token global spécial **`[CLS]`**. Ces tokens traversent 12 blocs Transformer successifs.

- **Pourquoi garder le modèle gelé en Phases 1–2 ?**
  - Les poids pré-entraînés sur des centaines de millions d'images encodent déjà des caractéristiques visuelles extrêmement riches (textures, éclairage, cohérence géométrique, artefacts de génération).
  - Un réseau de neurones entraîné de zéro sur 3 000 faux sur-apprend très vite les signatures spécifiques des 6 générateurs de `HQReenact` ; un backbone gelé offre un **biais inductif fort** et une **base de diagnostic propre**.
- **CLIP ViT-B/16 (`openai/clip-vit-base-patch16`, dim 768)** : pré-entraîné par apprentissage contrastif **image–texte**. Ses dernières couches sont très orientées *sémantique* (ce qui est représenté), tandis que ses couches intermédiaires conservent davantage les textures et fréquences.
- **DINOv2-small (`facebook/dinov2-small`, dim 384)** : pré-entraîné de manière **auto-supervisée purement visuelle** (sans texte). Il capture très bien la structure locale, la géométrie 3D fine et les cohérences de texture entre patchs — ce qui le rend très complémentaire de CLIP.

### 2.2 Token `[CLS]` vs Moyenne des patchs (`patch_moy`) et rôle des couches

Pour chaque image et chaque couche $l \in \{4, 6, 8, 10, 12\}$, `02_extract_embeddings.py` stocke un tenseur de forme `(N, 5, 2, D)` :
- **`CLS`** : résumé global de l'image agrégé par l'attention.
- **`patch_moy`** : moyenne spatiale de tous les tokens de patchs $h_{:, 1:}$. En détection de deepfakes, les artefacts de *reenactment* sont souvent **locaux** (contours du visage, bouche, yeux, transitions peau/cheveux) : la moyenne des patchs et les couches intermédiaires capturent parfois mieux ces anomalies que le seul `[CLS]` final.
- **Couches basses/intermédiaires (4, 6, 8)** : sensibles aux **hautes fréquences, à la netteté, au bruit et aux textures locales**. Très performantes en intra-dataset, mais aussi **les plus exposées aux raccourcis bas-niveau**.
- **Couches hautes (10, 12)** : plus **sémantiques** et invariantes aux petites perturbations ; souvent meilleures pour éviter le sur-apprentissage d'un bruit spécifique, mais peuvent parfois perdre des artefacts subtils.

### 2.3 Split par sujet et prévention de la fuite de données

Dans `HQReenact`, une même image source FFHQ peut apparaître sous plusieurs attaques ou sous forme réelle/falsifiée. Un découpage aléatoire par image placerait le même visage à la fois dans `train` et dans `test` : le classifieur mémoriserait l'identité plutôt que la falsification.  
`common.split_of()` utilise un **hachage déterministe MD5** de l'identifiant du sujet (`group`) pour affecter **toutes** les images d'un même sujet au même split (`70% train / 15% val / 15% test`), vérifié par assertion dans `01_make_subset.py`.

### 2.4 Métriques : pourquoi l'AUC seule ne suffit jamais

Pour tout score continu $s(x)$ (sortie de `decision_function`, plus élevé = plus probablement **faux**), le projet mesure trois familles complémentaires :

1. **ROC-AUC** : probabilité qu'un faux choisi au hasard obtienne un score supérieur à un vrai choisi au hasard.
   - *Force :* indépendante du seuil de décision.
   - *Limite critique :* elle **masque totalement un décalage de seuil** (*threshold shift*) ! Une attaque non vue peut avoir $\text{AUC} = 1.000$ tout en ayant tous ses scores décalés sous le seuil fixé en production.
2. **EER (*Equal Error Rate*, noté D-EER dans la littérature)** : taux d'erreur au point de la courbe ROC où $\text{FPR}(\tau^*) = \text{FNR}(\tau^*)$.
   - *Limite :* le seuil optimal $\tau^*$ est choisi **a posteriori sur le jeu de test** (évaluation optimiste).
3. **Erreur à seuil fixe calibré sur `val` (`Err_thr_val_%`, décomposée en `FPR_thr_val_%` et `FNR_thr_val_%`)** :
   - On fixe le seuil $\tau_{\text{val}}$ sur le seul ensemble de validation (`val`, sans jamais voir `test` ni l'attaque tenue à l'écart en LOAO), puis on prédit $\hat{y} = \mathbb{1}[s(x) \ge \tau_{\text{val}}]$.
   - **C'est la métrique la plus réaliste** (celle d'un système déployé en conditions réelles). Elle révèle immédiatement si un nouveau générateur produit des **faux négatifs** (`FNR_thr_val_%` élevé : faux non détectés).

### 2.5 Raccourci (*Shortcut Learning*) et « vrais appariés » (*Matched Reals*)

Un **raccourci** survient lorsqu'un classifieur obtient un score excellent non pas en détectant la falsification (incohérence faciale, artefacts GAN/warping), mais en exploitant une **différence de pipeline de création des données** (ex. vrais = FFHQ bruts très nets, faux = images sorties de modèles 256×256 plus floues et moins contrastées).
- **Test direct du raccourci :** remplacer les *vrais simples* par des **vrais appariés** (mêmes images vraies, mais alignées sur les statistiques bas-niveau des faux : netteté, contraste, luminance) et mesurer la chute de performance entre :
  - `simple -> simple` (score potentiellement gonflé),
  - `simple -> apparié` (effondrement si le modèle trichait avec la netteté),
  - `apparié -> apparié` (**vrai score intrinsèque** de détection du *reenactment*).

### 2.6 Classifieurs de la Phase 2 et projections 2D

- **Régression logistique (`logreg`)** et **SVC linéaire (`svc_linear`)** : cherchent un hyperplan séparateur dans l'espace d'embeddings standardisé (`StandardScaler`). Régularisation $C \in \{0.01, 0.1, 1.0, 10.0\}$ choisie uniquement sur `val`. Un fort score linéaire prouve que la séparation est déjà explicitement encodée dans la représentation.
- **SVC à noyau RBF (`svc_rbf`)** : frontière non linéaire locale. Peut gagner quelques points si les attaques forment des régions courbes ou multiples, mais risque davantage de sur-apprendre les clusters des attaques vues (ce qui se voit en LOAO !).
- **UMAP / t-SNE + score de silhouette** : réduit `PCA(50)` → 2D pour inspecter visuellement si les classes et les attaques forment des îlots séparés. Un **score de silhouette** élevé (proche de 1) indique des clusters très séparés ; proche de 0 indique un recouvrement.

---

## 3. Explication détaillée de chaque étape et comment exploiter les scripts

### Phase 0 — Audit des données (`00_audit.py`)
- **Raisonnement :** avant tout calcul lourd, mesurer sur un échantillon équilibré (200 faux par attaque + 1 200 vrais) les caractéristiques de fichier (`file_kb`, `native_w`, `native_h`, `format`, `mode`) et de contenu pixel en 224×224 niveaux de gris : moyenne (`mean`), écart-type/contraste (`std`), netteté par **variance du laplacien** (`lap_var`), part d'énergie haute fréquence (`hf_ratio`) et profil radial du spectre FFT 2D. 
- **Comment exploiter ses sorties :**
  - Lire `audit_trivial_auc.csv` : si une mesure simple ou la forêt aléatoire sur 4 scalaires dépasse `0.85–0.90`, **il existe un biais bas-niveau majeur**.
  - Comparer ligne à ligne `audit_summary.csv` pour identifier *quelles* attaques se comportent différemment des autres (ex. netteté ou spectre anormal).

### Phase 1 — Sous-échantillon, cache et contrôle (`01_make_subset.py`, `01b_export_subset.py`, `02_extract_embeddings.py`, `03_sanity_check.py`)
- **Raisonnement :** 6 000 images (`6 × 500` faux + `6 × 500` vrais) suffisent pour un diagnostic statistiquement solide tout en restant rapides sur CPU/Colab et compatibles avec 8 Go de RAM grâce à `np.memmap` en `float16`.
- **Comment exploiter ses sorties :**
  - Vérifier dans `03_sanity_check.py` : `NaN/inf = 0`, `images à zéro = 0`, `images en échec = 0`.
  - Utiliser `export_subset/` + [Colab_ExportSubset_Pipeline.ipynb](../notebooks/Colab_ExportSubset_Pipeline.ipynb) pour exécuter les extractions lourdes sur GPU T4 sans avoir à transférer les 70 000 images de `data/`.

### Phase 2a — Baselines et probing couche par couche (`04_phase2_baselines.py`)
- **Raisonnement :** évaluer systématiquement chaque combinaison `(modèle × couche × pooling × classifieur)` en intra-dataset (et automatiquement en cross-dataset dès que `DF40`/`DFF` sont activés).
- **Comment exploiter ses sorties :**
  - `phase2_baselines_summary.csv` donne les meilleurs scores par classifieur (comparables aux tableaux 2/3 de la littérature).
  - `phase2_layer_probing_<model>.csv` et les courbes associées montrent si les performances s'améliorent ou se dégradent avec la profondeur.

### Phase 2b — Par attaque et Leave-One-Attack-Out (`05_phase2_attacks_loao.py`)
- **Raisonnement :** en conditions réelles, le détecteur rencontre un **nouveau générateur** absent de l'entraînement. Le protocole **LOAO** retire complètement une attaque $A$ du `train` **et** du `val` (pour la calibration du seuil et le choix de $C$), puis teste sur $A$.
- **Comment exploiter ses sorties :**
  - Comparer `phase2_per_attack_<model>.csv` (attaque vue) et `phase2_loao_<model>.csv` (attaque inconnue), en regardant **particulièrement `FNR_thr_val_%`** et `EER_%`.
  - Lire `phase2_loao_layers_<model>.csv` et `phase2_loao_layers_*.png` pour identifier la **meilleure couche en généralisation** (critère de décision Phase 2 → Phase 3).

### Phase 2c — Diagnostic géométrique UMAP / t-SNE (`06_phase2_umap.py`)
- **Raisonnement :** une métrique scalaire ne dit pas *pourquoi* une attaque échoue. La projection 2D en 3 panneaux (*par label*, *par attaque*, *par dataset/split*) révèle immédiatement les îlots isolés, les biais de domaine et l'homogénéité du split.
- **Comment exploiter ses sorties :**
  - Comparer la couche intermédiaire (`L6`) et la couche finale (`L12`) : si la séparation vrai/faux est **plus nette en L6 qu'en L12**, le modèle sépare probablement d'abord des textures/raccourcis bas-niveau.
  - Repérer les générateurs formant des **îlots détachés** : ce sont exactement ceux qui risquent d'échouer en LOAO.

### Phase 2d — Vrais simples vs vrais appariés (`07_phase2_paired_reals.py`)
- **Raisonnement :** quantifier exactement quelle fraction du score de CLIP/DINOv2 provient du raccourci de netteté/contraste plutôt que de la détection réelle de falsification.
- **Comment exploiter ses sorties :**
  - Vérifier d'abord dans `phase2_paired_trivial_check.csv` que le classifieur trivial s'effondre bien sur les vrais appariés.
  - Lire ensuite `phase2_paired_comparison_<model>.csv` : un grand écart entre `simple->simple` et `apparie->apparie` prouve le raccourci et fixe la **nouvelle baseline honnête** sur laquelle optimiser la Phase 3.

---

## 4. Exploitation approfondie des résultats obtenus (CSV et graphiques)

Cette section analyse l'ensemble des fichiers générés dans `src/pyscriptphase1and2/results/` sur le jeu `HQReenact` (6 000 images dans `subset_manifest.csv`, `4 200 train / 900 val / 900 test`, 6 attaques : `DaGAN`, `HyperReenact`, `LIA`, `MCNet`, `MRFA`, `TPSMM`).

### 4.1 Phase 0 : Preuve irréfutable d'un raccourci bas-niveau majeur

#### Statistiques par source ([audit_summary.csv](../src/pyscriptphase1and2/results/audit_summary.csv))

| Source | Classe | Taille / Format | Poids (ko) | Moyenne (`mean`) | Contraste (`std`) | Netteté (`lap_var`) | Part HF (`hf_ratio`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DaGAN` | Faux | 256 / PNG RGB | 105.4 | 100.5 | 44.0 | **96.1** | 0.0066 |
| `HyperReenact` | Faux | 256 / PNG RGB | **87.8** | 105.8 | 42.1 | **206.5** | **0.0498** |
| `LIA` | Faux | 256 / PNG RGB | **121.4** | 110.3 | **50.4** | **112.2** | 0.0058 |
| `MCNet` | Faux | 256 / PNG RGB | 105.6 | 104.2 | 45.0 | **52.3** | 0.0041 |
| `MRFA` | Faux | 256 / PNG RGB | 102.3 | 108.2 | 48.2 | **63.8** | 0.0046 |
| `TPSMM` | Faux | 256 / PNG RGB | 110.6 | 105.1 | 45.8 | **87.8** | 0.0055 |
| **`real_*` (6 sources)** | **Vrai** | 256 / PNG RGB | 105.7–108.1 | 111.7–117.9 | **57.1–59.2** | **472.5–543.4** | **0.0121–0.0133** |

#### Scores du classifieur trivial ([audit_trivial_auc.csv](../src/pyscriptphase1and2/results/audit_trivial_auc.csv))

| Test trivial (sans aucun réseau profond) | AUC sur `HQReenact` | Interprétation |
| :--- | :---: | :--- |
| Taille native (`native_w`, `native_h`) | `0.500` | Aucun biais de résolution (toutes les images sont 256×256 PNG RGB). |
| Poids du fichier (`file_kb`) | `0.529` | Pas de biais global de compression PNG. |
| Luminance moyenne (`mean`) | `0.598` | Faible écart. |
| Contraste (`std`) | **`0.789`** | Les vrais ont un contraste nettement plus fort (~58 vs ~46). |
| Énergie haute fréquence (`hf_ratio`) | **`0.924`** | Forte séparation spectrale entre vrais et faux. |
| Netteté (`lap_var` seule !) | **`0.981`** | **Alerte rouge :** un seul scalaire sépare vrais et faux à 98.1 % d'AUC ! |
| Forêt aléatoire (4 stats gris 224×224) | **`0.989`** | Raccourci massif présent dans le contenu image lui-même. |
| Forêt aléatoire (contenu + métadonnées) | **`0.998`** | Séparation quasi parfaite sans même « regarder » le visage. |

![Spectres radiaux moyens HQReenact](../src/pyscriptphase1and2/results/spectre_HQReenact.png)

**Lecture du graphique spectral (`spectre_HQReenact.png`) et enseignements clés :**
1. **Un fossé spectral net sur toutes les hautes fréquences** : sur le panneau de gauche, les 6 courbes `real_*` se superposent parfaitement en une bande supérieure, tandis que les 6 attaques forment une bande inférieure située **0,7 à 1,0 unité `log10` plus bas** aux fréquences radiales 40–110 pixels — soit **5× à 10× moins d'énergie haute fréquence** dans les images `not_upscaled`.
2. **Deux attaques déjà identifiées comme atypiques dès la Phase 0 :**
   - **`HyperReenact`** : seul générateur à base d'inversion **StyleGAN2** (les 5 autres reposent sur du *warping* par points clés / flot optique). Il présente une netteté 2× à 4× supérieure aux autres faux (`lap_var = 206.5`) et une énergie haute fréquence **8× à 12× plus élevée** (`part_hf = 0.0498`, dépassant même les vrais à `0.0129`), signe d'artefacts haute fréquence typiques des GAN.
   - **`LIA`** : c'est l'attaque la plus proche des vrais en contraste (`std = 50.4`), poids PNG (`121.4 ko`) et courbe spectrale (courbe verte légèrement au-dessus des autres faux).
3. **Lecture directe du panneau droit (« Différence faux - vrai »)** : la courbe différentielle met en évidence à quel point **`LIA` (vert)** reste la plus proche de `0` (les vrais) à toutes les fréquences, tandis que **`MCNet` (rouge)** et **`MRFA` (violet)** plongent jusqu'à `-1,1` unité `log10` (plus de 10× moins d'énergie en hautes fréquences), et **`HyperReenact` (orange)** présente une signature radicalement différente dès les basses fréquences (`r = 1..15`).

---

### 4.2 Phase 2a : Baselines et probing couche par couche

Les résultats de [phase2_baselines_summary.csv](../src/pyscriptphase1and2/results/phase2_baselines_summary.csv), [phase2_layer_probing_clip.csv](../src/pyscriptphase1and2/results/phase2_layer_probing_clip.csv) et [phase2_layer_probing_dino-s.csv](../src/pyscriptphase1and2/results/phase2_layer_probing_dino-s.csv) montrent une **saturation quasi totale en intra-dataset** :

| Modèle | Classifieur | Meilleure couche (`val`) | `AUC_test` | `EER_test_%` | `Err_thr_val_%` | `Err_thr0_%` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `clip` | `logreg` | L4 (`CLS`) | `1.0000` | `0.000%` | `0.111%` | `0.000%` |
| `clip` | `svc_linear` | L4 (`CLS`) | `1.0000` | `0.000%` | `0.000%` | `0.000%` |
| `clip` | `svc_rbf` | L4 (`CLS`) | `1.0000` | `0.000%` | `0.000%` | `0.000%` |
| `dino-s` | `logreg` | L4 (`CLS`) | `1.0000` | `0.000%` | `0.111%` | `0.000%` |
| `dino-s` | `svc_linear` | L4 (`CLS`) | `1.0000` | `0.000%` | `0.222%` | `0.000%` |
| `dino-s` | `svc_rbf` | L4 (`CLS`) | `1.0000` | `0.000%` | `0.000%` | `0.000%` |

![Probing couche par couche CLIP](../src/pyscriptphase1and2/results/phase2_layer_probing_clip_HQReenact.png)
![Probing couche par couche DINOv2-small](../src/pyscriptphase1and2/results/phase2_layer_probing_dino-s_HQReenact.png)

**Analyse critique :**
- **Le fait que la couche 4 (couche très basse, purement texturale) atteigne déjà `AUC = 1.000 / EER = 0.0%` est un signal d'alarme, pas une victoire.** Cela reflète directement le raccourci de netteté (`lap_var` AUC = 0.981) détecté en Phase 0.
- En revanche, on observe une **légère dégradation en couche 12 sur `patch_moy` pour CLIP** (`EER = 1.11%` à `1.78%`, `Err_thr_val = 1.11%` à `1.89%`), alors que `dino-s` reste sous `0.44%` d'EER en couche 12. En couche finale, la moyenne des patchs de CLIP devient très sémantique et perd en précision fine, contrairement à DINOv2.
- **Conclusion directe :** les scores intra-dataset sur `HQReenact` (vrais simples) sont **trop faciles pour départager les modèles ou prédire la performance réelle** ; il faut regarder les résultats **LOAO**, les **seuil fixes (`FNR`)**, l'**UMAP** et les **vrais appariés**.

---

### 4.3 Phase 2b : Par attaque et Leave-One-Attack-Out (LOAO) — Les vraies failles apparaissent

#### Comparaison Vu vs LOAO en couche 12 (`CLS`) ([phase2_loao_clip.csv](../src/pyscriptphase1and2/results/phase2_loao_clip.csv), [phase2_loao_dino-s.csv](../src/pyscriptphase1and2/results/phase2_loao_dino-s.csv))

| Modèle | Classifieur | Attaque exclue | `AUC` (LOAO) | `EER_%` (LOAO) | `Err_thr_val_%` | **`FNR_thr_val_%` (faux ratés !)** |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `clip` | `logreg` | `DaGAN` / `MCNet` / `TPSMM` | `1.0000` | `0.000%` | `0.000%` | `0.00%` |
| `clip` | `logreg` | **`HyperReenact`** | `1.0000` | `0.000%` | `1.714%` | **`12.00%`** |
| `clip` | `logreg` | **`LIA`** | `1.0000` | `0.000%` | `1.905%` | **`13.33%`** |
| `clip` | `svc_linear` | **`LIA`** | `1.0000` | `0.000%` | `2.095%` | **`14.67%`** |
| `clip` | `svc_rbf` | `HyperReenact` / `LIA` | `1.0000` | `0.000%` | `1.333%` / `0.762%` | `9.33%` / `5.33%` |
| `dino-s` | `logreg` | `HyperReenact` / `LIA` | `1.0000` / `0.9999` | `0.000%` / `0.111%` | `0.190%` / `0.571%` | **`0.00%` / `2.67%`** |
| `dino-s` | `svc_linear` | **`HyperReenact`** | `0.9999` | `1.000%` | `1.714%` | **`12.00%`** |
| `dino-s` | `svc_rbf` | **`HyperReenact`** | **`0.9961`** | **`2.333%`** | `1.714%` | **`12.00%`** |

![Comparaison par attaque vu vs LOAO CLIP](../src/pyscriptphase1and2/results/phase2_attacks_loao_clip_HQReenact.png)
![Comparaison par attaque vu vs LOAO DINOv2-small](../src/pyscriptphase1and2/results/phase2_attacks_loao_dino-s_HQReenact.png)

**Trois découvertes majeures dans ces graphiques et tableaux :**

1. **L'illusion de l'AUC = 1.000 démasquée par le seuil fixe (`FNR_thr_val_%`) :**
   - Sur `clip` L12 `CLS`, `HyperReenact` et `LIA` affichent `AUC = 1.000` et `EER = 0.0%` en LOAO — mais à **seuil fixe calibré sur `val`**, le classifieur rate **12 % des faux `HyperReenact`** et **13,3 % à 14,7 % des faux `LIA`** (`FPR = 0 %`, `FNR = 12–14,7 %`) ! En couche 8 `CLS`, le FNR sur `LIA` grimpe même jusqu'à **40,0 %** (CLIP) et **29,3 %** (DINOv2-s) !
   - *Cause :* le seuil calibré sur 5 attaques floues est trop strict lorsque survient une attaque plus nette ou plus proche des vrais (`HyperReenact` ou `LIA`). Cela prouve l'importance capitale de la **calibration de seuil par domaine** en Phase 3.
2. **Exacte cohérence avec la Phase 0 :** les deux seules attaques problématiques en LOAO sont **précisément `HyperReenact` et `LIA`**, les deux générateurs atypiques identifiés dès `audit_summary.csv` !
3. **Sur-apprentissage du noyau RBF sur les attaques connues :** sur `dino-s` L12, `svc_rbf` est parfait sur les attaques vues (`EER = 0.0%`), mais est **le moins bon en LOAO sur `HyperReenact`** (`EER = 2.333%` vs `0.0%` pour `logreg` !). Un classifieur linéaire fortement régularisé (`logreg`, $C = 0.01$–$0.1$) **généralise mieux aux générateurs inconnus** qu'un RBF qui « referme » sa frontière autour des clusters vus.

#### Probing couche par couche en LOAO ([phase2_loao_layers_clip.csv](../src/pyscriptphase1and2/results/phase2_loao_layers_clip.csv), [phase2_loao_layers_dino-s.csv](../src/pyscriptphase1and2/results/phase2_loao_layers_dino-s.csv))

![LOAO par couche CLIP](../src/pyscriptphase1and2/results/phase2_loao_layers_clip_HQReenact.png)
![LOAO par couche DINOv2-small](../src/pyscriptphase1and2/results/phase2_loao_layers_dino-s_HQReenact.png)

**Enseignement clé sur le choix des couches (très différent entre CLIP et DINOv2-s !) :**
- **Couche 4 insuffisante sur `HyperReenact` en LOAO :** en couche 4, l'EER sur `HyperReenact` atteint **9,44 %** (`CLIP CLS`), **11,56 %** (`DINOv2-s CLS`) et **6,00 %** (`DINOv2-s patch_moy`, `AUC = 0.884`). La couche 4 s'appuie trop sur le flou des 5 autres attaques et échoue dès que `HyperReenact` est plus net !
- **Pour CLIP :**
  - `patch_moy` est optimal aux **couches 6–8** (`EER moy = 0.0%`–`0.02%`, `FNR` sur `LIA` = `1.33%`–`2.67%`), puis **se dégrade fortement en couche 12** (`EER moy = 2.37%`, jusqu'à `4.0%` sur `LIA`).
  - `CLS` atteint `EER = 0.0%` dès la **couche 6** (avec `FNR = 0.0%` sur `LIA` en L6, contre `12–40%` en L8–L12 !).
- **Pour DINOv2-small :**
  - Les couches 4–6–8 en `patch_moy` échouent sur `HyperReenact` (`EER = 6.0%`, `AUC = 0.88–0.91`), mais la **couche 10** (à la fois `CLS` et `patch_moy`) atteint **`AUC = 1.000`, `EER = 0.0%`, `FNR = 0.0%` sur `HyperReenact`** !
  - La **couche 10 de DINOv2-s** bat même légèrement sa couche 12 (`EER moy = 0.0%` en L10 vs `0.04%–0.22%` en L12).
- **Décision architecturale directe :** la « dernière couche » (`L12`) n'est **pas** universellement optimale. Les meilleures représentations en LOAO sont **CLIP `L6` (CLS / patch_moy)** et **DINOv2-s `L10` (CLS / patch_moy)** — un argument fort pour la **concaténation multi-couches + fusion CLIP+DINOv2** en Phase 3.

---

### 4.4 Phase 2c : Analyse visuelle des projections 2D (`t-SNE` / `UMAP`)

> *Note :* les figures ci-dessous ont été générées avec le repli automatique `t-SNE` (car `umap-learn` n'était pas encore installé sur le PC local ; sur Colab via le notebook, `umap-learn` est installé automatiquement pour obtenir le véritable UMAP).

#### Couche intermédiaire `L6` (`CLS`) : séparation maximale et îlots d'attaques

![Projection 2D CLIP L6 CLS](../src/pyscriptphase1and2/results/phase2_umap_clip_L6_CLS.png)
![Projection 2D DINOv2-small L6 CLS](../src/pyscriptphase1and2/results/phase2_umap_dino-s_L6_CLS.png)

#### Couche finale `L12` (`CLS`) : représentation plus sémantique

![Projection 2D CLIP L12 CLS](../src/pyscriptphase1and2/results/phase2_umap_clip_L12_CLS.png)
![Projection 2D DINOv2-small L12 CLS](../src/pyscriptphase1and2/results/phase2_umap_dino-s_L12_CLS.png)

**Quatre observations visuelles capitales :**

1. **Chute du score de silhouette entre la couche 6 et la couche 12 :**
   - `CLIP` : silhouette(label) passe de **`0.506` (L6)** à **`0.358` (L12)**.
   - `DINOv2-s` : silhouette(label) passe de **`0.562` (L6)** à **`0.248` (L12)**.
   - *Signification :* en couche 6, les vrais forment une sphère totalement séparée par un grand vide des faux — c'est la **signature géométrique du raccourci textural/fréquentiel**. En couche 12, le réseau réorganise l'espace par *sémantique* (les vrais se divisent même en sous-groupes de visages/poses/éclairages dans CLIP L12) et les nuages se rapprochent.
2. **L'îlot complètement isolé de `HyperReenact` (orange) :**
   - Visible sur **toutes** les projections (`CLIP L6/L12` et `DINOv2-s L6/L12`), `HyperReenact` forme un cluster totalement détaché des 5 autres générateurs ! Cela explique visuellement pourquoi `HyperReenact` est systématiquement l'attaque la plus difficile en LOAO (et pourquoi un `SVC RBF` échoue à l'englober quand elle est exclue du train).
3. **Le deuxième îlot isolé : `LIA` (vert) en `CLIP L6` :**
   - Sur `CLIP L6`, `LIA` se détache complètement en bas au centre (`Dim1 ≈ -5, Dim2 ≈ -40`), juste à côté de la frontière des vrais ; sur `DINOv2-s L6`, `LIA` occupe la bordure inférieure du nuage des faux. Là encore, la géométrie confirme à 100 % les tableaux LOAO.
4. **Validation visuelle du protocole de split (panneau 3) :**
   - Les points `train` (bleu), `val` (orange) et `test` (vert) sont parfaitement entremêlés dans chaque cluster : il n'y a **aucun biais de répartition** entre les splits. Dès que `DF40` et `DFF` seront ajoutés, ce 3e panneau révélera immédiatement l'ampleur du *domain shift* inter-datasets.

---

### 4.5 Phase 2d : Neutralisation du raccourci par les « vrais appariés »

Les 3 000 images de **vrais appariés** ont été calibrées strictement sur le split `train` des faux (`blur_sigma` + contraste/luminance alignés) et mises en cache dans `cache/paired_reals/`. Le contrôle par le classifieur trivial ([phase2_paired_trivial_check.csv](../src/pyscriptphase1and2/results/phase2_paired_trivial_check.csv)) montre une chute drastique du raccourci :

| Mesure triviale (Phase 0) | AUC (`vrais_simples`) | AUC (`vrais_apparies`) | Chute $\Delta\text{AUC}$ |
| :--- | :---: | :---: | :---: |
| Netteté seule (`lap_var`) | `0.988` | **`0.575`** | **`-0.413`** (raccourci quasi neutralisé !) |
| Énergie HF seule (`hf_ratio`) | `0.952` | **`0.711`** | **`-0.241`** |
| Contraste seul (`std`) | `0.784` | **`0.644`** | **`-0.140`** |
| Luminance seule (`mean`) | `0.602` | **`0.555`** | `-0.047` |
| Forêt aléatoire (4 stats gris) | `0.992` | **`0.787`** | **`-0.205`** |

**Interprétation honnête :**
- L'appariement actuel **neutralise presque totalement le raccourci de netteté** (`lap_var` : `0.988 → 0.575`).
- Il reste toutefois une petite marge sur le spectre HF (`hf_ratio = 0.711`, forêt = `0.787`), principalement parce que les 6 attaques ont des profils spectraux hétérogènes (`HyperReenact` est très riche en HF alors que `MCNet`/`MRFA` sont très lisses), et qu'un flou gaussien unique ne reproduit pas encore la recompression / ré-échantillonnage bilinéaire exact de chaque générateur.
- **Étape immédiate à exécuter sur GPU Colab :** les embeddings des vrais appariés (`cache/<model>_paired_real_feats.npy`) n'ont pas encore été extraits (9,3 min sur CPU pour `dino-s`, **~30 s sur GPU T4 Colab** via [Colab_ExportSubset_Pipeline.ipynb](../notebooks/Colab_ExportSubset_Pipeline.ipynb)). Leur extraction donnera les 4 régimes (`simple->simple`, `simple->apparié`, `apparié->apparié`, `apparié->simple`) et chiffrera exactement le **vrai score** de CLIP et DINOv2 sans raccourci.

---

## 5. Synthèse des conclusions des tests réalisés

1. **Les scores `AUC = 1.000` / `EER = 0.0%` actuels sur `HQReenact` sont artificiellement gonflés par un raccourci bas-niveau** : les vrais bruts `real_256` sont ~5× plus nets (`lap_var ≈ 510`) que les faux `not_upscaled` (`lap_var ≈ 52–206`), au point qu'un scalaire unique obtient `0.981` d'AUC et que la couche 4 des ViT sature déjà à 100 %.
2. **Un détecteur entraîné sur des vrais simples est fragile face aux générateurs atypiques (`HyperReenact`, `LIA`)** : même quand l'AUC reste proche de 1.0, le **décalage de seuil** fait grimper le taux de faux négatifs à seuil fixe (`FNR_thr_val`) à **12–15 %** en couche 12 (et jusqu'à **40 %** en couche 8).
3. **Les projections 2D expliquent mécaniquement ces échecs** : `HyperReenact` (StyleGAN2) et `LIA` forment des clusters géométriquement isolés des autres attaques (qui reposent sur du *warping* par points clés).
4. **CLIP et DINOv2-small sont complémentaires mais ont des profils de profondeur opposés** : CLIP performe mieux en LOAO sur ses couches intermédiaires (`L6`), alors que DINOv2-small atteint son optimum en `L10` et résiste nettement mieux en `logreg` sur `HyperReenact` (`FNR = 0 %` en L10–L12).
5. **Les classifieurs linéaires régularisés (`logreg`) généralisent mieux que `SVC RBF` sur les attaques non vues** : `svc_rbf` sur-apprend les îlots des 5 attaques d'entraînement et perd en LOAO sur `HyperReenact`.
6. **L'appariement des vrais (`07_phase2_paired_reals.py`) fonctionne** (`lap_var` passe de `0.988` à `0.575`), posant enfin une base expérimentale honnête pour optimiser un **vrai** classifieur de deepfakes.

---

## 6. Prochaines étapes vers un meilleur classifieur Réel / Faux

Pour transformer ce diagnostic en un détecteur nettement plus performant et robuste (notamment sur des générateurs inconnus et en cross-dataset), voici la feuille de route priorisée :

### Étape immédiate — Finaliser la Phase 2d sur GPU Colab (5 minutes)
1. Exécuter `07_phase2_paired_reals.py` pour `dino-s` et `clip` depuis [Colab_ExportSubset_Pipeline.ipynb](../notebooks/Colab_ExportSubset_Pipeline.ipynb) (avec GPU T4 activé).
2. Relever le **vrai score `apparié -> apparié`** (global et LOAO) : c'est cette métrique — et non plus le `1.000` biaisé — qui servira de boussole pour toutes les améliorations de la Phase 3.
3. *(Optionnel mais recommandé)* Renforcer l'appariement dans `07_phase2_paired_reals.py` (appariement **par attaque** ou ajout d'un *downscale/upscale* bicubique + recompression JPEG aléatoire) pour faire descendre la forêt triviale de `0.787` vers `< 0.60`, ou utiliser des vrais passés par le même pipeline de prétraitement / *self-reenactment* si disponibles.

### Phase 3a — Améliorations légères sur embeddings mis en cache (fort impact, très rapide)
Toutes ces pistes se testent en quelques secondes sur les `.npy` déjà extraits (en évaluant sur **vrais appariés + LOAO + cross-dataset**) :
1. **Concaténation multi-couches + normalisation L2** :
   - Combiner les couches complémentaires repérées en Phase 2b : ex. `L6 + L8 + L12` pour CLIP et `L8 + L10 + L12` pour DINOv2 (`CLS` + `patch_moy` concaténés après normalisation L2 par bloc).
2. **Ensemble / Fusion `CLIP ViT-B/16 + DINOv2`** (+ ajouter `dino-b` sur GPU Colab) :
   - Fusion précoce (concaténation des embeddings normalisés + `LogReg` régularisée) ou fusion tardive (moyenne calibrée des scores logit de CLIP et DINOv2). La complémentarité observée entre CLIP (sémantique) et DINOv2 (géométrie/texture locale) réduit directement la variance sur `HyperReenact` et `LIA`.
3. **Calibration de seuil et normalisation de domaine (*Domain Calibration / Whitening*)** :
   - Pour corriger les `FNR_thr_val` de 12–40 % observés en LOAO malgré une bonne AUC : tester la calibration de température (*Platt scaling*), le centrage/blanchiment des features sur un petit lot non étiqueté du domaine cible, ou un seuil optimisé sur les pires attaques (*worst-group threshold*).
4. **Data augmentation anti-raccourci (à l'extraction / à l'entraînement)** :
   - Appliquer des perturbations aléatoires symétriques aux vrais **et** aux faux (flou gaussien léger, redimensionnement aléatoire, compression JPEG qualité 70–95, léger bruit) : cela force le classifieur à **ignorer la netteté (`lap_var`)** et à apprendre les vraies incohérences de génération (symétrie oculaire, géométrie des dents/oreilles, artefacts de blending).

### Phase 3b — Adaptation légère du backbone sur GPU Colab T4 (si la Phase 3a ne suffit pas)
Si le score sur **vrais appariés** ou en **cross-dataset** plafonne avec des embeddings gelés :
- **LN-tuning** (débloquer uniquement les couches `LayerNorm` de ViT-B/16) ou **LoRA** (adaptateurs bas-rang sur les projections $Q, K, V$ de l'attention, ~0,5 % des paramètres entraînables).
- Entraînement **impérativement sur la version appariée + augmentée** de `HQReenact` (quelques époques suffisent sur un GPU T4 Colab gratuit), avec suivi strict de l'EER LOAO à chaque époque pour éviter tout sur-apprentissage.

### Phase 4 — Validation cross-dataset et comparaison aux tableaux 2/3
L'ultime juge de la qualité d'un détecteur de deepfakes est le **cross-dataset** :
1. Activer `DF40` et `DFF` dans [config.py](../src/pyscriptphase1and2/config.py) (`1 000` à `2 000` images chacun), extraire leurs embeddings avec `02_extract_embeddings.py` (rapide sur GPU Colab).
2. Exécuter automatiquement les évaluations croisées (`04_phase2_baselines.py` les gère déjà nativement dès que > 1 dataset est présent !) et le 3e panneau UMAP **par dataset** (`06_phase2_umap.py`) :
   - `Train : HQReenact (apparié)` → `Test : DF40` et `DFF`
   - `Train : HQReenact + DF40` → `Test : DFF` (et inversement `HQReenact + DFF` → `Test : DF40`)
3. Comparer directement les **AUC**, **D-EER (%)** et **erreurs à seuil fixe** obtenus aux ordres de grandeur des tableaux 2 et 3 de l'article de référence.
