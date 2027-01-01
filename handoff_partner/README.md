# Ressources de partage — Splits, CLIP + RBF-SVC et Benchmark DF40

Ce dossier regroupe les fichiers non suivis dans `runs/` (exclus par `.gitignore`) ainsi que les pointeurs exacts vers le code CLIP + SVC et les données externes utilisés dans le projet.

---

## 1. Précision technique importante sur le dataset utilisé

- **Images HQReenact utilisées dans le projet :** `data/real_256/` et `data/datasetfake256/not_upscaled/` (**version `256×256` non upscalée — sans passage par `GPEN1024`**).
- **Benchmark externe DF40 (`df40_val_hf`) :** résolution `512×512`, composé d'un mélange de `.png` (surtout dans `val/real`) et `.jpg` (surtout dans `val/fake`).

---

## 2. Splits exacts inclus dans ce dossier

| Fichier | Contenu | Chemins |
| --- | --- | --- |
| [`hqreenact_dev_12000_split.csv`](hqreenact_dev_12000_split.csv) | Exactement les **12 000 images** (`6 000` real + `6 000` fake, 6 générateurs × 2 000, découpage `train` 70 % / `val` 15 % / `test` 15 % à **0 % de fuite d'identité** `source_id`/`target_id`) | Relatifs depuis la racine du repo (`data/real_256/...`, `data/datasetfake256/not_upscaled/...`) |
| [`df40_external_2000_split.csv`](df40_external_2000_split.csv) | Exactement les **2 000 images DF40** évaluées en Tier 5 (`1 000` real + `1 000` fake, seed `42`) | Relatifs depuis le dossier d'extraction de `val.zip` (`val/real/...`, `val/fake/...`) |

Colonnes principales de `hqreenact_dev_12000_split.csv` :
- `path` : chemin de l'image
- `label` : `0` = réel, `1` = fake
- `attack` : `DaGAN`, `HyperReenact`, `LIA`, `MCNet`, `MRFA`, `TPSMM`
- `family` : `warping` (`DaGAN, LIA, MCNet, MRFA, TPSMM`) ou `latent` (`HyperReenact`)
- `source_id`, `target_id`, `subject_group` : identifiants FFHQ garantissant la séparation des sujets
- `split` : `train`, `val` ou `test`

---

## 3. Source publique de l'échantillon DF40 (2 000 images)

- **Dépôt HuggingFace (Apache-2.0) :** <https://huggingface.co/datasets/pujanpaudel/deepfake_face_classification>
- **Lien direct vers l'archive (`val.zip`, 588 Mo, 1 606 real + 1 606 fake) :**
  <https://huggingface.co/datasets/pujanpaudel/deepfake_face_classification/resolve/main/val.zip>

Après téléchargement et extraction (ex. dans `data/external_df40/`), les chemins de `df40_external_2000_split.csv` pointent directement sur `data/external_df40/val/real/...` et `data/external_df40/val/fake/...`.

---

## 4. Code exact CLIP ViT-L/14 + Classifieur BIOSIG RBF-SVC (déjà dans ce repo)

### Spécifications exactes utilisées
- **Encodeur vision :** `open_clip` `ViT-L-14`, poids `openai`, `visual.proj = None` (token **CLS 1024-d pré-projection**), entrée `224×224` bicubic, normalisation CLIP `(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711))`, normalisation **L2** sur l'hypersphère unité.
- **Classifieur SVC :** `sklearn.svm.SVC(kernel="rbf", gamma="scale", random_state=42)` avec sélection de `C ∈ {0.1, 1.0, 10.0}` sur `val` (AUROC max) et seuil EER figé `thr_val` calibré sur `val`.
- **Folds `cross_family` évalués :**
  - `warping_to_latent` : `train = {DaGAN, MCNet, MRFA, TPSMM}`, `val = {LIA}`, `test = {HyperReenact}`
  - `latent_to_warping` : `train = {HyperReenact}`, `val = {LIA}`, `test = {DaGAN, MCNet, MRFA, TPSMM}`

### Fichiers du dépôt concernés
- **Chargement CLIP ViT-L/14 (1024-d) :** [`src/deepfake_gen/step02_ojha_baselines/s01_vision_backbone_loader.py`](../src/deepfake_gen/step02_ojha_baselines/s01_vision_backbone_loader.py)
- **Extraction & cache des features `.npy` :** [`src/deepfake_gen/step02_ojha_baselines/s02_extract_frozen_vit_features.py`](../src/deepfake_gen/step02_ojha_baselines/s02_extract_frozen_vit_features.py)
- **Entraînement & évaluation `BIOSIG RBF-SVC` (et `RF-1000T`, `Ojha LP`) :** [`src/deepfake_gen/step06_ablations_and_external_eval/s01_biosig_classifiers_and_naive_cnn.py`](../src/deepfake_gen/step06_ablations_and_external_eval/s01_biosig_classifiers_and_naive_cnn.py)
- **Évaluation zero-shot DF40 :** [`src/deepfake_gen/step06_ablations_and_external_eval/s03_external_dataset_builder_and_eval.py`](../src/deepfake_gen/step06_ablations_and_external_eval/s03_external_dataset_builder_and_eval.py)

---

## 5. Installation et commandes rapides

```bash
git clone https://github.com/LouisDple/GAN-deepfake-classification.git
cd GAN-deepfake-classification
python3 -m venv .venv && source .venv/bin/activate
pip install -e . open-clip-torch scikit-learn scipy joblib
```

### A. Pipeline natif du dépôt (extraction CLIP + fit/éval RBF-SVC sur n'importe quel manifeste modifié)
```bash
# 1. Extraire les embeddings CLIP ViT-L/14 (1024-d, L2-normalisés)
python3 -m deepfake_gen.step02_ojha_baselines.s02_extract_frozen_vit_features \
  --manifest handoff_partner/hqreenact_dev_12000_split.csv \
  --root-dir . \
  --backbone clip_vit_l14 \
  --subset-tag custom \
  --degradations clean \
  --output-dir runs/partner_clip_features \
  --device auto

# 2. Entraîner et évaluer BIOSIG RBF-SVC (+ RF-1000T + Ojha LP) sur ces embeddings
python3 -m deepfake_gen.step06_ablations_and_external_eval.s01_biosig_classifiers_and_naive_cnn \
  --mode biosig \
  --manifest handoff_partner/hqreenact_dev_12000_split.csv \
  --features-dir runs/partner_clip_features \
  --subset-tag custom \
  --backbones clip_vit_l14 \
  --output-dir runs/partner_svc_out
```

### B. Script utilitaire direct ([`eval_clip_svc_helper.py`](eval_clip_svc_helper.py))
Permet de scorer directement un manifeste CSV (`path,label`) avec un modèle `.joblib` déjà entraîné (fourni séparément hors-Git, ~7,5 Mo pour les 2 folds CLIP RBF-SVC) ou d'entraîner + évaluer CLIP + RBF-SVC en une commande :

```bash
# Scorer un CSV avec un modèle RBF-SVC .joblib existant
python3 handoff_partner/eval_clip_svc_helper.py \
  --mode score \
  --model path/to/clip_vit_l14_warping_to_latent_biosig_rbf_svc.joblib \
  --manifest handoff_partner/df40_external_2000_split.csv \
  --root-dir data/external_df40 \
  --backbone clip_vit_l14 \
  --device auto

# Entraîner + évaluer CLIP + RBF-SVC directement sur un manifeste (train/val/test)
python3 handoff_partner/eval_clip_svc_helper.py \
  --mode fit-eval \
  --manifest handoff_partner/hqreenact_dev_12000_split.csv \
  --root-dir . \
  --backbone clip_vit_l14 \
  --protocol cross_family \
  --fold warping_to_latent \
  --save-model runs/partner_svc_out/clip_svc.joblib \
  --device auto
```

---

## 6. Fichiers lourds hors-Git (disponibles sur demande / Drive)

- **Modèles CLIP + RBF-SVC déjà entraînés (7,5 Mo total) :**
  - `runs/step06_ablations_and_external_eval/biosig_classifiers/biosig_models/clip_vit_l14_warping_to_latent_biosig_rbf_svc.joblib` (`5,9 Mo`)
  - `runs/step06_ablations_and_external_eval/biosig_classifiers/biosig_models/clip_vit_l14_latent_to_warping_biosig_rbf_svc.joblib` (`1,6 Mo`)
- **Images HQReenact (`not_upscaled 256×256`) :** hors-Git (`.gitignore`), à partager via Drive si non disponibles en local.
