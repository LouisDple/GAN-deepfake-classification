"""
config.py : le SEUL fichier à modifier pour adapter le projet à votre machine.

Organisation des dossiers (d'après vos captures d'écran) :

    <DATA_ROOT>\\datasetfake256\\not_upscaled\\dagan | hyperreenact | lia | mcnet | mrfa | tpsmm   (faux, avant GPEN)
    <DATA_ROOT>\\real_256\\real_256\\DaGAN | Hyperreenact | LIA | MCNET | MRFA | TPSMM   (vrais)

Les images peuvent être dans des sous-dossiers : la recherche est récursive.
Le fichier manifest.csv de real_256 est ignoré par le script (seules les images sont lues).
"""
import os
from pathlib import Path

# --------------------------------------------------------------------------
# 1) Chemins
# --------------------------------------------------------------------------
PROJECT = Path(__file__).resolve().parent

# Dossier racine de vos données (celui qui contient datasetfake256 et real_256).
# Par défaut : Bureau\\ueA26\\sy23\\projet\\githubrepo\\data (Windows français : "Bureau" = "Desktop").
# Si le script ne trouve pas les dossiers (ex. Bureau synchronisé avec OneDrive), cliquez dans la
# barre d'adresse de l'Explorateur, copiez le chemin complet et collez-le ici, OU définissez la
# variable d'environnement HQ_DATA_ROOT.
DATA_ROOT = Path(os.environ.get(
    "HQ_DATA_ROOT",
    str(Path.home() / "Desktop" / "ueA26" / "sy23" / "projet" / "githubrepo" / "data"),
))
FAKE_ROOT = DATA_ROOT / "datasetfake256" / "not_upscaled"
# Gère automatiquement les deux structures possibles : data/real_256/real_256 ou data/real_256
_REAL_NESTED = DATA_ROOT / "real_256" / "real_256"
REAL_ROOT = _REAL_NESTED if _REAL_NESTED.exists() else (DATA_ROOT / "real_256")

CACHE_DIR = PROJECT / "cache"          # embeddings (.npy)
RESULTS_DIR = PROJECT / "results"      # tableaux CSV et figures
HEATMAPS_DIR = RESULTS_DIR / "heatmaps"  # cartes d'attention / heatmaps diagnostiques (Phase 2e)
MANIFEST = PROJECT / "subset_manifest.csv"   # liste des images retenues + split
# Phase 2 : vrais appariés (matched reals).
# Si vous disposez déjà d'un dossier de vrais appariés (même prétraitement / pipeline que les faux),
# renseignez son chemin ici (ou via la variable d'environnement HQ_PAIRED_REAL_ROOT).
# Sinon, laissez None : 07_phase2_paired_reals.py générera automatiquement des vrais appariés
# calibrés sur les statistiques bas-niveau des faux, mis en cache dans PAIRED_REAL_CACHE_DIR.
PAIRED_REAL_ROOT = Path(os.environ["HQ_PAIRED_REAL_ROOT"]) if os.environ.get("HQ_PAIRED_REAL_ROOT") else None
PAIRED_REAL_CACHE_DIR = CACHE_DIR / "paired_reals"

CACHE_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# --------------------------------------------------------------------------
# 2) Paramètres généraux
# --------------------------------------------------------------------------
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
SEED = 42
IMG_SIZE = 224                         # taille d'entrée des modèles (CLIP/DINOv2)
DEFAULT_LAYERS = [4, 6, 8, 10, 12]     # couches extraites en phase 1 et sondées en phase 2
PHASE2_C_GRID = [0.01, 0.1, 1.0, 10.0] # grille de régularisation C (sélection sur val)

# Proportions train / val / test, appliquées PAR SUJET (voir common.split_of)
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)

# --------------------------------------------------------------------------
# 3) Description des datasets
# --------------------------------------------------------------------------
# Chaque "source" = (label, nom, dossier)
#   label : 0 = vrai (bona fide), 1 = faux
#   nom   : nom de l'attaque ("real" pour les vrais)
# n_fake_per_source : nombre d'images faux prises PAR attaque dans le sous-échantillon.
#   Le nombre de vrais est ensuite choisi pour que le jeu soit équilibré (50/50).
# group_regex : expression régulière (groupe 1) qui extrait l'identifiant du SUJET
#   depuis le nom de fichier. None => on utilise le nom de fichier sans extension.
#   Ce paramètre est important : voir le rapport d'audit (recouvrement des sujets).

DATASETS = {
    "HQReenact": {
        "enabled": True,
        "group_regex": None,
        "n_fake_per_source": 500,      # 6 attaques x 500 = 3000 faux  +  3000 vrais (6 x 500)
        "sources": [
            # Vrais : un dossier par attaque (probablement les images "source" associées).
            # Noms "real_xxx" : tous les sources dont le nom commence par "real" sont des vrais.
            (0, "real_dagan",        REAL_ROOT / "DaGAN"),
            (0, "real_hyperreenact", REAL_ROOT / "Hyperreenact"),
            (0, "real_lia",          REAL_ROOT / "LIA"),
            (0, "real_mcnet",        REAL_ROOT / "MCNET"),
            (0, "real_mrfa",         REAL_ROOT / "MRFA"),
            (0, "real_tpsmm",        REAL_ROOT / "TPSMM"),
            # Faux (avant upscaling GPEN)
            (1, "DaGAN",        FAKE_ROOT / "dagan"),
            (1, "HyperReenact", FAKE_ROOT / "hyperreenact"),
            (1, "LIA",          FAKE_ROOT / "lia"),
            (1, "MCNet",        FAKE_ROOT / "mcnet"),
            (1, "MRFA",         FAKE_ROOT / "mrfa"),
            (1, "TPSMM",        FAKE_ROOT / "tpsmm"),
        ],
    },
    # Datasets externes (cross-dataset). Mettez enabled=True quand vos dossiers sont prêts.
    "DF40": {
        "enabled": False,
        "group_regex": None,
        "n_fake_per_source": 1000,
        "sources": [
            (0, "real",     DATA_ROOT / "DF40" / "real"),
            (1, "fake_all", DATA_ROOT / "DF40" / "fake"),
        ],
    },
    "DFF": {
        "enabled": False,
        "group_regex": None,
        "n_fake_per_source": 500,
        "sources": [
            (0, "real",     DATA_ROOT / "DFF" / "real"),
            (1, "fake_all", DATA_ROOT / "DFF" / "fake"),
        ],
    },
}