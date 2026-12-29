#!/usr/bin/env python3
"""Construit la présentation finale complète (15 slides, français clair) en 3 formats synchronisés :
  - Presentation_Finale_Deepfake_GAN.html (autonome, interactif, notes [S], grille [O], impression PDF)
  - Presentation_Finale_Deepfake_GAN.pptx (16:9 natif avec Speaker Notes PowerPoint intégrées)
  - Presentation_Finale_Deepfake_GAN.md   (Markdown compatible Marp avec notes présentateur)

Source unique de vérité : toutes les données proviennent des artefacts officiels (Étapes 1 à 6.5).
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

REPO = Path(__file__).resolve().parents[3]
OUT_DIR = REPO / "deliverables" / "final_presentation"
FIG_DIR = OUT_DIR / "figures"

# Palette exécutive unifiée
HEX = {
    "navy": "#0F172A",
    "navy_mid": "#1E293B",
    "slate": "#334155",
    "muted": "#64748B",
    "border": "#CBD5E1",
    "grid": "#E2E8F0",
    "bg": "#F8FAFC",
    "white": "#FFFFFF",
    "blue": "#2563EB",
    "blue_light": "#DBEAFE",
    "emerald": "#059669",
    "emerald_light": "#D1FAE5",
    "amber": "#D97706",
    "amber_light": "#FEF3C7",
    "crimson": "#DC2626",
    "crimson_light": "#FEE2E2",
    "purple": "#7C3AED",
    "purple_light": "#EDE9FE",
    "teal": "#0D9488",
    "teal_light": "#CCFBF1",
}


def rgb(key_or_hex: str) -> RGBColor:
    h = HEX.get(key_or_hex, key_or_hex).lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


# ---------------------------------------------------------------------------
# CONTENU SOURCE UNIQUE DES 15 SLIDES
# ---------------------------------------------------------------------------
SLIDES: list[dict[str, Any]] = [
    # ========================== ACTE 1 : IDÉE & ENJEU ======================
    {
        "num": 1,
        "section": "ACTE 1 · IDÉE & ENJEU",
        "layout": "hero",
        "title": "Détecter les deepfakes faciaux\nau-delà des illusions",
        "subtitle": "De l'audit des raccourcis initiaux jusqu'au benchmark externe DF40 (Étapes 1 à 6.5)",
        "meta": "Projet Machine Learning · Classification de deepfakes GAN & face reenactment · Dataset HQReenact & DF40",
        "kpis": [
            ("69 988 → 12 000", "Portraits vérifiés", "Échantillon équilibré\n0 fuite d'identité", "blue"),
            ("50,5 % → 5,0 %", "Erreur sous JPEG", "10× plus robuste que\nResNet-50 (seuil figé)", "emerald"),
            ("13,1 % – 14,7 %", "Test externe DF40", "Zéro-shot total (n = 2 000)\ncontre 29,1 % dans le papier", "purple"),
        ],
        "notes": (
            "Bienvenue à tous. Aujourd'hui, je vous raconte l'intégralité de notre projet de détection de deepfakes faciaux — "
            "c'est-à-dire des visages animés ou générés artificiellement par intelligence artificielle. "
            "Notre fil rouge est simple : obtenir un score de 100 % en laboratoire est très facile, mais construire un détecteur "
            "qui tient vraiment face à des photos compressées et à des IA jamais vues est beaucoup plus dur. "
            "Ces quinze diapositives retracent tout le chemin parcouru, de nos premières alertes méthodologiques jusqu'aux résultats "
            "finaux de l'Étape 6.5, en toute transparence — y compris là où nos modèles perdent du terrain. "
            "Question possible — « Pourquoi travailler sur 12 000 images plutôt que 70 000 ? » : parce que notre échantillon stratifié "
            "reproduit les proportions par outil à moins de 0,002 % près et la distribution de netteté des 69 988 images (test KS p = 0,93), "
            "tout en permettant des tests rigoureux et rapides."
        ),
    },
    {
        "num": 2,
        "section": "ACTE 1 · IDÉE & ENJEU",
        "layout": "figure_right",
        "title": "Un détecteur utile doit piéger des IA inconnues, pas réciter ses exemples",
        "figure": "fig01_corpus_visages_fr.png",
        "figure_caption": "Mosaïque réelle extraite du corpus HQReenact (256×256 non upscalé).",
        "bullets": [
            ("Défi réel", "Les faux de demain viendront de générateurs absents de l'entraînement."),
            ("Notre terrain", "6 générateurs répartis en 2 familles : warping et StyleGAN2."),
            ("Exigence clé", "Réglages de départ honnêtes sur images brutes non restaurées."),
        ],
        "so_what": (
            "On voit dès l'œil nu que les vrais portraits (en haut à gauche) sont nettement plus nets que les faux, "
            "et qu'environ 6,3 % des rendus HyperReenact sont du bruit gris corrompu : "
            "cela prouve qu'il faut auditer les images avant d'entraîner le moindre modèle."
        ),
        "notes": (
            "Avant de parler d'algorithmes, regardons simplement les images. À l'écran, vous voyez un vrai portrait issu de la base FFHQ, "
            "sa version volontairement floutée pour nos tests de contrôle, et cinq faux produits par des IA de réanimation faciale "
            "(face reenactment : on transfère l'expression d'une personne sur le visage d'une autre). "
            "Cinq outils reposent sur le « warping » (déformation des pixels) et un seul — HyperReenact — utilise StyleGAN2 (reconstruction par réseau latent). "
            "Regardez surtout deux détails qui comptent pour la suite : les faux sont beaucoup plus doux que les vrais, "
            "et la case bordée de rouge en haut à droite est un fichier HyperReenact totalement raté (bruit gris statique). "
            "Question possible — « Pourquoi ne pas utiliser les images upscalées 1024×1024 du papier original ? » : "
            "parce que le logiciel de restauration GPEN1024 ajoute sa propre signature visuelle, ce qui masque les traces réelles des générateurs."
        ),
    },
    {
        "num": 3,
        "section": "ACTE 1 · IDÉE & ENJEU",
        "layout": "figure_right",
        "title": "Nos premiers scores à 100 % cachaient trois raccourcis trompeurs",
        "figure": "fig02_piege_raccourcis_fr.png",
        "figure_caption": "Résultats de l'audit initial (Phases 0–2) sur vrais bruts vs vrais floutés.",
        "bullets": [
            ("Raccourci netteté", "Sans IA, la netteté seule atteint 98,8 % (vs 98,1 % en audit)."),
            ("Seuil fragile", "Sur un outil inconnu (LIA), jusqu'à 40 % passent inaperçus."),
            ("Regard biaisé", "En Phase 1, 83 % de l'attention visait le décor."),
        ],
        "so_what": (
            "Flouter légèrement les vrais portraits fait tomber le score de netteté de 98,8 % à 57,5 % (quasi hasard) : "
            "cela prouve qu'un score parfait en début de projet peut reposer sur une triche involontaire."
        ),
        "notes": (
            "Voici la découverte qui a orienté toute la suite du projet. Très tôt, nos modèles affichaient presque 100 % de réussite. "
            "Au lieu de crier victoire, nous avons joué au détective. "
            "À gauche : une simple formule mathématique de netteté (variance du laplacien, sans réseau de neurones) sépare vrais et faux à 98,1 % ! "
            "Dès qu'on floute légèrement les vrais pour égaler la douceur des faux, cette formule s'effondre à 57,5 % — presque un pile ou face. "
            "À droite : deux failles invisibles dans les scores globaux. D'abord, sur un générateur jamais vu (LIA), l'alarme verrouillée rate "
            "13,3 % des faux en couche 12 et jusqu'à 40 % en couche 8. Ensuite, nos cartes d'attention montraient que l'IA regardait surtout le fond (83 % hors visage, contre 66,3 % pour un regard neutre). "
            "Question possible — « Comment un modèle peut-il avoir un score de classement parfait tout en ratant 40 % des faux ? » : "
            "imaginez classer des copies sans fixer la moyenne : tous les faux restent légèrement au-dessus des vrais, mais tombent sous la barre de décision fixée trop haut."
        ),
    },
    # ========================== ACTE 2 : MÉTHODOLOGIE ======================
    {
        "num": 4,
        "section": "ACTE 2 · MÉTHODOLOGIE",
        "layout": "figure_top",
        "title": "Six étapes progressives : verrouiller les données, geler, adapter, puis prouver",
        "figure": "fig03_pipeline_etapes1_6_fr.png",
        "figure_caption": "Architecture complète du pipeline — de l'audit initial jusqu'au benchmark externe DF40.",
        "bullets": [
            ("Logique incrémentale", "Chaque étape corrige un défaut mesuré à l'étape précédente."),
            ("Frugalité GPU", "On réutilise les représentations gelées avant tout réglage léger."),
            ("Preuve causale", "L'Étape 6 isole chaque ingrédient sur le même protocole."),
        ],
        "so_what": (
            "Ce pipeline évite la boîte noire : on passe d'un diagnostic des biais à un test externe zéro-shot sur DF40, "
            "en mesurant exactement combien chaque décision apporte — ou coûte."
        ),
        "notes": (
            "Ce schéma résume l'ensemble du projet en un coup d'œil. Plutôt que de lancer un gigantesque réseau à l'aveugle, "
            "nous avons avancé par paliers vérifiables. "
            "Après le diagnostic des pièges, l'Étape 1 verrouille les données pour éliminer toute fuite d'identité. "
            "L'Étape 2 établit des références solides avec de grands modèles visuels totalement gelés (méthode Ojha, 2023). "
            "L'Étape 3 teste un réglage ultra-léger de 0,0345 % du modèle avec recadrage du visage et entraînements sous flou et compression (méthode GenD, 2025). "
            "Les Étapes 4 et 5 combinent CLIP et DINOv2 et inspectent où le modèle regarde vraiment. "
            "Enfin, les Étapes 6 et 6.5 jouent le rôle de juge final : ablations une variable à la fois, vrais portraits appariés FFHQ et test externe sur DF40. "
            "Question possible — « Pourquoi autant d'étapes au lieu de tester directement le meilleur modèle ? » : "
            "sans étapes intermédiaires, impossible de savoir si un gain vient du recadrage, des données, de l'algorithme ou d'un simple biais."
        ),
    },
    {
        "num": 5,
        "section": "ACTE 2 · MÉTHODOLOGIE",
        "layout": "cards_table",
        "title": "Zéro fuite d'identité et seuil verrouillé : les règles d'un test honnête",
        "cards": [
            ("1. Aucune fuite d'identité", "12 000 images (8 400 train / 1 800 val / 1 800 test). Aucune personne source ou cible partagée entre groupes.", "blue"),
            ("2. Échantillon fidèle", "Reproduit les 69 988 images totales : écart maximal de proportion par outil = 0,002 % (tests KS p > 0,09).", "emerald"),
            ("3. Seuil d'alarme figé", "Le seuil de décision est réglé sur un générateur de validation inédit, puis figé sans jamais regarder le test.", "amber"),
            ("4. Métriques réalistes", "En plus de l'AUROC (classement global), on mesure toujours D-EER (%) et l'erreur réelle à seuil verrouillé.", "purple"),
        ],
        "table_headers": ["Protocole d'évaluation", "Ce qu'il simule", "Difficulté", "Folds évalués"],
        "table_rows": [
            ["Intra-domaine (Tier 1)", "Mêmes outils à l'entraînement et au test", "Facile (référence papier)", "6 générateurs vus"],
            ["Transfert 1 → 5", "Entraîné sur 1 seul outil, testé sur 5 inédits", "Élevée", "6 × 5 paires"],
            ["LOAO imbriqué (4-1-1)", "4 train / 1 val (seuil) / 1 test jamais vu", "Très stricte", "6 générateurs"],
            ["Cross-Family", "Warping ↔ StyleGAN2 (HyperReenact)", "Changement de famille", "2 folds asymétriques"],
        ],
        "glossary": "Repères :  D-EER = taux d'erreur équilibré (fausses alertes = faux ratés)  ·  Fold = un découpage entraînement/test.",
        "so_what": (
            "En combinant séparation stricte par identité et seuil figé sur validation inédite, "
            "les scores ne peuvent plus être gonflés artificiellement par mémorisation des visages ou réglage triché."
        ),
        "notes": (
            "Cette diapositive explique les garde-fous mis en place dès l'Étape 1. "
            "En deepfake, une erreur classique consiste à découper les images au hasard : le même visage finit alors dans l'entraînement et dans le test, "
            "et le modèle mémorise simplement la personne au lieu de repérer la falsification. Nous avons donc séparé strictement les identités sources ET cibles. "
            "Deuxième règle cruciale : le seuil d'alarme — c'est-à-dire la frontière entre « vrai » et « faux » — est toujours fixé sur un générateur tenu à part, puis verrouillé. "
            "Regardez le tableau : nous ne nous contentons jamais du test facile (intra-domaine) ; nous imposons quatre épreuves graduées jusqu'au saut entre familles d'IA. "
            "Notez un point d'honnêteté sur « Cross-Family » : le sens warping → latent dispose de 5 600 images d'entraînement, tandis que le sens inverse n'en a que 1 400 (HyperReenact seul). "
            "Question possible — « Que signifie exactement D-EER ? » : c'est le taux d'erreur au point d'équilibre idéal où l'on commet autant de fausses alertes que de faux ratés."
        ),
    },
    {
        "num": 6,
        "section": "ACTE 2 · MÉTHODOLOGIE",
        "layout": "three_pillars",
        "title": "Réglage chirurgical de 0,03 % du modèle : garder la culture générale, gagner l'armure",
        "pillars": [
            ("CNN classique naïf", "Baseline 0 · ResNet-50", "crimson", "100 % des poids (~23,5 M)", [
                "Images brutes 256×256, sans flou ni JPEG.",
                "Apprend vite les raccourcis locaux.",
                "Sert de témoin d'échec en conditions réelles.",
            ]),
            ("Modèles fondation gelés", "Ojha (2023) & BIOSIG exact", "blue", "0 % du backbone modifié", [
                "CLIP (sémantique) et DINOv2 (géométrie).",
                "Simple frontière linéaire, RBF-SVC ou voisins.",
                "Préserve toute la culture visuelle générale.",
            ]),
            ("Adaptation ultra-légère", "GenD / LN-Only (2025) & Fusion", "emerald", "0,0345 % des poids (< 1 Mo)", [
                "Seules les normalisations LayerNorm bougent.",
                "Recadrage visage + entraînements JPEG/flou.",
                "Fusion 50/50 de CLIP et DINOv2 sans surcoût.",
            ]),
        ],
        "glossary": (
            "Repères :  Backbone = grand modèle pré-entraîné  ·  LayerNorm = réglage d'échelle interne  ·  "
            "RBF-SVC = frontière courbe légère  ·  Généralisation = réussir sur des données inédites."
        ),
        "so_what": (
            "Geler 99,97 % de CLIP et n'ajuster que ses réglages d'échelle (LayerNorm) évite l'« oubli catastrophique » : "
            "le modèle apprend à résister à la compression sans détruire ses repères visuels universels."
        ),
        "notes": (
            "Comment passer d'une photo à une décision fiable ? Nous avons confronté trois philosophies très différentes. "
            "À gauche, l'approche classique (ResNet-50) : on réentraîne tout le réseau sur nos images brutes. C'est rapide en laboratoire, mais très vulnérable aux raccourcis. "
            "Au milieu, la philosophie Ojha / BIOSIG : on prend deux géants visuels pré-entraînés — CLIP, qui comprend le sens global d'une image grâce au texte, "
            "et DINOv2, expert en géométrie et textures locales — et on ne touche à AUCUN de leurs paramètres. On pose juste un classifieur léger par-dessus. "
            "À droite, la philosophie GenD : on garde 99,97 % du géant gelé et on n'ajuste que ses minuscules boutons d'échelle internes (les LayerNorm, soit 0,0345 % des poids, moins d'un mégaoctet !), "
            "tout en recadrant le visage et en simulant flou et compression JPEG pendant l'entraînement. "
            "Question possible — « Pourquoi CLIP et DINOv2 ensemble ? » : CLIP excelle sur la cohérence sémantique globale, DINOv2 sur la finesse des textures faciales — leurs erreurs ne coïncident pas."
        ),
    },
    {
        "num": 7,
        "section": "ACTE 2 · MÉTHODOLOGIE",
        "layout": "two_blocks",
        "title": "L'Étape 6 isole chaque choix et ajoute l'appariement FFHQ et le test DF40",
        "left_title": "Étape 6 — Échelle causale (1 variable à la fois)",
        "left_items": [
            ("B0 · ResNet-50 brut", "Mesure l'effondrement d'un CNN naïf sous dégradation."),
            ("B1 / A1 · Gelés bruts", "Reproduit exactement BIOSIG (SVC, RF-1000T) et Ojha."),
            ("A2 · Gelé + crop/aug", "Isole le seul effet du recadrage et des perturbations."),
            ("A3 · LN-Only + CE", "Teste l'adaptation légère sans perte hypersphérique."),
            ("A4 · Full GenD", "Ajoute alignement et uniformité sur la sphère L2."),
            ("O1 / NC · Contrôles", "LoRA Q/V (0,13 %) et réentraînement total (100 %)."),
        ],
        "right_title": "Étape 6.5 — 4 leviers fidèles aux articles & Tier 5",
        "right_items": [
            ("4 200 vrais FFHQ appariés", "Exactes photos sources d'entraînement (100 % match, 0 fuite vers val/test)."),
            ("5 générateurs multi-familles", "4 warping + HyperReenact ensemble vers LIA inédit (1 fold)."),
            ("Représentations Ojha exactes", "768d projeté, 1024d CLS, multi-couches (L12+18+24) + SLERP."),
            ("Benchmark externe DF40", "n = 2 000 images (512 px, sans double recadrage), IC bootstrap 95 %."),
        ],
        "glossary": (
            "Repères :  CE = erreur classique  ·  LoRA = petits adaptateurs d'attention  ·  "
            "SLERP = mélange géométrique  ·  RF-1000T = 1 000 arbres  ·  Bootstrap = marge d'incertitude 95 %."
        ),
        "so_what": (
            "Grâce à cette double rigueur (56 modèles-folds testés sur DF40, 34 méthodes uniques), "
            "chaque amélioration ou perte de score s'explique par une cause chiffrée plutôt que par une intuition."
        ),
        "notes": (
            "Voici le cœur expérimental des Étapes 6 et 6.5. Quand un résultat est surprenant, on ne devine pas : on change une seule variable à la fois. "
            "La colonne de gauche montre notre échelle causale : partir de ResNet-50 brut, ajouter les modèles gelés, puis ajouter le recadrage et les augmentations (A2), "
            "puis activer les LayerNorm seuls (A3), puis la perte complète GenD (A4), et enfin comparer à deux témoins — LoRA sur l'attention et le réentraînement total (NC) comme contrôle négatif. "
            "La colonne de droite résume les quatre renforts fidèles aux papiers ajoutés à l'Étape 6.5 : récupérer exactement les 4 200 vrais portraits FFHQ d'origine pour l'entraînement apparié "
            "(afin de montrer au modèle le vrai et le faux du même visage !), entraîner sur 5 générateurs des deux familles au lieu d'un seul, tester les dimensions exactes d'Ojha, "
            "et évaluer l'ensemble zéro-shot sur le jeu externe DF40 (2 000 images équilibrées, sans double recadrage, avec intervalles de confiance à 95 %). "
            "Question possible — « L'appariement FFHQ n'introduit-il aucune fuite ? » : vérifié automatiquement — les 4 200 vrais appariés ne touchent strictement que le split d'entraînement."
        ),
    },
    # ========================== ACTE 3 : RÉSULTATS CLÉS ====================
    {
        "num": 8,
        "section": "ACTE 3 · RÉSULTATS CLÉS",
        "layout": "figure_right",
        "title": "Sous compression JPEG, l'adaptation légère réduit l'erreur par 6,5× à 10×",
        "figure": "fig04_echelle_causale_jpeg_fr.png",
        "figure_caption": "Même split cross-family (2 folds), seuil verrouillé sur la validation propre.",
        "bullets": [
            ("ResNet-50 s'effondre", "50,5 % d'erreur (97,6 % de fausses alertes) : hasard pur."),
            ("Gelés bruts fragiles", "Ojha linéaire : 33,0 % ; BIOSIG SVC : 26,3 %."),
            ("Champion A3 LN-Only", "5,04 % d'erreur (3,75 % fausses alertes) avec 0,0345 % réglés."),
        ],
        "so_what": (
            "L'essentiel du gain de GenD en petit régime vient du recadrage, des entraînements compressés et des LayerNorms : "
            "la version simplifiée A3 bat même Full GenD (5,04 % contre 7,79 %)."
        ),
        "notes": (
            "Passons aux résultats concrets. Imaginez qu'une image circule sur les réseaux sociaux : elle est automatiquement recompressée en JPEG. "
            "Sur ce graphique, les barres grises représentent l'erreur sur image propre ; les barres colorées montrent l'erreur sur la même image compressée en JPEG qualité 40, "
            "avec l'alarme verrouillée sans réajustement. Le résultat est sans appel : en haut, ResNet-50 explose à 50,5 % d'erreur — il classe presque toutes les vraies photos comme fausses ! "
            "Les modèles gelés sans entraînement au JPEG (Ojha et BIOSIG) perdent aussi fortement (26 à 33 %). "
            "En bas, notre champion A3 (LayerNorm seuls + recadrage + augmentations) divise l'erreur par 10 par rapport à ResNet-50 et par 6,5 par rapport à Ojha linéaire (5,04 %). "
            "Détail scientifiquement précieux : A3 fait mieux que la version complète Full GenD (7,79 %), preuve qu'à cette taille de dataset, la simplicité gagne. "
            "Question possible — « Pourquoi l'erreur propre monte-t-elle un peu (0,12 % → 2,58 %) pour A3 ? » : parce que A3 n'a plus le droit de tricher sur le flou natif et le décor."
        ),
    },
    {
        "num": 9,
        "section": "ACTE 3 · RÉSULTATS CLÉS",
        "layout": "figure_top",
        "title": "La fusion par rang sauve les modèles gelés (3,67 % JPEG) ; le réentraînement total échoue",
        "figure": "fig05_robustesse_degradations_fr.png",
        "figure_caption": "Gauche : erreur à seuil verrouillé sur 3 stress tests. Droite : validation du contrôle négatif (latent → warping).",
        "bullets": [
            ("Fusion par rang gratuite", "BIOSIG SVC CLIP+DINOv2 : 3,67 % JPEG, 2,17 % flou, 1,96 % 64 px."),
            ("Sans réentraînement GPU", "Remplace la moyenne brute (15,6 % → 3,67 % sous JPEG)."),
            ("Oubli catastrophique prouvé", "Tout réentraîner dégrade la validation de 0,33 % à 21,0 %."),
        ],
        "so_what": (
            "À gauche, combiner le rang des scores de deux IA gelées efface presque la dérive de seuil ; "
            "à droite, modifier 100 % des poids fait exploser l'erreur dès l'époque 2 — justifiant le gel à 99,97 %."
        ),
        "notes": (
            "Deux résultats majeurs se répondent sur cette diapositive. "
            "À gauche, nous avons testé une astuce post-hoc totalement gratuite (zéro entraînement GPU) : au lieu de moyenner les scores bruts de CLIP et DINOv2 "
            "— qui n'ont pas la même échelle sous compression — on combine leurs classements relatifs (fusion par rang 50/50). "
            "Regardez les barres vertes : sur BIOSIG RBF-SVC, l'erreur JPEG s'écroule de 15,6 % à 3,67 % (2,5 % de fausses alertes seulement), "
            "le flou fort reste à 2,17 % et l'image réduite à 64 pixels descend à 1,96 % ! "
            "À droite, c'est notre contrôle négatif : que se passe-t-il si on débloque 100 % de CLIP (304 millions de paramètres) ? "
            "Sur le fold le plus difficile, l'erreur de validation bondit de 0,33 % à l'époque 1 jusqu'à 21,0 % à l'époque 4. "
            "Question possible — « Alors pourquoi le contrôle négatif affiche-t-il de bons scores en test ? » : "
            "uniquement parce que notre arrêt automatique (early stopping) a sauvegardé l'époque 1, quand les poids étaient encore presque gelés !"
        ),
    },
    {
        "num": 10,
        "section": "ACTE 3 · RÉSULTATS CLÉS",
        "layout": "figure_top",
        "title": "DINOv2 se focalise sur le visage (×3 vs Phase 1) ; LoRA recentre CLIP",
        "figure": "fig06_attention_faciale_patchcam_fr.png",
        "figure_caption": "Cartes Patch-CAM : exemple illustré (1 visage) à gauche ; moyennes globales (24 visages) à droite.",
        "bullets": [
            ("Piège de mesure résolu", "Recadrer à 1,3× change la surface : C/B = 1,00× est neutre."),
            ("DINOv2 ancré sur le visage", "Atteint 1,14× à 1,25× (contre 0,40× en Phase 1 : ×3 mieux)."),
            ("Limite résiduelle de CLIP", "LN-Only garde 0,77× (bords) ; LoRA Q/V remonte à 0,94× / 1,11×."),
        ],
        "so_what": (
            "Normaliser par la surface corrige un faux paradoxe et confirme une vraie limite architecturale : "
            "seul le réglage de l'attention (LoRA Q/V) déplace physiquement le regard de CLIP vers le visage."
        ),
        "notes": (
            "Nous voulions être sûrs que nos meilleurs scores ne venaient pas encore de l'arrière-plan. "
            "Pendant l'analyse, nous avons d'abord corrigé un piège géométrique : sur une image déjà recadrée autour du visage, "
            "une boîte fixe de 58 % coupe le front et le menton et compte 43 % du visage comme du « bord » ! "
            "Nous utilisons donc le ratio C/B normalisé par la surface : en dessous de 1,00×, le modèle regarde trop le décor ; au-dessus de 1,00×, il regarde vraiment le visage. "
            "Les résultats sont limpides : DINOv2 (en vert) vise clairement le visage (1,14× à 1,25×, trois fois mieux que le 0,40× de la Phase 1). "
            "En revanche, CLIP LN-Only entraîné sur warping → latent reste à 0,77× : ses boutons d'échelle ne modifient pas les poids d'attention ! "
            "Activer LoRA sur les projections Q et V corrige en partie ce biais (0,94× en couche finale, soit -4,9 points d'énergie périphérique, et 1,11× en couche 12). "
            "Question possible — « LoRA bat-il LN-Only sur la performance ? » : pas en score global (9,83 % vs 5,04 % sous JPEG), car il adapte plus de paramètres sur un petit dataset."
        ),
    },
    # ========================== ACTE 4 : COMPARAISON ORIGINALE =============
    {
        "num": 11,
        "section": "ACTE 4 · DATASET ORIGINAL",
        "layout": "figure_top",
        "title": "Face au papier HQReenact : parité en intra-domaine, prudence entre niveaux",
        "figure": "fig07_comparaison_5_niveaux_biosig_fr.png",
        "figure_caption": "Comparaison hiérarchisée en 5 niveaux (papier BIOSIG 2026 GPEN1024 vs notre étude 256 px non upscalé).",
        "bullets": [
            ("Niveau 1 : parité exacte", "CLIP SVC : 0,00 % vs 0,19 % papier ; DINOv2 : 0,39 % vs 0,03 %."),
            ("Niveaux 2–3 : valeur ajoutée", "Outils inédits et stress tests JPEG/flou absents du papier."),
            ("Niveau 4 : repère zéro-shot", "Effort (5,03 %) et DeiTFake (40,85 %) ont 0 image HQReenact."),
            ("Niveau 5 : même hiérarchie", "CLIP domine largement DINOv2 sur DF40 dans les deux études."),
        ],
        "so_what": (
            "Comparer nos 0,17 % intra-HQ aux 5,03 % zéro-shot d'Effort serait trompeur : "
            "seul ce classement par niveau garantit une comparaison scientifique équitable avec le papier original."
        ),
        "notes": (
            "Passons à la confrontation honnête avec le papier d'origine du dataset HQReenact (BIOSIG 2026). "
            "Il est essentiel de ne jamais comparer des pommes et des oranges : le papier travaille sur des images upscalées 1024×1024 par GPEN1024 "
            "(avec les 361 rendus ratés HyperReenact supprimés), tandis que nous travaillons sur les sorties brutes 256×256. "
            "Nous avons donc rangé toutes les expériences en cinq niveaux de difficulté. "
            "Au niveau 1 (générateurs vus), notre reproduction exacte retrouve exactement les chiffres du papier (moins de 0,4 % d'erreur). "
            "Aux niveaux 2 et 3, nous comblons des angles morts du papier : générateurs jamais vus et compression sévère. "
            "Au niveau 4, les détecteurs SOTA Effort (5,03 %) et DeiTFake (40,85 %) n'ont jamais vu HQReenact — impossible de dire qu'on les « bat » sur nos tests internes. "
            "Enfin, au niveau 5 (sortir de HQReenact vers DF40), la hiérarchie est identique : CLIP écrase DINOv2. "
            "Question possible — « Pourquoi nos erreurs DF40 (13,1 %) sont-elles plus basses que celles du papier (29,1 %) ? » : "
            "car df40_val_hf est un échantillon léger de 2 000 images déjà recadrées et que nos images brutes évitent le décalage GPEN1024."
        ),
    },
    {
        "num": 12,
        "section": "ACTE 4 · DATASET ORIGINAL",
        "layout": "figure_right",
        "title": "Sur le dataset externe DF40, les modèles gelés dominent — mais l'Étape 6.5 rattrape l'écart",
        "figure": "fig08_confrontation_df40_tier5_fr.png",
        "figure_caption": "Test externe zéro-shot sur df40_val_hf (n = 2 000, 1 000 bootstrap IC 95 %, sans double recadrage).",
        "bullets": [
            ("Podium 100 % gelé", "BIOSIG SVC : 13,12 % ; Ojha LP : 13,58 % (IC qui se recoupent)."),
            ("GenD seul en retrait", "19,32 % (Full GenD) et 19,38 % (A3) en cross-family."),
            ("Rattrapage Étape 6.5", "E2 SVC 13,90 % et P3 LN-Only 14,70 % (5 générateurs*)."),
        ],
        "so_what": (
            "Notre reproduction d'Ojha est un franc succès (statistiquement égale à BIOSIG SVC sur CLIP et devant sur DINOv2), "
            "mais un GenD adapté sur peu d'outils perd en généralisation externe tant qu'il n'est pas diversifié."
        ),
        "notes": (
            "Voici la diapositive la plus honnête et la plus importante de toute la présentation. "
            "Nous avons évalué tous nos modèles zéro-shot sur 2 000 visages externes de DF40 — couvrant d'autres familles comme le face-swapping, la diffusion et l'édition faciale. "
            "Fait crucial : nous avons corrigé le recadrage externe pour qu'aucun modèle ne subisse de double zoom (external_face_crop_applied = False partout). "
            "Verdict sans détour : ce sont les modèles CLIP totalement gelés qui gagnent la médaille d'or — BIOSIG RBF-SVC (13,12 %) et Ojha linéaire (13,58 %, intervalles largement confondus). "
            "Sur DINOv2, Ojha linéaire (26,0 %) bat même les deux classifieurs du papier (28,0 % et 29,9 %). "
            "À l'inverse, nos premiers modèles GenD et A3 entraînés sur 1 à 4 outils de reenactment reculent autour de 19,3 % et souffrent d'une forte dérive de seuil (40 à 49 % d'erreur à seuil figé). "
            "Bonne nouvelle finale : dès l'Étape 6.5, en combinant 5 générateurs et les vrais appariés FFHQ (en violet), E2 remonte à 13,90 % et P3 à 14,70 % ! "
            "Question possible — « Est-ce que GenD était mal codé ? » : non, nos ablations prouvent que c'est un vrai phénomène de spécialisation sur petit dataset."
        ),
    },
    {
        "num": 13,
        "section": "ACTE 4 · DATASET ORIGINAL",
        "layout": "figure_right",
        "title": "Pourquoi GenD perdait sur DF40 — et comment l'Étape 6.5 réconcilie les deux mondes",
        "figure": "fig09_compromis_robustesse_vs_df40_fr.png",
        "figure_caption": "Compromis 2D : erreur JPEG q40 à seuil figé (axe X) vs erreur externe DF40 D-EER (axe Y). *5-gen = 1 fold vers LIA.",
        "bullets": [
            ("Spécialisation étroite", "Adapter CLIP sur 1 à 4 outils dégrade DF40 (13,6 % → 23,0 % même brut)."),
            ("Effet volume clair", "Sur 4 outils, LoRA score 16,1 % ; sur 1 seul, il chute à 26,2 %."),
            ("Zone idéale atteinte*", "E2 [SVC], E1 [LP] et P3 cumulent < 5,5 % JPEG et < 15,5 % DF40."),
        ],
        "so_what": (
            "On ne doit plus choisir entre robustesse compression et transfert externe : "
            "enrichir un modèle sobre avec 5 générateurs variés, des vrais appariés et des augmentations place les modèles dans la zone verte."
        ),
        "notes": (
            "Pourquoi nos premiers modèles GenD perdaient-ils face à BIOSIG sur DF40 ? "
            "Nous avons vérifié trois hypothèses : d'abord, le prétraitement crop/aug seul coûte déjà cher sur DF40 (A2 gelé + crop/aug grimpe à 23,65 % contre 13,58 % pour Ojha brut). "
            "Ensuite, même sans crop ni augmentation, adapter les LayerNorms sur seulement 1 à 4 générateurs de reenactment (A4-raw : 23,02 %) spécialise CLIP sur ce seul sous-domaine "
            "au détriment du face-swap et de la diffusion de DF40 ! L'effet taille est flagrant : LoRA Q/V obtient 16,1 % sur DF40 entraîné sur 4 outils, contre 26,2 % sur 1 seul. "
            "Enfin, l'appariement FFHQ + SLERP seul (P1) améliore un peu le propre et DF40 (19,32 % → 18,70 %) mais dégrade le flou (10,04 % → 13,67 %). "
            "Ce graphique Pareto montre la solution : les modèles de l'Étape 6.5 (en vert, sur 5 générateurs*) combinent enfin les deux qualités : "
            "très robustes au JPEG (3 à 5,3 %) et très forts sur DF40 (13,9 à 15,3 %). "
            "Question possible — « Attention, ces points verts sont sur 1 seul fold ? » : oui, exactement ! C'est indiqué par l'astérisque et c'est une limite que nous assumons à la slide suivante."
        ),
    },
    # ========================== ACTE 5 : LIMITES & CONCLUSION ==============
    {
        "num": 14,
        "section": "ACTE 5 · LIMITES & PERSPECTIVES",
        "layout": "limits_matrix",
        "title": "Quatre limites claires et une feuille de route réaliste pour la suite",
        "rows": [
            ("1. Dérive de seuil externe", "Sur DF40, l'erreur à seuil figé grimpe (39–49 % sur GenD/A3) à cause des faux positifs (70–90 %).", "P1 · Calibration cible", "Normalisation par rang et recalibrage léger sur petit lot cible non étiqueté."),
            ("2. Un seul fold multi-familles", "Les champions Étape 6.5 (E2, P3) sont validés sur 5 outils → LIA (1 fold, n=300).", "P1 · Validation 6 folds", "Étendre le protocole 5 générateurs + apparié aux 6 outils + ajouter un jeu DFF."),
            ("3. Bruit natif HyperReenact", "6,3 % train / 6,7 % test sont des images corrompues (bruit gris), absentes du papier nettoyé.", "P2 · Filtrage qualité", "Détecter et séparer automatiquement les rendus corrompus pour isoler les vrais visages."),
            ("4. Compromis flou & attention", "E3 [LP] souffre sous flou (31,0 % Err ; 23,7 % en SVC) ; CLIP LN-Only reste à 0,77× en w2l.", "P2 · Diversification", "Ajouter flou fort + détecteur facial adaptatif et tester sur des vidéos réelles / diffusion."),
        ],
        "so_what": (
            "Aucun résultat n'est définitif tant que le seuil externe et la diversité des jeux de test ne sont pas sécurisés : "
            "la priorité n°1 est la calibration en production et la validation sur plusieurs datasets externes (DF40 + DFF)."
        ),
        "notes": (
            "Pour rester pleinement rigoureux, cette diapositive met face à face nos quatre limites mesurées et nos quatre pistes d'amélioration priorisées. "
            "Priorité numéro 1 : la dérive de seuil en transfert externe. Sur DF40, le classement (D-EER) de P3 est excellent à 14,7 %, mais avec son seuil figé sur HQReenact, "
            "il déclenche 70 % de fausses alertes (39 % d'erreur globale) ! La fusion par rang ou un recalibrage sans étiquette sur un petit lot du nouveau domaine corrige déjà ce problème. "
            "Deuxième priorité : nos meilleurs résultats Étape 6.5 reposent sur un seul fold (5 outils vers LIA, 300 images de test) — il faudra le généraliser aux 6 outils et télécharger DFF "
            "pour compléter le niveau 5 du papier original. "
            "Troisième point : nettoyer ou isoler les ~6,5 % de rendus corrompus HyperReenact. "
            "Quatrième point : renforcer la tolérance au flou fort (où E3 multi-couches monte à 31 % d'erreur) et étendre le benchmark aux images générées par modèles de diffusion récents. "
            "Question possible — « Si vous ne deviez lancer qu'une seule action demain ? » : évaluer E2 et P3 en validation croisée complète 6 folds + DFF avec calibration de seuil dédiée."
        ),
    },
    {
        "num": 15,
        "section": "ACTE 5 · CONCLUSION",
        "layout": "closing",
        "title": "Quatre leçons durables pour détecter les deepfakes avec rigueur",
        "takeaways": [
            ("01", "Douter des « 100 % »", "Un test facile masque toujours un raccourci (netteté 98,1 %, décor 83 %, faux ratés 40 %).", "crimson"),
            ("02", "Geler protège la généralisation", "Ojha CLIP gelé égale BIOSIG sur DF40 (13,58 % vs 13,12 %) et bat le papier sur DINOv2.", "blue"),
            ("03", "La sobriété bat la force brute", "Ajuster 0,0345 % + aug divise l'erreur JPEG par 10× ; tout réentraîner provoque l'oubli.", "emerald"),
            ("04", "Diversifier réconcilie les objectifs", "5 générateurs + vrais FFHQ appariés réunissent robustesse JPEG (3,0–5,3 %) et DF40 (13,9–15,3 %).", "purple"),
        ],
        "recommendation": (
            "Recommandation opérationnelle :  Privilégier un détecteur sobre CLIP (E2 Ojha + Aug + Apparié ou P3 LN-Only + Apparié) "
            "couplé à une fusion par rang CLIP+DINOv2 (3,67 % JPEG, 2,17 % flou, 1,96 % 64 px) et une calibration du seuil cible."
        ),
        "closing_cta": "Merci pour votre attention — place aux questions et à la discussion critique.",
        "notes": (
            "Pour conclure, si vous ne deviez retenir que quatre idées de ce projet : "
            "Un : méfiez-vous toujours des scores parfaits au démarrage — c'est notre audit initial qui a sauvé la crédibilité de l'étude. "
            "Deux : les modèles fondation gelés restent redoutablement efficaces pour sortir de son domaine d'entraînement — notre reproduction d'Ojha égale exactement la référence BIOSIG sur DF40. "
            "Trois : en régime de données limité, la chirurgie légère (0,0345 % des paramètres) et les bonnes augmentations écrasent à la fois ResNet-50 et le réentraînement total. "
            "Quatre : la vraie percée vient du duo diversité des générateurs + vrais portraits appariés + calibration du seuil. "
            "Notre recommandation concrète pour un déploiement réaliste est écrite en bas : combiner un socle sobre (E2 ou P3), une fusion par rang CLIP+DINOv2 et un suivi de la dérive de seuil. "
            "Je vous remercie et je suis ravi de répondre à toutes vos questions. "
            "Question possible — « Quel modèle déployer dès demain si vous n'en gardez qu'un ? » : "
            "si la priorité est le transfert vers des domaines inconnus, CLIP gelé + fusion par rang ; "
            "si l'on maîtrise 5 générateurs et l'appariement FFHQ, E2 ou P3 avec calibration du seuil cible."
        ),
    },
]


# ---------------------------------------------------------------------------
# GÉNÉRATEUR 1 : HTML5 INTERACTIF AUTONOME
# ---------------------------------------------------------------------------
def build_html() -> Path:
    slides_html = []
    for s in SLIDES:
        sec = html.escape(s["section"])
        title = html.escape(s["title"]).replace("\n", "<br>")
        num = s["num"]
        lay = s["layout"]

        if lay == "hero":
            kpi_cards = "".join(
                f'<div class="kpi-card kpi-{c}"><div class="kpi-val">{html.escape(v)}</div>'
                f'<div class="kpi-lbl">{html.escape(l)}</div>'
                f'<div class="kpi-sub">{html.escape(sub).replace(chr(10), "<br>")}</div></div>'
                for v, l, sub, c in s["kpis"]
            )
            body = f"""
            <div class="hero-wrap">
              <div class="pill pill-dark">{sec}</div>
              <h1 class="hero-title">{title}</h1>
              <p class="hero-sub">{html.escape(s["subtitle"])}</p>
              <div class="kpi-row">{kpi_cards}</div>
              <p class="hero-meta">{html.escape(s["meta"])}</p>
            </div>"""
            cls = "slide slide-dark"

        elif lay == "figure_right":
            blts = "".join(
                f'<li><span class="b-key">{html.escape(k)}</span><span class="b-txt">{html.escape(t)}</span></li>'
                for k, t in s["bullets"]
            )
            body = f"""
            <div class="s-head"><span class="pill">{sec}</span><h2>{title}</h2></div>
            <div class="grid-fig-right">
              <div class="col-img">
                <img src="figures/{html.escape(s["figure"])}" alt="{html.escape(s["title"])}" />
                <div class="fig-cap">{html.escape(s["figure_caption"])}</div>
              </div>
              <div class="col-text">
                <ul class="clean-list">{blts}</ul>
                <div class="sowhat"><span class="sw-tag">Et alors ?</span><p>{html.escape(s["so_what"])}</p></div>
              </div>
            </div>"""
            cls = "slide"

        elif lay == "figure_top":
            blts = "".join(
                f'<div class="mini-bullet"><strong>{html.escape(k)}</strong><span>{html.escape(t)}</span></div>'
                for k, t in s["bullets"]
            )
            body = f"""
            <div class="s-head"><span class="pill">{sec}</span><h2>{title}</h2></div>
            <div class="top-img-wrap">
              <img src="figures/{html.escape(s["figure"])}" alt="{html.escape(s["title"])}" />
            </div>
            <div class="mini-bullet-row" style="grid-template-columns:repeat({len(s["bullets"])},1fr);">{blts}</div>
            <div class="sowhat sowhat-bar"><span class="sw-tag">Et alors ?</span><p>{html.escape(s["so_what"])}</p></div>"""
            cls = "slide"

        elif lay == "cards_table":
            cards = "".join(
                f'<div class="info-card border-{c}"><h4>{html.escape(t)}</h4><p>{html.escape(d)}</p></div>'
                for t, d, c in s["cards"]
            )
            ths = "".join(f"<th>{html.escape(h)}</th>" for h in s["table_headers"])
            trs = "".join(
                "<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in row) + "</tr>"
                for row in s["table_rows"]
            )
            gl_h = f'<div class="glossary-box">{html.escape(s["glossary"])}</div>' if s.get("glossary") else ""
            body = f"""
            <div class="s-head"><span class="pill">{sec}</span><h2>{title}</h2></div>
            <div class="cards-4">{cards}</div>
            <table class="clean-table"><thead><tr>{ths}</tr></thead><tbody>{trs}</tbody></table>
            {gl_h}
            <div class="sowhat sowhat-bar"><span class="sw-tag">Et alors ?</span><p>{html.escape(s["so_what"])}</p></div>"""
            cls = "slide"

        elif lay == "three_pillars":
            pillars = ""
            for p_title, p_sub, col, param_txt, items in s["pillars"]:
                li = "".join(f"<li>{html.escape(x)}</li>" for x in items)
                pillars += f"""
                <div class="pillar-card pillar-{col}">
                  <div class="pillar-top"><h3>{html.escape(p_title)}</h3><span>{html.escape(p_sub)}</span></div>
                  <div class="pillar-badge">{html.escape(param_txt)}</div>
                  <ul>{li}</ul>
                </div>"""
            body = f"""
            <div class="s-head"><span class="pill">{sec}</span><h2>{title}</h2></div>
            <div class="pillars-3">{pillars}</div>
            <div class="glossary-box">{html.escape(s["glossary"])}</div>
            <div class="sowhat sowhat-bar"><span class="sw-tag">Et alors ?</span><p>{html.escape(s["so_what"])}</p></div>"""
            cls = "slide"

        elif lay == "two_blocks":
            li_l = "".join(
                f'<li><strong>{html.escape(k)}</strong> — {html.escape(v)}</li>'
                for k, v in s["left_items"]
            )
            li_r = "".join(
                f'<li><strong>{html.escape(k)}</strong> — {html.escape(v)}</li>'
                for k, v in s["right_items"]
            )
            gl_h = f'<div class="glossary-box">{html.escape(s["glossary"])}</div>' if s.get("glossary") else ""
            body = f"""
            <div class="s-head"><span class="pill">{sec}</span><h2>{title}</h2></div>
            <div class="two-blocks">
              <div class="block-panel block-blue"><h3>{html.escape(s["left_title"])}</h3><ul>{li_l}</ul></div>
              <div class="block-panel block-purple"><h3>{html.escape(s["right_title"])}</h3><ul>{li_r}</ul></div>
            </div>
            {gl_h}
            <div class="sowhat sowhat-bar"><span class="sw-tag">Et alors ?</span><p>{html.escape(s["so_what"])}</p></div>"""
            cls = "slide"

        elif lay == "limits_matrix":
            rows_h = "".join(
                f'<div class="lim-row"><div class="lim-left"><strong>{html.escape(l_t)}</strong><span>{html.escape(l_d)}</span></div>'
                f'<div class="lim-arrow">→</div>'
                f'<div class="lim-right"><span class="prio-tag">{html.escape(r_t)}</span><span>{html.escape(r_d)}</span></div></div>'
                for l_t, l_d, r_t, r_d in s["rows"]
            )
            body = f"""
            <div class="s-head"><span class="pill">{sec}</span><h2>{title}</h2></div>
            <div class="lim-grid">{rows_h}</div>
            <div class="sowhat sowhat-bar"><span class="sw-tag">Et alors ?</span><p>{html.escape(s["so_what"])}</p></div>"""
            cls = "slide"

        elif lay == "closing":
            t_cards = "".join(
                f'<div class="take-card take-{c}"><div class="take-num">{html.escape(no)}</div>'
                f'<h3>{html.escape(t)}</h3><p>{html.escape(d)}</p></div>'
                for no, t, d, c in s["takeaways"]
            )
            body = f"""
            <div class="closing-wrap">
              <div class="pill pill-dark">{sec}</div>
              <h2 class="closing-title">{title}</h2>
              <div class="take-grid">{t_cards}</div>
              <div class="rec-banner">{html.escape(s["recommendation"])}</div>
              <p class="closing-cta">{html.escape(s["closing_cta"])}</p>
            </div>"""
            cls = "slide slide-dark"
        else:
            raise ValueError(f"Unknown layout: {lay}")

        note_esc = html.escape(s["notes"])
        slides_html.append(
            f'<section class="{cls}" data-slide="{num}" data-title="{html.escape(s["title"].replace(chr(10), " "))}" '
            f'data-notes="{note_esc}">{body}'
            f'<footer class="s-foot"><span>Détection de deepfakes GAN · HQReenact &amp; DF40</span><span>{num} / {len(SLIDES)}</span></footer>'
            f'</section>'
        )

    doc = f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Détection de deepfakes GAN — Présentation finale (Étapes 1 à 6.5)</title>
<style>
  :root {{
    --navy:#0F172A; --navy-mid:#1E293B; --slate:#334155; --muted:#64748B;
    --border:#CBD5E1; --grid:#E2E8F0; --bg:#F8FAFC; --white:#FFFFFF;
    --blue:#2563EB; --blue-l:#DBEAFE; --emerald:#059669; --emerald-l:#D1FAE5;
    --amber:#D97706; --amber-l:#FEF3C7; --crimson:#DC2626; --crimson-l:#FEE2E2;
    --purple:#7C3AED; --purple-l:#EDE9FE; --teal:#0D9488;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "DejaVu Sans", sans-serif;
    background: #020617; color: var(--navy);
    height: 100vh; display: flex; flex-direction: column; align-items: center; justify-content: center;
    overflow: hidden;
  }}
  .stage {{
    position: relative; width: min(96vw, calc(91vh * 16 / 9)); aspect-ratio: 16 / 9;
    box-shadow: 0 24px 64px rgba(0,0,0,0.55); border-radius: 12px; overflow: hidden; background: var(--bg);
  }}
  .slide {{
    display: none; position: absolute; inset: 0; padding: 28px 38px 38px;
    background: var(--bg); flex-direction: column; justify-content: space-between;
  }}
  .slide.active {{ display: flex; }}
  .slide-dark {{
    background: linear-gradient(135deg, #0F172A 0%, #1E293B 60%, #172554 100%);
    color: var(--white);
  }}
  .slide::before {{
    content:""; position:absolute; top:0; left:0; right:0; height:5px;
    background: linear-gradient(90deg, var(--blue), var(--emerald), var(--purple));
  }}
  .s-head {{ margin-bottom: 10px; }}
  .pill {{
    display:inline-block; font-size:0.72vw; font-weight:700; letter-spacing:0.08em;
    color: var(--blue); background: var(--blue-l); padding: 4px 11px; border-radius: 999px; margin-bottom: 7px;
  }}
  .pill-dark {{ background: rgba(59,130,246,0.22); color: #93C5FD; }}
  .s-head h2 {{ font-size: clamp(18px, 1.85vw, 28px); font-weight: 800; color: var(--navy); line-height: 1.18; }}
  .s-foot {{
    position:absolute; bottom:9px; left:38px; right:38px; display:flex; justify-content:space-between;
    font-size: 0.72vw; color: var(--muted); border-top: 1px solid var(--grid); padding-top: 5px;
  }}
  .slide-dark .s-foot {{ color:#94A3B8; border-top-color: rgba(255,255,255,0.14); }}

  /* Hero */
  .hero-wrap {{ display:flex; flex-direction:column; justify-content:center; height:94%; padding: 0 22px; }}
  .hero-title {{ font-size: clamp(28px, 3.4vw, 52px); font-weight:850; line-height:1.12; margin: 12px 0 14px; color:#FFF; }}
  .hero-sub {{ font-size: clamp(14px, 1.35vw, 20px); color:#CBD5E1; max-width:85%; margin-bottom: 30px; line-height:1.4; }}
  .kpi-row {{ display:grid; grid-template-columns: repeat(3, 1fr); gap: 18px; margin-bottom: 24px; }}
  .kpi-card {{
    background: rgba(255,255,255,0.08); border: 1px solid rgba(255,255,255,0.16);
    border-top: 4px solid var(--blue); border-radius: 12px; padding: 18px 20px;
  }}
  .kpi-emerald {{ border-top-color:#34D399; }} .kpi-purple {{ border-top-color:#A78BFA; }}
  .kpi-val {{ font-size: clamp(20px, 2.0vw, 31px); font-weight:850; color:#FFF; margin-bottom:4px; }}
  .kpi-lbl {{ font-size: clamp(12px, 1.0vw, 15px); font-weight:700; color:#93C5FD; margin-bottom:6px; }}
  .kpi-emerald .kpi-lbl {{ color:#6EE7B7; }} .kpi-purple .kpi-lbl {{ color:#DDD6FE; }}
  .kpi-sub {{ font-size: clamp(11px, 0.88vw, 13.5px); color:#CBD5E1; line-height:1.35; }}
  .hero-meta {{ font-size: clamp(11px, 0.88vw, 13.5px); color:#94A3B8; }}

  /* Figure right */
  .grid-fig-right {{ display:grid; grid-template-columns: 1.55fr 0.92fr; gap: 22px; flex:1; align-items:center; min-height:0; padding-bottom: 12px; }}
  .col-img {{ display:flex; flex-direction:column; align-items:center; justify-content:center; height:100%; min-height:0; }}
  .col-img img {{ max-width:100%; max-height: 91%; object-fit:contain; border-radius:8px; border:1px solid var(--grid); background:#FFF; padding:4px; }}
  .fig-cap {{ font-size:0.72vw; color:var(--muted); margin-top:5px; font-style:italic; text-align:center; }}
  .col-text {{ display:flex; flex-direction:column; justify-content:center; gap:16px; }}
  .clean-list {{ list-style:none; display:flex; flex-direction:column; gap:11px; }}
  .clean-list li {{
    background:#FFF; border:1px solid var(--grid); border-left:4px solid var(--blue);
    border-radius:8px; padding:10px 13px; display:flex; flex-direction:column; gap:3px;
  }}
  .b-key {{ font-size: clamp(11.5px, 0.98vw, 15px); font-weight:800; color:var(--navy); }}
  .b-txt {{ font-size: clamp(11px, 0.88vw, 13.5px); color:var(--slate); line-height:1.32; }}

  /* Figure top */
  .top-img-wrap {{ height: 59%; max-height: 59%; display:flex; align-items:center; justify-content:center; overflow:hidden; margin-bottom:8px; }}
  .top-img-wrap img {{ max-width:100%; max-height:100%; height:100%; width:auto; object-fit:contain; border-radius:8px; border:1px solid var(--grid); background:#FFF; padding:3px; }}
  .mini-bullet-row {{ display:grid; gap:10px; margin-bottom:8px; }}
  .mini-bullet {{
    background:#FFF; border:1px solid var(--grid); border-top:3px solid var(--blue);
    border-radius:7px; padding:7px 11px; display:flex; flex-direction:column; gap:2px;
  }}
  .mini-bullet strong {{ font-size: clamp(11px, 0.88vw, 13.5px); color:var(--navy); }}
  .mini-bullet span {{ font-size: clamp(10px, 0.78vw, 12px); color:var(--slate); line-height:1.25; }}

  /* So what */
  .sowhat {{
    background: var(--emerald-l); border-left: 4px solid var(--emerald);
    border-radius: 8px; padding: 9px 13px; display:flex; flex-direction:column; gap:3px;
  }}
  .sowhat-bar {{ flex-direction:row; align-items:center; gap:12px; margin-bottom:10px; }}
  .sw-tag {{
    font-size: clamp(10px, 0.78vw, 12px); font-weight:850; text-transform:uppercase;
    letter-spacing:0.06em; color: var(--emerald); white-space:nowrap;
  }}
  .sowhat p {{ font-size: clamp(10.5px, 0.85vw, 13px); color:#064E3B; line-height:1.32; font-weight:600; }}

  /* Cards + Table (Slide 5) */
  .cards-4 {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-bottom:14px; }}
  .info-card {{ background:#FFF; border:1px solid var(--grid); border-top:4px solid var(--blue); border-radius:9px; padding:12px 13px; }}
  .border-emerald {{ border-top-color:var(--emerald); }} .border-amber {{ border-top-color:var(--amber); }} .border-purple {{ border-top-color:var(--purple); }}
  .info-card h4 {{ font-size: clamp(12px, 0.96vw, 14.5px); font-weight:800; color:var(--navy); margin-bottom:5px; }}
  .info-card p {{ font-size: clamp(10.5px, 0.82vw, 12.5px); color:var(--slate); line-height:1.35; }}
  .clean-table {{ width:100%; border-collapse:collapse; background:#FFF; border-radius:8px; overflow:hidden; margin-bottom:12px; border:1px solid var(--grid); }}
  .clean-table th {{ background:var(--navy); color:#FFF; text-align:left; padding:9px 12px; font-size: clamp(10.5px,0.85vw,13px); }}
  .clean-table td {{ padding:8px 12px; border-bottom:1px solid var(--grid); font-size: clamp(10.5px,0.84vw,12.8px); color:var(--slate); }}
  .clean-table tr:nth-child(even) td {{ background:#F8FAFC; }}
  .clean-table td:first-child {{ font-weight:750; color:var(--navy); }}

  /* Three pillars (Slide 6) */
  .pillars-3 {{ display:grid; grid-template-columns:repeat(3,1fr); gap:16px; flex:1; align-items:stretch; margin: 6px 0 12px; }}
  .pillar-card {{ background:#FFF; border:1px solid var(--grid); border-top:5px solid var(--blue); border-radius:11px; padding:16px; display:flex; flex-direction:column; gap:10px; }}
  .pillar-crimson {{ border-top-color:var(--crimson); }} .pillar-emerald {{ border-top-color:var(--emerald); }}
  .pillar-top h3 {{ font-size: clamp(14px, 1.2vw, 18.5px); font-weight:850; color:var(--navy); }}
  .pillar-top span {{ font-size: clamp(11px, 0.84vw, 13px); color:var(--muted); font-weight:600; }}
  .pillar-badge {{ display:inline-block; align-self:flex-start; font-size: clamp(10.5px, 0.82vw, 12.5px); font-weight:800; padding:4px 10px; border-radius:999px; background:var(--blue-l); color:var(--blue); }}
  .pillar-crimson .pillar-badge {{ background:var(--crimson-l); color:var(--crimson); }}
  .pillar-emerald .pillar-badge {{ background:var(--emerald-l); color:var(--emerald); }}
  .pillar-card ul {{ padding-left:18px; display:flex; flex-direction:column; gap:9px; font-size: clamp(11.5px, 0.92vw, 14px); color:var(--slate); line-height:1.35; }}
  .glossary-box {{ background:#EFF6FF; border:1px solid #BFDBFE; color:#1E3A8A; border-radius:8px; padding:8px 14px; font-size: clamp(10px, 0.8vw, 12px); margin-bottom:10px; }}

  /* Two blocks (Slide 7) */
  .two-blocks {{ display:grid; grid-template-columns:1fr 1fr; gap:18px; flex:1; margin:6px 0 12px; }}
  .block-panel {{ background:#FFF; border:1px solid var(--grid); border-top:5px solid var(--blue); border-radius:11px; padding:16px 20px; }}
  .block-purple {{ border-top-color:var(--purple); }}
  .block-panel h3 {{ font-size: clamp(13px, 1.15vw, 17px); font-weight:850; margin-bottom:12px; color:var(--navy); }}
  .block-panel ul {{ list-style:none; display:flex; flex-direction:column; gap:9px; }}
  .block-panel li {{ background:#F8FAFC; border:1px solid var(--grid); border-radius:7px; padding:8px 11px; font-size: clamp(10.8px, 0.86vw, 13.2px); color:var(--slate); line-height:1.32; }}
  .block-panel li strong {{ color:var(--navy); }}

  /* Limits matrix (Slide 14) */
  .lim-grid {{ display:flex; flex-direction:column; gap:10px; flex:1; justify-content:center; margin-bottom:10px; }}
  .lim-row {{ display:grid; grid-template-columns:1fr 34px 1fr; gap:10px; align-items:center; }}
  .lim-left {{ background:#FEF2F2; border:1px solid #FECACA; border-left:4px solid var(--crimson); border-radius:8px; padding:10px 14px; display:flex; flex-direction:column; gap:3px; }}
  .lim-left strong {{ font-size: clamp(12px, 0.94vw, 14.5px); color:#991B1B; }}
  .lim-left span {{ font-size: clamp(10.5px, 0.82vw, 12.6px); color:#7F1D1D; line-height:1.3; }}
  .lim-arrow {{ text-align:center; font-size:1.5vw; font-weight:800; color:var(--muted); }}
  .lim-right {{ background:#F0FDF4; border:1px solid #BBF7D0; border-left:4px solid var(--emerald); border-radius:8px; padding:10px 14px; display:flex; flex-direction:column; gap:3px; }}
  .prio-tag {{ font-size: clamp(10.5px, 0.82vw, 12.4px); font-weight:850; color:#065F46; }}
  .lim-right > span:last-child {{ font-size: clamp(10.5px, 0.82vw, 12.6px); color:#14532D; line-height:1.3; }}

  /* Closing (Slide 15) */
  .closing-wrap {{ display:flex; flex-direction:column; justify-content:center; height:93%; }}
  .closing-title {{ font-size: clamp(22px, 2.25vw, 34px); font-weight:850; color:#FFF; margin:8px 0 22px; }}
  .take-grid {{ display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin-bottom:22px; }}
  .take-card {{ background:rgba(255,255,255,0.08); border:1px solid rgba(255,255,255,0.16); border-top:4px solid var(--blue); border-radius:11px; padding:16px; }}
  .take-crimson {{ border-top-color:#F87171; }} .take-emerald {{ border-top-color:#34D399; }} .take-purple {{ border-top-color:#A78BFA; }}
  .take-num {{ font-size: clamp(20px, 1.8vw, 28px); font-weight:900; color:#93C5FD; margin-bottom:6px; }}
  .take-crimson .take-num {{ color:#FCA5A5; }} .take-emerald .take-num {{ color:#6EE7B7; }} .take-purple .take-num {{ color:#DDD6FE; }}
  .take-card h3 {{ font-size: clamp(13px, 1.05vw, 16px); color:#FFF; margin-bottom:6px; }}
  .take-card p {{ font-size: clamp(11px, 0.84vw, 12.8px); color:#CBD5E1; line-height:1.36; }}
  .rec-banner {{ background:rgba(16,185,129,0.2); border:1px solid #34D399; border-radius:10px; padding:13px 18px; color:#ECFDF5; font-size: clamp(11.5px, 0.94vw, 14.5px); line-height:1.4; margin-bottom:16px; }}
  .closing-cta {{ font-size: clamp(13px, 1.1vw, 16.5px); color:#93C5FD; font-weight:700; text-align:center; }}

  /* Barre de contrôle */
  .controls {{
    margin-top: 8px; display:flex; align-items:center; gap:10px; color:#CBD5E1; font-size:12.5px;
  }}
  .controls button {{
    background:#1E293B; color:#F8FAFC; border:1px solid #334155; border-radius:6px;
    padding:5px 12px; cursor:pointer; font-size:12px; font-weight:600;
  }}
  .controls button:hover {{ background:#334155; }}
  .progress {{ width:180px; height:5px; background:#1E293B; border-radius:99px; overflow:hidden; }}
  .progress-bar {{ height:100%; background:linear-gradient(90deg,var(--blue),var(--emerald)); width:6.6%; transition:width 0.25s; }}

  /* Notes présentateur */
  .notes-drawer {{
    display:none; position:fixed; bottom:0; left:0; right:0; max-height:30vh; overflow-y:auto;
    background:#0F172A; color:#F1F5F9; border-top:3px solid var(--blue); padding:14px 28px; z-index:40;
    box-shadow:0 -12px 30px rgba(0,0,0,0.45);
  }}
  .notes-drawer.open {{ display:block; }}
  .notes-drawer h4 {{ color:#93C5FD; font-size:12px; text-transform:uppercase; letter-spacing:0.06em; margin-bottom:6px; }}
  .notes-drawer p {{ font-size:14px; line-height:1.5; max-width:1100px; }}

  /* Vue grille [O] */
  .overview {{
    display:none; position:fixed; inset:0; background:rgba(2,6,23,0.94); z-index:50;
    padding:28px; overflow-y:auto;
  }}
  .overview.open {{ display:block; }}
  .ov-grid {{ display:grid; grid-template-columns:repeat(5, 1fr); gap:12px; max-width:1280px; margin:16px auto; }}
  .ov-item {{
    background:#1E293B; border:1px solid #334155; border-radius:8px; padding:12px; color:#F8FAFC;
    cursor:pointer; text-align:left; min-height:86px;
  }}
  .ov-item:hover, .ov-item.current {{ border-color:#60A5FA; background:#172554; }}
  .ov-num {{ font-size:11px; color:#93C5FD; font-weight:800; margin-bottom:4px; }}
  .ov-t {{ font-size:12px; line-height:1.3; }}

  @page {{ size: 297mm 167mm; margin: 0; }}
  @media print {{
    body {{ background:#FFF; height:auto; overflow:visible; display:block; }}
    .controls, .notes-drawer, .overview {{ display:none !important; }}
    .stage {{ width:297mm; height:auto; aspect-ratio:auto; box-shadow:none; border-radius:0; overflow:visible; }}
    .slide {{ display:flex !important; position:relative; width:297mm; height:167mm; overflow:hidden; page-break-after:always; break-after:page; padding: 18px 34px 28px; }}
    .s-head h2 {{ font-size: 21px; }}
    .top-img-wrap {{ height:85mm; max-height:85mm; margin-bottom:6px; flex:none; }}
    .top-img-wrap img {{ max-height:82mm; height:82mm; width:auto; max-width:100%; }}
  }}
</style>
</head>
<body>
  <main class="stage" id="stage">
    {"".join(slides_html)}
  </main>

  <nav class="controls">
    <button id="prevBtn">← Préc.</button>
    <div class="progress"><div class="progress-bar" id="pBar"></div></div>
    <span id="counter">1 / {len(SLIDES)}</span>
    <button id="nextBtn">Suiv. →</button>
    <button id="notesBtn">Notes [S]</button>
    <button id="ovBtn">Plan [O]</button>
    <button id="fsBtn">Plein écran [F]</button>
  </nav>

  <aside class="notes-drawer" id="notesDrawer">
    <h4 id="notesTitle">Notes présentateur — Slide 1</h4>
    <p id="notesBody"></p>
  </aside>

  <div class="overview" id="overview">
    <div style="max-width:1280px;margin:0 auto;display:flex;justify-content:space-between;align-items:center;color:#FFF;">
      <h3>Plan complet — 15 diapositives</h3>
      <button onclick="toggleOverview()" style="background:#334155;color:#FFF;border:none;padding:6px 14px;border-radius:6px;cursor:pointer;">Fermer [Échap]</button>
    </div>
    <div class="ov-grid" id="ovGrid"></div>
  </div>

<script>
  const slides = Array.from(document.querySelectorAll('.slide'));
  const total = slides.length;
  let idx = 0;

  const pBar = document.getElementById('pBar');
  const counter = document.getElementById('counter');
  const notesDrawer = document.getElementById('notesDrawer');
  const notesTitle = document.getElementById('notesTitle');
  const notesBody = document.getElementById('notesBody');
  const overview = document.getElementById('overview');
  const ovGrid = document.getElementById('ovGrid');

  slides.forEach((s, i) => {{
    const btn = document.createElement('button');
    btn.className = 'ov-item';
    btn.innerHTML = `<div class="ov-num">Slide ${{i+1}}</div><div class="ov-t">${{s.dataset.title}}</div>`;
    btn.onclick = () => {{ show(i); toggleOverview(false); }};
    ovGrid.appendChild(btn);
  }});

  function show(i) {{
    idx = Math.max(0, Math.min(total - 1, i));
    slides.forEach((s, k) => s.classList.toggle('active', k === idx));
    Array.from(ovGrid.children).forEach((b, k) => b.classList.toggle('current', k === idx));
    counter.textContent = `${{idx + 1}} / ${{total}}`;
    pBar.style.width = `${{((idx + 1) / total) * 100}}%`;
    notesTitle.textContent = `Notes présentateur — Slide ${{idx + 1}} / ${{total}}`;
    notesBody.textContent = slides[idx].dataset.notes || '';
  }}
  function toggleNotes() {{ notesDrawer.classList.toggle('open'); }}
  function toggleOverview(force) {{
    if (typeof force === 'boolean') overview.classList.toggle('open', force);
    else overview.classList.toggle('open');
  }}
  function toggleFS() {{
    if (!document.fullscreenElement) document.documentElement.requestFullscreen?.();
    else document.exitFullscreen?.();
  }}

  document.getElementById('prevBtn').onclick = () => show(idx - 1);
  document.getElementById('nextBtn').onclick = () => show(idx + 1);
  document.getElementById('notesBtn').onclick = toggleNotes;
  document.getElementById('ovBtn').onclick = () => toggleOverview();
  document.getElementById('fsBtn').onclick = toggleFS;

  document.addEventListener('keydown', (e) => {{
    if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'PageDown') {{ e.preventDefault(); show(idx + 1); }}
    else if (e.key === 'ArrowLeft' || e.key === 'PageUp') {{ e.preventDefault(); show(idx - 1); }}
    else if (e.key.toLowerCase() === 's') toggleNotes();
    else if (e.key.toLowerCase() === 'o') toggleOverview();
    else if (e.key.toLowerCase() === 'f') toggleFS();
    else if (e.key === 'Escape') toggleOverview(false);
  }});
  show(0);
</script>
</body>
</html>"""

    out = OUT_DIR / "Presentation_Finale_Deepfake_GAN.html"
    out.write_text(doc, encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# GÉNÉRATEUR 2 : POWERPOINT NATIF 16:9 (python-pptx)
# ---------------------------------------------------------------------------
def add_rect(slide, x, y, w, h, fill=None, line=None, line_w=1.0, rounded=False):
    st = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(st, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        shp.adjustments[0] = 0.06
    if fill:
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(fill)
    else:
        shp.fill.background()
    if line:
        shp.line.color.rgb = rgb(line)
        shp.line.width = Pt(line_w)
    else:
        shp.line.fill.background()
    return shp


def add_tb(slide, x, y, w, h, text, size=12, color="navy", bold=False, italic=False,
           align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = "DejaVu Sans"
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = rgb(color)
    return tb


def add_pic_fit(slide, img_path: Path, x: float, y: float, max_w: float, max_h: float):
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    w = max_w
    h = w / ratio
    if h > max_h:
        h = max_h
        w = h * ratio
    px = x + (max_w - w) / 2
    py = y + (max_h - h) / 2
    slide.shapes.add_picture(str(img_path), Inches(px), Inches(py), width=Inches(w), height=Inches(h))


def add_header(slide, section: str, title: str):
    add_rect(slide, 0, 0, 13.333, 0.08, fill="blue")
    add_rect(slide, 0.55, 0.24, 3.1, 0.28, fill="blue_light", rounded=True)
    add_tb(slide, 0.58, 0.26, 3.04, 0.24, section, size=8.5, color="blue", bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_tb(slide, 0.55, 0.56, 12.23, 0.62, title.replace("\n", " "), size=19.5, color="navy", bold=True)


def add_footer(slide, num: int, total: int, dark: bool = False):
    line_col = "#334155" if dark else "grid"
    txt_col = "#94A3B8" if dark else "muted"
    add_rect(slide, 0.55, 7.05, 12.23, 0.012, fill=line_col)
    add_tb(slide, 0.55, 7.09, 9.5, 0.28, "Détection de deepfakes GAN · HQReenact & DF40", size=8.5, color=txt_col)
    add_tb(slide, 11.2, 7.09, 1.58, 0.28, f"{num} / {total}", size=8.5, color=txt_col, bold=True, align=PP_ALIGN.RIGHT)


def add_sowhat(slide, x: float, y: float, w: float, h: float, text: str):
    add_rect(slide, x, y, w, h, fill="emerald_light", rounded=True)
    add_rect(slide, x, y, 0.09, h, fill="emerald")
    tb = slide.shapes.add_textbox(Inches(x + 0.16), Inches(y + 0.05), Inches(w - 0.24), Inches(h - 0.10))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    r1 = p.add_run()
    r1.text = "ET ALORS ?  "
    r1.font.name = "DejaVu Sans"
    r1.font.size = Pt(9.5)
    r1.font.bold = True
    r1.font.color.rgb = rgb("emerald")
    r2 = p.add_run()
    r2.text = text
    r2.font.name = "DejaVu Sans"
    r2.font.size = Pt(10.0)
    r2.font.bold = True
    r2.font.color.rgb = rgb("#064E3B")


def build_pptx() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    total = len(SLIDES)

    for s in SLIDES:
        slide = prs.slides.add_slide(blank)
        lay = s["layout"]
        bg = slide.background.fill
        bg.solid()
        bg.fore_color.rgb = rgb("navy" if lay in ("hero", "closing") else "bg")

        if lay == "hero":
            add_rect(slide, 0, 0, 13.333, 0.10, fill="blue")
            add_rect(slide, 0.75, 1.05, 3.0, 0.34, fill="#1E3A8A", rounded=True)
            add_tb(slide, 0.78, 1.08, 2.94, 0.28, s["section"], size=9.5, color="#93C5FD", bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
            add_tb(slide, 0.75, 1.58, 11.8, 1.65, s["title"], size=36, color="white", bold=True)
            add_tb(slide, 0.75, 3.30, 10.8, 0.65, s["subtitle"], size=16.5, color="#CBD5E1")
            cw = 3.72
            for i, (val, lbl, sub, col) in enumerate(s["kpis"]):
                cx = 0.75 + i * (cw + 0.33)
                add_rect(slide, cx, 4.30, cw, 1.75, fill="navy_mid", line="#334155", line_w=1.2, rounded=True)
                add_rect(slide, cx, 4.30, cw, 0.08, fill=col)
                add_tb(slide, cx + 0.20, 4.50, cw - 0.40, 0.50, val, size=22, color="white", bold=True)
                add_tb(slide, cx + 0.20, 5.00, cw - 0.40, 0.30, lbl, size=12, color="#93C5FD", bold=True)
                add_tb(slide, cx + 0.20, 5.32, cw - 0.40, 0.60, sub, size=10.5, color="#CBD5E1")
            add_tb(slide, 0.75, 6.40, 11.8, 0.35, s["meta"], size=10.5, color="#94A3B8")
            add_footer(slide, s["num"], total, dark=True)

        elif lay == "figure_right":
            add_header(slide, s["section"], s["title"])
            add_rect(slide, 0.55, 1.30, 7.65, 5.20, fill="white", line="grid", rounded=True)
            add_pic_fit(slide, FIG_DIR / s["figure"], 0.65, 1.40, 7.45, 4.95)
            add_tb(slide, 0.55, 6.56, 7.65, 0.30, s["figure_caption"], size=8.5, color="muted", italic=True, align=PP_ALIGN.CENTER)
            bx = 8.45
            bw = 4.33
            by = 1.42
            for k, t in s["bullets"]:
                add_rect(slide, bx, by, bw, 1.04, fill="white", line="grid", rounded=True)
                add_rect(slide, bx, by, 0.08, 1.04, fill="blue")
                add_tb(slide, bx + 0.16, by + 0.10, bw - 0.24, 0.28, k, size=12, color="navy", bold=True)
                add_tb(slide, bx + 0.16, by + 0.40, bw - 0.24, 0.58, t, size=10.8, color="slate")
                by += 1.20
            add_sowhat(slide, bx, 5.15, bw, 1.35, s["so_what"])
            add_footer(slide, s["num"], total)

        elif lay == "figure_top":
            add_header(slide, s["section"], s["title"])
            add_rect(slide, 0.55, 1.25, 12.23, 3.85, fill="white", line="grid", rounded=True)
            add_pic_fit(slide, FIG_DIR / s["figure"], 0.65, 1.33, 12.03, 3.69)
            n = len(s["bullets"])
            cw = (12.23 - 0.18 * (n - 1)) / n
            for i, (k, t) in enumerate(s["bullets"]):
                cx = 0.55 + i * (cw + 0.18)
                add_rect(slide, cx, 5.24, cw, 0.86, fill="white", line="grid", rounded=True)
                add_rect(slide, cx, 5.24, cw, 0.06, fill="blue")
                add_tb(slide, cx + 0.12, 5.33, cw - 0.24, 0.26, k, size=10.3, color="navy", bold=True)
                add_tb(slide, cx + 0.12, 5.60, cw - 0.24, 0.44, t, size=9.3, color="slate")
            add_sowhat(slide, 0.55, 6.24, 12.23, 0.66, s["so_what"])
            add_footer(slide, s["num"], total)

        elif lay == "cards_table":
            add_header(slide, s["section"], s["title"])
            cw = 2.91
            for i, (t, d, col) in enumerate(s["cards"]):
                cx = 0.55 + i * (cw + 0.20)
                add_rect(slide, cx, 1.35, cw, 1.72, fill="white", line="grid", rounded=True)
                add_rect(slide, cx, 1.35, cw, 0.08, fill=col)
                add_tb(slide, cx + 0.14, 1.50, cw - 0.28, 0.34, t, size=11.5, color="navy", bold=True)
                add_tb(slide, cx + 0.14, 1.88, cw - 0.28, 1.05, d, size=10.0, color="slate")

            rows_n = len(s["table_rows"]) + 1
            cols_n = len(s["table_headers"])
            tbl_shape = slide.shapes.add_table(rows_n, cols_n, Inches(0.55), Inches(3.26), Inches(12.23), Inches(2.42))
            tbl = tbl_shape.table
            col_ws = [2.85, 4.45, 2.55, 2.38]
            for ci, w_in in enumerate(col_ws):
                tbl.columns[ci].width = Inches(w_in)
            for ci, h_txt in enumerate(s["table_headers"]):
                cell = tbl.cell(0, ci)
                cell.fill.solid()
                cell.fill.fore_color.rgb = rgb("navy")
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                p = cell.text_frame.paragraphs[0]
                r = p.add_run()
                r.text = h_txt
                r.font.name = "DejaVu Sans"
                r.font.size = Pt(10.5)
                r.font.bold = True
                r.font.color.rgb = rgb("white")
            for ri, row in enumerate(s["table_rows"], start=1):
                for ci, val in enumerate(row):
                    cell = tbl.cell(ri, ci)
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = rgb("white" if ri % 2 == 1 else "bg")
                    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                    p = cell.text_frame.paragraphs[0]
                    r = p.add_run()
                    r.text = val
                    r.font.name = "DejaVu Sans"
                    r.font.size = Pt(10.0)
                    r.font.bold = (ci == 0)
                    r.font.color.rgb = rgb("navy" if ci == 0 else "slate")
            add_sowhat(slide, 0.55, 6.26, 12.23, 0.64, s["so_what"])
            if s.get("glossary"):
                add_rect(slide, 0.55, 5.84, 12.23, 0.34, fill="#EFF6FF", line="#BFDBFE", rounded=True)
                add_tb(slide, 0.70, 5.86, 11.93, 0.30, s["glossary"], size=8.6, color="#1E3A8A", valign=MSO_ANCHOR.MIDDLE)
            add_footer(slide, s["num"], total)

        elif lay == "three_pillars":
            add_header(slide, s["section"], s["title"])
            pw = 3.87
            for i, (pt, ps, col, pbadge, items) in enumerate(s["pillars"]):
                px = 0.55 + i * (pw + 0.31)
                add_rect(slide, px, 1.42, pw, 3.82, fill="white", line="grid", rounded=True)
                add_rect(slide, px, 1.42, pw, 0.10, fill=col)
                add_tb(slide, px + 0.20, 1.66, pw - 0.40, 0.38, pt, size=14.5, color="navy", bold=True)
                add_tb(slide, px + 0.20, 2.04, pw - 0.40, 0.28, ps, size=10.5, color="muted", bold=True)
                b_bg = {"crimson": "crimson_light", "blue": "blue_light", "emerald": "emerald_light"}[col]
                add_rect(slide, px + 0.20, 2.44, pw - 0.60, 0.36, fill=b_bg, rounded=True)
                add_tb(slide, px + 0.24, 2.48, pw - 0.68, 0.28, pbadge, size=9.8, color=col, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
                iy = 3.04
                for it in items:
                    add_tb(slide, px + 0.20, iy, pw - 0.38, 0.62, f"•  {it}", size=11.0, color="slate")
                    iy += 0.68
            add_rect(slide, 0.55, 5.46, 12.23, 0.54, fill="#EFF6FF", line="#BFDBFE", rounded=True)
            add_tb(slide, 0.72, 5.54, 11.9, 0.38, s["glossary"], size=9.8, color="#1E3A8A", valign=MSO_ANCHOR.MIDDLE)
            add_sowhat(slide, 0.55, 6.18, 12.23, 0.72, s["so_what"])
            add_footer(slide, s["num"], total)

        elif lay == "two_blocks":
            add_header(slide, s["section"], s["title"])
            bw = 5.95
            for bi, (bx, col, btitle, items) in enumerate([
                (0.55, "blue", s["left_title"], s["left_items"]),
                (6.83, "purple", s["right_title"], s["right_items"]),
            ]):
                add_rect(slide, bx, 1.38, bw, 4.18, fill="white", line="grid", rounded=True)
                add_rect(slide, bx, 1.38, bw, 0.09, fill=col)
                add_tb(slide, bx + 0.22, 1.54, bw - 0.44, 0.36, btitle, size=13.5, color="navy", bold=True)
                step_h = 3.42 / len(items)
                iy = 2.00
                for k, v in items:
                    add_rect(slide, bx + 0.20, iy, bw - 0.40, step_h - 0.10, fill="bg", line="grid", rounded=True)
                    tb = slide.shapes.add_textbox(Inches(bx + 0.32), Inches(iy + 0.04), Inches(bw - 0.64), Inches(step_h - 0.18))
                    tf = tb.text_frame
                    tf.word_wrap = True
                    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
                    p = tf.paragraphs[0]
                    r1 = p.add_run()
                    r1.text = f"{k} — "
                    r1.font.name = "DejaVu Sans"
                    r1.font.size = Pt(10.0)
                    r1.font.bold = True
                    r1.font.color.rgb = rgb("navy")
                    r2 = p.add_run()
                    r2.text = v
                    r2.font.name = "DejaVu Sans"
                    r2.font.size = Pt(9.8)
                    r2.font.color.rgb = rgb("slate")
                    iy += step_h
            if s.get("glossary"):
                add_rect(slide, 0.55, 5.66, 12.23, 0.42, fill="#EFF6FF", line="#BFDBFE", rounded=True)
                add_tb(slide, 0.70, 5.70, 11.93, 0.34, s["glossary"], size=8.8, color="#1E3A8A", valign=MSO_ANCHOR.MIDDLE)
            add_sowhat(slide, 0.55, 6.20, 12.23, 0.70, s["so_what"])
            add_footer(slide, s["num"], total)

        elif lay == "limits_matrix":
            add_header(slide, s["section"], s["title"])
            ry = 1.44
            for lt, ld, rt, rd in s["rows"]:
                add_rect(slide, 0.55, ry, 5.75, 1.00, fill="#FEF2F2", line="#FECACA", rounded=True)
                add_rect(slide, 0.55, ry, 0.09, 1.00, fill="crimson")
                add_tb(slide, 0.75, ry + 0.10, 5.40, 0.28, lt, size=11.5, color="#991B1B", bold=True)
                add_tb(slide, 0.75, ry + 0.40, 5.40, 0.50, ld, size=10.0, color="#7F1D1D")
                add_tb(slide, 6.38, ry + 0.28, 0.57, 0.42, "→", size=20, color="muted", bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
                add_rect(slide, 7.03, ry, 5.75, 1.00, fill="#F0FDF4", line="#BBF7D0", rounded=True)
                add_rect(slide, 7.03, ry, 0.09, 1.00, fill="emerald")
                add_tb(slide, 7.23, ry + 0.10, 5.40, 0.28, rt, size=10.5, color="#065F46", bold=True)
                add_tb(slide, 7.23, ry + 0.40, 5.40, 0.50, rd, size=10.0, color="#14532D")
                ry += 1.16
            add_sowhat(slide, 0.55, 6.18, 12.23, 0.72, s["so_what"])
            add_footer(slide, s["num"], total)

        elif lay == "closing":
            add_rect(slide, 0, 0, 13.333, 0.10, fill="emerald")
            add_rect(slide, 0.65, 0.55, 2.75, 0.32, fill="#1E3A8A", rounded=True)
            add_tb(slide, 0.68, 0.58, 2.69, 0.26, s["section"], size=9.0, color="#93C5FD", bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
            add_tb(slide, 0.65, 1.02, 12.0, 0.80, s["title"], size=26, color="white", bold=True)
            cw = 2.82
            for i, (no, tt, td, col) in enumerate(s["takeaways"]):
                cx = 0.65 + i * (cw + 0.25)
                add_rect(slide, cx, 2.15, cw, 2.55, fill="navy_mid", line="#334155", line_w=1.2, rounded=True)
                add_rect(slide, cx, 2.15, cw, 0.09, fill=col)
                add_tb(slide, cx + 0.18, 2.38, 1.0, 0.42, no, size=22, color="#93C5FD", bold=True)
                add_tb(slide, cx + 0.18, 2.90, cw - 0.36, 0.50, tt, size=13, color="white", bold=True)
                add_tb(slide, cx + 0.18, 3.48, cw - 0.36, 1.05, td, size=10.5, color="#CBD5E1")
            add_rect(slide, 0.65, 5.08, 12.03, 0.92, fill="#064E3B", line="#34D399", line_w=1.4, rounded=True)
            add_tb(slide, 0.88, 5.18, 11.57, 0.72, s["recommendation"], size=11.5, color="#ECFDF5", bold=True, valign=MSO_ANCHOR.MIDDLE)
            add_tb(slide, 0.65, 6.26, 12.03, 0.42, s["closing_cta"], size=14.0, color="#93C5FD", bold=True, align=PP_ALIGN.CENTER)
            add_footer(slide, s["num"], total, dark=True)

        # Notes présentateur natives
        ns = slide.notes_slide
        ns.notes_text_frame.text = s["notes"]

    out = OUT_DIR / "Presentation_Finale_Deepfake_GAN.pptx"
    prs.save(str(out))
    return out


# ---------------------------------------------------------------------------
# GÉNÉRATEUR 3 : MARP MARKDOWN (Revue Git & Export facile)
# ---------------------------------------------------------------------------
def build_markdown() -> Path:
    parts = [
        "---",
        "marp: true",
        "paginate: true",
        "size: 16:9",
        "title: Détection de deepfakes GAN — Présentation finale",
        "---",
        "",
    ]
    for s in SLIDES:
        if s["num"] > 1:
            parts.append("\n---\n")
        parts.append(f"## Slide {s['num']} — {s['title'].replace(chr(10), ' ')}")
        parts.append(f"*{s['section']}*\n")
        lay = s["layout"]

        if lay == "hero":
            parts.append(f"**{s['subtitle']}**\n")
            for v, l, sub, _ in s["kpis"]:
                parts.append(f"- **{v}** — {l} ({sub.replace(chr(10), ' ')})")
            parts.append(f"\n_{s['meta']}_")
        elif lay in ("figure_right", "figure_top"):
            parts.append(f"![{s['title'].replace(chr(10), ' ')}](figures/{s['figure']})\n")
            for k, t in s["bullets"]:
                parts.append(f"- **{k} :** {t}")
            parts.append(f"\n> **Et alors ?** {s['so_what']}")
        elif lay == "cards_table":
            for t, d, _ in s["cards"]:
                parts.append(f"- **{t} :** {d}")
            parts.append("")
            parts.append("| " + " | ".join(s["table_headers"]) + " |")
            parts.append("| " + " | ".join("---" for _ in s["table_headers"]) + " |")
            for row in s["table_rows"]:
                parts.append("| " + " | ".join(row) + " |")
            if s.get("glossary"):
                parts.append(f"\n_{s['glossary']}_")
            parts.append(f"\n> **Et alors ?** {s['so_what']}")
        elif lay == "three_pillars":
            for pt, ps, _, pbadge, items in s["pillars"]:
                parts.append(f"### {pt} — *{ps}* (`{pbadge}`)")
                for it in items:
                    parts.append(f"- {it}")
                parts.append("")
            parts.append(f"_{s['glossary']}_\n")
            parts.append(f"> **Et alors ?** {s['so_what']}")
        elif lay == "two_blocks":
            parts.append(f"### {s['left_title']}")
            for k, v in s["left_items"]:
                parts.append(f"- **{k}** — {v}")
            parts.append(f"\n### {s['right_title']}")
            for k, v in s["right_items"]:
                parts.append(f"- **{k}** — {v}")
            if s.get("glossary"):
                parts.append(f"\n_{s['glossary']}_")
            parts.append(f"\n> **Et alors ?** {s['so_what']}")
        elif lay == "limits_matrix":
            parts.append("| Limite mesurée | Piste d'amélioration priorisée |")
            parts.append("| --- | --- |")
            for lt, ld, rt, rd in s["rows"]:
                parts.append(f"| **{lt}** : {ld} | **{rt}** : {rd} |")
            parts.append(f"\n> **Et alors ?** {s['so_what']}")
        elif lay == "closing":
            for no, tt, td, _ in s["takeaways"]:
                parts.append(f"- **{no}. {tt}** — {td}")
            parts.append(f"\n> {s['recommendation']}\n")
            parts.append(f"*{s['closing_cta']}*")

        parts.append("\n<!-- Notes présentateur")
        parts.append(s["notes"])
        parts.append("-->\n")

    out = OUT_DIR / "Presentation_Finale_Deepfake_GAN.md"
    out.write_text("\n".join(parts), encoding="utf-8")
    return out


def main() -> None:
    p_html = build_html()
    p_pptx = build_pptx()
    p_md = build_markdown()
    print(f"[OK] HTML : {p_html} ({p_html.stat().st_size:,} bytes)")
    print(f"[OK] PPTX : {p_pptx} ({p_pptx.stat().st_size:,} bytes)")
    print(f"[OK] MD   : {p_md} ({p_md.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
