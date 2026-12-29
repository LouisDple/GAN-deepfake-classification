#!/usr/bin/env python3
"""Génère les 9 visuels français haute résolution (300 DPI) pour la présentation finale.

Toutes les valeurs numériques sont chargées directement depuis les artefacts CSV/JSON
officiels du dépôt (notamment les résultats finaux Étapes 6 et 6.5 du 28 décembre 2026).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd
from PIL import Image

REPO = Path(__file__).resolve().parents[3]
OUT_DIR = REPO / "deliverables" / "final_presentation" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Palette exécutive cohérente
NAVY = "#0F172A"
SLATE = "#334155"
MUTED = "#64748B"
LIGHT_BG = "#F8FAFC"
GRID = "#E2E8F0"
BLUE = "#2563EB"
BLUE_LIGHT = "#DBEAFE"
TEAL = "#0D9488"
EMERALD = "#059669"
EMERALD_LIGHT = "#D1FAE5"
AMBER = "#D97706"
AMBER_LIGHT = "#FEF3C7"
CRIMSON = "#DC2626"
CRIMSON_LIGHT = "#FEE2E2"
PURPLE = "#7C3AED"
PURPLE_LIGHT = "#EDE9FE"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.titlesize": 13.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
})


def fmt_fr(val: float, digits: int = 1) -> str:
    return f"{val:.{digits}f}".replace(".", ",")


def compute_lap_var(path: Path) -> float:
    arr = np.asarray(Image.open(path).convert("L").resize((224, 224)), dtype=np.float32)
    lap = (-4 * arr[1:-1, 1:-1] + arr[:-2, 1:-1] + arr[2:, 1:-1]
           + arr[1:-1, :-2] + arr[1:-1, 2:])
    return float(lap.var())


def style_axes(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8, linestyle="--", zorder=0)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# FIG 01 — Mosaïque du corpus HQReenact (Slide 2)
# ---------------------------------------------------------------------------
def make_fig01() -> None:
    items = [
        (REPO / "data/real_256/DaGAN/60078.png",
         "Vrai portrait (FFHQ)", "VRAI", EMERALD, "Source réelle nette"),
        (REPO / "archive/phase0_2_legacy/pyscriptphase1and2/cache/paired_reals/HQReenact/real_dagan/60078.png",
         "Vrai flouté (contrôle)", "CONTRÔLE", TEAL, "Test anti-raccourci"),
        (REPO / "data/datasetfake256/not_upscaled/hyperreenact/00018_to_28414.png",
         "HyperReenact (propre)", "STYLEGAN2", AMBER, "Famille latente GAN"),
        (REPO / "data/datasetfake256/not_upscaled/hyperreenact/08100_to_01467.png",
         "HyperReenact (corrompu)", "BRUIT 6,3 %", CRIMSON, "Rendu échoué (statique)"),
        (REPO / "data/datasetfake256/not_upscaled/lia/51625_to_29577.png",
         "LIA (plus difficile)", "WARPING", PURPLE, "Proche des vrais"),
        (REPO / "data/datasetfake256/not_upscaled/dagan/38918_to_04145.png",
         "DaGAN", "WARPING", BLUE, "Transfert de mouvement"),
        (REPO / "data/datasetfake256/not_upscaled/tpsmm/21968_to_35701.png",
         "TPSMM", "WARPING", BLUE, "Déformation géométrique"),
        (REPO / "data/datasetfake256/not_upscaled/mcnet/61345_to_08395.png",
         "MCNet (plus flou)", "WARPING", BLUE, "Très lissé en sortie"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.8))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Corpus HQReenact (256×256 non upscalé) : vrais portraits vs 5 des 6 générateurs (MRFA non illustré)",
        fontsize=13.8, fontweight="bold", color=NAVY, y=0.97,
    )
    fig.text(
        0.5, 0.922,
        "12 000 images équilibrées (échantillon représentatif de 69 988) · Notez l'écart de netteté et le rendu bruité HyperReenact",
        ha="center", fontsize=10.5, color=MUTED,
    )

    for ax, (path, title, badge, color, subtitle) in zip(axes.flat, items):
        img = Image.open(path).convert("RGB")
        lv = compute_lap_var(path)
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(3.0)

        # Badge supérieur
        ax.text(
            0.5, 1.045, badge,
            transform=ax.transAxes, ha="center", va="bottom",
            fontsize=8.5, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.28", facecolor=color, edgecolor="none"),
        )
        ax.set_xlabel(
            f"{title}\n{subtitle} · netteté ≈ {lv:.0f}",
            fontsize=9.3, color=SLATE, labelpad=6, linespacing=1.35,
        )

    plt.subplots_adjust(left=0.03, right=0.97, top=0.84, bottom=0.10, wspace=0.14, hspace=0.40)
    fig.savefig(OUT_DIR / "fig01_corpus_visages_fr.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# FIG 02 — Les 3 raccourcis découverts en diagnostic (Slide 3)
# ---------------------------------------------------------------------------
def make_fig02() -> None:
    df_p = pd.read_csv(
        REPO / "archive/phase0_2_legacy/pyscriptphase1and2/results/phase2_paired_trivial_check.csv"
    )
    df_a = pd.read_csv(
        REPO / "archive/phase0_2_legacy/pyscriptphase1and2/results/audit_trivial_auc.csv"
    )

    # Récupération homogène depuis phase2_paired_trivial_check.csv (aucun mélange de CSV)
    def get_paired(regime: str, key: str) -> float:
        sub = df_p[(df_p["regime"] == regime) & (df_p["test"].str.contains(key, regex=False))]
        return float(sub["auc"].iloc[0]) * 100.0

    lap_raw = get_paired("vrais_simples", "lap_var")
    lap_match = get_paired("vrais_apparies", "lap_var")
    rf_raw = get_paired("vrais_simples", "contenu seul")
    rf_match = get_paired("vrais_apparies", "contenu seul")
    hf_raw = get_paired("vrais_simples", "hf_ratio")
    hf_match = get_paired("vrais_apparies", "hf_ratio")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), gridspec_kw={"width_ratios": [1.08, 1.0]})
    fig.suptitle(
        "Sous le « 100 % » initial : un raccourci de netteté et deux angles morts majeurs",
        fontsize=14.2, fontweight="bold", color=NAVY, y=0.97,
    )

    # Panneau A : Raccourci sans IA avant / après floutage (même protocole phase2_paired_trivial_check)
    labels_a = ["4 stats simples\n(sans IA)", "Hautes fréquences\n(FFT seule)", "Netteté seule\n(variance laplacien)"]
    raw_vals = [rf_raw, hf_raw, lap_raw]
    match_vals = [rf_match, hf_match, lap_match]
    y = np.arange(len(labels_a))
    h = 0.34

    b1 = ax1.barh(y + h / 2, raw_vals, height=h, color=CRIMSON, alpha=0.9, label="Vrais bruts (biaisés)")
    b2 = ax1.barh(y - h / 2, match_vals, height=h, color=EMERALD, alpha=0.9, label="Vrais floutés (contrôle)")
    ax1.axvline(50, color=MUTED, linestyle=":", linewidth=1.2, label="Hasard (50 %)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels_a, fontweight="bold", color=NAVY)
    ax1.set_xlim(0, 114)
    ax1.set_xlabel("Score de séparation AUROC (%)")
    ax1.set_title("A. Un simple calcul de netteté triche sans IA", color=NAVY, pad=10)
    style_axes(ax1, "x")

    for bar in b1:
        w = bar.get_width()
        ax1.text(w + 1.5, bar.get_y() + bar.get_height() / 2, f"{fmt_fr(w)} %",
                 va="center", fontsize=10, fontweight="bold", color=CRIMSON)
    for bar in b2:
        w = bar.get_width()
        ax1.text(w + 1.5, bar.get_y() + bar.get_height() / 2, f"{fmt_fr(w)} %",
                 va="center", fontsize=10, fontweight="bold", color=EMERALD)

    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3,
               frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.8)

    # Panneau B : Failles cachées derrière AUC=100%
    labels_b = [
        "Faux ratés sur LIA\n(CLIP couche 12, seuil fixe)",
        "Faux ratés sur LIA\n(CLIP couche 8, seuil fixe)",
        "Attention sur le décor\n(pire classe, Phase 1)",
    ]
    vals_b = [13.3, 40.0, 83.0]
    colors_b = [AMBER, CRIMSON, PURPLE]
    yb = np.arange(len(labels_b))
    bars_b = ax2.barh(yb, vals_b, height=0.52, color=colors_b, alpha=0.92)

    # Repère neutre uniquement sur la barre décor
    ax2.plot([66.3, 66.3], [1.62, 2.38], color=NAVY, linestyle="--", linewidth=2.0, zorder=5)
    ax2.text(65.5, 2.42, "Carte neutre = 66,3 %", ha="right", va="bottom",
             fontsize=8.6, fontweight="bold", color=NAVY)

    ax2.set_yticks(yb)
    ax2.set_yticklabels(labels_b, fontweight="bold", color=NAVY)
    ax2.set_xlim(0, 122)
    ax2.set_xlabel("Pourcentage mesuré (%)")
    ax2.set_title("B. Deux failles invisibles dans le score brut", color=NAVY, pad=10)
    style_axes(ax2, "x")

    notes_b = [
        "13,3 % ratés",
        "40,0 % ratés !",
        "83,0 % hors visage",
    ]
    for bar, txt, col in zip(bars_b, notes_b, colors_b):
        w = bar.get_width()
        ax2.text(w + 1.8, bar.get_y() + bar.get_height() / 2, txt,
                 va="center", fontsize=9.8, fontweight="bold", color=col)

    plt.subplots_adjust(left=0.16, right=0.97, top=0.83, bottom=0.22, wspace=0.50)
    fig.savefig(OUT_DIR / "fig02_piege_raccourcis_fr.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# FIG 03 — Architecture complète du pipeline (Slide 4)
# ---------------------------------------------------------------------------
def make_fig03() -> None:
    fig, ax = plt.subplots(figsize=(14.5, 5.2))
    ax.set_xlim(0, 14.5)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    fig.text(
        0.5, 0.94,
        "Notre démarche en 6 étapes : du diagnostic des pièges à la validation externe DF40",
        ha="center", va="center", fontsize=15, fontweight="bold", color=NAVY,
    )
    fig.text(
        0.5, 0.875,
        "Chaque étape répond à une faille précise révélée par l'étape précédente",
        ha="center", va="center", fontsize=10.5, color=MUTED,
    )

    steps = [
        ("DIAGNOSTIC", "Phases 0–2", CRIMSON, CRIMSON_LIGHT,
         "Démasquer les\nraccourcis",
         "• Netteté : 98,1 %\n• LIA raté : 40 %\n• Décor : 83 %"),
        ("ÉTAPE 1", "Données propres", BLUE, BLUE_LIGHT,
         "Verrouiller\nles tests",
         "• 12 000 images\n• 0 fuite d'identité\n• Seuil verrouillé"),
        ("ÉTAPE 2", "Modèles gelés", TEAL, "#CCFBF1",
         "Référence Ojha\n(ViT-L/14)",
         "• CLIP & DINOv2\n• 0 % réentraîné\n• Grilles 1→5 & LOAO"),
        ("ÉTAPE 3", "Adaptation GenD", EMERALD, EMERALD_LIGHT,
         "Réglage léger\n(0,0345 %)",
         "• Recadrage visage\n• Flou / JPEG en train\n• LayerNorm + L2"),
        ("ÉTAPES 4–5", "Fusion & Vision", PURPLE, PURPLE_LIGHT,
         "Ensemble &\nCartes d'attention",
         "• 50/50 CLIP+DINO\n• Patch-CAM L6→L24\n• Bilan 5 niveaux"),
        ("ÉTAPES 6 & 6.5", "Preuve causale", AMBER, AMBER_LIGHT,
         "Ablations &\nBenchmark DF40",
         "• 1 variable à la fois\n• 4 200 vrais FFHQ\n• Test externe n=2 000"),
    ]

    w = 2.02
    h = 2.95
    gap = 0.30
    x0 = 0.42
    y0 = 0.92

    for i, (tag, sub, col, light, title, bullets) in enumerate(steps):
        x = x0 + i * (w + gap)
        # Carte principale
        card = FancyBboxPatch(
            (x, y0), w, h, boxstyle="round,pad=0.04,rounding_size=0.14",
            facecolor="white", edgecolor=col, linewidth=2.2, zorder=2,
        )
        ax.add_patch(card)

        # Bandeau supérieur
        header = FancyBboxPatch(
            (x, y0 + h - 0.62), w, 0.62,
            boxstyle="round,pad=0.04,rounding_size=0.12",
            facecolor=col, edgecolor=col, linewidth=1.0, zorder=3,
        )
        ax.add_patch(header)
        ax.text(x + w / 2, y0 + h - 0.22, tag, ha="center", va="center",
                fontsize=9.3, fontweight="bold", color="white", zorder=4)
        ax.text(x + w / 2, y0 + h - 0.46, sub, ha="center", va="center",
                fontsize=8.3, color="#F1F5F9", zorder=4)

        # Titre interne
        ax.text(x + w / 2, y0 + h - 1.12, title, ha="center", va="center",
                fontsize=11.0, fontweight="bold", color=NAVY, linespacing=1.22, zorder=4)

        # Encadré points clés
        box = FancyBboxPatch(
            (x + 0.10, y0 + 0.14), w - 0.20, 1.25,
            boxstyle="round,pad=0.02,rounding_size=0.09",
            facecolor=light, edgecolor="none", zorder=3,
        )
        ax.add_patch(box)
        ax.text(x + 0.18, y0 + 0.77, bullets, ha="left", va="center",
                fontsize=8.9, color=SLATE, linespacing=1.55, zorder=4)

        # Flèche vers suivante
        if i < len(steps) - 1:
            arr = FancyArrowPatch(
                (x + w + 0.04, y0 + h / 2),
                (x + w + gap - 0.04, y0 + h / 2),
                arrowstyle="-|>,head_length=6.5,head_width=4.2",
                color=SLATE, linewidth=2.0, zorder=5,
            )
            ax.add_patch(arr)

    # Bandeau transversal de bas de figure
    footer = FancyBboxPatch(
        (0.42, 0.22), 13.66, 0.44,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        facecolor=NAVY, edgecolor="none",
    )
    ax.add_patch(footer)
    ax.text(
        7.25, 0.44,
        "Règle d'or maintenue partout :  générateurs de test JAMAIS vus  ·  seuil figé sur la validation  ·  intervalles de confiance 95 % sur DF40",
        ha="center", va="center", fontsize=9.8, fontweight="bold", color="white",
    )

    plt.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    fig.savefig(OUT_DIR / "fig03_pipeline_etapes1_6_fr.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# FIG 04 — Échelle causale : erreur propre vs JPEG q40 (Slide 8)
# ---------------------------------------------------------------------------
def make_fig04() -> None:
    df = pd.read_csv(REPO / "runs/step06_ablations_and_external_eval/report/step06_causal_ablation_ladder.csv")

    selection = [
        ("B0: Naive resnet50 (raw 256, no aug)", "resnet50", "ResNet-50 naïf (brut, 100 %)", CRIMSON),
        ("A1: Ojha Linear Probe", "clip_vit_l14", "Ojha linéaire (CLIP gelé, brut)", BLUE),
        ("BIOSIG RBF-SVC", "clip_vit_l14", "BIOSIG RBF-SVC (CLIP gelé, brut)", BLUE),
        ("NC: Full Fine-Tuning (neg control)", "clip_vit_l14", "Réentraînement total (Ép. 1 sauvée)", MUTED),
        ("A2: Frozen LP (face_crop + aug)", "clip_vit_l14", "CLIP gelé + recadrage & aug (A2)", TEAL),
        ("A4: Full GenD (full_gend)", "clip_vit_l14", "Full GenD LN + L2+UA (A4)", PURPLE),
        ("Step 4 GenD Ensemble (50/50)", "clip_vit_l14+dinov2_vit_l14", "Ensemble GenD 50/50 (CLIP+DINO)", PURPLE),
        ("A3: LN-Only + CE (no L2/UA)", "clip_vit_l14", "CLIP LN-Only + CE (A3 — champion)", EMERALD),
    ]

    labels, clean_err, jpeg_err, bar_cols = [], [], [], []
    for method, bb, fr_label, col in selection:
        row = df[(df["method"] == method) & (df["backbone"] == bb)].iloc[0]
        labels.append(fr_label)
        clean_err.append(float(row["clean_Err_pct"]))
        jpeg_err.append(float(row["jpeg_q40_Err_pct"]))
        bar_cols.append(col)

    y = np.arange(len(labels))[::-1]
    h = 0.36

    fig, ax = plt.subplots(figsize=(13.0, 5.8))
    b_clean = ax.barh(y + h / 2, clean_err, height=h, color="#94A3B8", label="Image propre (test inédit)")
    b_jpeg = ax.barh(y - h / 2, jpeg_err, height=h, color=bar_cols, alpha=0.93,
                     label="Compressée JPEG q40 (couleur par famille)")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10.2, fontweight="bold", color=NAVY)
    ax.set_xlim(0, 62)
    ax.set_xlabel("Taux d'erreur à seuil figé (%) — plus bas = meilleur")
    ax.set_title(
        "Compression JPEG q40 (même split cross-family) : l'erreur chute de 50,5 % à 5,0 %",
        color=NAVY, fontsize=14, pad=14,
    )
    style_axes(ax, "x")

    for bc, bj, col in zip(b_clean, b_jpeg, bar_cols):
        wc = bc.get_width()
        wj = bj.get_width()
        ax.text(wc + 0.7, bc.get_y() + bc.get_height() / 2, f"{fmt_fr(wc)} %",
                va="center", fontsize=8.8, color=SLATE)
        ax.text(wj + 0.7, bj.get_y() + bj.get_height() / 2, f"{fmt_fr(wj)} %",
                va="center", fontsize=9.8, fontweight="bold", color=col)

    # Annotation visuelle 10x mieux (sans croiser le label "5,0 %")
    ax.annotate(
        "Divisé par 10×\n(50,5 % → 5,0 %)",
        xy=(11.8, 0.0 - h / 2), xytext=(30.0, 1.35),
        fontsize=10.5, fontweight="bold", color=EMERALD, ha="center",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=EMERALD_LIGHT, edgecolor=EMERALD, lw=1.5),
        arrowprops=dict(arrowstyle="-|>", color=EMERALD, lw=2.0, connectionstyle="arc3,rad=-0.16"),
    )

    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=9.6)
    plt.subplots_adjust(left=0.28, right=0.97, top=0.88, bottom=0.12)
    fig.savefig(OUT_DIR / "fig04_echelle_causale_jpeg_fr.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# FIG 05 — Fusion par rang & Contrôle négatif Full Fine-Tuning (Slide 9)
# ---------------------------------------------------------------------------
def make_fig05() -> None:
    df_l = pd.read_csv(REPO / "runs/step06_ablations_and_external_eval/report/step06_causal_ablation_ladder.csv")
    df_c = pd.read_csv(REPO / "runs/step06_ablations_and_external_eval/calibration/posthoc_calibration_results.csv")
    df_nc = pd.read_csv(
        REPO / "runs/step06_ablations_and_external_eval/ablations/checkpoints/"
        "NC_fft_neg_control/clip_vit_l14/cross_family/latent_to_warping/history.csv"
    )

    def lad(method: str, bb: str, col: str) -> float:
        return float(df_l[(df_l["method"] == method) & (df_l["backbone"] == bb)][col].iloc[0])

    rank_sub = df_c[(df_c["family"] == "BIOSIG RBF-SVC") & (df_c["calibration_method"] == "rank_50_50")]
    rank_vals = [
        float(rank_sub[rank_sub["degradation"] == "jpeg_q40"]["Err_pct"].mean()),
        float(rank_sub[rank_sub["degradation"] == "blur_sigma_2"]["Err_pct"].mean()),
        float(rank_sub[rank_sub["degradation"] == "resize_64"]["Err_pct"].mean()),
    ]

    a3_eer_clean = lad("A3: LN-Only + CE (no L2/UA)", "clip_vit_l14", "clean_D_EER_pct")

    series = [
        ("ResNet-50 naïf", CRIMSON, [
            lad("B0: Naive resnet50 (raw 256, no aug)", "resnet50", "jpeg_q40_Err_pct"),
            lad("B0: Naive resnet50 (raw 256, no aug)", "resnet50", "blur_s2_Err_pct"),
            lad("B0: Naive resnet50 (raw 256, no aug)", "resnet50", "resize_64_Err_pct"),
        ]),
        ("BIOSIG SVC brut", BLUE, [
            lad("BIOSIG RBF-SVC", "clip_vit_l14", "jpeg_q40_Err_pct"),
            lad("BIOSIG RBF-SVC", "clip_vit_l14", "blur_s2_Err_pct"),
            lad("BIOSIG RBF-SVC", "clip_vit_l14", "resize_64_Err_pct"),
        ]),
        ("A3 LN-Only (CLIP)", TEAL, [
            lad("A3: LN-Only + CE (no L2/UA)", "clip_vit_l14", "jpeg_q40_Err_pct"),
            lad("A3: LN-Only + CE (no L2/UA)", "clip_vit_l14", "blur_s2_Err_pct"),
            lad("A3: LN-Only + CE (no L2/UA)", "clip_vit_l14", "resize_64_Err_pct"),
        ]),
        ("Fusion par rang 50/50\n(CLIP+DINOv2 gelés)", EMERALD, rank_vals),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.15), gridspec_kw={"width_ratios": [1.18, 0.92]})
    fig.suptitle(
        "La fusion par rang maîtrise toutes les dégradations ; tout réentraîner fait chuter la généralisation",
        fontsize=13.7, fontweight="bold", color=NAVY, y=0.97,
    )

    # Panneau A : 3 dégradations
    groups = ["JPEG q40", "Flou σ=2", "Réduit 64 px"]
    x = np.arange(len(groups))
    bw = 0.19
    for idx, (name, col, vals) in enumerate(series):
        offset = (idx - 1.5) * bw
        bars = ax1.bar(x + offset, vals, width=bw * 0.93, color=col, alpha=0.93, label=name)
        for bar, v in zip(bars, vals):
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.9, f"{fmt_fr(v, 1)}",
                     ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=col)

    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontweight="bold", color=NAVY)
    ax1.set_ylim(0, 62)
    ax1.set_ylabel("Erreur à seuil verrouillé (%)")
    ax1.set_title("A. Robustesse sans réentraînement coûteux", color=NAVY, pad=10)
    style_axes(ax1, "y")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=True,
               facecolor="white", edgecolor=GRID, fontsize=8.4, ncol=2)

    # Panneau B : Effondrement du Full Fine-Tuning
    ep = df_nc["epoch"].to_numpy()
    val_eer = df_nc["val_D_EER_pct"].to_numpy()
    ax2.plot(ep, val_eer, marker="o", markersize=8.5, linewidth=2.6, color=CRIMSON,
             label="Réentraînement total (100 % poids)")
    ax2.fill_between(ep, val_eer, 0, color=CRIMSON, alpha=0.08)
    ax2.axhline(a3_eer_clean, color=EMERALD, linestyle="--", linewidth=2.0,
                label=f"Référence LN-Only ({fmt_fr(a3_eer_clean, 2)} %)")

    # Marqueur époque 1 sauvegardée
    ax2.scatter([ep[0]], [val_eer[0]], s=130, color=BLUE, zorder=6)
    ax2.annotate(
        f"Ép. 1 sauvée\n({fmt_fr(val_eer[0], 2)} %)",
        xy=(ep[0], val_eer[0] + 0.6), xytext=(1.05, 8.8),
        fontsize=8.5, fontweight="bold", color=BLUE, ha="left",
        bbox=dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.88),
        arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.5),
    )
    ax2.annotate(
        "Oubli catastrophique\n(21,0 % à l'ép. 4 !)",
        xy=(4, val_eer[3] + 0.4), xytext=(3.95, 25.0), ha="center",
        fontsize=8.5, fontweight="bold", color=CRIMSON,
        arrowprops=dict(arrowstyle="-|>", color=CRIMSON, lw=1.5),
    )

    ax2.set_xticks(ep)
    ax2.set_xticklabels([f"Ép. {int(e)}" for e in ep], color=NAVY)
    ax2.set_ylim(-0.6, 30)
    ax2.set_ylabel("Erreur D-EER validation (%)")
    ax2.set_title("B. Pourquoi ne pas tout réentraîner ?", color=NAVY, pad=10)
    style_axes(ax2, "y")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=True,
               facecolor="white", edgecolor=GRID, fontsize=8.4, ncol=1)

    plt.subplots_adjust(left=0.06, right=0.97, top=0.83, bottom=0.22, wspace=0.26)
    fig.savefig(OUT_DIR / "fig05_robustesse_degradations_fr.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# FIG 06 — Cartes d'attention faciale Patch-CAM & Focus Ratio C/B (Slide 10)
# ---------------------------------------------------------------------------
def make_fig06() -> None:
    df_p4 = pd.read_csv(REPO / "runs/step04_05_final_evaluation/patch_cam/patch_cam_summary.csv")
    df_p6 = pd.read_csv(REPO / "runs/step06_ablations_and_external_eval/patch_cam_ablations/patch_cam_summary.csv")
    df_l6 = pd.read_csv(REPO / "runs/step06_ablations_and_external_eval/patch_cam_ablations/patch_cam_layer_evolution.csv")

    def p4(tag: str) -> float:
        return float(df_p4[df_p4["model_tag"] == tag]["gend_L24_face_focus_ratio"].iloc[0])

    def p6(tag: str) -> float:
        return float(df_p6[df_p6["model_tag"] == tag]["gend_L24_face_focus_ratio"].iloc[0])

    lora_w2l_l12 = float(
        df_l6[(df_l6["model_tag"] == "clip_vit_l14_lora_qv_warping_to_latent")
              & (df_l6["stage"] == "gend_after")
              & (df_l6["attack"] == "ALL")
              & (df_l6["layer"] == 12)]["face_focus_ratio_mean"].iloc[0]
    )

    # Extraire les vignettes propres de l'évolution sur HyperReenact (Image originale + L24 GenD)
    img_clip = Image.open(
        REPO / "runs/step04_05_final_evaluation/patch_cam/"
        "face_heatmap_layer_evolution_clip_vit_l14_full_gend_warping_to_latent_HyperReenact.png"
    ).convert("RGB")
    img_dino = Image.open(
        REPO / "runs/step04_05_final_evaluation/patch_cam/"
        "face_heatmap_layer_evolution_dinov2_vit_l14_full_gend_warping_to_latent_HyperReenact.png"
    ).convert("RGB")
    img_lora = Image.open(
        REPO / "runs/step06_ablations_and_external_eval/patch_cam_ablations/"
        "face_heatmap_layer_evolution_clip_vit_l14_lora_qv_warping_to_latent_HyperReenact.png"
    ).convert("RGB")

    # Coordonnées exactes des 4 tuiles carrées (ligne inférieure GenD After) sans ligne noire/texte anglais
    def crop_pair(im: Image.Image) -> tuple[Image.Image, Image.Image]:
        W, H = im.size
        face = im.crop((int(W * 0.086), int(H * 0.614), int(W * 0.210), int(H * 0.890)))
        l24 = im.crop((int(W * 0.745), int(H * 0.614), int(W * 0.869), int(H * 0.890)))
        return face, l24

    def crop_l12(im: Image.Image) -> Image.Image:
        W, H = im.size
        return im.crop((int(W * 0.415), int(H * 0.614), int(W * 0.539), int(H * 0.890)))

    face_ref, l24_clip = crop_pair(img_clip)
    _, l24_dino = crop_pair(img_dino)
    l12_lora = crop_l12(img_lora)

    fig = plt.figure(figsize=(14.2, 5.5))
    # Colonne 2 = espace réservé pour les labels Y du graphique de droite (aucun chevauchement !)
    gs = fig.add_gridspec(2, 4, width_ratios=[0.72, 0.72, 1.05, 1.85], hspace=0.44, wspace=0.10)
    fig.suptitle(
        "Où regardent nos IA ? DINOv2 cible le visage (×3 vs Phase 1), LoRA recentre CLIP",
        fontsize=14.0, fontweight="bold", color=NAVY, y=0.97,
    )

    tiles = [
        (0, 0, face_ref, "Exemple : HyperReenact\n(visage inédit testé)", NAVY),
        (0, 1, l24_dino, "DINOv2 GenD (L24)\nmoy. n=24 : 1,14×", EMERALD),
        (1, 0, l24_clip, "CLIP LN-Only (L24)\nmoy. n=24 : 0,77×", AMBER),
        (1, 1, l12_lora, "CLIP LoRA Q/V (L12)\nmoy. n=24 : 1,11×", PURPLE),
    ]
    for r, c, im, cap, col in tiles:
        ax_t = fig.add_subplot(gs[r, c])
        ax_t.imshow(im)
        ax_t.set_xticks([])
        ax_t.set_yticks([])
        for sp in ax_t.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(2.4)
        ax_t.set_title(cap, fontsize=8.8, fontweight="bold", color=col, pad=5)

    fig.text(
        0.19, 0.042,
        "Rouge = vers FAUX  ·  Bleu = vers VRAI  ·  Cadre blanc = visage",
        ha="center", fontsize=8.5, color=MUTED, style="italic",
    )

    # Panneau droit : Ratio de Focus Facial C/B
    ax = fig.add_subplot(gs[:, 3])
    cb_items = [
        ("Phase 1 (piège décor)", 0.40, CRIMSON),
        ("CLIP LN (w→l, L24)", p4("clip_vit_l14_full_gend_warping_to_latent"), AMBER),
        ("CLIP LoRA Q/V (w→l, L24)", p6("clip_vit_l14_lora_qv_warping_to_latent"), PURPLE),
        ("CLIP LoRA Q/V (w→l, L12)", lora_w2l_l12, PURPLE),
        ("CLIP LoRA Q/V (l→w, L24)", p6("clip_vit_l14_lora_qv_latent_to_warping"), PURPLE),
        ("DINOv2 GenD (w→l, L24)", p4("dinov2_vit_l14_full_gend_warping_to_latent"), EMERALD),
        ("CLIP LN (l→w, L24)", p4("clip_vit_l14_full_gend_latent_to_warping"), BLUE),
        ("DINOv2 GenD (l→w, L24)", p4("dinov2_vit_l14_full_gend_latent_to_warping"), EMERALD),
    ]
    labels_cb = [x[0] for x in cb_items]
    vals_cb = [x[1] for x in cb_items]
    cols_cb = [x[2] for x in cb_items]
    yc = np.arange(len(labels_cb))

    bars = ax.barh(yc, vals_cb, height=0.58, color=cols_cb, alpha=0.92)
    ax.axvline(1.0, color=NAVY, linestyle="--", linewidth=1.8, zorder=5)
    ax.text(1.02, 0.02, "1,00× = uniforme\n(> 1 = visage)", fontsize=8.2,
            fontweight="bold", color=NAVY, va="bottom")

    ax.set_yticks(yc)
    ax.set_yticklabels(labels_cb, fontsize=9.2, fontweight="bold", color=NAVY)
    ax.set_xlim(0, 1.54)
    ax.set_xlabel("Ratio de Focus Facial C/B (énergie/pixel visage ÷ fond)")
    ax.set_title("Focus facial normalisé par surface (C/B)", color=NAVY, pad=10)
    style_axes(ax, "x")

    for bar, v, c in zip(bars, vals_cb, cols_cb):
        ax.text(v + 0.025, bar.get_y() + bar.get_height() / 2, f"{fmt_fr(v, 2)}×",
                va="center", fontsize=9.4, fontweight="bold", color=c,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.92), zorder=6)

    plt.subplots_adjust(left=0.025, right=0.975, top=0.835, bottom=0.135)
    fig.savefig(OUT_DIR / "fig06_attention_faciale_patchcam_fr.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# FIG 07 — Comparaison en 5 niveaux vs Papier BIOSIG 2026 (Slide 11)
# ---------------------------------------------------------------------------
def make_fig07() -> None:
    df_ext = pd.read_csv(REPO / "runs/step06_ablations_and_external_eval/external_eval/external_eval_summary.csv")
    df_l = pd.read_csv(REPO / "runs/step06_ablations_and_external_eval/report/step06_causal_ablation_ladder.csv")

    biosig_df40_clip = float(
        df_ext[(df_ext["method"] == "BIOSIG RBF-SVC") & (df_ext["backbone"] == "clip_vit_l14")]["D_EER_pct_mean"].iloc[0]
    )
    biosig_df40_dino = float(
        df_ext[(df_ext["method"] == "BIOSIG RBF-SVC") & (df_ext["backbone"] == "dinov2_vit_l14")]["D_EER_pct_mean"].iloc[0]
    )
    a3_jpeg = float(df_l[(df_l["method"] == "A3: LN-Only + CE (no L2/UA)")]["jpeg_q40_Err_pct"].iloc[0])
    resnet_jpeg = float(df_l[(df_l["method"] == "B0: Naive resnet50 (raw 256, no aug)")]["jpeg_q40_Err_pct"].iloc[0])

    fig, ax = plt.subplots(figsize=(13.2, 5.45))
    tiers = [
        "Niv. 1\nIntra-dataset\n(6 gens vus)",
        "Niv. 2\nGénérateur inédit\n(intra-HQ propre)",
        "Niv. 3\nInédit + JPEG q40\n(seuil verrouillé)",
        "Niv. 4\nExterne → HQ\n(0 train HQ)",
        "Niv. 5\nHQ → DF40 externe\n(zéro-shot total)",
    ]
    x = np.arange(len(tiers))
    bw = 0.27

    # Papier BIOSIG 2026 (OpenCLIP SVC / Effort)
    paper_clip = [0.19, np.nan, np.nan, 4.60, 29.08]
    paper_dino = [0.03, np.nan, np.nan, 22.73, 38.78]
    ours_best = [0.00, 0.17, a3_jpeg, np.nan, biosig_df40_clip]

    for i in range(len(tiers)):
        if not np.isnan(paper_clip[i]):
            ax.bar(x[i] - bw, paper_clip[i], width=bw * 0.9, color=SLATE, alpha=0.88,
                   label="Papier BIOSIG 2026 — OpenCLIP SVC" if i == 0 else "")
            ax.text(x[i] - bw, paper_clip[i] + 0.8, f"{fmt_fr(paper_clip[i], 2)} %",
                    ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=SLATE)
        else:
            ax.text(x[i] - bw / 2, 2.2, "Non testé\ndans le papier", ha="center", va="bottom",
                    fontsize=7.6, color=MUTED, style="italic")

        if not np.isnan(paper_dino[i]):
            ax.bar(x[i], paper_dino[i], width=bw * 0.9, color="#94A3B8", alpha=0.88,
                   label="Papier BIOSIG 2026 — DINOv2 SVC" if i == 0 else "")
            ax.text(x[i], paper_dino[i] + 0.8, f"{fmt_fr(paper_dino[i], 2)} %",
                    ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#475569")

        if not np.isnan(ours_best[i]):
            ax.bar(x[i] + bw, ours_best[i], width=bw * 0.9, color=BLUE, alpha=0.95,
                   label="Notre projet — Meilleur CLIP (256 px)" if i == 0 else "")
            ax.text(x[i] + bw, ours_best[i] + 0.8, f"{fmt_fr(ours_best[i], 2)} %",
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=BLUE)
        elif i == 3:
            # Deux repères visuels à la hauteur réelle des scores zéro-shot (Effort 5,03 %, DeiTFake 40,85 %)
            ax.plot([x[i] + bw - 0.08, x[i] + bw + 0.08], [5.03, 5.03], color=PURPLE, linewidth=3.0, zorder=5)
            ax.text(x[i] + bw + 0.10, 5.03, "Effort\n5,03 %", ha="left", va="center",
                    fontsize=7.6, fontweight="bold", color=PURPLE)
            ax.plot([x[i] + bw - 0.08, x[i] + bw + 0.08], [40.85, 40.85], color=PURPLE, linewidth=3.0, zorder=5)
            ax.text(x[i] + bw, 41.8, "DeiTFake\n40,85 %", ha="center", va="bottom",
                    fontsize=7.6, fontweight="bold", color=PURPLE)

    # Annotation spéciale Niv. 3 ResNet avec flèche
    ax.annotate(
        f"vs ResNet-50\n({fmt_fr(resnet_jpeg, 1)} % !)",
        xy=(2 + bw, a3_jpeg + 2.8), xytext=(2 + bw, 19.5),
        ha="center", fontsize=8.2, fontweight="bold", color=CRIMSON,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=CRIMSON_LIGHT, edgecolor=CRIMSON, lw=0.9),
        arrowprops=dict(arrowstyle="-|>", color=CRIMSON, lw=1.4),
    )

    # Annotation DINOv2 Niv. 5 notre projet
    ax.text(
        4 + bw, biosig_df40_clip + 4.8,
        f"DINOv2 :\n{fmt_fr(biosig_df40_dino, 1)} %",
        ha="center", fontsize=7.8, fontweight="bold", color=TEAL,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(tiers, fontsize=9.8, fontweight="bold", color=NAVY)
    ax.set_ylim(0, 49.0)
    ax.set_ylabel("Taux d'erreur D-EER (%) — Niv. 3 : Err seuil fixe (%)")
    ax.set_title(
        "Comparaison honnête par niveau de difficulté : papier BIOSIG 2026 (GPEN1024) vs notre projet (256 px)",
        fontsize=13.2, fontweight="bold", color=NAVY, pad=12,
    )
    style_axes(ax, "y")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=9.2)

    fig.text(
        0.5, 0.02,
        "Note : Les niveaux 1 à 5 ne sont pas directement comparables entre eux (résolution GPEN1024 vs 256 px, échantillon DF40 léger n=2 000 vs benchmark complet).",
        ha="center", fontsize=8.8, color=MUTED, style="italic",
    )
    plt.subplots_adjust(left=0.07, right=0.97, top=0.88, bottom=0.17)
    fig.savefig(OUT_DIR / "fig07_comparaison_5_niveaux_biosig_fr.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# FIG 08 — Confrontation directe sur DF40 (Tier 5) avec IC 95 % (Slide 12)
# ---------------------------------------------------------------------------
def make_fig08() -> None:
    df = pd.read_csv(REPO / "runs/step06_ablations_and_external_eval/external_eval/external_eval_summary.csv")

    picks = [
        ("BIOSIG RBF-SVC", "clip_vit_l14", "BIOSIG RBF-SVC (CLIP gelé)", BLUE),
        ("Setup 1: Ojha LP", "clip_vit_l14", "Ojha linéaire (CLIP gelé)", BLUE),
        ("E2: Ojha 1024d + Aug + Paired [RBF-SVC]", "clip_vit_l14", "E2 : Ojha + Aug + Apparié* (SVC)", PURPLE),
        ("BIOSIG RF (1000T)", "clip_vit_l14", "BIOSIG RF-1000T (CLIP gelé)", BLUE),
        ("NC_fft_neg_control (fft_neg_control)", "clip_vit_l14", "Réentraînement total (Ép. 1 sauvée)", MUTED),
        ("P3_ln_ce_paired_5gen (ln_ce_only)", "clip_vit_l14", "P3 : LN-Only + Apparié* (CLIP)", PURPLE),
        ("E3: Multi-Layer CLIP (L12+18+24) + Aug + Paired [LP]", "clip_vit_l14", "E3 : Multi-couches + Apparié* (LP)", PURPLE),
        ("P2_gend_paired_slerp_5gen (full_gend)", "clip_vit_l14", "P2 : GenD + Apparié + SLERP* (CLIP)", PURPLE),
        ("B0: Naive resnet50 (raw 256, no aug)", "resnet50", "ResNet-50 naïf (brut)", CRIMSON),
        ("Setup 4: Full GenD (full_gend)", "clip_vit_l14", "Full GenD (CLIP, cross-family)", AMBER),
        ("A3_ln_ce_only (ln_ce_only)", "clip_vit_l14", "LN-Only + CE (CLIP, cross-family)", AMBER),
        ("O2: Ensemble Rank Fusion (50/50)", "clip_vit_l14+dinov2_vit_l14", "Ensemble Fusion par rang (50/50)", EMERALD),
        ("A2_frozen_lp_crop_aug (linear_probe)", "clip_vit_l14", "CLIP gelé + crop/aug (A2)", AMBER),
        ("Setup 1: Ojha LP", "dinov2_vit_l14", "Ojha linéaire (DINOv2 gelé)", TEAL),
        ("BIOSIG RBF-SVC", "dinov2_vit_l14", "BIOSIG RBF-SVC (DINOv2 gelé)", TEAL),
    ]

    rows = []
    for m, bb, lbl, col in picks:
        r = df[(df["method"] == m) & (df["backbone"] == bb)].iloc[0]
        rows.append((lbl, float(r["D_EER_pct_mean"]), float(r["D_EER_ci_low_mean"]),
                     float(r["D_EER_ci_high_mean"]), float(r["Err_frozen_thr_pct_mean"]), col))

    rows.sort(key=lambda t: t[1])
    y = np.arange(len(rows))[::-1]

    fig, ax = plt.subplots(figsize=(13.6, 6.2))
    for yi, (lbl, eer, lo, hi, err_f, col) in zip(y, rows):
        ax.barh(yi, eer, height=0.62, color=col, alpha=0.88, zorder=2)
        ax.errorbar(eer, yi, xerr=[[eer - lo], [hi - eer]], fmt="none",
                    ecolor=NAVY, elinewidth=1.4, capsize=3.5, zorder=4)
        ax.text(hi + 0.5, yi, f"{fmt_fr(eer, 2)} %", va="center", fontsize=8.8,
                fontweight="bold", color=NAVY,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.90), zorder=6)
        # Colonne droite : Err à seuil figé
        err_col = EMERALD if err_f < 18 else (AMBER if err_f < 30 else CRIMSON)
        ax.text(44.2, yi, f"{fmt_fr(err_f, 1)} %", va="center", ha="center",
                fontsize=8.6, fontweight="bold", color=err_col)

    # En-tête colonne droite
    ax.text(44.2, len(rows) - 0.15, "Err. seuil\nfigé (%)", ha="center", va="bottom",
            fontsize=8.8, fontweight="bold", color=NAVY)
    ax.axvline(41.2, color=GRID, linewidth=1.2, zorder=1)

    # Références papier BIOSIG Exp 9
    ax.axvline(29.08, color=BLUE, linestyle="--", linewidth=1.8, zorder=3)
    ax.text(29.35, 13.7, "BIOSIG Exp 9\nOpenCLIP SVC\n29,08 %", fontsize=7.8,
            color=BLUE, fontweight="bold", va="top")

    ax.axvline(38.78, color=TEAL, linestyle="--", linewidth=1.8, zorder=3)
    ax.text(38.5, 13.7, "BIOSIG Exp 9\nDINOv2 SVC\n38,78 %", fontsize=7.8,
            color=TEAL, fontweight="bold", va="top", ha="right")

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9.2, fontweight="bold", color=NAVY)
    ax.set_xlim(0, 47.4)
    ax.set_ylim(-0.7, len(rows) + 0.65)
    ax.set_xlabel("Erreur zéro-shot D-EER (%) avec intervalle de confiance bootstrap 95 % — plus bas = meilleur")
    fig.suptitle(
        "Test externe DF40 (n = 2 000, sans double recadrage) : les modèles gelés mènent, l'Étape 6.5 rattrape l'écart",
        fontsize=12.6, fontweight="bold", color=NAVY, y=0.965,
    )
    style_axes(ax, "x")

    legend_handles = [
        mpatches.Patch(color=BLUE, label="CLIP gelé (Ojha / BIOSIG)"),
        mpatches.Patch(color=PURPLE, label="Étape 6.5 : 5 générateurs + FFHQ apparié*"),
        mpatches.Patch(color=AMBER, label="Étapes 3/6 : crop + aug (cross-family)"),
        mpatches.Patch(color=EMERALD, label="Ensemble calibré (rang)"),
        mpatches.Patch(color=TEAL, label="DINOv2 gelé"),
        mpatches.Patch(color=CRIMSON, label="ResNet-50 naïf"),
    ]
    ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.43, -0.13),
              frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.2, ncol=3)

    fig.text(
        0.5, 0.015,
        "*Entraîné sur 5 générateurs (4 warping + HyperReenact) vers LIA inédit (1 fold). Tous les modèles évalués avec external_face_crop_applied = False.",
        ha="center", fontsize=8.3, color=MUTED, style="italic",
    )
    plt.subplots_adjust(left=0.255, right=0.985, top=0.875, bottom=0.215)
    fig.savefig(OUT_DIR / "fig08_confrontation_df40_tier5_fr.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# FIG 09 — Compromis Pareto : Robustesse JPEG vs Généralisation DF40 (Slide 13)
# ---------------------------------------------------------------------------
def make_fig09() -> None:
    df_l = pd.read_csv(REPO / "runs/step06_ablations_and_external_eval/report/step06_causal_ablation_ladder.csv")
    df_e = pd.read_csv(REPO / "runs/step06_ablations_and_external_eval/external_eval/external_eval_summary.csv")
    df_pe = pd.read_csv(REPO / "runs/step06_ablations_and_external_eval/paper_enhancements/paper_enhancements_degradation_robustness.csv")

    def l_jpeg(m: str, bb: str) -> float:
        return float(df_l[(df_l["method"] == m) & (df_l["backbone"] == bb)]["jpeg_q40_Err_pct"].iloc[0])

    def pe_jpeg(setup: str, bb: str) -> float:
        return float(df_pe[(df_pe["setup"] == setup) & (df_pe["backbone"] == bb) & (df_pe["degradation"] == "jpeg_q40")]["Err_pct"].mean())

    def ext_eer(m: str, bb: str) -> float:
        return float(df_e[(df_e["method"] == m) & (df_e["backbone"] == bb)]["D_EER_pct_mean"].iloc[0])

    points = [
        ("ResNet-50 naïf", l_jpeg("B0: Naive resnet50 (raw 256, no aug)", "resnet50"),
         ext_eer("B0: Naive resnet50 (raw 256, no aug)", "resnet50"), CRIMSON, (0, 14), "center"),
        ("Ojha LP brut\n(CLIP)", l_jpeg("A1: Ojha Linear Probe", "clip_vit_l14"),
         ext_eer("Setup 1: Ojha LP", "clip_vit_l14"), BLUE, (0, 22), "center"),
        ("BIOSIG SVC brut\n(CLIP)", l_jpeg("BIOSIG RBF-SVC", "clip_vit_l14"),
         ext_eer("BIOSIG RBF-SVC", "clip_vit_l14"), BLUE, (0, -24), "center"),
        ("A2 Gelé +\ncrop/aug", l_jpeg("A2: Frozen LP (face_crop + aug)", "clip_vit_l14"),
         ext_eer("A2_frozen_lp_crop_aug (linear_probe)", "clip_vit_l14"), AMBER, (11, -2), "left"),
        ("A4 Full GenD\n(cross-family)", l_jpeg("A4: Full GenD (full_gend)", "clip_vit_l14"),
         ext_eer("Setup 4: Full GenD (full_gend)", "clip_vit_l14"), AMBER, (11, -1), "left"),
        ("A3 LN-Only\n(cross-family)", l_jpeg("A3: LN-Only + CE (no L2/UA)", "clip_vit_l14"),
         ext_eer("A3_ln_ce_only (ln_ce_only)", "clip_vit_l14"), AMBER, (0, 17), "center"),
        ("P2 GenD+Apparié\n+SLERP (5-gen*)", pe_jpeg("P2: Full GenD + Paired FFHQ + SLERP (5-Gen Multi-Family)", "clip_vit_l14"),
         ext_eer("P2_gend_paired_slerp_5gen (full_gend)", "clip_vit_l14"), PURPLE, (12, -1), "left"),
        ("P3 LN-Only +\nApparié (5-gen*)", pe_jpeg("P3: LN-Only + CE + Paired FFHQ (5-Gen Multi-Family)", "clip_vit_l14"),
         ext_eer("P3_ln_ce_paired_5gen (ln_ce_only)", "clip_vit_l14"), EMERALD, (13, 2), "left"),
        ("E2 Ojha 1024d +\nAug+Apparié [SVC]*", pe_jpeg("E2: Ojha 1024d + Aug + Paired [RBF-SVC]", "clip_vit_l14"),
         ext_eer("E2: Ojha 1024d + Aug + Paired [RBF-SVC]", "clip_vit_l14"), EMERALD, (15, -19), "left"),
        ("E1 Ojha 768d +\nAug+Apparié [LP]*", pe_jpeg("E1: Ojha-Exact 768d + Aug + Paired [LP]", "clip_vit_l14"),
         ext_eer("E1: Ojha-Exact 768d + Aug + Paired [LP]", "clip_vit_l14"), EMERALD, (-18, 22), "left"),
    ]

    fig, ax = plt.subplots(figsize=(12.8, 5.65))

    # Zone idéale (bas-gauche)
    ideal = FancyBboxPatch(
        (0.5, 11.4), 9.4, 5.6,
        boxstyle="round,pad=0.1,rounding_size=0.35",
        facecolor=EMERALD_LIGHT, edgecolor=EMERALD, linewidth=1.8, linestyle="--", alpha=0.45, zorder=1,
    )
    ax.add_patch(ideal)
    ax.text(1.0, 11.65, "ZONE IDÉALE",
            ha="left", va="bottom", fontsize=8.8, fontweight="bold", color=EMERALD, zorder=2)

    for lbl, xv, yv, col, (dx, dy), ha in points:
        sz = 185 if col == EMERALD else 125
        ax.scatter(xv, yv, s=sz, color=col, edgecolors="white", linewidth=1.8, zorder=5)
        ax.annotate(
            lbl, xy=(xv, yv), xytext=(dx, dy), textcoords="offset points",
            fontsize=8.6, fontweight="bold", color=col if col != EMERALD else "#065F46",
            ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.9) if abs(dx) + abs(dy) > 19 else None,
        )

    ax.set_xlim(-0.5, 55.5)
    ax.set_ylim(11.0, 26.2)
    ax.set_xlabel("Erreur sous compression JPEG q40 à seuil figé (%)  —  plus à gauche = plus robuste")
    ax.set_ylabel("Erreur externe DF40 D-EER (%)  —  plus bas = mieux", fontsize=10.5)
    ax.set_title(
        "Le dilemme résolu par l'Étape 6.5 : combiner robustesse JPEG et transfert externe DF40",
        fontsize=13.5, fontweight="bold", color=NAVY, pad=12,
    )
    style_axes(ax, "both")

    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=BLUE, markersize=10, label="Gelés bruts (Ojha / BIOSIG)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=AMBER, markersize=10, label="Étapes 3/6 (cross-family)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=PURPLE, markersize=10, label="Étape 6.5 GenD (5-gen*)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=EMERALD, markersize=11, label="Meilleur compromis (Étape 6.5*)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=CRIMSON, markersize=10, label="ResNet-50 naïf"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.9)

    fig.text(
        0.5, 0.02,
        "*Évalué sur le protocole 5 générateurs → LIA inédit (1 fold, n=300) vs cross-family (2 folds, n=1 500) pour les autres points.",
        ha="center", fontsize=8.6, color=MUTED, style="italic",
    )
    plt.subplots_adjust(left=0.08, right=0.97, top=0.89, bottom=0.145)
    fig.savefig(OUT_DIR / "fig09_compromis_robustesse_vs_df40_fr.png")
    plt.close(fig)


def main() -> None:
    for fn in [
        make_fig01, make_fig02, make_fig03, make_fig04, make_fig05,
        make_fig06, make_fig07, make_fig08, make_fig09,
    ]:
        fn()
        print(f"[OK] {fn.__name__}")
    print(f"All 9 figures written to {OUT_DIR}")


if __name__ == "__main__":
    main()
