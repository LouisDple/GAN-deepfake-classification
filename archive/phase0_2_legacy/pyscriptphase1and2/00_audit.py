"""
00_audit.py : PHASE 0, audit des données (aucun réseau de neurones ici).

Objectif : détecter AVANT tout entraînement les différences "bêtes" entre vrais et faux
qui permettraient à un modèle de tricher (raccourcis) : taille, format, poids des
fichiers, netteté, contenu fréquentiel...

Ce que fait le script
---------------------
1. Compte les images par source (dataset x attaque).
2. Vérifie le recouvrement des identifiants de sujets entre sources
   (important pour le split par sujet).
3. Sur un échantillon équilibré, mesure pour chaque image :
   taille native, format, poids du fichier, moyenne/écart-type des pixels,
   netteté (variance du laplacien), part d'énergie haute fréquence.
4. Calcule le spectre de Fourier moyen (profil radial) vrai vs faux et trace la figure.
5. "Classifieur trivial" : peut-on séparer vrai/faux avec ces seules mesures ?
   - AUC de chaque mesure prise seule (0.5 = inutile, 1.0 = sépare parfaitement)
   - AUC d'une forêt aléatoire, avec et sans métadonnées de fichier.
   Une AUC élevée = raccourci probable à corriger avant de continuer.

Sorties dans results/ : audit_sources.csv, audit_features.csv, audit_summary.csv,
audit_trivial_auc.csv, spectre_<dataset>.png

Usage :  python 00_audit.py                (200 images par source)
         python 00_audit.py --n 500
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")                      # pas de fenêtre : on sauvegarde les figures
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_score

import common
import config

S = config.IMG_SIZE
# Grille des rayons pour le profil radial du spectre (distance au centre en pixels)
_yy, _xx = np.indices((S, S))
R = np.hypot(_yy - S // 2, _xx - S // 2).astype(int)
R_MAX = S // 2
R_COUNT = np.bincount(R.ravel())


def radial_profile_and_hf(gray):
    """
    Spectre de Fourier 2D -> moyenne du log-énergie en fonction de la fréquence radiale.
    Basse fréquence = formes globales ; haute fréquence = détails fins et traces de génération.
    Retourne (profil, part d'énergie dans la moitié haute des fréquences).
    """
    a = gray - gray.mean()
    P = np.abs(np.fft.fftshift(np.fft.fft2(a))) ** 2
    logP = np.log10(P + 1e-8)
    prof = np.bincount(R.ravel(), logP.ravel()) / R_COUNT
    hf = P[R >= R_MAX // 2].sum() / (P.sum() + 1e-12)
    return prof[:R_MAX], float(hf)


def image_stats(path):
    """Mesures sur une image (gris, redimensionné en 224 comme le fera le modèle)."""
    with Image.open(path) as im:
        w, h = im.size
        mode, fmt = im.mode, im.format
        g = im.convert("L")
        if g.size != (S, S):
            g = g.resize((S, S), Image.BICUBIC)
        a = np.asarray(g, dtype=np.float64)
    # Laplacien discret : grande variance = image nette / texturée
    lap = (-4 * a[1:-1, 1:-1] + a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:])
    prof, hf = radial_profile_and_hf(a)
    row = dict(native_w=w, native_h=h, mode=mode, format=fmt,
               file_kb=os.path.getsize(path) / 1024,
               mean=a.mean(), std=a.std(), lap_var=lap.var(), hf_ratio=hf)
    return row, prof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200, help="images faux par source pour l'audit détaillé")
    args = ap.parse_args()

    print("=== 1) Catalogue complet ===")
    cat = common.build_catalog()
    if cat.empty:
        print("Aucune image trouvée : vérifiez DATA_ROOT et les dossiers dans config.py")
        return
    counts = cat.groupby(["dataset", "attack", "label"]).size().rename("n_images").reset_index()
    counts.to_csv(config.RESULTS_DIR / "audit_sources.csv", index=False)

    print("\n=== 2) Recouvrement des sujets entre sources ===")
    for ds in cat.dataset.unique():
        d = cat[cat.dataset == ds]
        sets = {a: set(d[d.attack == a].group) for a in d.attack.unique()}
        names = list(sets)
        mat = pd.DataFrame([[len(sets[a] & sets[b]) for b in names] for a in names],
                           index=names, columns=names)
        print(f"\n{ds} : nombre de sujets communs entre sources (diagonale = taille de la source)")
        print(mat.to_string())
        print("  -> Si des attaques FAUX partagent des sujets entre elles : normal (même cible, plusieurs attaques),\n"
              "     c'est justement pourquoi le split se fait par sujet.\n"
              "  -> Si un FAUX partage des sujets avec les VRAIS : problème de nommage/groupes à vérifier.\n"
              "  -> Si TOUS les recouvrements sont nuls alors que les attaques utilisent les mêmes cibles :\n"
              "     les noms de fichiers ne contiennent pas l'identifiant du sujet ; réglez group_regex.")

    print("\n=== 3) Mesures sur un échantillon équilibré ===")
    feats, spectra = [], {}
    for ds in cat.dataset.unique():
        sub = common.sample_dataset(cat[cat.dataset == ds], args.n, config.SEED)
        for i, r in enumerate(sub.itertuples()):
            row, prof = image_stats(r.path)
            row.update(dataset=ds, attack=r.attack, label=r.label, group=r.group)
            feats.append(row)
            spectra.setdefault((ds, r.attack), []).append(prof)
            if (i + 1) % 200 == 0:
                print(f"  {ds}: {i + 1}/{len(sub)}")
    F = pd.DataFrame(feats)
    F.to_csv(config.RESULTS_DIR / "audit_features.csv", index=False)

    # Résumé par source
    summ = F.groupby(["dataset", "attack"]).agg(
        n=("label", "size"),
        taille_native=("native_w", lambda s: f"{int(s.mode()[0])}"),
        format=("format", lambda s: s.mode()[0]),
        mode=("mode", lambda s: s.mode()[0]),
        poids_ko=("file_kb", "mean"),
        moyenne=("mean", "mean"),
        ecart_type=("std", "mean"),
        nettete=("lap_var", "mean"),
        part_hf=("hf_ratio", "mean"),
    ).round(4)
    summ.to_csv(config.RESULTS_DIR / "audit_summary.csv")
    print("\nRésumé par source :")
    print(summ.to_string())
    print("  -> Cherchez des différences systématiques entre 'real' et les attaques "
          "(taille native, format, poids, netteté, part_hf).")

    # Figure : spectres moyens
    for ds in F.dataset.unique():
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
        real_attacks = set(F[(F.dataset == ds) & (F.label == 0)].attack.unique())
        real_profs = [p for a in sorted(real_attacks) if (ds, a) in spectra for p in spectra[(ds, a)]]
        real_mean = np.mean(real_profs, axis=0) if real_profs else None
        for (d, a), profs in spectra.items():
            if d != ds:
                continue
            is_real = a in real_attacks
            m = np.mean(profs, axis=0)
            ax[0].plot(m, label=a, lw=2 if is_real else 1.2, ls="--" if is_real else "-")
            if real_mean is not None and not is_real:
                ax[1].plot(m - real_mean, label=a, lw=1.4)
        ax[0].set(title=f"{ds} : spectre moyen (log10 énergie)", xlabel="fréquence radiale (pixels)")
        ax[1].set(title="Différence faux - vrai (moyenne des vrais)", xlabel="fréquence radiale (pixels)")
        ax[1].axhline(0, color="gray", lw=0.8)
        ax[0].legend(fontsize=8)
        if real_mean is not None:
            ax[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(config.RESULTS_DIR / f"spectre_{ds}.png", dpi=130)
        plt.close(fig)

    print("\n=== 4) Classifieur trivial (peut-on tricher sans voir le visage ?) ===")
    content = ["mean", "std", "lap_var", "hf_ratio"]
    meta = ["file_kb", "native_w", "native_h"]
    out = []
    for ds in F.dataset.unique():
        d = F[F.dataset == ds]
        if d.label.nunique() < 2:
            continue
        y = d.label.values
        for c in content + meta:
            a = roc_auc_score(y, d[c].values)
            out.append(dict(dataset=ds, test=f"mesure seule : {c}", auc=max(a, 1 - a)))
        cv = GroupKFold(n_splits=5)
        for name, cols in (("forêt : contenu seul (224 gris)", content),
                           ("forêt : contenu + métadonnées fichier", content + meta)):
            rf = RandomForestClassifier(200, n_jobs=-1, random_state=config.SEED)
            auc = cross_val_score(rf, d[cols].values, y, groups=d.group.values, cv=cv,
                                  scoring="roc_auc").mean()
            out.append(dict(dataset=ds, test=name, auc=auc))
    T = pd.DataFrame(out).round(3)
    T.to_csv(config.RESULTS_DIR / "audit_trivial_auc.csv", index=False)
    print(T.to_string(index=False))
    print("\nLecture : AUC proche de 0.5 = pas de raccourci évident ; > 0.8 = il y a un biais\n"
          "à comprendre (et à corriger dans le prétraitement) avant d'entraîner quoi que ce soit.")
    print(f"\nFichiers écrits dans {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
