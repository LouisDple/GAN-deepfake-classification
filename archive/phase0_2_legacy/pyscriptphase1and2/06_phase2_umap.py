"""
06_phase2_umap.py : PHASE 2c — Diagnostic visuel UMAP (par label, par attaque, puis par dataset).

Objectif
--------
Projeter en 2D les embeddings mis en cache afin d'inspecter visuellement la géométrie de l'espace :
  1. Coloration PAR LABEL (vrai vs faux) : les vrais et les faux sont-ils déjà séparés sans
     entraînement ? Si la séparation est nette dès la couche 4 ou 6, c'est souvent le signe d'un
     raccourci bas-niveau (netteté, contraste, spectre).
  2. Coloration PAR ATTAQUE : une attaque (ex. HyperReenact) se détache-t-elle des autres ?
     Les attaques forment-elles des îlots distincts (risque en LOAO) ?
  3. Coloration PAR DATASET : dès que DF40 / DFF sont activés dans config.py et extraits, permet
     de vérifier si le modèle sépare d'abord les datasets (biais de domaine) plutôt que vrai/faux.

Dépendance UMAP
---------------
  Utilise `umap-learn` (`pip install umap-learn`) si installé.
  Sinon, bascule automatiquement sur PCA(50) + t-SNE (scikit-learn) avec un avertissement clair,
  pour que le script reste 100 % exécutable sans installation supplémentaire.

Coût de calcul (CPU)
--------------------
  - Pour 2 000 à 3 000 points après PCA(50) : RAPIDE (~5 à 20 s par projection sur CPU).
  - Au-delà de 5 000 points (ou avec --all-layers) : MODÉRÉ (~1 à 2 min).
    Le paramètre --max-points (défaut 2500) effectue un sous-échantillonnage stratifié par
    (dataset, attaque) pour garder un temps d'exécution court.

Sorties dans results/
---------------------
  - phase2_umap_<model>_L<layer>_<pool>.png : figure 3 panneaux (par label, par attaque, par dataset)
  - phase2_umap_<model>_L<layer>_<pool>.csv : coordonnées 2D + métadonnées (réutilisable en notebook)

Usage :
  python 06_phase2_umap.py
  python 06_phase2_umap.py --models clip dino-s --layers-plot 6,12 --pooling CLS
  python 06_phase2_umap.py --models clip --method tsne --max-points 2000
"""
import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

import common
import config


def stratified_subsample_indices(man, max_points, seed=config.SEED):
    """Sous-échantillonne de manière stratifiée par (dataset, attack) jusqu'à max_points."""
    if max_points <= 0 or len(man) <= max_points:
        return np.arange(len(man))
    rng = np.random.RandomState(seed)
    groups = man.groupby(["dataset", "attack"]).indices
    per_group = max(1, max_points // max(len(groups), 1))
    chosen = []
    for _, idxs in sorted(groups.items()):
        idxs = np.asarray(idxs)
        k = min(len(idxs), per_group)
        chosen.append(rng.choice(idxs, size=k, replace=False))
    return np.sort(np.concatenate(chosen))


def project_2d(X, method="auto", seed=config.SEED, n_neighbors=25, min_dist=0.15):
    """Standardise, applique PCA(<=50) puis UMAP (ou t-SNE si umap-learn absent)."""
    Xs = StandardScaler().fit_transform(X)
    n_pca = min(50, Xs.shape[0] - 1, Xs.shape[1])
    Xp = PCA(n_components=n_pca, random_state=seed).fit_transform(Xs)

    use_umap = False
    if method in ("auto", "umap"):
        try:
            import umap  # type: ignore
            use_umap = True
        except ImportError:
            if method == "umap":
                raise SystemExit(
                    "umap-learn n'est pas installé. Installez-le avec : pip install umap-learn\n"
                    "Ou utilisez --method auto / --method tsne."
                )
            print("  [INFO] umap-learn non installé -> repli automatique sur t-SNE "
                  "(installez `pip install umap-learn` pour le véritable UMAP).")

    if use_umap:
        reducer = umap.UMAP(
            n_components=2,
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            metric="cosine",
            random_state=seed,
        )
        Z = reducer.fit_transform(Xp)
        return Z, "UMAP"

    from sklearn.manifold import TSNE
    perp = min(30, max(5, (len(Xp) - 1) // 3))
    reducer = TSNE(
        n_components=2,
        perplexity=perp,
        init="pca",
        learning_rate="auto",
        random_state=seed,
    )
    Z = reducer.fit_transform(Xp)
    return Z, "t-SNE (repli UMAP)"


def plot_three_panels(Z, sub_man, model_name, layer, pool, algo_name, out_png):
    """Trace 3 panneaux : (1) par label, (2) par attaque/source, (3) par dataset."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

    # --- Panneau 1 : Par label (Vrai vs Faux) ---
    ax = axes[0]
    for lbl, name, col in ((0, "Vrai (bona fide)", "#1f77b4"), (1, "Faux (reenactment)", "#d62728")):
        m = (sub_man["label"].values == lbl)
        ax.scatter(Z[m, 0], Z[m, 1], s=10, alpha=0.55, c=col, label=f"{name} (n={m.sum()})", rasterized=True)
    sil_lbl = silhouette_score(Z, sub_man["label"].values) if sub_man["label"].nunique() > 1 else np.nan
    ax.set_title(f"1) Par label  (silhouette={sil_lbl:.3f})")
    ax.legend(fontsize=8, markerscale=1.8)
    ax.set_xlabel("Dim 1")
    ax.set_ylabel("Dim 2")

    # --- Panneau 2 : Par attaque (les vrais regroupés en 'real') ---
    ax = axes[1]
    att_plot = np.where(sub_man["label"].values == 0, "real (tous)", sub_man["attack"].values)
    uniq_att = ["real (tous)"] + sorted([a for a in np.unique(att_plot) if a != "real (tous)"])
    cmap = plt.get_cmap("tab10")
    for idx, a in enumerate(uniq_att):
        m = (att_plot == a)
        col = "#444444" if a == "real (tous)" else cmap((idx - 1) % 10)
        alpha = 0.28 if a == "real (tous)" else 0.72
        ax.scatter(Z[m, 0], Z[m, 1], s=10, alpha=alpha, color=col, label=a, rasterized=True)
    ax.set_title("2) Par attaque (vrais vs chaque générateur)")
    ax.legend(fontsize=7.5, markerscale=1.8, ncol=2)
    ax.set_xlabel("Dim 1")

    # --- Panneau 3 : Par dataset ---
    ax = axes[2]
    datasets = sorted(sub_man["dataset"].unique())
    if len(datasets) > 1:
        for idx, ds in enumerate(datasets):
            m = (sub_man["dataset"].values == ds)
            ax.scatter(Z[m, 0], Z[m, 1], s=10, alpha=0.6, color=cmap(idx % 10),
                       label=f"{ds} (n={m.sum()})", rasterized=True)
        sil_ds = silhouette_score(Z, sub_man["dataset"].values)
        ax.set_title(f"3) Par dataset  (silhouette={sil_ds:.3f})")
        ax.legend(fontsize=8, markerscale=1.8)
    else:
        # Un seul dataset présent pour l'instant : on colore par dataset + split et on l'indique clairement
        ds = datasets[0]
        for idx, sp in enumerate(("train", "val", "test")):
            m = (sub_man["split"].values == sp)
            if m.any():
                ax.scatter(Z[m, 0], Z[m, 1], s=10, alpha=0.5, color=cmap(idx % 10),
                           label=f"{ds} / {sp} (n={m.sum()})", rasterized=True)
        ax.set_title(f"3) Par dataset (1 seul actif : {ds} — par split)")
        ax.legend(fontsize=8, markerscale=1.8)
    ax.set_xlabel("Dim 1")

    fig.suptitle(f"{algo_name} — {model_name} | couche {layer} | pooling {pool} (N={len(sub_man)})",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def run_for_model(model_name, all_layers, plot_layers, poolings, method, max_points):
    print(f"\n{'=' * 72}")
    print(f"PHASE 2c — Projection UMAP : {model_name}")
    print(f"{'=' * 72}")
    man, X_all, all_layers, _ = common.load_cached_embeddings(model_name, layers=all_layers)
    idx = stratified_subsample_indices(man, max_points=max_points, seed=config.SEED)
    sub_man = man.iloc[idx].reset_index(drop=True)
    print(f"  Échantillon projeté : {len(sub_man)} / {len(man)} images (stratifié par dataset x attaque)")

    for layer in plot_layers:
        if layer not in all_layers:
            print(f"  [ATTENTION] couche {layer} absente de {all_layers}, ignorée.")
            continue
        li = all_layers.index(layer)
        for pool in poolings:
            pi = common.POOLING_NAMES.index(pool)
            t0 = time.time()
            Z, algo_name = project_2d(X_all[idx, li, pi, :], method=method, seed=config.SEED)

            out_png = config.RESULTS_DIR / f"phase2_umap_{model_name}_L{layer}_{pool}.png"
            out_csv = config.RESULTS_DIR / f"phase2_umap_{model_name}_L{layer}_{pool}.csv"

            plot_three_panels(Z, sub_man, model_name, layer, pool, algo_name, out_png)
            coords = sub_man[["dataset", "label", "attack", "split", "group"]].copy()
            coords["dim1"] = np.round(Z[:, 0], 4)
            coords["dim2"] = np.round(Z[:, 1], 4)
            coords["algo"] = algo_name
            coords.to_csv(out_csv, index=False)

            sil = silhouette_score(Z, sub_man["label"].values) if sub_man["label"].nunique() > 1 else np.nan
            print(f"  [{algo_name}] L{layer} {pool:9s} | silhouette(label)={sil:.3f} | {time.time() - t0:.1f}s -> {out_png.name}")


def main():
    ap = argparse.ArgumentParser(description="Phase 2c : UMAP par label, par attaque et par dataset.")
    ap.add_argument("--models", nargs="+", default=None,
                    help="Modèles à projeter (défaut : tous les modèles dans cache/)")
    ap.add_argument("--layers", default=",".join(map(str, config.DEFAULT_LAYERS)),
                    help="Couches présentes dans le cache d'embeddings")
    ap.add_argument("--layers-plot", default="6,12",
                    help="Couches à projeter en 2D (défaut : 6,12 pour comparer intermédiaire vs finale)")
    ap.add_argument("--poolings", default="CLS",
                    help="Poolings à projeter : CLS, patch_moy, ou CLS,patch_moy")
    ap.add_argument("--method", choices=("auto", "umap", "tsne"), default="auto",
                    help="auto = UMAP si umap-learn est installé, sinon repli t-SNE")
    ap.add_argument("--max-points", type=int, default=2500,
                    help="Nombre max de points projetés (défaut 2500 ; 0 = tous)")
    args = ap.parse_args()

    models = args.models or common.available_cached_models()
    if not models:
        raise SystemExit("Aucun cache d'embeddings trouvé dans cache/.")

    all_layers = common.parse_layers(args.layers)
    plot_layers = common.parse_layers(args.layers_plot)
    poolings = [p.strip() for p in args.poolings.split(",") if p.strip()]

    for m in models:
        run_for_model(m, all_layers, plot_layers, poolings, args.method, args.max_points)


if __name__ == "__main__":
    main()
