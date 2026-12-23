"""
04_phase2_baselines.py : PHASE 2a — Baselines (Régression Logistique & SVC) et probing couche par couche.

Objectif
--------
Évaluer sans aucun entraînement de réseau (uniquement sur les embeddings mis en cache en phase 1) :
  1. Les baselines classiques :
       - Régression logistique (logreg)
       - SVC linéaire (svc_linear)
       - SVC à noyau RBF (svc_rbf)
  2. Le probing couche par couche (ex. couches 4, 6, 8, 10, 12) et par pooling (CLS vs patch_moy),
     en intra-dataset (train -> val / test) ET automatiquement en cross-dataset dès que plusieurs
     datasets (ex. HQReenact, DF40, DFF) sont présents dans subset_manifest.csv.
  3. Toutes les métriques de la phase 2 :
       - AUC (aire sous la courbe ROC)
       - EER (%) (Equal Error Rate = D-EER)
       - Erreur à seuil fixe (%) : seuil calibré à l'EER sur 'val' (Err_thr_val_%), ainsi que
         FPR/FNR à ce seuil et erreur au seuil 0 (Err_thr0_%).

Coût de calcul (CPU)
--------------------
  - logreg et svc_linear : RAPIDE (quelques secondes au total pour 6 000 images x 5 couches x 2 poolings).
  - svc_rbf : MODÉRÉ (~2 à 6 s par entraînement sur 4 200 images x 768 dims).
    Par défaut, la grille de C est parcourue pour logreg/svc_linear, et fixée à C=1.0 pour svc_rbf
    lors du balayage de toutes les couches (~30-60 s par modèle).
    L'option --full-rbf-grid lance la grille complète sur svc_rbf (CALCUL PLUS LOURD : plusieurs minutes).

Sorties dans results/
---------------------
  - phase2_layer_probing_<model>.csv   : résultats détaillés (couche x pooling x classifieur x eval)
  - phase2_baselines_summary.csv       : synthèse des meilleures couches par modèle et classifieur
  - phase2_layer_probing_<model>.png   : courbes AUC et EER couche par couche

Usage :
  python 04_phase2_baselines.py                        # tous les modèles présents dans cache/
  python 04_phase2_baselines.py --models clip dino-s
  python 04_phase2_baselines.py --models clip --classifiers logreg,svc_linear   # ultra-rapide
  python 04_phase2_baselines.py --models clip --full-rbf-grid                   # plus long sur CPU
"""
import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common
import config


def plot_layer_probing(df_model, model_name, layers):
    """Trace l'évolution d'AUC et d'EER (%) couche par couche (CLS vs patch_moy, par classifieur)."""
    intra = df_model[df_model["train_dataset"] == df_model["eval_dataset"]]
    datasets = sorted(intra["train_dataset"].unique())
    if not datasets:
        return

    for ds in datasets:
        sub = intra[intra["train_dataset"] == ds]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        styles = {
            ("logreg", "CLS"):        dict(marker="o", ls="-"),
            ("logreg", "patch_moy"):  dict(marker="o", ls="--"),
            ("svc_linear", "CLS"):    dict(marker="s", ls="-"),
            ("svc_linear", "patch_moy"): dict(marker="s", ls="--"),
            ("svc_rbf", "CLS"):       dict(marker="^", ls="-"),
            ("svc_rbf", "patch_moy"): dict(marker="^", ls="--"),
        }

        for clf_name in sub["classifieur"].unique():
            for pool in common.POOLING_NAMES:
                d = sub[(sub["classifieur"] == clf_name) & (sub["pooling"] == pool)].sort_values("couche")
                if d.empty:
                    continue
                st = styles.get((clf_name, pool), dict(marker="o", ls="-"))
                lbl = f"{clf_name} ({pool})"
                axes[0].plot(d["couche"], d["AUC_test"], label=lbl, lw=1.6, **st)
                axes[1].plot(d["couche"], d["EER_test_%"], label=lbl, lw=1.6, **st)

        axes[0].set(
            title=f"{model_name} sur {ds} : AUC (test) par couche",
            xlabel="Couche ViT",
            ylabel="AUC",
            xticks=layers,
        )
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(fontsize=8)

        axes[1].set(
            title=f"{model_name} sur {ds} : EER (%) (test) par couche",
            xlabel="Couche ViT",
            ylabel="EER (%)",
            xticks=layers,
        )
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(fontsize=8)

        fig.tight_layout()
        out_png = config.RESULTS_DIR / f"phase2_layer_probing_{model_name}_{ds}.png"
        fig.savefig(out_png, dpi=140)
        plt.close(fig)
        print(f"  [FIG] {out_png}")


def run_for_model(model_name, layers, classifiers, c_grid, full_rbf_grid=False):
    t0 = time.time()
    print(f"\n{'=' * 72}")
    print(f"PHASE 2a — Baselines & probing couche par couche : {model_name}")
    print(f"{'=' * 72}")
    man, X_all, layers, _ = common.load_cached_embeddings(model_name, layers=layers)
    datasets = sorted(man["dataset"].unique())

    if "svc_rbf" in classifiers:
        if full_rbf_grid:
            print("[CALCUL LOURD] --full-rbf-grid activé : SVC RBF avec grille de C sur toutes les couches.")
        else:
            print("[INFO CALCUL] SVC RBF évalué avec C=1.0 par défaut (~30-60s sur CPU). "
                  "Ajoutez --full-rbf-grid pour tester toute la grille de C.")

    rows = []
    for train_ds in datasets:
        m_tr_ds = (man["dataset"] == train_ds).values
        sp_tr_ds = man["split"].values[m_tr_ds]
        y_tr_ds = man["label"].values[m_tr_ds]

        for li, layer in enumerate(layers):
            for pi, pool in enumerate(common.POOLING_NAMES):
                X_ds = X_all[m_tr_ds, li, pi, :]
                X_tr, y_tr = X_ds[sp_tr_ds == "train"], y_tr_ds[sp_tr_ds == "train"]
                X_va, y_va = X_ds[sp_tr_ds == "val"], y_tr_ds[sp_tr_ds == "val"]

                for clf_name in classifiers:
                    grid = c_grid if (clf_name != "svc_rbf" or full_rbf_grid) else [1.0]
                    clf, best_C, thr_val, m_va = common.fit_select_C(
                        clf_name, X_tr, y_tr, X_va, y_va, c_grid=grid, seed=config.SEED
                    )

                    # Évaluation sur tous les datasets présents (intra = split test ; cross = tout le dataset)
                    for eval_ds in datasets:
                        if eval_ds == train_ds:
                            m_ev = (man["dataset"] == eval_ds).values & (man["split"] == "test").values
                            eval_split = "test"
                        else:
                            m_ev = (man["dataset"] == eval_ds).values
                            eval_split = "all"

                        X_ev = X_all[m_ev, li, pi, :]
                        y_ev = man["label"].values[m_ev]
                        if len(np.unique(y_ev)) < 2:
                            continue

                        sc_ev = clf.decision_function(X_ev)
                        m_ev_res = common.compute_metrics(y_ev, sc_ev, fixed_threshold=thr_val)

                        rows.append({
                            "model": model_name,
                            "train_dataset": train_ds,
                            "eval_dataset": eval_ds,
                            "eval_split": eval_split,
                            "couche": layer,
                            "pooling": pool,
                            "classifieur": clf_name,
                            "best_C": best_C,
                            "thr_val": round(thr_val, 4),
                            "AUC_val": round(m_va["AUC"], 4),
                            "EER_val_%": round(m_va["EER_%"], 3),
                            "AUC_test": round(m_ev_res["AUC"], 4),
                            "EER_test_%": round(m_ev_res["EER_%"], 3),
                            "Err_thr_val_%": round(m_ev_res["Err_thr_val_%"], 3),
                            "FPR_thr_val_%": round(m_ev_res["FPR_thr_val_%"], 3),
                            "FNR_thr_val_%": round(m_ev_res["FNR_thr_val_%"], 3),
                            "Err_thr0_%": round(m_ev_res["Err_thr0_%"], 3),
                        })

    df = pd.DataFrame(rows)
    out_csv = config.RESULTS_DIR / f"phase2_layer_probing_{model_name}.csv"
    df.to_csv(out_csv, index=False)
    print(f"  [CSV] {out_csv}  ({len(df)} lignes, {time.time() - t0:.1f}s)")

    plot_layer_probing(df, model_name, layers)
    return df


def main():
    ap = argparse.ArgumentParser(description="Phase 2a : baselines LogReg/SVC et probing couche par couche.")
    ap.add_argument("--models", nargs="+", default=None,
                    help="Modèles à évaluer (défaut : tous les modèles dans cache/)")
    ap.add_argument("--layers", default=",".join(map(str, config.DEFAULT_LAYERS)),
                    help="Couches extraites en phase 1 (ex. 4,6,8,10,12)")
    ap.add_argument("--classifiers", default="logreg,svc_linear,svc_rbf",
                    help="Classifieurs séparés par des virgules : logreg,svc_linear,svc_rbf")
    ap.add_argument("--c-grid", default=",".join(map(str, config.PHASE2_C_GRID)),
                    help="Grille de régularisation C pour la sélection sur val")
    ap.add_argument("--full-rbf-grid", action="store_true",
                    help="[CALCUL LOURD] Parcourt aussi toute la grille de C pour svc_rbf")
    args = ap.parse_args()

    models = args.models or common.available_cached_models()
    if not models:
        raise SystemExit("Aucun cache d'embeddings trouvé dans cache/. Lancez 02_extract_embeddings.py.")

    layers = common.parse_layers(args.layers)
    classifiers = [c.strip() for c in args.classifiers.split(",") if c.strip()]
    c_grid = [float(x.strip()) for x in args.c_grid.split(",") if x.strip()]

    all_dfs = []
    for m in models:
        all_dfs.append(run_for_model(m, layers, classifiers, c_grid, full_rbf_grid=args.full_rbf_grid))

    full_df = pd.concat(all_dfs, ignore_index=True)

    # Tableau de synthèse : meilleure (couche, pooling) selon AUC_val / EER_val_% pour chaque configuration
    summary_rows = []
    group_cols = ["model", "train_dataset", "eval_dataset", "classifieur"]
    for keys, g in full_df.groupby(group_cols):
        g_sorted = g.sort_values(["AUC_val", "EER_val_%", "AUC_test", "EER_test_%"],
                                 ascending=[False, True, False, True])
        summary_rows.append(g_sorted.iloc[0])
    summary = pd.DataFrame(summary_rows).reset_index(drop=True)

    sum_csv = config.RESULTS_DIR / "phase2_baselines_summary.csv"
    summary.to_csv(sum_csv, index=False)

    print(f"\n{'=' * 72}")
    print("SYNTHÈSE BASELINES PHASE 2 (meilleure couche/pooling sélectionnée sur val)")
    print(f"{'=' * 72}")
    cols_show = ["model", "train_dataset", "eval_dataset", "classifieur", "couche", "pooling",
                 "AUC_test", "EER_test_%", "Err_thr_val_%", "Err_thr0_%"]
    print(summary[cols_show].to_string(index=False))
    print(f"\nÉcrit : {sum_csv}")
    print("\nNote : si AUC_test est proche de 1.000 en intra-dataset, vérifiez le raccourci avec")
    print("       05_phase2_attacks_loao.py (attaques non vues) et 07_phase2_paired_reals.py (vrais appariés).")


if __name__ == "__main__":
    main()
