"""
05_phase2_attacks_loao.py : PHASE 2b — Résultats par attaque et Leave-One-Attack-Out (LOAO).

Objectif
--------
Tester la généralisation à des générateurs NON VUS à l'entraînement, sans entraîner de réseau :
  1. Évaluation PAR ATTAQUE : le classifieur est entraîné sur TOUTES les attaques (train), le seuil
     fixe est calibré sur val, puis on mesure AUC, EER et erreur à seuil fixe sur chaque attaque
     prise séparément (contre tous les vrais de test).
  2. Évaluation LEAVE-ONE-ATTACK-OUT (LOAO) : pour chaque attaque A, on entraîne sur toutes les
     attaques SAUF A, on calibre le seuil sur val SAUF A (aucune fuite de A), et on évalue sur
     l'attaque A non vue (contre les vrais de test).
  3. Probing couche par couche en LOAO (avec logreg par défaut) : permet de voir si une couche
     intermédiaire généralise mieux que la dernière couche sur les attaques non vues.

Coût de calcul (CPU)
--------------------
  - Mode par défaut : RAPIDE (~15 à 45 s par modèle).
    * Per-attack & LOAO sur la couche sélectionnée (défaut : couche 12, CLS) pour logreg,
      svc_linear et svc_rbf (C=1.0 pour svc_rbf).
    * Probing couche par couche en LOAO pour logreg (très rapide, ~5-10 s).
  - Option --all-layers : [CALCUL LOURD] si combinée avec svc_rbf (6 attaques x 5 couches x
    2 poolings = 60 entraînements SVC RBF par modèle, soit plusieurs minutes sur CPU).

Sorties dans results/
---------------------
  - phase2_per_attack_<model>.csv       : métriques par attaque (classifieur entraîné sur tout)
  - phase2_loao_<model>.csv             : métriques LOAO par attaque tenue à l'écart
  - phase2_loao_layers_<model>.csv      : probing couche par couche en LOAO (moyenne et détail)
  - phase2_attacks_loao_<model>_<ds>.png : comparaison vu vs LOAO par attaque
  - phase2_loao_layers_<model>_<ds>.png  : courbes LOAO couche par couche (CLS vs patch_moy)

Usage :
  python 05_phase2_attacks_loao.py
  python 05_phase2_attacks_loao.py --models clip dino-s --layer 12 --pooling CLS
  python 05_phase2_attacks_loao.py --models clip --classifiers logreg,svc_linear --all-layers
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


def eval_per_attack_and_loao(man_ds, X_feat, model_name, ds_name, layer, pool, classifiers, c_grid):
    """Évalue par attaque (global) et en LOAO pour une couche / un pooling donnés."""
    attacks = sorted(man_ds.loc[man_ds["label"] == 1, "attack"].unique())
    if len(attacks) < 2:
        print(f"  [INFO] {ds_name} n'a que {len(attacks)} attaque(s) : LOAO ignoré.")
        return [], []

    y = man_ds["label"].values
    sp = man_ds["split"].values
    att = man_ds["attack"].values

    m_tr_all = (sp == "train")
    m_va_all = (sp == "val")
    m_te_real = (sp == "test") & (y == 0)

    per_attack_rows = []
    loao_rows = []

    for clf_name in classifiers:
        grid = c_grid if clf_name != "svc_rbf" else [1.0]

        # ---- 1) Modèle global (toutes attaques vues) -> évaluation par attaque ----
        clf_all, best_C, thr_val_all, _ = common.fit_select_C(
            clf_name, X_feat[m_tr_all], y[m_tr_all], X_feat[m_va_all], y[m_va_all],
            c_grid=grid, seed=config.SEED,
        )
        for a in attacks:
            m_ev = m_te_real | ((sp == "test") & (att == a))
            sc = clf_all.decision_function(X_feat[m_ev])
            met = common.compute_metrics(y[m_ev], sc, fixed_threshold=thr_val_all)
            per_attack_rows.append({
                "model": model_name,
                "dataset": ds_name,
                "couche": layer,
                "pooling": pool,
                "classifieur": clf_name,
                "best_C": best_C,
                "attaque": a,
                "n_fake_test": int(((sp == "test") & (att == a)).sum()),
                "n_real_test": int(m_te_real.sum()),
                "AUC": round(met["AUC"], 4),
                "EER_%": round(met["EER_%"], 3),
                "Err_thr_val_%": round(met["Err_thr_val_%"], 3),
                "FPR_thr_val_%": round(met["FPR_thr_val_%"], 3),
                "FNR_thr_val_%": round(met["FNR_thr_val_%"], 3),
                "Err_thr0_%": round(met["Err_thr0_%"], 3),
            })

        # ---- 2) Leave-One-Attack-Out (attaque a exclue du train ET du val) ----
        for a in attacks:
            m_tr = (sp == "train") & (att != a)
            m_va = (sp == "val") & (att != a)
            m_ev = m_te_real | ((sp == "test") & (att == a))

            clf_lo, best_C_lo, thr_val_lo, _ = common.fit_select_C(
                clf_name, X_feat[m_tr], y[m_tr], X_feat[m_va], y[m_va],
                c_grid=grid, seed=config.SEED,
            )
            sc = clf_lo.decision_function(X_feat[m_ev])
            met = common.compute_metrics(y[m_ev], sc, fixed_threshold=thr_val_lo)
            loao_rows.append({
                "model": model_name,
                "dataset": ds_name,
                "couche": layer,
                "pooling": pool,
                "classifieur": clf_name,
                "best_C": best_C_lo,
                "attaque_exclue": a,
                "n_fake_test": int(((sp == "test") & (att == a)).sum()),
                "n_real_test": int(m_te_real.sum()),
                "AUC": round(met["AUC"], 4),
                "EER_%": round(met["EER_%"], 3),
                "Err_thr_val_%": round(met["Err_thr_val_%"], 3),
                "FPR_thr_val_%": round(met["FPR_thr_val_%"], 3),
                "FNR_thr_val_%": round(met["FNR_thr_val_%"], 3),
                "Err_thr0_%": round(met["Err_thr0_%"], 3),
            })

    return per_attack_rows, loao_rows


def plot_attacks_vs_loao(df_pa, df_loao, model_name, ds_name, layer, pool):
    """Compare EER (%) et erreur à seuil fixe (%) : attaque vue vs LOAO (non vue)."""
    sub_pa = df_pa[(df_pa["dataset"] == ds_name) & (df_pa["couche"] == layer) & (df_pa["pooling"] == pool)]
    sub_lo = df_loao[(df_loao["dataset"] == ds_name) & (df_loao["couche"] == layer) & (df_loao["pooling"] == pool)]
    if sub_pa.empty or sub_lo.empty:
        return

    attacks = sorted(sub_lo["attaque_exclue"].unique())
    clfs = list(sub_lo["classifieur"].unique())
    x = np.arange(len(attacks))
    width = 0.8 / max(len(clfs) * 2, 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for ci, clf_name in enumerate(clfs):
        c = colors[ci % len(colors)]
        pa_c = sub_pa[sub_pa["classifieur"] == clf_name].set_index("attaque").reindex(attacks)
        lo_c = sub_lo[sub_lo["classifieur"] == clf_name].set_index("attaque_exclue").reindex(attacks)

        off_pa = (2 * ci - len(clfs) + 0.5) * width
        off_lo = (2 * ci + 1 - len(clfs) + 0.5) * width

        axes[0].bar(x + off_pa, pa_c["EER_%"], width, color=c, alpha=0.45,
                    edgecolor=c, label=f"{clf_name} (vu)")
        axes[0].bar(x + off_lo, lo_c["EER_%"], width, color=c, alpha=0.95,
                    hatch="//", edgecolor="black", lw=0.4, label=f"{clf_name} (LOAO)")

        axes[1].bar(x + off_pa, pa_c["Err_thr_val_%"], width, color=c, alpha=0.45,
                    edgecolor=c, label=f"{clf_name} (vu)")
        axes[1].bar(x + off_lo, lo_c["Err_thr_val_%"], width, color=c, alpha=0.95,
                    hatch="//", edgecolor="black", lw=0.4, label=f"{clf_name} (LOAO)")

    for ax, metric_title in zip(axes, ["EER (%)", "Erreur à seuil fixe val (%)"]):
        ax.set_xticks(x)
        ax.set_xticklabels(attacks, rotation=20, ha="right")
        ax.set_ylabel(metric_title)
        ax.set_title(f"{model_name} (L{layer} {pool}) — {metric_title} : vu vs LOAO")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=7.5, ncol=2)

    fig.tight_layout()
    out_png = config.RESULTS_DIR / f"phase2_attacks_loao_{model_name}_{ds_name}.png"
    fig.savefig(out_png, dpi=140)
    plt.close(fig)
    print(f"  [FIG] {out_png}")


def plot_loao_layers(df_layers, model_name, ds_name, layers):
    """Trace les courbes LOAO moyennes (AUC et EER) couche par couche."""
    sub = df_layers[df_layers["dataset"] == ds_name]
    if sub.empty:
        return

    agg = sub.groupby(["couche", "pooling", "classifieur"], as_index=False).agg(
        AUC_mean=("AUC", "mean"),
        AUC_min=("AUC", "min"),
        EER_mean=("EER_%", "mean"),
        EER_max=("EER_%", "max"),
        Err_val_mean=("Err_thr_val_%", "mean"),
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for (clf_name, pool), g in agg.groupby(["classifieur", "pooling"]):
        g = g.sort_values("couche")
        ls = "-" if pool == "CLS" else "--"
        lbl = f"{clf_name} ({pool})"
        axes[0].plot(g["couche"], g["AUC_mean"], marker="o", ls=ls, lw=1.7, label=lbl)
        axes[1].plot(g["couche"], g["EER_mean"], marker="o", ls=ls, lw=1.7, label=lbl)

    axes[0].set(title=f"{model_name} ({ds_name}) : AUC moyenne LOAO par couche",
                xlabel="Couche ViT", ylabel="AUC moyenne LOAO", xticks=layers)
    axes[1].set(title=f"{model_name} ({ds_name}) : EER (%) moyenne LOAO par couche",
                xlabel="Couche ViT", ylabel="EER (%) moyenne LOAO", xticks=layers)
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.tight_layout()
    out_png = config.RESULTS_DIR / f"phase2_loao_layers_{model_name}_{ds_name}.png"
    fig.savefig(out_png, dpi=140)
    plt.close(fig)
    print(f"  [FIG] {out_png}")


def run_for_model(model_name, layers, target_layer, target_pool, classifiers, c_grid, all_layers=False):
    t0 = time.time()
    print(f"\n{'=' * 72}")
    print(f"PHASE 2b — Par attaque & Leave-One-Attack-Out : {model_name}")
    print(f"{'=' * 72}")
    man, X_all, layers, _ = common.load_cached_embeddings(model_name, layers=layers)

    if target_layer not in layers:
        raise ValueError(f"Couche {target_layer} absente de {layers}")
    li_target = layers.index(target_layer)
    pi_target = common.POOLING_NAMES.index(target_pool)

    if all_layers and "svc_rbf" in classifiers:
        print("[CALCUL LOURD] --all-layers + svc_rbf : LOAO sur toutes les couches avec noyau RBF (plusieurs minutes CPU).")

    pa_rows, loao_rows, layer_loao_rows = [], [], []

    for ds_name in sorted(man["dataset"].unique()):
        m_ds = (man["dataset"] == ds_name).values
        man_ds = man.loc[m_ds].reset_index(drop=True)
        X_ds = X_all[m_ds]

        # 1) Comparaison complète des classifieurs sur la couche cible
        pa, lo = eval_per_attack_and_loao(
            man_ds, X_ds[:, li_target, pi_target, :],
            model_name, ds_name, target_layer, target_pool, classifiers, c_grid,
        )
        pa_rows.extend(pa)
        loao_rows.extend(lo)

        # 2) Probing couche par couche en LOAO (logreg par défaut pour rester rapide ; tous si --all-layers)
        layer_clfs = classifiers if all_layers else ["logreg"]
        for li, layer in enumerate(layers):
            for pi, pool in enumerate(common.POOLING_NAMES):
                _, lo_l = eval_per_attack_and_loao(
                    man_ds, X_ds[:, li, pi, :],
                    model_name, ds_name, layer, pool, layer_clfs, c_grid=[0.1, 1.0],
                )
                layer_loao_rows.extend(lo_l)

    df_pa = pd.DataFrame(pa_rows)
    df_lo = pd.DataFrame(loao_rows)
    df_lo_layers = pd.DataFrame(layer_loao_rows)

    out_pa = config.RESULTS_DIR / f"phase2_per_attack_{model_name}.csv"
    out_lo = config.RESULTS_DIR / f"phase2_loao_{model_name}.csv"
    out_lo_l = config.RESULTS_DIR / f"phase2_loao_layers_{model_name}.csv"
    df_pa.to_csv(out_pa, index=False)
    df_lo.to_csv(out_lo, index=False)
    df_lo_layers.to_csv(out_lo_l, index=False)

    print(f"  [CSV] {out_pa}")
    print(f"  [CSV] {out_lo}")
    print(f"  [CSV] {out_lo_l}  ({time.time() - t0:.1f}s)")

    if not df_lo.empty:
        print(f"\nRésumé LOAO ({model_name}, couche {target_layer}, {target_pool}) :")
        piv = df_lo.groupby(["dataset", "classifieur"], as_index=False).agg(
            AUC_moy=("AUC", "mean"),
            AUC_min=("AUC", "min"),
            EER_moy=("EER_%", "mean"),
            EER_max=("EER_%", "max"),
            Err_thr_val_moy=("Err_thr_val_%", "mean"),
        ).round(3)
        print(piv.to_string(index=False))

        for ds_name in sorted(df_lo["dataset"].unique()):
            plot_attacks_vs_loao(df_pa, df_lo, model_name, ds_name, target_layer, target_pool)
            plot_loao_layers(df_lo_layers, model_name, ds_name, layers)


def main():
    ap = argparse.ArgumentParser(description="Phase 2b : résultats par attaque et Leave-One-Attack-Out.")
    ap.add_argument("--models", nargs="+", default=None,
                    help="Modèles à évaluer (défaut : tous les modèles dans cache/)")
    ap.add_argument("--layers", default=",".join(map(str, config.DEFAULT_LAYERS)),
                    help="Couches extraites en phase 1")
    ap.add_argument("--layer", type=int, default=12, help="Couche principale pour la comparaison des classifieurs")
    ap.add_argument("--pooling", choices=common.POOLING_NAMES, default="CLS",
                    help="Pooling principal : CLS ou patch_moy")
    ap.add_argument("--classifiers", default="logreg,svc_linear,svc_rbf",
                    help="Classifieurs : logreg,svc_linear,svc_rbf")
    ap.add_argument("--c-grid", default=",".join(map(str, config.PHASE2_C_GRID)))
    ap.add_argument("--all-layers", action="store_true",
                    help="[CALCUL LOURD si svc_rbf] Lance tous les classifieurs sur toutes les couches en LOAO")
    args = ap.parse_args()

    models = args.models or common.available_cached_models()
    if not models:
        raise SystemExit("Aucun cache d'embeddings trouvé dans cache/.")

    layers = common.parse_layers(args.layers)
    classifiers = [c.strip() for c in args.classifiers.split(",") if c.strip()]
    c_grid = [float(x.strip()) for x in args.c_grid.split(",") if x.strip()]

    for m in models:
        run_for_model(m, layers, args.layer, args.pooling, classifiers, c_grid, all_layers=args.all_layers)


if __name__ == "__main__":
    main()
