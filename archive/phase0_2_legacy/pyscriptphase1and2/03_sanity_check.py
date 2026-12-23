"""
03_sanity_check.py : vérifier que le cache d'embeddings est sain, avec un premier coup d'œil.

1. Contrôles techniques : alignement manifeste/embeddings, absence de NaN, de lignes nulles.
2. Mini-probing : pour chaque couche et chaque type (CLS / moyenne des patchs), on entraîne une
   régression logistique sur 'train' et on mesure AUC et EER sur 'val' et 'test' du MÊME dataset.

ATTENTION : ce sont des résultats INTRA-dataset. Un score très élevé ne prouve PAS que le modèle
détecte le reenactment : il peut exploiter un raccourci (voir la phase 0). C'est seulement un test
de bon fonctionnement du pipeline, et le point de départ de la phase 2.

Usage :  python 03_sanity_check.py --model clip
"""
import argparse
import json

import numpy as np
import pandas as pd

import common
import config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="clip")
    ap.add_argument("--layers", default=",".join(map(str, config.DEFAULT_LAYERS)),
                    help="mêmes couches que lors de l'extraction")
    args = ap.parse_args()
    layers = common.parse_layers(args.layers)

    man_raw = pd.read_csv(config.MANIFEST)
    feats = np.load(config.CACHE_DIR / f"{args.model}_feats.npy", mmap_mode="r")
    prog = json.loads((config.CACHE_DIR / f"{args.model}_progress.json").read_text())

    print("=== Contrôles techniques ===")
    print(f"manifeste : {len(man_raw)} lignes | embeddings : {feats.shape} | traités : {prog['done']}")
    man, X_all, layers, prog = common.load_cached_embeddings(args.model, layers=layers)
    print(f"NaN/inf : {(~np.isfinite(X_all)).sum()}  |  images à zéro : {(np.abs(X_all).sum(axis=(1, 2, 3)) == 0).sum()}"
          f"  |  images en échec : {len(prog['failed'])}")

    print("\n=== Mini-probing intra-dataset (train -> val / test) ===")
    rows = []
    for ds in man.dataset.unique():
        m = (man.dataset == ds).values
        for li, layer in enumerate(layers):
            for pi, pool in enumerate(common.POOLING_NAMES):
                X = X_all[m, li, pi, :]
                y = man.label.values[m]
                sp = man.split.values[m]
                clf = common.make_classifier("logreg", C=0.1)
                clf.fit(X[sp == "train"], y[sp == "train"])
                res = dict(dataset=ds, couche=layer, pooling=pool)
                sc_val = clf.decision_function(X[sp == "val"])
                m_val = common.compute_metrics(y[sp == "val"], sc_val)
                res["AUC_val"] = m_val["AUC"]
                res["EER_val_%"] = m_val["EER_%"]
                sc_test = clf.decision_function(X[sp == "test"])
                m_test = common.compute_metrics(y[sp == "test"], sc_test, fixed_threshold=m_val["thr_eer"])
                res["AUC_test"] = m_test["AUC"]
                res["EER_test_%"] = m_test["EER_%"]
                res["Err_thr_val_test_%"] = m_test["Err_thr_val_%"]
                rows.append(res)
    R = pd.DataFrame(rows).round(3)
    R.to_csv(config.RESULTS_DIR / f"sanity_{args.model}.csv", index=False)
    print(R.to_string(index=False))
    print(f"\nEcrit : {config.RESULTS_DIR / f'sanity_{args.model}.csv'}")


if __name__ == "__main__":
    main()
