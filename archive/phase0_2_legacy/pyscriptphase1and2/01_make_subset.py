"""
01_make_subset.py : PHASE 1a, construire un sous-échantillon équilibré, découpé par sujet.

Pourquoi un sous-échantillon ?
  Avec 8 Go de RAM et un CPU, on ne traite pas 70 000 images pour démarrer.
  3 000 faux (6 attaques x 500) + 3 000 vrais suffisent pour le diagnostic.

Ce que fait le script
  1. Construit le catalogue des images.
  2. Pour chaque dataset activé : tire n_fake_per_source faux par attaque + autant de vrais au total,
     en respectant 70/15/15 pour train/val/test (split par SUJET, voir common.split_of).
  3. Vérifie qu'aucun sujet n'apparaît dans deux splits (sinon fuite de données).
  4. Mélange les lignes (important : si l'extraction est interrompue, ce qui est déjà
     calculé reste représentatif) et écrit subset_manifest.csv.

Usage :  python 01_make_subset.py
"""
import pandas as pd

import common
import config


def main():
    print("Catalogue des images :")
    cat = common.build_catalog()
    if cat.empty:
        print("Aucune image trouvée : vérifiez config.py")
        return

    parts = []
    for ds in cat.dataset.unique():
        n = config.DATASETS[ds]["n_fake_per_source"]
        parts.append(common.sample_dataset(cat[cat.dataset == ds], n, config.SEED, stratify_split=True))
    man = pd.concat(parts).sample(frac=1.0, random_state=config.SEED).reset_index(drop=True)

    # --- Contrôle anti-fuite : un sujet ne doit jamais être dans deux splits ---
    n_splits_per_group = man.groupby("group").split.nunique()
    assert (n_splits_per_group == 1).all(), "Fuite : un sujet apparaît dans plusieurs splits !"
    print("\n[OK] Aucun sujet n'apparaît dans deux splits.")

    man.to_csv(config.MANIFEST, index=False)
    print(f"[OK] Manifeste écrit : {config.MANIFEST}  ({len(man)} images)\n")

    print("Répartition (dataset, attaque) x split :")
    print(pd.crosstab([man.dataset, man.attack], man.split).to_string())
    print("\nÉquilibre vrai/faux par split :")
    print(pd.crosstab([man.dataset, man.split], man.label.map({0: "vrai", 1: "faux"})).to_string())


if __name__ == "__main__":
    main()
