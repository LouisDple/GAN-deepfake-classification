"""
01b_export_subset.py : exporter un sous-échantillon sous forme de DOSSIERS d'images PNG.

Même logique d'échantillonnage que 01_make_subset.py (équilibré vrai/faux, split par sujet,
contrôle anti-fuite), mais au lieu d'écrire seulement une liste, le script COPIE les images
dans une arborescence prête à être envoyée (clé USB, Drive, ordinateur plus puissant...).

Arborescence produite :

    export_subset/
        train/
            real/real_dagan/xxx.png ...        (vrais, un sous-dossier par source)
            fake/DaGAN/xxx.png ...             (faux, un sous-dossier par attaque)
        val/   (même structure)
        test/  (même structure)
        manifest.csv                           (chemins RELATIFS : le dossier est autonome)

Deux modes :
  1) Par défaut : exporte exactement les images du subset_manifest.csv déjà créé par
     01_make_subset.py (donc cohérent avec vos embeddings).
  2) Avec --n : tire un NOUVEAU sous-échantillon de n faux par attaque (+ autant de vrais),
     sans toucher à subset_manifest.csv. Pratique pour exporter un jeu plus petit ou plus grand.

Usage :
  python 01b_export_subset.py                         # exporte le manifeste existant
  python 01b_export_subset.py --n 200                 # nouveau subset : 200 faux/attaque
  python 01b_export_subset.py --n 200 --zip           # + archive .zip
  python 01b_export_subset.py --out D:\\export_test --dataset HQReenact
"""
import argparse
import shutil
from pathlib import Path

import pandas as pd
from tqdm import tqdm

import common
import config


def new_subset(n, datasets):
    """Tire un nouveau sous-échantillon équilibré (mêmes règles que 01_make_subset.py)."""
    print("Catalogue des images :")
    cat = common.build_catalog(only=datasets)
    if cat.empty:
        raise SystemExit("Aucune image trouvée : vérifiez config.py")
    parts = [common.sample_dataset(cat[cat.dataset == ds], n, config.SEED, stratify_split=True)
             for ds in cat.dataset.unique()]
    return pd.concat(parts).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(config.PROJECT / "export_subset"), help="dossier de sortie")
    ap.add_argument("--n", type=int, default=0,
                    help="si > 0 : nouveau sous-échantillon de n faux par attaque (sinon : manifeste existant)")
    ap.add_argument("--dataset", nargs="*", default=None, help="limiter à certains datasets (ex. HQReenact)")
    ap.add_argument("--zip", action="store_true", help="créer aussi une archive .zip du dossier")
    args = ap.parse_args()

    out = Path(args.out)

    # ---------- 1) Quelles images exporter ? ----------
    if args.n > 0:
        man = new_subset(args.n, args.dataset)
    else:
        if not config.MANIFEST.exists():
            raise SystemExit("subset_manifest.csv introuvable : lancez d'abord 01_make_subset.py, ou utilisez --n")
        man = pd.read_csv(config.MANIFEST)
        if args.dataset:
            man = man[man.dataset.isin(args.dataset)].reset_index(drop=True)

    # Contrôle anti-fuite : un sujet ne doit apparaître que dans un seul split
    assert (man.groupby("group").split.nunique() == 1).all(), "Fuite : un sujet est dans plusieurs splits !"
    missing = [p for p in man.path if not Path(p).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} fichiers introuvables (ex. {missing[0]}). Vérifiez config.py")

    # ---------- 2) Chemin de destination de chaque image ----------
    # <split>/<real|fake>/<source>/<nom du fichier>
    # Les vrais ont un sous-dossier par source (real_dagan...), donc pas de collision de noms.
    man = man.copy()
    man["rel_path"] = [
        f"{r.split}/{'fake' if r.label == 1 else 'real'}/{r.attack}/{Path(r.path).name}"
        for r in man.itertuples()
    ]
    assert man.rel_path.is_unique, "Deux images auraient le même chemin de destination"

    # ---------- 3) Copie (reprend là où elle s'est arrêtée) ----------
    out.mkdir(parents=True, exist_ok=True)
    copied = skipped = 0
    for r in tqdm(man.itertuples(), total=len(man), desc="copie", unit="img"):
        dst = out / r.rel_path
        if dst.exists() and dst.stat().st_size == Path(r.path).stat().st_size:
            skipped += 1
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(r.path, dst)                       # copie + conserve les métadonnées
        copied += 1

    # ---------- 4) Manifeste autonome (chemins relatifs) ----------
    cols = ["rel_path", "dataset", "label", "attack", "group", "split"]
    man[cols].rename(columns={"rel_path": "path"}).to_csv(out / "manifest.csv", index=False)

    print(f"\n[OK] {copied} images copiées, {skipped} déjà présentes -> {out}")
    print("\nRépartition split x classe :")
    print(pd.crosstab([man.dataset, man.split], man.label.map({0: "vrai", 1: "faux"})).to_string())
    print("\nRépartition par source :")
    print(pd.crosstab([man.dataset, man.attack], man.split).to_string())

    # ---------- 5) Archive optionnelle ----------
    if args.zip:
        print("\nCréation de l'archive (peut prendre un moment)...")
        archive = shutil.make_archive(str(out), "zip", root_dir=out)
        print(f"[OK] {archive}  ({Path(archive).stat().st_size / 1e6:.0f} Mo)")


if __name__ == "__main__":
    main()