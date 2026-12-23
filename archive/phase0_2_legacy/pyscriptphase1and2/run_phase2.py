"""
run_phase2.py : Orchestrateur de toute la PHASE 2 (baselines et diagnostic, sans réseau à entraîner).

Enchaîne dans l'ordre logique :
  1. 04_phase2_baselines.py    : LogReg, LinearSVC, RBF-SVC + probing couche par couche (RAPIDE, ~1 min)
  2. 05_phase2_attacks_loao.py : résultats par attaque + Leave-One-Attack-Out (RAPIDE, ~1 min)
  3. 06_phase2_umap.py         : UMAP (ou t-SNE) par label, par attaque et par dataset (RAPIDE, ~30 s)
  4. 07_phase2_paired_reals.py : comparaison vrais simples vs vrais appariés (raccourci)
     - Par défaut : exécute uniquement le contrôle trivial (--only-trivial, RAPIDE ~20 s).
     - Avec --include-paired : lance aussi l'extraction des embeddings des vrais appariés
       (**CALCUL LOURD SUR CPU** la 1re fois : ~5-35 min selon le modèle, mis en cache ensuite).

Usage :
  python run_phase2.py                              # étapes 1-3 + contrôle trivial de l'étape 4 (rapide)
  python run_phase2.py --models clip dino-s
  python run_phase2.py --include-paired             # inclut l'extraction LOURDE des vrais appariés
"""
import argparse
import subprocess
import sys
import time

import common
import config


def run_step(title, cmd):
    print(f"\n{'#' * 76}")
    print(f"# {title}")
    print(f"# Commande : {' '.join(cmd)}")
    print(f"{'#' * 76}")
    t0 = time.time()
    subprocess.run(cmd, check=True)
    print(f"-> Terminé en {time.time() - t0:.1f} s")


def main():
    ap = argparse.ArgumentParser(description="Exécute le pipeline complet de la Phase 2.")
    ap.add_argument("--models", nargs="+", default=None,
                    help="Modèles à évaluer (défaut : tous les modèles présents dans cache/)")
    ap.add_argument("--include-paired", action="store_true",
                    help="[CALCUL LOURD SUR CPU] Lance aussi l'extraction d'embeddings des vrais appariés")
    ap.add_argument("--paired-real-dir", default=None,
                    help="Dossier externe optionnel de vrais appariés")
    args = ap.parse_args()

    models = args.models or common.available_cached_models()
    if not models:
        raise SystemExit("Aucun cache d'embeddings trouvé dans cache/. Lancez d'abord la phase 1.")

    py = sys.executable
    root = config.PROJECT

    run_step(
        "ÉTAPE 2a — Baselines (LogReg / SVC) & probing couche par couche",
        [py, str(root / "04_phase2_baselines.py"), "--models", *models],
    )
    run_step(
        "ÉTAPE 2b — Résultats par attaque & Leave-One-Attack-Out (LOAO)",
        [py, str(root / "05_phase2_attacks_loao.py"), "--models", *models],
    )
    run_step(
        "ÉTAPE 2c — Projection UMAP (par label, par attaque, par dataset)",
        [py, str(root / "06_phase2_umap.py"), "--models", *models],
    )

    if args.include_paired:
        for m in models:
            cmd = [py, str(root / "07_phase2_paired_reals.py"), "--model", m]
            if args.paired_real_dir:
                cmd += ["--paired-real-dir", args.paired_real_dir]
            run_step(
                f"ÉTAPE 2d [CALCUL LOURD] — Vrais simples vs vrais appariés ({m})",
                cmd,
            )
    else:
        cmd = [py, str(root / "07_phase2_paired_reals.py"), "--model", models[0], "--only-trivial"]
        if args.paired_real_dir:
            cmd += ["--paired-real-dir", args.paired_real_dir]
        run_step(
            "ÉTAPE 2d (rapide) — Calibration vrais appariés & contrôle trivial Phase 0",
            cmd,
        )
        print("\n[INFO] Pour mesurer le raccourci sur les embeddings (CALCUL LOURD la 1re fois, puis mis en cache) :")
        for m in models:
            print(f"       python 07_phase2_paired_reals.py --model {m}")


if __name__ == "__main__":
    main()
