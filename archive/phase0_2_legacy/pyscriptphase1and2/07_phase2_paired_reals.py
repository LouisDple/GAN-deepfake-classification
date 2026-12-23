"""
07_phase2_paired_reals.py : PHASE 2d — Comparaison « vrais simples » vs « vrais appariés » (mesure du raccourci).

Objectif
--------
En phase 0 (00_audit.py), un classifieur trivial sur la seule netteté (lap_var) et le contraste
sépare déjà les vrais bruts (real_256) des faux (not_upscaled) avec une AUC > 0.98.
Pour mesurer directement la part de ce raccourci dans les scores de CLIP et DINOv2, ce script :
  1. Construit (ou charge via --paired-real-dir / config.PAIRED_REAL_ROOT) un jeu de
     « VRAIS APPARIÉS » (matched reals) : les mêmes images vraies du subset_manifest.csv, mais
     passées par un appariement bas-niveau calibré sur le train des faux (flou gaussien / netteté,
     contraste et luminance) pour neutraliser le raccourci de prétraitement.
  2. Vérifie l'appariement avec le classifieur trivial de la phase 0 (avant vs après appariement).
  3. Extrait les embeddings (CLIP / DINOv2) des vrais appariés (mis en cache dans
     cache/<model>_paired_real_feats.npy avec reprise automatique).
  4. Compare 4 régimes (LogReg, LinearSVC, RBF-SVC) en intra-dataset ET en LOAO :
       - simple  -> simple   : score initial (potentiellement gonflé par le raccourci)
       - simple  -> apparié  : effondrement si le modèle s'appuyait sur le raccourci
       - apparié -> apparié  : VRAI score sans raccourci (critère de décision de plan.txt)
       - apparié -> simple   : transfert inverse
     La différence (ΔAUC, ΔEER, ΔErr_fixe) mesure directement l'ampleur du raccourci.

/!\\ COÛT DE CALCUL (CPU) /!\\
-----------------------------
  - Étapes 1 & 2 (génération des vrais appariés + contrôle trivial) : RAPIDE (~15-30 s).
  - Étape 3 (extraction des embeddings des ~3 000 vrais appariés) : **CALCUL LOURD SUR CPU** !
    C'est la moitié du temps de la phase 1 (~5 à 15 min pour dino-s, ~15 à 35 min pour clip
    sur un portable CPU). Le cache est écrit sur disque (np.memmap) avec REPRISE automatique
    en cas d'interruption (Ctrl+C). Une fois calculé, l'étape 4 est quasi instantanée (<30 s).
  - Utilisez `--limit 64` pour mesurer la vitesse sur votre machine avant de lancer l'extraction,
    ou `--only-trivial` pour vérifier uniquement l'appariement sans extraire les embeddings.

Sorties dans results/
---------------------
  - phase2_paired_trivial_check.csv          : AUC du classifieur trivial (simples vs appariés)
  - phase2_paired_comparison_<model>.csv     : métriques des 4 régimes par couche et classifieur
  - phase2_paired_loao_<model>.csv           : LOAO simples vs appariés
  - phase2_paired_comparison_<model>_<ds>.png: figure synthétique mesurant le raccourci

Usage :
  python 07_phase2_paired_reals.py --only-trivial                    # rapide (~20s) : vérifie l'appariement
  python 07_phase2_paired_reals.py --model dino-s --limit 64         # test de vitesse CPU (sans sauvegarde)
  python 07_phase2_paired_reals.py --model dino-s                    # extraction (LOURD) + comparaison complète
  python 07_phase2_paired_reals.py --model clip                      # extraction (LOURD) + comparaison complète
  python 07_phase2_paired_reals.py --model dino-s --paired-real-dir D:\\mes_vrais_apparies
"""
import argparse
import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_score
from tqdm import tqdm

import common
import config


# ----------------------------------------------------------------------------
# Import des fonctions d'extraction depuis 02_extract_embeddings.py et 00_audit.py
# ----------------------------------------------------------------------------
def _import_script(filename):
    path = config.PROJECT / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------
# 1) Calibration & génération des « vrais appariés » (matched reals)
# ----------------------------------------------------------------------------
def _lap_var_gray(im):
    g = im.convert("L")
    if g.size != (config.IMG_SIZE, config.IMG_SIZE):
        g = g.resize((config.IMG_SIZE, config.IMG_SIZE), Image.BICUBIC)
    a = np.asarray(g, dtype=np.float64)
    lap = (-4 * a[1:-1, 1:-1] + a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:])
    return float(lap.var()), float(a.mean()), float(a.std())


def _apply_match_transform(im_rgb, blur_sigma, target_mean, target_std, src_mean, src_std):
    """Applique flou gaussien calibré + recalibrage affine luminance/contraste en RGB."""
    out = im_rgb.filter(ImageFilter.GaussianBlur(radius=blur_sigma)) if blur_sigma > 0 else im_rgb
    arr = np.asarray(out, dtype=np.float32)
    cur_mean = float(arr.mean())
    cur_std = float(arr.std()) + 1e-6
    # Recalibrage progressif vers (target_mean, target_std)
    scale = target_std / cur_std
    arr = (arr - cur_mean) * scale + target_mean
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def calibrate_blur_sigma(real_paths_sample, target_lap_var, target_mean, target_std):
    """Trouve le rayon de flou gaussien qui aligne la netteté (lap_var) médiane sur les faux (train)."""
    imgs = []
    for p in real_paths_sample:
        with Image.open(p) as im:
            imgs.append(im.convert("RGB").copy())

    sigmas = [0.4, 0.7, 1.0, 1.3, 1.6, 2.0, 2.5, 3.0]
    best_sigma, best_err = 1.3, float("inf")
    for s in sigmas:
        lvs = []
        for im in imgs:
            im2 = _apply_match_transform(im, s, target_mean, target_std, 0.0, 1.0)
            lv, _, _ = _lap_var_gray(im2)
            lvs.append(lv)
        med = float(np.median(lvs))
        err = abs(np.log(med + 1e-6) - np.log(target_lap_var + 1e-6))
        if err < best_err:
            best_err = err
            best_sigma = s
    return best_sigma


def build_or_locate_paired_reals(man, paired_real_dir=None, seed=config.SEED):
    """
    Retourne une liste de chemins (longueur = nb de lignes réelles dans man) vers les vrais appariés.
    - Si paired_real_dir (ou config.PAIRED_REAL_ROOT) est fourni : associe les fichiers existants.
    - Sinon : calibre sur train (aucune fuite de test) et génère les images dans cache/paired_reals/.
    """
    real_mask = (man["label"].values == 0)
    man_real = man.loc[real_mask].reset_index(drop=True)
    ext_dir = Path(paired_real_dir) if paired_real_dir else config.PAIRED_REAL_ROOT

    # --- Mode B : dossier externe fourni par l'utilisateur ---
    if ext_dir is not None:
        if not ext_dir.exists():
            raise SystemExit(f"Dossier de vrais appariés introuvable : {ext_dir}")
        print(f"Utilisation du dossier externe de vrais appariés : {ext_dir}")
        index_by_name = {p.name: p for p in common.list_images(ext_dir)}
        paired_paths = []
        missing = 0
        for r in man_real.itertuples():
            src_p = Path(r.path)
            # Essaye <ext_dir>/<attack>/<name> puis recherche par nom de fichier
            cand = ext_dir / r.attack / src_p.name
            if not cand.exists():
                cand = index_by_name.get(src_p.name)
            if cand is None or not cand.exists():
                missing += 1
                paired_paths.append(str(src_p))
            else:
                paired_paths.append(str(cand))
        if missing:
            print(f"[ATTENTION] {missing}/{len(man_real)} images introuvables dans {ext_dir} "
                  "(repli sur l'image originale pour celles-ci).")
        return man_real, paired_paths, "externe"

    # --- Mode A : génération automatique calibrée sur les faux de TRAIN ---
    out_root = config.PAIRED_REAL_CACHE_DIR
    out_root.mkdir(parents=True, exist_ok=True)
    meta_path = out_root / "calibration.json"

    rng = np.random.RandomState(seed)
    calib = {}
    if meta_path.exists():
        calib = json.loads(meta_path.read_text())

    # Calibration par dataset (uniquement sur split == 'train' !)
    for ds in sorted(man["dataset"].unique()):
        if ds in calib:
            continue
        sub_tr_fake = man[(man["dataset"] == ds) & (man["label"] == 1) & (man["split"] == "train")]
        sub_tr_real = man[(man["dataset"] == ds) & (man["label"] == 0) & (man["split"] == "train")]
        f_sample = sub_tr_fake.sample(min(180, len(sub_tr_fake)), random_state=rng)["path"].tolist()
        r_sample = sub_tr_real.sample(min(60, len(sub_tr_real)), random_state=rng)["path"].tolist()

        fake_stats = np.array([_lap_var_gray(Image.open(p)) for p in f_sample])
        target_lv = float(np.median(fake_stats[:, 0]))
        mean_mu, mean_sd = float(fake_stats[:, 1].mean()), float(fake_stats[:, 1].std())
        std_mu, std_sd = float(fake_stats[:, 2].mean()), float(fake_stats[:, 2].std())

        sigma = calibrate_blur_sigma(r_sample, target_lv, mean_mu, std_mu)
        calib[ds] = dict(
            blur_sigma=sigma,
            target_lap_var=round(target_lv, 2),
            mean_mu=round(mean_mu, 2),
            mean_sd=round(mean_sd, 2),
            std_mu=round(std_mu, 2),
            std_sd=round(std_sd, 2),
        )
        print(f"  Calibration {ds} (sur train uniquement) : blur_sigma={sigma} "
              f"(cible lap_var={target_lv:.1f}, mean={mean_mu:.1f}±{mean_sd:.1f}, std={std_mu:.1f}±{std_sd:.1f})")

    meta_path.write_text(json.dumps(calib, indent=2))

    # Génération déterministe (reprise automatique si déjà sur disque)
    paired_paths = []
    created = 0
    for r in tqdm(man_real.itertuples(), total=len(man_real), desc="vrais appariés", unit="img"):
        src_p = Path(r.path)
        dst_p = out_root / r.dataset / r.attack / src_p.name
        paired_paths.append(str(dst_p))
        if dst_p.exists():
            continue
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        c = calib[r.dataset]
        # Graine déterministe par image pour reproductibilité stricte
        img_seed = int(hashlib.md5(f"{seed}:{r.group}:{r.attack}".encode()).hexdigest()[:8], 16)
        irng = np.random.RandomState(img_seed)
        t_mean = float(np.clip(irng.normal(c["mean_mu"], 0.5 * c["mean_sd"]), 40.0, 215.0))
        t_std = float(np.clip(irng.normal(c["std_mu"], 0.5 * c["std_sd"]), 15.0, 90.0))
        sigma = float(max(0.2, c["blur_sigma"] * irng.uniform(0.85, 1.15)))
        with Image.open(src_p) as im:
            im_matched = _apply_match_transform(im.convert("RGB"), sigma, t_mean, t_std, 0.0, 1.0)
            im_matched.save(dst_p, format="PNG")
        created += 1

    print(f"  Vrais appariés prêts dans {out_root} ({created} créés, {len(man_real) - created} déjà en cache)")
    return man_real, paired_paths, "auto_calibre"


# ----------------------------------------------------------------------------
# 2) Vérification avec le classifieur trivial de la phase 0
# ----------------------------------------------------------------------------
def run_trivial_shortcut_check(man, paired_paths, n_sample=300, seed=config.SEED):
    """Compare l'AUC du classifieur trivial (Phase 0) : vrais simples vs vrais appariés."""
    audit_mod = _import_script("00_audit.py")
    print("\n=== Contrôle du raccourci par le classifieur trivial (Phase 0) ===")

    real_idx = np.where(man["label"].values == 0)[0]
    paired_map = {int(orig_i): p for orig_i, p in zip(real_idx, paired_paths)}

    content = ["mean", "std", "lap_var", "hf_ratio"]
    rows = []

    for ds in sorted(man["dataset"].unique()):
        d_ds = man[man["dataset"] == ds]
        rng = np.random.RandomState(seed)
        idx_real = d_ds[d_ds["label"] == 0].index.values
        idx_fake = d_ds[d_ds["label"] == 1].index.values
        k = min(n_sample, len(idx_real), len(idx_fake))
        sel_real = rng.choice(idx_real, size=k, replace=False)
        sel_fake = rng.choice(idx_fake, size=k, replace=False)

        for mode_name in ("vrais_simples", "vrais_apparies"):
            feats = []
            for idx in sel_real:
                p = man.loc[idx, "path"] if mode_name == "vrais_simples" else paired_map[int(idx)]
                row, _ = audit_mod.image_stats(p)
                row.update(label=0, group=man.loc[idx, "group"])
                feats.append(row)
            for idx in sel_fake:
                row, _ = audit_mod.image_stats(man.loc[idx, "path"])
                row.update(label=1, group=man.loc[idx, "group"])
                feats.append(row)
            F = pd.DataFrame(feats)
            y = F["label"].values
            for c in content:
                a = roc_auc_score(y, F[c].values)
                rows.append(dict(dataset=ds, regime=mode_name, test=f"mesure seule : {c}",
                                 auc=round(max(a, 1.0 - a), 3)))
            cv = GroupKFold(n_splits=5)
            rf = RandomForestClassifier(200, n_jobs=-1, random_state=seed)
            auc_rf = cross_val_score(rf, F[content].values, y, groups=F["group"].values,
                                     cv=cv, scoring="roc_auc").mean()
            rows.append(dict(dataset=ds, regime=mode_name, test="forêt : contenu seul (224 gris)",
                             auc=round(float(auc_rf), 3)))

    df = pd.DataFrame(rows)
    out_csv = config.RESULTS_DIR / "phase2_paired_trivial_check.csv"
    df.to_csv(out_csv, index=False)
    piv = df.pivot(index=["dataset", "test"], columns="regime", values="auc").reset_index()
    if "vrais_simples" in piv.columns and "vrais_apparies" in piv.columns:
        piv["delta_auc"] = (piv["vrais_simples"] - piv["vrais_apparies"]).round(3)
    print(piv.to_string(index=False))
    print(f"  [CSV] {out_csv}")
    return df


# ----------------------------------------------------------------------------
# 3) Extraction des embeddings des vrais appariés [CALCUL LOURD SUR CPU]
# ----------------------------------------------------------------------------
def extract_paired_real_embeddings(model_name, paired_paths, layers, batch_size=16, workers=2, limit=0):
    """
    Extrait et met en cache les embeddings des vrais appariés dans cache/<model>_paired_real_feats.npy.
    Réutilise exactement le modèle et le prétraitement de 02_extract_embeddings.py (reprise incluse).
    """
    import torch
    from torch.utils.data import DataLoader

    ext_mod = _import_script("02_extract_embeddings.py")
    spec = ext_mod.MODELS[model_name]

    N = len(paired_paths)
    out_path = config.CACHE_DIR / f"{model_name}_paired_real_feats.npy"
    prog_path = config.CACHE_DIR / f"{model_name}_paired_real_progress.json"
    sig_src = "\n".join(paired_paths) + f"|{layers}"
    sig = hashlib.md5(sig_src.encode()).hexdigest()

    # Vérifier si déjà en cache (évite de charger PyTorch/le modèle si déjà fini !)
    if not limit and out_path.exists() and prog_path.exists():
        prog = json.loads(prog_path.read_text())
        if prog.get("sig") == sig and prog.get("done", 0) >= N:
            print(f"  [CACHE OK] Embeddings des vrais appariés déjà calculés : {out_path}")
            return np.asarray(np.load(out_path, mmap_mode="r"), dtype=np.float32), prog.get("failed", [])

    device = ext_mod.get_device()
    torch.set_num_threads(os.cpu_count() or 4)
    print("\n" + "!" * 72)
    if device.type == "cuda":
        print(f"[GPU ACTIF : {torch.cuda.get_device_name(0)}] Extraction des embeddings des vrais appariés ({model_name})")
    else:
        print(f"[CALCUL LOURD SUR CPU] Extraction des embeddings des vrais appariés ({model_name})")
    print(f"  {N} images | couches {layers} | device : {device} | threads CPU : {torch.get_num_threads()}")
    print("  Vous pouvez interrompre (Ctrl+C) et relancer : la reprise est automatique.")
    print("!" * 72)

    model = ext_mod.load_model(spec, device=device)
    D = model.config.hidden_size
    loader_kw = dict(batch_size=batch_size, shuffle=False, num_workers=workers)

    # Mode test de vitesse (--limit)
    if limit:
        sub_paths = paired_paths[:limit]
        dl = DataLoader(ext_mod.ImageDataset(sub_paths, spec["mean"], spec["std"]), **loader_kw)
        t0 = time.time()
        for x, _, _ in dl:
            ext_mod.extract_batch(model, x, layers)
        dt = time.time() - t0
        per_img = dt / len(sub_paths)
        print(f"\n  {per_img:.3f} s/image -> estimation extraction complète : {per_img * N / 60:.1f} min pour {N} vrais appariés.")
        return None, []

    start, failed = 0, []
    if out_path.exists() and prog_path.exists():
        prog = json.loads(prog_path.read_text())
        if prog.get("sig") == sig:
            start, failed = int(prog["done"]), prog.get("failed", [])
            print(f"  Reprise à l'image {start}/{N}")
        else:
            print("  Liste des vrais appariés ou couches modifiées : on repart de zéro.")

    if start == 0:
        feats = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16,
                                          shape=(N, len(layers), 2, D))
    else:
        feats = np.load(out_path, mmap_mode="r+")

    ds = ext_mod.ImageDataset(paired_paths[start:], spec["mean"], spec["std"])
    dl = DataLoader(ds, **loader_kw)
    pos = start
    for bi, (x, idx, ok) in enumerate(tqdm(dl, desc=f"{model_name} (appariés)", unit="lot")):
        f = ext_mod.extract_batch(model, x, layers)
        feats[pos:pos + len(x)] = f.astype(np.float16)
        failed += [int(start + i) for i, o in zip(idx.tolist(), ok.tolist()) if not o]
        pos += len(x)
        if (bi + 1) % 10 == 0 or pos >= N:
            feats.flush()
            prog_path.write_text(json.dumps(dict(sig=sig, done=pos, failed=failed)))
    feats.flush()
    prog_path.write_text(json.dumps(dict(sig=sig, done=N, failed=failed)))
    print(f"  [OK] Terminé : {out_path} shape={feats.shape} échecs={len(failed)}")
    return np.asarray(feats, dtype=np.float32), failed


# ----------------------------------------------------------------------------
# 4) Comparaison « vrais simples » vs « vrais appariés » (4 régimes + LOAO)
# ----------------------------------------------------------------------------
def build_paired_full_matrix(man, X_simple, X_paired_real):
    """Construit la matrice X_paired en remplaçant uniquement les lignes label==0 par leurs versions appariées."""
    X_paired = X_simple.copy()
    real_idx = np.where(man["label"].values == 0)[0]
    assert len(real_idx) == len(X_paired_real), (
        f"Nombre de vrais incohérent : manifeste={len(real_idx)} vs cache apparié={len(X_paired_real)}"
    )
    X_paired[real_idx] = X_paired_real
    return X_paired


def plot_paired_comparison(df_comp, model_name, ds_name, target_layer, target_pool):
    """Trace EER (%) et AUC pour les 4 régimes (simple->simple, simple->apparié, apparié->apparié, apparié->simple)."""
    sub = df_comp[(df_comp["dataset"] == ds_name) &
                  (df_comp["couche"] == target_layer) &
                  (df_comp["pooling"] == target_pool)]
    if sub.empty:
        return

    regimes = ["simple->simple", "simple->apparie", "apparie->apparie", "apparie->simple"]
    clfs = list(sub["classifieur"].unique())
    x = np.arange(len(regimes))
    width = 0.75 / max(len(clfs), 1)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for ci, clf_name in enumerate(clfs):
        g = sub[sub["classifieur"] == clf_name].set_index("regime").reindex(regimes)
        off = (ci - (len(clfs) - 1) / 2.0) * width
        axes[0].bar(x + off, g["AUC"], width, label=clf_name)
        axes[1].bar(x + off, g["EER_%"], width, label=clf_name)

    axes[0].set(title=f"{model_name} (L{target_layer} {target_pool}) : AUC — Simples vs Appariés",
                ylabel="AUC", ylim=(0.45, 1.03))
    axes[1].set(title=f"{model_name} (L{target_layer} {target_pool}) : EER (%) — Mesure du raccourci",
                ylabel="EER (%)")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(regimes, rotation=15, ha="right")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8.5)

    fig.tight_layout()
    out_png = config.RESULTS_DIR / f"phase2_paired_comparison_{model_name}_{ds_name}.png"
    fig.savefig(out_png, dpi=140)
    plt.close(fig)
    print(f"  [FIG] {out_png}")


def evaluate_shortcut_comparison(man, X_simple, X_paired, model_name, layers, target_layer,
                                 target_pool, classifiers, c_grid):
    print(f"\n=== Comparaison vrais simples vs vrais appariés ({model_name}) ===")
    rows = []
    loao_rows = []

    datasets = sorted(man["dataset"].unique())
    li_target = layers.index(target_layer)
    pi_target = common.POOLING_NAMES.index(target_pool)

    for ds in datasets:
        m_ds = (man["dataset"] == ds).values
        y = man["label"].values[m_ds]
        sp = man["split"].values[m_ds]
        att = man["attack"].values[m_ds]

        # 1) Comparaison couche par couche (logreg sur toutes les couches + tous les classifieurs sur target_layer)
        for li, layer in enumerate(layers):
            for pi, pool in enumerate(common.POOLING_NAMES):
                clfs_here = classifiers if (layer == target_layer and pool == target_pool) else ["logreg"]
                Xs = X_simple[m_ds, li, pi, :]
                Xp = X_paired[m_ds, li, pi, :]

                for clf_name in clfs_here:
                    grid = c_grid if clf_name != "svc_rbf" else [1.0]
                    clf_s, Cs, thr_s, _ = common.fit_select_C(
                        clf_name, Xs[sp == "train"], y[sp == "train"], Xs[sp == "val"], y[sp == "val"],
                        c_grid=grid, seed=config.SEED,
                    )
                    clf_p, Cp, thr_p, _ = common.fit_select_C(
                        clf_name, Xp[sp == "train"], y[sp == "train"], Xp[sp == "val"], y[sp == "val"],
                        c_grid=grid, seed=config.SEED,
                    )

                    eval_pairs = [
                        ("simple->simple",  clf_s, Cs, thr_s, Xs[sp == "test"]),
                        ("simple->apparie", clf_s, Cs, thr_s, Xp[sp == "test"]),
                        ("apparie->apparie", clf_p, Cp, thr_p, Xp[sp == "test"]),
                        ("apparie->simple", clf_p, Cp, thr_p, Xs[sp == "test"]),
                    ]
                    for reg_name, clf_obj, best_C, thr_val, X_te in eval_pairs:
                        sc = clf_obj.decision_function(X_te)
                        met = common.compute_metrics(y[sp == "test"], sc, fixed_threshold=thr_val)
                        rows.append({
                            "model": model_name,
                            "dataset": ds,
                            "couche": layer,
                            "pooling": pool,
                            "classifieur": clf_name,
                            "best_C": best_C,
                            "regime": reg_name,
                            "AUC": round(met["AUC"], 4),
                            "EER_%": round(met["EER_%"], 3),
                            "Err_thr_val_%": round(met["Err_thr_val_%"], 3),
                            "FPR_thr_val_%": round(met["FPR_thr_val_%"], 3),
                            "FNR_thr_val_%": round(met["FNR_thr_val_%"], 3),
                            "Err_thr0_%": round(met["Err_thr0_%"], 3),
                        })

        # 2) LOAO : simples vs appariés sur la couche cible
        attacks = sorted(man.loc[m_ds & (man["label"].values == 1), "attack"].unique())
        if len(attacks) >= 2:
            Xs_t = X_simple[m_ds, li_target, pi_target, :]
            Xp_t = X_paired[m_ds, li_target, pi_target, :]
            m_te_real = (sp == "test") & (y == 0)

            for clf_name in classifiers:
                grid = c_grid if clf_name != "svc_rbf" else [1.0]
                for a in attacks:
                    m_tr = (sp == "train") & (att != a)
                    m_va = (sp == "val") & (att != a)
                    m_ev = m_te_real | ((sp == "test") & (att == a))

                    for reg_name, X_mat in (("vrais_simples", Xs_t), ("vrais_apparies", Xp_t)):
                        clf_lo, best_C, thr_lo, _ = common.fit_select_C(
                            clf_name, X_mat[m_tr], y[m_tr], X_mat[m_va], y[m_va],
                            c_grid=grid, seed=config.SEED,
                        )
                        sc = clf_lo.decision_function(X_mat[m_ev])
                        met = common.compute_metrics(y[m_ev], sc, fixed_threshold=thr_lo)
                        loao_rows.append({
                            "model": model_name,
                            "dataset": ds,
                            "couche": target_layer,
                            "pooling": target_pool,
                            "classifieur": clf_name,
                            "regime": reg_name,
                            "attaque_exclue": a,
                            "AUC": round(met["AUC"], 4),
                            "EER_%": round(met["EER_%"], 3),
                            "Err_thr_val_%": round(met["Err_thr_val_%"], 3),
                            "Err_thr0_%": round(met["Err_thr0_%"], 3),
                        })

    df_comp = pd.DataFrame(rows)
    df_loao = pd.DataFrame(loao_rows)

    out_comp = config.RESULTS_DIR / f"phase2_paired_comparison_{model_name}.csv"
    out_loao = config.RESULTS_DIR / f"phase2_paired_loao_{model_name}.csv"
    df_comp.to_csv(out_comp, index=False)
    df_loao.to_csv(out_loao, index=False)
    print(f"  [CSV] {out_comp}")
    print(f"  [CSV] {out_loao}")

    # Affichage synthétique de la mesure du raccourci sur la couche cible
    sub = df_comp[(df_comp["couche"] == target_layer) & (df_comp["pooling"] == target_pool)]
    print(f"\nSynthèse raccourci ({model_name}, L{target_layer} {target_pool}) :")
    print(sub[["dataset", "classifieur", "regime", "AUC", "EER_%", "Err_thr_val_%"]].to_string(index=False))

    # Calcul explicite du Δ raccourci
    print("\nMesure directe du raccourci (écart entre vrais simples et vrais appariés) :")
    for (ds, clf_name), g in sub.groupby(["dataset", "classifieur"]):
        g_i = g.set_index("regime")
        if {"simple->simple", "simple->apparie", "apparie->apparie"}.issubset(g_i.index):
            d_auc_true = g_i.loc["simple->simple", "AUC"] - g_i.loc["apparie->apparie", "AUC"]
            d_eer_true = g_i.loc["apparie->apparie", "EER_%"] - g_i.loc["simple->simple", "EER_%"]
            d_auc_drop = g_i.loc["simple->simple", "AUC"] - g_i.loc["simple->apparie", "AUC"]
            print(f"  {ds} | {clf_name:10s} : ΔAUC(simple->apparié) = -{d_auc_drop:.4f} | "
                  f"ΔAUC(vrai score) = -{d_auc_true:.4f} | ΔEER(vrai score) = +{d_eer_true:.2f} pts")

    for ds in datasets:
        plot_paired_comparison(df_comp, model_name, ds, target_layer, target_pool)


def main():
    ap = argparse.ArgumentParser(description="Phase 2d : comparaison vrais simples vs vrais appariés (raccourci).")
    ap.add_argument("--model", default="dino-s",
                    help="Modèle à évaluer (ex. dino-s [plus rapide] ou clip)")
    ap.add_argument("--layers", default=",".join(map(str, config.DEFAULT_LAYERS)))
    ap.add_argument("--layer", type=int, default=12, help="Couche principale pour les figures et LOAO")
    ap.add_argument("--pooling", choices=common.POOLING_NAMES, default="CLS")
    ap.add_argument("--classifiers", default="logreg,svc_linear,svc_rbf")
    ap.add_argument("--c-grid", default=",".join(map(str, config.PHASE2_C_GRID)))
    ap.add_argument("--paired-real-dir", default=None,
                    help="Dossier externe de vrais appariés (sinon : génération auto calibrée sur train)")
    ap.add_argument("--only-trivial", action="store_true",
                    help="Rapide : génère/calibre les vrais appariés et vérifie le classifieur trivial sans extraire d'embeddings")
    ap.add_argument("--limit", type=int, default=0,
                    help="Test de vitesse d'extraction sur N vrais appariés, sans sauvegarde")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    layers = common.parse_layers(args.layers)
    classifiers = [c.strip() for c in args.classifiers.split(",") if c.strip()]
    c_grid = [float(x.strip()) for x in args.c_grid.split(",") if x.strip()]

    man, X_simple, layers, _ = common.load_cached_embeddings(args.model, layers=layers)
    _, paired_paths, _ = build_or_locate_paired_reals(man, paired_real_dir=args.paired_real_dir, seed=config.SEED)

    # Contrôle Phase 0 avant/après appariement
    run_trivial_shortcut_check(man, paired_paths, seed=config.SEED)
    if args.only_trivial:
        print("\n[--only-trivial] Arrêt avant l'extraction d'embeddings.")
        return

    # Extraction des embeddings des vrais appariés (lourd sur CPU la 1re fois, puis mis en cache)
    X_paired_real, _ = extract_paired_real_embeddings(
        args.model, paired_paths, layers,
        batch_size=args.batch_size, workers=args.workers, limit=args.limit,
    )
    if args.limit or X_paired_real is None:
        return

    X_paired = build_paired_full_matrix(man, X_simple, X_paired_real)
    evaluate_shortcut_comparison(
        man, X_simple, X_paired, args.model, layers, args.layer, args.pooling, classifiers, c_grid,
    )


if __name__ == "__main__":
    main()
