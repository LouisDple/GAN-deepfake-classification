"""
08_phase2_heatmaps.py : PHASE 2e — Attention maps & heatmaps diagnostiques (CLIP, DINOv2-small, Classifieur trivial).

Objectif
--------
Comprendre VISUELLEMENT et QUANTITATIVEMENT où regardent les modèles et s'ils exploitent un
raccourci (fond, bords, netteté globale) plutôt que de véritables artefacts de reenactment facial :
  1. Classifieur trivial (Phase 0) :
       - Carte de netteté locale (énergie du Laplacien |ΔI|², échelle fixe partagée réel/faux)
       - Carte de sensibilité par occlusion du RandomForest trivial (quelles zones font varier P(faux))
  2. CLIP ViT-B/16 et DINOv2-small sur 3 profondeurs : DÉBUT (L4), MILIEU (L8), FIN (L12) :
       - Attention Map [CLS] : poids d'attention moyens des têtes de [CLS] vers les patchs spatiaux
       - Patch-CAM discriminative (Linear Probe spatial) : contribution signée de chaque patch au
         score réel/faux du classifieur linéaire entraîné sur `train` (Rouge = pousse vers FAUX,
         Bleu = pousse vers VRAI). Si toute l'image (y compris le fond) est uniformément rouge/bleue,
         c'est une preuve visuelle directe de raccourci global !

Sélection volontairement restreinte (images les plus pertinentes uniquement)
----------------------------------------------------------------------------
Pour éviter de parcourir 500 images, le script génère dans `results/heatmaps/` uniquement ~10 figures :
  - 00_synthese_globale_vrai_vs_faux.png        : moyenne spatiale sur 24 images aléatoires de test
                                                  (12 vrais + 12 faux) -> révèle les biais fond vs visage
  - 00_comparaison_vrai_simple_vs_apparie.png   : même visage réel brut vs apparié (si cache/paired_reals existe)
                                                  -> preuve directe du raccourci de netteté/contraste
  - 01..02_real_*.png                           : 2 vrais pertinents du test (1 typique + 1 parmi les plus doux)
  - 03..08_fake_<attaque>.png                   : 1 faux pertinent par attaque (cas frontière / difficile sur
                                                  HyperReenact & LIA, aléatoire stratifié sur les autres)
  - index_heatmaps.csv                          : tableau récapitulatif des scores & ratios bord/centre

Coût de calcul (CPU / GPU)
--------------------------
  - RAPIDE (~25 à 60 s sur CPU, < 10 s sur GPU) : seulement ~26 images passent dans CLIP et DINOv2-small.

Usage :
  python 08_phase2_heatmaps.py
  python 08_phase2_heatmaps.py --layers-vis 4,8,12 --n-avg 24 --seed 42
"""
import argparse
import importlib.util
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from sklearn.ensemble import RandomForestClassifier
from torchvision import transforms

import common
import config


# ----------------------------------------------------------------------------
# Utilitaires d'import & de résolution robuste des chemins d'images
# ----------------------------------------------------------------------------
def _import_script(filename):
    path = config.PROJECT / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def resolve_image_path(row):
    """Trouve l'image même si data/real_256/real_256 a été aplati ou si on utilise export_subset/."""
    p = Path(row["path"])
    if p.exists():
        return p
    # Cas 1 : data/real_256/real_256 -> data/real_256
    alt_str = str(p).replace("real_256\\real_256\\", "real_256\\").replace("real_256/real_256/", "real_256/")
    alt = Path(alt_str)
    if alt.exists():
        return alt
    # Cas 2 : export_subset/<split>/<real|fake>/<attack>/<name>
    kind = "fake" if int(row["label"]) == 1 else "real"
    exp = config.PROJECT / "export_subset" / row["split"] / kind / row["attack"] / p.name
    if exp.exists():
        return exp
    raise FileNotFoundError(f"Image introuvable : {p} (ni dans real_256 aplati, ni dans export_subset)")


def load_rgb_224(path):
    """Charge l'image RGB exactement redimensionnée en 224x224 comme l'entrée des modèles ViT."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        if im.size != (config.IMG_SIZE, config.IMG_SIZE):
            im = im.resize((config.IMG_SIZE, config.IMG_SIZE), Image.BICUBIC)
        return im


def upsample_map(grid_2d, size=config.IMG_SIZE):
    """Redimensionne une carte 2D (ex. 14x14 ou 16x16) en 224x224 avec interpolation bicubique."""
    g = np.asarray(grid_2d, dtype=np.float32)
    pil = Image.fromarray(g, mode="F").resize((size, size), Image.BICUBIC)
    return np.asarray(pil, dtype=np.float32)


def border_energy_ratio(heat_2d, center_frac=0.58):
    """
    Mesure la part (%) de l'énergie d'activation située en PÉRIPHÉRIE (fond / bords / cheveux)
    par opposition à la boîte centrale (visage aligné FFHQ).
    Une valeur élevée (ex. > 50-60 %) indique que le modèle s'appuie beaucoup sur le fond/les bords.
    """
    a = np.abs(np.asarray(heat_2d, dtype=np.float64))
    total = a.sum()
    if total <= 1e-12:
        return 0.0
    H, W = a.shape
    m_h = int(round(H * (1.0 - center_frac) / 2.0))
    m_w = int(round(W * (1.0 - center_frac) / 2.0))
    center = a[m_h:H - m_h, m_w:W - m_w].sum()
    return 100.0 * float(1.0 - center / total)


# ----------------------------------------------------------------------------
# 1) Classifieur trivial (Phase 0) : carte locale de netteté + occlusion RF
# ----------------------------------------------------------------------------
def _trivial_features_from_gray(a):
    """Calcule [mean, std, lap_var, hf_ratio] sur un tableau 224x224 gris float64."""
    S = a.shape[0]
    lap = (-4 * a[1:-1, 1:-1] + a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:])
    a0 = a - a.mean()
    P = np.abs(np.fft.fftshift(np.fft.fft2(a0))) ** 2
    yy, xx = np.indices((S, S))
    R = np.hypot(yy - S // 2, xx - S // 2)
    hf = P[R >= (S // 4)].sum() / (P.sum() + 1e-12)
    return np.array([a.mean(), a.std(), lap.var(), float(hf)], dtype=np.float64)


def fit_trivial_rf(man, seed=config.SEED, max_per_class=400):
    """Entraîne le RandomForest trivial (Phase 0) sur le split train (ou audit_features.csv si dispo)."""
    audit_csv = config.RESULTS_DIR / "audit_features.csv"
    cols = ["mean", "std", "lap_var", "hf_ratio"]
    if audit_csv.exists():
        first_line = audit_csv.read_text(encoding="utf-8", errors="ignore").splitlines()[0]
        sep = ";" if ";" in first_line else ","
        F = pd.read_csv(audit_csv, sep=sep)
        if set(cols + ["label"]).issubset(F.columns) and F["label"].nunique() == 2:
            rf = RandomForestClassifier(200, n_jobs=-1, random_state=seed)
            rf.fit(F[cols].values, F["label"].values)
            return rf

    # Sinon : calcul rapide sur un sous-échantillon équilibré de train
    rng = np.random.RandomState(seed)
    tr = man[man["split"] == "train"]
    idx_r = rng.choice(tr[tr["label"] == 0].index.values, size=min(max_per_class, (tr["label"] == 0).sum()), replace=False)
    idx_f = rng.choice(tr[tr["label"] == 1].index.values, size=min(max_per_class, (tr["label"] == 1).sum()), replace=False)
    X_list, y_list = [], []
    for idx in np.concatenate([idx_r, idx_f]):
        im = load_rgb_224(resolve_image_path(man.loc[idx]))
        g = np.asarray(im.convert("L"), dtype=np.float64)
        X_list.append(_trivial_features_from_gray(g))
        y_list.append(int(man.loc[idx, "label"]))
    rf = RandomForestClassifier(200, n_jobs=-1, random_state=seed)
    rf.fit(np.vstack(X_list), np.asarray(y_list))
    return rf


def compute_trivial_maps(im_rgb_224, rf_trivial, grid_occ=7):
    """
    Calcule pour une image 224x224 :
      - lap_map_log : log10(énergie locale du Laplacien lissée) -> échelle fixe comparable réel/faux
      - occ_map     : sensibilité par occlusion (7x7 blocs) du RandomForest trivial :
                      variation |ΔP(faux)| quand on floute/lisse un bloc 32x32
      - stats       : dict(lap_var, hf_ratio, p_fake_trivial)
    """
    g_pil = im_rgb_224.convert("L")
    a = np.asarray(g_pil, dtype=np.float64)
    feats = _trivial_features_from_gray(a)
    p_base = float(rf_trivial.predict_proba(feats[None, :])[0, 1])

    # 1) Carte locale d'énergie du Laplacien (lissée en float32 par double moyenne glissante)
    lap = np.zeros_like(a)
    lap[1:-1, 1:-1] = (-4 * a[1:-1, 1:-1] + a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:])
    lap_t = torch.from_numpy((lap ** 2).astype(np.float32))[None, None]
    lap_smooth = torch.nn.functional.avg_pool2d(lap_t, kernel_size=11, stride=1, padding=5)
    lap_smooth = torch.nn.functional.avg_pool2d(lap_smooth, kernel_size=11, stride=1, padding=5)
    lap_map_log = np.log10(lap_smooth[0, 0].numpy() + 1.0)

    # 2) Carte d'occlusion du RF trivial : remplacer chaque bloc (32x32) par sa version floutée
    #    mesure directement quelles zones contribuent à la décision 'vrai' (netteté) ou 'faux'
    S = a.shape[0]
    step = S // grid_occ
    blurred_full = np.asarray(g_pil.filter(ImageFilter.GaussianBlur(radius=2.5)), dtype=np.float64)
    occ_grid = np.zeros((grid_occ, grid_occ), dtype=np.float32)
    batch_feats = []
    coords = []
    for gy in range(grid_occ):
        for gx in range(grid_occ):
            y0, y1 = gy * step, (gy + 1) * step if gy < grid_occ - 1 else S
            x0, x1 = gx * step, (gx + 1) * step if gx < grid_occ - 1 else S
            a_mod = a.copy()
            a_mod[y0:y1, x0:x1] = blurred_full[y0:y1, x0:x1]
            batch_feats.append(_trivial_features_from_gray(a_mod))
            coords.append((gy, gx))
    probs_mod = rf_trivial.predict_proba(np.vstack(batch_feats))[:, 1]
    for (gy, gx), pm in zip(coords, probs_mod):
        occ_grid[gy, gx] = abs(float(pm) - p_base)
    occ_map = upsample_map(occ_grid, S)

    stats = dict(
        mean=float(feats[0]),
        std=float(feats[1]),
        lap_var=float(feats[2]),
        hf_ratio=float(feats[3]),
        p_fake_trivial=p_base,
    )
    return lap_map_log, occ_map, stats


# ----------------------------------------------------------------------------
# 2) CLIP & DINOv2-small : Attention [CLS] + Patch-CAM discriminative (Linear Probe)
# ----------------------------------------------------------------------------
def load_vit_eager(model_name, ext_mod, device):
    """Charge CLIP ou DINOv2 en mode attn_implementation='eager' pour récupérer les attentions."""
    from transformers import AutoModel, CLIPVisionModel
    spec = ext_mod.MODELS[model_name]
    kwargs = dict(attn_implementation="eager")
    try:
        if spec["kind"] == "clip":
            model = CLIPVisionModel.from_pretrained(spec["hf"], local_files_only=True, **kwargs)
        else:
            model = AutoModel.from_pretrained(spec["hf"], local_files_only=True, **kwargs)
    except Exception:  # noqa: BLE001
        if spec["kind"] == "clip":
            model = CLIPVisionModel.from_pretrained(spec["hf"], **kwargs)
        else:
            model = AutoModel.from_pretrained(spec["hf"], **kwargs)
    return model.to(device).eval(), spec


def fit_patch_probes(model_name, cache_layers, vis_layers):
    """
    Entraîne un classifieur linéaire (StandardScaler + LogisticRegression) sur `patch_moy` de `train`
    pour chaque couche de vis_layers. Permet de projeter chaque patch spatial en contribution signée
    (Patch-CAM) dont la moyenne spatiale + biais = score exact du classifieur !
    """
    man, X_all, all_layers, _ = common.load_cached_embeddings(model_name, layers=cache_layers, verbose=False)
    sp = man["split"].values
    y = man["label"].values
    m_tr = (sp == "train")

    probes = {}
    for l in vis_layers:
        if l not in all_layers:
            raise ValueError(f"Couche {l} absente du cache {all_layers} pour {model_name}")
        li = all_layers.index(l)
        X_tr = X_all[m_tr, li, 1, :]   # pooling index 1 = patch_moy
        pipe = common.make_classifier("logreg", C=0.1, seed=config.SEED)
        pipe.fit(X_tr, y[m_tr])
        probes[l] = pipe
    return probes


@torch.no_grad()
def compute_vit_maps_for_images(model_name, pil_images, vis_layers, probes, ext_mod, device):
    """
    Pour une liste d'images PIL 224x224, retourne une liste de dicts par image :
      res[layer] = dict(attn_224, cam_224, logit, p_fake, attn_border_%, cam_border_%)
    """
    model, spec = load_vit_eager(model_name, ext_mod, device)
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(spec["mean"], spec["std"]),
    ])

    results = []
    for im in pil_images:
        x = tf(im).unsqueeze(0).to(device)
        out = model(pixel_values=x, output_attentions=True, output_hidden_states=True)
        img_res = {}
        for l in vis_layers:
            # --- 1) Attention [CLS] -> patchs à la couche l (attentions est indexé à partir de 0) ---
            attn_l = out.attentions[l - 1][0]              # (H, 1+P, 1+P)
            cls_to_patches = attn_l[:, 0, 1:].mean(dim=0).float().cpu().numpy()
            n_p = len(cls_to_patches)
            g = int(round(np.sqrt(n_p)))
            # Si le modèle a des register tokens avant les patchs, garde les g*g derniers tokens
            cls_grid = cls_to_patches[-g * g:].reshape(g, g)
            attn_224 = upsample_map(cls_grid, config.IMG_SIZE)

            # --- 2) Patch-CAM discriminative : contribution signée de chaque patch au classifieur ---
            hs_l = out.hidden_states[l][0, 1:, :].float().cpu().numpy()   # (P, D)
            hs_l = hs_l[-g * g:, :]
            pipe = probes[l]
            scaler = pipe.named_steps["standardscaler"]
            clf = pipe.named_steps["logisticregression"]
            hs_std = scaler.transform(hs_l)
            w = clf.coef_[0]
            b = float(clf.intercept_[0])
            patch_contrib = (hs_std @ w).reshape(g, g)     # > 0 : pousse vers FAUX ; < 0 : vers VRAI
            logit = float(patch_contrib.mean() + b)
            p_fake = float(1.0 / (1.0 + np.exp(-np.clip(logit, -30, 30))))
            cam_224 = upsample_map(patch_contrib, config.IMG_SIZE)

            img_res[l] = dict(
                attn_224=attn_224,
                cam_224=cam_224,
                logit=logit,
                p_fake=p_fake,
                attn_border_pct=border_energy_ratio(attn_224),
                cam_border_pct=border_energy_ratio(cam_224),
            )
        results.append(img_res)

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return results


# ----------------------------------------------------------------------------
# 3) Sélection pertinente et restreinte des exemples du split `test`
# ----------------------------------------------------------------------------
def select_curated_examples(man, X_clip, cache_layers, seed=config.SEED):
    """
    Sélectionne uniquement 8 exemples à forte valeur diagnostique dans le split `test` :
      - 2 vrais : 1 vrai aléatoire + 1 vrai parmi les moins nets (test de confusion)
      - 6 faux (1 par attaque) : sur HyperReenact et LIA (attaques atypiques), l'exemple le plus
        proche de la frontière de décision en couche 12 ; sur les 4 autres, 1 exemple aléatoire.
    """
    rng = np.random.RandomState(seed)
    te_mask = (man["split"] == "test").values
    li12 = cache_layers.index(12)

    # Score rapide CLIP L12 CLS pour repérer les cas frontières sur HyperReenact et LIA
    pipe12 = common.make_classifier("logreg", C=0.1, seed=seed)
    m_tr = (man["split"] == "train").values
    pipe12.fit(X_clip[m_tr, li12, 0, :], man["label"].values[m_tr])
    scores_all = pipe12.decision_function(X_clip[:, li12, 0, :])

    selected = []

    # 2 vrais : 1 aléatoire + 1 parmi les moins nets sur un échantillon aléatoire de 25 vrais test
    real_te = np.where(te_mask & (man["label"].values == 0))[0]
    pool_r = rng.choice(real_te, size=min(25, len(real_te)), replace=False)
    lvs = []
    for idx in pool_r:
        im = load_rgb_224(resolve_image_path(man.loc[idx]))
        g = np.asarray(im.convert("L"), dtype=np.float64)
        lvs.append(_trivial_features_from_gray(g)[2])
    order_lv = np.argsort(lvs)
    idx_real_typ = int(pool_r[order_lv[len(order_lv) // 2]])
    idx_real_soft = int(pool_r[order_lv[0]])
    selected.append(("01_real_typique", "Vrai typique (netteté médiane)", idx_real_typ))
    selected.append(("02_real_doux", "Vrai doux (netteté basse, cas difficile)", idx_real_soft))

    # 1 faux par attaque (HyperReenact & LIA en premier = attaques les plus instructives)
    attacks = sorted(man.loc[te_mask & (man["label"].values == 1), "attack"].unique())
    ordered_attacks = [a for a in ("HyperReenact", "LIA") if a in attacks] + [
        a for a in attacks if a not in ("HyperReenact", "LIA")
    ]
    for rank, att in enumerate(ordered_attacks, start=3):
        att_te = np.where(te_mask & (man["attack"].values == att))[0]
        if len(att_te) == 0:
            continue
        if att in ("HyperReenact", "LIA"):
            # Exemple le plus proche de la frontière (score le plus bas parmi les faux = le plus difficile)
            idx_pick = int(att_te[np.argmin(scores_all[att_te])])
            note = f"Faux {att} (cas frontière / le plus difficile)"
        else:
            idx_pick = int(rng.choice(att_te))
            note = f"Faux {att} (aléatoire test)"
        selected.append((f"{rank:02d}_fake_{att}", note, idx_pick))

    return selected


# ----------------------------------------------------------------------------
# 4) Tracés propres et lisibles (individuels, synthèse globale, simple vs apparié)
# ----------------------------------------------------------------------------
def _norm01(a):
    lo, hi = float(np.percentile(a, 2)), float(np.percentile(a, 98))
    if hi - lo < 1e-8:
        return np.zeros_like(a)
    return np.clip((a - lo) / (hi - lo), 0.0, 1.0)


def plot_individual_panel(tag, note, row, im_rgb, triv_lap, triv_occ, triv_stats,
                          clip_res, dino_res, vis_layers, out_png):
    """
    Planche 5 lignes x 3 colonnes :
      L1 : Image originale | Trivial : netteté locale (échelle fixe) | Trivial : occlusion RF
      L2 : CLIP Attention [CLS]        (Début L4 | Milieu L8 | Fin L12)
      L3 : CLIP Patch-CAM (Rouge=Faux) (Début L4 | Milieu L8 | Fin L12)
      L4 : DINOv2 Attention [CLS]      (Début L4 | Milieu L8 | Fin L12)
      L5 : DINOv2 Patch-CAM (Rouge=Faux)(Début L4 | Milieu L8 | Fin L12)
    """
    fig, axes = plt.subplots(5, 3, figsize=(12.2, 17.5))
    img_np = np.asarray(im_rgb)
    depth_names = {vis_layers[0]: "Début", vis_layers[1]: "Milieu", vis_layers[2]: "Fin"}

    # --- Ligne 0 : Image & Classifieur trivial ---
    axes[0, 0].imshow(img_np)
    axes[0, 0].set_title(
        f"Image originale ({row['attack']})\n"
        f"lap_var={triv_stats['lap_var']:.0f} | hf={triv_stats['hf_ratio']:.4f}",
        fontsize=9.5, fontweight="bold",
    )

    im_lap = axes[0, 1].imshow(triv_lap, cmap="magma", vmin=1.0, vmax=3.5)
    axes[0, 1].set_title(
        f"Trivial : Netteté locale (log10 |ΔI|²)\n"
        f"Échelle fixe [1.0–3.5] | bord={border_energy_ratio(triv_lap):.0f}%",
        fontsize=9.5,
    )
    plt.colorbar(im_lap, ax=axes[0, 1], fraction=0.046, pad=0.03)

    axes[0, 2].imshow(img_np)
    axes[0, 2].imshow(_norm01(triv_occ), cmap="inferno", alpha=0.58)
    axes[0, 2].set_title(
        f"Trivial RF : Occlusion (|ΔP|)\n"
        f"P(faux)={triv_stats['p_fake_trivial']:.2f} | bord={border_energy_ratio(triv_occ):.0f}%",
        fontsize=9.5,
    )

    # --- Lignes 1-4 : CLIP & DINOv2 (Attention + Patch-CAM sur L4, L8, L12) ---
    row_specs = [
        (1, "CLIP",   clip_res, "attn"),
        (2, "CLIP",   clip_res, "cam"),
        (3, "DINOv2", dino_res, "attn"),
        (4, "DINOv2", dino_res, "cam"),
    ]
    for r_idx, m_label, m_res, kind in row_specs:
        # Échelle symétrique partagée par modèle sur les 3 couches pour Patch-CAM
        if kind == "cam":
            vmax = max(float(np.percentile(np.abs(m_res[l]["cam_224"]), 98)) for l in vis_layers)
            vmax = max(vmax, 1.0)
        for c_idx, l in enumerate(vis_layers):
            ax = axes[r_idx, c_idx]
            d = m_res[l]
            ax.imshow(img_np)
            if kind == "attn":
                ax.imshow(_norm01(d["attn_224"]), cmap="inferno", alpha=0.58)
                ax.set_title(
                    f"{m_label} Attention [CLS] — {depth_names[l]} (L{l})\n"
                    f"énergie bord/fond = {d['attn_border_pct']:.0f}%",
                    fontsize=9,
                )
            else:
                hm = ax.imshow(d["cam_224"], cmap="coolwarm", vmin=-vmax, vmax=vmax, alpha=0.62)
                ax.set_title(
                    f"{m_label} Patch-CAM — {depth_names[l]} (L{l})\n"
                    f"score={d['logit']:+.1f} (P={d['p_fake']:.2f}) | bord={d['cam_border_pct']:.0f}%",
                    fontsize=9,
                )
                if c_idx == 2:
                    cbar = plt.colorbar(hm, ax=ax, fraction=0.046, pad=0.03)
                    cbar.set_label("← Vrai | Faux →", fontsize=8)

    for ax in axes.ravel():
        ax.axis("off")

    fig.suptitle(
        f"{note}  —  {Path(row['path']).name} (split={row['split']})\n"
        f"Patch-CAM : Rouge = pousse vers FAUX, Bleu = pousse vers VRAI | Attention : où regarde le ViT",
        fontsize=11.5, fontweight="bold", y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(out_png, dpi=135)
    plt.close(fig)


def plot_global_spatial_summary(real_triv, fake_triv, real_clip, fake_clip,
                                real_dino, fake_dino, vis_layers, out_png):
    """
    Planche de synthèse globale : MOYENNE SPATIALE sur N vrais vs N faux aléatoires.
    Permet de voir instantanément si les activations se concentrent sur le VISAGE (centre)
    ou sur le FOND / TOUTE L'IMAGE (raccourci de texture/netteté globale).
    """
    fig, axes = plt.subplots(5, 6, figsize=(18, 14.5))
    col_titles = [
        f"VRAIS (moy) L{vis_layers[0]}", f"VRAIS (moy) L{vis_layers[1]}", f"VRAIS (moy) L{vis_layers[2]}",
        f"FAUX (moy) L{vis_layers[0]}",  f"FAUX (moy) L{vis_layers[1]}",  f"FAUX (moy) L{vis_layers[2]}",
    ]

    # Ligne 0 : Classifieur trivial (lap_var moyen et occlusion moyenne, vrais à gauche, faux à droite)
    lap_r = np.mean([t[0] for t in real_triv], axis=0)
    lap_f = np.mean([t[0] for t in fake_triv], axis=0)
    occ_r = np.mean([t[1] for t in real_triv], axis=0)
    occ_f = np.mean([t[1] for t in fake_triv], axis=0)
    lap_diff = lap_r - lap_f

    axes[0, 0].imshow(lap_r, cmap="magma", vmin=1.0, vmax=3.5)
    axes[0, 0].set_title(f"Trivial lap_var (VRAIS)\nbord={border_energy_ratio(lap_r):.0f}%", fontsize=8.5)
    axes[0, 1].imshow(occ_r, cmap="inferno")
    axes[0, 1].set_title(f"Trivial RF occlusion (VRAIS)\nbord={border_energy_ratio(occ_r):.0f}%", fontsize=8.5)
    axes[0, 2].imshow(lap_diff, cmap="coolwarm", vmin=-1.5, vmax=1.5)
    axes[0, 2].set_title("Écart lap_var (Vrais − Faux)\nRouge = vrais plus nets partout", fontsize=8.5)
    axes[0, 3].imshow(lap_f, cmap="magma", vmin=1.0, vmax=3.5)
    axes[0, 3].set_title(f"Trivial lap_var (FAUX)\nbord={border_energy_ratio(lap_f):.0f}%", fontsize=8.5)
    axes[0, 4].imshow(occ_f, cmap="inferno")
    axes[0, 4].set_title(f"Trivial RF occlusion (FAUX)\nbord={border_energy_ratio(occ_f):.0f}%", fontsize=8.5)
    axes[0, 5].axis("off")

    specs = [
        (1, "CLIP Attn [CLS]",    real_clip, fake_clip, "attn"),
        (2, "CLIP Patch-CAM",     real_clip, fake_clip, "cam"),
        (3, "DINOv2 Attn [CLS]",  real_dino, fake_dino, "attn"),
        (4, "DINOv2 Patch-CAM",   real_dino, fake_dino, "cam"),
    ]

    for r_idx, row_title, r_list, f_list, kind in specs:
        if kind == "cam":
            all_means = [np.mean([d[l]["cam_224"] for d in grp], axis=0) for grp in (r_list, f_list) for l in vis_layers]
            vmax = max(float(np.percentile(np.abs(m), 98)) for m in all_means)
            vmax = max(vmax, 1.0)
        for grp_i, grp in enumerate((r_list, f_list)):
            for c_i, l in enumerate(vis_layers):
                ax = axes[r_idx, grp_i * 3 + c_i]
                key = "attn_224" if kind == "attn" else "cam_224"
                m_avg = np.mean([d[l][key] for d in grp], axis=0)
                if kind == "attn":
                    ax.imshow(_norm01(m_avg), cmap="inferno")
                else:
                    ax.imshow(m_avg, cmap="coolwarm", vmin=-vmax, vmax=vmax)
                lbl_c = col_titles[grp_i * 3 + c_i]
                ax.set_title(f"{lbl_c}\nbord={border_energy_ratio(m_avg):.0f}%", fontsize=8.5)
                if grp_i == 0 and c_i == 0:
                    ax.set_ylabel(row_title, fontsize=10, fontweight="bold")

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        f"SYNTHÈSE SPATIALE MOYENNE ({len(real_triv)} Vrais vs {len(fake_triv)} Faux aléatoires du test)\n"
        f"Attention (inferno) & Patch-CAM (Bleu=Vrai, Rouge=Faux) — Si les bords/fond s'allument uniformément : raccourci global !",
        fontsize=12, fontweight="bold", y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def plot_simple_vs_paired_panel(row, im_simple, im_paired, triv_s, triv_p,
                                clip_s, clip_p, dino_s, dino_p, vis_layers, out_png):
    """
    Planche choc : EXACTEMENT la même image réelle en 'vrai simple' (haut) vs 'vrai apparié' (bas).
    Montre si le Patch-CAM bascule de BLEU (vrai) à ROUGE (faux) dès qu'on retire le raccourci !
    """
    fig, axes = plt.subplots(2, 8, figsize=(21, 7.4))
    img_s = np.asarray(im_simple)
    img_p = np.asarray(im_paired)

    vmax_c = max(float(np.percentile(np.abs(d[l]["cam_224"]), 98)) for d in (clip_s, clip_p) for l in vis_layers)
    vmax_d = max(float(np.percentile(np.abs(d[l]["cam_224"]), 98)) for d in (dino_s, dino_p) for l in vis_layers)
    vmax_c, vmax_d = max(vmax_c, 1.0), max(vmax_d, 1.0)

    for r_i, (lbl, img_np, tr_pack, c_res, d_res) in enumerate((
        ("VRAI SIMPLE (brut)", img_s, triv_s, clip_s, dino_s),
        ("VRAI APPARIÉ (sans raccourci)", img_p, triv_p, clip_p, dino_p),
    )):
        lap_m, _, st = tr_pack
        axes[r_i, 0].imshow(img_np)
        axes[r_i, 0].set_title(f"{lbl}\nlap_var={st['lap_var']:.0f}", fontsize=8.5, fontweight="bold")
        axes[r_i, 1].imshow(lap_m, cmap="magma", vmin=1.0, vmax=3.5)
        axes[r_i, 1].set_title(f"Trivial lap_var\nP(faux)={st['p_fake_trivial']:.2f}", fontsize=8.5)

        for ci, l in enumerate(vis_layers):
            ax = axes[r_i, 2 + ci]
            ax.imshow(img_np)
            ax.imshow(c_res[l]["cam_224"], cmap="coolwarm", vmin=-vmax_c, vmax=vmax_c, alpha=0.62)
            ax.set_title(f"CLIP CAM L{l}\ns={c_res[l]['logit']:+.1f} (P={c_res[l]['p_fake']:.2f})", fontsize=8.5)

        for ci, l in enumerate(vis_layers):
            ax = axes[r_i, 5 + ci]
            ax.imshow(img_np)
            ax.imshow(d_res[l]["cam_224"], cmap="coolwarm", vmin=-vmax_d, vmax=vmax_d, alpha=0.62)
            ax.set_title(f"DINO CAM L{l}\ns={d_res[l]['logit']:+.1f} (P={d_res[l]['p_fake']:.2f})", fontsize=8.5)

    for ax in axes.ravel():
        ax.axis("off")

    fig.suptitle(
        f"TEST VISUEL DU RACCOURCI : Même visage réel ({Path(row['path']).name}) — Vrai simple vs Vrai apparié\n"
        f"Si la Patch-CAM bascule de BLEU (Vrai) vers ROUGE (Faux) après appariement, le modèle utilisait le raccourci de netteté !",
        fontsize=11.5, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90], h_pad=2.2)
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Phase 2e : Attention maps & heatmaps (CLIP, DINOv2-s, Trivial).")
    ap.add_argument("--layers", default=",".join(map(str, config.DEFAULT_LAYERS)),
                    help="Couches présentes dans le cache Phase 1")
    ap.add_argument("--layers-vis", default="4,8,12",
                    help="3 couches à visualiser : début, milieu, fin (défaut : 4,8,12)")
    ap.add_argument("--n-avg", type=int, default=24,
                    help="Nombre d'images aléatoires test (moitié vrais, moitié faux) pour la synthèse moyenne")
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--out-dir", default=str(config.HEATMAPS_DIR),
                    help="Dossier de sortie dédié aux heatmaps")
    args = ap.parse_args()

    t0 = time.time()
    cache_layers = common.parse_layers(args.layers)
    vis_layers = common.parse_layers(args.layers_vis)
    assert len(vis_layers) == 3, "--layers-vis doit contenir exactement 3 couches (début, milieu, fin)"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ext_mod = _import_script("02_extract_embeddings.py")
    device = ext_mod.get_device()
    print(f"=== Phase 2e : Heatmaps & Attention Maps | couches {vis_layers} | device={device} ===")
    print(f"Dossier de sortie : {out_dir}")

    # 1) Chargement manifeste + entraînement rapide des sondes linéaires sur le cache
    man, X_clip, _, _ = common.load_cached_embeddings("clip", layers=cache_layers, verbose=False)
    print("Entraînement des sondes linéaires (Patch-CAM) et du classifieur trivial sur train...")
    rf_trivial = fit_trivial_rf(man, seed=args.seed)
    probes_clip = fit_patch_probes("clip", cache_layers, vis_layers)
    probes_dino = fit_patch_probes("dino-s", cache_layers, vis_layers)

    # 2) Sélection des 8 exemples pertinents + 24 exemples pour la moyenne globale
    curated = select_curated_examples(man, X_clip, cache_layers, seed=args.seed)
    rng = np.random.RandomState(args.seed + 1)
    te_mask = (man["split"] == "test").values
    n_half = max(6, args.n_avg // 2)
    real_avg_idx = rng.choice(np.where(te_mask & (man["label"].values == 0))[0], size=n_half, replace=False).tolist()
    attacks = sorted(man.loc[te_mask & (man["label"].values == 1), "attack"].unique())
    per_att = max(1, n_half // max(len(attacks), 1))
    fake_avg_idx = []
    for att in attacks:
        pool = np.where(te_mask & (man["attack"].values == att))[0]
        fake_avg_idx.extend(rng.choice(pool, size=min(per_att, len(pool)), replace=False).tolist())

    # Charge les images uniques à évaluer (évite tout calcul en double)
    unique_indices = sorted(set([i for _, _, i in curated] + real_avg_idx + fake_avg_idx))
    idx_to_pos = {idx: pos for pos, idx in enumerate(unique_indices)}
    pil_images = [load_rgb_224(resolve_image_path(man.loc[idx])) for idx in unique_indices]

    # Optionnel : ajoute l'image appariée du vrai typique si cache/paired_reals existe
    paired_idx = curated[0][2]
    row_pair = man.loc[paired_idx]
    paired_img_path = (
        config.PAIRED_REAL_CACHE_DIR / row_pair["dataset"] / row_pair["attack"] / Path(row_pair["path"]).name
    )
    has_paired = paired_img_path.exists()
    if has_paired:
        pil_images.append(load_rgb_224(paired_img_path))
        paired_pos = len(pil_images) - 1

    print(f"Calcul des cartes sur {len(pil_images)} images (Trivial, CLIP ViT-B/16, DINOv2-small)...")
    triv_all = [compute_trivial_maps(im, rf_trivial) for im in pil_images]
    clip_all = compute_vit_maps_for_images("clip", pil_images, vis_layers, probes_clip, ext_mod, device)
    dino_all = compute_vit_maps_for_images("dino-s", pil_images, vis_layers, probes_dino, ext_mod, device)

    # 3) Planche 00a : Synthèse spatiale moyenne (Vrais vs Faux)
    out_avg = out_dir / "00_synthese_globale_vrai_vs_faux.png"
    plot_global_spatial_summary(
        [triv_all[idx_to_pos[i]] for i in real_avg_idx],
        [triv_all[idx_to_pos[i]] for i in fake_avg_idx],
        [clip_all[idx_to_pos[i]] for i in real_avg_idx],
        [clip_all[idx_to_pos[i]] for i in fake_avg_idx],
        [dino_all[idx_to_pos[i]] for i in real_avg_idx],
        [dino_all[idx_to_pos[i]] for i in fake_avg_idx],
        vis_layers, out_avg,
    )
    print(f"  [FIG] {out_avg.name}")

    # 4) Planche 00b : Comparaison Vrai simple vs Vrai apparié (si dispo)
    if has_paired:
        p0 = idx_to_pos[paired_idx]
        out_pair = out_dir / "00_comparaison_vrai_simple_vs_apparie.png"
        plot_simple_vs_paired_panel(
            row_pair, pil_images[p0], pil_images[paired_pos],
            triv_all[p0], triv_all[paired_pos],
            clip_all[p0], clip_all[paired_pos],
            dino_all[p0], dino_all[paired_pos],
            vis_layers, out_pair,
        )
        print(f"  [FIG] {out_pair.name}")

    # 5) Les 8 planches individuelles sélectionnées + CSV d'index
    index_rows = []
    for tag, note, idx in curated:
        pos = idx_to_pos[idx]
        row = man.loc[idx]
        lap_m, occ_m, st = triv_all[pos]
        c_res, d_res = clip_all[pos], dino_all[pos]
        out_png = out_dir / f"{tag}.png"
        plot_individual_panel(
            tag, note, row, pil_images[pos], lap_m, occ_m, st,
            c_res, d_res, vis_layers, out_png,
        )
        print(f"  [FIG] {out_png.name}  ({note})")

        l_beg, l_mid, l_end = vis_layers
        index_rows.append({
            "fichier_figure": out_png.name,
            "selection": note,
            "image": Path(row["path"]).name,
            "label": int(row["label"]),
            "attaque": row["attack"],
            "lap_var": round(st["lap_var"], 1),
            "hf_ratio": round(st["hf_ratio"], 4),
            "P_trivial": round(st["p_fake_trivial"], 3),
            f"CLIP_P_L{l_beg}": round(c_res[l_beg]["p_fake"], 3),
            f"CLIP_P_L{l_end}": round(c_res[l_end]["p_fake"], 3),
            f"CLIP_CAM_bord_L{l_beg}_%": round(c_res[l_beg]["cam_border_pct"], 1),
            f"CLIP_CAM_bord_L{l_end}_%": round(c_res[l_end]["cam_border_pct"], 1),
            f"DINO_P_L{l_beg}": round(d_res[l_beg]["p_fake"], 3),
            f"DINO_P_L{l_end}": round(d_res[l_end]["p_fake"], 3),
            f"DINO_CAM_bord_L{l_beg}_%": round(d_res[l_beg]["cam_border_pct"], 1),
            f"DINO_CAM_bord_L{l_end}_%": round(d_res[l_end]["cam_border_pct"], 1),
        })

    idx_csv = out_dir / "index_heatmaps.csv"
    df_idx = pd.DataFrame(index_rows)
    df_idx.to_csv(idx_csv, index=False)
    print(f"\n[OK] Terminé en {time.time() - t0:.1f} s — {len(curated) + 1 + int(has_paired)} images générées dans {out_dir}")
    print(df_idx[["fichier_figure", "attaque", "lap_var", "P_trivial",
                  f"CLIP_CAM_bord_L{vis_layers[0]}_%", f"CLIP_CAM_bord_L{vis_layers[2]}_%",
                  f"DINO_CAM_bord_L{vis_layers[0]}_%", f"DINO_CAM_bord_L{vis_layers[2]}_%"]].to_string(index=False))


if __name__ == "__main__":
    main()
