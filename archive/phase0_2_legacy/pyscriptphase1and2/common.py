"""
common.py : fonctions partagées par tous les scripts.

Idées clés
----------
1. Catalogue : on parcourt les dossiers et on construit un tableau (pandas) avec une
   ligne par image : chemin, dataset, label (0 vrai / 1 faux), attaque, groupe (sujet).
2. Split par SUJET : une image est affectée à train/val/test d'après un hash de son
   identifiant de sujet. Deux images du même sujet (ex. la même cible attaquée par
   6 méthodes différentes) tombent donc TOUJOURS dans le même split. Sans cela, le
   modèle verrait au train le visage qu'il retrouve au test : fuite de données.
3. Échantillonnage équilibré : autant de vrais que de faux.
"""
import hashlib
import json
import re

import numpy as np
import pandas as pd

import config


# ----------------------------------------------------------------------------
# Catalogue
# ----------------------------------------------------------------------------
def list_images(folder):
    """Liste récursive des images d'un dossier (None si le dossier n'existe pas)."""
    folder = config.Path(folder) if not hasattr(folder, "rglob") else folder
    if not folder.exists():
        return None
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in config.IMG_EXT)


def group_of(path, regex=None):
    """Identifiant de sujet d'une image : nom de fichier sans extension, ou groupe 1 d'une regex."""
    stem = path.stem if hasattr(path, "stem") else config.Path(path).stem
    if regex:
        m = re.search(regex, stem)
        if m:
            return m.group(1)
    return stem


def split_of(group, fractions=config.SPLIT_FRACTIONS, salt=config.SEED):
    """
    Affectation déterministe d'un sujet à 'train', 'val' ou 'test'.
    On hache l'identifiant (md5) pour obtenir un nombre pseudo-aléatoire u dans [0,1].
    Même identifiant => même u => même split, quelle que soit l'attaque ou la machine.
    """
    h = hashlib.md5(f"{salt}:{group}".encode()).hexdigest()
    u = int(h[:8], 16) / 0xFFFFFFFF
    if u < fractions[0]:
        return "train"
    if u < fractions[0] + fractions[1]:
        return "val"
    return "test"


def build_catalog(only=None, verbose=True):
    """
    Parcourt tous les datasets activés de config.DATASETS.
    Retourne un DataFrame : path, dataset, label, attack, group, split.
    Les dossiers introuvables sont signalés puis ignorés.
    """
    rows = []
    for ds_name, ds in config.DATASETS.items():
        if not ds["enabled"] or (only and ds_name not in only):
            continue
        for label, attack, folder in ds["sources"]:
            files = list_images(folder)
            if files is None:
                print(f"[ATTENTION] dossier introuvable, ignoré : {folder}")
                continue
            if verbose:
                print(f"  {ds_name:10s} {attack:14s} label={label}  {len(files):6d} images  <- {folder}")
            for p in files:
                g = group_of(p, ds["group_regex"])
                rows.append((str(p), ds_name, label, attack, f"{ds_name}:{g}", split_of(f"{ds_name}:{g}")))
    return pd.DataFrame(rows, columns=["path", "dataset", "label", "attack", "group", "split"])


# ----------------------------------------------------------------------------
# Échantillonnage équilibré
# ----------------------------------------------------------------------------
def sample_dataset(df, n_fake_per_source, seed, stratify_split=False):
    """
    Sous-échantillon d'UN dataset :
      - n_fake_per_source images faux par attaque,
      - autant de vrais au total que de faux au total (jeu équilibré).
    Si stratify_split=True, on tire séparément dans train/val/test selon SPLIT_FRACTIONS,
    pour que les proportions soient respectées pour chaque attaque.
    """
    rng = np.random.RandomState(seed)
    fake_src = sorted(df[df.label == 1].attack.unique())
    real_src = sorted(df[df.label == 0].attack.unique())
    n_fake_total = n_fake_per_source * len(fake_src)

    targets = {s: n_fake_per_source for s in fake_src}
    for s in real_src:
        targets[s] = n_fake_total // max(len(real_src), 1)

    parts = []
    for src, n in targets.items():
        d = df[df.attack == src]
        if stratify_split:
            for sp, frac in zip(("train", "val", "test"), config.SPLIT_FRACTIONS):
                dd = d[d.split == sp]
                k = min(len(dd), int(round(n * frac)))
                parts.append(dd.sample(k, random_state=rng))
        else:
            parts.append(d.sample(min(n, len(d)), random_state=rng))
    return pd.concat(parts) if parts else df.iloc[0:0]


# ----------------------------------------------------------------------------
# Métriques : AUC, EER, erreur à seuil fixe (Phase 2+)
# ----------------------------------------------------------------------------
def compute_eer_and_threshold(y_true, scores):
    """
    Calcule l'EER (Equal Error Rate = D-EER de l'article) et le seuil associé.
    scores élevés = 'faux' (classe 1).
    """
    from sklearn.metrics import roc_curve
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    fpr, tpr, thresholds = roc_curve(y_true, scores)
    fnr = 1.0 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float((fpr[i] + fnr[i]) / 2.0)
    thr = float(thresholds[i])
    if not np.isfinite(thr):
        thr = float(np.median(scores))
    return eer, thr


def compute_eer(y_true, scores):
    """
    EER = point où le taux de faux positifs (vrai classé faux) = taux de faux négatifs.
    C'est le 'D-EER' de l'article. scores élevés = 'faux'.
    """
    eer, _ = compute_eer_and_threshold(y_true, scores)
    return eer


def compute_metrics(y_true, scores, fixed_threshold=None):
    """
    Ensemble complet des métriques de la phase 2 :
      - AUC             : aire sous la courbe ROC (indépendante du seuil)
      - EER_%           : Equal Error Rate en % (au seuil optimal a posteriori)
      - Err_thr0_%      : taux d'erreur en % au seuil fixe 0 (decision_function >= 0)
      - Err_thr_val_%   : taux d'erreur en % au seuil fixe calibré sur val (si fourni)
      - FPR_thr_val_%   : taux de faux positifs (vrais classés faux) à ce seuil fixe
      - FNR_thr_val_%   : taux de faux négatifs (faux ratés) à ce seuil fixe
      - thr_eer         : seuil correspondant à l'EER sur cet ensemble
    """
    from sklearn.metrics import roc_auc_score
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)

    auc = float(roc_auc_score(y_true, scores))
    eer, thr_eer = compute_eer_and_threshold(y_true, scores)
    err_thr0 = float(np.mean((scores >= 0.0).astype(int) != y_true))

    res = {
        "AUC": auc,
        "EER_%": 100.0 * eer,
        "Err_thr0_%": 100.0 * err_thr0,
        "thr_eer": thr_eer,
    }
    if fixed_threshold is not None:
        pred = (scores >= fixed_threshold).astype(int)
        res["Err_thr_val_%"] = 100.0 * float(np.mean(pred != y_true))
        real_mask = (y_true == 0)
        fake_mask = (y_true == 1)
        res["FPR_thr_val_%"] = 100.0 * float(np.mean(pred[real_mask] == 1)) if real_mask.any() else np.nan
        res["FNR_thr_val_%"] = 100.0 * float(np.mean(pred[fake_mask] == 0)) if fake_mask.any() else np.nan
    return res


# ----------------------------------------------------------------------------
# Chargement du cache d'embeddings (Phase 1 -> Phase 2+)
# ----------------------------------------------------------------------------
def parse_layers(layers_arg=None):
    """Convertit '4,6,8,10,12' (ou une liste d'entiers) en liste d'entiers."""
    if layers_arg is None:
        return list(config.DEFAULT_LAYERS)
    if isinstance(layers_arg, str):
        return [int(x.strip()) for x in layers_arg.split(",") if x.strip()]
    return [int(x) for x in layers_arg]


def load_cached_embeddings(model_name, layers=None, manifest_path=None, verbose=True):
    """
    Charge le manifeste et le cache d'embeddings (N, L, 2, D) d'un modèle extrait en phase 1.
    Exclut automatiquement les images en échec et gère les extractions partielles.
    Retourne (man_df, X_all_float32, layers_list, prog_dict).
    """
    layers = parse_layers(layers)
    manifest_path = manifest_path or config.MANIFEST
    feats_path = config.CACHE_DIR / f"{model_name}_feats.npy"
    prog_path = config.CACHE_DIR / f"{model_name}_progress.json"

    if not feats_path.exists() or not prog_path.exists():
        raise FileNotFoundError(
            f"Cache introuvable pour '{model_name}' ({feats_path}). "
            f"Lancez d'abord : python 02_extract_embeddings.py --model {model_name}"
        )

    man = pd.read_csv(manifest_path)
    feats = np.load(feats_path, mmap_mode="r")
    prog = json.loads(prog_path.read_text())

    assert feats.shape[0] == len(man), (
        f"Incohérence manifeste ({len(man)}) vs cache ({feats.shape[0]}) pour {model_name}"
    )
    assert feats.shape[1] == len(layers), (
        f"Nombre de couches différent : cache={feats.shape[1]}, demandé={len(layers)} ({layers})"
    )

    done = int(prog["done"])
    if done < len(man) and verbose:
        print(f"[ATTENTION] extraction incomplète pour {model_name} ({done}/{len(man)}) : "
              f"seules les {done} premières images sont utilisées.")

    bad = np.zeros(done, dtype=bool)
    for idx in prog.get("failed", []):
        if 0 <= idx < done:
            bad[idx] = True

    keep = ~bad
    man_valid = man.iloc[:done].loc[keep].reset_index(drop=True)
    X_valid = np.asarray(feats[:done][keep], dtype=np.float32)
    return man_valid, X_valid, layers, prog


def available_cached_models():
    """Liste les modèles dont les embeddings sont déjà présents dans cache/."""
    models = []
    for p in sorted(config.CACHE_DIR.glob("*_feats.npy")):
        name = p.name[:-len("_feats.npy")]
        if name.endswith("_paired_real"):
            continue
        if (config.CACHE_DIR / f"{name}_progress.json").exists():
            models.append(name)
    return models


# ----------------------------------------------------------------------------
# Classifieurs linéaires / SVC de la Phase 2 (sans entraînement de réseau)
# ----------------------------------------------------------------------------
POOLING_NAMES = ("CLS", "patch_moy")


def make_classifier(clf_name, C=1.0, seed=config.SEED):
    """
    Construit un pipeline StandardScaler + classifieur sklearn.
      - 'logreg'     : Régression logistique L2 (rapide)
      - 'svc_linear' : LinearSVC primal (rapide, proche de SVC linéaire)
      - 'svc_rbf'    : SVC à noyau RBF (plus coûteux sur CPU, capture des non-linéarités)
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC, SVC

    if clf_name == "logreg":
        clf = LogisticRegression(max_iter=2000, C=C, random_state=seed)
    elif clf_name == "svc_linear":
        clf = LinearSVC(C=C, max_iter=5000, dual=False, random_state=seed)
    elif clf_name == "svc_rbf":
        clf = SVC(kernel="rbf", C=C, gamma="scale", random_state=seed)
    else:
        raise ValueError(f"Classifieur inconnu : {clf_name} (attendu: logreg, svc_linear, svc_rbf)")
    return make_pipeline(StandardScaler(), clf)


def fit_select_C(clf_name, X_tr, y_tr, X_va, y_va, c_grid=None, seed=config.SEED):
    """
    Entraîne sur train et choisit le meilleur C sur val (selon AUC val, puis EER val).
    Retourne (best_model, best_C, thr_val_eer, val_metrics).
    """
    c_grid = list(c_grid) if c_grid is not None else list(config.PHASE2_C_GRID)
    best = None
    for C in c_grid:
        model = make_classifier(clf_name, C=C, seed=seed)
        model.fit(X_tr, y_tr)
        sc_va = model.decision_function(X_va)
        m_va = compute_metrics(y_va, sc_va)
        key = (round(m_va["AUC"], 6), -round(m_va["EER_%"], 6))
        if best is None or key > best[0]:
            best = (key, model, C, m_va["thr_eer"], m_va)
    _, best_model, best_C, thr_val, val_metrics = best
    return best_model, best_C, thr_val, val_metrics
