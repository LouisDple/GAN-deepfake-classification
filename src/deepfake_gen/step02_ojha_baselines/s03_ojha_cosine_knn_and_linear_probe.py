"""Step 2.3 — Ojha et al. (CVPR 2023) Cosine k-NN & Linear Probe Classifiers.

================================================================================
PURPOSE IN THE CROSS-GENERATOR PIPELINE (STEP 2)
================================================================================
Implements the two training-free / lightweight frozen-feature classifiers from
**UniversalFakeDetect** (Ojha et al., CVPR 2023) in pure NumPy + scikit-learn
so Step 2 evaluation runs in **seconds** on either local Ubuntu CPU or Google
Colab Pro once 1024-d ViT-L/14 features have been cached by Step 2.2:

  1. ``CosineKNNClassifier(k=5, scoring_mode="class_margin", chunk_size=1024)``:
     - L2-normalizes all train and eval embeddings onto the unit hypersphere.
     - Computes exact chunked cosine similarities ``X_eval @ X_train.T`` without
       materializing huge dense similarity matrices.
     - ``scoring_mode="class_margin"`` *(default)*: mean of top-``k`` cosine
       similarities to training fakes minus mean of top-``k`` cosine similarities
       to training reals (automatically clamps ``k_eff = min(k, n_class)``).
       Produces a smooth continuous higher-is-fake score whose sign at ``k=1``
       equals standard 1-NN, enabling exact AUROC, AP, and D-EER curves.
     - ``scoring_mode="global_vote"``: similarity-weighted signed vote over the
       global top-``k`` nearest training neighbors.

  2. ``LinearProbeClassifier(c_grid=(0.01, 0.1, 1.0, 10.0, 100.0), max_iter=1000, seed=42)``:
     - L2-normalizes all features and fits L2-regularized ``LogisticRegression``
       on the training split.
     - Selects ``best_C`` **strictly** on the held-out unseen validation split
       by maximizing validation AUROC (never touches the unseen test generator!).
     - ``predict_scores(X)`` returns continuous ``decision_function(X)`` logits
       (higher = more likely fake).

  3. ``evaluate_classifier_on_fold(clf, X_train, y_train, X_val, y_val, X_test, y_test)``:
     - Fits ``clf`` on ``train`` (+ ``val`` for ``C`` selection on Linear Probe).
     - Calibrates ``thr_val`` **strictly** on ``(y_val, val_scores)`` via
       ``calibrate_eer_threshold`` (never on test!).
     - Evaluates ``(y_test, test_scores)`` at the frozen ``thr_val`` and returns
       all mandatory cross-generator metrics (``AUROC``, ``AP``, ``D_EER_pct``,
       ``Err_pct``, ``FPR_pct``, ``FNR_pct``, ``BPCER_pct``, ``APCER_pct``,
       ``Acc_pct``, ``Balanced_Acc_pct``, ``val_AUROC``, ``val_D_EER_pct``,
       ``thr_val``, ``best_C``).

================================================================================
WHERE TO RUN (LOCAL CPU vs. GOOGLE COLAB PRO)
================================================================================
- **LOCAL LINUX CPU (Recommended):** Pure NumPy + scikit-learn (zero PyTorch or
  CUDA required). Instant standalone synthetic check or fast evaluation on cached
  ``.npy`` features downloaded from Colab/Drive.
- **GOOGLE COLAB PRO:** Runs identically on CPU right after Step 2.2 feature
  extraction completes.

================================================================================
HOW TO EXECUTE IN YOUR UBUNTU TERMINAL (SIMPLE COMMANDS)
================================================================================
Run ``source .venv/bin/activate`` once in your terminal, then:

1. Instant standalone synthetic 1024-d demo check (no files needed):
     python3 src/deepfake_gen/step02_ojha_baselines/s03_ojha_cosine_knn_and_linear_probe.py

2. Quick evaluation on a cached Step 2.2 feature matrix & Step 1 manifest:
     python3 src/deepfake_gen/step02_ojha_baselines/s03_ojha_cosine_knn_and_linear_probe.py --manifest runs/step01_data_preparation/manifests/hqreenact_dev_zero_leakage_manifest.csv --features runs/step02_ojha_baselines/features/clip_vit_l14_dev_clean_feats.npy --protocol nested_loao

================================================================================
CLI OPTIONS
================================================================================
  --manifest PATH         Optional Step 1 manifest CSV (if omitted, runs synthetic 1024-d demo)
  --features PATH         Optional Step 2.2 cached .npy features aligned with --manifest
  --k-values STR          Comma-separated k values for Cosine k-NN (default: 1,3,5,9)
  --scoring-mode NAME     Cosine k-NN scoring: class_margin (default) | global_vote
  --c-grid STR            Comma-separated C grid for Linear Probe (default: 0.01,0.1,1.0,10.0,100.0)
  --protocol NAME         Protocol when --manifest/--features given: one_to_five | nested_loao | cross_family (default: nested_loao)
  --seed INT              Random seed (default: 42)
"""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from deepfake_gen.step02_ojha_baselines.s01_vision_backbone_loader import l2_normalize_numpy
from deepfake_gen.utils.metrics import calibrate_eer_threshold, compute_detection_metrics


# ==============================================================================
# 1. Input Validation & Top-k Similarity Helpers
# ==============================================================================


def _validate_feature_matrix(x: np.ndarray, name: str = "X") -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array (N, D), got shape {arr.shape}.")
    if arr.shape[1] == 0:
        raise ValueError(f"{name} must have feature dimension D >= 1.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or infinite values.")
    return arr


def _validate_binary_labels(y: Sequence[int] | np.ndarray, n_expected: int) -> np.ndarray:
    arr = np.asarray(y, dtype=np.int64).ravel()
    if len(arr) != n_expected:
        raise ValueError(f"Label count ({len(arr)}) does not match feature rows ({n_expected}).")
    uniq = set(np.unique(arr).tolist())
    if not uniq.issubset({0, 1}) or len(uniq) < 2:
        raise ValueError(f"Training labels must contain both classes {{0, 1}}, got {sorted(uniq)}.")
    return arr


def _topk_row_mean(sims: np.ndarray, k_eff: int) -> np.ndarray:
    """Compute the mean of the largest ``k_eff`` cosine similarities in each row."""
    n_cols = sims.shape[1]
    if k_eff >= n_cols:
        return sims.mean(axis=1)
    if k_eff == 1:
        return sims.max(axis=1)
    part = np.partition(sims, n_cols - k_eff, axis=1)[:, -k_eff:]
    return part.mean(axis=1)


# ==============================================================================
# 2. Ojha Cosine k-NN Classifier (Chunked Hypersphere Similarity)
# ==============================================================================


class CosineKNNClassifier:
    """Frozen-feature Cosine k-NN detector (Ojha et al., CVPR 2023).

    Args:
        k: Number of nearest neighbors (clamped to ``min(k, n_class)`` when ``k > n_class``).
        scoring_mode:
            - ``"class_margin"`` *(default)*: ``mean_topk(sim_fake) - mean_topk(sim_real)``.
              Continuous score whose sign at ``k=1`` equals standard 1-NN.
            - ``"global_vote"``: similarity-weighted signed vote over global top-``k``
              training neighbors.
        chunk_size: Query batch size for chunked ``X_eval @ X_train.T`` multiplication.
    """

    def __init__(
        self,
        k: int = 5,
        scoring_mode: Literal["class_margin", "global_vote"] = "class_margin",
        chunk_size: int = 1024,
    ) -> None:
        if int(k) < 1:
            raise ValueError(f"k must be >= 1, got {k}.")
        if scoring_mode not in ("class_margin", "global_vote"):
            raise ValueError(
                f"Unknown scoring_mode '{scoring_mode}'. Expected 'class_margin' or 'global_vote'."
            )
        if int(chunk_size) < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")

        self.k = int(k)
        self.scoring_mode: Literal["class_margin", "global_vote"] = scoring_mode
        self.chunk_size = int(chunk_size)

        self._X_train: np.ndarray | None = None
        self._y_train: np.ndarray | None = None
        self._X_real: np.ndarray | None = None
        self._X_fake: np.ndarray | None = None
        self._feature_dim: int | None = None

    @property
    def name(self) -> str:
        return f"cosine_knn_k{self.k}"

    def fit(
        self,
        X_train: np.ndarray,
        y_train: Sequence[int] | np.ndarray,
    ) -> "CosineKNNClassifier":
        """Store L2-normalized training bank split into real (0) and fake (1) prototypes."""
        x_raw = _validate_feature_matrix(X_train, name="X_train")
        y = _validate_binary_labels(y_train, n_expected=len(x_raw))
        x_norm = l2_normalize_numpy(x_raw)

        self._X_train = np.ascontiguousarray(x_norm, dtype=np.float32)
        self._y_train = y
        self._X_real = np.ascontiguousarray(self._X_train[y == 0], dtype=np.float32)
        self._X_fake = np.ascontiguousarray(self._X_train[y == 1], dtype=np.float32)
        self._feature_dim = int(self._X_train.shape[1])
        return self

    def predict_scores(self, X_eval: np.ndarray) -> np.ndarray:
        """Compute continuous higher-is-fake cosine k-NN scores via chunked matrix products."""
        if self._X_train is None or self._y_train is None or self._feature_dim is None:
            raise RuntimeError("CosineKNNClassifier must be fitted before calling predict_scores.")
        x_raw = _validate_feature_matrix(X_eval, name="X_eval")
        if x_raw.shape[1] != self._feature_dim:
            raise ValueError(
                f"Feature dimension mismatch: fitted on D={self._feature_dim}, "
                f"received D={x_raw.shape[1]}."
            )
        n_eval = len(x_raw)
        if n_eval == 0:
            return np.empty(0, dtype=np.float64)

        x_q = np.ascontiguousarray(l2_normalize_numpy(x_raw), dtype=np.float32)
        scores = np.empty(n_eval, dtype=np.float64)

        if self.scoring_mode == "class_margin":
            assert self._X_fake is not None and self._X_real is not None
            k_fake = min(self.k, len(self._X_fake))
            k_real = min(self.k, len(self._X_real))
            fake_t = self._X_fake.T
            real_t = self._X_real.T
            for start in range(0, n_eval, self.chunk_size):
                end = min(n_eval, start + self.chunk_size)
                chunk = x_q[start:end]
                sim_fake = np.asarray(chunk @ fake_t, dtype=np.float64)
                sim_real = np.asarray(chunk @ real_t, dtype=np.float64)
                scores[start:end] = _topk_row_mean(sim_fake, k_fake) - _topk_row_mean(
                    sim_real, k_real
                )
        else:
            k_eff = min(self.k, len(self._X_train))
            train_t = self._X_train.T
            for start in range(0, n_eval, self.chunk_size):
                end = min(n_eval, start + self.chunk_size)
                chunk = x_q[start:end]
                sims = np.asarray(chunk @ train_t, dtype=np.float64)
                if k_eff >= sims.shape[1]:
                    top_sims = sims
                    top_labels = np.broadcast_to(self._y_train[None, :], sims.shape)
                else:
                    top_idx = np.argpartition(sims, sims.shape[1] - k_eff, axis=1)[:, -k_eff:]
                    row_idx = np.arange(len(chunk))[:, None]
                    top_sims = sims[row_idx, top_idx]
                    top_labels = self._y_train[top_idx]
                # Map cosine similarity [-1, 1] -> positive weights in (0, 1] so higher similarity
                # always votes more strongly in favor of its neighbor's signed class (-1 or +1).
                weights = np.clip(0.5 * (top_sims + 1.0), 1e-6, 1.0)
                signed_labels = 2.0 * top_labels.astype(np.float64) - 1.0
                scores[start:end] = np.sum(weights * signed_labels, axis=1) / float(k_eff)

        return scores

    def predict(self, X_eval: np.ndarray, threshold: float = 0.0) -> np.ndarray:
        """Return binary predictions ``(scores >= threshold)``."""
        return (self.predict_scores(X_eval) >= float(threshold)).astype(np.int64)


# ==============================================================================
# 3. Ojha Linear Probe Classifier (L2-Normalized Logistic Regression)
# ==============================================================================


_LOGREG_SUPPORTS_ALPHA = "alpha" in inspect.signature(LogisticRegression.__init__).parameters


def _make_logistic_regression(c_val: float, max_iter: int, seed: int) -> LogisticRegression:
    """Create L2-regularized ``LogisticRegression`` compatible with sklearn <1.10 and >=1.10."""
    if _LOGREG_SUPPORTS_ALPHA:
        # In sklearn >= 1.10, C is deprecated in favor of alpha = 1 / C.
        return LogisticRegression(
            alpha=1.0 / float(c_val),
            max_iter=int(max_iter),
            random_state=int(seed),
        )
    return LogisticRegression(
        C=float(c_val),
        max_iter=int(max_iter),
        random_state=int(seed),
    )


class LinearProbeClassifier:
    """Frozen-feature L2-regularized Linear Probe (Ojha et al., CVPR 2023).

    L2-normalizes features before fitting ``LogisticRegression`` and selects the
    regularization constant ``best_C`` **strictly** on the held-out unseen validation
    split by maximizing validation AUROC (never peeking at test data).
    """

    def __init__(
        self,
        c_grid: Sequence[float] = (0.01, 0.1, 1.0, 10.0, 100.0),
        max_iter: int = 1000,
        seed: int = 42,
    ) -> None:
        grid = tuple(float(c) for c in c_grid)
        if not grid or any(c <= 0.0 for c in grid):
            raise ValueError(f"c_grid must contain positive floats, got {c_grid}.")
        if int(max_iter) < 1:
            raise ValueError(f"max_iter must be >= 1, got {max_iter}.")

        self.c_grid: tuple[float, ...] = grid
        self.max_iter = int(max_iter)
        self.seed = int(seed)

        self.best_C: float | None = None
        self.best_val_auroc: float | None = None
        self.val_c_scores: dict[float, float] = {}
        self.model_: LogisticRegression | None = None
        self._feature_dim: int | None = None

    @property
    def name(self) -> str:
        return "linear_probe"

    def fit(
        self,
        X_train: np.ndarray,
        y_train: Sequence[int] | np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: Sequence[int] | np.ndarray | None = None,
    ) -> "LinearProbeClassifier":
        """Fit linear probe on L2-normalized train features; select ``best_C`` on ``val`` AUROC."""
        x_tr_raw = _validate_feature_matrix(X_train, name="X_train")
        y_tr = _validate_binary_labels(y_train, n_expected=len(x_tr_raw))
        x_tr = l2_normalize_numpy(x_tr_raw).astype(np.float64, copy=False)
        self._feature_dim = int(x_tr.shape[1])
        self.val_c_scores = {}

        if X_val is not None and y_val is not None:
            x_va_raw = _validate_feature_matrix(X_val, name="X_val")
            if x_va_raw.shape[1] != self._feature_dim:
                raise ValueError(
                    f"X_val feature dim ({x_va_raw.shape[1]}) != X_train ({self._feature_dim})."
                )
            y_va = _validate_binary_labels(y_val, n_expected=len(x_va_raw))
            x_va = l2_normalize_numpy(x_va_raw).astype(np.float64, copy=False)

            best_model: LogisticRegression | None = None
            best_c: float | None = None
            best_auc = -1.0

            for c_val in self.c_grid:
                clf = _make_logistic_regression(
                    c_val=float(c_val),
                    max_iter=self.max_iter,
                    seed=self.seed,
                )
                clf.fit(x_tr, y_tr)
                val_scores = np.asarray(clf.decision_function(x_va), dtype=np.float64)
                val_auc = float(roc_auc_score(y_va, val_scores))
                self.val_c_scores[float(c_val)] = val_auc
                # Strict '>' favors smaller C (stronger regularization) on exact AUROC ties.
                if val_auc > best_auc:
                    best_auc = val_auc
                    best_c = float(c_val)
                    best_model = clf

            assert best_model is not None and best_c is not None
            self.model_ = best_model
            self.best_C = best_c
            self.best_val_auroc = best_auc
        else:
            if len(self.c_grid) == 1:
                c_default = float(self.c_grid[0])
            elif 1.0 in self.c_grid:
                c_default = 1.0
            else:
                c_default = float(self.c_grid[len(self.c_grid) // 2])
            clf = _make_logistic_regression(
                c_val=c_default,
                max_iter=self.max_iter,
                seed=self.seed,
            )
            clf.fit(x_tr, y_tr)
            self.model_ = clf
            self.best_C = c_default
            self.best_val_auroc = None

        return self

    def predict_scores(self, X_eval: np.ndarray) -> np.ndarray:
        """Return continuous higher-is-fake decision logits on L2-normalized inputs."""
        if self.model_ is None or self._feature_dim is None:
            raise RuntimeError(
                "LinearProbeClassifier must be fitted before calling predict_scores."
            )
        x_raw = _validate_feature_matrix(X_eval, name="X_eval")
        if x_raw.shape[1] != self._feature_dim:
            raise ValueError(
                f"Feature dimension mismatch: fitted on D={self._feature_dim}, "
                f"received D={x_raw.shape[1]}."
            )
        if len(x_raw) == 0:
            return np.empty(0, dtype=np.float64)
        x_q = l2_normalize_numpy(x_raw).astype(np.float64, copy=False)
        return np.asarray(self.model_.decision_function(x_q), dtype=np.float64)

    def predict(self, X_eval: np.ndarray, threshold: float = 0.0) -> np.ndarray:
        """Return binary predictions ``(scores >= threshold)``."""
        return (self.predict_scores(X_eval) >= float(threshold)).astype(np.int64)


# ==============================================================================
# 4. Strict Validation-Calibrated Fold Evaluation Helpers
# ==============================================================================


def fit_and_calibrate_classifier(
    clf: CosineKNNClassifier | LinearProbeClassifier | Any,
    X_train: np.ndarray,
    y_train: Sequence[int] | np.ndarray,
    X_val: np.ndarray,
    y_val: Sequence[int] | np.ndarray,
) -> tuple[Any, dict[str, Any]]:
    """Fit ``clf`` on train (+ val for LinearProbe C selection) and calibrate ``thr_val`` on val.

    Returns ``(fitted_clf, val_info)`` where ``val_info`` contains ``val_AUROC``,
    ``val_D_EER_pct``, ``thr_val``, and ``best_C`` (``None`` for non-parametric k-NN).
    """
    if isinstance(clf, LinearProbeClassifier):
        clf.fit(X_train, y_train, X_val=X_val, y_val=y_val)
    else:
        clf.fit(X_train, y_train)

    val_scores = clf.predict_scores(X_val)
    val_eer_pct, thr_val = calibrate_eer_threshold(y_val, val_scores)
    val_metrics = compute_detection_metrics(y_val, val_scores, threshold=thr_val)

    best_c_val = getattr(clf, "best_C", None)
    val_info: dict[str, Any] = {
        "val_AUROC": float(val_metrics["AUROC"]),
        "val_D_EER_pct": float(val_eer_pct),
        "thr_val": float(thr_val),
        "best_C": float(best_c_val) if best_c_val is not None else None,
    }
    return clf, val_info


def evaluate_fitted_classifier(
    clf: CosineKNNClassifier | LinearProbeClassifier | Any,
    val_info: dict[str, Any],
    X_test: np.ndarray,
    y_test: Sequence[int] | np.ndarray,
) -> dict[str, Any]:
    """Score an unseen test split using a pre-fitted classifier and its frozen ``thr_val``."""
    test_scores = clf.predict_scores(X_test)
    thr_val = float(val_info["thr_val"])
    metrics = compute_detection_metrics(y_test, test_scores, threshold=thr_val)
    return {
        "AUROC": float(metrics["AUROC"]),
        "AP": float(metrics["AP"]),
        "D_EER_pct": float(metrics["D_EER_pct"]),
        "Err_pct": float(metrics["Err_pct"]),
        "FPR_pct": float(metrics["FPR_pct"]),
        "FNR_pct": float(metrics["FNR_pct"]),
        "BPCER_pct": float(metrics["BPCER_pct"]),
        "APCER_pct": float(metrics["APCER_pct"]),
        "Acc_pct": float(metrics["Acc_pct"]),
        "Balanced_Acc_pct": float(metrics["Balanced_Acc_pct"]),
        "val_AUROC": float(val_info["val_AUROC"]),
        "val_D_EER_pct": float(val_info["val_D_EER_pct"]),
        "thr_val": thr_val,
        "best_C": val_info.get("best_C", None),
    }


def evaluate_classifier_on_fold(
    clf: CosineKNNClassifier | LinearProbeClassifier | Any,
    X_train: np.ndarray,
    y_train: Sequence[int] | np.ndarray,
    X_val: np.ndarray,
    y_val: Sequence[int] | np.ndarray,
    X_test: np.ndarray,
    y_test: Sequence[int] | np.ndarray,
) -> dict[str, Any]:
    """Fit ``clf`` on train, calibrate ``thr_val`` strictly on val, and evaluate on test."""
    fitted_clf, val_info = fit_and_calibrate_classifier(
        clf=clf,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
    )
    return evaluate_fitted_classifier(
        clf=fitted_clf,
        val_info=val_info,
        X_test=X_test,
        y_test=y_test,
    )


# ==============================================================================
# 5. Standalone CLI (Synthetic 1024-d Demo or Quick Cached-Feature Run)
# ==============================================================================


def _parse_int_list(raw: str) -> list[int]:
    vals = [int(tok.strip()) for tok in raw.split(",") if tok.strip()]
    if not vals:
        raise ValueError(f"Expected comma-separated integers, got '{raw}'.")
    return vals


def _parse_float_list(raw: str) -> list[float]:
    vals = [float(tok.strip()) for tok in raw.split(",") if tok.strip()]
    if not vals:
        raise ValueError(f"Expected comma-separated floats, got '{raw}'.")
    return vals


def _run_synthetic_demo(
    k_values: Sequence[int],
    scoring_mode: Literal["class_margin", "global_vote"],
    c_grid: Sequence[float],
    seed: int,
) -> None:
    """Run a fast 1024-d synthetic hypersphere benchmark so Step 2.3 works standalone."""
    rng = np.random.default_rng(seed)
    dim = 1024
    # Shared signal direction + small domain shift across train/val/test to mimic cross-generator eval.
    signal = rng.standard_normal(dim).astype(np.float32)
    signal /= np.linalg.norm(signal)

    def _make_split(n_per_class: int, shift_scale: float) -> tuple[np.ndarray, np.ndarray]:
        shift = rng.standard_normal(dim).astype(np.float32)
        shift /= np.linalg.norm(shift)
        noise_real = rng.standard_normal((n_per_class, dim)).astype(np.float32) * 0.28
        noise_fake = rng.standard_normal((n_per_class, dim)).astype(np.float32) * 0.28
        x_real = noise_real - 0.35 * signal + shift_scale * shift
        x_fake = noise_fake + 0.35 * signal + shift_scale * shift
        X = l2_normalize_numpy(np.vstack([x_real, x_fake]))
        y = np.concatenate(
            [np.zeros(n_per_class, dtype=np.int64), np.ones(n_per_class, dtype=np.int64)]
        )
        return X, y

    X_train, y_train = _make_split(120, shift_scale=0.0)
    X_val, y_val = _make_split(60, shift_scale=0.10)
    X_test, y_test = _make_split(80, shift_scale=0.15)

    print(
        f"[Step 2.3 SYNTHETIC DEMO] D={dim} | train={len(X_train)} | val={len(X_val)} | "
        f"test={len(X_test)} | scoring_mode={scoring_mode}"
    )
    print(
        f"{'Classifier':<18s} | {'AUROC':>7s} | {'AP':>7s} | {'D-EER%':>7s} | "
        f"{'Err%':>7s} | {'FPR%':>7s} | {'FNR%':>7s} | {'thr_val':>8s} | {'best_C':>7s}"
    )
    print("-" * 97)

    classifiers: list[tuple[str, Any]] = [
        (f"cosine_knn_k{k}", CosineKNNClassifier(k=k, scoring_mode=scoring_mode))
        for k in k_values
    ]
    classifiers.append(
        ("linear_probe", LinearProbeClassifier(c_grid=c_grid, max_iter=1000, seed=seed))
    )

    for name, clf in classifiers:
        m = evaluate_classifier_on_fold(clf, X_train, y_train, X_val, y_val, X_test, y_test)
        best_c_str = f"{m['best_C']:.3g}" if m["best_C"] is not None else "-"
        print(
            f"{name:<18s} | {m['AUROC']:7.4f} | {m['AP']:7.4f} | {m['D_EER_pct']:7.2f} | "
            f"{m['Err_pct']:7.2f} | {m['FPR_pct']:7.2f} | {m['FNR_pct']:7.2f} | "
            f"{m['thr_val']:8.4f} | {best_c_str:>7s}"
        )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 2.3: Ojha Cosine k-NN & Linear Probe classifiers on frozen ViT features."
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Optional Step 1 manifest CSV (if omitted, runs standalone synthetic 1024-d demo).",
    )
    parser.add_argument(
        "--features",
        default=None,
        help="Optional Step 2.2 cached .npy feature file aligned with --manifest.",
    )
    parser.add_argument(
        "--k-values",
        default="1,3,5,9",
        help="Comma-separated k values for Cosine k-NN (default: 1,3,5,9).",
    )
    parser.add_argument(
        "--scoring-mode",
        choices=["class_margin", "global_vote"],
        default="class_margin",
        help="Cosine k-NN scoring mode (default: class_margin).",
    )
    parser.add_argument(
        "--c-grid",
        default="0.01,0.1,1.0,10.0,100.0",
        help="Comma-separated regularization grid for Linear Probe (default: 0.01,0.1,1.0,10.0,100.0).",
    )
    parser.add_argument(
        "--protocol",
        choices=["one_to_five", "nested_loao", "cross_family"],
        default="nested_loao",
        help="Protocol when evaluating cached --manifest/--features (default: nested_loao).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    k_values = _parse_int_list(args.k_values)
    c_grid = _parse_float_list(args.c_grid)

    if not args.manifest or not args.features:
        _run_synthetic_demo(
            k_values=k_values,
            scoring_mode=args.scoring_mode,
            c_grid=c_grid,
            seed=args.seed,
        )
        return

    from deepfake_gen.step01_data_preparation.s01_build_zero_leakage_manifest_and_protocols import (
        get_fold_masks,
        get_protocol_folds,
        load_manifest,
    )
    from deepfake_gen.step02_ojha_baselines.s02_extract_frozen_vit_features import (
        load_cached_features,
    )

    df = load_manifest(args.manifest)
    feat_path = Path(args.features)
    meta_candidate = feat_path.with_name(feat_path.name.replace("_feats.npy", "_meta.json"))
    feats, _ = load_cached_features(
        feat_path,
        meta_path=meta_candidate if meta_candidate.is_file() else None,
    )
    if len(feats) != len(df):
        raise ValueError(
            f"Feature matrix rows ({len(feats)}) do not match manifest rows ({len(df)})."
        )

    y_all = df["label"].to_numpy(dtype=np.int64)
    folds = get_protocol_folds(args.protocol)
    print(
        f"[Step 2.3] Evaluating {len(folds)} fold(s) of protocol '{args.protocol}' on "
        f"{feat_path.name} ({feats.shape})"
    )
    print(
        f"{'Classifier':<18s} | {'Mean AUROC':>10s} | {'Mean AP':>8s} | {'Mean D-EER%':>11s} | "
        f"{'Mean Err%':>9s} | {'Mean FPR%':>9s} | {'Mean FNR%':>9s}"
    )
    print("-" * 92)

    clf_specs: list[tuple[str, Any]] = [
        (
            f"cosine_knn_k{k}",
            lambda k=k: CosineKNNClassifier(k=k, scoring_mode=args.scoring_mode),
        )
        for k in k_values
    ]
    clf_specs.append(
        (
            "linear_probe",
            lambda: LinearProbeClassifier(c_grid=c_grid, max_iter=1000, seed=args.seed),
        )
    )

    for clf_name, factory in clf_specs:
        rows = []
        for fold in folds:
            masks = get_fold_masks(df, fold, real_policy="matched_attack")
            m = evaluate_classifier_on_fold(
                clf=factory(),
                X_train=feats[masks["train"]],
                y_train=y_all[masks["train"]],
                X_val=feats[masks["val"]],
                y_val=y_all[masks["val"]],
                X_test=feats[masks["test"]],
                y_test=y_all[masks["test"]],
            )
            rows.append(m)
        mean_auroc = float(np.mean([r["AUROC"] for r in rows]))
        mean_ap = float(np.mean([r["AP"] for r in rows]))
        mean_eer = float(np.mean([r["D_EER_pct"] for r in rows]))
        mean_err = float(np.mean([r["Err_pct"] for r in rows]))
        mean_fpr = float(np.mean([r["FPR_pct"] for r in rows]))
        mean_fnr = float(np.mean([r["FNR_pct"] for r in rows]))
        print(
            f"{clf_name:<18s} | {mean_auroc:10.4f} | {mean_ap:8.4f} | {mean_eer:11.2f} | "
            f"{mean_err:9.2f} | {mean_fpr:9.2f} | {mean_fnr:9.2f}"
        )


if __name__ == "__main__":
    main()
