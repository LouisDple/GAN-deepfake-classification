"""Shared cross-generator detection metrics (AUROC, AP, D-EER, APCER/BPCER, fixed-val-threshold errors).

Used consistently across Step 2 (Ojha UniversalFakeDetect baselines), Step 3 (GenD LN-Tuning),
Step 4 (Paired FFHQ & Ensembles), and Step 5 (Final 6x6 Scoreboard & Degradation Curves).

Evaluation Discipline
---------------------
- Threshold-free metrics: ``AUROC``, ``AP`` (Average Precision), ``D_EER_pct`` (Detection EER in %).
- Fixed-threshold metrics: ``Err_pct``, ``FPR_pct`` (``BPCER_pct``), ``FNR_pct`` (``APCER_pct``),
  ``Acc_pct``, ``Balanced_Acc_pct``.
- **Strict calibration rule:** Always calibrate ``threshold`` on a **held-out unseen validation
  generator** via ``calibrate_eer_threshold(y_val, val_scores)`` and pass that frozen threshold
  when evaluating on the unseen test generator—never tune thresholds on test!
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def _validate_binary_inputs(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true, dtype=np.int64).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    if len(y) != len(s):
        raise ValueError(f"y_true ({len(y)}) and scores ({len(s)}) must have the same length.")
    if len(y) == 0:
        raise ValueError("y_true and scores must be non-empty.")
    uniq = set(np.unique(y).tolist())
    if not uniq.issubset({0, 1}) or len(uniq) < 2:
        raise ValueError(
            f"Binary classification metrics require both classes {{0, 1}}, got {sorted(uniq)}."
        )
    if not np.all(np.isfinite(s)):
        raise ValueError("scores contain NaN or infinite values.")
    return y, s


def calibrate_eer_threshold(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
) -> tuple[float, float]:
    """Compute exact Detection Equal Error Rate (in %) and its decision threshold.

    Returns ``(eer_pct, threshold)`` where ``threshold`` minimizes ``|FPR - FNR|``.
    Call this strictly on the held-out **validation generator** split, then pass the
    returned ``threshold`` into ``compute_detection_metrics`` on the unseen test generator.
    """
    y, s = _validate_binary_inputs(y_true, scores)
    fpr, tpr, thresholds = roc_curve(y, s, pos_label=1)
    fnr = 1.0 - tpr
    diff = np.abs(fpr - fnr)
    best_idx = int(np.argmin(diff))
    eer = 0.5 * float(fpr[best_idx] + fnr[best_idx])
    thr = float(thresholds[best_idx])
    # Guard against sklearn's +inf sentinel threshold when best_idx == 0.
    if not np.isfinite(thr):
        thr = float(np.max(s) + 1e-6) if thr > 0 else float(np.min(s) - 1e-6)
    return eer * 100.0, thr


def compute_detection_metrics(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    threshold: float | None = None,
) -> dict[str, float]:
    """Compute mandatory cross-generator detection metrics.

    Args:
        y_true: Binary labels (``0`` = real / bona fide, ``1`` = fake / attack).
        scores: Continuous higher-is-fake decision scores (logits, probabilities, or cosine margins).
        threshold: Fixed decision threshold calibrated on the **held-out validation generator**.
            If ``None``, falls back to the EER threshold computed on ``(y_true, scores)``.

    Returns:
        Dict containing ``AUROC``, ``AP``, ``D_EER_pct``, ``threshold``, ``Err_pct``,
        ``FPR_pct``, ``FNR_pct``, ``BPCER_pct``, ``APCER_pct``, ``Acc_pct``, ``Balanced_Acc_pct``.
    """
    y, s = _validate_binary_inputs(y_true, scores)

    auroc = float(roc_auc_score(y, s))
    ap = float(average_precision_score(y, s))
    eer_pct, self_thr = calibrate_eer_threshold(y, s)
    thr = float(self_thr if threshold is None else threshold)

    preds = (s >= thr).astype(np.int64)
    real_mask = y == 0
    fake_mask = y == 1

    fpr = float(np.mean(preds[real_mask] == 1))  # Reals misclassified as fake (BPCER)
    fnr = float(np.mean(preds[fake_mask] == 0))  # Fakes missed as real (APCER)
    err = float(np.mean(preds != y))
    acc = 1.0 - err
    bal_acc = 1.0 - 0.5 * (fpr + fnr)

    return {
        "AUROC": auroc,
        "AP": ap,
        "D_EER_pct": eer_pct,
        "threshold": thr,
        "Err_pct": err * 100.0,
        "FPR_pct": fpr * 100.0,
        "FNR_pct": fnr * 100.0,
        "BPCER_pct": fpr * 100.0,
        "APCER_pct": fnr * 100.0,
        "Acc_pct": acc * 100.0,
        "Balanced_Acc_pct": bal_acc * 100.0,
    }


def summarize_metric_rows(
    rows: Sequence[dict[str, Any]],
    keys: Sequence[str] = ("AUROC", "AP", "D_EER_pct", "Err_pct", "FPR_pct", "FNR_pct"),
) -> dict[str, float]:
    """Compute mean and standard deviation across a list of metric dicts."""
    if not rows:
        return {}
    out: dict[str, float] = {}
    for k in keys:
        vals = np.array([float(r[k]) for r in rows if k in r], dtype=np.float64)
        if len(vals) == 0:
            continue
        out[f"{k}_mean"] = float(vals.mean())
        out[f"{k}_std"] = float(vals.std())
    return out
