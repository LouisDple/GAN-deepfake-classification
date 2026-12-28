"""Step 3.1 — GenD Hyperspherical Regularization Losses (CE + Alignment + Uniformity).

================================================================================
PURPOSE IN THE CROSS-GENERATOR PIPELINE (STEP 3)
================================================================================
Implements the composite GenD training objective (Yermakov et al., 2025; building
on Wang & Isola, ICML 2020) that shapes the unit hypersphere of L2-normalized
1024-d ViT-L/14 CLS embeddings so unseen deepfake generators separate cleanly
from real faces instead of collapsing onto training-generator shortcuts:

    L_GenD = L_CE + alpha_align * L_align + beta_uniform * L_uniform

  - Default weights: ``alpha_align = 0.1``, ``beta_uniform = 0.5``, ``uniform_t = 2.0``.
  - ``L_align`` (same-class cohesion):
        mean_{y_i == y_j, i != j} ||z_i - z_j||_2^2
    Safely returns ``0.0`` (with zero gradient and zero NaN) when no same-class
    pairs exist in the batch (e.g., ``B < 2`` or 1 real + 1 fake).
  - ``L_uniform`` (hyperspherical dispersion via Gaussian potential):
        log(mean_{i != j} exp(-t * ||z_i - z_j||_2^2))
    Computed stably as ``logsumexp(-t * d^2) - log(N_offdiag)``, safely returning
    ``0.0`` when ``B < 2``.
  - **Strict float32 distance precision:** Pairwise squared Euclidean distances
    are ALWAYS upcast and computed in ``float32`` (never ``bfloat16``/``float16``)
    to prevent precision collapse and gradient NaNs under mixed-precision training
    on Colab Pro L4 / A100 / T4 GPUs.

================================================================================
WHERE TO RUN (LOCAL CPU vs. GOOGLE COLAB PRO)
================================================================================
- **LOCAL LINUX CPU (no PyTorch required):** Pure-NumPy reference functions and
  ``GenDLoss`` run cleanly with zero GPU and zero torch dependency for unit tests
  and local self-checks.
- **GOOGLE COLAB PRO (L4 / A100 / T4 GPU):** When PyTorch is installed
  (``HAS_TORCH = True``), ``GenDLoss`` is a native ``nn.Module`` supporting full
  autograd under ``bfloat16`` / ``float16`` autocast while keeping distance math
  strictly in ``float32``.

================================================================================
HOW TO EXECUTE IN YOUR UBUNTU TERMINAL (SIMPLE COMMANDS)
================================================================================
Run ``source .venv/bin/activate`` once in your terminal, then:

1. Fast self-check on normal & edge-case batches (works locally without torch):
     python3 src/deepfake_gen/step03_gend_training/s01_gend_hyperspherical_losses.py --batch-size 16 --seed 42

2. Run as a module with strict warning checks:
     python3 -W error -m deepfake_gen.step03_gend_training.s01_gend_hyperspherical_losses --seed 42

================================================================================
CLI OPTIONS
================================================================================
  --batch-size INT      Synthetic batch size for normal-batch self-check (default: 16)
  --seed INT            Deterministic random seed for self-check (default: 42)
"""

from __future__ import annotations

import argparse
import contextlib
import math
from typing import Any

import numpy as np

try:
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

_BaseModule: type = nn.Module if HAS_TORCH else object

# Threshold below which direct O(B^2 D) pairwise differences are used (exact for
# tiny separations with no Gram cancellation); larger batches use O(B^2) Gram form.
_DIRECT_PAIRWISE_MAX_BATCH = 256


# ==============================================================================
# 1. Pure-NumPy Float32 Loss Implementations (CPU Tests & Reference Math)
# ==============================================================================


def _validate_loss_hyperparams(
    alpha_align: float,
    beta_uniform: float,
    uniform_t: float,
) -> None:
    if alpha_align < 0.0:
        raise ValueError(f"alpha_align must be >= 0.0, got {alpha_align}.")
    if beta_uniform < 0.0:
        raise ValueError(f"beta_uniform must be >= 0.0, got {beta_uniform}.")
    if uniform_t <= 0.0:
        raise ValueError(f"uniform_t must be > 0.0, got {uniform_t}.")


def _pairwise_sq_dists_numpy(embeddings: np.ndarray) -> np.ndarray:
    """Compute pairwise squared Euclidean distances strictly in float32."""
    z = np.asarray(embeddings, dtype=np.float32)
    if z.ndim != 2:
        raise ValueError(f"Expected 2D embeddings (B, D), got shape {z.shape}.")
    batch_size = z.shape[0]
    if batch_size == 0:
        return np.empty((0, 0), dtype=np.float32)
    if batch_size <= _DIRECT_PAIRWISE_MAX_BATCH:
        diff = z[:, None, :] - z[None, :, :]
        return np.sum(diff * diff, axis=-1, dtype=np.float32)
    sq_norms = np.sum(z * z, axis=-1, keepdims=True, dtype=np.float32)
    sq_dists = sq_norms + sq_norms.T - np.float32(2.0) * (z @ z.T)
    return np.maximum(sq_dists, np.float32(0.0))


def compute_cross_entropy_numpy(logits: np.ndarray, labels: np.ndarray) -> float:
    """Compute numerically stable mean cross-entropy loss in float32/float64."""
    logits_f32 = np.asarray(logits, dtype=np.float32)
    labels_i64 = np.asarray(labels, dtype=np.int64)
    if logits_f32.ndim != 2:
        raise ValueError(f"Expected 2D logits (B, C), got shape {logits_f32.shape}.")
    if labels_i64.ndim != 1 or labels_i64.shape[0] != logits_f32.shape[0]:
        raise ValueError(
            f"Labels shape {labels_i64.shape} incompatible with logits shape {logits_f32.shape}."
        )
    batch_size, num_classes = logits_f32.shape
    if batch_size == 0:
        return 0.0
    if np.any((labels_i64 < 0) | (labels_i64 >= num_classes)):
        raise ValueError(
            f"Labels out of bounds for num_classes={num_classes}: "
            f"min={int(labels_i64.min())}, max={int(labels_i64.max())}."
        )

    logits_f64 = logits_f32.astype(np.float64)
    shifted = logits_f64 - np.max(logits_f64, axis=-1, keepdims=True)
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=-1))
    target_logits = shifted[np.arange(batch_size), labels_i64]
    nll = log_sum_exp - target_logits
    return float(np.mean(nll))


def compute_alignment_loss_numpy(embeddings: np.ndarray, labels: np.ndarray) -> float:
    """Compute ``L_align = mean_{y_i == y_j, i != j} ||z_i - z_j||_2^2`` in float32.

    Safely returns ``0.0`` when ``B < 2`` or when no same-class pairs exist.
    """
    z = np.asarray(embeddings, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)
    if z.ndim != 2:
        raise ValueError(f"Expected 2D embeddings (B, D), got shape {z.shape}.")
    if y.ndim != 1 or y.shape[0] != z.shape[0]:
        raise ValueError(f"Labels shape {y.shape} incompatible with embeddings shape {z.shape}.")

    batch_size = z.shape[0]
    if batch_size < 2:
        return 0.0

    sq_dists = _pairwise_sq_dists_numpy(z)
    off_diag = ~np.eye(batch_size, dtype=bool)
    same_class_mask = (y[:, None] == y[None, :]) & off_diag
    if not np.any(same_class_mask):
        return 0.0
    return float(np.mean(sq_dists[same_class_mask], dtype=np.float64))


def compute_uniformity_loss_numpy(
    embeddings: np.ndarray,
    uniform_t: float = 2.0,
) -> float:
    """Compute ``L_uniform = log(mean_{i != j} exp(-t * ||z_i - z_j||_2^2))`` in float32.

    Uses ``logsumexp - log(N_offdiag)`` for numerical stability and safely returns
    ``0.0`` when ``B < 2``.
    """
    if uniform_t <= 0.0:
        raise ValueError(f"uniform_t must be > 0.0, got {uniform_t}.")
    z = np.asarray(embeddings, dtype=np.float32)
    if z.ndim != 2:
        raise ValueError(f"Expected 2D embeddings (B, D), got shape {z.shape}.")

    batch_size = z.shape[0]
    if batch_size < 2:
        return 0.0

    sq_dists = _pairwise_sq_dists_numpy(z)
    off_diag = ~np.eye(batch_size, dtype=bool)
    off_diag_sq_dists = sq_dists[off_diag]
    n_offdiag = int(off_diag_sq_dists.size)

    neg_t_dist = (-np.float32(uniform_t) * off_diag_sq_dists).astype(np.float64)
    max_val = float(np.max(neg_t_dist))
    lse = max_val + math.log(float(np.sum(np.exp(neg_t_dist - max_val))))
    return float(lse - math.log(float(n_offdiag)))


def compute_gend_loss_numpy(
    logits: np.ndarray,
    embeddings: np.ndarray,
    labels: np.ndarray,
    alpha_align: float = 0.1,
    beta_uniform: float = 0.5,
    uniform_t: float = 2.0,
) -> tuple[float, dict[str, float]]:
    """Compute composite GenD loss ``CE + alpha_align * L_align + beta_uniform * L_uniform``."""
    _validate_loss_hyperparams(alpha_align, beta_uniform, uniform_t)
    ce = compute_cross_entropy_numpy(logits, labels)
    align = compute_alignment_loss_numpy(embeddings, labels)
    uniform = compute_uniformity_loss_numpy(embeddings, uniform_t=uniform_t)
    total = float(ce + float(alpha_align) * align + float(beta_uniform) * uniform)
    breakdown = {
        "ce": float(ce),
        "align": float(align),
        "uniform": float(uniform),
        "total": total,
    }
    return total, breakdown


# ==============================================================================
# 2. Hyperspherical SLERP Latent Augmentation (Yermakov et al., 2025 Sec. 3.6)
# ==============================================================================


def apply_hyperspherical_slerp_numpy(
    embeddings: np.ndarray,
    labels: np.ndarray,
    p: float = 0.5,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Spherical linear interpolation (SLERP) between same-class L2 embeddings (NumPy).

    Implements ``slerp(z_i, z_j; t) = (sin((1-t)*theta)/sin(theta)) z_i + (sin(t*theta)/sin(theta)) z_j``
    with linear fallback when ``theta < 1e-4`` and unit-sphere re-normalization.
    """
    z = np.asarray(embeddings, dtype=np.float32).copy()
    y = np.asarray(labels, dtype=np.int64).ravel()
    if z.ndim != 2 or len(z) < 2 or p <= 0.0:
        return z
    gen = rng if rng is not None else np.random.default_rng()
    out = z.copy()
    for cls_val in np.unique(y):
        idxs = np.flatnonzero(y == cls_val)
        if len(idxs) < 2:
            continue
        partners = idxs[gen.permutation(len(idxs))]
        # Avoid trivial self-pairs where possible
        same = partners == idxs
        if np.any(same):
            partners = np.roll(idxs, 1)
        do_mix = gen.random(len(idxs)) < float(p)
        if not np.any(do_mix):
            continue
        a_idx = idxs[do_mix]
        b_idx = partners[do_mix]
        za = z[a_idx].astype(np.float64)
        zb = z[b_idx].astype(np.float64)
        dot = np.clip(np.sum(za * zb, axis=-1, keepdims=True), -1.0 + 1e-6, 1.0 - 1e-6)
        theta = np.arccos(dot)
        sin_theta = np.sin(theta)
        t = gen.uniform(0.0, 1.0, size=(len(a_idx), 1))
        near_collinear = sin_theta < 1e-4
        w0 = np.where(near_collinear, 1.0 - t, np.sin((1.0 - t) * theta) / np.where(near_collinear, 1.0, sin_theta))
        w1 = np.where(near_collinear, t, np.sin(t * theta) / np.where(near_collinear, 1.0, sin_theta))
        mixed = w0 * za + w1 * zb
        norms = np.maximum(np.linalg.norm(mixed, axis=-1, keepdims=True), 1e-12)
        out[a_idx] = (mixed / norms).astype(np.float32)
    return out


def apply_hyperspherical_slerp_torch(
    embeddings: Any,
    labels: Any,
    p: float = 0.5,
) -> Any:
    """Differentiable same-class SLERP augmentation on the unit hypersphere (PyTorch float32).

    Directly implements Yermakov et al. (2025, Sec. 3.6 Eq. 1): fills the hyperspherical
    manifold between known-generator clusters to improve unseen-generator transfer.
    """
    if (not HAS_TORCH) or embeddings.ndim != 2 or int(embeddings.shape[0]) < 2 or p <= 0.0:
        return embeddings
    dev = embeddings.device
    z32 = embeddings.float()
    y = labels.long().view(-1)
    n = int(z32.shape[0])

    # Sample a same-class partner index j for each sample i in the mini-batch.
    partner_idx = torch.arange(n, device=dev)
    has_partner = torch.zeros(n, dtype=torch.bool, device=dev)
    for cls_val in (0, 1):
        idxs = torch.nonzero(y == cls_val, as_tuple=False).view(-1)
        m = int(idxs.numel())
        if m >= 2:
            perm = idxs[torch.randperm(m, device=dev)]
            # Guarantee non-trivial partner by rolling by 1 wherever perm == idxs
            rolled = torch.roll(idxs, shifts=1, dims=0)
            chosen = torch.where(perm == idxs, rolled, perm)
            partner_idx[idxs] = chosen
            has_partner[idxs] = True

    mix_mask = has_partner & (torch.rand(n, device=dev) < float(p))
    if not bool(mix_mask.any().item()):
        return z32

    za = z32
    zb = z32[partner_idx]
    dot = (za * zb).sum(dim=-1, keepdim=True).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    theta = torch.acos(dot)
    sin_theta = torch.sin(theta)
    t = torch.rand((n, 1), device=dev, dtype=torch.float32)

    near_collinear = sin_theta < 1e-4
    safe_sin = torch.where(near_collinear, torch.ones_like(sin_theta), sin_theta)
    w0 = torch.where(near_collinear, 1.0 - t, torch.sin((1.0 - t) * theta) / safe_sin)
    w1 = torch.where(near_collinear, t, torch.sin(t * theta) / safe_sin)
    mixed = F.normalize(w0 * za + w1 * zb, p=2, dim=-1)
    return torch.where(mix_mask.unsqueeze(-1), mixed, z32)


# ==============================================================================
# 3. PyTorch Float32 Helpers & Dual-Backend GenDLoss Module
# ==============================================================================


def _pairwise_sq_dists_torch(z32: Any) -> Any:
    """Compute differentiable pairwise squared Euclidean distances strictly in float32.

    Avoids ``torch.cdist(...).pow(2)`` because ``cdist`` uses ``sqrt`` whose backward
    produces ``NaN`` gradients whenever ``z_i == z_j``.
    """
    batch_size = int(z32.shape[0])
    if batch_size == 0:
        return z32.new_empty((0, 0), dtype=torch.float32)
    if batch_size <= _DIRECT_PAIRWISE_MAX_BATCH:
        diff = z32.unsqueeze(1) - z32.unsqueeze(0)
        return (diff * diff).sum(dim=-1)
    sq_norms = (z32 * z32).sum(dim=-1, keepdim=True)
    sq_dists = sq_norms + sq_norms.transpose(0, 1) - 2.0 * (z32 @ z32.transpose(0, 1))
    return sq_dists.clamp_min(0.0)


class GenDLoss(_BaseModule):  # type: ignore[misc]
    """Composite GenD loss: ``L = CE + alpha_align * L_align + beta_uniform * L_uniform``.

    - Subclasses ``torch.nn.Module`` when PyTorch is installed (``HAS_TORCH=True``),
      otherwise subclasses ``object``.
    - Accepts PyTorch tensors (returning ``(loss_tensor, breakdown_dict)`` with all
      pairwise distances strictly computed in ``float32``) AND cleanly handles NumPy
      arrays (returning ``(loss_float, breakdown_dict)``).
    """

    def __init__(
        self,
        alpha_align: float = 0.1,
        beta_uniform: float = 0.5,
        uniform_t: float = 2.0,
    ) -> None:
        _validate_loss_hyperparams(alpha_align, beta_uniform, uniform_t)
        if HAS_TORCH:
            super().__init__()
        self.alpha_align = float(alpha_align)
        self.beta_uniform = float(beta_uniform)
        self.uniform_t = float(uniform_t)

    def _forward_torch(
        self,
        logits: Any,
        embeddings: Any,
        labels: Any,
    ) -> tuple[Any, dict[str, float]]:
        # Explicitly disable autocast so cross-entropy and ALL pairwise squared
        # distance ops (including large-batch matmul) execute strictly in float32.
        dev_type = embeddings.device.type if isinstance(embeddings, torch.Tensor) else "cpu"
        no_autocast = (
            torch.amp.autocast(device_type=dev_type, enabled=False)
            if dev_type in ("cuda", "cpu")
            else contextlib.nullcontext()
        )
        with no_autocast:
            logits_f32 = logits.float()
            z32 = embeddings.float()
            labels_long = labels.long()

            if logits_f32.ndim != 2:
                raise ValueError(
                    f"Expected 2D logits (B, C), got shape {tuple(logits_f32.shape)}."
                )
            if z32.ndim != 2 or z32.shape[0] != logits_f32.shape[0]:
                raise ValueError(
                    f"Embeddings shape {tuple(z32.shape)} incompatible with logits "
                    f"shape {tuple(logits_f32.shape)}."
                )
            if labels_long.ndim != 1 or labels_long.shape[0] != logits_f32.shape[0]:
                raise ValueError(
                    f"Labels shape {tuple(labels_long.shape)} incompatible with logits "
                    f"shape {tuple(logits_f32.shape)}."
                )

            batch_size = int(z32.shape[0])
            zero_anchor = z32.sum() * 0.0

            if batch_size == 0:
                zero_total = logits_f32.sum() * 0.0 + zero_anchor
                return zero_total, {"ce": 0.0, "align": 0.0, "uniform": 0.0, "total": 0.0}

            ce_loss = F.cross_entropy(logits_f32, labels_long)

            if batch_size < 2:
                align_loss = zero_anchor
                uniform_loss = zero_anchor
            else:
                sq_dists = _pairwise_sq_dists_torch(z32)
                off_diag = ~torch.eye(batch_size, dtype=torch.bool, device=z32.device)

                # L_align: mean squared distance over same-class off-diagonal pairs.
                same_class_mask = (
                    labels_long.unsqueeze(1) == labels_long.unsqueeze(0)
                ) & off_diag
                if bool(same_class_mask.any().item()):
                    align_loss = sq_dists[same_class_mask].mean()
                else:
                    align_loss = zero_anchor

                # L_uniform: log(mean_{i != j} exp(-t * ||z_i - z_j||_2^2)) via logsumexp.
                off_diag_sq_dists = sq_dists[off_diag]
                n_offdiag = int(off_diag_sq_dists.numel())
                uniform_loss = torch.logsumexp(
                    -self.uniform_t * off_diag_sq_dists, dim=0
                ) - math.log(float(n_offdiag))

            total_loss = ce_loss
            if self.alpha_align != 0.0:
                total_loss = total_loss + self.alpha_align * align_loss
            if self.beta_uniform != 0.0:
                total_loss = total_loss + self.beta_uniform * uniform_loss

            breakdown = {
                "ce": float(ce_loss.detach().item()),
                "align": float(align_loss.detach().item()),
                "uniform": float(uniform_loss.detach().item()),
                "total": float(total_loss.detach().item()),
            }
            return total_loss, breakdown

    def forward(
        self,
        logits: Any,
        embeddings: Any,
        labels: Any,
    ) -> tuple[Any, dict[str, float]]:
        """Evaluate GenD loss on either PyTorch tensors or NumPy arrays."""
        if HAS_TORCH and (
            isinstance(logits, torch.Tensor) or isinstance(embeddings, torch.Tensor)
        ):
            if not isinstance(logits, torch.Tensor):
                logits = torch.as_tensor(logits, device=embeddings.device)
            if not isinstance(embeddings, torch.Tensor):
                embeddings = torch.as_tensor(embeddings, device=logits.device)
            if not isinstance(labels, torch.Tensor):
                labels = torch.as_tensor(labels, device=logits.device)
            return self._forward_torch(logits, embeddings, labels)

        return compute_gend_loss_numpy(
            logits=np.asarray(logits),
            embeddings=np.asarray(embeddings),
            labels=np.asarray(labels),
            alpha_align=self.alpha_align,
            beta_uniform=self.beta_uniform,
            uniform_t=self.uniform_t,
        )

    if not HAS_TORCH:

        def __call__(
            self,
            logits: Any,
            embeddings: Any,
            labels: Any,
        ) -> tuple[float, dict[str, float]]:
            return self.forward(logits, embeddings, labels)


# ==============================================================================
# 3. Standalone CLI Self-Check
# ==============================================================================


def _l2_normalize_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.maximum(np.linalg.norm(arr.astype(np.float64), axis=-1, keepdims=True), 1e-12)
    return (arr.astype(np.float64) / norms).astype(np.float32)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 3.1: Self-check GenD hyperspherical losses on normal & edge-case batches."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Synthetic batch size for normal-batch verification (default: 16).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed for self-check (default: 42).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    if args.batch_size < 2:
        raise ValueError(f"--batch-size must be >= 2 for normal-batch self-check, got {args.batch_size}.")

    rng = np.random.default_rng(args.seed)
    criterion = GenDLoss(alpha_align=0.1, beta_uniform=0.5, uniform_t=2.0)

    # 1. Normal balanced batch on the 1024-d unit hypersphere.
    raw_z = rng.standard_normal((args.batch_size, 1024)).astype(np.float32)
    z_unit = _l2_normalize_rows(raw_z)
    logits = rng.standard_normal((args.batch_size, 2)).astype(np.float32)
    labels = np.array([i % 2 for i in range(args.batch_size)], dtype=np.int64)
    total, stats = criterion(logits, z_unit, labels)
    assert all(math.isfinite(v) for v in stats.values()), f"Non-finite stats: {stats}"
    expected_total = stats["ce"] + 0.1 * stats["align"] + 0.5 * stats["uniform"]
    assert math.isclose(total, expected_total, rel_tol=1e-6, abs_tol=1e-6)

    # 2. Edge cases: B=1, B=2 (1 real + 1 fake), single-class batch, collapsed vs antipodal.
    _, stats_b1 = criterion(logits[:1], z_unit[:1], labels[:1])
    assert stats_b1["align"] == 0.0 and stats_b1["uniform"] == 0.0

    _, stats_no_pos = criterion(logits[:2], z_unit[:2], np.array([0, 1], dtype=np.int64))
    assert stats_no_pos["align"] == 0.0 and math.isfinite(stats_no_pos["uniform"])

    _, stats_single_cls = criterion(logits, z_unit, np.ones(args.batch_size, dtype=np.int64))
    assert stats_single_cls["align"] > 0.0 and math.isfinite(stats_single_cls["uniform"])

    collapsed = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    antipodal = np.array([[1.0, 0.0], [-1.0, 0.0]], dtype=np.float32)
    assert compute_alignment_loss_numpy(collapsed, np.array([0, 0])) == 0.0
    assert compute_uniformity_loss_numpy(antipodal, 2.0) < compute_uniformity_loss_numpy(
        collapsed, 2.0
    )

    # 3. Optional PyTorch autograd check when torch is installed (e.g., Colab Pro).
    torch_checked = False
    if HAS_TORCH:
        logits_t = torch.tensor(logits, dtype=torch.float32, requires_grad=True)
        z_t = torch.tensor(z_unit, dtype=torch.float32, requires_grad=True)
        labels_t = torch.tensor(labels, dtype=torch.long)
        loss_t, torch_stats = criterion(logits_t, z_t, labels_t)
        loss_t.backward()
        assert logits_t.grad is not None and torch.isfinite(logits_t.grad).all()
        assert z_t.grad is not None and torch.isfinite(z_t.grad).all()
        assert math.isclose(torch_stats["total"], stats["total"], rel_tol=1e-5, abs_tol=1e-5)
        torch_checked = True

    print(
        f"[Step 3.1 OK] GenDLoss verified | batch={args.batch_size} | "
        f"ce={stats['ce']:.4f} align={stats['align']:.4f} "
        f"uniform={stats['uniform']:.4f} total={stats['total']:.4f} | "
        f"edge_cases=OK | torch_autograd={'OK' if torch_checked else 'skipped (no torch)'}"
    )


if __name__ == "__main__":
    main()
