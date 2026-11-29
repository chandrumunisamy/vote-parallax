"""Standardise, clip to +/-10, dual PCA to k dimensions, fitted on training rows only (task T08).

One pipeline for every rung (plan/02_experiment_matrix.md §1, plan/03_architecture.md §5):

    Z  = clip((X - mu) / (sd + eps), -10, 10)      mu, sd from the training rows
    if Z has more than k columns:
        Zc = Z - mean(Z)                           centre (training mean)
        w, U = eigh(Zc Zc^T)                       n x n Gram matrix, cheap when n << D
        keep the k largest eigenpairs; flip each column of U so its largest-magnitude entry is positive
        components = Zc^T U_k / sqrt(w_k)          D x k, orthonormal columns (the top right singular vectors)
        output = (Z - mean(Z)) @ components        the usual PCA scores, not whitened

The Gram-matrix route gives the same projections as an SVD of Zc but is deterministic and fast for
n = 1,000 rows and D = 4,096 columns.

Optional ``whiten`` (control X10 only; off everywhere else): divide every PCA score by its training-row
standard deviation, so each kept component has unit variance on the training rows like a standardised
L2 column. Without it the first components keep their eigenvalue scale and the shared L2 penalty
shrinks them less than the unit-variance label-confidence columns.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Prep:
    """Everything needed to apply the fitted preprocessing to new rows."""

    mu: np.ndarray                     # (D,) training mean of raw X
    sd: np.ndarray                     # (D,) training standard deviation of raw X (ddof = 0)
    center: np.ndarray | None          # (D,) training mean of Z; None when no PCA
    components: np.ndarray | None      # (D, k); None when no PCA
    clip: float
    eps: float
    post_sd: np.ndarray | None = None  # (k,) training sd of the PCA scores when whitened; else None

    @property
    def out_dim(self) -> int:
        return len(self.mu) if self.components is None else self.components.shape[1]


def _standardise(X: np.ndarray, mu: np.ndarray, sd: np.ndarray, clip: float, eps: float) -> np.ndarray:
    return np.clip((X - mu) / (sd + eps), -clip, clip)


def fit(X_train: np.ndarray, k: int = 64, clip: float = 10.0, eps: float = 1e-6, whiten: bool = False) -> Prep:
    """Fit standardisation (and PCA if the block is wider than k) on training rows only."""
    X = np.asarray(X_train, dtype=np.float64)
    if X.ndim != 2 or len(X) < 2:
        raise ValueError(f"expected a 2-D array with at least two rows, got {X.shape}")
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    Z = _standardise(X, mu, sd, clip, eps)
    if Z.shape[1] <= k:
        return Prep(mu, sd, None, None, clip, eps)
    center = Z.mean(axis=0)
    Zc = Z - center
    w, U = np.linalg.eigh(Zc @ Zc.T)                  # ascending eigenvalues
    top = np.argsort(w)[::-1][:k]
    w_k, U_k = w[top], U[:, top]
    if (w_k <= 1e-12).any():
        raise ValueError(f"fewer than k={k} non-zero principal components (rank too low)")
    signs = np.sign(U_k[np.abs(U_k).argmax(axis=0), np.arange(k)])
    U_k = U_k * signs
    components = (Zc.T @ U_k) / np.sqrt(w_k)
    post_sd = None
    if whiten:
        post_sd = (Zc @ components).std(axis=0)       # equals sqrt(w_k / n) up to rounding
    return Prep(mu, sd, center, components, clip, eps, post_sd)


def transform(prep: Prep, X: np.ndarray) -> np.ndarray:
    """Apply a fitted ``Prep`` to any rows (training or held-out). Returns float64 (N, out_dim)."""
    Z = _standardise(np.asarray(X, dtype=np.float64), prep.mu, prep.sd, prep.clip, prep.eps)
    if prep.components is None:
        return Z
    scores = (Z - prep.center) @ prep.components
    return scores if prep.post_sd is None else scores / prep.post_sd
