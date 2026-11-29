"""Paired comparison of two readers (plan/02_experiment_matrix.md §2, plan/01_scope_and_protocol.md §4-6).

Convention: d_i = loss_i(reader 1) - loss_i(reader 2). Lower loss is better, so Delta = mean(d) > 0
means reader 2 is better.

* Test: two-sided sign-flip permutation, B = 20,000, p = (1 + #{|mean(s*d)| >= |mean(d)|}) / (B + 1).
* Interval: premise-cluster bootstrap, 10,000 resamples of premises with all their items, percentile
  95% (and 90% for equivalence).
* Repeated cross-fitting: average each item's loss over the repeats first, then pair and test.
* Holm adjustment over a family; TOST equivalence against a margin (default +/-0.004 bits).

Random streams: the bootstrap uses ``np.random.default_rng(seed)``; the sign flips use
``np.random.default_rng([seed, 1])`` so the two are independent. With every item its own cluster the
bootstrap is draw-for-draw identical to the audit's item bootstrap (``audit/checks2.py``), which the
tests use as a reproduction check.
"""
from __future__ import annotations

from typing import Any

import numpy as np

PERM_CHUNK = 2000


def average_repeats(losses: np.ndarray) -> np.ndarray:
    """(R, N) per-repeat losses -> (N,) per-item mean over repeats. A 1-D input is returned unchanged."""
    losses = np.asarray(losses, dtype=np.float64)
    if losses.ndim == 1:
        return losses
    if losses.ndim != 2:
        raise ValueError("expected (repeats, items)")
    return losses.mean(axis=0)


def _cluster_index(cluster_ids: Any, n: int) -> np.ndarray:
    if cluster_ids is None:
        return np.arange(n)
    ids = np.asarray(cluster_ids)
    if ids.shape != (n,):
        raise ValueError(f"cluster_ids must have length {n}")
    _, idx = np.unique(ids, return_inverse=True)
    return idx


def sign_flip_p(d: np.ndarray, B: int = 20000, seed: int = 2026) -> float:
    """Two-sided paired sign-flip permutation p-value with the +1 correction."""
    d = np.asarray(d, dtype=np.float64)
    n = len(d)
    observed = abs(d.mean())
    rng = np.random.default_rng([seed, 1])
    signs = rng.integers(0, 2, size=(B, n), dtype=np.int8)
    hits = 0
    for start in range(0, B, PERM_CHUNK):
        block = signs[start:start + PERM_CHUNK].astype(np.float64) * 2.0 - 1.0
        null_means = block @ d / n
        hits += int((np.abs(null_means) >= observed - 1e-15).sum())
    return (1 + hits) / (B + 1)


def cluster_bootstrap_means(d: np.ndarray, cluster_ids: Any = None, n_boot: int = 10000,
                            seed: int = 2026) -> np.ndarray:
    """Bootstrap distribution of mean(d), resampling whole clusters (premises) with replacement.

    Each resample draws K cluster indices (K = number of clusters) and takes the mean over all items
    of the drawn clusters (a cluster drawn twice counts twice).
    """
    d = np.asarray(d, dtype=np.float64)
    idx = _cluster_index(cluster_ids, len(d))
    k = int(idx.max()) + 1
    sums = np.bincount(idx, weights=d, minlength=k)
    sizes = np.bincount(idx, minlength=k).astype(np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, k, (n_boot, k))
    return sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)


def paired(d: np.ndarray, cluster_ids: Any = None, B: int = 20000, n_boot: int = 10000,
           seed: int = 2026) -> dict[str, Any]:
    """Delta, 95% and 90% premise-cluster bootstrap intervals, and the two-sided sign-flip p-value."""
    d = np.asarray(d, dtype=np.float64)
    if d.ndim != 1 or len(d) < 2:
        raise ValueError("d must be a 1-D array of per-item differences")
    boots = cluster_bootstrap_means(d, cluster_ids, n_boot, seed)
    return {
        "delta": float(d.mean()),
        "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "ci90": [float(np.percentile(boots, 5.0)), float(np.percentile(boots, 95.0))],
        "p": sign_flip_p(d, B, seed),
        "n_items": int(len(d)),
        "n_clusters": int(_cluster_index(cluster_ids, len(d)).max()) + 1,
    }


def holm(p: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values for a family {name: raw p}."""
    names = sorted(p, key=lambda k: (p[k], k))
    m = len(names)
    out: dict[str, float] = {}
    running = 0.0
    for i, name in enumerate(names):
        adj = min(1.0, (m - i) * p[name])
        running = max(running, adj)                 # adjusted p-values never decrease
        out[name] = running
    return out


def tost(ci90: list[float] | tuple[float, float], margin: float = 0.004) -> bool:
    """Equivalence at alpha 0.05 by two one-sided tests: the 90% interval lies inside (-margin, +margin)."""
    lo, hi = float(ci90[0]), float(ci90[1])
    return -margin < lo and hi < margin
