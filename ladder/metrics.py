"""Per-item metrics between predicted distributions P and human vote shares Y (plan/02_experiment_matrix.md §2).

All functions take arrays of shape (N, 3) whose rows sum to 1 (column order e, n, c) and return one
value per item, except ``entropy_corr`` which returns a single correlation. Average per-item values
only *after* pairing two readers item by item (see ``ladder.stats``).
"""
from __future__ import annotations

import numpy as np

LN2 = float(np.log(2.0))


def _check(P: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    P = np.asarray(P, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if P.shape != Y.shape or P.ndim != 2:
        raise ValueError(f"expected two (N, K) arrays of the same shape, got {P.shape} and {Y.shape}")
    if (P < 0).any() or (Y < 0).any():
        raise ValueError("probabilities must be non-negative")
    if not (np.allclose(P.sum(1), 1.0, atol=1e-6) and np.allclose(Y.sum(1), 1.0, atol=1e-6)):
        raise ValueError("every row must sum to 1")
    return P, Y


def _kl2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Base-2 KL divergence per row with the convention 0 * log 0 = 0 (b > 0 wherever a > 0 here)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(a > 0, a * np.log2(a / b), 0.0)
    return terms.sum(axis=1)


def entropy2(P: np.ndarray) -> np.ndarray:
    """Base-2 entropy per row, in bits."""
    P = np.asarray(P, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.where(P > 0, P * np.log2(P), 0.0).sum(axis=1)


def jsd2(P: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Primary metric: base-2 Jensen-Shannon divergence per item, in bits, in [0, 1].

    JSD2(p, y) = 1/2 KL2(p || m) + 1/2 KL2(y || m),  m = (p + y) / 2.
    """
    P, Y = _check(P, Y)
    M = 0.5 * (P + Y)
    out = 0.5 * _kl2(P, M) + 0.5 * _kl2(Y, M)
    return np.clip(out, 0.0, 1.0)                 # removes -1e-17 style rounding noise


def js_distance(P: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """JS distance in natural-log units, sqrt(JSD2 * ln 2); only for comparing scale with the literature."""
    return np.sqrt(jsd2(P, Y) * LN2)


def votes_misplaced(P: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Votes out of 100 that would have to move to turn P into Y: 50 * sum |p - y|."""
    P, Y = _check(P, Y)
    return 50.0 * np.abs(P - Y).sum(axis=1)


def soft_ce(P: np.ndarray, Y: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Soft cross-entropy -sum y log p per item, natural log (the readers' training loss)."""
    P, Y = _check(P, Y)
    return -(Y * np.log(np.clip(P, eps, 1.0))).sum(axis=1)


def entropy_corr(P: np.ndarray, Y: np.ndarray) -> float:
    """Pearson correlation between predicted and human base-2 entropy over items."""
    P, Y = _check(P, Y)
    hp, hy = entropy2(P), entropy2(Y)
    if hp.std() == 0 or hy.std() == 0:
        return float("nan")
    return float(np.corrcoef(hp, hy)[0, 1])


def majority_correct(P: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """1.0 if the predicted top label is a human majority label, else 0.0.

    When humans tie for the top label, predicting any of the tied labels counts as correct.
    """
    P, Y = _check(P, Y)
    top = P.argmax(axis=1)
    return np.isclose(Y[np.arange(len(Y)), top], Y.max(axis=1), rtol=0, atol=1e-12).astype(np.float64)


def plurality_labels(Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(top, unique): the human plurality label per item and whether it is unique (no tie for first)."""
    Y = np.asarray(Y, dtype=np.float64)
    top = Y.argmax(axis=1)
    n_top = np.isclose(Y, Y.max(axis=1, keepdims=True), rtol=0, atol=1e-12).sum(axis=1)
    return top, n_top == 1


def jsd2_plurality_split(P: np.ndarray, Y: np.ndarray, top: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact split of JSD2 into a plurality-share part and a minority-split part, per item.

    Group the three labels into two cells, T = {top} and R = the other two. Because the JSD midpoint
    m = (p + y) / 2 is linear, the chain rule of KL divergence applies to both halves of the JSD and gives

        JSD2(p, y) = JSD2([p_T, p_R], [y_T, y_R])                                  (share part)
                     + 1/2 p_R KL2(p|R || m|R) + 1/2 y_R KL2(y|R || m|R)          (split part)

    where p|R = (p_j, p_k) / p_R is the distribution *within* the two minority labels. The share part
    only sees how much mass sits on the top label; the split part only sees how the rest is divided
    between the other two labels, weighted by how much mass the rest has. Both parts are >= 0.

    Returns (share, split), each of shape (N,). ``top`` is the column of the human plurality label.
    """
    P, Y = _check(P, Y)
    top = np.asarray(top, dtype=int)
    rows = np.arange(len(P))
    rest = np.ones_like(P, dtype=bool)
    rest[rows, top] = False
    pT, yT = P[rows, top], Y[rows, top]
    coarse_p = np.stack([pT, 1.0 - pT], axis=1).clip(0.0, 1.0)
    coarse_y = np.stack([yT, 1.0 - yT], axis=1).clip(0.0, 1.0)
    Mc = 0.5 * (coarse_p + coarse_y)
    share = 0.5 * _kl2(coarse_p, Mc) + 0.5 * _kl2(coarse_y, Mc)
    pR_vec = P[rest].reshape(len(P), 2)
    yR_vec = Y[rest].reshape(len(P), 2)
    pR, yR = pR_vec.sum(axis=1), yR_vec.sum(axis=1)
    mR = 0.5 * (pR + yR)
    with np.errstate(divide="ignore", invalid="ignore"):
        p_cond = np.where(pR[:, None] > 0, pR_vec / pR[:, None], 0.0)
        y_cond = np.where(yR[:, None] > 0, yR_vec / yR[:, None], 0.0)
        m_cond = np.where(mR[:, None] > 0, 0.5 * (pR_vec + yR_vec) / mR[:, None], 0.0)
    split = 0.5 * pR * _kl2(p_cond, m_cond) + 0.5 * yR * _kl2(y_cond, m_cond)
    return np.clip(share, 0.0, 1.0), np.clip(split, 0.0, 1.0)


def summary(P: np.ndarray, Y: np.ndarray) -> dict[str, float]:
    """Means of every metric, for registry rows."""
    return {
        "jsd2": float(jsd2(P, Y).mean()),
        "js_distance": float(js_distance(P, Y).mean()),
        "votes_misplaced": float(votes_misplaced(P, Y).mean()),
        "soft_ce": float(soft_ce(P, Y).mean()),
        "entropy_corr": entropy_corr(P, Y),
        "majority_acc": float(majority_correct(P, Y).mean()),
    }
