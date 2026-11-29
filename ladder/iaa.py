"""Inter-annotator agreement (IAA): measured on the ChaosNLI votes and predicted from a reader's split.

Notation: N items, labels c in (E, N, C), item i has n_i annotators of whom n_ic chose label c.

    P_i     = sum_c n_ic (n_ic - 1) / (n_i (n_i - 1))   per-item agreement: the chance that two different
                                                      annotators of item i, drawn at random, gave the same label
    P_bar   = mean_i P_i
    p_c     = sum_i n_ic / sum_i n_i                  overall label shares
    P_e     = sum_c p_c ** 2                          chance agreement
    kappa   = (P_bar - P_e) / (1 - P_e)               Fleiss' kappa (Fleiss 1971)

Krippendorff's alpha (nominal) is computed from the coincidence matrix (Hayes and Krippendorff 2007); with
every item labelled by the same number of annotators it is close to Fleiss' kappa.

A predicted split p_i implies a predicted agreement A_i = sum_c p_ic ** 2 (two independent draws from p_i
agree). Since n_ic = n_i y_ic, the real P_i = (n_i sum_c y_ic ** 2 - 1) / (n_i - 1), an increasing function of
sum_c y_ic ** 2, so a reader that predicts the split also predicts each item's agreement.
``kappa_from_shares`` is the corpus kappa implied by splits alone (no finite-crowd correction); applied to the
vote shares y it gives the large-crowd value that a reader's kappa should be compared with.

The bootstrap resamples whole premises (clusters) with replacement, as ``ladder.stats`` does, and evaluates
every statistic on the same draws, so differences between readers are paired.
"""
from __future__ import annotations

from typing import Callable, Iterator, Sequence

import numpy as np
from scipy.stats import rankdata


# ------------------------------------------------------------------------------------- measured agreement
def counts_from_shares(Y: np.ndarray, n_votes: Sequence[int] | np.ndarray) -> np.ndarray:
    """Vote counts (N, K) from vote shares and the number of annotators per item; checks they are integers."""
    Y = np.asarray(Y, dtype=np.float64)
    n = np.asarray(n_votes, dtype=np.float64)
    raw = Y * n[:, None]
    C = np.rint(raw).astype(np.int64)
    if np.abs(raw - C).max() > 1e-6 or not np.array_equal(C.sum(axis=1), n.astype(np.int64)):
        raise ValueError("vote shares times annotators are not whole vote counts")
    return C


def item_agreement(C: np.ndarray) -> np.ndarray:
    """Per-item agreement P_i (N,) from counts (N, K); items need at least two annotators."""
    C = np.asarray(C, dtype=np.float64)
    n = C.sum(axis=1)
    if (n < 2).any():
        raise ValueError("every item needs at least two annotators")
    return (C * (C - 1)).sum(axis=1) / (n * (n - 1))


def fleiss_kappa(C: np.ndarray) -> dict[str, float | list[float]]:
    """Fleiss' kappa with its parts: P_bar, P_e and the overall label shares. Assumes equal n per item."""
    C = np.asarray(C, dtype=np.float64)
    n = C.sum(axis=1)
    if not np.allclose(n, n[0]):
        raise ValueError("Fleiss' kappa needs the same number of annotators on every item")
    P = item_agreement(C)
    shares = C.sum(axis=0) / C.sum()
    p_bar, p_e = float(P.mean()), float((shares ** 2).sum())
    return {"kappa": (p_bar - p_e) / (1 - p_e), "P_bar": p_bar, "P_e": p_e, "shares": shares.tolist()}


def krippendorff_alpha_nominal(C: np.ndarray) -> float:
    """Krippendorff's alpha for nominal labels from counts (N, K); items with fewer than two labels are skipped."""
    C = np.asarray(C, dtype=np.float64)
    n = C.sum(axis=1)
    C, n = C[n >= 2], n[n >= 2]
    K = C.shape[1]
    o = np.zeros((K, K))                                  # coincidence matrix
    for row, m in zip(C, n):
        o += (np.outer(row, row) - np.diag(row)) / (m - 1)
    n_c = o.sum(axis=1)
    total = n_c.sum()
    d_o = (o.sum() - np.trace(o)) / total
    d_e = (total ** 2 - (n_c ** 2).sum()) / (total * (total - 1))
    return float(1.0 - d_o / d_e)


def cohen_kappa(a: Sequence[int], b: Sequence[int], K: int = 3) -> float:
    """Cohen's kappa between two label sequences with labels 0..K-1."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        raise ValueError("label sequences differ in length")
    p_o = float((a == b).mean())
    pa = np.bincount(a, minlength=K) / len(a)
    pb = np.bincount(b, minlength=K) / len(b)
    p_e = float((pa * pb).sum())
    return (p_o - p_e) / (1 - p_e)


# ------------------------------------------------------------------------------------- predicted agreement
def predicted_agreement(P: np.ndarray) -> np.ndarray:
    """A_i = sum_c p_ic ** 2 for predicted splits (N, K)."""
    P = np.asarray(P, dtype=np.float64)
    return (P ** 2).sum(axis=1)


def kappa_from_shares(P: np.ndarray) -> float:
    """Corpus kappa implied by splits (N, K): (mean A_i - sum_c pbar_c^2) / (1 - sum_c pbar_c^2)."""
    P = np.asarray(P, dtype=np.float64)
    a_bar = float(predicted_agreement(P).mean())
    p_e = float((P.mean(axis=0) ** 2).sum())
    return (a_bar - p_e) / (1 - p_e)


# ------------------------------------------------------------------------------------- correlation, bootstrap
def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation (average ranks for ties); nan if either input is constant."""
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def cluster_draws(cluster_ids: Sequence[str], n_boot: int, seed: int) -> Iterator[np.ndarray]:
    """Item indices of ``n_boot`` premise-cluster bootstrap resamples (whole clusters, with replacement)."""
    ids = np.asarray([str(c) for c in cluster_ids])
    _, inv = np.unique(ids, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(int(inv.max()) + 1)]
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        pick = rng.integers(0, len(members), len(members))
        yield np.concatenate([members[k] for k in pick])


def bootstrap_stats(stats: dict[str, Callable[[np.ndarray], float]], cluster_ids: Sequence[str],
                    n_boot: int, seed: int) -> dict[str, np.ndarray]:
    """Evaluate every statistic (a function of an index array) on the same cluster resamples."""
    out = {k: np.empty(n_boot) for k in stats}
    for b, idx in enumerate(cluster_draws(cluster_ids, n_boot, seed)):
        for k, fn in stats.items():
            out[k][b] = fn(idx)
    return out


def resampled_crowd_ceiling(C: np.ndarray, n_sims: int, seed: int) -> dict[str, float]:
    """Spearman between the real P_i and P_i of a fresh crowd of the same size drawn from each item's votes.

    This is how well per-item agreement could be predicted if the predictor were a second, independent crowd
    drawn from the same vote shares: an upper reference for any reader.
    """
    C = np.asarray(C, dtype=np.int64)
    n = C.sum(axis=1)
    shares = C / n[:, None]
    P_real = item_agreement(C)
    rng = np.random.default_rng(seed)
    rhos = []
    for _ in range(n_sims):
        fresh = np.stack([rng.multinomial(m, s) for m, s in zip(n, shares)])
        rhos.append(spearman(item_agreement(fresh), P_real))
    rhos = np.asarray(rhos)
    return {"mean": float(rhos.mean()), "p2.5": float(np.percentile(rhos, 2.5)),
            "p97.5": float(np.percentile(rhos, 97.5)), "n_sims": int(n_sims)}
