"""Disagreement router: predicted disagreement, APS conformal label sets and annotation routing.

Review-2 addition built on the cross-fitted prediction files; it is not in the experiment matrix of
``plan/02_experiment_matrix.md`` and nothing here changes a reader or a reported JSD.

For one item with predicted split p (a row of P, labels e, n, c):

    H(p)    = - sum_c p_c log2 p_c                     predicted disagreement, brief eq. (9)
    s(x, c) = score of label c (two versions below)
    q       = s_(k) with k = ceil((n + 1)(1 - alpha))   k-th smallest calibration score
    C(x)    = {c : s(x, c) <= q}  plus the top label     the label set
    |C| = 1 -> auto-label    |C| = 2 -> 3 annotators    |C| = 3 -> many annotators (an expert panel)

Scores. Romano, Sesia and Candes (NeurIPS 2020) define the APS score with a uniform random U:
s(x, c) = (mass of labels ranked above c) + U * p_c. The two deterministic ends are

    exclusive  (U = 0)  s(x, c) = sum of p_c' over labels with p_c' > p_c
    inclusive  (U = 1)  s(x, c) = sum of p_c' over labels with p_c' >= p_c      (brief eq. 10)

With three labels the inclusive score of the second label is p1 + p2 = 1 - p3, so the second label
joins the set only when the least likely label is heavy (p3 >= 1 - q). The exclusive score of the
second label is p1, so it joins when the top label is weak (p1 <= q), which is the intended
"send it to people when the reader is unsure" rule.

Guarantee. Either score is a fixed function of (x, c). If the calibration items and a new item are
exchangeable, and A is the new item's label drawn the same way as on the calibration items, then
Pr[A in C(X)] >= 1 - alpha. Adding the top label can only add labels, so it keeps that guarantee and
means no set is empty. When k > n the threshold is infinite and every label is in the set.

Which label is A? Two targets:

    annotator   one of the item's 100 annotators, drawn at random (eq. 10 of the review-2 brief)
    plurality   the label most of the 100 annotators chose; ties broken at random

Every function is pure. Randomness enters only through a ``numpy.random.Generator`` argument.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.stats import rankdata

from ladder import metrics

TARGETS = ("annotator", "plurality")
SCORES = ("exclusive", "inclusive")


# ------------------------------------------------------------------------------------- label sets
def predicted_entropy(P: np.ndarray) -> np.ndarray:
    """H(p) in bits per item: 0 for a one-hot prediction, log2(3) = 1.585 for an even split."""
    return metrics.entropy2(P)


def aps_scores(P: np.ndarray, score: str = "exclusive") -> np.ndarray:
    """Score of every label (N, 3).

    exclusive: S[i, c] = sum of P[i, c'] over c' with P[i, c'] > P[i, c]; p = (0.5, 0.3, 0.2) -> (0, 0.5, 0.8).
    inclusive: S[i, c] = sum of P[i, c'] over c' with P[i, c'] >= P[i, c]; p = (0.5, 0.3, 0.2) -> (0.5, 0.8, 1.0).
    """
    P = np.asarray(P, dtype=np.float64)
    if P.ndim != 2:
        raise ValueError("P must be (items, labels)")
    if score == "inclusive":
        ranked_above = P[:, None, :] >= P[:, :, None]      # ranked_above[i, c, c'] = (p_c' >= p_c)
    elif score == "exclusive":
        ranked_above = P[:, None, :] > P[:, :, None]
    else:
        raise ValueError(f"unknown score {score!r}")
    return (ranked_above * P[:, None, :]).sum(axis=2)


def conformal_threshold(cal_scores: np.ndarray, alpha: float) -> float:
    """The ceil((n + 1)(1 - alpha))-th smallest calibration score, or +inf when that rank exceeds n."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    s = np.sort(np.asarray(cal_scores, dtype=np.float64))
    n = len(s)
    if n == 0:
        raise ValueError("no calibration scores")
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    return float("inf") if k > n else float(s[k - 1])


def label_sets(P: np.ndarray, qhat: float, score: str = "exclusive", tol: float = 1e-12) -> np.ndarray:
    """Boolean (N, 3) membership of C(x) = {c : s(x, c) <= qhat} plus the top label."""
    P = np.asarray(P, dtype=np.float64)
    C = aps_scores(P, score) <= qhat + tol
    C[np.arange(len(P)), P.argmax(axis=1)] = True
    return C


def calibration_scores(P: np.ndarray, labels: np.ndarray, score: str = "exclusive") -> np.ndarray:
    """Score of the given label on each calibration item."""
    return aps_scores(P, score)[np.arange(len(P)), np.asarray(labels, dtype=np.int64)]


# ------------------------------------------------------------------------------------- human labels
def vote_counts(Y: np.ndarray, n_votes: int = 100) -> np.ndarray:
    """Integer vote counts (N, 3) from vote shares; refuses shares that are not multiples of 1/n_votes."""
    Y = np.asarray(Y, dtype=np.float64)
    counts = np.rint(Y * n_votes).astype(np.int64)
    if not np.allclose(counts / n_votes, Y, atol=1e-9) or (counts.sum(axis=1) != n_votes).any():
        raise ValueError(f"vote shares are not counts out of {n_votes}")
    return counts


def shuffled_votes(counts: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """(N, V) labels of every annotator of every item, in a random order per item.

    Column 0 is one annotator drawn at random; the first k columns are k annotators drawn without
    replacement.
    """
    counts = np.asarray(counts, dtype=np.int64)
    n_votes = int(counts[0].sum())
    ordered = np.stack([np.repeat(np.arange(counts.shape[1]), row) for row in counts])   # (N, V)
    order = np.argsort(rng.random(ordered.shape), axis=1)
    return np.take_along_axis(ordered, order, axis=1)[:, :n_votes]


def reference_shares(votes: np.ndarray, n_labels: int = 3) -> np.ndarray:
    """(N, 3) vote shares of the given annotator columns only (sensitivity RS: the votes the simulated
    annotators did not use, so the reference that grades them is disjoint from their own votes)."""
    votes = np.asarray(votes, dtype=np.int64)
    counts = np.stack([(votes == c).sum(axis=1) for c in range(n_labels)], axis=1).astype(np.float64)
    return counts / counts.sum(axis=1, keepdims=True)


def one_per_group(groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Boolean mask keeping exactly one uniformly drawn row of every group (sensitivity RS: one item per
    premise, so calibration and evaluation items are exchangeable as single items, not only as premises)."""
    groups = np.asarray(groups)
    noise = rng.random(len(groups))
    keep = np.zeros(len(groups), dtype=bool)
    order = np.lexsort((noise, groups))               # within each group, ascending noise
    first = np.r_[True, groups[order][1:] != groups[order][:-1]]
    keep[order[first]] = True
    return keep


def top_labels(Y: np.ndarray) -> np.ndarray:
    """Boolean (N, 3): which labels have the most human votes (more than one on ties)."""
    Y = np.asarray(Y, dtype=np.float64)
    return np.isclose(Y, Y.max(axis=1, keepdims=True), rtol=0.0, atol=1e-12)


def plurality_draw(Y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The label most annotators chose; a tie is broken uniformly at random."""
    tied = top_labels(Y)
    noise = rng.random(tied.shape)
    return np.argmax(np.where(tied, noise, -1.0), axis=1)


def target_coverage(C: np.ndarray, Y: np.ndarray, target: str) -> np.ndarray:
    """Probability, per item, that the target label falls in the set.

    annotator: share of the item's annotators whose label is in C (sum of y_c over C).
    plurality: share of the tied top labels that are in C (1 or 0 when there is no tie).
    """
    C = np.asarray(C, dtype=bool)
    Y = np.asarray(Y, dtype=np.float64)
    if target == "annotator":
        return (C * Y).sum(axis=1)
    if target == "plurality":
        tied = top_labels(Y)
        return (C & tied).sum(axis=1) / tied.sum(axis=1)
    raise ValueError(f"unknown target {target!r}")


# ------------------------------------------------------------------------------------- routing
def annotators_for(set_size: np.ndarray, costs: dict[int, int]) -> np.ndarray:
    """Annotators sent to each item by its set size, e.g. costs = {1: 0, 2: 3, 3: 10}."""
    table = np.zeros(max(costs) + 1, dtype=np.int64)
    for size, k in costs.items():
        table[int(size)] = int(k)
    return table[np.asarray(set_size, dtype=np.int64)]


def final_labels(votes: np.ndarray, k: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Label each item gets: the plurality of its first k annotators; with k = 0 or a tie, the reader's choice.

    The reader only breaks ties: every p lies in [0, 1], so the added 0.5 * p terms differ by at most
    0.5 and cannot reorder two labels whose vote counts differ by one or more.
    """
    votes = np.asarray(votes, dtype=np.int64)
    k = np.asarray(k, dtype=np.int64)
    P = np.asarray(P, dtype=np.float64)
    used = np.arange(votes.shape[1])[None, :] < k[:, None]
    counts = np.stack([((votes == c) & used).sum(axis=1) for c in range(P.shape[1])], axis=1)
    return np.argmax(counts + 0.5 * P, axis=1)


def label_correct(labels: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """1.0 where the assigned label is a 100-vote plurality label (any tied top label counts)."""
    tied = top_labels(Y)
    return tied[np.arange(len(tied)), np.asarray(labels, dtype=np.int64)].astype(np.float64)


def shuffled_allocation(k: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The same annotator counts, given to random items (same budget, placement ignores the item)."""
    return rng.permutation(np.asarray(k, dtype=np.int64))


def ranked_allocation(k: np.ndarray, score: np.ndarray) -> np.ndarray:
    """The same annotator counts, the largest going to the items with the highest score."""
    k_sorted = np.sort(np.asarray(k, dtype=np.int64))[::-1]
    order = np.argsort(-np.asarray(score, dtype=np.float64), kind="stable")
    out = np.empty_like(k_sorted)
    out[order] = k_sorted
    return out


def uniform_allocation(total: int, n_items: int, rng: np.random.Generator) -> np.ndarray:
    """Spread ``total`` annotators as evenly as possible: every item gets floor or ceil of total / n."""
    base, extra = divmod(int(total), int(n_items))
    k = np.full(n_items, base, dtype=np.int64)
    k[rng.choice(n_items, size=extra, replace=False)] += 1
    return k


# ------------------------------------------------------------------------------------- detection
def auroc(score: np.ndarray, positive: np.ndarray) -> float:
    """Area under the ROC curve (Mann-Whitney U with average ranks for ties)."""
    score = np.asarray(score, dtype=np.float64)
    positive = np.asarray(positive, dtype=bool)
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("need both positive and negative items")
    ranks = rankdata(score)
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _weighted_auroc(W: np.ndarray, groups: np.ndarray, n_groups: int, positive: np.ndarray) -> np.ndarray:
    """AUROC for each row of item weights W (B, N); ``groups`` maps items to their rank among unique scores."""
    G = np.zeros((len(groups), n_groups))
    G[np.arange(len(groups)), groups] = 1.0
    pos_w = (W * positive) @ G                      # (B, U) weight of positives at each score value
    neg_w = (W * ~positive) @ G
    neg_below = np.cumsum(neg_w, axis=1) - neg_w
    num = (pos_w * (neg_below + 0.5 * neg_w)).sum(axis=1)
    return num / (pos_w.sum(axis=1) * neg_w.sum(axis=1))


def bootstrap_auroc(scores: Sequence[np.ndarray], positive: np.ndarray, cluster_ids: Sequence[str],
                    n_boot: int = 10000, seed: int = 2026, chunk: int = 500) -> np.ndarray:
    """Premise-cluster bootstrap of the AUROC of several scores on the same resamples: (n_boot, n_scores).

    Each resample draws K premises with replacement (K = number of premises); an item counts as many
    times as its premise was drawn. All scores share the resamples, so their differences are paired.
    """
    positive = np.asarray(positive, dtype=bool)
    _, cluster = np.unique(np.asarray(cluster_ids), return_inverse=True)
    K = int(cluster.max()) + 1
    rng = np.random.default_rng(seed)
    prepared = []
    for s in scores:
        _, g = np.unique(np.asarray(s, dtype=np.float64), return_inverse=True)
        prepared.append((g, int(g.max()) + 1))
    out = np.empty((n_boot, len(scores)))
    for start in range(0, n_boot, chunk):
        b = min(chunk, n_boot - start)
        draws = rng.integers(0, K, (b, K))
        counts = np.zeros((b, K))
        np.add.at(counts, (np.repeat(np.arange(b), K), draws.ravel()), 1.0)
        W = counts[:, cluster]                          # (b, N) multiplicity of each item
        for j, (g, ng) in enumerate(prepared):
            out[start:start + b, j] = _weighted_auroc(W, g, ng, positive)
    return out


def contested_mask(Y: np.ndarray) -> np.ndarray:
    """Top third of items by human vote entropy (same rank split as the X8 terciles in compare.py)."""
    h = metrics.entropy2(np.asarray(Y, dtype=np.float64))
    order = np.argsort(h, kind="stable")
    mask = np.zeros(len(h), dtype=bool)
    mask[np.array_split(order, 3)[2]] = True
    return mask
