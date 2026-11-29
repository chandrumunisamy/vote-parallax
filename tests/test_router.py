"""Tests for ladder.router: APS scores, conformal threshold, coverage guarantee, routing and AUROC."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from ladder import router


def test_aps_scores_hand_example() -> None:
    P = np.array([[0.5, 0.3, 0.2], [0.4, 0.4, 0.2], [0.1, 0.2, 0.7]])
    S = router.aps_scores(P, "inclusive")
    np.testing.assert_allclose(S[0], [0.5, 0.8, 1.0])
    np.testing.assert_allclose(S[1], [0.8, 0.8, 1.0])          # tied labels share a score
    np.testing.assert_allclose(S[2], [1.0, 0.9, 0.7])
    E = router.aps_scores(P, "exclusive")
    np.testing.assert_allclose(E[0], [0.0, 0.5, 0.8])
    np.testing.assert_allclose(E[1], [0.0, 0.0, 0.8])
    np.testing.assert_allclose(E[2], [0.9, 0.7, 0.0])
    with pytest.raises(ValueError):
        router.aps_scores(P, "randomised")


def test_second_label_rule_differs_between_scores() -> None:
    """Three labels: inclusive adds label 2 iff p3 >= 1 - q; exclusive adds it iff p1 <= q."""
    P = np.array([[0.50, 0.49, 0.01], [0.80, 0.12, 0.08]])
    np.testing.assert_array_equal(router.label_sets(P, 0.93, "inclusive").sum(axis=1), [1, 2])
    np.testing.assert_array_equal(router.label_sets(P, 0.60, "exclusive").sum(axis=1), [2, 1])


def test_conformal_threshold_rank() -> None:
    s = np.arange(1, 10) / 10.0                                  # 0.1 .. 0.9, n = 9
    assert router.conformal_threshold(s, 0.1) == pytest.approx(0.9)    # k = ceil(10 * 0.9) = 9
    assert router.conformal_threshold(s, 0.5) == pytest.approx(0.5)    # k = ceil(10 * 0.5) = 5
    assert router.conformal_threshold(s[:8], 0.1) == float("inf")      # k = ceil(9 * 0.9) = 9 > 8
    with pytest.raises(ValueError):
        router.conformal_threshold(s, 0.0)


def test_label_sets_never_empty_and_hold_top_label() -> None:
    rng = np.random.default_rng(0)
    P = rng.dirichlet([1, 1, 1], size=200)
    C = router.label_sets(P, qhat=0.0)                            # threshold below every score
    assert (C.sum(axis=1) == 1).all()
    assert C[np.arange(200), P.argmax(axis=1)].all()
    assert router.label_sets(P, float("inf")).all()


@pytest.mark.parametrize("score", ["exclusive", "inclusive"])
def test_coverage_guarantee_holds_on_exchangeable_data(score: str) -> None:
    """Average coverage over many calibration draws is at least 1 - alpha (minus Monte Carlo noise)."""
    rng = np.random.default_rng(1)
    alpha, n_cal, n_test, reps = 0.1, 150, 300, 300
    covs = []
    for _ in range(reps):
        P = rng.dirichlet([2, 1, 1], size=n_cal + n_test)
        truth = rng.dirichlet([1, 1, 1], size=n_cal + n_test) * 0.5 + P * 0.5       # misspecified reader
        A = np.array([rng.choice(3, p=t) for t in truth])
        q = router.conformal_threshold(router.calibration_scores(P[:n_cal], A[:n_cal], score), alpha)
        C = router.label_sets(P[n_cal:], q, score)
        covs.append(C[np.arange(n_test), A[n_cal:]].mean())
    assert np.mean(covs) >= 1 - alpha - 0.005


def test_vote_counts_and_shuffled_votes() -> None:
    Y = np.array([[0.59, 0.18, 0.23], [1.0, 0.0, 0.0]])
    counts = router.vote_counts(Y)
    np.testing.assert_array_equal(counts, [[59, 18, 23], [100, 0, 0]])
    votes = router.shuffled_votes(counts, np.random.default_rng(0))
    assert votes.shape == (2, 100)
    np.testing.assert_array_equal([np.bincount(v, minlength=3) for v in votes], counts)
    with pytest.raises(ValueError):
        router.vote_counts(np.array([[0.333, 0.333, 0.334]]))


def test_target_coverage_annotator_and_plurality_ties() -> None:
    Y = np.array([[0.59, 0.18, 0.23], [0.45, 0.45, 0.10]])
    C = np.array([[True, False, True], [True, False, False]])
    np.testing.assert_allclose(router.target_coverage(C, Y, "annotator"), [0.82, 0.45])
    np.testing.assert_allclose(router.target_coverage(C, Y, "plurality"), [1.0, 0.5])   # one of two tied labels
    draws = np.array([router.plurality_draw(Y, np.random.default_rng(s))[1] for s in range(200)])
    assert set(draws) == {0, 1}


def test_final_labels_plurality_and_reader_tie_break() -> None:
    P = np.array([[0.2, 0.7, 0.1], [0.6, 0.3, 0.1], [0.1, 0.1, 0.8]])
    votes = np.array([[0, 0, 1, 2], [1, 0, 2, 2], [2, 2, 2, 2]])
    k = np.array([3, 2, 0])
    # item 0: votes 0, 0, 1 -> 0 (reader prefers 1 but the count wins); item 1: votes 1, 0 tie -> reader picks 0;
    # item 2: no annotators -> reader's top label 2
    np.testing.assert_array_equal(router.final_labels(votes, k, P), [0, 0, 2])


def test_label_correct_counts_tied_top_labels() -> None:
    Y = np.array([[0.45, 0.45, 0.10], [0.2, 0.3, 0.5]])
    np.testing.assert_array_equal(router.label_correct(np.array([1, 1]), Y), [1.0, 0.0])


def test_allocations_keep_the_budget() -> None:
    rng = np.random.default_rng(3)
    k = np.array([0, 3, 0, 10, 3, 0])
    assert router.shuffled_allocation(k, rng).sum() == k.sum()
    ranked = router.ranked_allocation(k, score=np.array([0.1, 0.9, 0.2, 0.8, 0.5, 0.3]))
    np.testing.assert_array_equal(ranked, [0, 10, 0, 3, 3, 0])
    u = router.uniform_allocation(16, 6, rng)
    assert u.sum() == 16 and set(u) <= {2, 3}
    np.testing.assert_array_equal(router.annotators_for(np.array([1, 2, 3]), {1: 0, 2: 3, 3: 10}), [0, 3, 10])


def test_auroc_matches_sklearn_and_bootstrap_matches_point() -> None:
    rng = np.random.default_rng(4)
    score = np.round(rng.random(300), 2)                          # rounding creates ties
    pos = rng.random(300) < score
    assert router.auroc(score, pos) == pytest.approx(roc_auc_score(pos, score))
    clusters = np.arange(300).astype(str)
    boot = router.bootstrap_auroc([score, -score], pos, clusters, n_boot=200, seed=0)
    assert boot.shape == (200, 2)
    np.testing.assert_allclose(boot[:, 0], 1 - boot[:, 1])
    assert abs(boot[:, 0].mean() - router.auroc(score, pos)) < 0.02


def test_contested_mask_is_top_third() -> None:
    Y = np.array([[1, 0, 0], [0.5, 0.5, 0], [0.34, 0.33, 0.33], [0.9, 0.1, 0], [0.6, 0.2, 0.2], [0.4, 0.3, 0.3]])
    m = router.contested_mask(Y)
    assert m.sum() == 2 and m[2] and m[5]
