"""Tests for ladder.iaa (inter-annotator agreement measured and predicted)."""
import numpy as np
import pytest
from scipy.stats import spearmanr

from ladder import iaa

# Classic worked example of Fleiss' kappa: 10 items, 14 raters, 5 categories; kappa = 0.210
# (P_bar = 0.378, P_e = 0.213).
FLEISS_EXAMPLE = np.array([
    [0, 0, 0, 0, 14], [0, 2, 6, 4, 2], [0, 0, 3, 5, 6], [0, 3, 9, 2, 0], [2, 2, 8, 1, 1],
    [7, 7, 0, 0, 0], [3, 2, 6, 3, 0], [2, 5, 3, 2, 2], [6, 5, 2, 1, 0], [0, 2, 2, 3, 7]])


def test_fleiss_textbook_example():
    r = iaa.fleiss_kappa(FLEISS_EXAMPLE)
    assert r["P_bar"] == pytest.approx(0.378, abs=5e-4)
    assert r["P_e"] == pytest.approx(0.213, abs=5e-4)
    assert r["kappa"] == pytest.approx(0.210, abs=5e-4)


def test_item_agreement_worked_item():
    # item 100637e: 59 / 18 / 23 of 100
    P = iaa.item_agreement(np.array([[59, 18, 23]]))
    assert P[0] == pytest.approx((59 * 58 + 18 * 17 + 23 * 22) / 9900)


def test_item_agreement_is_function_of_shares():
    rng = np.random.default_rng(0)
    C = rng.multinomial(100, [0.5, 0.3, 0.2], size=50)
    Y = C / 100
    assert np.allclose(iaa.item_agreement(C), (100 * (Y ** 2).sum(axis=1) - 1) / 99)


def test_perfect_agreement_gives_kappa_one():
    C = np.array([[5, 0, 0], [0, 5, 0], [0, 0, 5], [5, 0, 0]])
    assert iaa.fleiss_kappa(C)["kappa"] == pytest.approx(1.0)
    assert iaa.krippendorff_alpha_nominal(C) == pytest.approx(1.0)
    assert iaa.kappa_from_shares(C / 5) == pytest.approx(1.0)


def test_krippendorff_closed_form_for_equal_n():
    # with equal n per item: D_o = 1 - P_bar and D_e = T/(T-1) * (1 - sum p_c^2), T = total labels
    rng = np.random.default_rng(1)
    C = rng.multinomial(7, [0.6, 0.3, 0.1], size=40)
    f = iaa.fleiss_kappa(C)
    T = C.sum()
    expected = 1 - (1 - f["P_bar"]) / (T / (T - 1) * (1 - f["P_e"]))
    assert iaa.krippendorff_alpha_nominal(C) == pytest.approx(expected, abs=1e-12)


def test_fleiss_needs_equal_n():
    with pytest.raises(ValueError):
        iaa.fleiss_kappa(np.array([[2, 1, 0], [1, 1, 0]]))


def test_cohen_kappa_small_example():
    # p_o = 0.75, p_e = 0.5 * 0.25 + 0.5 * 0.75 = 0.5 -> kappa = 0.5
    assert iaa.cohen_kappa([0, 0, 1, 1], [0, 1, 1, 1], K=2) == pytest.approx(0.5)
    assert iaa.cohen_kappa([0, 1, 2, 1], [0, 1, 2, 1]) == pytest.approx(1.0)


def test_predicted_agreement_bounds():
    assert iaa.predicted_agreement(np.eye(3)).tolist() == [1.0, 1.0, 1.0]
    assert iaa.predicted_agreement(np.full((1, 3), 1 / 3))[0] == pytest.approx(1 / 3)


def test_counts_from_shares_round_trip_and_check():
    C = np.array([[59, 18, 23], [1, 2, 97]])
    assert np.array_equal(iaa.counts_from_shares(C / 100, [100, 100]), C)
    with pytest.raises(ValueError):
        iaa.counts_from_shares(np.array([[0.333, 0.333, 0.334]]), [10])


def test_spearman_matches_scipy_and_constant_is_nan():
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=200), rng.normal(size=200)
    y[:20] = y[0]                                   # ties
    assert iaa.spearman(x, y) == pytest.approx(spearmanr(x, y)[0], abs=1e-12)
    assert np.isnan(iaa.spearman(np.ones(5), np.arange(5.0)))


def test_bootstrap_is_paired_and_deterministic():
    groups = np.repeat([f"p{k}" for k in range(30)], 3)
    rng = np.random.default_rng(3)
    a = rng.normal(size=90)
    stats = {"mean_a": lambda idx: float(a[idx].mean()), "mean_a_again": lambda idx: float(a[idx].mean())}
    b1 = iaa.bootstrap_stats(stats, groups, 200, seed=7)
    b2 = iaa.bootstrap_stats(stats, groups, 200, seed=7)
    assert np.array_equal(b1["mean_a"], b1["mean_a_again"])      # same draws for every statistic
    assert np.array_equal(b1["mean_a"], b2["mean_a"])            # same seed, same draws
    draws = list(iaa.cluster_draws(groups, 5, seed=7))
    for idx in draws:                                            # whole premises only
        assert len(idx) % 3 == 0


def test_ceiling_is_high_for_large_crowds():
    rng = np.random.default_rng(4)
    shares = rng.dirichlet([1, 1, 1], size=300)
    C = np.stack([rng.multinomial(100, s) for s in shares])
    c = iaa.resampled_crowd_ceiling(C, n_sims=5, seed=0)
    assert 0.8 < c["mean"] <= 1.0
