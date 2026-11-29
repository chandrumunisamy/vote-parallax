"""Metrics: exact edge cases, agreement with scipy, and the worked example of audit/09 §3."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.distance import jensenshannon

from ladder import metrics


def _random_simplex(rng: np.random.Generator, n: int, zeros: bool = True) -> np.ndarray:
    x = rng.dirichlet([0.5, 0.5, 0.5], size=n)
    if zeros:
        mask = rng.random((n, 3)) < 0.15
        mask[mask.all(axis=1)] = False                 # keep at least one positive entry
        x = np.where(mask, 0.0, x)
        x = x / x.sum(axis=1, keepdims=True)
    return x


def test_identical_rows_are_zero() -> None:
    P = _random_simplex(np.random.default_rng(0), 200)
    assert np.all(metrics.jsd2(P, P) == 0.0)


def test_disjoint_one_hots_are_one() -> None:
    eye = np.eye(3)
    P = eye[[0, 1, 2, 0]]
    Y = eye[[1, 2, 0, 2]]
    assert np.allclose(metrics.jsd2(P, Y), 1.0, atol=1e-15)


def test_symmetric_and_bounded() -> None:
    rng = np.random.default_rng(1)
    P, Y = _random_simplex(rng, 1000), _random_simplex(rng, 1000)
    a, b = metrics.jsd2(P, Y), metrics.jsd2(Y, P)
    assert np.allclose(a, b, atol=1e-15)
    assert (a >= 0).all() and (a <= 1).all()


def test_matches_scipy_on_random_pairs() -> None:
    rng = np.random.default_rng(2)
    P, Y = _random_simplex(rng, 1000), _random_simplex(rng, 1000)
    ref = np.array([jensenshannon(p, y, base=2) ** 2 for p, y in zip(P, Y)])
    assert np.max(np.abs(metrics.jsd2(P, Y) - ref)) < 1e-12
    ref_dist = np.array([jensenshannon(p, y) for p, y in zip(P, Y)])        # natural-log JS distance
    assert np.max(np.abs(metrics.js_distance(P, Y) - ref_dist)) < 1e-12


def test_worked_example_from_audit() -> None:
    """Item 100637e, humans 59/18/23; 'rung 1, counted' 80/20/0 -> 23 votes misplaced, JSD 0.127."""
    Y = np.array([[0.59, 0.18, 0.23]])
    P = np.array([[0.80, 0.20, 0.00]])
    assert metrics.votes_misplaced(P, Y)[0] == pytest.approx(23.0)
    assert round(float(metrics.jsd2(P, Y)[0]), 3) == 0.127


def test_majority_with_ties() -> None:
    Y = np.array([[0.4, 0.4, 0.2], [0.1, 0.6, 0.3]])
    P = np.array([[0.1, 0.8, 0.1], [0.7, 0.2, 0.1]])
    assert metrics.majority_correct(P, Y).tolist() == [1.0, 0.0]


def test_soft_ce_and_entropy() -> None:
    Y = np.array([[0.5, 0.5, 0.0]])
    assert metrics.soft_ce(Y, Y)[0] == pytest.approx(np.log(2))
    assert metrics.entropy2(np.array([[1 / 3, 1 / 3, 1 / 3]]))[0] == pytest.approx(np.log2(3))


def test_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        metrics.jsd2(np.array([[0.5, 0.6, 0.0]]), np.array([[1.0, 0.0, 0.0]]))
    with pytest.raises(ValueError):
        metrics.jsd2(np.ones((2, 3)) / 3, np.ones((3, 3)) / 3)


def test_plurality_split_sums_to_jsd() -> None:
    """Chain rule: share part + split part equals the full JSD for every item, whatever 'top' is."""
    rng = np.random.default_rng(7)
    P, Y = _random_simplex(rng, 2000), _random_simplex(rng, 2000)
    for top in (Y.argmax(axis=1), rng.integers(0, 3, len(Y))):
        share, split = metrics.jsd2_plurality_split(P, Y, top)
        assert (share >= 0).all() and (split >= 0).all()
        assert np.allclose(share + split, metrics.jsd2(P, Y), atol=1e-12)


def test_plurality_split_worked_example() -> None:
    """Humans 59/18/23 (top = e). A prediction with the right top share but the minority split
    reversed has share part 0 and all its JSD in the split part; one with the right minority ratio
    but the wrong top share has split part 0."""
    y = np.array([[0.59, 0.18, 0.23]])
    swapped = np.array([[0.59, 0.23, 0.18]])
    share, split = metrics.jsd2_plurality_split(swapped, y, np.array([0]))
    assert share[0] == pytest.approx(0.0, abs=1e-15)
    assert split[0] == pytest.approx(metrics.jsd2(swapped, y)[0], abs=1e-12) and split[0] > 0
    scaled = np.array([[0.80, 0.20 * 18 / 41, 0.20 * 23 / 41]])          # same 18:23 ratio in the rest
    share, split = metrics.jsd2_plurality_split(scaled, y, np.array([0]))
    assert split[0] == pytest.approx(0.0, abs=1e-15)
    assert share[0] == pytest.approx(metrics.jsd2(scaled, y)[0], abs=1e-12)


def test_plurality_labels_flags_ties() -> None:
    Y = np.array([[0.5, 0.3, 0.2], [0.4, 0.4, 0.2], [0.2, 0.3, 0.5]])
    top, unique = metrics.plurality_labels(Y)
    assert top.tolist() == [0, 0, 2] and unique.tolist() == [True, False, True]
