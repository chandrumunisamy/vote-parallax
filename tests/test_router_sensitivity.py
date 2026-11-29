"""Router sensitivity helpers (RS): disjoint reference votes and one item per premise."""
from __future__ import annotations

import numpy as np

from ladder import router


def test_reference_shares_uses_only_the_given_columns() -> None:
    counts = np.array([[60, 30, 10], [0, 50, 50]])
    votes = router.shuffled_votes(counts, np.random.default_rng(0))
    ref = router.reference_shares(votes[:, 10:])                     # the 90 votes after the first 10
    assert ref.shape == (2, 3) and np.allclose(ref.sum(axis=1), 1.0)
    own = np.stack([(votes[:, 10:] == c).sum(axis=1) for c in range(3)], axis=1)
    assert np.array_equal(np.rint(ref * 90).astype(int), own)
    full = router.reference_shares(votes)                            # all 100 votes give the original shares
    assert np.allclose(full, counts / 100)


def test_one_per_group_keeps_exactly_one_row_per_group() -> None:
    groups = np.array(["a", "a", "b", "c", "c", "c", "d"])
    rng = np.random.default_rng(1)
    picks = []
    for _ in range(300):
        keep = router.one_per_group(groups, rng)
        assert sorted(groups[keep].tolist()) == ["a", "b", "c", "d"]
        picks.append(np.flatnonzero(keep))
    # within group c every row is drawn about a third of the time
    c_rows = np.array([[r for r in p if groups[r] == "c"][0] for p in picks])
    share = np.bincount(c_rows, minlength=7)[3:6] / len(picks)
    assert np.all(np.abs(share - 1 / 3) < 0.1)
