"""Grouped folds: no premise spans two folds; deterministic; balanced; order-independent."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ladder import data, paths


def _synthetic(n_premises: int = 300, seed: int = 0) -> tuple[list[str], list[str]]:
    rng = np.random.default_rng(seed)
    sizes = rng.integers(1, 4, n_premises)
    premises = [f"p{i}" for i, s in enumerate(sizes) for _ in range(s)]
    uids = [f"u{i}" for i in range(len(premises))]
    return uids, premises


def _no_premise_spans_folds(premises: list[str], fold: np.ndarray) -> bool:
    return bool((pd.Series(fold).groupby(pd.Series(premises)).nunique() == 1).all())


def test_grouped_and_balanced() -> None:
    uids, prem = _synthetic()
    for seed in (11, 22, 33):
        fold = data.make_folds(uids, prem, 5, seed)
        assert set(fold.tolist()) == {0, 1, 2, 3, 4}
        assert _no_premise_spans_folds(prem, fold)
        sizes = np.bincount(fold)
        assert sizes.max() - sizes.min() <= 3                # at most one premise group apart


def test_deterministic_and_order_independent() -> None:
    uids, prem = _synthetic()
    a = data.make_folds(uids, prem, 5, 11)
    assert (a == data.make_folds(uids, prem, 5, 11)).all()
    perm = np.random.default_rng(5).permutation(len(uids))
    b = data.make_folds([uids[i] for i in perm], [prem[i] for i in perm], 5, 11)
    assert (b == a[perm]).all()
    assert not (a == data.make_folds(uids, prem, 5, 22)).all()


def test_rejects_duplicates() -> None:
    with pytest.raises(ValueError):
        data.make_folds(["a", "a"], ["p", "q"])


@pytest.mark.skipif(not paths.dev_labels_parquet().is_file(), reason="inputs not built")
def test_real_dev_pool_folds() -> None:
    dev = data.load_dev_labels()
    for seed in (11, 22, 33):
        fold = data.make_folds(dev["uid"], dev["premise_id"], 5, seed)
        assert _no_premise_spans_folds(list(dev["premise_id"]), fold)
        sizes = np.bincount(fold)
        assert sizes.sum() == 1275 and sizes.max() - sizes.min() <= 3
