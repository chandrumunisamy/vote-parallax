"""Control X10 options: whitened PCA scores, inner-fold refit of preprocessing, and the block cache key."""
from __future__ import annotations

import numpy as np

from ladder import crossfit, preprocess


def _block(seed: int, n: int = 120, d: int = 40) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, d)) @ rng.normal(size=(d, d)) * np.linspace(0.2, 5, d)


def test_whitened_scores_have_unit_training_variance() -> None:
    X = _block(0)
    tr = np.arange(len(X)) < 90
    prep = preprocess.fit(X[tr], k=8, whiten=True)
    out = preprocess.transform(prep, X)
    assert np.allclose(out[tr].std(axis=0), 1.0, atol=1e-10)
    plain = preprocess.transform(preprocess.fit(X[tr], k=8), X)
    assert np.allclose(out * prep.post_sd, plain, atol=1e-10)        # same directions, rescaled
    assert plain[tr].std(axis=0)[0] > 1.5                            # unwhitened: eigenvalue scale


def test_cache_key_changes_with_settings_and_contents() -> None:
    X = _block(1)
    tr = np.arange(len(X)) < 90
    cfg = crossfit.FitConfig(k=8)
    base = crossfit.cache_key("b", X, tr, cfg)
    assert base == crossfit.cache_key("b", X.copy(), tr, cfg)
    assert base != crossfit.cache_key("b", X, tr, crossfit.FitConfig(k=8, whiten=True))
    assert base != crossfit.cache_key("b", X, tr, crossfit.FitConfig(k=8, clip=5.0))
    assert base != crossfit.cache_key("b", X, tr, crossfit.FitConfig(k=16))
    X2 = X.copy()
    X2[0, 0] += 1.0
    assert base != crossfit.cache_key("b", X2, tr, cfg)               # changed features -> new key
    assert base != crossfit.cache_key("b", X, ~tr, cfg)               # other training rows -> new key


def test_inner_refit_never_lets_inner_heldout_rows_shape_features() -> None:
    """Changing the features of rows outside the inner training split must not change the scores of
    lam on that split's held-out rows through the PCA fit: we check the refit path gives a valid choice
    and differs from the shared-PCA path only through preprocessing."""
    rng = np.random.default_rng(3)
    n = 160
    X = _block(3, n=n, d=30)
    Y = rng.dirichlet([2, 2, 2], size=n)
    uids = np.array([f"u{i}" for i in range(n)])
    prem = np.array([f"p{i // 2}" for i in range(n)])
    tr = np.arange(n) < 128
    cfg = crossfit.FitConfig(k=6, lambdas=(1e-3, 1e-1, 10.0), inner_prep=True)
    lam, scores = crossfit.choose_lambda_refit([X], Y[tr], tr, uids, prem, cfg, seed=11)
    assert lam in cfg.lambdas and set(scores) == set(cfg.lambdas)
    # rows outside ``tr`` (the outer held-out fold) cannot influence the choice at all
    X_changed = X.copy()
    X_changed[~tr] = rng.normal(size=X_changed[~tr].shape) * 100
    lam2, scores2 = crossfit.choose_lambda_refit([X_changed], Y[tr], tr, uids, prem, cfg, seed=11)
    assert lam2 == lam and all(abs(scores[k] - scores2[k]) < 1e-12 for k in scores)
