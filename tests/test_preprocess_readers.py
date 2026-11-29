"""Preprocessing and readers (T08): dual PCA vs sklearn, legacy reproduction, determinism."""
from __future__ import annotations

import itertools

import numpy as np
import pytest
from sklearn.decomposition import PCA

from ladder import data, features, metrics, preprocess, readers

SRC = features.source("legacy")
BUILT = all((SRC.cache_dir(m, "A") / "uid.npy").is_file() for m in features.PANEL)


def test_dual_pca_matches_sklearn_up_to_sign() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 500)) * rng.uniform(0.5, 3.0, 500) + rng.normal(size=500)
    prep = preprocess.fit(X, k=64)
    ours = preprocess.transform(prep, X)
    Z = np.clip((X - X.mean(0)) / (X.std(0) + 1e-6), -10, 10)
    ref = PCA(64, svd_solver="full").fit(Z).transform(Z)
    signs = np.sign((ours * ref).sum(0))
    assert np.abs(ours * signs - ref).max() < 1e-8
    assert np.allclose(prep.components.T @ prep.components, np.eye(64), atol=1e-8)


def test_narrow_block_is_only_standardised_and_clipped() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(50, 3))
    prep = preprocess.fit(X, k=64)
    assert prep.components is None and prep.out_dim == 3
    Z = preprocess.transform(prep, X)
    assert np.allclose(Z.mean(0), 0, atol=1e-12)
    far = preprocess.transform(prep, X[:1] + 1e6)
    assert np.allclose(np.abs(far), 10.0)


def _soft_targets(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    W = rng.normal(size=(6, 3))
    return X, readers.softmax(X @ W)


def test_rlin_deterministic_and_normalised() -> None:
    X, Y = _soft_targets(300, 2)
    a = readers.predict(readers.fit_lin(X, Y, 1e-3), X)
    b = readers.predict(readers.fit_lin(X, Y, 1e-3), X)
    assert np.array_equal(a, b)
    assert np.allclose(a.sum(1), 1.0)
    assert metrics.jsd2(a, Y).mean() < 0.01


def test_rmlp_deterministic_and_learns() -> None:
    X, Y = _soft_targets(300, 3)
    cfg = {"hidden": 16, "dropout": 0.1, "lr": 1e-2, "weight_decay": 1e-4, "batch_size": 32, "patience": 5,
           "max_epochs": 40, "stop_frac": 0.15, "grad_clip": 1.0, "seeds": [0, 1]}
    groups = [f"p{i // 2}" for i in range(len(X))]
    a = readers.predict(readers.fit_mlp(X, Y, groups, cfg), X)
    b = readers.predict(readers.fit_mlp(X, Y, groups, cfg), X)
    assert np.allclose(a, b, atol=1e-12)
    assert np.allclose(a.sum(1), 1.0)
    const = np.tile(Y.mean(0), (len(Y), 1))
    assert metrics.jsd2(a, Y).mean() < 0.5 * metrics.jsd2(const, Y).mean()


def test_grouped_slice_keeps_groups_whole() -> None:
    groups = [f"p{i // 3}" for i in range(300)]
    mask = readers.grouped_slice(groups, 0.15, 0)
    assert 45 <= mask.sum() <= 48
    g = np.asarray(groups)
    for p in set(g[mask]):
        assert mask[g == p].all()


@pytest.mark.skipif(not BUILT, reason="legacy feature cache not built")
def test_rlin_reproduces_legacy_output_reader() -> None:
    """R-LIN on the legacy 25 output features (15 log-probs + 10 agreements), legacy split: 0.047 +/- 0.001."""
    df = data.load_dev_labels()
    uids = df["uid"].tolist()
    Y = df[data.LABEL_COLS].to_numpy()
    lp = np.stack([features.rung_block("R2", m, "A", uids) for m in features.PANEL], 1).reshape(len(uids), 15)
    lab = np.stack([features.load(m, "A", "label_idx", uids) for m in features.PANEL], 1)
    agree = np.stack([lab[:, a] == lab[:, b] for a, b in itertools.combinations(range(5), 2)], 1)
    X = np.concatenate([lp, agree.astype(float)], 1)
    tr, st, va = [(df["legacy_split"] == s).to_numpy() for s in ("train", "stop", "val")]
    Z = preprocess.transform(preprocess.fit(X[tr]), X)
    best = None
    for lam in [1e-4, 1e-3, 1e-2, 1e-1, 1.0]:
        r = readers.fit_lin(Z[tr], Y[tr], lam)
        s = metrics.jsd2(readers.predict(r, Z[st]), Y[st]).mean()
        if best is None or s < best[0]:
            best = (s, lam, metrics.jsd2(readers.predict(r, Z[va]), Y[va]).mean())
    assert abs(best[2] - 0.047) <= 0.001
