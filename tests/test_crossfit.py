"""Cross-fitting and registry (T09): no leakage from held-out rows, determinism, registry rules."""
from __future__ import annotations

import numpy as np
import pytest

from ladder import crossfit, data, readers, registry


def _synthetic(n_premises: int = 120, seed: int = 0):
    rng = np.random.default_rng(seed)
    sizes = rng.integers(1, 4, n_premises)
    prem = [f"p{i}" for i, s in enumerate(sizes) for _ in range(s)]
    uids = [f"u{i:04d}" for i in range(len(prem))]
    n = len(uids)
    signal = rng.normal(size=(n, 4))
    Y = readers.softmax(signal @ rng.normal(size=(4, 3)) + 0.3 * rng.normal(size=(n, 3)))
    narrow = signal[:, :3] + 0.1 * rng.normal(size=(n, 3))
    wide = np.concatenate([signal, rng.normal(size=(n, 96))], axis=1)       # 100 columns -> PCA to k
    return uids, prem, Y, narrow, wide


CFG = crossfit.FitConfig(k=8, lambdas=(1e-3, 1e-1, 1.0))


def test_feature_equal_to_target_on_heldout_rows_changes_nothing() -> None:
    uids, prem, Y, narrow, wide = _synthetic()
    fold = data.make_folds(uids, prem, 5, 11)
    tr, ho = fold != 0, fold == 0
    leak_off = np.zeros((len(Y), 1))
    leak_on = leak_off.copy()
    leak_on[ho, 0] = Y[ho, 0]
    wide_on = wide.copy()
    wide_on[ho, -3:] = Y[ho]                      # the leak also sits inside a block that goes through PCA
    wide_off = wide.copy()
    wide_off[:, -3:] = 0.0
    wide_on[tr, -3:] = 0.0
    a, _ = crossfit.fit_predict_fold([narrow, wide_off, leak_off], Y, tr, ho, uids, prem, CFG, 11)
    b, _ = crossfit.fit_predict_fold([narrow, wide_on, leak_on], Y, tr, ho, uids, prem, CFG, 11)
    assert np.allclose(a, b, atol=1e-10)


def test_heldout_targets_are_never_used() -> None:
    uids, prem, Y, narrow, wide = _synthetic(seed=1)
    fold = data.make_folds(uids, prem, 5, 22)
    tr, ho = fold != 2, fold == 2
    Y2 = Y.copy()
    Y2[ho] = Y[ho][np.random.default_rng(0).permutation(int(ho.sum()))]
    for reader in ("lin", "const", "temp"):
        cfg = crossfit.FitConfig(reader=reader, k=8, lambdas=(1e-3, 1e-1, 1.0))
        blocks = [narrow, wide] if reader == "lin" else [np.log(Y + 1e-3), np.log(Y[:, ::-1] + 1e-3)]
        a, _ = crossfit.fit_predict_fold(blocks, Y, tr, ho, uids, prem, cfg, 22)
        b, _ = crossfit.fit_predict_fold(blocks, Y2, tr, ho, uids, prem, cfg, 22)
        assert np.allclose(a, b, atol=1e-10), reader


def test_other_heldout_features_do_not_move_a_prediction() -> None:
    uids, prem, Y, narrow, wide = _synthetic(seed=2)
    fold = data.make_folds(uids, prem, 5, 33)
    tr, ho = fold != 1, fold == 1
    i = int(np.flatnonzero(ho)[0])
    wide2 = wide.copy()
    others = ho.copy()
    others[i] = False
    wide2[others] = 50.0 * np.random.default_rng(1).normal(size=(int(others.sum()), wide.shape[1]))
    a, _ = crossfit.fit_predict_fold([narrow, wide], Y, tr, ho, uids, prem, CFG, 33)
    b, _ = crossfit.fit_predict_fold([narrow, wide2], Y, tr, ho, uids, prem, CFG, 33)
    assert np.allclose(a[0], b[0], atol=1e-10)


def test_oof_is_deterministic_and_covers_every_item(tmp_path) -> None:
    uids, prem, Y, narrow, wide = _synthetic(seed=3)
    cache = crossfit.BlockCache(tmp_path)
    P1, f1, _ = crossfit.oof([narrow, wide], Y, uids, prem, CFG, (11, 22), cache=cache, keys=["n", "w"])
    P2, f2, _ = crossfit.oof([narrow, wide], Y, uids, prem, CFG, (11, 22), cache=cache, keys=["n", "w"])
    P3, _, _ = crossfit.oof([narrow, wide], Y, uids, prem, CFG, (11, 22))
    assert np.array_equal(P1, P2) and np.array_equal(f1, f2)
    assert np.allclose(P1, P3, atol=1e-12)                 # cached and uncached PCA agree
    assert np.allclose(P1.sum(-1), 1.0)
    const = crossfit.oof([narrow], Y, uids, prem, crossfit.FitConfig(reader="const"), (11,))[0]
    assert crossfit.summarise(P1, Y)["jsd2"] < crossfit.summarise(const, Y)["jsd2"]


def test_shuffled_targets_fall_to_constant() -> None:
    uids, prem, Y, narrow, wide = _synthetic(n_premises=300, seed=4)
    cfg = crossfit.FitConfig(k=8, lambdas=(1e-3, 1e-1, 1.0, 10.0), shuffle_targets_seed=5)
    P, _, _ = crossfit.oof([narrow, wide], Y, uids, prem, cfg, (11,))
    const = crossfit.oof([narrow], Y, uids, prem, crossfit.FitConfig(reader="const"), (11,))[0]
    good = crossfit.oof([narrow, wide], Y, uids, prem, CFG, (11,))[0]
    s, c, g = (crossfit.summarise(x, Y)["jsd2"] for x in (P, const, good))
    assert abs(s - c) < 0.01 and g < c


def test_registry_rules(tmp_path) -> None:
    reg = tmp_path / "registry.jsonl"
    cfg = {"b": 1, "a": [1, 2]}
    assert registry.config_hash(cfg) == registry.config_hash({"a": [1, 2], "b": 1})
    rid = registry.make_run_id("E1", cfg, "0123456789abcdef")
    assert rid.startswith("E1-") and rid.endswith("-01234567")
    registry.log_run({"run_id": rid, "metrics": {"jsd2": 0.04}}, reg)
    with pytest.raises(ValueError):
        registry.log_run({"run_id": rid, "metrics": {}}, reg)
    assert registry.find(rid, reg)["metrics"]["jsd2"] == 0.04
