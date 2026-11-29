"""Legacy feature cache (T06): shapes, finiteness, uid alignment, rung blocks, manifest hashes.

Skipped when the cache has not been built (``python -m ladder.features build legacy``).
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from ladder import data, features, paths

SRC = features.source("legacy")
BUILT = all((SRC.cache_dir(m, c) / "uid.npy").is_file() for m in features.PANEL for c in features.CONDS)
pytestmark = pytest.mark.skipif(not BUILT, reason="legacy feature cache not built")


def test_shapes_finite_and_aligned() -> None:
    ref = np.load(SRC.cache_dir("qwen", "A") / "uid.npy")
    assert len(ref) == 1599 and len(set(ref.tolist())) == 1599
    assert (np.sort(ref) == ref).all()
    for m in features.PANEL:
        for c in features.CONDS:
            d = SRC.cache_dir(m, c)
            assert np.array_equal(np.load(d / "uid.npy"), ref)
            for key in ("h_last_answer_pos", "h_mid_answer_pos"):
                arr = np.load(d / f"{key}.npy", mmap_mode="r")
                assert arr.shape == (1599, features.WIDTH[m])
                assert np.isfinite(arr).all()
            lp = np.load(d / "tf_logp.npy")
            assert lp.shape == (1599, 3) and np.isfinite(lp).all()
            assert np.allclose(np.exp(lp).sum(1), 1.0, atol=1e-3)     # renormalised over the three labels


def test_load_follows_requested_order_and_rungs() -> None:
    uids = data.load_dev_labels()["uid"].tolist()
    rev = uids[::-1]
    a = features.load("olmo", "A", "tf_logp", uids)
    b = features.load("olmo", "A", "tf_logp", rev)
    assert np.array_equal(a[::-1], b)
    r1 = features.rung_block("R1", "gemma", "A", uids)
    assert r1.shape == (len(uids), 3) and (r1.sum(1) == 1).all()
    assert features.rung_block("R4", "mistral", "C", uids[:10]).shape == (10, 4096)
    assert features.rung_block("R5", "qwen", "A", uids[:10]).shape == (10, 3584)
    with pytest.raises(features.FeatureError):
        features.rung_block("R3", "qwen", "A", uids[:10])
    with pytest.raises(features.FeatureError):
        features.load("qwen", "A", "tf_logp", ["not-a-uid"])


def test_manifest_hashes_reproducible() -> None:
    manifest = json.loads(paths.manifest_json().read_text("utf-8"))
    entry = next(e for e in manifest["legacy"] if e["model"] == "granite" and e["cond"] == "A")
    for key in ("tf_logp", "label_idx", "uid"):
        path = SRC.cache_dir("granite", "A") / f"{key}.npy"
        assert features._sha256(path) == entry["files"][key]["sha256"]
