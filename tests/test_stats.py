"""Statistics: Holm, TOST, sign-flip test, cluster bootstrap, and reproduction of the audit's H1 numbers."""
from __future__ import annotations

import json

import numpy as np
import pytest

from ladder import paths, stats


def test_holm_textbook_example() -> None:
    adj = stats.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})
    assert stats.holm({"x": 0.6, "y": 0.9}) == pytest.approx({"x": 1.0, "y": 1.0})


def test_tost() -> None:
    assert stats.tost([-0.003, 0.0035])
    assert not stats.tost([-0.003, 0.0041])
    assert not stats.tost([-0.004, 0.001])               # the margin itself is outside


def test_sign_flip_extremes() -> None:
    assert stats.sign_flip_p(np.full(50, 0.01), B=2000) == pytest.approx(1 / 2001)
    d = np.concatenate([np.full(50, 0.01), np.full(50, -0.01)])
    assert stats.sign_flip_p(d, B=2000) == 1.0


def test_paired_is_deterministic_and_shaped() -> None:
    rng = np.random.default_rng(3)
    d = rng.normal(0.002, 0.03, 400)
    clusters = np.repeat(np.arange(200), 2)
    a = stats.paired(d, clusters, B=4000, n_boot=2000)
    b = stats.paired(d, clusters, B=4000, n_boot=2000)
    assert a == b
    assert a["ci95"][0] < a["ci90"][0] < a["delta"] < a["ci90"][1] < a["ci95"][1]
    assert a["n_clusters"] == 200 and a["n_items"] == 400


def test_cluster_bootstrap_is_wider_when_clusters_are_correlated() -> None:
    rng = np.random.default_rng(4)
    shared = np.repeat(rng.normal(0, 0.03, 100), 4)          # 4 identical items per cluster
    clusters = np.repeat(np.arange(100), 4)
    single = stats.cluster_bootstrap_means(shared, None, 4000)
    grouped = stats.cluster_bootstrap_means(shared, clusters, 4000)
    assert grouped.std() > 1.5 * single.std()


def test_average_repeats() -> None:
    L = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    assert stats.average_repeats(L).tolist() == [3.0, 4.0]


# --------------------------------------------- reproduction of audit/checks2_output.txt:57-59 ---
LEGACY_REPORT = paths.legacy_reports_dir() / "pretest_controls_report.json"


@pytest.fixture(scope="module")
def h1_differences() -> np.ndarray:
    if not LEGACY_REPORT.is_file():
        pytest.skip("legacy pretest report not available")
    with open(LEGACY_REPORT, "r", encoding="utf-8") as fh:
        losses = json.load(fh)["per_item_val_losses"]
    base = np.asarray(losses["tf_only_mlp_capacity_A"], dtype=np.float64)
    cand = np.asarray(losses["attn_pool_answer_only_A"], dtype=np.float64)
    assert len(base) == len(cand) == 319
    return base - cand


def test_reproduces_audit_delta_and_item_interval(h1_differences: np.ndarray) -> None:
    """Audit: delta=+0.00480, item-bootstrap CI=[+0.00157,+0.00803], p_perm two-sided=0.0036."""
    res = stats.paired(h1_differences, cluster_ids=None)
    assert f"{res['delta']:+.5f}" == "+0.00480"
    assert [f"{x:+.5f}" for x in res["ci95"]] == ["+0.00157", "+0.00803"]
    assert abs(res["p"] - 0.0036) < 0.002                    # plan tolerance for p-values


def test_reproduces_audit_premise_cluster_interval(h1_differences: np.ndarray) -> None:
    """Audit: premise-cluster CI=[+0.00157,+0.00806] from 4,000 resamples (308 premises / 319 items)."""
    if not paths.items_jsonl("mnli").is_file():
        pytest.skip("label-free items not built")
    from ladder import data
    items = data.load_items("mnli").set_index("uid")
    with open(paths.legacy_splits_json(), "r", encoding="utf-8") as fh:
        val_uids = json.load(fh)["val_uids"]                 # order of the report's per-item lists
    premises = items.loc[val_uids, "premise_id"].to_numpy()
    res = stats.paired(h1_differences, cluster_ids=premises)
    assert res["n_clusters"] == 308
    assert abs(res["ci95"][0] - 0.00157) < 1e-4 and abs(res["ci95"][1] - 0.00806) < 1e-4
