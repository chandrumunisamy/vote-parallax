"""build_inputs on synthetic raw files: label-free outputs, no label statistics printed, test rows skipped.

Also, when the real inputs have been built, checks the acceptance criteria of task T03 on them.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from ladder import build_inputs, data, guard, paths

ITEM_KEYS = {"uid", "premise", "hypothesis", "premise_id"}


def _raw(uid: str, premise: str, counts: tuple[int, int, int]) -> dict:
    e, n, c = counts
    return {"uid": uid, "label_counter": {"e": e, "n": n, "c": c}, "majority_label": "e",
            "label_dist": [e / 100, n / 100, c / 100], "label_count": [e, n, c], "entropy": 1.0,
            "example": {"uid": uid, "premise": premise, "hypothesis": f"h-{uid}", "source": "x"},
            "old_label": "e", "old_labels": ["entailment"] * 5}


@pytest.fixture()
def synthetic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """1,599 fake MNLI items with the plan's role sizes, and 1,514 fake SNLI items."""
    monkeypatch.setattr(build_inputs, "EXPECTED_ROLES", {"dev_pool": 1275, "exemplar": 3, "test": 321})
    uids = [f"{i}x" for i in range(1599)]
    ex = uids[:3]
    dev = uids[:959]
    val = uids[959:959 + 319]
    test = uids[959 + 319:]
    # unusual vote counts on test rows so we can check they never reach any output
    rows = [_raw(u, f"premise {i // 3}", (41, 37, 22) if u in test else (50, 30, 20)) for i, u in enumerate(uids)]
    mnli = tmp_path / "mnli.jsonl"
    mnli.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps({"dev_uids": dev, "val_uids": val, "test_uids": test}))
    exemplars = tmp_path / "ex.json"
    exemplars.write_text(json.dumps({k: {"uid": u} for k, u in zip(("ENTAILMENT", "NEUTRAL", "CONTRADICTION"), ex)}))
    snli = tmp_path / "snli.jsonl"
    snli.write_text("\n".join(json.dumps(_raw(f"s{i}", f"sp {i}", (13, 29, 58))) for i in range(1514)) + "\n",
                    encoding="utf-8")
    fit = tmp_path / "pca_manifest.json"
    fit.write_text(json.dumps({"fit_uids": dev[3:816]}))
    return dict(mnli=mnli, splits=splits, exemplars=exemplars, snli=snli, fit=fit, out=tmp_path / "inputs",
                test=set(test))


def test_build_items_outputs_are_label_free(synthetic: dict, capsys: pytest.CaptureFixture) -> None:
    s = synthetic
    summary = build_inputs.build_items(s["mnli"], s["splits"], s["exemplars"], s["snli"], s["out"], s["fit"])
    assert summary["dev_pool"] == 1275 and summary["exemplars"] == 3 and summary["items_snli"] == 1514
    for name in ("items_mnli.jsonl", "items_snli.jsonl"):
        for line in (s["out"] / name).read_text(encoding="utf-8").splitlines():
            assert set(json.loads(line)) == ITEM_KEYS
    roles = json.loads((s["out"] / "split_roles_mnli.json").read_text())
    assert all(set(v) == {"role", "legacy_split"} for v in roles.values())
    dev = pd.read_parquet(s["out"] / "labels_dev.parquet")
    assert len(dev) == 1278 and not (set(dev["uid"]) & s["test"])
    assert (dev["y_e"] != 0.41).all()                      # test vote shares never written
    legacy = dev[dev["role"] == "dev_pool"]["legacy_split"].value_counts().to_dict()
    assert legacy == {"train": 813, "stop": 143, "val": 319}


def test_build_items_prints_no_label_statistic(synthetic: dict, capsys: pytest.CaptureFixture) -> None:
    s = synthetic
    summary = build_inputs.build_items(s["mnli"], s["splits"], s["exemplars"], s["snli"], s["out"], s["fit"])
    for v in summary.values():
        assert isinstance(v, (int, bool))                  # counts and flags only
    printed = capsys.readouterr().out
    assert printed == ""                                   # the library function prints nothing


def test_load_dev_labels_on_synthetic(synthetic: dict) -> None:
    s = synthetic
    build_inputs.build_items(s["mnli"], s["splits"], s["exemplars"], None, s["out"], s["fit"])
    df = data.load_dev_labels(inputs_dir=s["out"])
    assert len(df) == 1275 and not (set(df["uid"]) & s["test"])
    assert len(data.load_dev_labels(include_exemplars=True, inputs_dir=s["out"])) == 1278


def test_seal_then_open_only_through_lock(synthetic: dict, tmp_path: Path) -> None:
    s = synthetic
    target = tmp_path / "sealed"
    key, hashes = build_inputs.seal_labels(s["mnli"], s["splits"], s["exemplars"], s["snli"], target_dir=target)
    assert set(hashes) == {"labels_mnli_test.enc", "labels_snli.enc"}
    for f in target.glob("*.enc"):
        raw = f.read_bytes()
        assert b'"counts"' not in raw and b"{" not in raw   # ciphertext only
    with pytest.raises(guard.GuardError):                   # re-running the seal step is refused
        build_inputs.seal_labels(s["mnli"], s["splits"], s["exemplars"], s["snli"], target_dir=target)


def test_premise_id_groups_same_text() -> None:
    assert build_inputs.premise_id(" a b ") == build_inputs.premise_id("a b")
    assert build_inputs.premise_id("a b") != build_inputs.premise_id("a  b")


# ----------------------------------------------------------------- real inputs (if built) ---
real = pytest.mark.skipif(not paths.dev_labels_parquet().is_file(),
                          reason="real inputs not built; run python -m ladder.build_inputs items")


@real
def test_real_dev_labels_acceptance() -> None:
    df = data.load_dev_labels()
    assert len(df) == 1275
    assert not (set(df["uid"]) & data.test_uids())


@real
def test_real_items_have_no_label_fields() -> None:
    for ds, n in (("mnli", 1599), ("snli", 1514)):
        if not paths.items_jsonl(ds).is_file():
            continue
        lines = paths.items_jsonl(ds).read_text(encoding="utf-8").splitlines()
        assert len(lines) == n
        assert all(set(json.loads(x)) == ITEM_KEYS for x in lines)
