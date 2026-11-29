"""Encoder baseline helpers (T14) that run without a GPU."""
from __future__ import annotations

from ladder.baselines import encoder


def test_label_order_from_id2label() -> None:
    # roberta-large-mnli: {0: CONTRADICTION, 1: NEUTRAL, 2: ENTAILMENT}
    assert encoder.label_order({0: "CONTRADICTION", 1: "NEUTRAL", 2: "ENTAILMENT"}) == [2, 1, 0]
    assert encoder.label_order({"0": "entailment", "1": "neutral", "2": "contradiction"}) == [0, 1, 2]


def test_part_key_depends_on_recipe_and_items() -> None:
    uids = ["a", "b", "c"]
    base = encoder.part_key("m", encoder.recipe(), uids)
    assert base == encoder.part_key("m", encoder.recipe(), list(reversed(uids)))       # order-free
    assert base != encoder.part_key("m", encoder.recipe(3e-6), uids)                   # recipe matters
    assert base != encoder.part_key("m", encoder.recipe(), ["a", "b"])                 # items matter
    assert base != encoder.part_key("other", encoder.recipe(), uids)                   # model matters


def test_select_by_stop_ce_uses_best_epoch() -> None:
    # lr 1e-5 reaches 0.70 at epoch 0; lr 3e-6 reaches 0.68 at epoch 3 -> 3e-6 is chosen
    assert encoder.select_by_stop_ce({1e-5: [0.70, 0.72, 0.75], 3e-6: [0.74, 0.71, 0.69, 0.68]}) == 3e-6
    assert encoder.select_by_stop_ce({1e-5: [0.60], 3e-6: [0.60]}) == 1e-5            # tie: first listed


def test_load_part_refuses_other_checkpoint(tmp_path) -> None:
    import json

    import numpy as np
    import pytest

    path = tmp_path / "part.npz"
    np.savez(path, P_ho=np.full((2, 3), 1 / 3), uid=np.array(["a", "b"]),
             meta=json.dumps({"checkpoint_revision": "abc"}))
    P, meta = encoder.load_part(path, ["a", "b"], revision="abc")
    assert P.shape == (2, 3) and meta["checkpoint_revision"] == "abc"
    with pytest.raises(ValueError, match="checkpoint"):
        encoder.load_part(path, ["a", "b"], revision="def")
    with pytest.raises(ValueError, match="uids"):
        encoder.load_part(path, ["b", "a"], revision="abc")
