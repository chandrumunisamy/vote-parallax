"""The V03 verifier must reject fold layouts that are not 3 repeats of 5-fold premise-grouped cross-fitting."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "v03", Path(__file__).resolve().parent.parent / "verify" / "v03_headline.py")
v03 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v03)


def _grouped(prem: np.ndarray, seed: int) -> np.ndarray:
    uniq = np.unique(prem)
    order = np.random.default_rng(seed).permutation(len(uniq))
    fold_of = {p: i % 5 for p, i in zip(uniq[order], range(len(uniq)))}
    return np.array([fold_of[p] for p in prem])


def test_valid_layout_passes_and_attacks_fail() -> None:
    prem = np.array([f"p{i // 2}" for i in range(400)])
    good = [_grouped(prem, s) for s in (11, 22, 33)]
    assert v03.fold_structure_ok(good, prem)
    assert not v03.fold_structure_ok([np.zeros(400, dtype=int)] * 3, prem)        # every fold id zero
    assert not v03.fold_structure_ok(good[:2], prem)                                 # a repeat missing
    assert not v03.fold_structure_ok([good[0]] * 3, prem)                            # repeats identical
    renamed = [good[0], (good[0] + 1) % 5, (good[0] + 2) % 5]                        # one partition, renamed
    assert not v03.fold_structure_ok(renamed, prem)
    split = good[0].copy()
    split[1] = (split[0] + 1) % 5                                                    # premise p0 split
    assert not v03.fold_structure_ok([split, good[1], good[2]], prem)
    four = np.where(good[0] == 4, 3, good[0])                                        # only 4 folds
    assert not v03.fold_structure_ok([four, good[1], good[2]], prem)
