"""Items, development labels, premise ids and grouped folds.

Everything here reads the label-free files written by ``python -m ladder.build_inputs items``.
Test labels are not reachable from this module: they exist only in sealed form.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from ladder import paths

LABEL_COLS = ["y_e", "y_n", "y_c"]


class DataError(RuntimeError):
    """Raised when inputs are missing or a safety assertion fails."""


def load_items(dataset: str, inputs_dir: Path | None = None) -> pd.DataFrame:
    """Label-free items: columns uid, premise, hypothesis, premise_id (file order)."""
    path = (inputs_dir / f"items_{dataset}.jsonl") if inputs_dir is not None else paths.items_jsonl(dataset)
    if not path.is_file():
        raise DataError(f"{path} not found; run `python -m ladder.build_inputs items` first")
    return pd.read_json(path, lines=True, dtype={"uid": str})


def load_roles(inputs_dir: Path | None = None) -> dict[str, dict[str, str]]:
    """MNLI uid -> {"role": dev_pool | exemplar | test, "legacy_split": ...}. No labels."""
    path = (inputs_dir / "split_roles_mnli.json") if inputs_dir is not None else paths.split_roles_json()
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def test_uids(inputs_dir: Path | None = None) -> set[str]:
    """MNLI uids held back for the single final evaluation (ids only)."""
    return {u for u, r in load_roles(inputs_dir).items() if r["role"] == "test"}


def load_dev_labels(include_exemplars: bool = False, inputs_dir: Path | None = None) -> pd.DataFrame:
    """Human vote shares for the development pool (1,275 items), sorted by uid.

    Columns: uid, role, legacy_split, premise_id, n_votes, y_e, y_n, y_c.
    Raises ``DataError`` if any returned uid is a test uid.
    """
    path = (inputs_dir / "labels_dev.parquet") if inputs_dir is not None else paths.dev_labels_parquet()
    if not path.is_file():
        raise DataError(f"{path} not found; run `python -m ladder.build_inputs items` first")
    df = pd.read_parquet(path)
    if not include_exemplars:
        df = df[df["role"] == "dev_pool"]
    df = df.sort_values("uid").reset_index(drop=True)
    leaked = set(df["uid"]) & test_uids(inputs_dir)
    if leaked:
        raise DataError(f"{len(leaked)} test uids found in the development labels")
    sums = df[LABEL_COLS].to_numpy().sum(axis=1)
    if not np.allclose(sums, 1.0, atol=1e-9):
        raise DataError("development label rows do not sum to 1")
    return df


def make_folds(uids: Sequence[str], premise_ids: Sequence[str], n_splits: int = 5, seed: int = 11) -> np.ndarray:
    """Fold id (0..n_splits-1) for each item; all items that share a premise share a fold.

    Deterministic for a given seed and independent of the order in which items are passed:
    premises are sorted, shuffled with ``np.random.default_rng(seed)``, then each premise goes to the
    fold that currently holds the fewest items (lowest fold id on ties), which keeps folds balanced.
    """
    uids = [str(u) for u in uids]
    premise_ids = [str(p) for p in premise_ids]
    if len(uids) != len(premise_ids):
        raise ValueError("uids and premise_ids must have the same length")
    if len(set(uids)) != len(uids):
        raise ValueError("uids must be unique")
    groups: dict[str, list[int]] = {}
    for i, p in enumerate(premise_ids):
        groups.setdefault(p, []).append(i)
    if len(groups) < n_splits:
        raise ValueError(f"only {len(groups)} premises for {n_splits} folds")
    order = sorted(groups)
    rng = np.random.default_rng(seed)
    order = [order[i] for i in rng.permutation(len(order))]
    fold = np.full(len(uids), -1, dtype=np.int64)
    sizes = np.zeros(n_splits, dtype=np.int64)
    for p in order:
        f = int(np.argmin(sizes))
        fold[groups[p]] = f
        sizes[f] += len(groups[p])
    return fold
