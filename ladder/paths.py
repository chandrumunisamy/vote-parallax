"""Every filesystem path the project uses, resolved in one place.

Resolution order for each path:
1. an environment variable (``LADDER_ROOT``, ``LADDER_LEGACY_ROOT``, ``LADDER_ARTIFACTS``);
2. the value in ``configs/base.yaml``;
3. a default relative to the repository root.

Nothing here touches the disk at import time except reading ``configs/base.yaml``
when a function is called. Paths for sealed labels are deliberately *not* defined
here: only ``ladder/guard.py`` knows them.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml


def repo_root() -> Path:
    """Root of the ladder repository (the folder that holds ``configs/``)."""
    env = os.environ.get("LADDER_ROOT")
    if env:
        return Path(env).resolve()
    return Path(__file__).resolve().parent.parent


@lru_cache(maxsize=1)
def base_config() -> dict[str, Any]:
    """Parsed ``configs/base.yaml``."""
    with open(repo_root() / "configs" / "base.yaml", "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (repo_root() / path).resolve()


def legacy_root() -> Path:
    """Read-only legacy project folder. Never write here."""
    env = os.environ.get("LADDER_LEGACY_ROOT")
    return Path(env).resolve() if env else _resolve(base_config()["paths"]["legacy_root"])


def legacy_data_dir() -> Path:
    return legacy_root() / "data"


def legacy_mnli_jsonl() -> Path:
    """Raw ChaosNLI-MNLI file. Holds labels for all items: only ``build_inputs`` may open it."""
    return legacy_data_dir() / "chaosNLI_mnli_m.jsonl"


def legacy_splits_json() -> Path:
    return legacy_data_dir() / "locked_data_splits.json"


def legacy_exemplars_json() -> Path:
    return legacy_data_dir() / "icl_exemplars.json"


def legacy_vec_dir() -> Path:
    """Legacy cached feature chunks (``ctv2/vec/{model}_{cond}/chunk_XXX.npz``)."""
    return legacy_root() / "ctv2" / "vec"


def legacy_reports_dir() -> Path:
    return legacy_root() / "reports"


def snli_raw() -> Path:
    """Raw ChaosNLI-SNLI file. Holds labels: only ``build_inputs`` may open it."""
    env = os.environ.get("LADDER_SNLI_RAW")
    return Path(env).resolve() if env else _resolve(base_config()["data"]["snli_raw"])


def legacy_pca_manifest() -> Path:
    """Legacy ``pca_manifest.json`` (813 fit uids), copied in T00."""
    return _resolve(base_config()["data"]["legacy_pca_manifest"])


def artifacts() -> Path:
    env = os.environ.get("LADDER_ARTIFACTS")
    return Path(env).resolve() if env else _resolve(base_config()["paths"]["artifacts"])


def inputs_dir() -> Path:
    """Label-free items and development labels written by ``build_inputs``."""
    return artifacts() / "inputs"


def items_jsonl(dataset: str) -> Path:
    if dataset not in ("mnli", "snli"):
        raise ValueError(f"unknown dataset {dataset!r}")
    return inputs_dir() / f"items_{dataset}.jsonl"


def dev_labels_parquet() -> Path:
    return inputs_dir() / "labels_dev.parquet"


def split_roles_json() -> Path:
    """uid -> role (dev_pool / exemplar / test) for MNLI; contains no labels."""
    return inputs_dir() / "split_roles_mnli.json"


def features_v3_dir() -> Path:
    return artifacts() / "features_v3"


def folds_dir() -> Path:
    return artifacts() / "folds"


def runs_dir() -> Path:
    return artifacts() / "runs"


def frozen_dir() -> Path:
    return artifacts() / "frozen"


def registry_jsonl() -> Path:
    return artifacts() / "registry.jsonl"


def manifest_json() -> Path:
    return artifacts() / "MANIFEST.json"


def protocol_dir() -> Path:
    return repo_root() / "protocol"


def docs_dir() -> Path:
    return repo_root() / "docs"
