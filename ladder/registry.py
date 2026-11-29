"""Append-only results registry, one JSON line per run (task T09).

Row: run_id, experiment_id, name, config, config_hash, git_sha, dirty, input_hashes, n_items, metrics,
pred_path, created_at.  ``run_id = {experiment_id}-{config_hash[:8]}-{git_sha[:8]}``.
A run made from a tree with uncommitted changes to tracked files is logged with ``dirty: true`` and must
never be cited in a report.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from ladder import paths


def config_hash(config: dict[str, Any]) -> str:
    """sha256 of the canonical JSON of a config (sorted keys, no whitespace)."""
    text = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def git_state() -> tuple[str, bool]:
    """(HEAD sha, dirty) for the repository; dirty means tracked files differ from HEAD."""
    root = paths.repo_root()
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                             check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root,
                                capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "nogit000", True
    return sha, bool(status)


def make_run_id(experiment_id: str, config: dict[str, Any], sha: str) -> str:
    return f"{experiment_id}-{config_hash(config)[:8]}-{sha[:8]}"


def log_run(row: dict[str, Any], registry: Path | None = None) -> None:
    """Append one row; refuses to append a second row with the same run_id."""
    registry = registry or paths.registry_jsonl()
    registry.parent.mkdir(parents=True, exist_ok=True)
    if any(r["run_id"] == row["run_id"] for r in read(registry)):
        raise ValueError(f"run_id {row['run_id']} already in the registry")
    row = {**row, "created_at": _dt.datetime.now().isoformat(timespec="seconds")}
    with open(registry, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True, default=float) + "\n")


def read(registry: Path | None = None) -> list[dict[str, Any]]:
    registry = registry or paths.registry_jsonl()
    if not registry.is_file():
        return []
    with open(registry, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def find(run_id: str, registry: Path | None = None) -> dict[str, Any] | None:
    for row in read(registry):
        if row["run_id"] == run_id:
            return row
    return None
