"""Shared helpers for the extraction tests (not a test module)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

LEGACY = Path("C:/Users/<you>/OneDrive/Desktop/crowdpool")


def need_torch() -> None:
    """Skip a test module unless torch, transformers and tokenizers are installed."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("tokenizers")


def write_items(dirpath: Path, n: int = 10, dataset: str = "mnli") -> Path:
    """Label-free synthetic item file with ``n`` short items; returns the folder."""
    dirpath.mkdir(parents=True, exist_ok=True)
    subjects = ["The cat", "A man", "Two kids", "The old woman", "My neighbour", "A dog", "The teacher", "Some birds",
                "The mayor", "A child"]
    verbs = ["sat on the mat", "walked to the market", "read a long book", "painted the fence", "left early",
             "slept all day", "sang a song", "fixed the roof", "ran along the river", "opened the window"]
    with open(dirpath / f"items_{dataset}.jsonl", "w", encoding="utf-8") as fh:
        for i in range(n):
            prem = f"{subjects[i % 10]} {verbs[(i * 3) % 10]} number {i}."
            hyp = f"{subjects[(i + 1) % 10]} did something else {i}."
            fh.write(json.dumps(dict(uid=f"{900 + (i * 7) % 97:03d}{'enc'[i % 3]}", premise=prem, hypothesis=hyp,
                                     premise_id=f"p{i}")) + "\n")
    return dirpath


def load_legacy_modules(tmp: Path):
    """Import the legacy ``ct_config`` and ``ct_prompts`` without writing anything into the legacy folder."""
    import importlib.util
    import sys

    if not (LEGACY / "ct_prompts.py").is_file():
        pytest.skip("legacy folder not available")
    os.environ["CT_OUT"] = str(tmp / "legacy_out")           # legacy config creates this folder at import
    old_flag = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    saved = {k: sys.modules.pop(k) for k in ("ct_config", "ct_prompts") if k in sys.modules}
    sys.path.insert(0, str(LEGACY))
    try:
        import ct_config                                      # noqa: F401
        import ct_prompts
        return ct_prompts
    finally:
        sys.path.remove(str(LEGACY))
        sys.dont_write_bytecode = old_flag
        for k in ("ct_config", "ct_prompts"):
            sys.modules.pop(k, None)
        sys.modules.update(saved)
