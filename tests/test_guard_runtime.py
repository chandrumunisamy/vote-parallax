"""Runtime guard: the lock refuses every caller except final_eval and runs at most once."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ladder import guard


def test_open_from_a_test_is_refused_and_leaves_no_lock(tmp_path: Path) -> None:
    before = guard.lock_path().exists()
    with pytest.raises(guard.GuardError, match="condition 1"):
        guard.open_vault(tmp_path / "LOCKED_PROTOCOL.json")
    assert guard.lock_path().exists() == before          # refusal never creates the lock


def test_open_refused_even_with_env_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(guard.UNBLIND_ENV, guard.UNBLIND_VALUE)
    with pytest.raises(guard.GuardError, match="condition 1"):
        guard.open_vault(tmp_path / "LOCKED_PROTOCOL.json")


def test_dry_run_exercises_every_condition() -> None:
    assert guard.dry_run(verbose=True)


def test_seal_refuses_overwrite_and_unknown_names(tmp_path: Path) -> None:
    key = guard.new_key()
    guard.seal("labels_snli", {"a": [1, 2, 3]}, key, tmp_path)
    with pytest.raises(guard.GuardError):
        guard.seal("labels_snli", {"a": [1, 2, 3]}, key, tmp_path)
    with pytest.raises(guard.GuardError):
        guard.seal("anything_else", {}, key, tmp_path)


def test_sealed_file_is_not_plaintext(tmp_path: Path) -> None:
    key = guard.new_key()
    out = guard.seal("labels_mnli_test", {"uid-123": [11, 22, 67]}, key, tmp_path)
    raw = out.read_bytes()
    assert b"uid-123" not in raw                          # ciphertext only: no uid, no JSON structure
    assert b"{" not in raw and b"[" not in raw
