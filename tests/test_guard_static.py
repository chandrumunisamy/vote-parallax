"""Static guard: source-code rules that keep sealed labels out of reach (plan/03_architecture.md §5).

Scanned folders: ``ladder/``, ``verify/``, ``kaggle/`` (all production code). Tokens are read with
``tokenize``, so names, strings and comments all count. ``tests/`` is not scanned: tests build their
own synthetic raw files and must call the guard to check that it refuses.
"""
from __future__ import annotations

import io
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCANNED = ["ladder", "verify", "kaggle"]

SEALED_WORD = "vault"
SEALED_ALLOWED = {"ladder/guard.py", "ladder/final_eval.py"}

LABEL_FIELDS = ("label_counter", "label_dist", "majority_label", "label_count", "old_label")
LABEL_ALLOWED = {"ladder/build_inputs.py"}

RAW_FILE_FUNCS = ("legacy_mnli_jsonl", "snli_raw")
RAW_ALLOWED = {"ladder/build_inputs.py", "ladder/paths.py"}

PRIVATE_GUARD = ("_open", "_LockContext", "_make_dummy_setup")
PRIVATE_ALLOWED = {"ladder/guard.py"}


def _python_files() -> list[Path]:
    files: list[Path] = []
    for folder in SCANNED:
        base = ROOT / folder
        if base.is_dir():
            files.extend(sorted(base.rglob("*.py")))
    return files


def _tokens(path: Path) -> list[tuple[int, str]]:
    src = path.read_text(encoding="utf-8")
    out = []
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type in (tokenize.NAME, tokenize.STRING, tokenize.COMMENT, tokenize.FSTRING_MIDDLE):
            out.append((tok.start[0], tok.string))
    return out


def _violations(words: tuple[str, ...], allowed: set[str], exact_name: bool = False) -> list[str]:
    found = []
    for path in _python_files():
        rel = path.relative_to(ROOT).as_posix()
        if rel in allowed:
            continue
        for line, text in _tokens(path):
            low = text.lower()
            for w in words:
                hit = (text == w) if exact_name else (w in low)
                if hit:
                    found.append(f"{rel}:{line}: {w!r} in {text[:60]!r}")
    return found


def test_scanned_folders_exist() -> None:
    assert (ROOT / "ladder" / "guard.py").is_file()
    assert len(_python_files()) >= 10


def test_only_guard_and_final_eval_mention_sealed_folder() -> None:
    assert _violations((SEALED_WORD,), SEALED_ALLOWED) == []


def test_only_build_inputs_mentions_raw_label_fields() -> None:
    assert _violations(LABEL_FIELDS, LABEL_ALLOWED) == []


def test_only_build_inputs_opens_raw_files() -> None:
    assert _violations(RAW_FILE_FUNCS, RAW_ALLOWED) == []


def test_private_guard_helpers_not_used_elsewhere() -> None:
    assert _violations(PRIVATE_GUARD, PRIVATE_ALLOWED, exact_name=True) == []


def test_scanner_catches_a_planted_violation(tmp_path: Path, monkeypatch) -> None:
    """The scanner must not be vacuous: plant a forbidden word and check it is found."""
    pkg = tmp_path / "ladder"
    pkg.mkdir()
    (pkg / "guard.py").write_text("x = 1\n")
    (pkg / "sneaky.py").write_text("# read the VAULT here\nd = rec['label_dist']\n")
    monkeypatch.setattr(sys.modules[__name__], "ROOT", tmp_path)
    assert len(_violations((SEALED_WORD,), SEALED_ALLOWED)) == 1
    assert len(_violations(LABEL_FIELDS, LABEL_ALLOWED)) == 1
