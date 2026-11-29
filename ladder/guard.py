"""The only code allowed to open the sealed label files; implements the single-use lock (task T03).

Why this file exists
--------------------
MNLI test labels and every SNLI label are kept encrypted in ``vault/``. They may be read
exactly once, by ``ladder/final_eval.py``, after the protocol is frozen and signed. This
module is the single doorway. It checks, in this order (``plan/03_architecture.md`` §5):

1. the caller is the module ``ladder.final_eval`` (the file ``ladder/final_eval.py`` of this repo);
2. the environment variable ``LADDER_UNBLIND`` equals ``I-UNDERSTAND-THIS-RUNS-ONCE``;
3. the git tree is clean and ``HEAD`` equals the commit written in the protocol;
4. the sha256 of every frozen artifact listed in the protocol matches;
5. the lock file ``protocol/LOCK_CONSUMED`` does not exist;
6. it then creates ``LOCK_CONSUMED`` exclusively and flushes it to disk **before** any label is read;
7. it asks the key holder to type the key (``getpass``), decrypts, and returns the labels.

Honest limit: ChaosNLI is public, so no lock can make looking impossible. This one prevents
accidents and makes any breach visible in the lock file and in git history.

Static rules enforced by ``tests/test_guard_static.py``: no module other than this one and
``final_eval.py`` mentions the word "vault", and no module other than this one and the test files
uses the private helpers below (names starting with an underscore).
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import inspect
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from cryptography.fernet import Fernet, InvalidToken

from ladder import paths

UNBLIND_ENV = "LADDER_UNBLIND"
UNBLIND_VALUE = "I-UNDERSTAND-THIS-RUNS-ONCE"
ALLOWED_CALLER = "ladder.final_eval"
SEALED_NAMES = ("labels_mnli_test", "labels_snli")


class GuardError(RuntimeError):
    """Raised whenever a lock condition is not met. No label has been read when this is raised."""


# --------------------------------------------------------------------------- locations ---
def vault_dir() -> Path:
    """Folder that holds the encrypted label files (git-ignored)."""
    return paths.repo_root() / "vault"


def lock_path() -> Path:
    """Single-use lock file. Its existence means the labels have been opened once."""
    return paths.protocol_dir() / "LOCK_CONSUMED"


# --------------------------------------------------------------------------- sealing ---
def new_key() -> bytes:
    """A fresh random key (Fernet: AES-128-CBC with HMAC-SHA256)."""
    return Fernet.generate_key()


def seal(name: str, payload: dict[str, Any], key: bytes, target_dir: Path | None = None) -> Path:
    """Encrypt ``payload`` (JSON-serialisable) to ``<vault>/<name>.enc``.

    Refuses to overwrite an existing file, so sealed labels cannot be silently replaced
    or re-derived by re-running ``build_inputs``.
    """
    if name not in SEALED_NAMES:
        raise GuardError(f"unknown sealed file name {name!r}")
    folder = target_dir if target_dir is not None else vault_dir()
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"{name}.enc"
    if out.exists():
        raise GuardError(f"{out} already exists; sealed files are written once and never overwritten")
    token = Fernet(key).encrypt(json.dumps(payload, sort_keys=True).encode("utf-8"))
    with open(out, "xb") as fh:                     # 'x' = fail if the file appeared meanwhile
        fh.write(token)
        fh.flush()
        os.fsync(fh.fileno())
    return out


def sealed_file_hashes(folder: Path | None = None) -> dict[str, str]:
    """sha256 of each encrypted file (for the protocol). Reading ciphertext reveals nothing."""
    folder = folder if folder is not None else vault_dir()
    return {p.name: _sha256(p) for p in sorted(folder.glob("*.enc"))}


# --------------------------------------------------------------------------- the lock ---
@dataclass(frozen=True)
class _LockContext:
    """Everything the lock checks, made explicit so the dry run can exercise each condition."""

    root: Path               # git repository whose state is checked; frozen paths are relative to it
    sealed_dir: Path
    lock_file: Path
    protocol_path: Path
    caller: str              # module name of the function that called open_vault
    caller_file: Path | None
    env_value: str | None


def open_vault(protocol_path: str | Path) -> dict[str, Any]:
    """Open the sealed labels once. Only ``ladder/final_eval.py`` may call this.

    Returns ``{"labels_mnli_test": {...}, "labels_snli": {...}}``.
    Raises ``GuardError`` (before any label is read) if any lock condition fails.
    """
    frame = inspect.currentframe()
    caller_frame = frame.f_back if frame is not None else None
    caller, caller_file = _identify(caller_frame)
    root = paths.repo_root()
    ctx = _LockContext(
        root=root,
        sealed_dir=vault_dir(),
        lock_file=lock_path(),
        protocol_path=Path(protocol_path).resolve(),
        caller=caller,
        caller_file=caller_file,
        env_value=os.environ.get(UNBLIND_ENV),
    )
    expected_file = (root / "ladder" / "final_eval.py").resolve()
    return _open(ctx, read_key=lambda: getpass.getpass("Key holder, type the key: ").encode("ascii"),
                 expected_caller_file=expected_file)


def _identify(frame: Any) -> tuple[str, Path | None]:
    """Module name and file of a stack frame. ``python -m ladder.final_eval`` runs as ``__main__``,
    so the module spec name is preferred over ``__name__``."""
    if frame is None:
        return "<unknown>", None
    g = frame.f_globals
    spec = g.get("__spec__")
    name = spec.name if spec is not None and getattr(spec, "name", None) else g.get("__name__", "<unknown>")
    file = g.get("__file__")
    return name, (Path(file).resolve() if file else None)


def _open(ctx: _LockContext, read_key: Callable[[], bytes], expected_caller_file: Path) -> dict[str, Any]:
    """Run the lock checks in order, consume the lock, then decrypt. See module docstring."""
    # 1. caller
    if ctx.caller != ALLOWED_CALLER or ctx.caller_file is None or ctx.caller_file != expected_caller_file:
        raise GuardError(f"condition 1 failed: caller is {ctx.caller!r} ({ctx.caller_file}); "
                         f"only {ALLOWED_CALLER} may open the sealed labels")
    # 2. explicit intent
    if ctx.env_value != UNBLIND_VALUE:
        raise GuardError(f"condition 2 failed: set {UNBLIND_ENV}={UNBLIND_VALUE} to confirm a single run")
    # 3. protocol and git state
    protocol = _read_protocol(ctx.protocol_path)
    status = _git(ctx.root, "status", "--porcelain")
    if status.strip():
        raise GuardError("condition 3 failed: git tree is not clean:\n" + status)
    head = _git(ctx.root, "rev-parse", "HEAD").strip()
    if head != protocol["commit"]:
        raise GuardError(f"condition 3 failed: HEAD {head} != protocol commit {protocol['commit']}")
    # 4. frozen artifacts unchanged
    for rel, expected in sorted(protocol["frozen"].items()):
        target = ctx.root / rel
        if not target.is_file():
            raise GuardError(f"condition 4 failed: frozen artifact missing: {rel}")
        actual = _sha256(target)
        if actual != expected:
            raise GuardError(f"condition 4 failed: sha256 mismatch for {rel}: {actual} != {expected}")
    for name in SEALED_NAMES:
        if not (ctx.sealed_dir / f"{name}.enc").is_file():
            raise GuardError(f"condition 4 failed: sealed file {name}.enc not found")
    # 5 + 6. consume the lock before anything is decrypted
    record = {
        "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": head,
        "protocol_sha256": _sha256(ctx.protocol_path),
        "caller": ctx.caller,
    }
    ctx.lock_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(ctx.lock_file, "x", encoding="utf-8") as fh:   # exclusive create
            json.dump(record, fh, indent=2)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
    except FileExistsError:
        raise GuardError(f"condition 5 failed: {ctx.lock_file} exists; the labels were already opened once")
    # 7. key holder types the key; decrypt
    fernet = Fernet(read_key())
    out: dict[str, Any] = {}
    for name in SEALED_NAMES:
        try:
            out[name] = json.loads(fernet.decrypt((ctx.sealed_dir / f"{name}.enc").read_bytes()))
        except InvalidToken:
            raise GuardError("wrong key: the lock is now consumed; record this in docs/review_log.md "
                             "and ask the supervisor how to proceed")
    return out


def _read_protocol(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise GuardError(f"condition 3 failed: protocol file not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        protocol = json.load(fh)
    for key in ("commit", "frozen"):
        if key not in protocol:
            raise GuardError(f"condition 3 failed: protocol lacks {key!r}")
    return protocol


def _git(root: Path, *args: str) -> str:
    res = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
    if res.returncode != 0:
        raise GuardError(f"git {' '.join(args)} failed in {root}: {res.stderr.strip()}")
    return res.stdout


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------- dry run ---
def _make_dummy_setup(base: Path) -> tuple[_LockContext, bytes, Path]:
    """A throwaway git repo with one frozen file, a protocol, and a dummy sealed folder.

    Contains no real labels: the payloads are made-up numbers.
    """
    root = base / "repo"
    (root / "frozen").mkdir(parents=True)
    (root / "frozen" / "reader.bin").write_bytes(b"dummy frozen reader")
    for args in (("init", "-q"), ("config", "user.email", "dry-run@example.invalid"),
                 ("config", "user.name", "dry-run"), ("config", "commit.gpgsign", "false"),
                 ("add", "-A"), ("commit", "-q", "-m", "dummy")):
        _git(root, *args)
    head = _git(root, "rev-parse", "HEAD").strip()
    protocol_path = base / "LOCKED_PROTOCOL.json"            # outside the repo so the tree stays clean
    protocol_path.write_text(json.dumps({"commit": head,
                                         "frozen": {"frozen/reader.bin": _sha256(root / "frozen" / "reader.bin")}}))
    key = new_key()
    sealed = base / "sealed"
    seal("labels_mnli_test", {"dummy-1": [0.5, 0.25, 0.25]}, key, sealed)
    seal("labels_snli", {"dummy-2": [0.1, 0.2, 0.7]}, key, sealed)
    fake_final_eval = (root / "ladder" / "final_eval.py").resolve()
    ctx = _LockContext(root=root, sealed_dir=sealed, lock_file=base / "LOCK_CONSUMED",
                       protocol_path=protocol_path, caller=ALLOWED_CALLER, caller_file=fake_final_eval,
                       env_value=UNBLIND_VALUE)
    return ctx, key, fake_final_eval


def dry_run(verbose: bool = True) -> bool:
    """Exercise every lock condition on a dummy setup. Returns True if all behave as designed."""
    results: list[tuple[str, bool, str]] = []

    def expect_refusal(label: str, ctx: _LockContext, key: bytes, expected_file: Path, must_contain: str) -> None:
        try:
            _open(ctx, read_key=lambda: key, expected_caller_file=expected_file)
        except GuardError as err:
            ok = must_contain in str(err) and not ctx.lock_file.exists()
            results.append((label, ok, str(err).splitlines()[0]))
            return
        results.append((label, False, "was NOT refused"))

    with tempfile.TemporaryDirectory(prefix="ladder_dryrun_") as tmp:
        ctx, key, ff = _make_dummy_setup(Path(tmp))
        expect_refusal("1 wrong caller", replace(ctx, caller="tests.something"), key, ff, "condition 1")
        expect_refusal("1 right name, wrong file", replace(ctx, caller_file=Path(tmp) / "elsewhere.py"), key, ff,
                       "condition 1")
        expect_refusal("2 env not set", replace(ctx, env_value=None), key, ff, "condition 2")
        (ctx.root / "stray.txt").write_text("uncommitted")
        expect_refusal("3 dirty tree", ctx, key, ff, "condition 3")
        (ctx.root / "stray.txt").unlink()
        bad_protocol = Path(tmp) / "bad_protocol.json"
        bad_protocol.write_text(json.dumps({"commit": "0" * 40, "frozen": {}}))
        expect_refusal("3 HEAD != protocol commit", replace(ctx, protocol_path=bad_protocol), key, ff, "condition 3")
        frozen = ctx.root / "frozen" / "reader.bin"
        original = frozen.read_bytes()
        frozen.write_bytes(b"tampered")
        _git(ctx.root, "commit", "-q", "-am", "tamper")             # keep the tree clean, change the hash
        head2 = _git(ctx.root, "rev-parse", "HEAD").strip()
        p2 = json.loads(ctx.protocol_path.read_text())
        tampered_protocol = Path(tmp) / "tampered_protocol.json"
        tampered_protocol.write_text(json.dumps({"commit": head2, "frozen": p2["frozen"]}))
        expect_refusal("4 frozen artifact changed", replace(ctx, protocol_path=tampered_protocol), key, ff,
                       "condition 4")
        frozen.write_bytes(original)
        _git(ctx.root, "commit", "-q", "-am", "restore")
        head3 = _git(ctx.root, "rev-parse", "HEAD").strip()
        good_protocol = Path(tmp) / "good_protocol.json"
        good_protocol.write_text(json.dumps({"commit": head3, "frozen": p2["frozen"]}))
        ctx_ok = replace(ctx, protocol_path=good_protocol)
        try:
            labels = _open(ctx_ok, read_key=lambda: key, expected_caller_file=ff)
            ok = (ctx_ok.lock_file.exists() and labels["labels_mnli_test"] == {"dummy-1": [0.5, 0.25, 0.25]}
                  and labels["labels_snli"] == {"dummy-2": [0.1, 0.2, 0.7]})
            results.append(("all conditions met: opens once, lock written", ok, "opened"))
        except GuardError as err:
            results.append(("all conditions met: opens once, lock written", False, str(err)))
        try:
            _open(ctx_ok, read_key=lambda: key, expected_caller_file=ff)
            results.append(("5 second run refused", False, "was NOT refused"))
        except GuardError as err:
            results.append(("5 second run refused", "condition 5" in str(err), str(err).splitlines()[0]))
        try:
            seal("labels_snli", {"x": [1, 0, 0]}, key, ctx.sealed_dir)
            results.append(("sealed file cannot be overwritten", False, "was overwritten"))
        except GuardError as err:
            results.append(("sealed file cannot be overwritten", True, str(err).splitlines()[0]))

    if verbose:
        for label, ok, msg in results:
            print(f"{'PASS' if ok else 'FAIL'}  {label:45s} | {msg[:90]}")
    return all(ok for _, ok, _ in results)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lock checks for the sealed labels.")
    parser.add_argument("--dry-run", action="store_true", help="exercise every lock condition on dummy data")
    args = parser.parse_args(argv)
    if not args.dry_run:
        parser.error("only --dry-run is available from the command line; final_eval opens the labels")
    return 0 if dry_run() else 1


if __name__ == "__main__":
    sys.exit(main())
