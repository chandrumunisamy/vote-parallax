"""One-time conversion of raw ChaosNLI files into label-free items, development labels and sealed labels (task T03).

This is the only module allowed to read the raw ChaosNLI files and their label fields.

Two steps, run separately:

``python -m ladder.build_inputs items``
    Writes, under ``artifacts/inputs/``:
      * ``items_mnli.jsonl`` and ``items_snli.jsonl``: uid, premise, hypothesis, premise_id. No labels.
      * ``split_roles_mnli.json``: uid -> role (dev_pool / exemplar / test) and legacy split. No labels.
      * ``labels_dev.parquet``: human vote shares for the 1,275 development-pool items and the 3
        prompt exemplars. Test items are skipped *before* their label fields are touched.
    Prints only item counts and file paths. Safe to re-run.

``python -m ladder.build_inputs seal``
    Encrypts the MNLI test labels and all SNLI labels with a fresh random key (via ``ladder.guard``),
    then prints the key once. **The student runs this step in their own terminal** and hands the key
    to the supervisor; the key must not be pasted into any chat or file. Refuses to run twice.

Premise ids: ``"p" + sha1(premise.strip())[:12]``; items with the same premise text share an id,
which is what grouped folds and the premise-cluster bootstrap need. (MNLI pairs one premise with
three hypotheses.) The exact-text rule matches the audit's overlap count (``audit/checks.py``).

Known limit: ChaosNLI uids end with the letter of the item's *original* (5-annotator) label,
e.g. ``50830c``. Readers never receive uids as input, so this cannot leak into a prediction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from ladder import guard, paths

LABEL_KEYS = ("e", "n", "c")
EXPECTED_ROLES = {"dev_pool": 1275, "exemplar": 3, "test": 321}
SNLI_EXPECTED = 1514


class InputError(RuntimeError):
    """Raised when a raw file or the split definition is not what the plan expects."""


# ----------------------------------------------------------------------------- helpers ---
def premise_id(premise: str) -> str:
    """Stable id for a premise text (exact text after stripping outer whitespace)."""
    return "p" + hashlib.sha1(premise.strip().encode("utf-8")).hexdigest()[:12]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _check_hash(path: Path, expected: str | None, what: str) -> None:
    if not path.is_file():
        raise InputError(f"{what} not found: {path}")
    if expected is not None:
        actual = sha256_file(path)
        if actual != expected:
            raise InputError(f"{what} sha256 {actual} != expected {expected} ({path})")


def _raw_records(path: Path) -> Iterator[dict[str, Any]]:
    """Yield raw ChaosNLI records one at a time (they contain labels; never print them)."""
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def _text_fields(rec: dict[str, Any]) -> dict[str, str]:
    """The label-free part of a raw record."""
    ex = rec["example"]
    return {"uid": str(rec["uid"]), "premise": ex["premise"], "hypothesis": ex["hypothesis"],
            "premise_id": premise_id(ex["premise"])}


def _counts(rec: dict[str, Any]) -> list[int]:
    """Human vote counts in the order e, n, c, cross-checked against the raw count list."""
    counter = rec["label_counter"]
    counts = [int(counter.get(k, 0)) for k in LABEL_KEYS]
    listed = [int(v) for v in rec["label_count"]]
    if counts != listed:
        raise InputError(f"label_counter and label_count disagree for uid {rec['uid']}")
    if sum(counts) <= 0:
        raise InputError(f"no votes recorded for uid {rec['uid']}")
    return counts


def mnli_roles(splits: dict[str, Any], exemplars: dict[str, Any],
               legacy_fit_uids: set[str] | None) -> dict[str, dict[str, str]]:
    """uid -> {"role": dev_pool | exemplar | test, "legacy_split": train | stop | val | test | exemplar | unknown}."""
    dev, val, test = set(splits["dev_uids"]), set(splits["val_uids"]), set(splits["test_uids"])
    ex = {v["uid"] for v in exemplars.values()}
    if dev & val or dev & test or val & test:
        raise InputError("legacy splits overlap")
    if not ex <= dev:
        raise InputError("ICL exemplars are expected inside the legacy dev split")
    roles: dict[str, dict[str, str]] = {}
    for uid in sorted(dev | val | test):
        if uid in ex:
            role, legacy = "exemplar", "exemplar"
        elif uid in test:
            role, legacy = "test", "test"
        elif uid in val:
            role, legacy = "dev_pool", "val"
        elif legacy_fit_uids is None:
            role, legacy = "dev_pool", "unknown"
        else:
            role, legacy = "dev_pool", ("train" if uid in legacy_fit_uids else "stop")
        roles[uid] = {"role": role, "legacy_split": legacy}
    counts = {r: sum(1 for v in roles.values() if v["role"] == r) for r in EXPECTED_ROLES}
    if counts != EXPECTED_ROLES:
        raise InputError(f"role counts {counts} != expected {EXPECTED_ROLES}")
    if legacy_fit_uids is not None:
        n_train = sum(1 for v in roles.values() if v["legacy_split"] == "train")
        if n_train != 813 or not legacy_fit_uids <= dev:
            raise InputError(f"legacy fit list does not match: {n_train} train items found in dev")
    return roles


def _write_jsonl(rows: list[dict[str, Any]], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(out)


# ------------------------------------------------------------------------------- steps ---
def build_items(mnli_raw: Path, splits_json: Path, exemplars_json: Path, snli_raw_path: Path | None,
                out_dir: Path, pca_manifest: Path | None = None, mnli_sha256: str | None = None,
                snli_sha256: str | None = None) -> dict[str, Any]:
    """Write label-free items, roles and development labels. Returns counts and paths only."""
    _check_hash(mnli_raw, mnli_sha256, "ChaosNLI-MNLI raw file")
    splits = json.loads(splits_json.read_text(encoding="utf-8"))
    exemplars = json.loads(exemplars_json.read_text(encoding="utf-8"))
    fit_uids = None
    if pca_manifest is not None and pca_manifest.is_file():
        fit_uids = set(json.loads(pca_manifest.read_text(encoding="utf-8"))["fit_uids"])
    roles = mnli_roles(splits, exemplars, fit_uids)

    items: list[dict[str, str]] = []
    dev_rows: list[dict[str, Any]] = []
    for rec in _raw_records(mnli_raw):
        text = _text_fields(rec)
        uid = text["uid"]
        if uid not in roles:
            raise InputError(f"uid {uid} is in the raw file but in no split")
        items.append(text)
        role = roles[uid]["role"]
        if role == "test":
            continue                                     # test labels are never read here
        counts = _counts(rec)
        total = sum(counts)
        dev_rows.append({"uid": uid, "role": role, "legacy_split": roles[uid]["legacy_split"],
                         "premise_id": text["premise_id"], "n_votes": total,
                         "y_e": counts[0] / total, "y_n": counts[1] / total, "y_c": counts[2] / total})
    if len(items) != sum(EXPECTED_ROLES.values()) or len({r["uid"] for r in items}) != len(items):
        raise InputError(f"expected {sum(EXPECTED_ROLES.values())} unique MNLI items, found {len(items)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(items, out_dir / "items_mnli.jsonl")
    (out_dir / "split_roles_mnli.json").write_text(json.dumps(roles, indent=1, sort_keys=True), encoding="utf-8")
    dev = pd.DataFrame(dev_rows).sort_values("uid").reset_index(drop=True)
    dev.to_parquet(out_dir / "labels_dev.parquet", index=False)

    summary: dict[str, Any] = {
        "items_mnli": len(items),
        "dev_label_rows": len(dev),
        "dev_pool": int((dev["role"] == "dev_pool").sum()),
        "exemplars": int((dev["role"] == "exemplar").sum()),
        "test_items_without_labels": EXPECTED_ROLES["test"],
        "mnli_premises": len({r["premise_id"] for r in items}),
        "legacy_split_tagged": fit_uids is not None,
    }

    if snli_raw_path is not None:
        _check_hash(snli_raw_path, snli_sha256, "ChaosNLI-SNLI raw file")
        snli_items = [_text_fields(rec) for rec in _raw_records(snli_raw_path)]   # labels never touched
        if len(snli_items) != SNLI_EXPECTED or len({r["uid"] for r in snli_items}) != SNLI_EXPECTED:
            raise InputError(f"expected {SNLI_EXPECTED} unique SNLI items, found {len(snli_items)}")
        _write_jsonl(snli_items, out_dir / "items_snli.jsonl")
        summary["items_snli"] = len(snli_items)
        summary["snli_premises"] = len({r["premise_id"] for r in snli_items})
    return summary


def seal_labels(mnli_raw: Path, splits_json: Path, exemplars_json: Path, snli_raw_path: Path,
                mnli_sha256: str | None = None, snli_sha256: str | None = None,
                target_dir: Path | None = None) -> tuple[bytes, dict[str, str]]:
    """Encrypt MNLI test labels and all SNLI labels. Returns (key, sha256 of each encrypted file)."""
    _check_hash(mnli_raw, mnli_sha256, "ChaosNLI-MNLI raw file")
    _check_hash(snli_raw_path, snli_sha256, "ChaosNLI-SNLI raw file")
    splits = json.loads(splits_json.read_text(encoding="utf-8"))
    exemplars = json.loads(exemplars_json.read_text(encoding="utf-8"))
    roles = mnli_roles(splits, exemplars, None)
    test_payload = {str(rec["uid"]): _counts(rec) for rec in _raw_records(mnli_raw)
                    if roles.get(str(rec["uid"]), {}).get("role") == "test"}
    snli_payload = {str(rec["uid"]): _counts(rec) for rec in _raw_records(snli_raw_path)}
    if len(test_payload) != EXPECTED_ROLES["test"] or len(snli_payload) != SNLI_EXPECTED:
        raise InputError("unexpected number of items to seal")
    key = guard.new_key()
    for name, payload in (("labels_mnli_test", test_payload), ("labels_snli", snli_payload)):
        guard.seal(name, {"order": list(LABEL_KEYS), "counts": payload}, key, target_dir)
    return key, guard.sealed_file_hashes(target_dir)


# --------------------------------------------------------------------------------- CLI ---
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=["items", "seal"])
    args = parser.parse_args(argv)
    cfg = paths.base_config()["data"]
    common = dict(mnli_raw=paths.legacy_mnli_jsonl(), splits_json=paths.legacy_splits_json(),
                  exemplars_json=paths.legacy_exemplars_json())
    if args.step == "items":
        summary = build_items(**common, snli_raw_path=paths.snli_raw(), out_dir=paths.inputs_dir(),
                              pca_manifest=paths.legacy_pca_manifest(), mnli_sha256=cfg["mnli_sha256"],
                              snli_sha256=cfg["snli_sha256"])
        for k, v in summary.items():
            print(f"{k:28s} {v}")
        print(f"written to {paths.inputs_dir()}")
        return 0
    key, hashes = seal_labels(**common, snli_raw_path=paths.snli_raw(), mnli_sha256=cfg["mnli_sha256"],
                              snli_sha256=cfg["snli_sha256"])
    for name, digest in hashes.items():
        print(f"sealed {name}  sha256 {digest}")
    print("\nKEY (shown once; write it down and hand it to the supervisor; do not paste it anywhere):")
    print(key.decode("ascii"))
    print("\nNext: delete or move the raw SNLI file and chaosNLI_v1.0.zip out of reach, as the plan asks.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
