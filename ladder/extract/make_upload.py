"""Prepare the two small folders the student uploads to Kaggle as datasets (task T01).

    python -m ladder.extract.make_upload            # writes artifacts/kaggle_upload/

* ``ladder-code``      the ``ladder`` package files the extraction needs (pure python, a few hundred kB);
* ``ladder-inputs``    label-free items, the 48 pilot uids of gate G0, and the stored prompt-C
                       generations (text only) so that prompt C is teacher-forced on the legacy text;
* ``ladder-legacy-a``  the five legacy prompt-A arrays that gate G0 compares with (uid, label, label
                       probabilities, two hidden-state vectors; no vote shares), about 120 MB. It replaces
                       attaching the whole legacy artefact dataset, which may hold vote shares.

Nothing here reads a human label: item files are checked to hold only uid, premise, hypothesis and
premise_id, and the stored generations hold the models' own text. A manifest with sha256 values is
written next to the folders so the upload can be checked later.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np

from ladder.extract import items as items_mod

PILOT_UIDS = 48                                    # spec section 5: the 48 alphabetically first development uids
MODELS = ["qwen", "gemma", "olmo", "mistral", "granite"]
LEGACY_A_KEYS = ["uid", "tf_logp", "label_idx", "h_last_answer_pos", "h_mid_answer_pos"]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pilot_uids(inputs_dir: Path) -> list[str]:
    """The first 48 development-pool uids in uid order (ids only; roles carry no labels)."""
    with open(inputs_dir / "split_roles_mnli.json", "r", encoding="utf-8") as fh:
        roles = json.load(fh)
    dev = sorted(u for u, r in roles.items() if r["role"] == "dev_pool")
    return dev[:PILOT_UIDS]


def slim_legacy_a(legacy_vec: Path, target: Path) -> int:
    """Copy only ``LEGACY_A_KEYS`` of every ``{model}_A`` legacy cache into ``target/vec/{model}_A/chunk_000.npz``."""
    n = 0
    for model in MODELS:
        folders = [p for p in legacy_vec.iterdir() if p.is_dir() and p.name.lower() == f"{model}_a"] if legacy_vec.is_dir() else []
        if not folders:
            continue
        files = sorted(f for f in glob.glob(str(folders[0] / "chunk_*.npz")) if ".tmp" not in f)
        parts = []
        for f in files:
            with np.load(f, allow_pickle=False) as z:
                parts.append({k: z[k] for k in LEGACY_A_KEYS})
        if not parts:
            continue
        out = target / "vec" / f"{model}_A"
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "chunk_000.npz", **{k: np.concatenate([p[k] for p in parts]) for k in LEGACY_A_KEYS})
        n += 1
    return n


def build(out_dir: Path, inputs_dir: Path, gen_root: Path | None, legacy_vec: Path | None = None) -> dict:
    """Create ``out_dir/ladder-code``, ``ladder-inputs`` and ``ladder-legacy-a``; return the manifest."""
    src_pkg = Path(__file__).resolve().parent.parent            # .../ladder
    code = out_dir / "ladder-code" / "ladder"
    inputs = out_dir / "ladder-inputs"
    legacy_a = out_dir / "ladder-legacy-a"
    for d in (out_dir / "ladder-code", inputs, legacy_a):
        if d.exists():
            shutil.rmtree(d)
    (code / "extract").mkdir(parents=True)
    shutil.copyfile(src_pkg / "__init__.py", code / "__init__.py")
    for f in sorted((src_pkg / "extract").iterdir()):
        if f.suffix in (".py", ".json") and f.name != "__pycache__":
            shutil.copyfile(f, code / "extract" / f.name)

    inputs.mkdir(parents=True)
    for dataset in ("mnli", "snli"):
        items_mod.load_items(dataset, str(inputs_dir))          # raises if any field other than the four allowed ones is present
        shutil.copyfile(inputs_dir / f"items_{dataset}.jsonl", inputs / f"items_{dataset}.jsonl")
    uids = pilot_uids(inputs_dir)
    (inputs / "gate_uids_g0.txt").write_text("\n".join(uids) + "\n", encoding="utf-8")

    n_gen = 0
    if gen_root is not None and gen_root.is_dir():
        for model in MODELS:
            try:
                folder = items_mod.find_gen_dir(str(gen_root), model, "C")
            except FileNotFoundError:
                continue
            target = inputs / "gen" / f"{model}_C"
            target.mkdir(parents=True, exist_ok=True)
            for f in sorted(Path(folder).glob("chunk_*.jsonl")):
                m = re.search(r"chunk_(\d+)", f.name)
                shutil.copyfile(f, target / f"chunk_{int(m.group(1)):03d}.jsonl")
                n_gen += 1

    n_legacy = slim_legacy_a(legacy_vec, legacy_a) if legacy_vec is not None else 0
    manifest = {"legacy_a_models": n_legacy, "files": {str(p.relative_to(out_dir)).replace(os.sep, "/"): _sha256(p)
                          for p in sorted(out_dir.rglob("*")) if p.is_file() and p.name != "MANIFEST_upload.json"},
                "pilot_uids": len(uids), "generation_files": n_gen}
    (out_dir / "MANIFEST_upload.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    from ladder import paths

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(paths.artifacts() / "kaggle_upload"))
    args = ap.parse_args(argv)
    manifest = build(Path(args.out), paths.inputs_dir(), paths.artifacts() / "legacy_recovered" / "gen",
                     paths.legacy_vec_dir())
    total = sum(1 for _ in manifest["files"])
    print(f"wrote {args.out}: {total} files, {manifest['pilot_uids']} pilot uids, {manifest['generation_files']} generation files")
    if manifest["generation_files"] != 50:
        print("WARNING: expected 50 stored prompt-C generation files (5 models x 10 chunks)")
    if manifest["legacy_a_models"] != 5:
        print("WARNING: expected the legacy prompt-A cache of 5 models, found", manifest["legacy_a_models"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
