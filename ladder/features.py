"""Feature chunks to memory-mapped, uid-aligned arrays; rung blocks R1-R5 (task T06).

Two sources share one interface:

* ``legacy`` - the Phase-1 cache in ``LEGACY_ROOT/ctv2/vec/{model}_{cond}/chunk_XXX.npz`` (prompts A and C,
  all 1,599 MNLI items, no labels). It has ``tf_logp``, ``label_idx``, ``parse_ok`` and eight hidden-state
  vectors: layers ``last`` (hidden_states[L], after the final norm) and ``mid`` (hidden_states[round(2L/3)])
  at four regions. It has no full next-token distribution, so rung R3 is not available from it.
* ``v3`` - the chunks written by ``ladder/extract`` (task T05) under ``artifacts/features_v3``. Not yet
  produced; the loader below follows the same steps and is untested until pilot chunks exist.

``build_cache`` reads the chunk files once, sorts every array by uid, checks shapes and finiteness, and writes
one ``.npy`` file per key under ``artifacts/features_{source}/{model}_{cond}/``. ``load`` memory-maps those
files and returns rows in the order of the uids you ask for. The legacy folder is only read, never written.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from ladder import paths

PANEL = ["qwen", "gemma", "olmo", "mistral", "granite"]
CONDS = ["A", "C"]
WIDTH = {"qwen": 3584, "gemma": 3584, "olmo": 4096, "mistral": 4096, "granite": 4096}

# Keys copied from each legacy chunk. Hidden-state names follow ladder/extract/schema.py.
SCALAR_KEYS = ["tf_logp", "label_idx", "parse_ok"]
HIDDEN_KEYS = [f"h_{layer}_{region}" for layer in ("last", "mid")
               for region in ("answer_pos", "last_tok", "item_mean", "rationale_mean")]
LEGACY_KEYS = SCALAR_KEYS + HIDDEN_KEYS
RUNGS = ["R1", "R2", "R3", "R4", "R5"]


class FeatureError(RuntimeError):
    """Raised when a chunk is missing, misaligned, non-finite or of the wrong shape."""


@dataclass(frozen=True)
class Source:
    """Where chunks come from and where the aligned cache goes."""

    name: str
    chunk_root: Path
    cache_root: Path

    def chunk_dir(self, model: str, cond: str, dataset: str = "mnli") -> Path:
        if self.name == "legacy":
            return self.chunk_root / f"{model}_{cond}"
        return self.chunk_root / model / f"{dataset}_{cond}"

    def cache_dir(self, model: str, cond: str, dataset: str = "mnli") -> Path:
        return self.cache_root / f"{dataset}_{model}_{cond}"


def source(name: str = "legacy") -> Source:
    """The legacy cache (read-only) or the v3 extraction output."""
    if name == "legacy":
        return Source("legacy", paths.legacy_vec_dir(), paths.artifacts() / "features_legacy")
    if name == "v3":
        return Source("v3", paths.features_v3_dir(), paths.artifacts() / "features_v3_aligned")
    raise ValueError(f"unknown feature source {name!r}")


def _sha256(path: Path, block: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(block):
            h.update(chunk)
    return h.hexdigest()


def _expected_shape(key: str, n: int, d: int) -> tuple[int, ...]:
    if key == "tf_logp":
        return (n, 3)
    if key in ("label_idx", "parse_ok", "uid"):
        return (n,)
    return (n, d)


def build_cache(model: str, cond: str, src: Source | None = None, dataset: str = "mnli",
                keys: Sequence[str] = LEGACY_KEYS) -> dict:
    """Concatenate one job's chunks, sort by uid, validate, and write one ``.npy`` per key.

    Returns the manifest entry: source chunk hashes and, for every written file, shape, dtype and sha256.
    """
    src = src or source("legacy")
    chunk_dir = src.chunk_dir(model, cond, dataset)
    files = sorted(chunk_dir.glob("chunk_*.npz"))
    if not files:
        raise FeatureError(f"no chunks in {chunk_dir}")
    parts: dict[str, list[np.ndarray]] = {k: [] for k in ["uid", *keys]}
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            missing = [k for k in parts if k not in z.files]
            if missing:
                raise FeatureError(f"{f.name} lacks {missing}")
            for k in parts:
                parts[k].append(z[k])
    arrays = {k: np.concatenate(v) for k, v in parts.items()}
    uid = arrays["uid"].astype(str)
    if len(set(uid.tolist())) != len(uid):
        raise FeatureError(f"{model}_{cond}: duplicate uids across chunks")
    order = np.argsort(uid, kind="stable")
    n, d = len(uid), WIDTH[model]
    out_dir = src.cache_dir(model, cond, dataset)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = {}
    for k, arr in arrays.items():
        arr = arr[order]
        if k == "uid":
            arr = arr.astype("<U16")
        if arr.shape != _expected_shape(k, n, d):
            raise FeatureError(f"{model}_{cond}/{k}: shape {arr.shape}, expected {_expected_shape(k, n, d)}")
        if arr.dtype.kind == "f" and not np.isfinite(arr).all():
            raise FeatureError(f"{model}_{cond}/{k}: non-finite values")
        if k == "label_idx" and not np.isin(arr, [0, 1, 2]).all():
            raise FeatureError(f"{model}_{cond}/label_idx: values outside 0..2")
        path = out_dir / f"{k}.npy"
        np.save(path, arr)
        written[k] = {"shape": list(arr.shape), "dtype": str(arr.dtype), "sha256": _sha256(path)}
    return {
        "source": src.name, "model": model, "cond": cond, "dataset": dataset, "n_items": n,
        "chunks": [{"path": str(f), "sha256": _sha256(f)} for f in files],
        "files": written,
    }


def build_all(src_name: str = "legacy", models: Sequence[str] = PANEL, conds: Sequence[str] = CONDS) -> dict:
    """Build the cache for every model and prompt, check uid alignment across them, write MANIFEST.json."""
    src = source(src_name)
    entries = [build_cache(m, c, src) for m in models for c in conds]
    ref = np.load(src.cache_dir(models[0], conds[0]) / "uid.npy")
    for e in entries:
        u = np.load(src.cache_dir(e["model"], e["cond"]) / "uid.npy")
        if not np.array_equal(u, ref):
            raise FeatureError(f"{e['model']}_{e['cond']}: uids differ from {models[0]}_{conds[0]}")
    manifest_path = paths.manifest_json()
    manifest = json.loads(manifest_path.read_text("utf-8")) if manifest_path.is_file() else {}
    manifest[src_name] = entries
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=1), "utf-8")
    return manifest


def _cache_uids(src: Source, model: str, cond: str, dataset: str) -> np.ndarray:
    path = src.cache_dir(model, cond, dataset) / "uid.npy"
    if not path.is_file():
        raise FeatureError(f"{path} missing; run `python -m ladder.features build`")
    return np.load(path)


def load(model: str, cond: str, key: str, uids: Sequence[str], src_name: str = "legacy",
         dataset: str = "mnli") -> np.ndarray:
    """Rows of one cached array in the order of ``uids`` (memory-mapped read, returns a copy)."""
    src = source(src_name)
    cached = _cache_uids(src, model, cond, dataset)
    uids = np.asarray([str(u) for u in uids])
    pos = np.searchsorted(cached, uids)
    pos = np.clip(pos, 0, len(cached) - 1)
    if not np.array_equal(cached[pos], uids):
        raise FeatureError(f"{model}_{cond}: {int((cached[pos] != uids).sum())} requested uids not in the cache")
    arr = np.load(src.cache_dir(model, cond, dataset) / f"{key}.npy", mmap_mode="r")
    return np.asarray(arr[pos])


def rung_block(rung: str, model: str, cond: str, uids: Sequence[str], src_name: str = "legacy",
               region: str = "answer_pos") -> np.ndarray:
    """Raw (N, D) float32 input of one model at one rung, before any preprocessing.

    R1 final answer: one-hot of ``label_idx`` (3). R2 label confidence: ``tf_logp`` (3).
    R3 full next-token distribution: v3 only. R4 last-layer state, R5 middle-layer state (d).
    ``region`` picks the token position for R4/R5 (answer_pos, last_tok, item_mean, rationale_mean).
    """
    if rung == "R1":
        idx = load(model, cond, "label_idx", uids, src_name)
        return np.eye(3, dtype=np.float32)[idx]
    if rung == "R2":
        return load(model, cond, "tf_logp", uids, src_name).astype(np.float32)
    if rung == "R3":
        if src_name == "legacy":
            raise FeatureError("R3 needs next_logp, which only the v3 extraction stores")
        return load(model, cond, "next_logp", uids, src_name).astype(np.float32)
    if rung in ("R4", "R5"):
        layer = "last" if rung == "R4" else "mid"
        return load(model, cond, f"h_{layer}_{region}", uids, src_name).astype(np.float32)
    raise ValueError(f"unknown rung {rung!r}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) >= 2 and sys.argv[1] == "build":
        m = build_all(sys.argv[2] if len(sys.argv) > 2 else "legacy")
        for e in m["legacy"]:
            print(e["model"], e["cond"], e["n_items"], len(e["chunks"]), "chunks")
    else:
        print("usage: python -m ladder.features build [legacy|v3]")
