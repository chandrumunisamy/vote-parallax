"""Names, shapes and dtypes of every array the extraction writes (spec section 1).

One dictionary, used by the writer (to build and check a chunk), by the reader (to load a job) and by
the tests. Pure numpy: no torch, so it runs on any machine.

Per item and job (``n`` items in a chunk, ``L`` layers, ``d`` width, ``V`` vocabulary):

=====================  =======================  ================================================
key                    shape, dtype             meaning
=====================  =======================  ================================================
uid                    (n,) str                 item id
gen_text               (n,) str                 the model's generated reply (stored text when reused)
parse_ok               (n,) bool                the label header was parsed from the reply
header_found           (n,) bool                the answer header ("LABEL:" / "INITIAL_LABEL:") was in the reply
label_idx              (n,) int64               parsed label; argmax of tf_logp when parsing failed (legacy rule)
has_rationale          (n,) bool                a rationale span was located in the scored prefix
tf_logp                (n,3) float32            log P(label), renormalised over the three labels (rung 2)
tf_raw                 (n,3) float32            un-normalised summed log-prob of each label string
tf_ntok                (n,3) int8               token count of each label string
tf_first_logp          (n,3) float32            log-prob of each label's first token under its own sequence
tf_first_id            (n,3) int32              id of each label's first token
tf_first_comparable    (n,3) bool               that label shares the scored prefix tokens with the hidden-state row
next_logp              (n,V) float16            log-softmax over the whole vocabulary at the answer position (rung 3)
next_top_ids           (n,64) int32             ids of the 64 most likely next tokens
next_entropy           (n,) float32             entropy of the next-token distribution, nats, float32
h_all_answer_pos       (n,L+1,d) float16        hidden state at the answer position, layers 0..L (rungs 4 and 5)
h_{last,mid}_{answer_pos,last_tok,item_mean,rationale_mean}   (n,d) float16 x8   the eight legacy vectors
positions              (n,) str                 JSON: t_star, t_end, n_item, n_rat, T
prefix_sha1            (n,) str                 sha1 of the scored prefix text
overflow               (n,) int64               values clipped at +-6e4 in this item's stored vectors
=====================  =======================  ================================================

``tf_first_*`` are additions to spec section 1: they let gate G1 (and the independent check V01) be
recomputed from the chunk file alone.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
from dataclasses import dataclass
from typing import Callable

import numpy as np

STORE_CLIP = 6.0e4                    # legacy ct_config.STORE_CLIP
TOP_K = 64
REGIONS = ["answer_pos", "last_tok", "item_mean", "rationale_mean"]
LAYERS = ["last", "mid"]
LEGACY_KEYS = [f"h_{layer}_{region}" for layer in LAYERS for region in REGIONS]
CHUNK_SIZE = 160                      # legacy ct_config.CHUNK


@dataclass(frozen=True)
class Spec:
    """Shape of one array as a function of (n, L, d, V); numpy dtype."""

    shape: Callable[[int, int, int, int], tuple[int, ...]]
    dtype: str


def _spec(shape: Callable[[int, int, int, int], tuple[int, ...]], dtype: str) -> Spec:
    return Spec(shape, dtype)


SCHEMA: dict[str, Spec] = {
    "uid": _spec(lambda n, L, d, V: (n,), "str"),
    "gen_text": _spec(lambda n, L, d, V: (n,), "str"),
    "parse_ok": _spec(lambda n, L, d, V: (n,), "bool"),
    "header_found": _spec(lambda n, L, d, V: (n,), "bool"),
    "label_idx": _spec(lambda n, L, d, V: (n,), "int64"),
    "has_rationale": _spec(lambda n, L, d, V: (n,), "bool"),
    "tf_logp": _spec(lambda n, L, d, V: (n, 3), "float32"),
    "tf_raw": _spec(lambda n, L, d, V: (n, 3), "float32"),
    "tf_ntok": _spec(lambda n, L, d, V: (n, 3), "int8"),
    "tf_first_logp": _spec(lambda n, L, d, V: (n, 3), "float32"),
    "tf_first_id": _spec(lambda n, L, d, V: (n, 3), "int32"),
    "tf_first_comparable": _spec(lambda n, L, d, V: (n, 3), "bool"),
    "next_logp": _spec(lambda n, L, d, V: (n, V), "float16"),
    "next_top_ids": _spec(lambda n, L, d, V: (n, TOP_K), "int32"),
    "next_entropy": _spec(lambda n, L, d, V: (n,), "float32"),
    "h_all_answer_pos": _spec(lambda n, L, d, V: (n, L + 1, d), "float16"),
    **{k: _spec(lambda n, L, d, V: (n, d), "float16") for k in LEGACY_KEYS},
    "positions": _spec(lambda n, L, d, V: (n,), "str"),
    "prefix_sha1": _spec(lambda n, L, d, V: (n,), "str"),
    "overflow": _spec(lambda n, L, d, V: (n,), "int64"),
}


def mid_layer(L: int) -> int:
    """Legacy middle layer: ``round(2L/3)`` (python rounding, as in ct_infer.py)."""
    return int(round(2 * L / 3))


class SchemaError(ValueError):
    """A chunk does not match the schema."""


def validate_arrays(arrs: dict[str, np.ndarray], L: int, d: int, V: int, n: int | None = None) -> int:
    """Check names, shapes, dtypes and finiteness. Returns the number of items. Raises ``SchemaError``."""
    missing = set(SCHEMA) - set(arrs)
    extra = set(arrs) - set(SCHEMA)
    if missing or extra:
        raise SchemaError(f"missing keys {sorted(missing)}, unexpected keys {sorted(extra)}")
    count = len(arrs["uid"]) if n is None else n
    for key, spec in SCHEMA.items():
        a = arrs[key]
        want = spec.shape(count, L, d, V)
        if tuple(a.shape) != want:
            raise SchemaError(f"{key}: shape {tuple(a.shape)} != {want}")
        if spec.dtype == "str":
            if a.dtype.kind != "U":
                raise SchemaError(f"{key}: dtype {a.dtype} is not a unicode string array")
        elif a.dtype != np.dtype(spec.dtype):
            raise SchemaError(f"{key}: dtype {a.dtype} != {spec.dtype}")
        if a.dtype.kind == "f" and not np.all(np.isfinite(a)):
            raise SchemaError(f"{key}: contains NaN or infinity")
    return count


# ---------------------------------------------------------------------------------- reading ---
_CHUNK_RE = re.compile(r"chunk_(\d+)\.npz$")


def chunk_files(job_dir: str) -> list[str]:
    """Finished chunk files of one job directory, in chunk order (temporary files are ignored)."""
    out = []
    for path in glob.glob(os.path.join(job_dir, "chunk_*.npz")):
        m = _CHUNK_RE.search(os.path.basename(path))
        if m:
            out.append((int(m.group(1)), path))
    return [p for _, p in sorted(out)]


def load_job(job_dir: str, keys: list[str] | None = None, check_done: bool = True) -> dict[str, np.ndarray]:
    """Concatenate all chunks of a job, sorted by uid. ``keys`` limits what is read (saves memory).

    With ``check_done`` (default) the job must carry a ``DONE.json`` that agrees with the chunks on disk:
    same number of chunks and the same uid list. Stale chunks left by a different run are refused
    instead of silently mixed in (review finding 6 of T01). ``check_done=False`` is for debugging a partial job.
    """
    done: dict = {}
    if check_done:
        done_path = os.path.join(job_dir, "DONE.json")
        if not os.path.isfile(done_path):
            raise SchemaError(f"{job_dir}: no DONE.json (unfinished job; pass check_done=False to read it anyway)")
        with open(done_path, "r", encoding="utf-8") as fh:
            done = json.load(fh)
        if done["n_chunks"] != len(chunk_files(job_dir)):
            raise SchemaError(f"{job_dir}: DONE.json says {done['n_chunks']} chunks, found {len(chunk_files(job_dir))}")
    parts = []
    for path in chunk_files(job_dir):
        with np.load(path, allow_pickle=False) as z:
            parts.append({k: z[k] for k in (keys or z.files)})
    if not parts:
        raise FileNotFoundError(f"no chunks in {job_dir}")
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    if "uid" in out:
        order = np.argsort(out["uid"], kind="stable")
        out = {k: v[order] for k, v in out.items()}
        if len(np.unique(out["uid"])) != len(out["uid"]):
            raise SchemaError(f"{job_dir}: duplicated uids")
        if check_done and hashlib.sha1("\n".join(map(str, out["uid"])).encode()).hexdigest() != done["uids_sha1"]:
            raise SchemaError(f"{job_dir}: the uids on disk differ from DONE.json (stale chunks from another run?)")
    return out


def positions_of(row_json: str) -> dict:
    """Decode the ``positions`` JSON string of one item."""
    return json.loads(row_json)
