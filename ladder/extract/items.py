"""Label-free inputs of the extraction: items, the three fixed exemplars, stored generations.

Nothing in this module can read a human label: the item files hold only ``uid``, ``premise``,
``hypothesis`` (and ``premise_id``); the exemplar file holds text and the label *name* only.
"""
from __future__ import annotations

import glob
import json
import os
import re
from typing import Iterable

from ladder.extract.prompts import LABELS

ALLOWED_ITEM_KEYS = {"uid", "premise", "hypothesis", "premise_id"}
_EXEMPLARS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "icl_exemplars.json")


def default_items_dir() -> str:
    """Folder written by ``ladder.build_inputs items`` (laptop only; Kaggle runs pass ``--items-dir``)."""
    from ladder import paths

    return str(paths.inputs_dir())


def load_items(dataset: str, items_dir: str) -> list[dict]:
    """Items of ``mnli`` or ``snli``, sorted by uid (the legacy order), premise and hypothesis stripped."""
    path = os.path.join(items_dir, f"items_{dataset}.jsonl")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} not found")
    items = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            extra = set(r) - ALLOWED_ITEM_KEYS
            if extra:
                raise ValueError(f"{path}: unexpected fields {sorted(extra)}; item files must be label-free")
            items.append(dict(uid=str(r["uid"]), premise=r["premise"].strip(), hypothesis=r["hypothesis"].strip()))
    items.sort(key=lambda d: d["uid"])
    if len({d["uid"] for d in items}) != len(items):
        raise ValueError(f"{path}: duplicated uids")
    return items


def load_exemplars(path: str = _EXEMPLARS) -> dict[int, dict]:
    """The three fixed exemplars as {label index: item}, order E, N, C (legacy ``select_icl_exemplars``)."""
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return {i: dict(uid=raw[y]["uid"], premise=raw[y]["premise"], hypothesis=raw[y]["hypothesis"])
            for i, y in enumerate(LABELS)}


def load_uid_file(path: str) -> list[str]:
    """One uid per line; blank lines and ``#`` comments ignored."""
    with open(path, "r", encoding="utf-8") as fh:
        return [s.strip() for s in fh if s.strip() and not s.lstrip().startswith("#")]


def select(items: list[dict], uids: Iterable[str] | None = None, limit: int | None = None) -> list[dict]:
    """Restrict to ``uids`` (all must exist) and/or the first ``limit`` items in uid order."""
    if uids is not None:
        want = set(uids)
        have = {d["uid"] for d in items}
        if want - have:
            raise KeyError(f"{len(want - have)} requested uids are not in the item file, e.g. {sorted(want - have)[:3]}")
        items = [d for d in items if d["uid"] in want]
    return items[:limit] if limit is not None else items


def find_gen_dir(root: str, model: str, cond: str) -> str:
    """Folder with the stored generations of (model, cond) below ``root``, matched case-insensitively.

    ``root`` may be the ``gen`` folder itself (holding ``Qwen_C`` and so on) or the model folder.
    """
    if glob.glob(os.path.join(root, "chunk_*.jsonl")):
        return root
    want = f"{model}_{cond}".lower()
    for name in sorted(os.listdir(root)):
        if name.lower() == want and os.path.isdir(os.path.join(root, name)):
            return os.path.join(root, name)
    raise FileNotFoundError(f"no folder named {model}_{cond} (any case) in {root}")


def load_stored_gen(root: str, model: str, cond: str) -> dict[str, str]:
    """uid -> generated text from legacy ``gen/{model}_{cond}/chunk_XXX*.jsonl`` (names like ``chunk_000 (4).jsonl`` allowed)."""
    folder = find_gen_dir(root, model, cond)
    files = []
    for f in glob.glob(os.path.join(folder, "chunk_*.jsonl")):
        m = re.search(r"chunk_(\d+)", os.path.basename(f))
        if m:
            files.append((int(m.group(1)), f))
    if not files:
        raise FileNotFoundError(f"no chunk_*.jsonl in {folder}")
    out: dict[str, str] = {}
    for _, f in sorted(files):
        with open(f, "r", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                out[str(r["uid"])] = r["gen"]
    return out
