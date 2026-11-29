"""Gates G1 (self-consistency, every chunk) and G0 (reproduction of the legacy features, once per model).

Spec section 5. Pure numpy, no torch.

G1 is checked twice:

* per item, inside the extraction, from the float32 row that was later cast to float16
  (``g1_item``): the first-token log-prob implied by the next-token distribution equals the value
  used inside the label score to 1e-2;
* per chunk, from the stored arrays alone (``check_g1_chunk``), so the independent check V01 can
  repeat it from the files. Stored ``next_logp`` is float16, so the chunk-level tolerance adds the
  float16 half-spacing ``|x| * 2**-11`` to the 1e-2 of the spec.

The thresholds of G0 are the judgment values of the spec; this file only applies them.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
from typing import Any

import numpy as np

from ladder.extract.schema import mid_layer

G1_TOL = 1e-2


class G1Error(AssertionError):
    """Gate G1 failed."""


def g1_item(uid: str, res: dict) -> float:
    """Per-item check from the float32 row. Returns the largest deviation seen. Raises ``G1Error``."""
    row = res["next_row_f32"]
    worst = 0.0
    n_checked = 0
    for k in range(3):
        if not res["tf_first_comparable"][k]:
            continue
        dev = abs(float(row[int(res["tf_first_id"][k])]) - float(res["tf_first_logp"][k]))
        worst = max(worst, dev)
        n_checked += 1
        if dev > G1_TOL:
            raise G1Error(f"G1 item {uid}: label {k} first-token log-prob differs by {dev:.4f} (> {G1_TOL})")
    if n_checked == 0:
        raise G1Error(f"G1 item {uid}: no label shares the scored prefix with the hidden-state row")
    for name in ("next_entropy",):
        if not np.isfinite(res[name]) or res[name] < 0:
            raise G1Error(f"G1 item {uid}: {name} = {res[name]}")
    return worst


def check_g1_chunk(arrs: dict[str, np.ndarray], L: int) -> dict[str, float]:
    """Chunk-level G1 on stored arrays. Raises ``G1Error``; returns summary numbers."""
    n = len(arrs["uid"])
    mid = mid_layer(L)
    if not np.array_equal(arrs["h_all_answer_pos"][:, L], arrs["h_last_answer_pos"]):
        raise G1Error("G1: h_all_answer_pos[L] differs from h_last_answer_pos")
    if not np.array_equal(arrs["h_all_answer_pos"][:, mid], arrs["h_mid_answer_pos"]):
        raise G1Error(f"G1: h_all_answer_pos[{mid}] differs from h_mid_answer_pos")
    for key, a in arrs.items():
        if a.dtype.kind == "f" and not np.all(np.isfinite(a)):
            raise G1Error(f"G1: {key} is not finite")
    nl = arrs["next_logp"].astype(np.float32)
    worst, checked = 0.0, 0
    for i in range(n):
        for k in range(3):
            if not arrs["tf_first_comparable"][i, k]:
                continue
            x = float(nl[i, int(arrs["tf_first_id"][i, k])])
            ref = float(arrs["tf_first_logp"][i, k])
            dev = abs(x - ref)
            tol = G1_TOL + abs(ref) * 2.0 ** -11          # float16 storage rounding
            worst = max(worst, dev)
            checked += 1
            if dev > tol:
                raise G1Error(f"G1 {arrs['uid'][i]}: label {k} stored first-token log-prob differs by {dev:.4f} (tol {tol:.4f})")
        if not np.any(arrs["tf_first_comparable"][i]):
            raise G1Error(f"G1 {arrs['uid'][i]}: no comparable label")
    if checked == 0:
        raise G1Error("G1: nothing could be compared")
    if not np.all(np.isin(arrs["label_idx"], [0, 1, 2])):
        raise G1Error("G1: label_idx outside 0..2")
    mass = np.exp(arrs["tf_logp"].astype(np.float64)).sum(axis=1)
    if not np.allclose(mass, 1.0, atol=1e-4):
        raise G1Error("G1: tf_logp does not renormalise to 1")
    top1 = np.take_along_axis(nl, arrs["next_top_ids"][:, :1].astype(np.int64), axis=1)[:, 0]
    if np.any(top1 < nl.max(axis=1) - 1e-2):
        raise G1Error("G1: next_top_ids[0] is not the most likely token")
    return {"max_first_token_dev": worst, "n_compared": float(checked)}


# ------------------------------------------------------------------------------------------ G0 --
# (PASS, SOFT-FAIL) thresholds from spec section 5; thresholds are [JUDGMENT] values of the plan.
PILOT_N = 48
G0_THRESHOLDS = {
    "label_agreement": (47 / 48, 45 / 48),       # fraction of items with the same label_idx
    "p95_max_abs_prob_diff": (0.02, 0.05),       # 95th percentile over items of max |p_new - p_legacy|
    "min_cosine": (0.999, 0.98),                 # min over items of cos(h_last_answer_pos) and cos(h_mid_answer_pos)
}
_RANK = {"PASS": 0, "SOFT-FAIL": 1, "HARD-FAIL": 2}


def _verdict_high_good(x: float, thr: tuple[float, float]) -> str:
    return "PASS" if x >= thr[0] else ("SOFT-FAIL" if x >= thr[1] else "HARD-FAIL")


def _verdict_low_good(x: float, thr: tuple[float, float]) -> str:
    return "PASS" if x <= thr[0] else ("SOFT-FAIL" if x <= thr[1] else "HARD-FAIL")


def find_legacy_dir(vec_root: str, model: str, cond: str = "A") -> str:
    """Folder ``{model}_{cond}`` below the legacy ``vec`` folder, matched case-insensitively."""
    want = f"{model}_{cond}".lower()
    if os.path.isdir(vec_root):
        for name in sorted(os.listdir(vec_root)):
            if name.lower() == want and os.path.isdir(os.path.join(vec_root, name)):
                return os.path.join(vec_root, name)
    raise FileNotFoundError(f"no folder named {model}_{cond} (any case) in {vec_root}")


def load_legacy_cache(legacy_dir: str, keys: list[str]) -> dict[str, np.ndarray]:
    """All chunks of one legacy ``ctv2/vec/{model}_{cond}`` folder, concatenated (legacy chunk format)."""
    files = sorted(f for f in glob.glob(os.path.join(legacy_dir, "chunk_*.npz")) if ".tmp" not in f)
    if not files:
        raise FileNotFoundError(f"no legacy chunks in {legacy_dir}")
    parts = []
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            parts.append({k: z[k] for k in keys})
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}


def _cos_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    num = (a * b).sum(axis=1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)


def compute_g0(new: dict[str, np.ndarray], legacy: dict[str, np.ndarray]) -> dict[str, Any]:
    """Compare new MNLI-A arrays with the legacy cache on the uids they share. Both are dicts of arrays."""
    new_uid = [str(u) for u in new["uid"]]
    leg_index = {str(u): i for i, u in enumerate(legacy["uid"])}
    missing = [u for u in new_uid if u not in leg_index]
    if missing:
        raise KeyError(f"{len(missing)} pilot uids are not in the legacy cache, e.g. {missing[:3]}")
    li = np.array([leg_index[u] for u in new_uid])
    agree = float(np.mean(new["label_idx"] == legacy["label_idx"][li]))
    pdiff = np.abs(np.exp(new["tf_logp"].astype(np.float64)) - np.exp(legacy["tf_logp"][li].astype(np.float64))).max(axis=1)
    p95 = float(np.percentile(pdiff, 95))
    cos_last = _cos_rows(new["h_last_answer_pos"], legacy["h_last_answer_pos"][li])
    cos_mid = _cos_rows(new["h_mid_answer_pos"], legacy["h_mid_answer_pos"][li])
    min_cos = float(min(cos_last.min(), cos_mid.min()))
    metrics = {
        "label_agreement": agree, "n_label_agree": int(np.sum(new["label_idx"] == legacy["label_idx"][li])),
        "p95_max_abs_prob_diff": p95, "min_cosine": min_cos,
        "min_cosine_last": float(cos_last.min()), "min_cosine_mid": float(cos_mid.min()),
    }
    verdicts = {
        "label_agreement": _verdict_high_good(agree, G0_THRESHOLDS["label_agreement"]),
        "p95_max_abs_prob_diff": _verdict_low_good(p95, G0_THRESHOLDS["p95_max_abs_prob_diff"]),
        "min_cosine": _verdict_high_good(min_cos, G0_THRESHOLDS["min_cosine"]),
    }
    overall = max(verdicts.values(), key=lambda v: _RANK[v])
    note = None if len(new_uid) == PILOT_N else f"{len(new_uid)} items, not the {PILOT_N} of spec section 5: the fraction thresholds are scaled"
    return {"note": note, "n_items": len(new_uid), "uids_sha1": hashlib.sha1("\n".join(new_uid).encode()).hexdigest(),
            "metrics": metrics, "verdicts": verdicts, "overall": overall,
            "thresholds": {k: list(v) for k, v in G0_THRESHOLDS.items()}}


def write_g0(path: str, model: str, result: dict[str, Any], extra: dict[str, Any] | None = None) -> None:
    """Write ``gate_g0_{model}.json`` atomically."""
    doc = {"model": model, **result, **(extra or {})}
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2, sort_keys=True)
    os.replace(tmp, path)


# ----------------------------------------------------------------------- unembedding check ----
def decode_check(unembed: dict[str, np.ndarray], h_last: np.ndarray, next_logp: np.ndarray, top_ids: np.ndarray,
                 block: int = 32768) -> dict[str, float]:
    """Recompute the next-token log-probs of one item from the saved unembedding and the last-layer state.

    ``h_last`` is ``h_all_answer_pos[L]`` (already after the final norm). Applies the model's own output
    scaling (Granite: divide by ``logit_scale``; Gemma-2: ``softcap * tanh(x / softcap)``) so that later
    CPU analyses can trust ``unembed.npz``. Returns the largest absolute difference over the 64 most
    likely tokens and over the whole vocabulary after float16 storage. The GPU logits are bfloat16, so
    differences of a few hundredths are normal; a missing scale shows up as a difference of many units.
    """
    W = unembed["W_U"]
    h = h_last.astype(np.float32)
    logits = np.empty(W.shape[0], dtype=np.float32)
    for i in range(0, W.shape[0], block):
        logits[i:i + block] = W[i:i + block].astype(np.float32) @ h
    if "b_U" in unembed:
        logits += unembed["b_U"].astype(np.float32)
    logits /= float(unembed["logit_scale"])
    cap = float(unembed["softcap"])
    if np.isfinite(cap):
        logits = cap * np.tanh(logits / cap)
    m = float(logits.max())
    logp = logits - (m + float(np.log(np.exp(logits - m).sum())))
    ref = next_logp.astype(np.float32)
    top = top_ids.astype(np.int64)
    return {"max_dev_top64": float(np.abs(logp[top] - ref[top]).max()),
            "max_dev_all": float(np.abs(np.maximum(logp, -6e4) - ref).max())}
