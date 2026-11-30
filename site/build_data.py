"""Build the demo site's data (site_data.json) from the ladder repository's cached dev-pool runs.

Development-pool items only (role == dev_pool). No test-split or SNLI labels are read.
Needs the cached runs in artifacts/ (not committed). Run from the repo root:
    python site/build_data.py && python site/make_page.py   ->  docs/2d/index.html (GitHub Pages)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
ART = REPO / "artifacts"
OUT = Path(__file__).resolve().parent / "site_data.json"

RUNS = {  # cleanly recorded E1 / E5 runs quoted in the README
    "L1": "E1-adc9fe36-f0aca2b2",   # R1_A written answers
    "L2": "E1-4bfcf7bb-f0aca2b2",   # R2_A label confidences
    "L3": "E1-6c0d258e-f0aca2b2",   # R4_A last-layer hidden state
    "RB": "E5-13a86d1d-6925d6c8",   # RoBERTa-large-MNLI fine-tuned on the votes
}
PANEL = ["qwen", "gemma", "olmo", "mistral", "granite"]
MODEL_NAMES = ["Qwen2.5-7B", "Gemma-2-9B", "OLMo-2-7B", "Mistral-7B", "Granite-3.3-8B"]


def jsd2(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    m = (p + q) / 2

    def kl(a, b):
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(a > 0, a * np.log2(a / b), 0.0)
        return t.sum(axis=1)

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def ent2(p: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.where(p > 0, p * np.log2(p), 0.0).sum(axis=1)


def main() -> None:
    lab = pd.read_parquet(ART / "inputs" / "labels_dev.parquet")
    lab = lab[lab.role == "dev_pool"].set_index("uid")
    preds, raw = {}, {}
    for k, run in RUNS.items():
        p = pd.read_parquet(ART / "runs" / run / "pred.parquet")
        raw[k] = p
        preds[k] = p.groupby("uid")[["p_e", "p_n", "p_c"]].mean()
    uids = sorted(set.intersection(*(set(p.index) for p in preds.values())) & set(lab.index))
    Y = lab.loc[uids, ["y_e", "y_n", "y_c"]].to_numpy()
    P = {k: v.loc[uids].to_numpy() for k, v in preds.items()}   # shown: average of the 3 repeats
    J = {}   # scored as in the README: JSD per repeat, then averaged over repeats
    for k, p in raw.items():
        per = []
        for _, g in p.groupby("repeat"):
            g = g.set_index("uid").loc[uids]
            per.append(jsd2(g[["p_e", "p_n", "p_c"]].to_numpy(), Y))
        J[k] = np.mean(per, axis=0)
    summary = {k: float(J[k].mean()) for k in J}
    print("n", len(uids), {k: round(v, 5) for k, v in summary.items()})

    # every dev item, compact: human entropy and each level's predicted entropy + JSD
    hY = ent2(Y)
    allitems = {
        "uids": uids,
        "h": np.round(hY, 3).tolist(),
        "top": np.round(Y.max(axis=1), 2).tolist(),
        **{f"h{k}": np.round(ent2(P[k]), 3).tolist() for k in ["L1", "L2", "L3", "RB"]},
        **{f"j{k}": np.round(J[k], 4).tolist() for k in ["L1", "L2", "L3", "RB"]},
        **{f"t{k}": np.round(P[k].max(axis=1), 3).tolist() for k in ["L1", "L2", "L3", "RB"]},
    }

    # per-model answers and label confidences (no labels in these arrays)
    feats = {}
    for m in PANEL:
        d = ART / "features_legacy" / f"mnli_{m}_A"
        u = np.load(d / "uid.npy", allow_pickle=True)
        pos = {x: i for i, x in enumerate(u)}
        idx = np.array([pos[x] for x in uids])
        lp = np.load(d / "tf_logp.npy")[idx].astype(float)
        conf = np.exp(lp - lp.max(axis=1, keepdims=True))
        conf /= conf.sum(axis=1, keepdims=True)
        feats[m] = (np.load(d / "label_idx.npy")[idx], conf)

    # sample items: 12 per tercile of human disagreement, random with a fixed seed,
    # premises short enough to read (<= 220 chars), one item per premise
    texts = {}
    for line in open(ART / "inputs" / "items_mnli.jsonl", encoding="utf-8"):
        r = json.loads(line)
        texts[r["uid"]] = r
    rng = np.random.default_rng(7)
    cuts = np.quantile(hY, [1 / 3, 2 / 3])
    tercile = np.digitize(hY, cuts)
    chosen, seen = [], set()
    for t in range(3):
        cand = [i for i in rng.permutation(np.flatnonzero(tercile == t))
                if len(texts[uids[i]]["premise"]) <= 220]
        n = 0
        for i in cand:
            pid = texts[uids[i]]["premise_id"]
            if pid in seen:
                continue
            seen.add(pid)
            chosen.append((t, i))
            n += 1
            if n == 12:
                break

    samples = []
    for t, i in chosen:
        u = uids[i]
        samples.append({
            "uid": u,
            "tercile": int(t),
            "premise": texts[u]["premise"].strip(),
            "hypothesis": texts[u]["hypothesis"].strip(),
            "votes": [int(round(v * 100)) for v in Y[i]],
            "answers": [int(feats[m][0][i]) for m in PANEL],
            "conf": [np.round(feats[m][1][i], 3).tolist() for m in PANEL],
            "pred": {k: np.round(P[k][i], 3).tolist() for k in P},
            "jsd": {k: round(float(J[k][i]), 4) for k in J},
        })
    # fix rounding so votes sum to 100
    for s in samples:
        s["votes"][int(np.argmax(s["votes"]))] += 100 - sum(s["votes"])

    out = {
        "n": len(uids),
        "models": MODEL_NAMES,
        "summary": summary,
        "terciles": np.round(cuts, 3).tolist(),
        "all": allitems,
        "samples": samples,
    }
    points = {   # full distributions for every dev item: human votes and each level's prediction
        "uids": uids,
        "y": np.round(Y, 2).tolist(),
        **{k: np.round(P[k], 3).tolist() for k in ["L1", "L2", "L3", "RB"]},
        **{f"j{k}": np.round(J[k], 4).tolist() for k in ["L1", "L2", "L3", "RB"]},
    }
    (OUT.parent / "points.json").write_text(json.dumps(points, separators=(",", ":")), encoding="utf-8")
    allfile = OUT.parent / "items.json"          # fetched by the page for the all-items chart
    allfile.write_text(json.dumps(out.pop("all"), separators=(",", ":")), encoding="utf-8")
    OUT.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")   # inlined into the page
    print("samples", len(samples), "bytes", OUT.stat().st_size, allfile.stat().st_size)


if __name__ == "__main__":
    main()
