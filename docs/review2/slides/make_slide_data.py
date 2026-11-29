"""Collect every number and plot series used by the review-2 slides into slide_data.json.

Reads only clean registry runs (and their prediction files), the IA summary and the report's generated numbers, so
the slides show the same values as the report. Run from the repository root:

    .venv/Scripts/python.exe docs/review2/slides/make_slide_data.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ladder import data, features, metrics, paths, preprocess, registry
from ladder.experiments.compare import latest, per_item_jsd

OUT = Path(__file__).with_name("slide_data.json")
GEN = paths.docs_dir() / "review2" / "report" / "generated"
WORKED = "100637e"


def report_numbers() -> dict[str, str]:
    """Plain-text values of numbers.tex (LaTeX minus signs and percent escapes removed)."""
    text = (GEN / "numbers.tex").read_text("utf-8")
    out = {}
    for key, val in re.findall(r"\\csname cpn@([^\\]+)\\endcsname\{(.*)\}$", text, flags=re.M):
        val = val.replace("\\ensuremath{-}", "\u2212").replace("\\%", "%")
        val = re.sub(r"\\ensuremath\{([0-9.]+)\\times10\^\{(-?\d+)\}\}", lambda m: f"{m.group(1)}e{m.group(2)}", val)
        val = val.replace("\\texttt{", "").replace("}", "").replace("\\mid", "|")
        out[key] = val
    return out


def lbfgs_trace(X: np.ndarray, Y: np.ndarray, lam: float) -> list[float]:
    """Objective of the R-LIN reader (ladder.readers.fit_lin) after every L-BFGS iteration, starting at W = 0."""
    n, d = X.shape
    K = Y.shape[1]

    def obj(w):
        W, b = w[: d * K].reshape(d, K), w[d * K:]
        Z = X @ W + b
        Z = Z - Z.max(axis=1, keepdims=True)
        logp = Z - np.log(np.exp(Z).sum(axis=1, keepdims=True))
        G = (np.exp(logp) - Y) / n
        loss = -(Y * logp).sum(axis=1).mean() + lam * (W ** 2).sum()
        return loss, np.concatenate([(X.T @ G + 2.0 * lam * W).ravel(), G.sum(axis=0)])

    w0 = np.zeros(d * K + K)
    trace = [float(obj(w0)[0])]
    minimize(obj, w0, jac=True, method="L-BFGS-B", callback=lambda w: trace.append(float(obj(w)[0])))
    return trace


def main() -> None:
    labels = data.load_dev_labels()
    uids = labels["uid"].tolist()
    prem = labels["premise_id"].astype(str).tolist()
    Y = labels[data.LABEL_COLS].to_numpy(dtype=float)
    rows = registry.read()
    base = paths.base_config()
    out: dict = {"numbers": report_numbers()}

    # IA summary: measured agreement, per-reading rho, LLMs as annotators
    ia = [r for r in rows if r["experiment_id"] == "IA" and not r.get("dirty")][-1]
    S = json.loads((paths.artifacts() / "iaa" / ia["run_id"] / "summary.json").read_text("utf-8"))
    items = pd.read_parquet(paths.artifacts() / "iaa" / ia["run_id"] / "items.parquet")
    edges = np.round(np.arange(0.30, 1.0001, 0.05), 2)
    counts, _ = np.histogram(items["P_human"].to_numpy(), bins=edges)
    out["agreement_hist"] = {"edges": edges.tolist(), "counts": counts.tolist()}
    out["ia"] = {"run_id": ia["run_id"], "human": S["human"], "sources": S["sources"], "comparisons": S["comparisons"],
                 "annotators": S["annotators"], "worked": S["worked"]}

    # JSD of every reading shown on the slides
    readings = {"enc0": ("E5", "enc_zeroshot"), "const": ("X6", "const"), "voteA": ("X6", "vote_A"),
                "meanconfA": ("X6", "meanconf_A"), "L1": ("E1", "R1_A"), "tempA": ("X6", "temp_A"),
                "encft": ("E5", "enc_finetune"), "L2": ("E1", "R2_A"), "L2AC": ("E2", "R2_AC"),
                "L3": ("E1", "R4_A"), "L3AC": ("E2", "R4_AC"), "L3mid": ("E1", "R5_A")}
    found = {k: latest(rows, *v) for k, v in readings.items()}
    out["jsd"] = {k: r["metrics"]["jsd2"] for k, r in found.items()}
    out["votes_misplaced"] = {k: r["metrics"]["votes_misplaced"] for k, r in found.items()}
    out["run_ids"] = {k: r["run_id"] for k, r in found.items()}

    # mean JSD by thirds of human disagreement (same split as compare.by_tercile)
    H = metrics.entropy2(Y)
    order = np.argsort(H, kind="stable")
    terc = np.empty(len(H), dtype=int)
    for t, idx in enumerate(np.array_split(order, 3)):
        terc[idx] = t
    terc_out = {"mean_entropy": [float(H[terc == t].mean()) for t in range(3)]}
    for k in ("encft", "L1", "L2", "L3"):
        jsd = per_item_jsd(found[k], labels).loc[uids].to_numpy()
        terc_out[k] = [float(jsd[terc == t].mean()) for t in range(3)]
    out["terciles"] = terc_out

    # worked item: the five models' L2 label probabilities and written answers
    i = uids.index(WORKED)
    probs, answers = {}, {}
    for m in features.PANEL:
        lp = features.rung_block("R2", m, "A", [WORKED])[0].astype(float)
        p = np.exp(lp - lp.max())
        probs[m] = (p / p.sum()).tolist()
        answers[m] = "ENC"[int(features.load(m, "A", "label_idx", [WORKED])[0])]
    out["worked"] = {"uid": WORKED, "y": Y[i].tolist(), "probs": probs, "answers": answers}

    # L-BFGS convergence of the worked item's fold (repeat 1), with the lam each registered run chose
    seed = int(base["crossfit"]["fold_seeds"][0])
    folds = data.make_folds(uids, prem, int(base["crossfit"]["n_splits"]), seed)
    tr = folds != folds[i]
    pp = base["preprocess"]
    traces = {}
    for key, rung in (("L1", "R1"), ("L2", "R2"), ("L3", "R4")):
        row = found[key]
        info = json.loads((paths.artifacts() / Path(row["pred_path"]).parent / "info.json").read_text("utf-8"))
        lam = next(x["lam"] for x in info["folds"] if int(x["seed"]) == seed and int(x["fold"]) == int(folds[i]))
        raw = [features.rung_block(rung, m, "A", uids, "legacy", "answer_pos") for m in features.PANEL]
        X = np.concatenate([preprocess.transform(preprocess.fit(b[tr], k=int(pp["k"]), clip=float(pp["clip"]),
                                                                eps=float(pp["eps"])), b) for b in raw], axis=1)
        traces[key] = {"lam": lam, "J": lbfgs_trace(X[tr], Y[tr], lam)}
    out["lbfgs"] = traces

    # router budget curve and fixed-k references (from the report's generated data)
    rb = pd.read_csv(GEN / "router_budget.dat", sep=r"\s+")
    rf = pd.read_csv(GEN / "router_fixed.dat", sep=r"\s+")
    out["router"] = {"alpha": rb["alpha"].tolist(), "cost": rb["cost"].tolist(), "router": rb["router"].tolist(),
                     "shuffled": rb["shuffled"].tolist(), "L2cost": rb["L2cost"].tolist(),
                     "L2router": rb["L2router"].tolist(), "fixed_k": rf["k"].tolist(), "fixed_err": rf["err"].tolist()}
    for key in ("L1", "L2", "L3"):
        pf = pd.read_csv(GEN / f"panel_{key}.dat", sep=r"\s+")
        out.setdefault("panel", {})[key] = pf["mean"].tolist()
    OUT.write_text(json.dumps(out, indent=1), "utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
