"""Build the CrowdPool explorer: one offline HTML page over the 1,275 development items.

Usage:
    python -m ladder.explorer [--out artifacts/explorer/index.html]

The page needs no network and no server: every number is embedded as JSON and drawn with inline SVG.
It shows, per item, the human split, the five LLMs' answers and confidences, every reading's predicted
split (held-out predictions from repeat 1 of 3, fold seed 11), the probability triangle, and the
router's decision; plus the ladder, panel-size and router charts from the registry.

Data rules: only development-pool items are included (``data.load_dev_labels`` refuses test uids);
no SNLI item. The page contains ChaosNLI premise / hypothesis text and vote shares, so it is written
under ``artifacts/`` (not committed) and is meant to be opened locally, not published.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ladder import data, features, metrics, paths, registry
from ladder.experiments.compare import CAVEAT, latest

MODELS = [("qwen", "Qwen2.5-7B"), ("gemma", "Gemma-2-9B"), ("olmo", "OLMo-2-7B"), ("mistral", "Mistral-7B"),
          ("granite", "Granite-3.3-8B")]
# key, experiment, run name, label, kind (for colour)
READINGS = [
    ("const", "X6", "const", "Constant prior (training mean)", "untrained"),
    ("meanconf", "X6", "meanconf_A", "Average confidence of the 5 LLMs", "untrained"),
    ("temp", "X6", "temp_A", "Same, one fitted temperature", "untrained"),
    ("enc0", "E5", "enc_zeroshot", "RoBERTa-large-MNLI, as is", "encoder"),
    ("enct", "E5", "enc_temp", "RoBERTa-large-MNLI + temperature", "encoder"),
    ("encft", "E5", "enc_finetune", "RoBERTa fine-tuned on 100-vote targets", "encoder"),
    ("L1", "E1", "R1_A", "L1 answers + linear reader", "ladder"),
    ("L2", "E1", "R2_A", "L2 confidences + linear reader", "ladder"),
    ("L2AC", "E2", "R2_AC", "L2 confidences, prompts A+C + reader", "ladder"),
    ("L3", "E1", "R4_A", "L3 last-layer state + linear reader", "ladder"),
    ("L3AC", "E2", "R4_AC", "L3 last-layer state, prompts A+C + reader", "ladder"),
]
ROUTER_SOURCES = ["R4_A", "R2_A", "R1_A", "enc_finetune", "temp_A", "meanconf_A", "const"]
TEMPLATE = Path(__file__).with_name("explorer_template.html")


def _r(x: float, n: int = 4) -> float:
    return round(float(x), n)


def repeat0(row: dict[str, Any], uids: list[str]) -> np.ndarray:
    """(N, 3) held-out predictions of repeat 0 (fold seed 11) in ``uids`` order."""
    pred = pd.read_parquet(paths.artifacts() / row["pred_path"])
    g = pred[pred["repeat"] == 0].set_index("uid").loc[uids]
    P = g[["p_e", "p_n", "p_c"]].to_numpy(dtype=np.float64)
    return P / P.sum(axis=1, keepdims=True)


def resampling_floor(Y: np.ndarray, seed: int = 2026, reps: int = 20) -> float:
    """Mean JSD between the 100-vote split and a fresh crowd of 100 drawn from it (the noise floor)."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        Z = np.stack([rng.multinomial(100, y) / 100.0 for y in Y])
        vals.append(metrics.jsd2(Z, Y).mean())
    return float(np.mean(vals))


def latest_router(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    hits = [r for r in rows if r["experiment_id"] == "RT" and not r.get("dirty")]
    return hits[-1] if hits else None


def build_data() -> dict[str, Any]:
    labels = data.load_dev_labels()
    uids = labels["uid"].tolist()
    prem = labels["premise_id"].astype(str).tolist()
    Y = labels[data.LABEL_COLS].to_numpy(dtype=np.float64)
    texts = data.load_items("mnli").set_index("uid").loc[uids]
    rows = registry.read()
    base = paths.base_config()["crossfit"]
    fold0 = data.make_folds(uids, prem, int(base["n_splits"]), int(base["fold_seeds"][0]))
    h_true = metrics.entropy2(Y)
    order = np.argsort(h_true, kind="stable")
    terc = np.empty(len(uids), dtype=int)
    for t, part in enumerate(np.array_split(order, 3)):
        terc[part] = t

    # LLM answers and confidences (prompt A)
    llm = []
    for m, _ in MODELS:
        ans = features.load(m, "A", "label_idx", uids)
        lp = features.rung_block("R2", m, "A", uids).astype(np.float64)
        conf = np.exp(lp - lp.max(axis=1, keepdims=True))
        conf /= conf.sum(axis=1, keepdims=True)
        llm.append((ans, conf))

    readings, preds = [], {}
    for key, exp, name, label, kind in READINGS:
        row = latest(rows, exp, name)
        if row is None:
            continue
        preds[key] = repeat0(row, uids)
        readings.append({"key": key, "label": label, "kind": kind, "run_id": row["run_id"],
                         "jsd": _r(row["metrics"]["jsd2"], 5), "votes": _r(row["metrics"]["votes_misplaced"], 2),
                         "acc": _r(row["metrics"]["majority_acc"], 3)})

    rt_row = latest_router(rows)
    router: dict[str, Any] | None = None
    rt_items: dict[str, pd.DataFrame] = {}
    if rt_row is not None:
        rdir = paths.artifacts() / "router" / rt_row["run_id"]
        summary = json.loads((rdir / "summary.json").read_text("utf-8"))
        its = pd.read_parquet(rdir / "items.parquet")
        a_main = summary["alphas"].index(float(summary["config"]["main_alpha"]))
        for name in ROUTER_SOURCES:
            rt_items[name] = its[its["source"] == name].set_index("uid").loc[uids]
        router = {"run_id": rt_row["run_id"], "alpha": summary["config"]["main_alpha"],
                  "variant": summary["routing_variant"], "costs": summary["config"]["costs"],
                  "alphas": summary["alphas"], "fixed_policies": summary["config"]["fixed_policies"],
                  "paired_budget": summary["paired_budget"], "sources": []}
        for e in summary["sources"]:
            b = e["budget"]
            router["sources"].append({
                "name": e["name"], "label": e["label"], "auroc": _r(e["auroc"], 3),
                "auroc_ci": [_r(x, 3) for x in e["auroc_ci95"]], "rho": _r(e["spearman_entropy"], 3),
                "q_fold": [_r(q, 4) for q in e["display_qhat_repeat0"]],
                "coverage": {k: [_r(c["mean"], 4) for c in v] for k, v in e["coverage"].items()},
                "auto": [_r(x["auto_share"], 4) for x in b], "cost": [_r(x["cost"], 3) for x in b],
                "err": {p: [_r(x["error"][p], 4) for x in b] for p in summary["policies"]},
                "auto_err": [None if x["auto_error"] is None else _r(x["auto_error"], 4) for x in b],
                "fixed": {k: _r(v, 4) for k, v in e["fixed"].items()},
                "roc": e["roc"], "main": a_main})

    items = []
    for i, u in enumerate(uids):
        it = {"u": u, "p": str(texts.iloc[i]["premise"]), "h": str(texts.iloc[i]["hypothesis"]),
              "y": [int(round(100 * v)) for v in Y[i]], "H": _r(h_true[i], 3), "t": int(terc[i]), "f": int(fold0[i]),
              "m": [[int(ans[i])] + [_r(c, 3) for c in conf[i]] for ans, conf in llm],
              "r": {k: [_r(v, 3) for v in P[i]] + [_r(metrics.jsd2(P[i:i + 1], Y[i:i + 1])[0], 4)]
                    for k, P in preds.items()}}
        if rt_items:
            rt = {}
            for name, df in rt_items.items():
                row = df.iloc[i]
                bits = int(row["set_e0"]) | (int(row["set_n0"]) << 1) | (int(row["set_c0"]) << 2)
                rt[name] = [_r(row["h_hat"], 3), bits, int(row["route_k0"]), _r(row["auto_share"], 3)]
            it["rt"] = rt
        items.append(it)

    panel = []
    for prefix, title in (("R1_A", "L1 answers"), ("R2_A", "L2 confidences"), ("R4_A", "L3 last-layer state")):
        runs = [r for r in rows if r["experiment_id"] == "E6" and r["name"].startswith(prefix + "_")
                and not r.get("dirty") and r["name"].split("_")[-1].isalpha() and r["name"].split("_")[-1].isupper()]
        by_size: dict[int, list[tuple[str, float]]] = {}
        for r in runs:
            sub = r["name"].split("_")[-1]
            by_size.setdefault(len(sub), []).append((sub, r["metrics"]["jsd2"]))
        panel.append({"label": title, "sizes": [
            {"k": k, "mean": _r(np.mean([v for _, v in s]), 5), "best": _r(min(v for _, v in s), 5),
             "worst": _r(max(v for _, v in s), 5), "best_sub": min(s, key=lambda t: t[1])[0],
             "subsets": sorted([[a, _r(b, 5)] for a, b in s], key=lambda t: t[1])}
            for k, s in sorted(by_size.items())]})

    return {"status": CAVEAT, "n_items": len(uids), "models": [n for _, n in MODELS], "readings": readings,
            "floor": _r(resampling_floor(Y), 5), "router": router, "panel": panel, "items": items}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=paths.artifacts() / "explorer" / "index.html")
    args = ap.parse_args(argv)
    payload = json.dumps(build_data(), separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    html = TEMPLATE.read_text("utf-8").replace("/*__DATA__*/null", payload)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, "utf-8")
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
