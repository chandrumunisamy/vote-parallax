"""Inter-annotator agreement (experiment IA): how much the 100 annotators of each item agree, and how well each
reading's cross-fitted split predicts that agreement. Trains nothing.

Usage:
    python -m ladder.experiments.iaa [configs/experiments/IA.yaml] [--out docs/results_iaa.md]

What is computed (formulas in ``ladder.iaa``):

* Measured agreement on the development pool: per-item agreement P_i, Fleiss' kappa, Krippendorff's alpha,
  the large-crowd kappa from the vote shares, and how P_i is spread over items.
* Predicted agreement: for every source run, A_i = sum_c p_ic^2 per repeat, averaged over the 3 repeats
  (as per-item losses are in ``ladder.stats``); Spearman rho between A_i and P_i over items, with a
  premise-cluster bootstrap interval; the corpus kappa implied by the predicted splits (mean of repeats).
* Paired differences in rho between sources, on the same bootstrap draws.
* An upper reference: rho between P_i and P_i of a fresh crowd of 100 drawn from each item's votes.
* The five LLMs' written answers (L1, prompt A) as five more annotators: agreement with a random human,
  match with the 100-vote plurality, Cohen's kappa against the plurality label, Fleiss' kappa among the
  five, and rho between their per-item agreement and the humans'.

Outputs: ``artifacts/iaa/{run_id}/summary.json`` and ``items.parquet``, one registry row (experiment IA) and
``docs/results_iaa.md``. A run whose run_id is already in the registry is not recomputed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from ladder import data, features, iaa, metrics, paths, registry
from ladder.experiments.compare import CAVEAT, latest
from ladder.experiments.route import load_predictions

QUANTILES = (0, 10, 25, 50, 75, 90, 100)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def measured(C: np.ndarray, Y: np.ndarray, cfg: dict[str, Any]) -> dict[str, Any]:
    """Agreement among the human annotators of the development pool."""
    P = iaa.item_agreement(C)
    f = iaa.fleiss_kappa(C)
    H = metrics.entropy2(Y)
    return {**f, "alpha": iaa.krippendorff_alpha_nominal(C), "kappa_inf": iaa.kappa_from_shares(Y),
            "P_quantiles": {str(q): float(np.percentile(P, q)) for q in QUANTILES},
            "share_P_below_half": float((P < 0.5).mean()),
            "share_no_majority": float((Y.max(axis=1) < 0.5).mean()),
            "spearman_P_H": iaa.spearman(P, H),
            "ceiling": iaa.resampled_crowd_ceiling(C, int(cfg["ceiling_sims"]), int(cfg["seed"]))}


def llm_annotators(cfg: dict[str, Any], uids: list[str], Y: np.ndarray, P_h: np.ndarray
                   ) -> tuple[dict[str, Any], np.ndarray, dict[str, str]]:
    """The LLMs' L1 answers as annotators. Returns the summary, per-item LLM agreement and input hashes."""
    panel, cond = list(cfg["annotator_panel"]), str(cfg["annotator_cond"])
    lab = np.stack([features.load(m, cond, "label_idx", uids) for m in panel], axis=1).astype(np.int64)
    N = len(Y)
    plur_set = Y >= Y.max(axis=1, keepdims=True) - 1e-12           # (N, 3) labels tied for most votes
    rng = np.random.default_rng(int(cfg["seed"]))
    plur = np.array([rng.choice(np.flatnonzero(row)) for row in plur_set])
    models = []
    for j, m in enumerate(panel):
        a = lab[:, j]
        models.append({"model": m,
                       "agree_random_human": float(Y[np.arange(N), a].mean()),
                       "plurality_match": float(plur_set[np.arange(N), a].mean()),
                       "cohen_kappa_plurality": iaa.cohen_kappa(a, plur),
                       "label_shares": (np.bincount(a, minlength=3) / N).tolist()})
    C_llm = np.stack([(lab == c).sum(axis=1) for c in range(3)], axis=1)
    P_llm = iaa.item_agreement(C_llm)
    f = iaa.fleiss_kappa(C_llm)
    all_agree = C_llm.max(axis=1) == len(panel)
    manifest = json.loads(paths.manifest_json().read_text("utf-8"))
    hashes = {}
    for m in panel:
        e = next(x for x in manifest["legacy"] if x["model"] == m and x["cond"] == cond)
        hashes[f"legacy/{m}_{cond}/label_idx"] = e["files"]["label_idx"]["sha256"]
    summary = {"models": models, "cond": cond,
               "human_agree_random_human": float(P_h.mean()),
               "human_plurality_match": float((Y * plur_set).sum(axis=1).mean()),
               "n_plurality_ties": int((plur_set.sum(axis=1) > 1).sum()),
               "fleiss_kappa_llm": f["kappa"], "P_bar_llm": f["P_bar"],
               "share_all_agree": float(all_agree.mean()),
               "P_human_all_agree": float(P_h[all_agree].mean()), "P_human_rest": float(P_h[~all_agree].mean())}
    return summary, P_llm, hashes


def compute(cfg: dict[str, Any], labels: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame, dict[str, str]]:
    uids = labels["uid"].tolist()
    prem = labels["premise_id"].astype(str).tolist()
    Y = labels[data.LABEL_COLS].to_numpy(dtype=np.float64)
    C = iaa.counts_from_shares(Y, labels["n_votes"].to_numpy())
    P_h = iaa.item_agreement(C)
    human = measured(C, Y, cfg)
    base = paths.base_config()["crossfit"]
    rows = registry.read()
    srcs, A, hashes = [], {}, {}
    for key, label, exp, name in cfg["sources"]:
        row = latest(rows, exp, name)
        if row is None:
            raise ValueError(f"no clean registry row for {exp} {name}")
        Pr = load_predictions(row, uids, prem, list(base["fold_seeds"]), int(base["n_splits"]))
        A[key] = np.mean([iaa.predicted_agreement(p) for p in Pr], axis=0)
        hashes[row["run_id"]] = _sha256(paths.artifacts() / row["pred_path"])
        srcs.append({"key": key, "label": label, "experiment_id": exp, "name": name, "run_id": row["run_id"],
                     "spearman": iaa.spearman(A[key], P_h),
                     "pearson": float(np.corrcoef(A[key], P_h)[0, 1]) if A[key].std() > 0 else float("nan"),
                     "kappa_hat": float(np.mean([iaa.kappa_from_shares(p) for p in Pr])),
                     "mean_A": float(A[key].mean())})
    ann, P_llm, ann_hashes = llm_annotators(cfg, uids, Y, P_h)
    hashes.update(ann_hashes)

    def rho_of(vec: np.ndarray):
        return lambda idx: iaa.spearman(vec[idx], P_h[idx])

    stats_fns = {s["key"]: rho_of(A[s["key"]]) for s in srcs}
    stats_fns["llm_human"] = rho_of(P_llm)
    boots = iaa.bootstrap_stats(stats_fns, prem, int(cfg["n_boot"]), int(cfg["seed"]))
    for s in srcs:
        b = boots[s["key"]]
        s["spearman_ci95"] = [float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))]
    ann["spearman_llm_human"] = iaa.spearman(P_llm, P_h)
    ann["spearman_llm_human_ci95"] = [float(np.percentile(boots["llm_human"], 2.5)),
                                      float(np.percentile(boots["llm_human"], 97.5))]
    by = {s["key"]: s for s in srcs}
    comps = []
    for a, b in cfg["comparisons"]:
        d = boots[b] - boots[a]
        comps.append({"first": a, "second": b, "delta": by[b]["spearman"] - by[a]["spearman"],
                      "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]})
    wi = uids.index(str(cfg["worked_uid"]))
    summary = {"n_items": len(uids), "n_premises": int(labels["premise_id"].nunique()), "caveat": CAVEAT,
               "human": human, "sources": srcs, "comparisons": comps, "annotators": ann,
               "worked": {"uid": str(cfg["worked_uid"]), "P": float(P_h[wi]), "P_llm": float(P_llm[wi]),
                          "A": {k: float(v[wi]) for k, v in A.items()}}}
    items = pd.DataFrame({"uid": uids, "premise_id": prem, "P_human": P_h, "H_human": metrics.entropy2(Y),
                          "P_llm": P_llm, **{f"A_{k}": v for k, v in A.items()}})
    return summary, items, hashes


def write_document(S: dict[str, Any], run_id: str, out: Path) -> None:
    h, ann = S["human"], S["annotators"]
    q = h["P_quantiles"]
    lines = ["# Inter-annotator agreement (exploratory, development pool)", "", S["caveat"], "",
             f"Generated by `python -m ladder.experiments.iaa` (run `{run_id}`). Nothing is trained: the numbers "
             "come from the 100 votes per item, the cross-fitted prediction files of the runs named below and the "
             "cached L1 answers.", "",
             "Per-item agreement P_i = sum_c n_ic (n_ic - 1) / (n (n - 1)): the chance that two different annotators "
             "of item i agree. A reader's predicted agreement is A_i = sum_c p_ic^2, averaged over the 3 repeats.", "",
             "## 1. Agreement among the 100 annotators", "",
             "| Quantity | Value |", "|---|---|",
             f"| items x annotators | {S['n_items']} x 100 |",
             f"| label shares (E, N, C) | {', '.join(f'{v:.3f}' for v in h['shares'])} |",
             f"| mean per-item agreement P_bar | {h['P_bar']:.4f} |",
             f"| chance agreement P_e | {h['P_e']:.4f} |",
             f"| Fleiss' kappa | {h['kappa']:.4f} |",
             f"| Krippendorff's alpha (nominal) | {h['alpha']:.4f} |",
             f"| kappa from the vote shares (large-crowd value) | {h['kappa_inf']:.4f} |",
             f"| P_i quantiles 0/10/25/50/75/90/100 | {' / '.join(f'{q[k]:.3f}' for k in map(str, QUANTILES))} |",
             f"| items with P_i < 0.5 | {100 * h['share_P_below_half']:.1f}% |",
             f"| items where no label has 50 votes | {100 * h['share_no_majority']:.1f}% |",
             f"| Spearman(P_i, H(y)) | {h['spearman_P_H']:.3f} |",
             f"| Spearman(P_i, P_i of a fresh crowd of 100), mean of {h['ceiling']['n_sims']} | "
             f"{h['ceiling']['mean']:.3f} [{h['ceiling']['p2.5']:.3f}, {h['ceiling']['p97.5']:.3f}] |", "",
             "## 2. Predicted against measured per-item agreement", "",
             "95% interval: premise-cluster bootstrap, same draws for every reading. kappa_hat: corpus kappa implied "
             f"by the predicted splits, against {h['kappa_inf']:.3f} from the vote shares.", "",
             "| Reading | Spearman rho | 95% CI | Pearson r | kappa_hat | run_id |", "|---|---|---|---|---|---|"]
    for s in S["sources"]:
        lines.append(f"| {s['label']} | {s['spearman']:.3f} | [{s['spearman_ci95'][0]:.3f}, {s['spearman_ci95'][1]:.3f}] "
                     f"| {s['pearson']:.3f} | {s['kappa_hat']:.3f} | `{s['run_id']}` |")
    lines += ["", "| Comparison | delta rho (second - first) | 95% CI |", "|---|---|---|"]
    for c in S["comparisons"]:
        lines.append(f"| {c['first']} -> {c['second']} | {c['delta']:+.3f} | [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}] |")
    lines += ["", f"## 3. The five LLMs as annotators (L1 answers, prompt {ann['cond']})", "",
              "| Annotator | P(a random human agrees) | matches 100-vote plurality | Cohen's kappa vs plurality |",
              "|---|---|---|---|",
              f"| a random human of the 100 | {ann['human_agree_random_human']:.3f} | {ann['human_plurality_match']:.3f} | - |"]
    for m in ann["models"]:
        lines.append(f"| {m['model']} | {m['agree_random_human']:.3f} | {m['plurality_match']:.3f} | "
                     f"{m['cohen_kappa_plurality']:.3f} |")
    lines += ["", f"Fleiss' kappa among the five LLMs: {ann['fleiss_kappa_llm']:.3f} (humans {h['kappa']:.3f}). "
              f"Spearman between LLM-LLM and human-human per-item agreement: {ann['spearman_llm_human']:.3f} "
              f"[{ann['spearman_llm_human_ci95'][0]:.3f}, {ann['spearman_llm_human_ci95'][1]:.3f}]. All five agree on "
              f"{100 * ann['share_all_agree']:.1f}% of items; human P_bar there {ann['P_human_all_agree']:.3f}, "
              f"elsewhere {ann['P_human_rest']:.3f}. Plurality ties among the 100 votes: {ann['n_plurality_ties']} items "
              "(broken at random for Cohen's kappa; a label tied for most votes counts as a plurality match).", "",
              f"Worked item {S['worked']['uid']}: P_i = {S['worked']['P']:.3f}; predicted "
              + ", ".join(f"{k} {v:.3f}" for k, v in S["worked"]["A"].items()) + "."]
    out.write_text("\n".join(lines) + "\n", "utf-8")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config", type=Path, nargs="?", default=paths.repo_root() / "configs" / "experiments" / "IA.yaml")
    ap.add_argument("--out", type=Path, default=paths.docs_dir() / "results_iaa.md")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text("utf-8"))
    labels = data.load_dev_labels()
    rows = registry.read()
    source_runs = {}
    for key, _, exp, name in cfg["sources"]:
        row = latest(rows, exp, name)
        if row is None:
            raise ValueError(f"no clean registry row for {exp} {name}")
        source_runs[key] = row["run_id"]
    sha, dirty = registry.git_state()
    config = {**cfg, "source_runs": source_runs}
    run_id = registry.make_run_id(cfg["experiment_id"], config, sha)
    out_dir = paths.artifacts() / "iaa" / run_id
    if registry.find(run_id) is not None and (out_dir / "summary.json").is_file():
        print(f"{run_id} already in the registry: rebuilding the document from its summary")
        summary = json.loads((out_dir / "summary.json").read_text("utf-8"))
    else:
        print(f"IA: {len(cfg['sources'])} readings, git {sha[:8]} dirty={dirty}", flush=True)
        t0 = time.time()
        summary, items, hashes = compute(cfg, labels)
        summary["run_id"] = run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), "utf-8")
        items.to_parquet(out_dir / "items.parquet", index=False)
        compact = {"fleiss_kappa": summary["human"]["kappa"], "alpha": summary["human"]["alpha"],
                   "ceiling": summary["human"]["ceiling"]["mean"],
                   "spearman": {s["key"]: s["spearman"] for s in summary["sources"]},
                   "fleiss_kappa_llm": summary["annotators"]["fleiss_kappa_llm"]}
        registry.log_run({"run_id": run_id, "experiment_id": cfg["experiment_id"], "name": "agreement",
                          "config": config, "config_hash": registry.config_hash(config), "git_sha": sha,
                          "dirty": dirty, "input_hashes": hashes, "n_items": summary["n_items"], "metrics": compact,
                          "pred_path": str((out_dir / "items.parquet").relative_to(paths.artifacts())),
                          "seconds": round(time.time() - t0, 1)})
        print(f"logged {run_id} ({time.time() - t0:.0f}s)")
    write_document(summary, run_id, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
