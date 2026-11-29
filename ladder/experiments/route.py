"""Disagreement router (experiment RT): conformal label sets, contested-item detection and a simulated
annotation budget, all on the cross-fitted development predictions. Trains nothing.

Usage:
    python -m ladder.experiments.route [configs/experiments/RT.yaml] [--out docs/results_router.md]

Design
------
Each outer fold of each cross-fitting repeat was predicted by one reader trained on the other four folds,
so inside a fold the reader is fixed and every item in the fold is held out from it. The fold's premises
are split at random into a calibration half and an evaluation half, ``splits_per_fold`` times. The
threshold q is computed on the calibration half; sets, coverage and routing are scored on the evaluation
half. That is split conformal prediction with a fixed predictor, so the guarantee in ``ladder.router``
holds within every split, with premises (not items) as the exchangeable units.

Every source sees the same splits, the same calibration labels and the same simulated annotators, so
differences between sources are paired. An item is an evaluation item in about half of the
3 x splits_per_fold splits of its folds; per-item results are averaged over those splits first.

Simulated annotation: an item sent to k annotators gets the first k of its 100 real votes taken in a
random order (without replacement). Its final label is their plurality, with ties and k = 0 decided by
the reader. The final label is correct if it is one of the 100-vote plurality labels.

Outputs: ``artifacts/router/{run_id}/summary.json`` and ``items.parquet``, one registry row
(experiment RT), ``docs/results_router.md`` and ``docs/figures/router_*.svg``. A run whose run_id is
already in the registry is not recomputed: the document and figures are rebuilt from its summary.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

from ladder import data, metrics, paths, registry, router, stats, svgplot
from ladder.experiments.compare import CAVEAT, latest

POLICIES = ("router", "shuffled", "entropy_ranked", "oracle", "uniform")
POLICY_TEXT = {"router": "router (conformal sets)", "shuffled": "same budget, random items",
               "entropy_ranked": "same budget, highest H(p) first", "oracle": "same budget, highest human H first",
               "uniform": "same budget, spread evenly"}
LABELS = ("E", "N", "C")


@dataclass
class Source:
    """One registry run used by the router: its table label and out-of-fold predictions (R, N, 3)."""

    label: str
    experiment_id: str
    name: str
    run_id: str
    pred_sha256: str
    P: np.ndarray


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_predictions(row: dict[str, Any], uids: list[str], premise_ids: list[str], fold_seeds: list[int],
                     n_folds: int) -> np.ndarray:
    """(R, N, 3) out-of-fold predictions in ``uids`` order; checks the fold ids against ``make_folds``."""
    pred = pd.read_parquet(paths.artifacts() / row["pred_path"])
    P = np.zeros((len(fold_seeds), len(uids), 3))
    for r, seed in enumerate(fold_seeds):
        g = pred[pred["repeat"] == r].set_index("uid")
        if len(g) != len(uids) or set(g.index) != set(uids):
            raise ValueError(f"{row['run_id']}: repeat {r} does not cover the {len(uids)} development items")
        g = g.loc[uids]
        if not np.array_equal(g["fold"].to_numpy(), data.make_folds(uids, premise_ids, n_folds, seed)):
            raise ValueError(f"{row['run_id']}: fold ids of repeat {r} differ from make_folds(seed={seed})")
        p = g[["p_e", "p_n", "p_c"]].to_numpy(dtype=np.float64)
        P[r] = p / p.sum(axis=1, keepdims=True)
    return P


def load_sources(cfg: dict[str, Any], uids: list[str], premise_ids: list[str]) -> list[Source]:
    base = paths.base_config()["crossfit"]
    rows = registry.read()
    out = []
    for label, exp, name in cfg["sources"]:
        row = latest(rows, exp, name)
        if row is None:
            raise ValueError(f"no clean registry row for {exp} {name}")
        P = load_predictions(row, uids, premise_ids, list(base["fold_seeds"]), int(base["n_splits"]))
        out.append(Source(label, exp, name, row["run_id"], _sha256(paths.artifacts() / row["pred_path"]), P))
    return out


# ------------------------------------------------------------------------------------- simulation
def simulate(cfg: dict[str, Any], sources: list[Source], Y: np.ndarray, uids: list[str],
             premise_ids: list[str]) -> dict[str, np.ndarray]:
    """Run every calibration / evaluation split; returns per-item sums (divide by ``n_eval``) and per-split values."""
    base = paths.base_config()["crossfit"]
    fold_seeds, n_folds = list(base["fold_seeds"]), int(base["n_splits"])
    alphas, variants = list(cfg["alphas"]), [tuple(v) for v in cfg["variants"]]
    t_route = variants.index(tuple(cfg["routing_variant"]))
    costs = {int(k): int(v) for k, v in cfg["costs"].items()}
    fixed = [int(k) for k in cfg["fixed_policies"]]
    n_splits = int(cfg["splits_per_fold"])
    reference = str(cfg.get("reference", "all"))            # RS sensitivity: "disjoint"
    one_per_premise = bool(cfg.get("one_per_premise", False))  # RS sensitivity
    if reference not in ("all", "disjoint"):
        raise ValueError(f"unknown reference {reference!r}")
    S, T, A, N, K = len(sources), len(variants), len(alphas), len(Y), len(POLICIES)
    max_k = max(max(costs.values()), max(fixed))
    counts = router.vote_counts(Y)
    prem = np.asarray(premise_ids)
    rng = np.random.default_rng(int(cfg["seed"]))
    total_splits = len(fold_seeds) * n_folds * n_splits

    sim = {"n_eval": np.zeros(N),
           "cov": np.zeros((S, T, A, N)), "size": np.zeros((S, T, A, N, 3)), "member": np.zeros((S, T, A, N, 3)),
           "err": np.zeros((S, A, K, N)), "cost": np.zeros((S, A, K, N)),
           "auto_n": np.zeros((S, A, N)), "auto_err": np.zeros((S, A, N)),
           "err_fixed": np.zeros((S, len(fixed), N)),
           "split_cov": np.zeros((S, T, A, total_splits)), "split_cost": np.zeros((S, A, total_splits)),
           "qhat": np.zeros((S, T, A, len(fold_seeds), n_folds, n_splits))}
    j = 0
    for r, seed in enumerate(fold_seeds):
        folds = data.make_folds(uids, premise_ids, n_folds, seed)
        for f in range(n_folds):
            idx = np.flatnonzero(folds == f)
            premises = np.unique(prem[idx])
            n_cal = int(round(len(premises) * float(cfg["cal_frac"])))
            for s in range(n_splits):
                is_cal = np.isin(prem[idx], rng.permutation(premises)[:n_cal])
                is_ev = ~is_cal
                if one_per_premise:                            # RS: one random item per premise on both sides
                    keep = router.one_per_group(prem[idx], rng)
                    is_cal, is_ev = is_cal & keep, is_ev & keep
                cal, ev = idx[is_cal], idx[is_ev]
                votes = router.shuffled_votes(counts[idx], rng)
                v_ev = votes[is_ev][:, :max_k]
                cal_label = {"annotator": votes[is_cal][:, 0], "plurality": router.plurality_draw(Y[cal], rng)}
                split_seed = int(rng.integers(2**32))          # same allocation draws for every source and alpha
                sim["n_eval"][ev] += 1
                Y_ev = Y[ev]
                # reference that decides whether a final label is correct: all 100 votes (RT), or only the
                # votes the simulated annotators never see (RS "disjoint": columns max_k.. of the shuffle)
                Y_ref = Y_ev if reference == "all" else router.reference_shares(votes[is_ev][:, max_k:])
                h_true = metrics.entropy2(Y_ev)
                n_ev = len(ev)
                for si, src in enumerate(sources):
                    P_cal, P_ev = src.P[r, cal], src.P[r, ev]
                    h_hat = router.predicted_entropy(P_ev)
                    for fi, k in enumerate(fixed):
                        lab = router.final_labels(v_ev, np.full(n_ev, k), P_ev)
                        sim["err_fixed"][si, fi, ev] += 1.0 - router.label_correct(lab, Y_ref)
                    for ti, (score, target) in enumerate(variants):
                        s_cal = router.calibration_scores(P_cal, cal_label[target], score)
                        for ai, alpha in enumerate(alphas):
                            q = router.conformal_threshold(s_cal, float(alpha))
                            sim["qhat"][si, ti, ai, r, f, s] = q
                            C = router.label_sets(P_ev, q, score)
                            c = router.target_coverage(C, Y_ev, target)
                            size = C.sum(axis=1)
                            sim["cov"][si, ti, ai, ev] += c
                            sim["split_cov"][si, ti, ai, j] = c.mean()
                            sim["size"][si, ti, ai, ev, size - 1] += 1
                            sim["member"][si, ti, ai, ev] += C
                            if ti != t_route:
                                continue
                            k_router = router.annotators_for(size, costs)
                            alloc = {"router": k_router,
                                     "shuffled": router.shuffled_allocation(
                                         k_router, np.random.default_rng([split_seed, 1])),
                                     "entropy_ranked": router.ranked_allocation(k_router, h_hat),
                                     "oracle": router.ranked_allocation(k_router, h_true),
                                     "uniform": router.uniform_allocation(
                                         int(k_router.sum()), n_ev, np.random.default_rng([split_seed, 2]))}
                            for pi, policy in enumerate(POLICIES):
                                kk = alloc[policy]
                                wrong = 1.0 - router.label_correct(router.final_labels(v_ev, kk, P_ev), Y_ref)
                                sim["err"][si, ai, pi, ev] += wrong
                                sim["cost"][si, ai, pi, ev] += kk
                                if policy == "router":
                                    sim["auto_n"][si, ai, ev] += kk == 0
                                    sim["auto_err"][si, ai, ev] += wrong * (kk == 0)
                            sim["split_cost"][si, ai, j] = k_router.mean()
                j += 1
    return sim


# ------------------------------------------------------------------------------------- summary
def _tercile(Y: np.ndarray) -> np.ndarray:
    h = metrics.entropy2(Y)
    order = np.argsort(h, kind="stable")
    t = np.empty(len(h), dtype=np.int64)
    for i, part in enumerate(np.array_split(order, 3)):
        t[part] = i
    return t


def _roc_points(score: np.ndarray, positive: np.ndarray, n_points: int = 120) -> list[list[float]]:
    """(false-positive rate, true-positive rate) at every distinct threshold, thinned to about n_points."""
    order = np.argsort(-score, kind="stable")
    s, pos = score[order], positive[order]
    tps, fps = np.cumsum(pos), np.cumsum(~pos)
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]       # last index of each distinct score
    tpr, fpr = np.r_[0.0, tps[last] / pos.sum()], np.r_[0.0, fps[last] / (~pos).sum()]
    keep = np.unique(np.linspace(0, len(tpr) - 1, min(n_points, len(tpr))).astype(int))
    return [[round(float(fpr[i]), 4), round(float(tpr[i]), 4)] for i in keep]


def _paired(d: np.ndarray, prem: np.ndarray, scfg: dict[str, Any]) -> dict[str, Any]:
    res = stats.paired(d, prem, int(scfg["n_perm"]), int(scfg["n_boot"]), int(scfg["seed"]))
    return {"delta": res["delta"], "ci95": res["ci95"], "p": res["p"], "n_items": res["n_items"]}


def summarise(cfg: dict[str, Any], sources: list[Source], sim: dict[str, np.ndarray], labels: pd.DataFrame
              ) -> tuple[dict[str, Any], pd.DataFrame]:
    """Aggregate the simulation into the summary (JSON-ready) and the per-item table."""
    scfg = paths.base_config()["stats"]
    Y = labels[data.LABEL_COLS].to_numpy()
    uids = labels["uid"].tolist()
    prem = labels["premise_id"].astype(str).to_numpy()
    alphas = [float(a) for a in cfg["alphas"]]
    variants = [tuple(v) for v in cfg["variants"]]
    keys = [f"{s}/{t}" for s, t in variants]
    a_main = alphas.index(float(cfg["main_alpha"]))
    t_route = variants.index(tuple(cfg["routing_variant"]))
    route_score = variants[t_route][0]
    names = [s.name for s in sources]
    m_main = names.index(cfg["main_source"])
    n = sim["n_eval"]
    if (n == 0).any():
        raise ValueError("some items were never evaluation items; raise splits_per_fold")
    contested = router.contested_mask(Y)
    terc = _tercile(Y)
    h_true = metrics.entropy2(Y)

    h_hat = np.stack([router.predicted_entropy(s.P.reshape(-1, 3)).reshape(s.P.shape[:2]).mean(axis=0)
                      for s in sources])                                         # (S, N) mean over repeats
    boot = router.bootstrap_auroc(list(h_hat), contested, prem, int(scfg["n_boot"]), int(scfg["seed"]))
    out: dict[str, Any] = {"config": cfg, "alphas": alphas, "variants": keys,
                           "routing_variant": keys[t_route], "policies": list(POLICIES),
                           "n_items": len(uids), "n_contested": int(contested.sum()),
                           "contested_entropy_min": float(h_true[contested].min()),
                           "splits_total": int(sim["split_cov"].shape[-1]),
                           "eval_per_item": [float(n.min()), float(n.mean()), float(n.max())],
                           "sources": []}
    item_frames = []
    for si, src in enumerate(sources):
        cov = sim["cov"][si] / n                          # (T, A, N) per-item mean coverage
        size_share = sim["size"][si] / n[:, None]         # (T, A, N, 3)
        err = sim["err"][si] / n                          # (A, K, N)
        cost = sim["cost"][si] / n
        auto = sim["auto_n"][si] / n                      # (A, N) share of evaluations auto-labelled
        entry: dict[str, Any] = {
            "label": src.label, "experiment_id": src.experiment_id, "name": src.name, "run_id": src.run_id,
            "jsd2": float(np.mean([metrics.jsd2(p, Y) for p in src.P], axis=0).mean()),
            "auroc": router.auroc(h_hat[si], contested),
            "auroc_ci95": [float(np.percentile(boot[:, si], 2.5)), float(np.percentile(boot[:, si], 97.5))],
            "spearman_entropy": float(spearmanr(h_hat[si], h_true).statistic),
            "roc": _roc_points(h_hat[si], contested),
            "coverage": {}, "set_size": {}, "qhat_median": {},
            "budget": [], "fixed": {},
        }
        for ti, vkey in enumerate(keys):
            entry["coverage"][vkey] = [
                {"alpha": a, "mean": float(cov[ti, ai].mean()),
                 "split_p05": float(np.percentile(sim["split_cov"][si, ti, ai], 5)),
                 "split_p95": float(np.percentile(sim["split_cov"][si, ti, ai], 95)),
                 "split_below_target": float((sim["split_cov"][si, ti, ai] < 1 - a).mean())}
                for ai, a in enumerate(alphas)]
            entry["set_size"][vkey] = [[float(x) for x in size_share[ti, ai].mean(axis=0)]
                                         for ai in range(len(alphas))]
            entry["qhat_median"][vkey] = [float(np.median(sim["qhat"][si, ti, ai])) for ai in range(len(alphas))]
        for ai, a in enumerate(alphas):
            auto_total = sim["auto_n"][si, ai].sum()
            entry["budget"].append({
                "alpha": a, "cost": float(cost[ai, 0].mean()),
                "error": {p: float(err[ai, pi].mean()) for pi, p in enumerate(POLICIES)},
                "auto_share": float(auto[ai].mean()),
                "auto_error": float(sim["auto_err"][si, ai].sum() / auto_total) if auto_total else None,
                "auto_share_by_tercile": [float(auto[ai, terc == t].mean()) for t in range(3)],
                "to_humans_contested": float(1.0 - auto[ai, contested].mean()),
                "split_cost_p05_p95": [float(np.percentile(sim["split_cost"][si, ai], 5)),
                                       float(np.percentile(sim["split_cost"][si, ai], 95))]})
        for fi, k in enumerate(cfg["fixed_policies"]):
            entry["fixed"][str(k)] = float((sim["err_fixed"][si, fi] / n).mean())
        # display set for the explorer: repeat 0, the median threshold of the item's fold at the main alpha
        P0 = src.P[0]
        fold0 = data.make_folds(uids, prem.tolist(), int(paths.base_config()["crossfit"]["n_splits"]),
                                int(paths.base_config()["crossfit"]["fold_seeds"][0]))
        q_fold = np.median(sim["qhat"][si, t_route, a_main, 0], axis=1)              # (folds,)
        C0 = np.zeros((len(uids), 3), dtype=bool)
        for f, q in enumerate(q_fold):
            rows = fold0 == f
            C0[rows] = router.label_sets(P0[rows], float(q), route_score)
        entry["display_qhat_repeat0"] = [float(q) for q in q_fold]
        costs = {int(k): int(v) for k, v in cfg["costs"].items()}
        item_frames.append(pd.DataFrame({
            "uid": uids, "source": src.name, "h_hat": h_hat[si],
            "p_e0": P0[:, 0], "p_n0": P0[:, 1], "p_c0": P0[:, 2],
            "set_e0": C0[:, 0], "set_n0": C0[:, 1], "set_c0": C0[:, 2],
            "route_k0": router.annotators_for(C0.sum(axis=1), costs),
            "auto_share": auto[a_main], "mean_cost": cost[a_main, 0], "err_router": err[a_main, 0],
            "cov_plurality": cov[variants.index((route_score, "plurality")), a_main]
            if (route_score, "plurality") in variants else np.nan,
            "cov_annotator": cov[variants.index((route_score, "annotator")), a_main]
            if (route_score, "annotator") in variants else np.nan,
            "share_size1": size_share[t_route, a_main, :, 0], "share_size2": size_share[t_route, a_main, :, 1],
            "share_size3": size_share[t_route, a_main, :, 2],
            "member_e": sim["member"][si, t_route, a_main, :, 0] / n,
            "member_n": sim["member"][si, t_route, a_main, :, 1] / n,
            "member_c": sim["member"][si, t_route, a_main, :, 2] / n,
            "h_true": h_true, "contested": contested, "tercile": terc}))
        out["sources"].append(entry)

    # paired comparisons at the main alpha
    main = sources[m_main]
    k = {p: i for i, p in enumerate(POLICIES)}
    err_main = sim["err"][m_main, a_main] / n
    out["paired_budget"] = {p: _paired(err_main[k[p]] - err_main[k["router"]], prem, scfg)
                            for p in ("shuffled", "uniform", "entropy_ranked")}
    out["paired_budget"]["oracle"] = _paired(err_main[k["router"]] - err_main[k["oracle"]], prem, scfg)
    auto_main = sim["auto_n"][m_main, a_main] / n
    out["paired_auto"] = {}
    out["paired_auroc"] = {}
    for si, src in enumerate(sources):
        if si == m_main:
            continue
        out["paired_auto"][src.name] = _paired(auto_main - sim["auto_n"][si, a_main] / n, prem, scfg)
        diff = boot[:, m_main] - boot[:, si]
        out["paired_auroc"][src.name] = {
            "delta": out["sources"][m_main]["auroc"] - out["sources"][si]["auroc"],
            "ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]}
    out["main_source"] = main.name
    items = pd.concat(item_frames, ignore_index=True)
    return out, items


# ------------------------------------------------------------------------------------- document
def _pct(x: float | None, digits: int = 1) -> str:
    return "-" if x is None else f"{100 * x:.{digits}f}"


def _ci_pct(ci: list[float]) -> str:
    return f"[{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}]"


def _fmt_p(p: float) -> str:
    return f"{p:.1e}" if p < 1e-3 else f"{p:.4f}"


def worked_item(summary: dict[str, Any], items: pd.DataFrame, labels: pd.DataFrame, uid: str) -> list[str]:
    """Rows for the brief's worked item (or any uid): prediction, H(p), display set and route per source."""
    texts = data.load_items("mnli").set_index("uid")
    y = labels.set_index("uid").loc[uid, data.LABEL_COLS].to_numpy(dtype=float)
    out = [f"Item `{uid}`. Premise: \"{texts.loc[uid, 'premise']}\" Hypothesis: \"{texts.loc[uid, 'hypothesis']}\"",
           "", f"100 annotators: E {100 * y[0]:.0f} / N {100 * y[1]:.0f} / C {100 * y[2]:.0f}; "
           f"human entropy H(y) = {metrics.entropy2(y[None])[0]:.3f} bits.", "",
           "| Reading | p (E, N, C), repeat 1 | H(p) bits, mean of 3 repeats | q (fold median) | C(x) | route |",
           "|---|---|---|---|---|---|"]
    for entry in summary["sources"]:
        row = items[(items["source"] == entry["name"]) & (items["uid"] == uid)].iloc[0]
        cset = "{" + ", ".join(lab for lab, col in zip(LABELS, ("set_e0", "set_n0", "set_c0")) if row[col]) + "}"
        k = int(row["route_k0"])
        route = "auto-label" if k == 0 else f"{k} annotators"
        folds = data.make_folds(labels["uid"].tolist(), labels["premise_id"].astype(str).tolist(),
                                int(paths.base_config()["crossfit"]["n_splits"]),
                                int(paths.base_config()["crossfit"]["fold_seeds"][0]))
        f = int(folds[labels["uid"].tolist().index(uid)])
        out.append(f"| {entry['label']} | ({row['p_e0']:.3f}, {row['p_n0']:.3f}, {row['p_c0']:.3f}) | "
                   f"{row['h_hat']:.3f} | {entry['display_qhat_repeat0'][f]:.3f} | {cset} | {route} |")
    return out


def write_document(summary: dict[str, Any], items: pd.DataFrame, labels: pd.DataFrame, run_id: str,
                   out_path: Path, fig_dir: Path, worked_uid: str | None) -> None:
    cfg = summary["config"]
    alphas, keys = summary["alphas"], summary["variants"]
    route_score, route_target = summary["routing_variant"].split("/")
    a_main = alphas.index(float(cfg["main_alpha"]))
    S = {e["name"]: e for e in summary["sources"]}
    main = S[summary["main_source"]]
    costs = cfg["costs"]
    L: list[str] = [
        "# Disagreement router (exploratory, development pool)", "", CAVEAT, "",
        f"Generated by `python -m ladder.experiments.route` (run `{run_id}`) from the cross-fitted prediction "
        "files of the runs named below. Nothing is retrained: the router reads the predicted split p of each "
        "item and decides how many people should label it.", "",
        "## Method", "",
        "For an item x with predicted split p over (E, N, C):", "",
        "- predicted disagreement H(p) = -sum_c p_c log2 p_c (brief eq. 9);",
        "- APS score of label c: s(x, c) = sum of p_c' over the labels c' with p_c' >= p_c (brief eq. 10; "
        "Romano, Sesia and Candes, NeurIPS 2020, without randomisation);",
        "- threshold q = the ceil((n+1)(1-alpha))-th smallest score of the calibration labels;",
        "- label set C(x) = {c : s(x, c) <= q}, always including the top label (a superset, so coverage can only rise);",
        f"- route: |C| = 1 -> auto-label with the top label; |C| = 2 -> {costs[2]} annotators; "
        f"|C| = 3 -> {costs[3]} annotators (stand-in for an expert panel).", "",
        "Guarantee: if calibration and new items are exchangeable, Pr[A in C(X)] >= 1 - alpha for the label A "
        "used in calibration. Two choices of A:", "",
        "- **annotator**: one of the item's 100 annotators, drawn at random (eq. 10 as written in the brief);",
        "- **plurality**: the label most of the 100 annotators chose (ties broken at random). "
        "Routing uses the label most people chose, because an auto-label has to match what most people say.", "",
        "Score: Romano et al. define s(x, c) = (mass of labels ranked above c) + U p_c with U uniform on [0, 1]. "
        "We use its two deterministic ends: **exclusive** (U = 0), s(x, c) = sum of p_c' over p_c' > p_c; and "
        "**inclusive** (U = 1), s(x, c) = sum of p_c' over p_c' >= p_c, which is eq. 10 as written in the brief. "
        "With three labels the inclusive score of the second label is 1 - p3, so it adds a second label only when "
        "the least likely label is heavy; the exclusive score of the second label is p1, so it adds one when the "
        "top label is weak. Both are valid conformal scores; the router uses "
        f"**{route_score}** with the **{route_target}** target and the other combinations are reported for comparison.", "",
        "Calibration inside cross-fitting: each outer fold was predicted by one reader trained on the other four "
        "folds, so within a fold the reader is fixed. The fold's premises are split at random into a calibration "
        f"half and an evaluation half, {cfg['splits_per_fold']} times per fold, 3 repeats x 5 folds = "
        f"{summary['splits_total']} splits. Each item is an evaluation item in "
        f"{summary['eval_per_item'][0]:.0f} to {summary['eval_per_item'][2]:.0f} splits "
        f"(mean {summary['eval_per_item'][1]:.1f}); per-item values are averaged over them. All readers share "
        "the splits and the simulated annotators, so differences between readers are paired.", "",
        "Simulated annotation: an item sent to k annotators gets k of its 100 real votes, drawn without "
        "replacement; its label is their plurality (ties and k = 0 decided by the reader). A label is correct "
        "if it is one of the 100-vote plurality labels.", "",
        "Readings (newest clean registry row of each):", "",
        "| Reading | run_id | JSD (bits) |", "|---|---|---|"]
    L += [f"| {e['label']} | `{e['run_id']}` | {e['jsd2']:.4f} |" for e in summary["sources"]]

    # 1. coverage
    L += ["", "## 1. Coverage of the label sets", "",
          f"Coverage = mean over items of Pr[A in C(x)]; for the annotator target this is the share of the item's "
          f"annotators whose label is in the set. Split p05-p95: spread of the mean coverage over the "
          f"{summary['splits_total']} calibration splits. Set sizes: share of item-evaluations whose set holds 1, 2 or 3 labels.", ""]
    for vi, vkey in enumerate(keys):
        score, target = vkey.split("/")
        L += [f"### 1{'abcdefgh'[vi]}. Score {score}, target {target}, {main['label']}", "",
              "| alpha | 1 - alpha | coverage | split p05-p95 | splits below 1 - alpha | median q | set size 1 | size 2 | size 3 |",
              "|---|---|---|---|---|---|---|---|---|"]
        for ai, c in enumerate(main["coverage"][vkey]):
            sz = main["set_size"][vkey][ai]
            L.append(f"| {c['alpha']:.2f} | {1 - c['alpha']:.2f} | {c['mean']:.3f} | {c['split_p05']:.3f}-"
                     f"{c['split_p95']:.3f} | {_pct(c['split_below_target'])}% | {main['qhat_median'][vkey][ai]:.3f} | "
                     f"{_pct(sz[0])}% | {_pct(sz[1])}% | {_pct(sz[2])}% |")
        L.append("")
    L += [f"### 1{'abcdefgh'[len(keys)]}. Every reading at alpha = {alphas[a_main]:.2f}", "",
          "Coverage, and in brackets the share of single-label sets, for each score / target.", "",
          "| Reading | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for e in summary["sources"]:
        cells = []
        for t in keys:
            cells.append(f"{e['coverage'][t][a_main]['mean']:.3f} ({_pct(e['set_size'][t][a_main][0])}%)")
        L.append(f"| {e['label']} | " + " | ".join(cells) + " |")

    # 2. detection
    L += ["", "## 2. Detecting contested items", "",
          f"Contested = top third of the {summary['n_items']} items by human vote entropy "
          f"({summary['n_contested']} items, H(y) >= {summary['contested_entropy_min']:.3f} bits; the X8 high "
          "tercile). Score = H(p), averaged over the 3 repeats. AUROC interval: premise-cluster bootstrap, "
          f"{paths.base_config()['stats']['n_boot']} resamples, shared by all readings so the differences are paired.", "",
          "| Reading | AUROC | 95% CI | Spearman rho of H(p) with H(y) | AUROC difference to " + main["label"] + " | 95% CI |",
          "|---|---|---|---|---|---|"]
    for e in summary["sources"]:
        d = summary["paired_auroc"].get(e["name"])
        dcell = "-" if d is None else f"{d['delta']:+.3f} | [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"
        if d is None:
            dcell += " | -"
        L.append(f"| {e['label']} | {e['auroc']:.3f} | [{e['auroc_ci95'][0]:.3f}, {e['auroc_ci95'][1]:.3f}] | "
                 f"{e['spearman_entropy']:.3f} | {dcell} |")
    L += ["", "Difference = AUROC of the main reading minus AUROC of the row; positive favours the main reading.",
          "", "![ROC curves](figures/router_roc.svg)"]

    # 3. routing at the main alpha
    L += ["", f"## 3. Routing at alpha = {alphas[a_main]:.2f} ({summary['routing_variant']})", "",
          "Shares are of item-evaluations. Auto-label error: share of auto-labelled items whose label is not a "
          "100-vote plurality label. Overall error: the same over all items after the routed annotators label them.", "",
          "| Reading | auto-labelled | auto-labelled, low / mid / high human entropy | contested sent to people | "
          "annotators per item | auto-label error | overall error |", "|---|---|---|---|---|---|---|"]
    for e in summary["sources"]:
        b = e["budget"][a_main]
        t3 = " / ".join(f"{_pct(x)}%" for x in b["auto_share_by_tercile"])
        L.append(f"| {e['label']} | {_pct(b['auto_share'])}% | {t3} | {_pct(b['to_humans_contested'])}% | "
                 f"{b['cost']:.2f} | {_pct(b['auto_error'])}% | {_pct(b['error']['router'])}% |")
    L += ["", f"Paired difference in the auto-labelled share, {main['label']} minus each reading, at the same alpha "
          "(premise-cluster bootstrap CI, sign-flip p). Positive: the main reading can auto-label more items "
          "under the same coverage target.", "",
          "| Comparison | Delta (percentage points) | 95% CI | p |", "|---|---|---|---|"]
    for name, d in summary["paired_auto"].items():
        L.append(f"| {main['label']} vs {S[name]['label']} | {100 * d['delta']:+.1f} | {_ci_pct(d['ci95'])} | "
                 f"{_fmt_p(d['p'])} |")

    # 4. budget
    L += ["", f"## 4. Annotation budget ({main['label']})", "",
          "Each alpha gives the router a budget (annotators per item). The other policies spend exactly the same "
          "number of annotators in every split but place them differently. Error = share of items whose final "
          "label is not a 100-vote plurality label.", "",
          "| alpha | annotators per item | " + " | ".join(POLICY_TEXT[p] for p in POLICIES) + " |",
          "|---|---|" + "---|" * len(POLICIES)]
    for b in main["budget"]:
        L.append(f"| {b['alpha']:.2f} | {b['cost']:.2f} | " +
                 " | ".join(f"{_pct(b['error'][p])}%" for p in POLICIES) + " |")
    L += ["", "Fixed policies (every item gets the same number of annotators; 0 = the reader labels everything):", "",
          "| annotators per item | " + " | ".join(e["label"] for e in summary["sources"]) + " |",
          "|---|" + "---|" * len(summary["sources"])]
    for k in cfg["fixed_policies"]:
        L.append(f"| {k} | " + " | ".join(f"{_pct(e['fixed'][str(k)])}%" for e in summary["sources"]) + " |")
    L += ["", f"Paired per-item error differences at alpha = {alphas[a_main]:.2f} (positive: the router has fewer "
          "errors; the oracle row is router minus oracle):", "",
          "| Comparison | Delta (percentage points) | 95% CI | p |", "|---|---|---|---|"]
    for p, d in summary["paired_budget"].items():
        label = f"router vs {POLICY_TEXT[p]}" if p != "oracle" else "gap to the human-entropy oracle"
        L.append(f"| {label} | {100 * d['delta']:+.2f} | {_ci_pct(d['ci95'])} | {_fmt_p(d['p'])} |")
    L += ["", "![Budget](figures/router_budget.svg)", "", "![Coverage](figures/router_coverage.svg)"]

    if worked_uid:
        L += ["", "## 5. Worked item (the one in the review-2 brief)", ""]
        L += worked_item(summary, items, labels, worked_uid)
        L += ["", "q is the median calibrated threshold of the item's fold in repeat 1 at the main alpha; "
              "the set and route are what a deployed router with that threshold would do."]
    L += ["", "## Limits", "",
          "- Exploratory: the 1,275 development items were used during development; no test item is touched.",
          "- The guarantee is marginal (on average over items), not per item, and holds per split for exchangeable "
          "premises; Section 1 checks it empirically.",
          "- Simulated annotators are real votes drawn from each item's 100, so the simulation cannot show "
          "annotators better or worse than the ChaosNLI crowd.",
          "- The |C| = 3 tier is a stand-in (10 annotators); its cost is an assumption, not a measured price.",
          "- Correct means agreeing with the 100-vote plurality; on items people split on, that label is itself "
          "only the most common answer."]
    out_path.write_text("\n".join(L) + "\n", "utf-8")


def write_figures(summary: dict[str, Any], fig_dir: Path) -> list[Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    S = {e["name"]: e for e in summary["sources"]}
    colours = {"R4_A": "blue", "R2_A": "vermillion", "R1_A": "green", "enc_finetune": "purple",
               "temp_A": "orange", "meanconf_A": "sky", "const": "grey"}
    written = []
    # coverage
    series = [{"x": [0.5, 1.0], "y": [0.5, 1.0], "label": "coverage = 1 - alpha", "color": "black", "dash": "4 3",
               "marker": None}]
    for name, target, dash in (("R4_A", "exclusive/plurality", None), ("R4_A", "exclusive/annotator", "6 3"),
                               ("R4_A", "inclusive/plurality", "2 2"),
                               ("enc_finetune", "exclusive/plurality", None),
                               ("const", "exclusive/plurality", None)):
        if name not in S or target not in S[name]["coverage"]:
            continue
        cov = S[name]["coverage"][target]
        series.append({"x": [1 - c["alpha"] for c in cov], "y": [c["mean"] for c in cov],
                       "label": f"{S[name]['label']}, {target}", "color": colours[name], "dash": dash})
    p = fig_dir / "router_coverage.svg"
    p.write_text(svgplot.chart(series, xlabel="target coverage 1 - alpha", ylabel="measured coverage",
                               xlim=(0.55, 1.0), ylim=(0.55, 1.0), xticks=[0.6, 0.7, 0.8, 0.9, 1.0],
                               yticks=[0.6, 0.7, 0.8, 0.9, 1.0], legend="lower right",
                               title="Conformal label sets: measured vs target coverage"), "utf-8")
    written.append(p)
    # budget
    main = S[summary["main_source"]]
    series = []
    for name in ("R4_A", "R2_A", "enc_finetune"):
        if name in S:
            b = S[name]["budget"]
            series.append({"x": [x["cost"] for x in b], "y": [100 * x["error"]["router"] for x in b],
                           "label": f"router, {S[name]['label']}", "color": colours[name],
                           "labels": [f"{x['alpha']:.2f}" if name == "R4_A" else "" for x in b]})
    b = main["budget"]
    series.append({"x": [x["cost"] for x in b], "y": [100 * x["error"]["shuffled"] for x in b],
                   "label": "same budget, random items", "color": "blue", "dash": "5 3", "marker": "open"})
    series.append({"x": [x["cost"] for x in b], "y": [100 * x["error"]["oracle"] for x in b],
                   "label": "same budget, human-entropy oracle", "color": "grey", "dash": "2 3", "marker": None})
    fixed = main["fixed"]
    series.append({"x": [float(k) for k in fixed], "y": [100 * v for v in fixed.values()],
                   "label": "every item k annotators", "color": "black", "line": False, "marker": "square",
                   "labels": [f"k={k}" for k in fixed]})
    xmax = max(max(float(k) for k in fixed), max(x["cost"] for x in b)) + 0.4
    ys = [v for s in series for v in s["y"]]
    ymin, ymax = 5.0 * np.floor((min(ys) - 1) / 5.0), 5.0 * np.ceil((max(ys) + 1) / 5.0)
    p = fig_dir / "router_budget.svg"
    p.write_text(svgplot.chart(series, xlabel="annotators per item (mean)", ylabel="label error, % of items",
                               xlim=(0.0, xmax), ylim=(ymin, ymax), xticks=list(range(0, int(xmax) + 1)),
                               yticks=[float(t) for t in range(int(ymin), int(ymax) + 1, 5)], legend="upper right",
                               title="Annotation budget: router vs the same budget placed otherwise"), "utf-8")
    written.append(p)
    # ROC
    series = [{"x": [0, 1], "y": [0, 1], "label": "", "color": "#bbbbbb", "dash": "3 3", "marker": None}]
    for name in ("R4_A", "R2_A", "R1_A", "enc_finetune", "meanconf_A"):
        if name in S:
            pts = S[name]["roc"]
            series.append({"x": [a for a, _ in pts], "y": [b for _, b in pts], "marker": None,
                           "label": f"{S[name]['label']} (AUROC {S[name]['auroc']:.3f})", "color": colours[name]})
    p = fig_dir / "router_roc.svg"
    p.write_text(svgplot.chart(series, xlabel="false-positive rate", ylabel="true-positive rate",
                               xlim=(0, 1), ylim=(0, 1), xticks=[0, 0.2, 0.4, 0.6, 0.8, 1],
                               yticks=[0, 0.2, 0.4, 0.6, 0.8, 1], legend="lower right",
                               title="Finding contested items with H(p)"), "utf-8")
    written.append(p)
    return written


def find_uid(labels: pd.DataFrame, hypothesis: str, premise_part: str) -> str | None:
    items = data.load_items("mnli").set_index("uid").loc[labels["uid"]]
    hit = items[(items["hypothesis"] == hypothesis) & items["premise"].str.contains(premise_part, regex=False)]
    return None if hit.empty else str(hit.index[0])


# ------------------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config", type=Path, nargs="?", default=paths.repo_root() / "configs" / "experiments" / "RT.yaml")
    ap.add_argument("--out", type=Path, default=paths.docs_dir() / "results_router.md")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text("utf-8"))
    labels = data.load_dev_labels()
    uids = labels["uid"].tolist()
    prem = labels["premise_id"].astype(str).tolist()
    Y = labels[data.LABEL_COLS].to_numpy()
    sources = load_sources(cfg, uids, prem)
    sha, dirty = registry.git_state()
    config = {**cfg, "source_runs": {s.name: s.run_id for s in sources}}
    run_id = registry.make_run_id(cfg["experiment_id"], config, sha)
    out_dir = paths.artifacts() / "router" / run_id
    if registry.find(run_id) is not None and (out_dir / "summary.json").is_file():
        print(f"{run_id} already in the registry: rebuilding the document from its summary")
        summary = json.loads((out_dir / "summary.json").read_text("utf-8"))
        items = pd.read_parquet(out_dir / "items.parquet")
    else:
        print(f"RT: {len(sources)} readings, git {sha[:8]} dirty={dirty}", flush=True)
        t0 = time.time()
        sim = simulate(cfg, sources, Y, uids, prem)
        summary, items = summarise(cfg, sources, sim, labels)
        summary["run_id"] = run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), "utf-8")
        items.to_parquet(out_dir / "items.parquet", index=False)
        a_main = summary["alphas"].index(float(cfg["main_alpha"]))
        compact = {s["name"]: {"auroc": s["auroc"], "auroc_ci95": s["auroc_ci95"],
                               "spearman_entropy": s["spearman_entropy"],
                               "coverage_main": {t: s["coverage"][t][a_main]["mean"] for t in summary["variants"]},
                               "auto_share_main": s["budget"][a_main]["auto_share"],
                               "error_main": s["budget"][a_main]["error"]["router"],
                               "cost_main": s["budget"][a_main]["cost"]} for s in summary["sources"]}
        registry.log_run({"run_id": run_id, "experiment_id": cfg["experiment_id"], "name": "router",
                          "config": config, "config_hash": registry.config_hash(config), "git_sha": sha,
                          "dirty": dirty, "input_hashes": {s.run_id: s.pred_sha256 for s in sources},
                          "n_items": len(uids), "metrics": compact,
                          "pred_path": str((out_dir / "items.parquet").relative_to(paths.artifacts())),
                          "seconds": round(time.time() - t0, 1)})
        print(f"logged {run_id} ({time.time() - t0:.0f}s)")
    worked = find_uid(labels, "It doesn't hold many people.", "forty thousand people")
    fig_dir = args.out.parent / "figures"
    write_figures(summary, fig_dir)
    write_document(summary, items, labels, run_id, args.out, fig_dir, worked)
    print(f"wrote {args.out} and {fig_dir}/router_*.svg")


if __name__ == "__main__":
    main()
