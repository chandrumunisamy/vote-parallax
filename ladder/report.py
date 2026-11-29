"""Numbers, tables and plot data for the review-2 report, built only from the registry and result files.

Usage:
    python -m ladder.report [--out docs/review2/report/generated]

Writes into the output folder:
    numbers.tex     every number the report text cites, as \\N{key}; a missing key stops the LaTeX build
    tab_*.tex       tables (booktabs), each row carrying its run_id
    *.dat           whitespace-separated data for the pgfplots figures

Paired comparisons are recomputed with ``ladder.experiments.compare`` (same statistics as
docs/results_dev.md); router numbers come from the newest clean RT registry row and its summary.json.
Runs logged from a dirty tree are never used.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ladder import data, metrics, paths, registry, stats
from ladder.experiments import compare as cmp

# report key -> (experiment, run name, row label)
READINGS = {
    "const": ("X6", "const", "Constant prior (training mean)"),
    "voteA": ("X6", "vote_A", "Share of the 5 LLMs' answers"),
    "meanconfA": ("X6", "meanconf_A", "Average of the 5 LLMs' confidences"),
    "tempA": ("X6", "temp_A", "Same, one fitted temperature"),
    "meanconfC": ("X6", "meanconf_C", "Average confidence, prompt C"),
    "tempC": ("X6", "temp_C", "Same, prompt C, one temperature"),
    "enc0": ("E5", "enc_zeroshot", "RoBERTa-large-MNLI, as is"),
    "encmc": ("E5", "enc_mcdropout", "RoBERTa-large-MNLI, MC dropout (30)"),
    "enct": ("E5", "enc_temp", "RoBERTa-large-MNLI, temperature"),
    "encft": ("E5", "enc_finetune", "RoBERTa-large-MNLI, soft-label fine-tuned"),
    "L1": ("E1", "R1_A", "L1 answers, linear reader"),
    "L2": ("E1", "R2_A", "L2 confidences, linear reader"),
    "L2C": ("E2", "R2_C", "L2 confidences, prompt C"),
    "L2AC": ("E2", "R2_AC", "L2 confidences, prompts A+C"),
    "L3": ("E1", "R4_A", "L3 last-layer state, linear reader"),
    "L3C": ("E2", "R4_C", "L3 last-layer state, prompt C"),
    "L3AC": ("E2", "R4_AC", "L3 last-layer state, prompts A+C"),
    "L3mid": ("E1", "R5_A", "L3 middle-layer state"),
    "L2L3": ("E1", "R2R4_A", "L2 + L3 together"),
    "mlpL1": ("E9", "R1_A_mlp", "L1, one-layer MLP reader"),
    "mlpL2": ("E9", "R2_A_mlp", "L2, one-layer MLP reader"),
    "mlpL3": ("E9", "R4_A_mlp", "L3, one-layer MLP reader"),
    "shufL2": ("X5", "R2_A_shuffled", "L2 reader, shuffled targets"),
    "shufL3": ("X5", "R4_A_shuffled", "L3 reader, shuffled targets"),
    "padL2": ("X1", "R2_A_padR4", "L2 + 320 row-shuffled L3 features"),
    "lasttok": ("X7", "R4_A_last_tok", "L3 read at the last prompt token"),
    "itemmean": ("X7", "R4_A_item_mean", "L3 averaged over the sentence tokens"),
}
# report key -> (first reading, second reading); Holm families as in compare.py
FAMILIES = {
    "ladder": {"L1L2": ("L1", "L2"), "L2L3": ("L2", "L3"), "L3mid": ("L3", "L3mid"), "L2ACL3": ("L2AC", "L3"),
               "L2L2AC": ("L2", "L2AC"), "L2L2L3": ("L2", "L2L3"), "L3L3AC": ("L3", "L3AC")},
    "encoder": {"enc0ft": ("enc0", "encft"), "enctft": ("enct", "encft"), "ftL2": ("encft", "L2"),
                "ftL3": ("encft", "L3")},
}
SINGLE = {"tempL2": ("tempA", "L2"), "shufL2": ("const", "shufL2"), "shufL3": ("const", "shufL3"),
          "padL2": ("L2", "padL2"), "lasttok": ("L3", "lasttok"), "itemmean": ("L3", "itemmean"),
          "mlpL1L2": ("mlpL1", "mlpL2"), "mlpL2L3": ("mlpL2", "mlpL3")}
TERCILES = {"L2L3": ("L2", "L3"), "ftL3": ("encft", "L3"), "L2ACL3": ("L2AC", "L3")}
ROUTER_KEYS = {"R4_A": "L3", "R2_A": "L2", "R1_A": "L1", "enc_finetune": "encft", "temp_A": "tempA",
               "meanconf_A": "meanconfA", "const": "const"}
VARIANT_KEYS = {"exclusive/plurality": "exPl", "exclusive/annotator": "exAn", "inclusive/plurality": "inPl",
                "inclusive/annotator": "inAn"}
POLICY_KEYS = {"router": "router", "shuffled": "shuffled", "entropy_ranked": "ranked", "oracle": "oracle",
               "uniform": "uniform"}


# ------------------------------------------------------------------------------------- formatting
MINUS = r"\ensuremath{-}"          # a minus sign that works in text and inside $...$


def f4(x: float) -> str:
    return f"{x:.4f}"


def sf4(x: float) -> str:
    return f"{x:+.4f}".replace("-", MINUS)


def ci4(ci: list[float]) -> str:
    return f"[{sf4(ci[0])}, {sf4(ci[1])}]"


def ptex(p: float) -> str:
    if p < 1e-3:
        mant, exp = f"{p:.1e}".split("e")
        return f"\\ensuremath{{{mant}\\times10^{{{int(exp)}}}}}"
    return f"{p:.3f}"


def pc(x: float | None, d: int = 1) -> str:
    return "--" if x is None else f"{100 * x:.{d}f}\\%"


def a_key(alpha: float) -> str:
    return f"{int(round(100 * alpha)):02d}"


class Numbers:
    """Collects key -> LaTeX text and writes numbers.tex."""

    def __init__(self) -> None:
        self.values: dict[str, str] = {}

    def __setitem__(self, key: str, value: str) -> None:
        if not all(c.isalnum() or c in ".-" for c in key):
            raise ValueError(f"bad key {key!r}")
        self.values[key] = value

    def write(self, path: Path) -> None:
        lines = ["% Generated by python -m ladder.report. Do not edit by hand.",
                 "\\newcommand{\\N}[1]{\\ifcsname cpn@#1\\endcsname\\csname cpn@#1\\endcsname"
                 "\\else\\errmessage{ladder.report: number #1 is missing}\\fi}"]
        lines += [f"\\expandafter\\def\\csname cpn@{k}\\endcsname{{{v}}}" for k, v in sorted(self.values.items())]
        path.write_text("\n".join(lines) + "\n", "utf-8")


# ------------------------------------------------------------------------------------- builders
def readings_section(rows: list[dict[str, Any]], N: Numbers, out: Path) -> dict[str, dict[str, Any]]:
    found = {}
    for key, (exp, name, _) in READINGS.items():
        r = cmp.latest(rows, exp, name)
        if r is None:
            raise ValueError(f"no clean registry row for {exp} {name}")
        found[key] = r
        m = r["metrics"]
        N[f"jsd.{key}"] = f4(m["jsd2"])
        N[f"votes.{key}"] = f"{m['votes_misplaced']:.1f}"
        N[f"acc.{key}"] = f"{m['majority_acc']:.3f}"
        N[f"rho.{key}"] = f"{m['entropy_corr']:.2f}"
        N[f"run.{key}"] = f"\\texttt{{{r['run_id']}}}"
    shown = ["const", "voteA", "meanconfA", "tempA", "enc0", "encmc", "enct", "encft", "L1", "L2", "L2AC",
             "L3", "L3AC"]
    lines = ["\\begin{tabular}{@{}llrrrl@{}}", "\\toprule",
             "Group & Reading & JSD (bits) & votes misplaced & $\\rho_H$ & run\\_id \\\\", "\\midrule"]
    group = {"const": "untrained", "voteA": "untrained", "meanconfA": "untrained", "tempA": "1 parameter",
             "enc0": "RoBERTa", "encmc": "RoBERTa", "enct": "RoBERTa", "encft": "RoBERTa"}
    prev = None
    for key in shown:
        g = group.get(key, "5 LLMs + reader")
        if prev is not None and g != prev and not (prev == "untrained" and g == "1 parameter"):
            lines.append("\\addlinespace")
        prev = g
        m = found[key]["metrics"]
        lines.append(f"{g} & {READINGS[key][2]} & {f4(m['jsd2'])} & {m['votes_misplaced']:.1f} & "
                     f"{m['entropy_corr']:.2f} & \\scriptsize\\texttt{{{found[key]['run_id']}}} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_readings.tex").write_text("\n".join(lines) + "\n", "utf-8")
    # ladder bar chart data (sorted, worst at the top)
    bars = ["const", "voteA", "meanconfA", "enc0", "enct", "tempA", "L1", "encft", "L2", "L2AC", "L3", "L3AC"]
    with open(out / "ladder_bars.dat", "w", encoding="utf-8") as fh:
        fh.write("idx jsd kind\n")
        kinds = {"const": 0, "voteA": 0, "meanconfA": 0, "tempA": 0, "enc0": 1, "enct": 1, "encft": 1}
        order = sorted(bars, key=lambda k: -found[k]["metrics"]["jsd2"])
        for i, k in enumerate(order):
            fh.write(f"{i} {found[k]['metrics']['jsd2']:.5f} {kinds.get(k, 2)}\n")
    (out / "ladder_labels.tex").write_text(
        "\\def\\ladderlabels{" + ",".join("{" + READINGS[k][2] + "}" for k in order) + "}\n", "utf-8")
    return found


def comparisons_section(found: dict[str, dict[str, Any]], labels: pd.DataFrame, N: Numbers, out: Path) -> None:
    scfg = paths.base_config()["stats"]
    table_rows = []
    for fam, comps in FAMILIES.items():
        res = {k: cmp.compare(found[a], found[b], labels, scfg) for k, (a, b) in comps.items()}
        holm = stats.holm({k: v["p"] for k, v in res.items()})
        for k, v in res.items():
            N[f"d.{k}"], N[f"ci.{k}"] = sf4(v["delta"]), ci4(v["ci95"])
            N[f"p.{k}"], N[f"holm.{k}"] = ptex(v["p"]), ptex(holm[k])
            table_rows.append((fam, k, comps[k], v, holm[k]))
    for k, (a, b) in SINGLE.items():
        v = cmp.compare(found[a], found[b], labels, scfg)
        N[f"d.{k}"], N[f"ci.{k}"], N[f"p.{k}"] = sf4(v["delta"]), ci4(v["ci95"]), ptex(v["p"])
    rows = registry.read()
    kres = {}
    for m in ("Q", "G", "O", "M", "R"):
        r6 = cmp.latest(rows, "E6", f"R4_A_{m}")
        kres[m] = cmp.compare(found["L2"], r6, labels, scfg)
        N[f"jsd.L3single{m}"] = f4(r6["metrics"]["jsd2"])
    kholm = stats.holm({m: v["p"] for m, v in kres.items()})
    for m, v in kres.items():
        N[f"d.k{m}"], N[f"ci.k{m}"], N[f"p.k{m}"], N[f"holm.k{m}"] = (sf4(v["delta"]), ci4(v["ci95"]),
                                                                    ptex(v["p"]), ptex(kholm[m]))
    for k, (a, b) in TERCILES.items():
        for t in cmp.by_tercile(found[a], found[b], labels, scfg):
            i = t["tercile"]
            N[f"terc.{k}.{i}"], N[f"tercci.{k}.{i}"], N[f"tercp.{k}.{i}"] = (sf4(t["delta"]), ci4(t["ci95"]),
                                                                          ptex(t["p"]))
            N[f"tercH.{i}"] = f"{t['mean_entropy']:.3f}"
            N[f"tercn.{i}"] = str(t["n_items"])
    names = {"L1L2": "L1 answers $\\to$ L2 confidences", "L2L3": "L2 confidences $\\to$ L3 state",
             "L3mid": "L3 last layer $\\to$ middle layer", "L2ACL3": "L2, prompts A+C $\\to$ L3 (A)",
             "L2L2AC": "L2 (A) $\\to$ L2, prompts A+C", "L2L2L3": "L2 $\\to$ L2 + L3 together",
             "L3L3AC": "L3 (A) $\\to$ L3, prompts A+C", "enc0ft": "RoBERTa as is $\\to$ fine-tuned",
             "enctft": "RoBERTa temperature $\\to$ fine-tuned", "ftL2": "RoBERTa fine-tuned $\\to$ L2",
             "ftL3": "RoBERTa fine-tuned $\\to$ L3"}
    lines = ["\\begin{tabular}{@{}lrrrrr@{}}", "\\toprule",
             "Comparison (first $\\to$ second) & JSD first & JSD second & $\\Delta$ & 95\\% CI & Holm $p$ \\\\",
             "\\midrule"]
    prev = None
    for fam, k, _, v, hp in table_rows:
        if prev is not None and fam != prev:
            lines.append("\\addlinespace")
        prev = fam
        lines.append(f"{names[k]} & {f4(v['jsd1'])} & {f4(v['jsd2'])} & {sf4(v['delta'])} & {ci4(v['ci95'])} & "
                     f"{ptex(hp)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_steps.tex").write_text("\n".join(lines) + "\n", "utf-8")


def panel_section(rows: list[dict[str, Any]], N: Numbers, out: Path) -> None:
    for prefix, key in (("R1_A", "L1"), ("R2_A", "L2"), ("R4_A", "L3")):
        runs = [r for r in rows if r["experiment_id"] == "E6" and r["name"].startswith(prefix + "_")
                and not r.get("dirty") and r["name"].split("_")[-1].isalpha() and r["name"].split("_")[-1].isupper()]
        by: dict[int, list[float]] = {}
        best: dict[int, tuple[str, float]] = {}
        for r in runs:
            sub = r["name"].split("_")[-1]
            v = r["metrics"]["jsd2"]
            by.setdefault(len(sub), []).append(v)
            if len(sub) not in best or v < best[len(sub)][1]:
                best[len(sub)] = (sub, v)
        with open(out / f"panel_{key}.dat", "w", encoding="utf-8") as fh:
            fh.write("k mean best worst lo hi\n")
            for k in sorted(by):
                m = float(np.mean(by[k]))
                fh.write(f"{k} {m:.5f} {min(by[k]):.5f} {max(by[k]):.5f} {m - min(by[k]):.5f} {max(by[k]) - m:.5f}\n")
                N[f"panel.{key}.{k}"] = f4(m)
                N[f"panelbest.{key}.{k}"] = best[k][0]


def router_section(rows: list[dict[str, Any]], N: Numbers, out: Path) -> dict[str, Any]:
    hits = [r for r in rows if r["experiment_id"] == "RT" and not r.get("dirty")]
    if not hits:
        raise ValueError("no clean RT registry row; run python -m ladder.experiments.route")
    row = hits[-1]
    S = json.loads((paths.artifacts() / "router" / row["run_id"] / "summary.json").read_text("utf-8"))
    cfg = S["config"]
    alphas = S["alphas"]
    am = alphas.index(float(cfg["main_alpha"]))
    N["rt.run"] = f"\\texttt{{{row['run_id']}}}"
    N["rt.splits"] = str(S["splits_total"])
    N["rt.splitsperfold"] = str(cfg["splits_per_fold"])
    N["rt.evalmean"] = f"{S['eval_per_item'][1]:.0f}"
    N["rt.alpha"] = f"{cfg['main_alpha']:.2f}"
    N["rt.ncontested"] = str(S["n_contested"])
    N["rt.contestedmin"] = f"{S['contested_entropy_min']:.3f}"
    N["rt.cost2"], N["rt.cost3"] = str(cfg["costs"]["2"] if "2" in cfg["costs"] else cfg["costs"][2]), \
        str(cfg["costs"]["3"] if "3" in cfg["costs"] else cfg["costs"][3])
    src = {e["name"]: e for e in S["sources"]}
    for name, key in ROUTER_KEYS.items():
        e = src[name]
        b = e["budget"][am]
        N[f"rt.auroc.{key}"] = f"{e['auroc']:.3f}"
        N[f"rt.aurocci.{key}"] = f"[{e['auroc_ci95'][0]:.3f}, {e['auroc_ci95'][1]:.3f}]"
        N[f"rt.rho.{key}"] = f"{e['spearman_entropy']:.3f}"
        N[f"rt.auto.{key}"] = pc(b["auto_share"])
        N[f"rt.autoerr.{key}"] = pc(b["auto_error"])
        N[f"rt.err.{key}"] = pc(b["error"]["router"])
        N[f"rt.cost.{key}"] = f"{b['cost']:.2f}"
        N[f"rt.tohum.{key}"] = pc(b["to_humans_contested"])
        for t in range(3):
            N[f"rt.autoterc.{key}.{t}"] = pc(b["auto_share_by_tercile"][t])
        for k, v in e["fixed"].items():
            N[f"rt.fixed.{key}.{k}"] = pc(v)
        for vk, short in VARIANT_KEYS.items():
            for ai, a in enumerate(alphas):
                N[f"rt.cov.{key}.{short}.{a_key(a)}"] = f"{e['coverage'][vk][ai]['mean']:.3f}"
                N[f"rt.single.{key}.{short}.{a_key(a)}"] = pc(e["set_size"][vk][ai][0])
    L3 = src[S["main_source"]]
    for ai, a in enumerate(alphas):
        b = L3["budget"][ai]
        N[f"rt.L3cost.{a_key(a)}"] = f"{b['cost']:.2f}"
        for p, short in POLICY_KEYS.items():
            N[f"rt.L3err.{short}.{a_key(a)}"] = pc(b["error"][p])
    N["rt.qmed"] = f"{L3['qhat_median']['exclusive/plurality'][am]:.3f}"
    for p, v in S["paired_budget"].items():
        k = POLICY_KEYS[p]
        N[f"rt.pb.{k}"] = f"{100 * v['delta']:+.2f}".replace("-", MINUS)
        N[f"rt.pbci.{k}"] = f"[{100 * v['ci95'][0]:+.1f}, {100 * v['ci95'][1]:+.1f}]".replace("-", MINUS)
        N[f"rt.pbp.{k}"] = ptex(v["p"])
    for name, v in S["paired_auto"].items():
        k = ROUTER_KEYS[name]
        N[f"rt.dauto.{k}"] = f"{100 * v['delta']:+.1f}".replace("-", MINUS)
        N[f"rt.dautoci.{k}"] = f"[{100 * v['ci95'][0]:+.1f}, {100 * v['ci95'][1]:+.1f}]".replace("-", MINUS)
    for name, v in S["paired_auroc"].items():
        k = ROUTER_KEYS[name]
        N[f"rt.dauroc.{k}"] = f"{v['delta']:+.3f}".replace("-", MINUS)
        N[f"rt.daurocci.{k}"] = f"[{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]".replace("-", MINUS)
    # tables
    lines = ["\\begin{tabular}{@{}l" + "r" * len(alphas) + "@{}}", "\\toprule",
             "Score / target $A$ & " + " & ".join(f"{1 - a:.2f}" for a in alphas) + " \\\\", "\\midrule"]
    text = {"exclusive/plurality": "exclusive / plurality (routing)", "exclusive/annotator": "exclusive / annotator",
            "inclusive/plurality": "inclusive (eq.~10) / plurality", "inclusive/annotator": "inclusive (eq.~10) / annotator"}
    for vk in VARIANT_KEYS:
        lines.append(text[vk] + " & " + " & ".join(f"{c['mean']:.3f}" for c in L3["coverage"][vk]) + " \\\\")
        lines.append("\\quad single-label sets & " + " & ".join(
            f"{100 * s[0]:.0f}\\%" for s in L3["set_size"][vk]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_router_cov.tex").write_text("\n".join(lines) + "\n", "utf-8")
    lines = ["\\setlength{\\tabcolsep}{4pt}\\begin{tabular}{@{}lrrrrrr@{}}", "\\toprule",
             "Reader & AUROC [95\\% CI] & auto-labelled & auto-label err. & contested to people & "
             "annot./item & label err. \\\\", "\\midrule"]
    for name, key in ROUTER_KEYS.items():
        e = src[name]
        b = e["budget"][am]
        lines.append(f"{e['label']} & {e['auroc']:.3f} [{e['auroc_ci95'][0]:.3f}, {e['auroc_ci95'][1]:.3f}] & "
                     f"{pc(b['auto_share'])} & {pc(b['auto_error'])} & {pc(b['to_humans_contested'])} & "
                     f"{b['cost']:.2f} & {pc(b['error']['router'])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_router_readers.tex").write_text("\n".join(lines) + "\n", "utf-8")
    # plot data
    with open(out / "router_budget.dat", "w", encoding="utf-8") as fh:
        fh.write("alpha cost " + " ".join(POLICY_KEYS.values()) + " L2cost L2router ftcost ftrouter\n")
        for ai, a in enumerate(alphas):
            b = L3["budget"][ai]
            b2, bf = src["R2_A"]["budget"][ai], src["enc_finetune"]["budget"][ai]
            fh.write(f"{a:.2f} {b['cost']:.4f} " + " ".join(f"{100 * b['error'][p]:.3f}" for p in POLICY_KEYS) +
                     f" {b2['cost']:.4f} {100 * b2['error']['router']:.3f} {bf['cost']:.4f} "
                     f"{100 * bf['error']['router']:.3f}\n")
    with open(out / "router_fixed.dat", "w", encoding="utf-8") as fh:
        fh.write("k err\n")
        for k, v in L3["fixed"].items():
            fh.write(f"{k} {100 * v:.3f}\n")
    for name in ("R4_A", "R2_A", "R1_A", "enc_finetune", "meanconf_A"):
        with open(out / f"roc_{ROUTER_KEYS[name]}.dat", "w", encoding="utf-8") as fh:
            fh.write("fpr tpr\n" + "".join(f"{a} {b}\n" for a, b in src[name]["roc"]))
    with open(out / "router_cov.dat", "w", encoding="utf-8") as fh:
        fh.write("target " + " ".join(VARIANT_KEYS.values()) + " ftexPl\n")
        for ai, a in enumerate(alphas):
            fh.write(f"{1 - a:.2f} " + " ".join(f"{L3['coverage'][vk][ai]['mean']:.4f}" for vk in VARIANT_KEYS) +
                     f" {src['enc_finetune']['coverage']['exclusive/plurality'][ai]['mean']:.4f}\n")
    return S


def worked_item(found: dict[str, dict[str, Any]], S: dict[str, Any], labels: pd.DataFrame, N: Numbers,
                out: Path, uid: str = "100637e") -> None:
    uids = labels["uid"].tolist()
    i = uids.index(uid)
    y = labels[data.LABEL_COLS].to_numpy(dtype=float)[i]
    N["wi.uid"] = uid
    N["wi.y"] = " / ".join(f"{100 * v:.0f}" for v in y)
    N["wi.H"] = f"{metrics.entropy2(y[None])[0]:.3f}"
    rt = pd.read_parquet(paths.artifacts() / "router" / S["run_id"] / "items.parquet")
    rt = rt[rt["uid"] == uid].set_index("source")
    lines = ["\\begin{tabular}{@{}lrrrrrl@{}}", "\\toprule",
             "Source & E & N & C & JSD & $H(\\hat p)$ & router at $\\alpha = 0.10$ \\\\", "\\midrule",
             f"100 annotators & {100 * y[0]:.0f} & {100 * y[1]:.0f} & {100 * y[2]:.0f} & target & "
             f"{metrics.entropy2(y[None])[0]:.3f} & \\\\", "\\addlinespace"]
    route_name = {"tempA": "temp_A", "meanconfA": "meanconf_A", "L1": "R1_A", "L2": "R2_A", "L3": "R4_A",
                  "encft": "enc_finetune", "const": "const"}
    for key in ("meanconfA", "tempA", "enc0", "encft", "L1", "L2", "L3"):
        pred = pd.read_parquet(paths.artifacts() / found[key]["pred_path"])
        p = pred[(pred["repeat"] == 0) & (pred["uid"] == uid)][["p_e", "p_n", "p_c"]].to_numpy(dtype=float)[0]
        p = p / p.sum()
        j = metrics.jsd2(p[None], y[None])[0]
        route = ""
        if key in route_name and route_name[key] in rt.index:
            r = rt.loc[route_name[key]]
            cset = ",".join(c for c, col in zip("ENC", ("set_e0", "set_n0", "set_c0")) if r[col])
            route = f"$\\{{{cset}\\}}$ $\\to$ " + ("auto-label" if int(r["route_k0"]) == 0 else f"{int(r['route_k0'])} annotators")
        lines.append(f"{READINGS[key][2]} & {100 * p[0]:.1f} & {100 * p[1]:.1f} & {100 * p[2]:.1f} & {j:.4f} & "
                     f"{metrics.entropy2(p[None])[0]:.3f} & {route} \\\\")
        N[f"wi.jsd.{key}"] = f"{j:.4f}"
        N[f"wi.p.{key}"] = " / ".join(f"{100 * v:.1f}" for v in p)
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_worked.tex").write_text("\n".join(lines) + "\n", "utf-8")
    # the item on the probability triangle: E top (0.5, sqrt3/2), N bottom left (0, 0), C bottom right (1, 0)
    from ladder import features

    def xy(p: np.ndarray) -> tuple[float, float]:
        return 0.5 * p[0] + p[2], np.sqrt(3) / 2 * p[0]

    pts = [("people", y)]
    for m, short in (("qwen", "Qwen"), ("gemma", "Gemma"), ("olmo", "OLMo"), ("mistral", "Mistral"),
                     ("granite", "Granite")):
        lp = features.rung_block("R2", m, "A", [uid])[0].astype(float)
        c = np.exp(lp - lp.max())
        pts.append((short, c / c.sum()))
    for key, short in (("L2", "L2"), ("L3", "L3"), ("encft", "RoBERTa-FT")):
        pred = pd.read_parquet(paths.artifacts() / found[key]["pred_path"])
        p = pred[(pred["repeat"] == 0) & (pred["uid"] == uid)][["p_e", "p_n", "p_c"]].to_numpy(dtype=float)[0]
        pts.append((short, p / p.sum()))
    with open(out / "worked_simplex.dat", "w", encoding="utf-8") as fh:
        fh.write("x y name\n")
        for name, p in pts:
            a, b = xy(p)
            fh.write(f"{a:.4f} {b:.4f} {name}\n")
    # TikZ for the triangle figure: L3 auto-label regions at the item's fold threshold, then the points
    folds = data.make_folds(uids, labels["premise_id"].astype(str).tolist(),
                            int(paths.base_config()["crossfit"]["n_splits"]),
                            int(paths.base_config()["crossfit"]["fold_seeds"][0]))
    main = next(e for e in S["sources"] if e["name"] == S["main_source"])
    q = main["display_qhat_repeat0"][int(folds[i])]
    N["wi.q"] = f"{q:.3f}"
    tz = []
    for c, col in ((0, "cE"), (1, "cN"), (2, "cC")):
        corner = np.zeros(3)
        corner[c] = 1.0
        b1, b2 = np.zeros(3), np.zeros(3)
        b1[c], b1[(c + 1) % 3] = q, 1 - q
        b2[c], b2[(c + 2) % 3] = q, 1 - q
        poly = " -- ".join(f"({xy(v)[0]:.4f},{xy(v)[1]:.4f})" for v in (corner, b1, b2))
        tz.append(rf"\fill[{col}!9] {poly} -- cycle;")
    tz.append(r"\draw[gray!70] (0,0) -- (1,0) -- (0.5,0.8660) -- cycle;")
    seen: dict[tuple[float, float], list[str]] = {}
    for name, p in pts[1:6]:
        a, b = xy(p)
        seen.setdefault((round(a, 1), round(b, 1)), []).append(name)
        tz.append(rf"\fill[violet] ({a - 0.009:.4f},{b - 0.009:.4f}) rectangle ++(0.018,0.018);")
    for (a, b), names in seen.items():
        side = "left" if a < 0.45 else "right"
        tz.append(rf"\node[{side}, font=\tiny, violet] at ({a:.4f},{b:.4f}) {{{', '.join(names)}}};")
    colours = {"L2": "cC", "L3": "cE", "RoBERTa-FT": "cenc", "Temp": "cor"}
    for name, p in pts[6:]:
        a, b = xy(p)
        tz.append(rf"\fill[{colours[name]}] ({a:.4f},{b:.4f}) circle (0.014);")
        tz.append(rf"\node[left, font=\tiny, {colours[name]}] at ({a - 0.012:.4f},{b:.4f}) {{{name}}};")
    a, b = xy(y)
    tz.append(rf"\draw[very thick] ({a - 0.03:.4f},{b:.4f}) -- ({a + 0.03:.4f},{b:.4f}) "
              rf"({a:.4f},{b - 0.03:.4f}) -- ({a:.4f},{b + 0.03:.4f});")
    tz.append(rf"\node[right, font=\tiny] at ({a + 0.03:.4f},{b:.4f}) {{100 people}};")
    (out / "worked_simplex_tikz.tex").write_text("\n".join(tz) + "\n", "utf-8")


PANEL_SHORT = {"qwen": "Q", "gemma": "G", "olmo": "O", "mistral": "M", "granite": "R"}
WORKED_RUNGS = {"L1": "R1", "L2": "R2", "L3": "R4"}


def _vec(v: np.ndarray, d: int = 3) -> str:
    """Comma-separated numbers with a typeset minus sign."""
    return ", ".join(f"{x:.{d}f}".replace("-", MINUS) for x in np.asarray(v, dtype=float))


def worked_fit(found: dict[str, dict[str, Any]], labels: pd.DataFrame, N: Numbers,
               uid: str = "100637e") -> list[str]:
    """Refit the L1, L2 and L3 readers of the worked item's fold (repeat 1) and export every intermediate.

    Uses the lam the registered run chose for that fold and checks that the refitted prediction equals the
    stored one, so the worked example is the registered run, step by step.
    """
    from ladder import features, preprocess, readers

    uids = labels["uid"].tolist()
    prem = labels["premise_id"].astype(str).tolist()
    Y = labels[data.LABEL_COLS].to_numpy(dtype=float)
    i = uids.index(uid)
    base = paths.base_config()
    seed = int(base["crossfit"]["fold_seeds"][0])
    folds = data.make_folds(uids, prem, int(base["crossfit"]["n_splits"]), seed)
    f = int(folds[i])
    tr = folds != f
    N["wf.fold"], N["wf.seed"] = str(f), str(seed)
    N["wf.ntrain"], N["wf.nheld"] = f"{int(tr.sum()):,}", str(int((~tr).sum()))
    pp = base["preprocess"]
    panel = list(base["panel"])
    lines = ["\\begin{tabular}{@{}lrrrrll@{}}", "\\toprule",
             "Rung & inputs $D$ & $\\lambda$ & L-BFGS iter. & final $J$ & scores $s$ (E, N, C) & "
             "$\\phat$ (E, N, C) \\\\", "\\midrule"]
    for key, rung in WORKED_RUNGS.items():
        row = found[key]
        info = json.loads((paths.artifacts() / Path(row["pred_path"]).parent / "info.json").read_text("utf-8"))
        lam = next(x["lam"] for x in info["folds"] if int(x["seed"]) == seed and int(x["fold"]) == f)
        raw = [features.rung_block(rung, m, "A", uids, "legacy", "answer_pos") for m in panel]
        preps = [preprocess.fit(b[tr], k=int(pp["k"]), clip=float(pp["clip"]), eps=float(pp["eps"])) for b in raw]
        blocks = [preprocess.transform(p, b) for p, b in zip(preps, raw)]
        X = np.concatenate(blocks, axis=1)
        r = readers.fit_lin(X[tr], Y[tr], lam)
        s = X[i] @ r.W + r.b
        p = readers.predict(r, X[i:i + 1])[0]
        pred = pd.read_parquet(paths.artifacts() / row["pred_path"])
        stored = pred[(pred["repeat"] == 0) & (pred["uid"] == uid)][["p_e", "p_n", "p_c"]].to_numpy(dtype=float)[0]
        if np.abs(p - stored).max() > 2e-3:
            raise ValueError(f"worked refit of {key} gives {p}, registry run {row['run_id']} stored {stored}")
        N[f"wf.{key}.lam"] = f"{lam:g}"
        N[f"wf.{key}.nit"] = str(r.n_iter)
        N[f"wf.{key}.loss"] = f"{r.loss:.4f}"
        N[f"wf.{key}.D"] = str(X.shape[1])
        N[f"wf.{key}.s"] = _vec(s)
        N[f"wf.{key}.es"] = _vec(np.exp(s))
        N[f"wf.{key}.p"] = _vec(p)
        N[f"wf.{key}.nparam"] = f"{X.shape[1] * 3 + 3:,}"
        lines.append(f"{key} & {X.shape[1]} & {lam:g} & {r.n_iter} & {r.loss:.4f} & ${_vec(s)}$ & ${_vec(p)}$ \\\\")
        if key in ("L1", "L2"):
            N[f"wf.{key}.x"] = " \\mid ".join(_vec(b[i]) for b in blocks)
            N[f"wf.{key}.xa"] = " \\mid ".join(_vec(b[i]) for b in blocks[:3])
            N[f"wf.{key}.xb"] = " \\mid ".join(_vec(b[i]) for b in blocks[3:])
            N[f"wf.{key}.b"] = _vec(r.b, 4)
            for m, b_raw, prep in zip(panel, raw, preps):
                sm = PANEL_SHORT[m]
                N[f"wf.{key}.raw.{sm}"] = _vec(b_raw[i], 3 if key == "L2" else 0)
                N[f"wf.{key}.mu.{sm}"] = _vec(prep.mu, 3)
                N[f"wf.{key}.sd.{sm}"] = _vec(prep.sd, 3)
            if key == "L2":
                for m, b_raw in zip(panel, raw):
                    N[f"wf.L2.prob.{PANEL_SHORT[m]}"] = _vec(np.exp(b_raw[i]), 2)
            # first term of s_E: Qwen's E input times its weight
            N[f"wf.{key}.x1"] = f"{X[i, 0]:.3f}".replace("-", MINUS)
            N[f"wf.{key}.w1"] = f"{r.W[0, 0]:.4f}".replace("-", MINUS)
            N[f"wf.{key}.xw1"] = f"{X[i, 0] * r.W[0, 0]:.4f}".replace("-", MINUS)
        else:
            kept = []
            for b_raw, prep in zip(raw, preps):
                Z = np.clip((b_raw[tr] - prep.mu) / (prep.sd + prep.eps), -prep.clip, prep.clip)
                Zc = Z - prep.center
                kept.append(float(((Zc @ prep.components) ** 2).sum() / (Zc ** 2).sum()))
            N["wf.L3.keptmin"], N["wf.L3.keptmax"] = f"{min(kept):.2f}", f"{max(kept):.2f}"
            N["wf.L3.rawD"] = f"{sum(b.shape[1] for b in raw):,}"
            N["wf.L3.rawparam"] = f"{3 * sum(b.shape[1] for b in raw):,}"
            norms = {PANEL_SHORT[m]: float(np.linalg.norm(b[i])) for m, b in zip(panel, raw)}
            N["wf.L3.normmin"], N["wf.L3.normmax"] = f"{min(norms.values()):.0f}", f"{max(norms.values()):,.0f}"
            contrib = (X[i][:, None] * r.W).reshape(len(panel), -1, 3).sum(axis=1)
            for m, c in zip(panel, contrib):
                N[f"wf.L3.contrib.{PANEL_SHORT[m]}"] = _vec(c)
            N["wf.L3.b"] = _vec(r.b)
    lines += ["\\bottomrule", "\\end{tabular}"]
    return lines


IAA_ORDER = ["const", "enc0", "meanconfA", "tempA", "voteA", "L1", "encft", "L2", "L2AC", "L3", "L3mid", "L3AC"]


def sf3(x: float) -> str:
    return f"{x:+.3f}".replace("-", MINUS)


def iaa_section(rows: list[dict[str, Any]], N: Numbers, out: Path) -> None:
    """Numbers and tables from the newest clean IA run (inter-annotator agreement)."""
    hits = [r for r in rows if r["experiment_id"] == "IA" and not r.get("dirty")]
    if not hits:
        raise ValueError("no clean IA registry row; run python -m ladder.experiments.iaa")
    row = hits[-1]
    S = json.loads((paths.artifacts() / "iaa" / row["run_id"] / "summary.json").read_text("utf-8"))
    h, ann = S["human"], S["annotators"]
    N["ia.run"] = f"\\texttt{{{row['run_id']}}}"
    for k in ("kappa", "alpha", "P_bar", "P_e", "kappa_inf"):
        N[f"ia.{k.replace('_', '')}"] = f"{h[k]:.3f}"
    N["ia.shares"] = " / ".join(f"{v:.3f}" for v in h["shares"])
    q = h["P_quantiles"]
    N["ia.Pmin"], N["ia.Pmed"], N["ia.Pmax"] = f"{q['0']:.2f}", f"{q['50']:.3f}", f"{q['100']:.2f}"
    N["ia.Pq10"], N["ia.Pq90"] = f"{q['10']:.3f}", f"{q['90']:.3f}"
    N["ia.lthalf"] = pc(h["share_P_below_half"])
    N["ia.nomaj"] = pc(h["share_no_majority"])
    N["ia.rhoH"] = f"{h['spearman_P_H']:.3f}".replace("-", MINUS)
    c = h["ceiling"]
    N["ia.ceil"], N["ia.ceilci"] = f"{c['mean']:.3f}", f"[{c['p2.5']:.3f}, {c['p97.5']:.3f}]"
    N["ia.ceilsims"] = str(c["n_sims"])
    by = {s["key"]: s for s in S["sources"]}
    for k, s in by.items():
        N[f"ia.rho.{k}"] = f"{s['spearman']:.3f}".replace("-", MINUS)
        N[f"ia.rhoci.{k}"] = "[" + ", ".join(f"{v:.3f}".replace("-", MINUS) for v in s["spearman_ci95"]) + "]"
        N[f"ia.khat.{k}"] = f"{s['kappa_hat']:.3f}"
    for cmp_ in S["comparisons"]:
        k = cmp_["first"] + cmp_["second"]
        N[f"ia.d.{k}"] = sf3(cmp_["delta"])
        N[f"ia.dci.{k}"] = f"[{sf3(cmp_['ci95'][0])}, {sf3(cmp_['ci95'][1])}]"
    N["ia.hagree"], N["ia.hmatch"] = f"{ann['human_agree_random_human']:.3f}", f"{ann['human_plurality_match']:.3f}"
    for m in ann["models"]:
        sm = PANEL_SHORT[m["model"]]
        N[f"ia.agree.{sm}"] = f"{m['agree_random_human']:.3f}"
        N[f"ia.match.{sm}"] = f"{m['plurality_match']:.3f}"
        N[f"ia.ck.{sm}"] = f"{m['cohen_kappa_plurality']:.3f}"
    agrees = [m["agree_random_human"] for m in ann["models"]]
    N["ia.agreemin"], N["ia.agreemax"] = f"{min(agrees):.3f}", f"{max(agrees):.3f}"
    N["ia.kllm"] = f"{ann['fleiss_kappa_llm']:.3f}"
    N["ia.rhollm"] = f"{ann['spearman_llm_human']:.3f}"
    N["ia.rhollmci"] = "[" + ", ".join(f"{v:.3f}" for v in ann["spearman_llm_human_ci95"]) + "]"
    N["ia.allagree"] = pc(ann["share_all_agree"])
    N["ia.Pallagree"], N["ia.Prest"] = f"{ann['P_human_all_agree']:.3f}", f"{ann['P_human_rest']:.3f}"
    N["ia.ties"] = str(ann["n_plurality_ties"])
    w = S["worked"]
    N["wi.P"] = f"{w['P']:.3f}"
    for k, v in w["A"].items():
        N[f"wi.A.{k}"] = f"{v:.3f}"
    # table: predicted vs measured agreement
    lines = ["\\begin{tabular}{@{}lrrr@{}}", "\\toprule",
             "Reading & Spearman $\\rho(\\hat A_i, P_i)$ [95\\% CI] & $\\hat\\kappa$ & run\\_id \\\\", "\\midrule",
             f"100 annotators (vote shares) & -- & {h['kappa_inf']:.3f} & \\\\",
             f"a fresh crowd of 100 & {c['mean']:.3f} [{c['p2.5']:.3f}, {c['p97.5']:.3f}] & -- & \\\\", "\\addlinespace"]
    for k in IAA_ORDER:
        s = by[k]
        rho, lo, hi = (f"{v:.3f}".replace("-", MINUS) for v in (s["spearman"], *s["spearman_ci95"]))
        lines.append(f"{READINGS[k][2]} & {rho} [{lo}, {hi}] & {s['kappa_hat']:.3f} & "
                     f"\\scriptsize\\texttt{{{s['run_id']}}} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_iaa.tex").write_text("\n".join(lines) + "\n", "utf-8")
    # table: LLMs as annotators
    names = {"qwen": "Qwen2.5-7B", "gemma": "Gemma-2-9B", "olmo": "OLMo-2-7B", "mistral": "Mistral-7B",
             "granite": "Granite-3.3-8B"}
    lines = ["\\begin{tabular}{@{}lrrr@{}}", "\\toprule",
             "Annotator & agrees with a random human & matches plurality & Cohen's $\\kappa$ vs plurality \\\\",
             "\\midrule",
             f"one of the 100 humans & {ann['human_agree_random_human']:.3f} & {ann['human_plurality_match']:.3f} & -- \\\\",
             "\\addlinespace"]
    for m in ann["models"]:
        lines.append(f"{names[m['model']]} (L1 answer) & {m['agree_random_human']:.3f} & {m['plurality_match']:.3f} & "
                     f"{m['cohen_kappa_plurality']:.3f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (out / "tab_llm_annot.tex").write_text("\n".join(lines) + "\n", "utf-8")
    # plot data: rho with interval, worst at the top
    kinds = {"const": 0, "meanconfA": 0, "tempA": 0, "voteA": 0, "enc0": 1, "encft": 1}
    with open(out / "iaa_rho.dat", "w", encoding="utf-8") as fh:
        fh.write("idx rho lo hi kind\n")
        for j, k in enumerate(IAA_ORDER):
            s = by[k]
            fh.write(f"{j} {s['spearman']:.4f} {s['spearman'] - s['spearman_ci95'][0]:.4f} "
                     f"{s['spearman_ci95'][1] - s['spearman']:.4f} {kinds.get(k, 2)}\n")
    (out / "iaa_labels.tex").write_text(
        "\\def\\iaalabels{" + ",".join("{" + READINGS[k][2] + "}" for k in IAA_ORDER) + "}\n", "utf-8")
    # combined figure: JSD and agreement rho for the same readings, sorted by JSD (worst at the top)
    rows_reg = {r["run_id"]: r for r in rows}
    main = ["enc0", "const", "voteA", "meanconfA", "L1", "tempA", "encft", "L2", "L2AC", "L3", "L3AC"]
    short = {"enc0": "RoBERTa-large-MNLI, as is", "const": "Constant prior", "voteA": "Share of LLM answers",
             "meanconfA": "Mean LLM confidence", "L1": "L1 answers + reader", "tempA": "Mean confidence + temperature",
             "encft": "RoBERTa, fine-tuned on votes", "L2": "L2 confidences + reader",
             "L2AC": "L2, two prompts + reader", "L3": "L3 hidden state + reader", "L3AC": "L3, two prompts + reader"}
    main.sort(key=lambda k: -rows_reg[by[k]["run_id"]]["metrics"]["jsd2"])
    with open(out / "main_bars.dat", "w", encoding="utf-8") as fh:
        fh.write("idx jsd rho lo hi kind\n")
        for j, k in enumerate(main):
            s = by[k]
            fh.write(f"{j} {rows_reg[s['run_id']]['metrics']['jsd2']:.5f} {s['spearman']:.4f} "
                     f"{s['spearman'] - s['spearman_ci95'][0]:.4f} {s['spearman_ci95'][1] - s['spearman']:.4f} "
                     f"{kinds.get(k, 2)}\n")
    (out / "main_labels.tex").write_text(
        "\\def\\mainlabels{" + ",".join("{" + short[k] + "}" for k in main) + "}\n", "utf-8")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=paths.docs_dir() / "review2" / "report" / "generated")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    labels = data.load_dev_labels()
    rows = registry.read()
    N = Numbers()
    roles = data.load_roles()
    N["n.total"] = f"{len(roles):,}"
    N["n.dev"] = f"{len(labels):,}"
    N["n.test"] = str(sum(r["role"] == "test" for r in roles.values()))
    N["n.exemplar"] = str(sum(r["role"] == "exemplar" for r in roles.values()))
    N["n.premises"] = f"{labels['premise_id'].nunique():,}"
    from ladder.explorer import resampling_floor
    N["floor"] = f4(resampling_floor(labels[data.LABEL_COLS].to_numpy(dtype=float)))
    found = readings_section(rows, N, args.out)
    x9 = cmp.latest(rows, "X9", "R4_A_legacy")
    if x9 is None:
        raise ValueError("no clean X9 R4_A_legacy row")
    N["jsd.L3legacy"] = f4(x9["metrics"]["jsd2"])
    N["legacy.attnpool"] = "0.0415"          # September AttnPool, audit/checks2_output.txt:24 (as in compare.py)
    comparisons_section(found, labels, N, args.out)
    panel_section(rows, N, args.out)
    S = router_section(rows, N, args.out)
    S["run_id"] = [r for r in rows if r["experiment_id"] == "RT" and not r.get("dirty")][-1]["run_id"]
    worked_item(found, S, labels, N, args.out)
    fit_lines = worked_fit(found, labels, N)
    (args.out / "tab_worked_fit.tex").write_text("\n".join(fit_lines) + "\n", "utf-8")
    iaa_section(rows, N, args.out)
    N.write(args.out / "numbers.tex")
    print(f"wrote {len(N.values)} numbers and the tables / data files to {args.out}")


if __name__ == "__main__":
    main()
