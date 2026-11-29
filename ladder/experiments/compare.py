"""Paired comparisons between registry runs, written to docs/results_dev.md (exploratory, development pool).

For two runs on the same items: per-item JSD averaged over the 3 cross-fitting repeats, d_i = loss_i(run 1)
- loss_i(run 2), so Delta > 0 means run 2 is better. Interval: premise-cluster bootstrap (10,000 resamples);
p: two-sided sign-flip test (20,000 flips, seed 2026); Holm over the comparison family. X8 splits every
comparison by human-entropy tercile.

Usage:  python -m ladder.experiments.compare  [--out docs/results_dev.md]
Every number in the output carries the run_id it came from. Runs logged from a dirty tree are refused.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ladder import data, metrics, paths, registry, stats

# (label, experiment of run 1, name of run 1, experiment of run 2, name of run 2)
FAMILY = [
    ("L1 answers -> L2 confidences", "E1", "R1_A", "E1", "R2_A"),
    ("L2 confidences -> L3 last-layer state", "E1", "R2_A", "E1", "R4_A"),
    ("L3 last layer -> middle layer", "E1", "R4_A", "E1", "R5_A"),
    ("L2 two prompts (A+C) -> L3 (A)", "E2", "R2_AC", "E1", "R4_A"),
    ("L2 (A) -> L2 two prompts (A+C)", "E1", "R2_A", "E2", "R2_AC"),
    ("L2 (A) -> L2 + L3 together (A)", "E1", "R2_A", "E1", "R2R4_A"),
    ("L3 (A) -> L3 two prompts (A+C)", "E1", "R4_A", "E2", "R4_AC"),
]
ENCODER = [
    ("RoBERTa zero-shot -> RoBERTa fine-tuned", "E5", "enc_zeroshot", "E5", "enc_finetune"),
    ("RoBERTa temperature -> RoBERTa fine-tuned", "E5", "enc_temp", "E5", "enc_finetune"),
    ("RoBERTa fine-tuned -> L2 confidences (5 LLMs)", "E5", "enc_finetune", "E1", "R2_A"),
    ("RoBERTa fine-tuned -> L3 last-layer state (5 LLMs)", "E5", "enc_finetune", "E1", "R4_A"),
]
CONTROLS = [
    ("X5 shuffled targets vs constant (L2)", "X6", "const", "X5", "R2_A_shuffled"),
    ("X5 shuffled targets vs constant (L3)", "X6", "const", "X5", "R4_A_shuffled"),
    ("X1 L1 vs L1 padded with shuffled L3", "E1", "R1_A", "X1", "R1_A_padR4"),
    ("X1 L2 vs L2 padded with shuffled L3", "E1", "R2_A", "X1", "R2_A_padR4"),
    ("X7 answer position -> last token", "E1", "R4_A", "X7", "R4_A_last_tok"),
    ("X7 answer position -> item mean", "E1", "R4_A", "X7", "R4_A_item_mean"),
    ("E9 (MLP) L1 -> L2", "E9", "R1_A_mlp", "E9", "R2_A_mlp"),
    ("E9 (MLP) L2 -> L3", "E9", "R2_A_mlp", "E9", "R4_A_mlp"),
    ("E9 (MLP) L2 two prompts -> L3", "E9", "R2_AC_mlp", "E9", "R4_A_mlp"),
]
# E6 k*: does one model read at L3 match all five models read at L2? (every single model, no selection)
KSTAR = [(f"E6 five models at L2 -> {m} alone at L3", "E1", "R2_A", "E6", f"R4_A_{m}")
         for m in ("Q", "G", "O", "M", "R")]
TABLE_RUNS = [("X6", "const"), ("X6", "vote_A"), ("X6", "meanconf_A"), ("X6", "temp_A"), ("X6", "vote_C"),
              ("X6", "meanconf_C"), ("X6", "temp_C"), ("E5", "enc_zeroshot"), ("E5", "enc_mcdropout"),
              ("E5", "enc_temp"), ("E5", "enc_finetune"), ("E5", "enc_finetune_lr3e-06"),
              ("E5", "enc_finetune_select"), ("E1", "R1_A"), ("E1", "R2_A"), ("E2", "R2_C"),
              ("E2", "R2_AC"), ("E1", "R4_A"), ("E2", "R4_C"), ("E2", "R4_AC"), ("E1", "R5_A"),
              ("E1", "R2R4_A"), ("E9", "R1_A_mlp"), ("E9", "R2_A_mlp"), ("E9", "R2_AC_mlp"),
              ("E9", "R4_A_mlp"), ("X5", "R2_A_shuffled"), ("X5", "R4_A_shuffled"), ("X1", "R1_A_padR4"),
              ("X1", "R2_A_padR4"), ("X7", "R4_A_last_tok"), ("X7", "R4_A_item_mean")]
CAVEAT = ("Development pool, exploratory: folds share training data, so standard errors are slightly "
          "optimistic. No model has been scored on the test split.")
# Added after the review-2 resume review; reported apart so the Holm families above stay as registered.
# X10: L3 at the same width as L2 (k = 3 PCA components per model = 15 columns) and wider; "_w" = whitened.
X10_RUNS = [("R4_A_k3", "L3, k = 3 (15 inputs)"), ("R4_A_k3_w", "L3, k = 3, whitened"),
            ("R4_A_k16", "L3, k = 16 (80 inputs)"), ("R4_A_k16_w", "L3, k = 16, whitened"),
            ("R4_A_k64", "L3, k = 64 (320 inputs)"), ("R4_A_k64_w", "L3, k = 64, whitened"),
            ("R2R4_A_k3", "L2 + L3, k = 3 (30 inputs)"), ("R2R4_A_k3_w", "L2 + L3, k = 3, whitened"),
            ("R2R4_A_k16", "L2 + L3, k = 16"), ("R2R4_A_k16_w", "L2 + L3, k = 16, whitened"),
            ("R2R4_A_k64", "L2 + L3, k = 64"), ("R2R4_A_k64_w", "L2 + L3, k = 64, whitened")]
# E5 recipe check: lr 3e-6 next to the original 1e-5, and the per-fold choice by training-side stop loss.
ENCODER_LR = [
    ("RoBERTa lr 1e-5 -> lr 3e-6", "E5", "enc_finetune", "E5", "enc_finetune_lr3e-06"),
    ("RoBERTa lr 1e-5 -> lr chosen per fold", "E5", "enc_finetune", "E5", "enc_finetune_select"),
    ("RoBERTa lr chosen per fold -> L2 confidences (5 LLMs)", "E5", "enc_finetune_select", "E1", "R2_A"),
    ("RoBERTa lr chosen per fold -> L3 last-layer state (5 LLMs)", "E5", "enc_finetune_select", "E1", "R4_A"),
]


def x10_section(rows: list[dict[str, Any]], labels: pd.DataFrame, cfg: dict[str, Any]) -> list[str]:
    """Width and scaling control: every X10 reading against L2 run under the same inner-refit protocol."""
    base = latest(rows, "X10", "R2_A_inner")
    if base is None:
        return []
    out = ["", "## 10. Width and scaling control (X10, exploratory)", "",
           "Does the L2 -> L3 gain need L3's larger input? L2 has 3 label log-probabilities per model (15 inputs). "
           "Here L3 is reduced by PCA to k components per model; k = 3 gives L3 exactly as many inputs as L2. "
           "'whitened' divides each PCA score by its training standard deviation. All X10 runs refit "
           "standardisation and PCA inside every inner lam-selection split. Delta = JSD(L2) - JSD(reading); "
           "positive means the reading beats L2.", "",
           f"L2 under the same protocol: JSD {base['metrics']['jsd2']:.5f} (`{base['run_id']}`).", "",
           "| Reading | JSD | Delta vs L2 | 95% CI | p | run_id |", "|---|---|---|---|---|---|"]
    for name, text in X10_RUNS:
        r = latest(rows, "X10", name)
        if r is None:
            continue
        res = compare(base, r, labels, cfg)
        out.append(f"| {text} | {res['jsd2']:.5f} | {res['delta']:+.5f} | {_fmt_ci(res['ci95'])} | "
                   f"{_fmt_p(res['p'])} | `{r['run_id']}` |")
    e1, x = latest(rows, "E1", "R4_A"), latest(rows, "X10", "R4_A_k64")
    if e1 is not None and x is not None:
        res = compare(e1, x, labels, cfg)
        out += ["", f"Effect of refitting preprocessing inside the inner splits (L3, k = 64): E1 {res['jsd1']:.5f} "
                f"-> X10 {res['jsd2']:.5f}, Delta {res['delta']:+.5f} {_fmt_ci(res['ci95'])}."]
    return out


def encoder_lr_section(rows: list[dict[str, Any]], labels: pd.DataFrame, cfg: dict[str, Any]) -> list[str]:
    results = {}
    for label, e1, n1, e2, n2 in ENCODER_LR:
        r1, r2 = latest(rows, e1, n1), latest(rows, e2, n2)
        if r1 is not None and r2 is not None:
            results[label] = compare(r1, r2, labels, cfg)
    if not results:
        return []
    out = ["", "## 4b. Encoder recipe check (E5, exploratory)", "",
           "The original fine-tune (lr 1e-5) mostly stopped after epoch 0 or 1. Here lr 3e-6 is trained on the same "
           "folds and seeds, and 'lr chosen per fold' keeps, in each outer fold, the recipe with the lower "
           "best-epoch soft cross-entropy on the training-side stop slice (no held-out information).", "",
           "| Comparison | JSD first | JSD second | Delta | 95% CI | p | runs |", "|---|---|---|---|---|---|---|"]
    for label, res in results.items():
        out.append(f"| {label} | {res['jsd1']:.5f} | {res['jsd2']:.5f} | {res['delta']:+.5f} | "
                   f"{_fmt_ci(res['ci95'])} | {_fmt_p(res['p'])} | `{res['run1']}` vs `{res['run2']}` |")
    return out


def latest(rows: list[dict[str, Any]], exp: str, name: str) -> dict[str, Any] | None:
    """Most recent clean registry row for (experiment, name)."""
    hits = [r for r in rows if r["experiment_id"] == exp and r["name"] == name and not r.get("dirty")]
    return hits[-1] if hits else None


def per_item_jsd(row: dict[str, Any], labels: pd.DataFrame) -> pd.Series:
    """Per-item JSD averaged over repeats, indexed by uid."""
    pred = pd.read_parquet(paths.artifacts() / row["pred_path"])
    Y = labels.set_index("uid")[data.LABEL_COLS]
    out = []
    for _, g in pred.groupby("repeat"):
        g = g.set_index("uid")
        out.append(pd.Series(metrics.jsd2(g[["p_e", "p_n", "p_c"]].to_numpy(), Y.loc[g.index].to_numpy()),
                             index=g.index))
    return pd.concat(out, axis=1).mean(axis=1)


def compare(r1: dict[str, Any], r2: dict[str, Any], labels: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    a, b = per_item_jsd(r1, labels), per_item_jsd(r2, labels)
    common = a.index.intersection(b.index)
    d = (a.loc[common] - b.loc[common]).to_numpy()
    clusters = labels.set_index("uid").loc[common, "premise_id"].astype(str).to_numpy()
    res = stats.paired(d, clusters, cfg["n_perm"], cfg["n_boot"], cfg["seed"])
    res.update({"run1": r1["run_id"], "run2": r2["run_id"], "jsd1": float(a.loc[common].mean()),
                "jsd2": float(b.loc[common].mean())})
    return res


def by_tercile(r1: dict[str, Any], r2: dict[str, Any], labels: pd.DataFrame, cfg: dict[str, Any]) -> list[dict]:
    a, b = per_item_jsd(r1, labels), per_item_jsd(r2, labels)
    lab = labels.set_index("uid").loc[a.index]
    h = metrics.entropy2(lab[data.LABEL_COLS].to_numpy())
    order = np.argsort(h, kind="stable")
    terc = np.empty(len(h), dtype=int)
    for t, idx in enumerate(np.array_split(order, 3)):
        terc[idx] = t
    d = (a - b.loc[a.index]).to_numpy()
    out = []
    for t in range(3):
        m = terc == t
        res = stats.paired(d[m], lab["premise_id"].astype(str).to_numpy()[m], cfg["n_perm"], cfg["n_boot"], cfg["seed"])
        out.append({"tercile": t, "mean_entropy": float(h[m].mean()), **res})
    return out


def panel_size_section(rows: list[dict[str, Any]]) -> list[str]:
    """E6: JSD against the number of models, per rung (mean, best and worst subset of each size)."""
    families = [("R1_A", "L1 answers (A)"), ("R2_A", "L2 confidences (A)"), ("R2_AC", "L2 confidences (A+C)"),
                ("R4_A", "L3 last-layer state (A)")]
    out = ["", "## 7. Panel size (E6, all 31 subsets of the five models)", "",
           "Mean, best and worst JSD over the subsets of each size; single models listed by name.", "",
           "| Rung | models | subsets | mean JSD | best | worst | best subset |", "|---|---|---|---|---|---|---|"]
    singles = []
    for prefix, title in families:
        runs = [r for r in rows if r["experiment_id"] == "E6" and r["name"].startswith(prefix + "_")
                and not r.get("dirty") and r["name"][len(prefix) + 1:].isalpha() and r["name"][len(prefix) + 1:].isupper()]
        if not runs:
            continue
        by_size: dict[int, list[dict[str, Any]]] = {}
        for r in runs:
            by_size.setdefault(len(r["name"].split("_")[-1]), []).append(r)
        for size in sorted(by_size):
            rs = by_size[size]
            js = [r["metrics"]["jsd2"] for r in rs]
            best = min(rs, key=lambda r: r["metrics"]["jsd2"])
            out.append(f"| {title} | {size} | {len(rs)} | {np.mean(js):.4f} | {min(js):.4f} | {max(js):.4f} | "
                       f"{best['name'].split('_')[-1]} |")
        singles += [(title, r["name"].split("_")[-1], r["metrics"]["jsd2"], r["run_id"]) for r in by_size.get(1, [])]
    out += ["", "Letters: Q Qwen2.5-7B, G Gemma-2-9B, O OLMo-2-7B, M Mistral-7B, R Granite-3.3-8B.", "",
            "| Rung | single model | JSD | run_id |", "|---|---|---|---|"]
    out += [f"| {t} | {m} | {j:.4f} | `{rid}` |" for t, m, j, rid in singles]
    return out


def sensitivity_section(rows: list[dict[str, Any]]) -> list[str]:
    """S1: the same runs with the lam grid extended past 10 (exploratory)."""
    pairs = [("E1", "R2_A", "R2_A_wide"), ("E2", "R2_AC", "R2_AC_wide"), ("E1", "R4_A", "R4_A_wide"),
             ("E1", "R5_A", "R5_A_wide")]
    out = ["", "## 8. Sensitivity: lam grid extended to 1000 (S1, exploratory, not in the plan)", "",
           "| Reading | JSD, plan grid (max 10) | JSD, grid to 1000 | lam chosen (grid to 1000) | runs |",
           "|---|---|---|---|---|"]
    for exp, name, wide in pairs:
        a, b = latest(rows, exp, name), latest(rows, "S1", wide)
        if a is None or b is None:
            continue
        info = json.loads((paths.runs_dir() / b["run_id"] / "info.json").read_text("utf-8"))
        lams = sorted({f["lam"] for f in info["folds"]})
        out.append(f"| {name} | {a['metrics']['jsd2']:.5f} | {b['metrics']['jsd2']:.5f} | "
                   f"{', '.join(f'{x:g}' for x in lams)} | `{a['run_id']}` vs `{b['run_id']}` |")
    return out


SPLIT_FAMILY = [
    ("L1 answers -> L2 confidences", "E1", "R1_A", "E1", "R2_A"),
    ("L2 confidences -> L3 last-layer state", "E1", "R2_A", "E1", "R4_A"),
    ("L2 two prompts (A+C) -> L3 (A)", "E2", "R2_AC", "E1", "R4_A"),
    ("RoBERTa fine-tuned -> L3 (5 LLMs)", "E5", "enc_finetune", "E1", "R4_A"),
    ("E9 (MLP) L2 -> L3", "E9", "R2_A_mlp", "E9", "R4_A_mlp"),
    # X10 protocol (preprocessing refitted inside inner splits): equal width and full width
    ("X10 L2 -> L3, equal width (15 inputs each)", "X10", "R2_A_inner", "X10", "R4_A_k3"),
    ("X10 L2 -> L3, 320 inputs", "X10", "R2_A_inner", "X10", "R4_A_k64"),
]


def mean_pred(row: dict[str, Any]) -> pd.DataFrame:
    """Repeat-averaged predicted distribution per uid (columns p_e, p_n, p_c)."""
    pred = pd.read_parquet(paths.artifacts() / row["pred_path"])
    return pred.groupby("uid")[["p_e", "p_n", "p_c"]].mean()


def per_item_split(row: dict[str, Any], labels: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Per-item (share, split) parts of JSD, each averaged over repeats, indexed by uid.
    The plurality label comes from the human votes and is used only for scoring."""
    pred = pd.read_parquet(paths.artifacts() / row["pred_path"])
    Y = labels.set_index("uid")[data.LABEL_COLS]
    shares, splits = [], []
    for _, g in pred.groupby("repeat"):
        g = g.set_index("uid")
        y = Y.loc[g.index].to_numpy()
        top, _ = metrics.plurality_labels(y)
        sh, sp = metrics.jsd2_plurality_split(g[["p_e", "p_n", "p_c"]].to_numpy(), y, top)
        shares.append(pd.Series(sh, index=g.index))
        splits.append(pd.Series(sp, index=g.index))
    return pd.concat(shares, axis=1).mean(axis=1), pd.concat(splits, axis=1).mean(axis=1)


def split_section(rows: list[dict[str, Any]], labels: pd.DataFrame, cfg: dict[str, Any]) -> list[str]:
    """Where a gain comes from: the share of the plurality label, or the split of the other two labels."""
    lab = labels.set_index("uid")
    _, unique = metrics.plurality_labels(lab[data.LABEL_COLS].to_numpy())
    keep = lab.index[unique]
    out = ["", "## 9. Where the gain comes from: plurality share vs minority split", "",
           f"Items with a unique human plurality label: {len(keep)} of {len(lab)}. Per item, JSD = share part + "
           "split part exactly (chain rule of KL; `ladder.metrics.jsd2_plurality_split`, identity tested in "
           "`tests/test_metrics.py`). Share part: JSD between (p_top, 1 - p_top) and (y_top, 1 - y_top). "
           "Split part: how the remaining mass is divided between the two minority labels, weighted by that "
           "mass. Delta > 0 means the second reading is better on that part; 95% premise-bootstrap intervals.",
           "", "| Comparison | n | Delta total | Delta share part | 95% CI | Delta split part | 95% CI | "
           "split share of gain | runs |", "|---|---|---|---|---|---|---|---|---|"]
    examples = None
    for label, e1, n1, e2, n2 in SPLIT_FAMILY:
        r1, r2 = latest(rows, e1, n1), latest(rows, e2, n2)
        if r1 is None or r2 is None:
            continue
        sh1, sp1 = per_item_split(r1, labels)
        sh2, sp2 = per_item_split(r2, labels)
        common = keep.intersection(sh1.index).intersection(sh2.index)
        clusters = lab.loc[common, "premise_id"].astype(str).to_numpy()
        d_sh = (sh1.loc[common] - sh2.loc[common]).to_numpy()
        d_sp = (sp1.loc[common] - sp2.loc[common]).to_numpy()
        a = stats.paired(d_sh, clusters, cfg["n_perm"], cfg["n_boot"], cfg["seed"])
        b = stats.paired(d_sp, clusters, cfg["n_perm"], cfg["n_boot"], cfg["seed"])
        total = a["delta"] + b["delta"]
        frac = f"{b['delta'] / total:.0%}" if total > 0 else "-"
        out.append(f"| {label} | {len(common)} | {total:+.5f} | {a['delta']:+.5f} | {_fmt_ci(a['ci95'])} | "
                   f"{b['delta']:+.5f} | {_fmt_ci(b['ci95'])} | {frac} | `{r1['run_id']}` vs `{r2['run_id']}` |")
        if n1 == "R2_A" and n2 == "R4_A":
            examples = (r1, r2, common, d_sh, d_sp)
    if examples is not None:
        r1, r2, common, d_sh, d_sp = examples
        p1, p2 = mean_pred(r1), mean_pred(r2)
        y = lab.loc[common, data.LABEL_COLS]
        out += ["", "Items where L3 gains most on each part (votes out of 100 in e/n/c order; repeat-averaged "
                "predictions; uids only, no ChaosNLI text):", "",
                "| part | uid | humans | L2 | L3 | Delta share | Delta split |", "|---|---|---|---|---|---|---|"]

        def fmt(v: np.ndarray) -> str:
            return "/".join(f"{100 * x:.0f}" for x in v)

        for part, d in (("share", d_sh), ("split", d_sp)):
            for i in np.argsort(-d, kind="stable")[:3]:
                u = common[i]
                out.append(f"| {part} | `{u}` | {fmt(y.loc[u].to_numpy())} | {fmt(p1.loc[u].to_numpy())} | "
                           f"{fmt(p2.loc[u].to_numpy())} | {d_sh[i]:+.4f} | {d_sp[i]:+.4f} |")
    return out


def _fmt_p(p: float) -> str:
    """p-values below 0.001 in scientific notation (the smallest possible value is 1/20,001 = 5.0e-05)."""
    return f"{p:.1e}" if p < 1e-3 else f"{p:.4f}"


def _fmt_ci(ci: list[float]) -> str:
    return f"[{ci[0]:+.5f}, {ci[1]:+.5f}]"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=paths.docs_dir() / "results_dev.md")
    args = ap.parse_args(argv)
    cfg = paths.base_config()["stats"]
    labels = data.load_dev_labels()
    rows = registry.read()
    lines = ["# Development-pool results (exploratory)", "", CAVEAT, "",
             "Generated by `python -m ladder.experiments.compare` from `artifacts/registry.jsonl`. "
             "JSD in bits (base 2), lower is better; votes misplaced out of 100. "
             "Cross-fitted: 5 premise-grouped folds x 3 repeats, 1,275 items; per-item losses averaged over repeats.",
             "", "## 1. Every reading", "",
             "| Experiment | Reading | JSD | votes misplaced | majority acc | entropy r | run_id |",
             "|---|---|---|---|---|---|---|"]
    for exp, name in TABLE_RUNS:
        r = latest(rows, exp, name)
        if r is None:
            lines.append(f"| {exp} | {name} | not run | | | | |")
            continue
        m = r["metrics"]
        lines.append(f"| {exp} | {name} | {m['jsd2']:.4f} | {m['votes_misplaced']:.1f} | {m['majority_acc']:.3f} "
                     f"| {m['entropy_corr']:.2f} | `{r['run_id']}` |")
    x9 = [latest(rows, "X9", n) for n in ("R2_A_legacy", "R4_A_legacy", "R2R4_A_legacy")]
    lines += ["", "## 2. Legacy split (X9) and gate G2", "",
              "Fit on the legacy 813 items, lam chosen on 143, scored on the 319 legacy validation items.", "",
              "| Reading | JSD | lam | run_id |", "|---|---|---|---|"]
    for r in x9:
        if r is not None:
            info = json.loads((paths.runs_dir() / r["run_id"] / "info.json").read_text("utf-8"))
            lines.append(f"| {r['name']} | {r['metrics']['jsd2']:.5f} | {info['folds'][0]['lam']:g} | `{r['run_id']}` |")
    if x9[1] is not None:
        gap = x9[1]["metrics"]["jsd2"] - 0.0415
        lines += ["", f"G2: R-LIN at L3 scores {x9[1]['metrics']['jsd2']:.5f} against the legacy AttnPool 0.0415 "
                  f"(audit/checks2_output.txt:24); gap {gap:+.5f} bits; threshold 0.002 -> "
                  f"{'PASS: R-LIN stays the primary reader' if gap <= 0.002 else 'FAIL: R-MLP becomes primary'}."]
    for title, fam, holm_it in (("3. Ladder steps (Holm over this family)", FAMILY, True),
                                ("4. Encoder baseline (E5)", ENCODER, True),
                                ("5. Controls and robustness", CONTROLS, False),
                                ("5b. One model with internal access vs five without (E6, Holm over five)",
                                 KSTAR, True)):
        results = {}
        for label, e1, n1, e2, n2 in fam:
            r1, r2 = latest(rows, e1, n1), latest(rows, e2, n2)
            if r1 is None or r2 is None:
                continue
            results[label] = compare(r1, r2, labels, cfg)
        adj = stats.holm({k: v["p"] for k, v in results.items()}) if holm_it and results else {}
        lines += ["", f"## {title}", "", "Delta = JSD(first) - JSD(second); positive means the second is better.", "",
                  "| Comparison | JSD first | JSD second | Delta | 95% CI (premise bootstrap) | p | Holm p | runs |",
                  "|---|---|---|---|---|---|---|---|"]
        for label, res in results.items():
            hp = _fmt_p(adj[label]) if label in adj else "-"
            lines.append(f"| {label} | {res['jsd1']:.5f} | {res['jsd2']:.5f} | {res['delta']:+.5f} | "
                         f"{_fmt_ci(res['ci95'])} | {_fmt_p(res['p'])} | {hp} | `{res['run1']}` vs `{res['run2']}` |")
    lines += encoder_lr_section(rows, labels, cfg)
    lines += ["", "## 6. By human disagreement (X8)", "",
              "Items split into thirds by the entropy of the 100 human votes.", "",
              "| Comparison | Tercile | mean human entropy | n | Delta | 95% CI | p |", "|---|---|---|---|---|---|---|"]
    for label, e1, n1, e2, n2 in [FAMILY[1], FAMILY[3], ENCODER[3]]:
        r1, r2 = latest(rows, e1, n1), latest(rows, e2, n2)
        if r1 is None or r2 is None:
            continue
        for t in by_tercile(r1, r2, labels, cfg):
            lines.append(f"| {label} | {['low', 'mid', 'high'][t['tercile']]} | {t['mean_entropy']:.3f} | "
                         f"{t['n_items']} | {t['delta']:+.5f} | {_fmt_ci(t['ci95'])} | {_fmt_p(t['p'])} |")
    lines += panel_size_section(rows)
    lines += sensitivity_section(rows)
    lines += split_section(rows, labels, cfg)
    lines += x10_section(rows, labels, cfg)
    args.out.write_text("\n".join(lines) + "\n", "utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
