"""V03: independent re-derivation of the headline development results (plan/04_tasks.md, V03).

Reads only the raw prediction files (``artifacts/runs/*/pred.parquet``), the development labels
(``artifacts/inputs/labels_dev.parquet``), the registry and the legacy ``parse_ok`` arrays. It imports
nothing from ``ladder``: JSD comes from ``scipy.spatial.distance.jensenshannon``, and the bootstrap and
permutation tests are written out again below with their own random streams.

Checks, for every headline run:
  1. coverage   - every repeat predicts each of the 1,275 development uids exactly once; rows are
                  probability vectors;
  2. folds      - exactly 3 repeats, each with 5 non-empty folds of roughly equal size (within 25% of N/5),
                  all items of one premise in the same fold, different assignments across repeats, and
                  identical fold ids in paired runs (collapsed or missing folds fail);
  3. metric     - repeat-averaged base-2 JSD equals the registry value to 1e-6;
and for every headline comparison (Delta = JSD(first) - JSD(second), positive = second better):
  4. Delta      - equals ``docs/results_dev.md`` to 1e-6; the premise-bootstrap 95% interval agrees within
                  Monte-Carlo error (0.0003 bits); the item-level sign-flip p agrees to 0.002;
  5. premise-level sign-flip p (sensitivity): flip the sign of each premise's summed difference, so
                  items that share a premise move together;
  6. all-parsed subset (sensitivity): Delta and interval on the items where all five models' prompt-A
                  answers parsed (``parse_ok``), i.e. no L1 answer was replaced by argmax(tf_logp).

Usage (from the repository root):
    .venv/Scripts/python.exe verify/v03_headline.py [--out docs/verify_v03.md]
Exit status 1 if any check fails.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"
PANEL = ["qwen", "gemma", "olmo", "mistral", "granite"]
RUNS = {"L1": ("E1", "R1_A"), "L2": ("E1", "R2_A"), "L2AC": ("E2", "R2_AC"), "L3": ("E1", "R4_A"),
        "L3mid": ("E1", "R5_A"), "RoBERTa": ("E5", "enc_finetune")}
# (label in docs/results_dev.md, first, second)
COMPARISONS = [("L1 answers -> L2 confidences", "L1", "L2"),
               ("L2 confidences -> L3 last-layer state", "L2", "L3"),
               ("L3 last layer -> middle layer", "L3", "L3mid"),
               ("L2 two prompts (A+C) -> L3 (A)", "L2AC", "L3"),
               ("RoBERTa fine-tuned -> L3 last-layer state (5 LLMs)", "RoBERTa", "L3")]
MEAN_TOL, P_TOL, CI_TOL = 1e-6, 0.002, 3e-4
N_REPEATS, N_FOLDS = 3, 5
N_BOOT, N_PERM, SEED = 10000, 20000, 20261128


def canonical_partition(f: np.ndarray) -> np.ndarray:
    """Relabel folds by first appearance, so two arrays are equal iff they split the items the same way
    (renaming folds cannot hide a reused partition)."""
    first: dict[int, int] = {}
    return np.array([first.setdefault(int(x), len(first)) for x in f])


def fold_structure_ok(folds_r: list[np.ndarray], prem: np.ndarray) -> bool:
    """True if the (repeats, items) fold ids describe 3 repeats of 5-fold premise-grouped cross-fitting."""
    if len(folds_r) != N_REPEATS:
        return False
    n = len(prem)
    for f in folds_r:
        values, sizes = np.unique(f, return_counts=True)
        if values.tolist() != list(range(N_FOLDS)):
            return False
        if (np.abs(sizes - n / N_FOLDS) > 0.25 * n / N_FOLDS).any():
            return False
        if not (pd.Series(f).groupby(prem).nunique() == 1).all():
            return False
    for a in range(N_REPEATS):
        for b in range(a + 1, N_REPEATS):
            if np.array_equal(canonical_partition(folds_r[a]), canonical_partition(folds_r[b])):
                return False
    return True


def latest_clean(rows: list[dict], exp: str, name: str) -> dict:
    hits = [r for r in rows if r["experiment_id"] == exp and r["name"] == name and not r.get("dirty")]
    if not hits:
        raise SystemExit(f"no clean registry row for {exp} {name}")
    return hits[-1]


def jsd_bits(P: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Base-2 JSD per row via scipy (scipy returns the JS *distance*, the square root)."""
    return jensenshannon(P, Y, base=2, axis=1) ** 2


def boot_ci(d: np.ndarray, clusters: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """Premise-cluster bootstrap: resample premises with replacement, mean over all their items."""
    _, idx = np.unique(clusters, return_inverse=True)
    k = idx.max() + 1
    sums = np.bincount(idx, weights=d, minlength=k)
    sizes = np.bincount(idx, minlength=k)
    means = np.empty(N_BOOT)
    for b in range(N_BOOT):
        draw = rng.integers(0, k, k)
        means[b] = sums[draw].sum() / sizes[draw].sum()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def flip_p(values: np.ndarray, weights: np.ndarray, total: float, rng: np.random.Generator) -> float:
    """Two-sided sign-flip p-value for mean = sum(values) / total; each entry of ``values`` flips as a unit."""
    observed = abs(values.sum() / total)
    hits = 0
    for start in range(0, N_PERM, 2000):
        signs = rng.choice([-1.0, 1.0], size=(min(2000, N_PERM - start), len(values)))
        hits += int((np.abs(signs @ values / total) >= observed - 1e-15).sum())
    return (1 + hits) / (N_PERM + 1)


def documented(label: str, text: str) -> dict | None:
    """Delta, interval and p of one comparison row in docs/results_dev.md."""
    for line in text.splitlines():
        if line.startswith(f"| {label} |"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            lo, hi = re.findall(r"[-+]\d\.\d+", cells[4])
            return {"delta": float(cells[3]), "ci": (float(lo), float(hi)), "p": float(cells[5])}
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="V03 headline re-derivation")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "verify_v03.md")
    args = ap.parse_args()
    lab = pd.read_parquet(ART / "inputs" / "labels_dev.parquet")
    lab = lab[lab["role"] == "dev_pool"].set_index("uid").sort_index()
    Y = lab[["y_e", "y_n", "y_c"]].to_numpy(dtype=np.float64)
    prem = lab["premise_id"].astype(str).to_numpy()
    uids = lab.index.to_numpy()
    rows = [json.loads(line) for line in (ART / "registry.jsonl").read_text("utf-8").splitlines() if line.strip()]
    results_md = (ROOT / "docs" / "results_dev.md").read_text("utf-8")
    failures: list[str] = []
    out = ["# V03: independent re-derivation of the headline results", "",
           "Generated by `verify/v03_headline.py`, which imports nothing from `ladder` (JSD from scipy; bootstrap "
           "and sign-flip tests re-implemented with their own random streams). Development pool, exploratory.", "",
           f"Items: {len(uids)} development items, {len(np.unique(prem))} premises.", "",
           "## Runs", "", "| Reading | run_id | repeats | coverage | 3 x 5 grouped folds | JSD (scipy) | "
           "JSD (registry) | match |", "|---|---|---|---|---|---|---|---|"]
    per_item, fold_ids = {}, {}
    for key, (exp, name) in RUNS.items():
        row = latest_clean(rows, exp, name)
        pred = pd.read_parquet(ART / row["pred_path"])
        losses, ok_cov, ok_fold, folds_r = [], True, True, []
        for r, g in pred.groupby("repeat"):
            if g["uid"].duplicated().any() or set(g["uid"]) != set(uids):
                ok_cov = False
                continue
            g = g.set_index("uid").loc[uids]
            P = g[["p_e", "p_n", "p_c"]].to_numpy(dtype=np.float64)
            ok_cov &= bool((P >= 0).all() and np.allclose(P.sum(axis=1), 1.0, atol=1e-6))
            folds_r.append(g["fold"].to_numpy())
            losses.append(jsd_bits(P / P.sum(axis=1, keepdims=True), Y))
        ok_fold = fold_structure_ok(folds_r, prem)
        if not losses:
            failures.append(f"run {key} ({row['run_id']}): no usable repeat")
            continue
        item = np.mean(losses, axis=0)
        per_item[key], fold_ids[key] = item, np.stack(folds_r)
        match = abs(item.mean() - row["metrics"]["jsd2"]) <= MEAN_TOL
        if not (ok_cov and ok_fold and match):
            failures.append(f"run {key} ({row['run_id']}): coverage {ok_cov}, folds {ok_fold}, metric {match}")
        out.append(f"| {key} | `{row['run_id']}` | {len(losses)} | {'ok' if ok_cov else 'FAIL'} | "
                   f"{'ok' if ok_fold else 'FAIL'} | {item.mean():.6f} | {row['metrics']['jsd2']:.6f} | "
                   f"{'ok' if match else 'FAIL'} |")

    parse_ok = np.ones(len(uids), dtype=bool)
    for m in PANEL:
        d = ART / "features_legacy" / f"mnli_{m}_A"
        s = pd.Series(np.load(d / "parse_ok.npy"), index=np.load(d / "uid.npy").astype(str))
        parse_ok &= s.loc[uids].to_numpy(dtype=bool)

    out += ["", "## Comparisons", "",
            "Delta in bits; CI = 95% premise-cluster bootstrap; p (item) = item-level sign flip as in "
            "`ladder.stats`; p (premise) = whole premises flip together (sensitivity).", "",
            "| Comparison | Delta | documented | 95% CI | documented CI | p (item) | documented p | p (premise) "
            "| folds identical | status |", "|---|---|---|---|---|---|---|---|---|---|"]
    sub = ["", "## Sensitivity: items where all five prompt-A answers parsed", "",
           f"{int(parse_ok.sum())} of {len(uids)} items ({int((~parse_ok).sum())} had at least one answer replaced "
           "by argmax(tf_logp) after a parse failure).", "",
           "| Comparison | Delta, all items | Delta, all parsed | 95% CI, all parsed | JSD first | JSD second |",
           "|---|---|---|---|---|---|"]
    _, pidx = np.unique(prem, return_inverse=True)
    for i, (label, a, b) in enumerate(COMPARISONS):
        d = per_item[a] - per_item[b]
        rng = np.random.default_rng([SEED, i])
        ci = boot_ci(d, prem, rng)
        p_item = flip_p(d, np.ones_like(d), len(d), rng)
        p_prem = flip_p(np.bincount(pidx, weights=d), np.bincount(pidx), len(d), rng)
        same_folds = bool(np.array_equal(fold_ids[a], fold_ids[b]))
        doc = documented(label, results_md)
        ok = same_folds and doc is not None and abs(d.mean() - doc["delta"]) <= 5e-6 \
            and max(abs(ci[0] - doc["ci"][0]), abs(ci[1] - doc["ci"][1])) <= CI_TOL \
            and abs(p_item - doc["p"]) <= P_TOL
        # the document rounds Delta to 5 decimals, hence 5e-6 rather than 1e-6 against the text
        if not ok:
            failures.append(f"comparison {label}: Delta {d.mean():+.6f} vs {doc}")
        out.append(f"| {label} | {d.mean():+.6f} | {doc['delta']:+.5f} | [{ci[0]:+.5f}, {ci[1]:+.5f}] | "
                   f"[{doc['ci'][0]:+.5f}, {doc['ci'][1]:+.5f}] | {p_item:.1e} | {doc['p']:.1e} | {p_prem:.1e} | "
                   f"{'yes' if same_folds else 'NO'} | {'ok' if ok else 'FAIL'} |")
        ds = d[parse_ok]
        ci_s = boot_ci(ds, prem[parse_ok], np.random.default_rng([SEED, 100 + i]))
        sub.append(f"| {label} | {d.mean():+.5f} | {ds.mean():+.5f} | [{ci_s[0]:+.5f}, {ci_s[1]:+.5f}] | "
                   f"{per_item[a][parse_ok].mean():.5f} | {per_item[b][parse_ok].mean():.5f} |")
    out += sub
    out += ["", "## Verdict", "", "All checks passed." if not failures else
            "Failures:\n\n" + "\n".join(f"- {f}" for f in failures)]
    args.out.write_text("\n".join(out) + "\n", "utf-8")
    print("\n".join(out))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
