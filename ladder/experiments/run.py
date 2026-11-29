"""Run every experiment listed in a YAML config: config -> crossfit -> predictions + registry row (task T09).

Usage:
    python -m ladder.experiments.run configs/experiments/E1.yaml [--jobs 6] [--only NAME ...]

A config holds ``experiment_id``, optional ``defaults`` and a list of ``runs``. Each run names its input
blocks by ``rungs`` x ``conds`` x ``panel`` (or lists ``blocks`` explicitly) and a ``reader``. Setting
``subsets: all`` expands one run into all 31 non-empty subsets of its panel (experiment E6).

Every run writes ``artifacts/runs/{run_id}/pred.parquet`` (uid, repeat, fold, p_e, p_n, p_c) and
``info.json``, and appends one row to ``artifacts/registry.jsonl``. A run whose run_id is already in the
registry is skipped, so rerunning a config only fills in what is missing.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from ladder import crossfit, data, features, paths, registry

RUNG_KEY = {"R1": "label_idx", "R2": "tf_logp", "R4": "h_last_{region}", "R5": "h_mid_{region}"}
SHORT = {"qwen": "Q", "gemma": "G", "olmo": "O", "mistral": "M", "granite": "R"}


def expand(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """List of fully specified runs (defaults applied, subsets expanded)."""
    base = paths.base_config()
    defaults = {"reader": "lin", "k": base["preprocess"]["k"], "src": "legacy", "region": "answer_pos",
                "panel": list(base["panel"]), "split": "crossfit",
                "fold_seeds": list(base["crossfit"]["fold_seeds"]), **cfg.get("defaults", {})}
    out = []
    for run in cfg["runs"]:
        run = {**defaults, **run}
        if run.pop("subsets", None) == "all":
            for size in range(1, len(run["panel"]) + 1):
                for sub in itertools.combinations(run["panel"], size):
                    tag = "".join(SHORT[m] for m in sub)
                    out.append({**run, "panel": list(sub), "name": f"{run['name']}_{tag}"})
        else:
            out.append(run)
    return out


def block_specs(run: dict[str, Any]) -> list[crossfit.BlockSpec]:
    """Input blocks of a run, in a fixed order: blocks list first, then conds x rungs x panel."""
    specs = [crossfit.BlockSpec(**b) for b in run.get("blocks", [])]
    for cond in run.get("conds", []):
        for rung in run.get("rungs", []):
            for m in run["panel"]:
                specs.append(crossfit.BlockSpec(m, cond, rung, run["region"], run["src"]))
    for pad in run.get("pad", []):                      # X1: shuffled rows, same width, no information
        for m in run["panel"]:
            specs.append(crossfit.BlockSpec(m, pad["cond"], pad["rung"], run["region"], run["src"],
                                            shuffle_seed=pad["shuffle_seed"]))
    return specs


def load_block(spec: crossfit.BlockSpec, uids: list[str]) -> np.ndarray:
    raw = features.rung_block(spec.rung, spec.model, spec.cond, uids, spec.src, spec.region)
    if spec.shuffle_seed is not None:
        raw = raw[np.random.default_rng(spec.shuffle_seed).permutation(len(raw))]
    return raw


def input_hashes(specs: list[crossfit.BlockSpec]) -> dict[str, str]:
    manifest = json.loads(paths.manifest_json().read_text("utf-8"))
    out = {}
    for s in specs:
        entry = next(e for e in manifest[s.src] if e["model"] == s.model and e["cond"] == s.cond)
        key = RUNG_KEY[s.rung].format(region=s.region)
        out[f"{s.src}/{s.model}_{s.cond}/{key}"] = entry["files"][key]["sha256"]
    return out


def fit_config(run: dict[str, Any]) -> crossfit.FitConfig:
    base = paths.base_config()
    lambdas = run.get("lambdas", base["readers"]["lin_lambdas"])
    return crossfit.FitConfig(reader=run["reader"], k=run["k"], lambdas=tuple(float(x) for x in lambdas),
                              inner_splits=base["crossfit"]["inner_splits"], mlp=dict(base["readers"]["mlp"]),
                              shuffle_targets_seed=run.get("shuffle_targets_seed"),
                              clip=base["preprocess"]["clip"], eps=base["preprocess"]["eps"],
                              whiten=bool(run.get("whiten", False)),
                              inner_prep=bool(run.get("inner_prep", False)))


def hashed_config(experiment_id: str, run: dict[str, Any], specs: list[crossfit.BlockSpec]) -> dict[str, Any]:
    """Everything that determines the predictions, for the config hash."""
    fc = fit_config(run)
    out = {"experiment_id": experiment_id, "name": run["name"], "split": run["split"],
           "blocks": [s.key for s in specs], "reader": fc.reader, "k": fc.k, "lambdas": list(fc.lambdas),
           "inner_splits": fc.inner_splits, "mlp": fc.mlp if fc.reader == "mlp" else None,
           "shuffle_targets_seed": fc.shuffle_targets_seed, "clip": fc.clip, "eps": fc.eps,
           "fold_seeds": run["fold_seeds"] if run["split"] == "crossfit" else None}
    if fc.whiten or fc.inner_prep:                    # X10 options; absent keys keep older config hashes
        out.update({"whiten": fc.whiten, "inner_prep": fc.inner_prep})
    return out


def execute(experiment_id: str, run: dict[str, Any], sha: str, dirty: bool) -> dict[str, Any]:
    """Run one configuration and write its prediction file. Returns the registry row (not yet logged)."""
    labels = data.load_dev_labels()
    uids = labels["uid"].tolist()
    prem = labels["premise_id"].astype(str).tolist()
    Y = labels[data.LABEL_COLS].to_numpy()
    specs = block_specs(run)
    config = hashed_config(experiment_id, run, specs)
    run_id = registry.make_run_id(experiment_id, config, sha)
    raw = [load_block(s, uids) for s in specs]
    fc = fit_config(run)
    t0 = time.time()
    if run["split"] == "crossfit":
        P, folds, info = crossfit.oof(raw, Y, uids, prem, fc, run["fold_seeds"],
                                      cache=crossfit.BlockCache(), keys=[s.key for s in specs])
        rows = [{"uid": u, "repeat": r, "fold": int(folds[r, i]), "p_e": P[r, i, 0], "p_n": P[r, i, 1],
                 "p_c": P[r, i, 2]} for r in range(P.shape[0]) for i, u in enumerate(uids)]
        mets = crossfit.summarise(P, Y)
        n_items = len(uids)
    elif run["split"] == "legacy":
        split = labels["legacy_split"].to_numpy()
        tr, st, va = split == "train", split == "stop", split == "val"
        Pv, fi = crossfit.fixed_split(raw, Y, tr, st, va, fc)
        info = [fi]
        rows = [{"uid": u, "repeat": 0, "fold": -1, "p_e": p[0], "p_n": p[1], "p_c": p[2]}
                for u, p in zip(np.asarray(uids)[va], Pv)]
        mets = crossfit.summarise(Pv, Y[va])
        n_items = int(va.sum())
    else:
        raise ValueError(f"unknown split {run['split']!r}")
    out_dir = paths.runs_dir() / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out_dir / "pred.parquet", index=False)
    (out_dir / "info.json").write_text(json.dumps({"config": config, "folds": info}, indent=1, default=float),
                                       "utf-8")
    return {"run_id": run_id, "experiment_id": experiment_id, "name": run["name"], "config": config,
            "config_hash": registry.config_hash(config), "git_sha": sha, "dirty": dirty,
            "input_hashes": input_hashes(specs), "n_items": n_items, "metrics": mets,
            "pred_path": str((out_dir / "pred.parquet").relative_to(paths.artifacts())),
            "seconds": round(time.time() - t0, 1)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config", type=Path)
    ap.add_argument("--jobs", type=int, default=1, help="parallel worker processes")
    ap.add_argument("--only", nargs="*", help="run names to run (default: all)")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text("utf-8"))
    exp = cfg["experiment_id"]
    runs = expand(cfg)
    if args.only:
        runs = [r for r in runs if r["name"] in set(args.only)]
    sha, dirty = registry.git_state()
    done = {r["run_id"] for r in registry.read()}
    todo = []
    for run in runs:
        rid = registry.make_run_id(exp, hashed_config(exp, run, block_specs(run)), sha)
        if rid in done:
            print(f"skip {run['name']} ({rid} already in the registry)")
        else:
            todo.append(run)
    print(f"{exp}: {len(todo)} runs to do, {len(runs) - len(todo)} skipped; git {sha[:8]} dirty={dirty}")
    if args.jobs > 1 and len(todo) > 1:
        from joblib import Parallel, delayed
        os.environ.setdefault("OMP_NUM_THREADS", "2")
        results = Parallel(n_jobs=args.jobs, return_as="generator_unordered")(
            delayed(execute)(exp, run, sha, dirty) for run in todo)
    else:
        results = (execute(exp, run, sha, dirty) for run in todo)
    for row in results:
        registry.log_run(row)
        m = row["metrics"]
        print(f"{row['name']:28s} {row['run_id']}  JSD {m['jsd2']:.5f}  votes {m['votes_misplaced']:.2f}  "
              f"acc {m['majority_acc']:.3f}  ({row['seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
