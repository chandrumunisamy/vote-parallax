"""Grouped repeated K-fold cross-fitting producing out-of-fold predictions (task T09).

For every fold seed (11, 22, 33) the 1,275 development items are split into 5 folds grouped by premise.
For each held-out fold, everything is fitted on the other four folds only:

    1. per input block (one model x one rung x one prompt): standardise, clip, PCA to k  (ladder.preprocess)
    2. concatenate the blocks
    3. R-LIN: choose lam by inner grouped 4-fold CV on the training rows (lowest pooled JSD), refit on all
       training rows;  R-MLP: train with early stopping on a grouped slice of the training rows
    4. predict the held-out fold

So each item gets one out-of-fold prediction per repeat. Per-item losses are averaged over the repeats
before any comparison (plan/02_experiment_matrix.md §2).

The simple "untrained" readings of control X6 run through the same loop so that anything they fit
(the prior, one temperature) also sees training rows only:

    const     the mean human distribution of the training rows
    vote      share of models whose final answer is each label (R1 blocks)
    meanconf  average over models of the label probabilities exp(tf_logp) (R2 blocks)
    temp      the same average after dividing every model's log-probabilities by one temperature T,
              T fitted on the training rows by soft cross-entropy
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize_scalar

from ladder import data, metrics, paths, preprocess, readers

LIN_LAMBDAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
BASELINES = ("const", "vote", "meanconf", "temp")


@dataclass(frozen=True)
class BlockSpec:
    """One input block: a model, a prompt, a rung and (for hidden states) a token position."""

    model: str
    cond: str
    rung: str
    region: str = "answer_pos"
    src: str = "legacy"
    shuffle_seed: int | None = None          # X1: rows permuted across items (no information, same width)

    @property
    def key(self) -> str:
        s = f"{self.src}_{self.model}_{self.cond}_{self.rung}_{self.region}"
        return s if self.shuffle_seed is None else f"{s}_shuf{self.shuffle_seed}"


@dataclass
class FitConfig:
    reader: str = "lin"                      # lin | mlp | const | vote | meanconf | temp
    k: int = 64
    lambdas: Sequence[float] = tuple(LIN_LAMBDAS)
    inner_splits: int = 4
    mlp: dict[str, Any] = field(default_factory=dict)
    shuffle_targets_seed: int | None = None  # X5: training targets permuted across training rows
    clip: float = 10.0
    eps: float = 1e-6
    whiten: bool = False                     # X10: unit-variance PCA scores (see ladder.preprocess)
    inner_prep: bool = False                 # X10: refit preprocessing inside every inner lam-CV fold


class BlockCache:
    """Transformed blocks per (block, fold seed, fold) on disk, so many panels can share one PCA fit."""

    def __init__(self, root: Path | None = None, enabled: bool = True) -> None:
        self.root = root or (paths.folds_dir() / "blocks")
        self.enabled = enabled

    def path(self, key: str) -> Path:
        return self.root / f"{key}.npy"

    def get(self, key: str) -> np.ndarray | None:
        p = self.path(key)
        return np.load(p) if self.enabled and p.is_file() else None

    def put(self, key: str, arr: np.ndarray) -> None:
        if not self.enabled:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.root / f"{key}.{os.getpid()}.tmp.npy"
        np.save(tmp, arr)
        os.replace(tmp, self.path(key))


def _rows_digest(mask: np.ndarray) -> str:
    return hashlib.sha1(np.packbits(mask).tobytes()).hexdigest()[:10]


def _content_digest(raw: np.ndarray) -> str:
    """Fingerprint of a raw block's values and shape, so a changed feature file never hits an old cache."""
    a = np.ascontiguousarray(raw)
    return hashlib.sha1(str((a.shape, a.dtype.str)).encode() + a.tobytes()).hexdigest()[:10]


def cache_key(key: str, raw: np.ndarray, tr: np.ndarray, cfg: FitConfig) -> str:
    """Cache name for one transformed block: block key, preprocessing settings, training rows, contents."""
    w = "_w" if cfg.whiten else ""
    return f"{key}_k{cfg.k}_c{cfg.clip:g}_e{cfg.eps:g}{w}_{_rows_digest(tr)}_{_content_digest(raw)}"


def transform_block(raw: np.ndarray, tr: np.ndarray, cfg: FitConfig, cache: BlockCache | None = None,
                    key: str | None = None) -> np.ndarray:
    """Fit preprocessing on rows ``tr`` of one raw block and transform every row."""
    ckey = None
    if cache is not None and key is not None and raw.shape[1] > cfg.k:
        ckey = cache_key(key, raw, tr, cfg)
        hit = cache.get(ckey)
        if hit is not None:
            return hit
    prep = preprocess.fit(raw[tr], k=cfg.k, clip=cfg.clip, eps=cfg.eps, whiten=cfg.whiten)
    out = preprocess.transform(prep, raw)
    if ckey is not None:
        cache.put(ckey, out)
    return out


# ------------------------------------------------------------------------------------- untrained readings
def _baseline_predict(reader: str, raw_blocks: list[np.ndarray], Y: np.ndarray, tr: np.ndarray,
                      ho: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    if reader == "const":
        prior = Y[tr].mean(axis=0)
        return np.tile(prior, (int(ho.sum()), 1)), {}
    if reader == "vote":
        P = np.mean([b[ho] for b in raw_blocks], axis=0)
        return P / P.sum(axis=1, keepdims=True), {}
    logps = np.stack(raw_blocks, axis=1).astype(np.float64)            # (N, models, 3)

    def mix(rows: np.ndarray, T: float) -> np.ndarray:
        P = np.mean([readers.softmax(logps[rows, m] / T) for m in range(logps.shape[1])], axis=0)
        return P / P.sum(axis=1, keepdims=True)

    if reader == "meanconf":
        return mix(ho, 1.0), {}
    if reader == "temp":
        def ce(logT: float) -> float:
            return float(metrics.soft_ce(mix(tr, float(np.exp(logT))), Y[tr]).mean())
        res = minimize_scalar(ce, bounds=(np.log(0.05), np.log(100.0)), method="bounded")
        T = float(np.exp(res.x))
        return mix(ho, T), {"T": T}
    raise ValueError(f"unknown baseline {reader!r}")


# ------------------------------------------------------------------------------------- one fold
def choose_lambda(X: np.ndarray, Y: np.ndarray, uids: Sequence[str], premise_ids: Sequence[str],
                  cfg: FitConfig, seed: int) -> tuple[float, dict[float, float]]:
    """Lowest pooled inner-CV JSD over the grid; ties go to the smaller lam (first in the grid)."""
    inner = data.make_folds(uids, premise_ids, cfg.inner_splits, seed)
    scores: dict[float, float] = {}
    for lam in cfg.lambdas:
        losses = np.empty(len(Y))
        for f in range(cfg.inner_splits):
            itr, iho = inner != f, inner == f
            r = readers.fit_lin(X[itr], Y[itr], lam)
            losses[iho] = metrics.jsd2(readers.predict(r, X[iho]), Y[iho])
        scores[float(lam)] = float(losses.mean())
    best = min(cfg.lambdas, key=lambda lam: (scores[float(lam)], lam))
    return float(best), scores


def choose_lambda_refit(raw_blocks: list[np.ndarray], Ytr: np.ndarray, tr: np.ndarray, uids: np.ndarray,
                        premise_ids: np.ndarray, cfg: FitConfig, seed: int) -> tuple[float, dict[float, float]]:
    """Like ``choose_lambda``, but standardisation and PCA are refitted on each inner training split, so
    the inner held-out rows never shape the features they are scored on (``cfg.inner_prep``)."""
    tr_idx = np.flatnonzero(tr)
    inner = data.make_folds(uids[tr_idx], premise_ids[tr_idx], cfg.inner_splits, seed)
    losses = {float(lam): np.empty(len(tr_idx)) for lam in cfg.lambdas}
    for f in range(cfg.inner_splits):
        itr_rows, iho_rows = tr_idx[inner != f], tr_idx[inner == f]
        fit_mask = np.zeros(len(tr), dtype=bool)
        fit_mask[itr_rows] = True
        X = np.concatenate([transform_block(b, fit_mask, cfg) for b in raw_blocks], axis=1)
        for lam in cfg.lambdas:
            r = readers.fit_lin(X[itr_rows], Ytr[inner != f], lam)
            losses[float(lam)][inner == f] = metrics.jsd2(readers.predict(r, X[iho_rows]), Ytr[inner == f])
    scores = {lam: float(v.mean()) for lam, v in losses.items()}
    best = min(cfg.lambdas, key=lambda lam: (scores[float(lam)], lam))
    return float(best), scores


def fit_predict_fold(raw_blocks: list[np.ndarray], Y: np.ndarray, tr: np.ndarray, ho: np.ndarray,
                     uids: Sequence[str], premise_ids: Sequence[str], cfg: FitConfig, seed: int,
                     cache: BlockCache | None = None, keys: Sequence[str] | None = None
                     ) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit on rows ``tr`` only and predict rows ``ho``. Returns (P_ho, info)."""
    uids = np.asarray(uids)
    premise_ids = np.asarray(premise_ids)
    Ytr = Y[tr]
    if cfg.shuffle_targets_seed is not None:
        Ytr = Ytr[np.random.default_rng([cfg.shuffle_targets_seed, seed]).permutation(len(Ytr))]
    if cfg.reader in BASELINES:
        Yfit = Y.copy()
        Yfit[tr] = Ytr
        return _baseline_predict(cfg.reader, raw_blocks, Yfit, tr, ho)
    blocks = [transform_block(b, tr, cfg, cache, None if keys is None else f"{keys[i]}_s{seed}")
              for i, b in enumerate(raw_blocks)]
    X = np.concatenate(blocks, axis=1)
    if cfg.reader == "lin":
        if cfg.inner_prep:
            lam, scores = choose_lambda_refit(raw_blocks, Ytr, tr, uids, premise_ids, cfg, seed)
        else:
            lam, scores = choose_lambda(X[tr], Ytr, uids[tr], premise_ids[tr], cfg, seed)
        r = readers.fit_lin(X[tr], Ytr, lam)
        return readers.predict(r, X[ho]), {"lam": lam, "converged": r.converged, "dim": X.shape[1]}
    if cfg.reader == "mlp":
        r = readers.fit_mlp(X[tr], Ytr, premise_ids[tr], cfg.mlp)
        return readers.predict(r, X[ho]), {"epochs": r.epochs, "dim": X.shape[1]}
    raise ValueError(f"unknown reader {cfg.reader!r}")


# ------------------------------------------------------------------------------------- all folds
def oof(raw_blocks: list[np.ndarray], Y: np.ndarray, uids: Sequence[str], premise_ids: Sequence[str],
        cfg: FitConfig, fold_seeds: Sequence[int] = (11, 22, 33), n_splits: int = 5,
        cache: BlockCache | None = None, keys: Sequence[str] | None = None
        ) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Out-of-fold predictions for every repeat: P (R, N, 3), fold ids (R, N), per-fold info."""
    N = len(Y)
    P = np.zeros((len(fold_seeds), N, Y.shape[1]))
    folds = np.zeros((len(fold_seeds), N), dtype=np.int64)
    info: list[dict[str, Any]] = []
    for r, seed in enumerate(fold_seeds):
        folds[r] = data.make_folds(uids, premise_ids, n_splits, seed)
        for f in range(n_splits):
            tr, ho = folds[r] != f, folds[r] == f
            fkeys = None if keys is None else [f"{k}_f{f}" for k in keys]
            P[r, ho], fi = fit_predict_fold(raw_blocks, Y, tr, ho, uids, premise_ids, cfg, seed, cache, fkeys)
            info.append({"seed": int(seed), "fold": f, **fi})
    return P, folds, info


def fixed_split(raw_blocks: list[np.ndarray], Y: np.ndarray, train: np.ndarray, stop: np.ndarray,
                evaluate: np.ndarray, cfg: FitConfig) -> tuple[np.ndarray, dict[str, Any]]:
    """Legacy single split (control X9): fit on ``train``, choose lam on ``stop`` by JSD, predict ``evaluate``.

    Same procedure as audit/checks.py; the grid is the audit's (no 10.0) for comparability.
    """
    fit_rows = train
    blocks = [preprocess.transform(preprocess.fit(b[fit_rows], k=cfg.k, clip=cfg.clip, eps=cfg.eps), b)
              for b in raw_blocks]
    X = np.concatenate(blocks, axis=1)
    best = None
    for lam in cfg.lambdas:
        r = readers.fit_lin(X[train], Y[train], lam)
        s = float(metrics.jsd2(readers.predict(r, X[stop]), Y[stop]).mean())
        if best is None or s < best[0]:
            best = (s, lam, r)
    return readers.predict(best[2], X[evaluate]), {"lam": best[1], "stop_jsd": best[0], "dim": X.shape[1]}


def per_item_losses(P: np.ndarray, Y: np.ndarray) -> dict[str, np.ndarray]:
    """Per-item metrics averaged over repeats (P is (R, N, 3) or (N, 3))."""
    P = P if P.ndim == 3 else P[None]
    return {
        "jsd2": np.mean([metrics.jsd2(p, Y) for p in P], axis=0),
        "votes_misplaced": np.mean([metrics.votes_misplaced(p, Y) for p in P], axis=0),
        "soft_ce": np.mean([metrics.soft_ce(p, Y) for p in P], axis=0),
        "majority_correct": np.mean([metrics.majority_correct(p, Y) for p in P], axis=0),
        "js_distance": np.mean([metrics.js_distance(p, Y) for p in P], axis=0),
    }


def summarise(P: np.ndarray, Y: np.ndarray) -> dict[str, Any]:
    """Registry metrics: means of repeat-averaged per-item losses, plus per-repeat JSD."""
    P = P if P.ndim == 3 else P[None]
    loss = per_item_losses(P, Y)
    return {
        "jsd2": float(loss["jsd2"].mean()),
        "votes_misplaced": float(loss["votes_misplaced"].mean()),
        "soft_ce": float(loss["soft_ce"].mean()),
        "majority_acc": float(loss["majority_correct"].mean()),
        "js_distance": float(loss["js_distance"].mean()),
        "entropy_corr": float(np.mean([metrics.entropy_corr(p, Y) for p in P])),
        "jsd2_per_repeat": [float(metrics.jsd2(p, Y).mean()) for p in P],
    }
