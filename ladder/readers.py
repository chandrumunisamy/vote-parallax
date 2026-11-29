"""Matched readers: R-LIN (soft-label multinomial logistic regression) and R-MLP (task T08).

Both map a preprocessed feature row x to a distribution p over (e, n, c) and are trained on the human
vote shares y with the soft cross-entropy loss  -sum_c y_c log p_c  (plan/02_experiment_matrix.md §1).

R-LIN:  p = softmax(x W + b),  minimise  mean_i CE(y_i, p_i) + lam * ||W||^2  (bias not penalised),
        L-BFGS from zeros, so it is deterministic and needs no seed. Same objective as audit/checks.py.
R-MLP:  p = softmax(W2 GELU(W1 x + b1) + b2), hidden 128, dropout 0.1, AdamW, early stopping on a
        premise-grouped 15% slice of the training rows, gradient clipping 1.0, several seeds averaged in
        probability space.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize


def softmax(Z: np.ndarray) -> np.ndarray:
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


# ----------------------------------------------------------------------------------------------- R-LIN
@dataclass(frozen=True)
class LinReader:
    W: np.ndarray        # (D, 3)
    b: np.ndarray        # (3,)
    lam: float
    converged: bool
    n_iter: int = 0              # L-BFGS iterations (reported in the review-2 worked example)
    loss: float = float("nan")   # final value of the objective


def fit_lin(X: np.ndarray, Y: np.ndarray, lam: float) -> LinReader:
    """Soft-label multinomial logistic regression with an L2 penalty on the weights."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    n, d = X.shape
    K = Y.shape[1]

    def objective(w: np.ndarray) -> tuple[float, np.ndarray]:
        W = w[: d * K].reshape(d, K)
        b = w[d * K:]
        Z = X @ W + b
        Z = Z - Z.max(axis=1, keepdims=True)
        logp = Z - np.log(np.exp(Z).sum(axis=1, keepdims=True))
        loss = -(Y * logp).sum(axis=1).mean() + lam * (W ** 2).sum()
        G = (np.exp(logp) - Y) / n
        grad = np.concatenate([(X.T @ G + 2.0 * lam * W).ravel(), G.sum(axis=0)])
        return loss, grad

    res = minimize(objective, np.zeros(d * K + K), jac=True, method="L-BFGS-B")
    return LinReader(res.x[: d * K].reshape(d, K), res.x[d * K:], float(lam), bool(res.success),
                     int(res.nit), float(res.fun))


# ----------------------------------------------------------------------------------------------- R-MLP
@dataclass
class MlpReader:
    states: list[dict[str, Any]]     # one state_dict per seed
    in_dim: int
    hidden: int
    dropout: float
    epochs: list[int]                # epoch with the best stop loss, per seed


def _mlp(in_dim: int, hidden: int, dropout: float):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 3))


def grouped_slice(groups: Sequence[str], frac: float, seed: int) -> np.ndarray:
    """Boolean mask of about ``frac`` of the rows, taking whole premise groups (shuffled with ``seed``)."""
    groups = np.asarray([str(g) for g in groups])
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    order = uniq[rng.permutation(len(uniq))]
    mask = np.zeros(len(groups), dtype=bool)
    target = frac * len(groups)
    for g in order:
        if mask.sum() >= target:
            break
        mask |= groups == g
    return mask


def fit_mlp(X: np.ndarray, Y: np.ndarray, groups: Sequence[str], cfg: dict[str, Any],
            seeds: Sequence[int] | None = None) -> MlpReader:
    """Train one small MLP per seed with early stopping on a grouped stop slice; average at predict time."""
    import torch

    seeds = list(seeds if seeds is not None else cfg["seeds"])
    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    states, epochs = [], []
    for seed in seeds:
        stop = grouped_slice(groups, cfg["stop_frac"], seed)
        Xtr, Ytr = torch.from_numpy(X[~stop]), torch.from_numpy(Y[~stop])
        Xst, Yst = torch.from_numpy(X[stop]), torch.from_numpy(Y[stop])
        torch.manual_seed(seed)
        net = _mlp(X.shape[1], cfg["hidden"], cfg["dropout"])
        opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        gen = torch.Generator().manual_seed(seed)
        best, best_state, best_epoch, waited = float("inf"), None, 0, 0
        for epoch in range(cfg["max_epochs"]):
            net.train()
            order = torch.randperm(len(Xtr), generator=gen)
            for start in range(0, len(order), cfg["batch_size"]):
                idx = order[start:start + cfg["batch_size"]]
                logp = torch.log_softmax(net(Xtr[idx]), dim=1)
                loss = -(Ytr[idx] * logp).sum(dim=1).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["grad_clip"])
                opt.step()
            net.eval()
            with torch.no_grad():
                stop_loss = float(-(Yst * torch.log_softmax(net(Xst), dim=1)).sum(dim=1).mean())
            if stop_loss < best - 1e-7:
                best, best_epoch, waited = stop_loss, epoch, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                waited += 1
                if waited >= cfg["patience"]:
                    break
        states.append(best_state)
        epochs.append(best_epoch)
    return MlpReader(states, X.shape[1], cfg["hidden"], cfg["dropout"], epochs)


# ----------------------------------------------------------------------------------------------- predict
def predict(reader: LinReader | MlpReader, X: np.ndarray) -> np.ndarray:
    """(N, 3) predicted distributions; rows sum to 1."""
    if isinstance(reader, LinReader):
        return softmax(np.asarray(X, dtype=np.float64) @ reader.W + reader.b)
    import torch

    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32))
    probs = []
    for state in reader.states:
        net = _mlp(reader.in_dim, reader.hidden, reader.dropout)
        net.load_state_dict(state)
        net.eval()
        with torch.no_grad():
            probs.append(torch.softmax(net(Xt), dim=1).double().numpy())
    P = np.mean(probs, axis=0)
    return P / P.sum(axis=1, keepdims=True)
