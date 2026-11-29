"""Fine-tuned NLI encoder baseline, roberta-large-mnli (task T14, experiment E5).

The conventional way to predict human label distributions on ChaosNLI is to take an encoder that was
fine-tuned on MNLI and either read its softmax directly or adapt it (Zhou, Nie and Bansal, Findings of
ACL 2022, "Distributed NLI"; Meissner et al., ACL 2021, soft-label fine-tuning). We re-implement four
variants on the same 1,275 development items, the same grouped folds and the same metric as the ladder:

    zeroshot   (a)  softmax of FacebookAI/roberta-large-mnli as is
    mcdropout  (a') dropout left on at inference, 30 stochastic passes averaged (Gal and Ghahramani 2016)
    temp       (b)  one temperature T on the zero-shot logits, fitted on the training folds (Guo et al. 2017)
    finetune   (c)  soft-label fine-tuning on the training folds: loss -sum_c y_c log p_c, repeat r uses
                    fold seed (11, 22, 33)[r] and training seed (0, 1, 2)[r]

The label order is read from the model's ``id2label`` and mapped to (e, n, c). Runs on the laptop GPU
(bf16 autocast). Run from the repository root with the GPU environment:

    .venv-gpu/Scripts/python.exe -m ladder.baselines.encoder zeroshot
    .venv-gpu/Scripts/python.exe -m ladder.baselines.encoder finetune              # lr 1e-5 (original)
    .venv-gpu/Scripts/python.exe -m ladder.baselines.encoder finetune --lr 3e-6
    .venv-gpu/Scripts/python.exe -m ladder.baselines.encoder select --lrs 1e-5 3e-6

``select`` picks, separately in every outer fold, the learning rate whose best stop-slice soft cross-entropy
is lowest. The stop slice is part of that fold's training rows, so the choice never looks at held-out items.

Fold parts are cached under a key that hashes the model name, the full recipe and the held-out uids
(``part_key``), so changing the learning rate can never silently reload predictions of another recipe.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from ladder import crossfit, data, paths, readers, registry

LABELS = {"entailment": 0, "neutral": 1, "contradiction": 2}
FT = {"lr": 1e-5, "weight_decay": 0.01, "epochs": 5, "batch_size": 16, "warmup": 0.1, "grad_clip": 1.0,
      "max_length": 256, "stop_frac": 0.15}
MC_PASSES = 30


def out_dir() -> Path:
    return paths.artifacts() / "encoder"


def recipe(lr: float | None = None) -> dict[str, Any]:
    """The fine-tuning recipe: ``FT`` with an optional learning-rate override."""
    return {**FT, "lr": float(lr if lr is not None else FT["lr"])}


def part_key(name: str, rec: dict[str, Any], ho_uids: Sequence[str]) -> str:
    """Short hash of everything that determines one fold's held-out predictions except the seeds
    (which are in the file name): model, recipe and the exact held-out items."""
    blob = json.dumps({"model": name, "recipe": rec, "ho": sorted(str(u) for u in ho_uids)}, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:10]


def part_path(name: str, rec: dict[str, Any], ho_uids: Sequence[str], fs: int, ts: int, f: int) -> Path:
    return out_dir() / "finetune_parts" / f"{part_key(name, rec, ho_uids)}_fs{fs}_ts{ts}_f{f}.npz"


def legacy_part_path(fs: int, ts: int, f: int) -> Path:
    """File name used before the recipe was part of the key (only the original lr 1e-5 run wrote these)."""
    return out_dir() / "finetune_parts" / f"fs{fs}_ts{ts}_f{f}.npz"


def local_revision(name: str) -> str | None:
    """Commit hash of the locally cached checkpoint (``refs/main`` in the Hugging Face hub cache), or None.

    Recent transformers versions no longer set ``config._commit_hash``, so the revision is read from disk."""
    import os
    hub = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
               / "hub")
    ref = hub / f"models--{name.replace('/', '--')}" / "refs" / "main"
    return ref.read_text("utf-8").strip() if ref.is_file() else None


def load_part(path: Path, ho_uids: Sequence[str], revision: str | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Held-out probabilities and metadata from a cached part. Refuses a file whose uids differ, or one that
    records a checkpoint revision different from ``revision``. Parts written before 29 Nov 2026 record none."""
    z = np.load(path, allow_pickle=True)
    stored = [str(u) for u in z["uid"]]
    if stored != [str(u) for u in ho_uids]:
        raise ValueError(f"{path.name}: cached held-out uids do not match this fold")
    meta = json.loads(str(z["meta"]))
    if revision and meta.get("checkpoint_revision") and meta["checkpoint_revision"] != revision:
        raise ValueError(f"{path.name}: made from checkpoint {meta['checkpoint_revision']}, local is {revision}")
    return z["P_ho"], meta


def label_order(id2label: dict[Any, str]) -> list[int]:
    """Model output column for e, n and c (in that order), read from ``id2label``."""
    inv = {name.lower(): int(i) for i, name in id2label.items()}
    return [inv[name] for name in ("entailment", "neutral", "contradiction")]


def dev_inputs() -> tuple[pd.DataFrame, list[str], list[str]]:
    """Development labels plus premise and hypothesis texts in the same (uid-sorted) order."""
    labels = data.load_dev_labels()
    items = data.load_items("mnli").set_index("uid")
    rows = items.loc[labels["uid"]]
    return labels, rows["premise"].tolist(), rows["hypothesis"].tolist()


def load_model(name: str, revision: str | None = None):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, revision=revision, dtype=torch.float32).cuda()
    return tok, model


def logits_of(model, tok, prem: Sequence[str], hyp: Sequence[str], order: list[int], train_mode: bool = False,
              batch: int = 64) -> np.ndarray:
    """(N, 3) logits in (e, n, c) order. ``train_mode`` keeps dropout on (MC dropout)."""
    import torch

    model.train(train_mode)
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, len(prem), batch):
            enc = tok(list(prem[s:s + batch]), list(hyp[s:s + batch]), truncation=True,
                      max_length=FT["max_length"], padding=True, return_tensors="pt").to("cuda")
            out.append(model(**enc).logits.float().cpu().numpy())
    model.eval()
    return np.concatenate(out)[:, order]


def _record(name: str, config: dict[str, Any], P: np.ndarray, folds: np.ndarray, labels: pd.DataFrame,
            info: list[dict[str, Any]], seconds: float) -> None:
    """Write pred.parquet and info.json and append the registry row (same schema as the ladder runs)."""
    sha, dirty = registry.git_state()
    run_id = registry.make_run_id("E5", config, sha)
    if registry.find(run_id) is not None:
        print(f"skip {name}: {run_id} already in the registry")
        return
    Y = labels[data.LABEL_COLS].to_numpy()
    uids = labels["uid"].tolist()
    run_dir = paths.runs_dir() / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    rows = [{"uid": u, "repeat": r, "fold": int(folds[r, i]), "p_e": P[r, i, 0], "p_n": P[r, i, 1],
             "p_c": P[r, i, 2]} for r in range(P.shape[0]) for i, u in enumerate(uids)]
    pd.DataFrame(rows).to_parquet(run_dir / "pred.parquet", index=False)
    (run_dir / "info.json").write_text(json.dumps({"config": config, "folds": info}, indent=1, default=float),
                                       "utf-8")
    mets = crossfit.summarise(P, Y)
    registry.log_run({"run_id": run_id, "experiment_id": "E5", "name": name, "config": config,
                      "config_hash": registry.config_hash(config), "git_sha": sha, "dirty": dirty,
                      "input_hashes": {"model": config["model"], "revision": config.get("revision")},
                      "n_items": len(uids), "metrics": mets,
                      "pred_path": str((run_dir / "pred.parquet").relative_to(paths.artifacts())),
                      "seconds": round(seconds, 1)})
    print(f"{name:20s} {run_id}  JSD {mets['jsd2']:.5f}  votes {mets['votes_misplaced']:.2f}  "
          f"acc {mets['majority_acc']:.3f}", flush=True)


def _folds(labels: pd.DataFrame, fold_seeds: Sequence[int]) -> np.ndarray:
    uids = labels["uid"].tolist()
    prem = labels["premise_id"].astype(str).tolist()
    return np.stack([data.make_folds(uids, prem, 5, s) for s in fold_seeds])


def run_zeroshot(name: str, fold_seeds: Sequence[int]) -> None:
    """Variants (a), (a') and (b). Logits are cached in artifacts/encoder/zeroshot.npz."""
    import torch

    labels, prem, hyp = dev_inputs()
    Y = labels[data.LABEL_COLS].to_numpy()
    cache = out_dir() / "zeroshot.npz"
    t0 = time.time()
    if cache.is_file():
        z = np.load(cache)
        logits, mc, revision = z["logits"], z["mc_probs"], str(z["revision"])
    else:
        tok, model = load_model(name)
        order = label_order(model.config.id2label)
        revision = str(getattr(model.config, "_commit_hash", None))
        logits = logits_of(model, tok, prem, hyp, order)
        torch.manual_seed(0)
        mc = np.mean([readers.softmax(logits_of(model, tok, prem, hyp, order, train_mode=True))
                      for _ in range(MC_PASSES)], axis=0)
        out_dir().mkdir(parents=True, exist_ok=True)
        np.savez(cache, uid=np.asarray(labels["uid"], dtype=str), logits=logits, mc_probs=mc, revision=revision,
                 id2label=json.dumps(model.config.id2label))
    seconds = time.time() - t0
    folds = _folds(labels, fold_seeds)
    R = len(fold_seeds)
    base = {"model": name, "revision": revision, "max_length": FT["max_length"], "fold_seeds": list(fold_seeds)}
    P = np.repeat(readers.softmax(logits)[None], R, axis=0)
    _record("enc_zeroshot", {**base, "variant": "zeroshot"}, P, folds, labels, [], seconds)
    P = np.repeat((mc / mc.sum(1, keepdims=True))[None], R, axis=0)
    _record("enc_mcdropout", {**base, "variant": "mcdropout", "passes": MC_PASSES, "torch_seed": 0},
            P, folds, labels, [], seconds)
    logp = logits - np.log(np.exp(logits - logits.max(1, keepdims=True)).sum(1, keepdims=True)) \
        - logits.max(1, keepdims=True)
    uids = labels["uid"].tolist()
    prem_ids = labels["premise_id"].astype(str).tolist()
    P, f2, info = crossfit.oof([logp], Y, uids, prem_ids, crossfit.FitConfig(reader="temp"), fold_seeds)
    assert np.array_equal(f2, folds)
    _record("enc_temp", {**base, "variant": "temp"}, P, folds, labels, info, seconds)


def finetune_fold(name: str, prem: list[str], hyp: list[str], Y: np.ndarray, tr: np.ndarray, ho: np.ndarray,
                  groups: np.ndarray, seed: int, rec: dict[str, Any] | None = None,
                  revision: str | None = None) -> dict[str, Any]:
    """Soft-label fine-tuning on rows ``tr``; held-out predictions taken at the epoch with the lowest
    soft cross-entropy on a premise-grouped 15% stop slice of the training rows."""
    import torch
    from transformers import get_linear_schedule_with_warmup

    rec = rec or recipe()
    torch.manual_seed(seed)
    np.random.seed(seed)
    tok, model = load_model(name, revision)       # pinned to the locally cached revision
    revision = str(getattr(model.config, "_commit_hash", None))
    order = label_order(model.config.id2label)
    model.gradient_checkpointing_enable()
    model.roberta.embeddings.word_embeddings.weight.requires_grad_(False)   # saves ~0.6 GB of GPU memory
    tr_idx = np.flatnonzero(tr)
    stop_mask = readers.grouped_slice(groups[tr_idx], rec["stop_frac"], seed)
    fit_idx, stop_idx, ho_idx = tr_idx[~stop_mask], tr_idx[stop_mask], np.flatnonzero(ho)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=rec["lr"],
                            weight_decay=rec["weight_decay"])
    steps_per_epoch = int(np.ceil(len(fit_idx) / rec["batch_size"]))
    total = steps_per_epoch * rec["epochs"]
    sched = get_linear_schedule_with_warmup(opt, int(rec["warmup"] * total), total)
    perm_t = torch.tensor(order, device="cuda")
    rng = np.random.default_rng(seed)
    history = []
    best = None
    for epoch in range(rec["epochs"]):
        model.train()
        idx = fit_idx[rng.permutation(len(fit_idx))]
        for s in range(0, len(idx), rec["batch_size"]):
            b = idx[s:s + rec["batch_size"]]
            enc = tok([prem[i] for i in b], [hyp[i] for i in b], truncation=True, max_length=rec["max_length"],
                      padding=True, return_tensors="pt").to("cuda")
            y = torch.tensor(Y[b], dtype=torch.float32, device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**enc).logits.float()[:, perm_t]
            loss = -(y * torch.log_softmax(logits, dim=1)).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), rec["grad_clip"])
            opt.step()
            sched.step()
        p_stop = readers.softmax(logits_of(model, tok, [prem[i] for i in stop_idx], [hyp[i] for i in stop_idx], order))
        stop_ce = float(-(Y[stop_idx] * np.log(np.clip(p_stop, 1e-12, 1))).sum(1).mean())
        history.append(stop_ce)
        if best is None or stop_ce < best[0]:
            p_ho = readers.softmax(logits_of(model, tok, [prem[i] for i in ho_idx], [hyp[i] for i in ho_idx], order))
            best = (stop_ce, epoch, p_ho)
        print(f"    epoch {epoch}: stop CE {stop_ce:.4f}", flush=True)
    del model, opt
    torch.cuda.empty_cache()
    return {"P_ho": best[2], "best_epoch": best[1], "stop_ce": history, "n_fit": len(fit_idx),
            "n_stop": len(stop_idx), "recipe": rec, "revision": revision}


def finetune_parts(name: str, fold_seeds: Sequence[int], train_seeds: Sequence[int], rec: dict[str, Any],
                   train_missing: bool = True) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], pd.DataFrame]:
    """(R, N, 3) out-of-fold probabilities for one recipe, training any fold part that is not cached."""
    labels, prem, hyp = dev_inputs()
    Y = labels[data.LABEL_COLS].to_numpy()
    uids = np.asarray(labels["uid"], dtype=str)
    groups = labels["premise_id"].astype(str).to_numpy()
    folds = _folds(labels, fold_seeds)
    (out_dir() / "finetune_parts").mkdir(parents=True, exist_ok=True)
    revision = local_revision(name)
    P = np.zeros((len(fold_seeds), len(Y), 3))
    info = []
    for r, (fs, ts) in enumerate(zip(fold_seeds, train_seeds)):
        for f in range(5):
            ho = folds[r] == f
            part = part_path(name, rec, uids[ho], fs, ts, f)
            legacy = legacy_part_path(fs, ts, f)
            if part.is_file():
                p_ho, meta = load_part(part, uids[ho], revision)
            elif rec == recipe() and legacy.is_file():
                # the original lr 1e-5 run predates the recipe key; its uids are checked before use
                p_ho, meta = load_part(legacy, uids[ho], revision)
                meta = {**meta, "recipe": rec, "cached_as": legacy.name}
            elif train_missing:
                print(f"fine-tune lr {rec['lr']:g} repeat {r} (fold seed {fs}, seed {ts}) fold {f}", flush=True)
                t1 = time.time()
                res = finetune_fold(name, prem, hyp, Y, folds[r] != f, ho, groups, ts, rec, revision)
                p_ho = res.pop("P_ho")
                meta = {**res, "seconds": round(time.time() - t1, 1), "checkpoint_revision": revision,
                        "git_sha": registry.git_state()[0], "git_dirty": registry.git_state()[1]}
                np.savez(part, P_ho=p_ho, uid=uids[ho], meta=json.dumps(meta))
            else:
                raise FileNotFoundError(f"missing fold part {part.name} (lr {rec['lr']:g}); run finetune first")
            P[r, ho] = p_ho
            info.append({"seed": int(fs), "train_seed": int(ts), "fold": f, **meta})
    return P, folds, info, labels


def run_finetune(name: str, fold_seeds: Sequence[int], train_seeds: Sequence[int], lr: float | None = None) -> None:
    rec = recipe(lr)
    t0 = time.time()
    P, folds, info, labels = finetune_parts(name, fold_seeds, train_seeds, rec)
    config = {"model": name, "variant": "finetune", "fold_seeds": list(fold_seeds),
              "train_seeds": list(train_seeds), **rec}
    run_name = "enc_finetune" if rec == recipe() else f"enc_finetune_lr{rec['lr']:g}"
    _record(run_name, config, P, folds, labels, info, time.time() - t0)


def select_by_stop_ce(stop_ce: dict[float, list[float]]) -> float:
    """Learning rate with the lowest best-epoch stop-slice cross-entropy (ties: the first listed)."""
    return min(stop_ce, key=lambda lr: min(stop_ce[lr]))


def run_select(name: str, fold_seeds: Sequence[int], train_seeds: Sequence[int], lrs: Sequence[float]) -> None:
    """Per outer fold, keep the recipe with the lower training-side stop loss (no held-out information)."""
    t0 = time.time()
    per = {float(lr): finetune_parts(name, fold_seeds, train_seeds, recipe(lr), train_missing=False) for lr in lrs}
    first = per[float(lrs[0])]
    folds, labels = first[1], first[3]
    P = np.zeros_like(first[0])
    info = []
    cells = [(r, f) for r in range(len(fold_seeds)) for f in range(5)]
    for j, (r, f) in enumerate(cells):
        ho = folds[r] == f
        chosen = select_by_stop_ce({lr: per[lr][2][j]["stop_ce"] for lr in per})
        P[r, ho] = per[chosen][0][r, ho]
        info.append({"repeat": r, "fold": f, "chosen_lr": chosen,
                     "best_stop_ce": {str(lr): min(per[lr][2][j]["stop_ce"]) for lr in per}})
    rest = {k: v for k, v in FT.items() if k != "lr"}
    config = {"model": name, "variant": "finetune_select", "fold_seeds": list(fold_seeds),
              "train_seeds": list(train_seeds), "lrs": [float(x) for x in lrs],
              "rule": "per outer fold, lr with the lowest best-epoch stop-slice soft CE", **rest}
    _record("enc_finetune_select", config, P, folds, labels, info, time.time() - t0)
    picks = [i["chosen_lr"] for i in info]
    print("chosen lr per fold:", {lr: picks.count(lr) for lr in per})


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="roberta-large-mnli baselines (E5)")
    ap.add_argument("what", choices=["zeroshot", "finetune", "select"])
    ap.add_argument("--lr", type=float, default=None, help="fine-tune learning rate (default: FT['lr'])")
    ap.add_argument("--lrs", type=float, nargs="+", default=[1e-5, 3e-6], help="recipes compared by select")
    args = ap.parse_args(argv)
    cfg = paths.base_config()
    name = cfg["encoder"]["model"]
    fold_seeds = cfg["crossfit"]["fold_seeds"]
    if args.what == "zeroshot":
        run_zeroshot(name, fold_seeds)
    elif args.what == "finetune":
        run_finetune(name, fold_seeds, cfg["encoder"]["seeds"], args.lr)
    else:
        run_select(name, fold_seeds, cfg["encoder"]["seeds"], args.lrs)


if __name__ == "__main__":
    main()
