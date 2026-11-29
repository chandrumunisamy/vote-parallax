# 03 — Architecture

Implements `plan/02_experiment_matrix.md` under the rules of `plan/01_scope_and_protocol.md`. Pseudocode appears only where the logic is subtle. Tags: **[FILE]** · **[WEB]** · **[INFERENCE]** · **[JUDGMENT]**.

## 1. Locations

| Name | Path | Rule |
|---|---|---|
| `LEGACY_ROOT` | `%USERPROFILE%\OneDrive\Desktop\crowdpool` | read-only; never edited |
| `LADDER_ROOT` | `%USERPROFILE%\FINAL_YEAR\ladder` (new git repository, **outside OneDrive**) | all new code |
| `ARTIFACTS` | `LADDER_ROOT\artifacts` (git-ignored, ~25 GB) | features, runs, frozen models |
| `VAULT` | `LADDER_ROOT\vault` (git-ignored) | encrypted test and SNLI labels |

Outside OneDrive because syncing 22 GB of arrays and a `.git` folder causes file locks and partial files. [JUDGMENT]

## 2. Repository layout

```
ladder/
  pyproject.toml  requirements.lock  README.md  Makefile
  configs/base.yaml  configs/experiments/E1.yaml ... X9.yaml
  protocol/                     # LOCKED_PROTOCOL.md/.json, written at the lock
  ladder/
    paths.py        # every path, from env + base.yaml
    guard.py        # the only code that can open the vault
    build_inputs.py # one-time: raw ChaosNLI -> label-free items, dev labels, vault
    data.py         # items, dev labels, premise ids, folds
    features.py     # v3 chunks -> memory-mapped arrays
    preprocess.py   # standardise, clip, dual PCA
    readers.py      # R-LIN, R-MLP
    metrics.py      # jsd2, js_distance, votes_misplaced, soft_ce, entropy_corr
    stats.py        # sign-flip test, cluster bootstrap, Holm, TOST
    crossfit.py     # grouped repeated K-fold -> out-of-fold predictions
    registry.py     # append-only results registry
    experiments/    # e1_ladder.py ... thin: config -> crossfit -> registry
    extract/        # T01
    baselines/encoder.py
    report.py       # tables and figures from the registry only
    final_eval.py   # the single script allowed to score test and SNLI
  verify/           # independent re-derivations; must not import ladder.metrics/stats
  tests/  kaggle/  docs/
  artifacts/ inputs/ features_v3/{model}/{dataset}_{cond}/chunk_XXX.npz
             folds/ runs/{run_id}/ frozen/ registry.jsonl MANIFEST.json
  vault/     labels_mnli_test.enc  labels_snli.enc
```

## 3. Data flow

```
raw ChaosNLI jsonl --build_inputs--> items_{mnli,snli}.jsonl (no labels) --> Kaggle --> features_v3
                               \--> labels_dev.parquet (1,275 + 3 exemplars)
                               \--> vault/*.enc (key shown once, handed to the supervisor)
features_v3 + labels_dev --> preprocess (per training fold) --> reader --> out-of-fold predictions
predictions --> metrics --> stats --> registry.jsonl --> report
frozen models + vault --final_eval (once)--> final/ results
```

## 4. Interfaces

```python
# data.py
load_items(dataset: str) -> pd.DataFrame            # uid, premise, hypothesis, premise_id
load_dev_labels() -> pd.DataFrame                   # uid, y_e, y_n, y_c ; dev pool only
make_folds(uids, premise_ids, n_splits=5, seed=11) -> np.ndarray   # fold id per item

# features.py
load(model, dataset, cond, key, uids=None) -> np.ndarray           # memory-mapped, uid-aligned
rung_block(rung, model, dataset, cond, layer=None) -> np.ndarray   # (N, D) float32

# preprocess.py
fit(X_train, k=64) -> Prep ;  transform(prep, X) -> np.ndarray

# readers.py
fit_lin(X, Y, lam) -> LinReader ;  fit_mlp(X, Y, seed, groups) -> MlpReader
predict(reader, X) -> np.ndarray                    # (N, 3), rows sum to 1

# crossfit.py
run(spec: ExperimentSpec) -> RunResult              # oof predictions for every repeat

# metrics.py / stats.py
jsd2(P, Y) -> np.ndarray                            # per item
paired(d, cluster_ids, B=20000, n_boot=10000, seed=2026) -> dict   # delta, ci95, ci90, p
holm(p: dict) -> dict ;  tost(ci90, margin=0.004) -> bool

# registry.py
log_run(run_id, config, git_sha, input_hashes, metrics, pred_path) -> None
```

**Schemas.**
- Feature chunk: arrays of `plan/00_extraction_spec.md` §1. `MANIFEST.json`: path, sha256, shape, dtype for every chunk.
- Predictions (`runs/{run_id}/pred.parquet`): `uid, repeat, fold, p_e, p_n, p_c`.
- Registry row: `run_id, experiment_id, config_hash, git_sha, dirty, input_hashes, n_items, metric means, created_at`.
- `ExperimentSpec` (YAML): `experiment_id, rungs, panel, conds, reader, k, layer, fold_seeds, notes`.

`run_id = {experiment_id}-{config_hash[:8]}-{git_sha[:8]}`. A run from a dirty tree is logged with `dirty: true` and can never be cited in the report.

## 5. Subtle logic

**Cross-fitting (no information from held-out items).**
```
for seed in (11, 22, 33):
    fold = make_folds(uids, premise_ids, 5, seed)        # all items of a premise share a fold
    for f in 0..4:
        tr, ho = fold != f, fold == f
        lam = argmin over grid of inner grouped 4-fold loss on tr only
        blocks = [transform(fit(Xm[tr]), Xm) for each model m]   # fit on tr only
        reader = fit_lin(concat(blocks)[tr], Y[tr], lam)
        oof[seed, ho] = predict(reader, concat(blocks)[ho])
```

**Dual PCA (n ≪ D, deterministic).**
```
Z  = clip((X - mu) / (sd + 1e-6), -10, 10)     # mu, sd from training rows
Zc = Z - Z.mean(0)
w, U = eigh(Zc @ Zc.T)                          # n x n
take the k largest; flip each column of U so its largest-magnitude entry is positive
components = (Zc.T @ U_k) / sqrt(w_k)           # D x k
transform(X_new) = (clip((X_new - mu)/(sd+1e-6), -10, 10) - Z.mean(0)) @ components
```

**The test lock (`guard.open_vault`).**
```
require calling module == "ladder.final_eval"
require env LADDER_UNBLIND == "I-UNDERSTAND-THIS-RUNS-ONCE"
require git tree clean and HEAD == protocol.commit
require sha256 of every frozen artifact == protocol value
require LOCK_CONSUMED does not exist
create LOCK_CONSUMED exclusively (time, commit, protocol hash); flush to disk   # BEFORE any label is read
key = getpass()                                  # typed by the key holder
return decrypt(vault files)
```
Static enforcement, run in every test session: an AST scan fails if any file other than `guard.py` and `final_eval.py` mentions the vault, or any file other than `build_inputs.py` mentions `label_counter`, `label_dist` or `majority_label`. `load_dev_labels` asserts that no returned uid is a test uid.

**Honest limit.** ChaosNLI is public, so no lock can make looking impossible. This one prevents accidents and makes any breach visible in the lock file and git history. [WEB: https://github.com/easonnie/ChaosNLI] [JUDGMENT]

## 6. Reproducibility

- `git init` in T02; one commit per task; tags `gate-G0` … `locked`.
- Python 3.12; `requirements.lock` with exact versions from a fresh virtual environment; the Kaggle notebook prints its own versions into `model_meta.json`.
- Every random choice takes an explicit seed from the config.
- `artifacts/frozen/` holds final readers and preprocessing; files are made read-only and their sha256 goes into the protocol.
- `make reproduce` rebuilds every table from features and dev labels.

## 7. Independent verification (`verify/`)

Written by a different worker session than the code they check, using only numpy/scipy/pandas and the raw files.

| Script | Re-derives |
|---|---|
| `v01_gate_g0.py` | gate G0 numbers from raw v3 chunks and the legacy cache |
| `v02_metrics.py` | JSD via `scipy.spatial.distance.jensenshannon(p, q, base=2)**2`, compared with `ladder.metrics` on 1,000 random pairs |
| `v03_headline.py` | every headline Δ, interval and p-value from `pred.parquet` and `labels_dev.parquet` |
| `v04_final.py` | after E11: test and SNLI numbers from the prediction and revealed-label files written by `final_eval` |

A result enters the report only if the verification agrees to 1e-6 for means and 0.002 for p-values.
