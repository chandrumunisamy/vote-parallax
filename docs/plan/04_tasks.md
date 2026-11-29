# 04 — Task cards

**Every worker session starts by reading `plan/CLAUDE.worker.md` and the card's listed inputs.** Workers have no memory of other sessions. Paths: `LEGACY_ROOT`, `LADDER_ROOT`, `ARTIFACTS`, `VAULT` as in `plan/03_architecture.md` §1.

**Never touch, in any task unless the card says otherwise:** anything under `LEGACY_ROOT`; `vault/`; `ladder/guard.py`; `ladder/final_eval.py`; `protocol/`; `artifacts/frozen/`.

Size: S ≈ under 1 hour of worker time, M ≈ 1–2 hours, L ≈ 3 hours or more. **[VERIFY]** = the result must be re-derived by a different session before it is trusted. Experiment IDs refer to `plan/02_experiment_matrix.md`.

---

### T00 — Recover the legacy extraction driver and generated texts · E0
- **Goal / why:** find the script that called `Runner.generate` and `tf_and_states`, and the `gen/*.jsonl` files; without them prompt-C prefixes cannot be reproduced exactly (spec M1, M2).
- **Inputs:** `%USERPROFILE%\FINAL_YEAR\consensustrap_v2`, the student's Kaggle notebook versions and outputs.
- **Outputs:** `artifacts/legacy_recovered/` (copies only), `docs/T00_report.md` stating found / not found for: driver, `gen/`, `pca_manifest.json`, `ctv2/agg_cache/`, any `final_test_evaluation_report.json` (its existence would mean a model was scored on test; report it, do not open it).
- **Steps:** search by file name and by the strings `tf_and_states(` and `split_at_header(`; copy; summarise how the prefix was built for prompts A and C and how `label_idx` was set.
- **Acceptance:** report lists each item with path or "not found"; no file was modified in place.
- **Size S · Sonnet · laptop · deps: none.**

### T01 — Extraction script · E0 · [VERIFY by V01]
See `plan/T01_extraction_script.md`. **Size L · Opus high · laptop then Kaggle · deps: T00, T02, T03.**

### T02 — Create the repository and pinned environment · infrastructure for E0–E11
- **Goal / why:** a clean, reviewable home for all new code.
- **Outputs:** `LADDER_ROOT` with `git init`, the layout of `03_architecture.md` §2 (empty modules with docstrings), `.gitignore` (artifacts, vault), virtual environment, `requirements.lock`, `ladder/paths.py`, `configs/base.yaml`, `Makefile` targets `test`, `reproduce`; copy `plan/` into `docs/plan/` and `plan/CLAUDE.worker.md` to `CLAUDE.md`.
- **Acceptance:** `pytest` runs (0 tests is fine); `python -c "import ladder.paths"` works; `git status` clean after the first commit.
- **Size S · Sonnet · laptop · deps: none.**

### T03 — Label-free inputs, dev labels, vault and guard · E11 · [VERIFY by Opus review]
- **Goal / why:** after this task no code except `final_eval.py` can reach MNLI test labels or any SNLI label.
- **Inputs:** `LEGACY_ROOT/data/chaosNLI_mnli_m.jsonl`, `locked_data_splits.json`, `icl_exemplars.json`; ChaosNLI SNLI file via the downloader in the ChaosNLI repository (do not commit data; licence is non-commercial).
- **Outputs:** `ladder/build_inputs.py`, `ladder/guard.py`, `artifacts/inputs/items_{mnli,snli}.jsonl` (uid, premise, hypothesis, premise_id), `artifacts/inputs/labels_dev.parquet` (1,275 dev items + 3 exemplars), `vault/labels_mnli_test.enc`, `vault/labels_snli.enc`, `tests/test_guard_static.py`, `tests/test_guard_runtime.py`.
- **Steps:** implement `03_architecture.md` §5 lock exactly; `build_inputs` streams the raw files and never computes or prints any statistic of labels; the encryption key is printed once for the student to hand to the supervisor; delete the downloaded SNLI raw file after encrypting.
- **Acceptance:** static AST test passes; `load_dev_labels()` returns 1,275 rows with no test uid; calling `guard.open_vault` from a test raises; a dry-run flag exercises every lock condition with a dummy vault; `items_*.jsonl` contain no label fields.
- **Size M · Opus high · laptop · deps: T02.**

### T04 — Kaggle pilot and gate G0 · E0 · [VERIFY by V01]
- **Goal / why:** prove the script reproduces legacy features and measure seconds per item before spending quota.
- **Steps (student, following `kaggle/README_kaggle.md`):** upload `artifacts/inputs` and the code as a private Kaggle dataset; attach the same model inputs as `LEGACY_ROOT/ct_config.py:55-84`; run the G0 pilot for all five models; download `gate_g0_*.json` and the 48-item chunks; read the weekly quota and concurrent-session allowance from the Kaggle account page and write them into `docs/kaggle_limits.md`.
- **Acceptance:** five gate files exist; each states PASS, SOFT-FAIL or HARD-FAIL per spec §5; seconds per item for A and C recorded; `plan/05_execution_plan.md` §3 table updated with measured numbers.
- **Size S (worker help) · Sonnet · Kaggle · deps: T01, T03.**

### T05 — Full extraction runs · E0
- **Steps (student):** launch one notebook per model with Save & Run All, as many in parallel as the account allows; resume by attaching the previous output; download outputs to `artifacts/features_v3/`.
- **Acceptance:** `DONE.json` for all 20 jobs; G1 assertions passed in logs.
- **Size S per model · student · Kaggle · deps: T04 not HARD-FAIL.**

### T06 — Feature loader and manifest · E1–E9
- **Outputs:** `ladder/features.py`, `artifacts/MANIFEST.json`, `tests/test_features.py`.
- **Steps:** validate every chunk against `ladder/extract/schema.py`; uid alignment across models; memory-map; `rung_block` for R1–R5. Develop against the legacy cache first (adapter for legacy key names) so later tasks need not wait for T05.
- **Acceptance:** shapes and finiteness tests pass on legacy cache and on the 48-item pilot chunks; manifest hashes reproducible.
- **Size M · Sonnet · laptop · deps: T02 (legacy adapter), T04 (v3).**

### T07 — Data, metrics and statistics · all experiments · [VERIFY by V02]
- **Outputs:** `ladder/data.py`, `metrics.py`, `stats.py`, tests.
- **Steps:** implement `02_experiment_matrix.md` §2 exactly; grouped folds; sign-flip test; premise-cluster bootstrap; Holm; TOST.
- **Acceptance:** JSD of identical rows = 0, of disjoint one-hots = 1; reproduces `audit/checks2_output.txt` lines 57–59 (Δ = +0.00480, interval [0.00157, 0.00803]) from the legacy per-item losses in `LEGACY_ROOT/reports/pretest_controls_report.json`; no premise spans two folds.
- **Size M · Opus medium · laptop · deps: T02, T03.**

### T08 — Preprocessing and readers · E1, E9
- **Outputs:** `ladder/preprocess.py`, `readers.py`, tests.
- **Steps:** dual PCA per `03_architecture.md` §5; R-LIN and R-MLP per `02` §1.
- **Acceptance:** dual PCA equals `sklearn.decomposition.PCA(svd_solver="full")` projections up to sign on a 200×500 random matrix; R-LIN on the legacy 25 output features reaches 0.047 ± 0.001 on legacy validation (compare `audit/checks_output.txt:17`); identical results on two runs.
- **Size M · Opus medium · laptop · deps: T07.**

### T09 — Cross-fitting runner and registry · E1–E9
- **Outputs:** `ladder/crossfit.py`, `registry.py`, `ladder/experiments/run.py` (config → run), per-fold block cache.
- **Acceptance:** leakage test: adding a feature equal to the target for held-out rows only does not change out-of-fold loss; registry row written with config hash and git sha; rerun gives identical predictions.
- **Size M · Sonnet · laptop · deps: T06, T07, T08.**

### T10 — Run E1, E2 and controls X5, X6, X9; gate G2 · [VERIFY by V03]
- **Outputs:** runs in the registry; `docs/results_E1_E2.md` with tables copied from the registry.
- **Acceptance:** X5 within 0.005 of the constant baseline; X6 reproduces vote-share and mean-confidence references; G2 decision stated with numbers.
- **Size M · Sonnet · laptop · deps: T05, T09.** (X9 can run before T05.)

### T11 — Run E3, E4, X2, X7
- **Acceptance:** the `unembed · h_last` check reports maximum absolute difference to `next_logp`; layer profile table for 5 models; best layer chosen by rule "lowest pooled dev-pool loss among relative depths".
- **Size M · Sonnet · laptop · deps: T10.**

### T12 — Run E6 and E7
- **Acceptance:** 31-subset table per rung; k\* reported with interval; four pooling methods compared.
- **Size M · Sonnet · laptop · deps: T10.**

### T13 — Run E9, X1, X3, X8; recompute the power table
- **Outputs:** `docs/power_recomputed.md` replacing `01_scope_and_protocol.md` §5 numbers with standard deviations of the new readers.
- **Size M · Sonnet · laptop · deps: T10.**

### T14 — Fine-tuned NLI encoder baseline · E5
- **Steps:** read the label order from the model's `id2label`; variants (a), (b), (c) of `02` §3; same folds as T09; laptop GPU (8 GB) with mixed precision.
- **Acceptance:** variant (a) accuracy against majority label on dev pool is far above chance; predictions written in the standard parquet schema.
- **Size M · Sonnet · laptop GPU · deps: T07, T09.** Independent of extraction.

### T15 — Report builder · presents E1–E9, X1–X9
- **Outputs:** `ladder/report.py`; tables and the ladder figure built only from the registry and prediction files.
- **Acceptance:** every number in `docs/report_dev.md` carries a `run_id`; deleting the registry makes the build fail.
- **Size M · Sonnet · laptop · deps: T10–T14.**

### V01, V02, V03 — Independent verification (separate sessions) · checks E0, all metrics, E1–E9
- **V01:** `verify/v01_gate_g0.py` recomputes gate G0 from raw chunks. **S · Sonnet · deps: T04.**
- **V02:** `verify/v02_metrics.py` per `03_architecture.md` §7. **S · Sonnet · deps: T07.**
- **V03:** `verify/v03_headline.py` re-derives every headline Δ, interval and p from prediction files and dev labels without importing `ladder.metrics` or `ladder.stats`. **M · Opus medium · deps: T10–T13.**
- **Acceptance (all):** agreement within the tolerances of `03` §7, or a written discrepancy report.

### T16 — Freeze, protocol file and `final_eval.py` · E11, E8 · [VERIFY by Opus review]
- **May touch:** `ladder/final_eval.py`, `protocol/`, `artifacts/frozen/`.
- **Steps:** fit final models on all 1,275 dev items; hash and write-protect them; write `LOCKED_PROTOCOL.json/.md` from `01` §8; `final_eval` scores H1–H3, the secondary analyses of `01` §4 (including the unseen-premise subset X4 and the `header_found` subset X3) and SNLI transfer, and writes predictions plus revealed labels for V04.
- **Acceptance:** dry run on a dummy vault passes end to end; second dry run is refused by the lock; protocol hashes match files.
- **Size M · Opus high · laptop · deps: T10–T15, V01–V03, gates G0–G4.**

### T17 — Final evaluation (once) and V04 · E11, E8
- **Steps:** student and supervisor sign; key holder types the key; run once; a different session runs `verify/v04_final.py`.
- **Size S · student + Sonnet for V04 · laptop · deps: T16 and signatures.**

### T18 — Post-hoc SNLI analyses · E8
- **Steps:** SNLI in-domain cross-fitting and SNLI→MNLI, labelled post-hoc.
- **Size S · Sonnet · laptop · deps: T17.**

### T19 — Conditional: AmbiK branch · E10
- Only if the supervisor chooses it. Starts with a prior-art read and the bag-of-words control; stop rule in `05_execution_plan.md` §5.
- **Size L · Opus high · Kaggle + laptop · deps: T17.**

### T20 — Optional: portfolio layer
See `plan/09_portfolio_layer.md`. **Size M · Sonnet · deps: T17.**
