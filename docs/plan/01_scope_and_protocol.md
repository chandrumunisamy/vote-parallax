# 01 — Scope and protocol

Background and evidence: `audit/09_status_and_plan.md`, `audit/02_literature_map.md`, `audit/08_red_team_log.md`. This file overrides `README.md` and `CROWDPOOL_HANDOFF.md`, which contain withdrawn claims.
Tags: **[FILE]** · **[WEB]** · **[INFERENCE]** · **[JUDGMENT]**.

## 1. Objective

**Measure how much better we can predict the way 100 people split on a language-reasoning question as we read more from frozen LLMs: final answers, confidence in each label, the full next-token distribution, and internal states, from one to five models.**

## 2. Claims

**May claim (if the data support it):**
- C-a. At matched reader and data, rung X predicts human label distributions better than, worse than, or indistinguishably from rung Y, with an interval.
- C-b. How the gain changes with the number of models pooled and with a second prompt.
- C-c. Whether a reader trained on ChaosNLI-MNLI transfers to ChaosNLI-SNLI.
- C-d. Where a fine-tuned NLI encoder sits on the same items and metric.

Traceability: C-a rests on H1–H3 (confirmatory) and E1, E3, E9 (exploratory); C-b on H2 and E2, E6, E7 (exploratory); C-c on E8 (secondary, scored once); C-d on E5 (secondary). No other claim is licensed. Experiment IDs: `plan/02_experiment_matrix.md`.

**May not claim:**
- That using internal states for human judgment distributions is new: Human-Residual Steering did it in October 2026. [WEB: https://arxiv.org/html/2610.37868]
- That we ran the control that paper names; ours is a read-out comparison with no intervention. [FILE: audit/09_status_and_plan.md:19-21]
- That pooling final answers across LLMs is new: done with 32 judges. [WEB: https://arxiv.org/html/2609.21277]
- Any comparison of our numbers with published ones (different training data and items).
- "Consensus Trap", "CoT paradox", "17% from hidden states", "outputs hit a ceiling", "softmax flattens uncertainty", "attention pooling creates synergy". [FILE: audit/06_professor_brief.md:104-116]
- That the test labels were never seen in any form, or that the analysis was registered in advance. Exact status: **no model has been scored on the test split; aggregate descriptive statistics over all 1,599 items, including test items' human labels, were computed in Phase 1 and in the audit scripts.**

## 3. Data roles

| Set | Items | Role |
|---|---|---|
| MNLI development pool | 1,275 (legacy train 813 + stop 143 + validation 319) | all model fitting, selection and exploratory analysis, by cross-fitting |
| MNLI ICL exemplars | 3 | inside prompts only |
| MNLI test | 321 | scored once by `final_eval.py` |
| SNLI (all) | 1,514 | transfer target, scored once by `final_eval.py`; the legacy folder holds no SNLI file, so its labels have not been loaded by this project [FILE: README.md:60-66] [INFERENCE] |

**Why cross-fitting replaces the single validation split.** The 319 validation items were examined in four development rounds. [FILE: reports/final_pre_unblinding_decision_report.json → scientific_provenance_corrections.correction_5_historical_validation_reuse_disclosure] New readers are evaluated by 5-fold cross-fitting over all 1,275 development items, repeated 3 times, with folds **grouped by premise**. This quadruples the items behind each exploratory estimate and stops any one split from steering choices. Development-pool results remain exploratory. [JUDGMENT]

**Premise overlap.** About 15% of legacy validation and test premises also occur in training items (49 of 321 test premises). [FILE: audit/checks_output.txt:25] Handling: (i) grouped folds in development; (ii) premise-cluster bootstrap for every interval; (iii) on test, a pre-specified sensitivity analysis on the items whose premise does not occur in the development pool. Identifying those items uses premise text only, no labels.

## 4. Hypotheses

Metric, test and interval are defined in `plan/02_experiment_matrix.md` §2. Δ = mean per-item JS divergence of the first-named reader minus the second; Δ > 0 means the second is better. Primary reader: the matched linear reader (R-LIN), five models pooled, prompt A, fitted on all 1,275 development items.

**Confirmatory family (scored once on MNLI test, n = 321):**

| ID | Comparison | Expectation | 
|---|---|---|
| **H1** | label confidences (rung 2) vs last-layer state (rung 4) | rung 4 better |
| **H2** | label confidences from two prompts (rung 2, A+C) vs last-layer state from prompt A (rung 4) | uncertain |
| **H3** | full next-token distribution (rung 3) vs last-layer state (rung 4) | no practical difference |

**Decision: all three tests are two-sided at α = 0.05, Holm-adjusted over the family of three.** Reasons: a reversal is a meaningful result we commit to reporting; H3's expected outcome is a null, for which a one-sided test is meaningless; the development data were reused, so the conservative choice is warranted; the cost is small (minimum detectable effect 0.0046 instead of 0.0041 bits, §5). The legacy test script uses one-sided tests and is superseded. [FILE: run_test_evaluation_v2.py:473-475] [JUDGMENT]

**Equivalence (H3, and any null):** two one-sided tests at α = 0.05 against a margin of **±0.004 bits**, i.e. the 90% interval must lie inside the margin. The margin is about the sampling noise of 100 annotators (0.0037 bits) and about one vote in a hundred. [FILE: audit/checks_output.txt:10] [JUDGMENT] The supervisor may change it before the lock, not after.

**Outcomes.** Support: Holm-adjusted p < 0.05 in the expected direction. Reversal: adjusted p < 0.05 in the other direction. Equivalent: 90% interval inside ±0.004. Otherwise: inconclusive, report the interval.

**Secondary, fixed in advance, reported without confirmatory status:** rung 1 vs rung 2; best middle layer (chosen on the development pool) vs last layer; R-MLP versions of H1–H3; legacy frozen checkpoints `tf_only_mlp_capacity_A` vs `attn_pool_answer_only_A`; H1–H3 on SNLI by transfer; fine-tuned encoder vs rung 4; test items with unseen premises only; items with `header_found` only.

**Exploratory (development pool only):** panel-size curves, pooling methods, layer profiles, PCA dimension, all ablations in `02_experiment_matrix.md`.

## 5. Power and precision

Per-item differences between two readers had standard deviation ≈ 0.030 bits for the legacy H1 pair and ≈ 0.033 for the two-prompt pair (from the validation intervals). [FILE: audit/checks2_output.txt:58, 64] [INFERENCE] New readers may differ; T13 recomputes this table from development-pool data before the lock.

| Sample | SE of Δ | Detectable at 80% power, two-sided 0.05 | Can show equivalence within ±0.004 only if \|Δ̂\| is below |
|---|---|---|---|
| Legacy validation, n = 319 | 0.0017 | 0.0046 bits | 0.0013 |
| MNLI test, n = 321 | 0.0017 | 0.0046 bits (0.0053 at the first Holm step) | 0.0013 |
| Development pool, cross-fitted, n = 1,275 | 0.0008 | 0.0023 bits | 0.0026 |
| SNLI transfer, n = 1,514 | 0.0008 | 0.0022 bits | 0.0027 |

Reading: the test split can confirm an effect the size of the validation estimate for H1 (0.0048) with roughly 80% power, cannot reliably detect H2's validation estimate (0.0030), and can establish "no practical difference" only if the estimate is almost exactly zero. The development pool and SNLI are twice as precise. The test result is therefore reported together with the cross-fitted estimate, never alone. [INFERENCE]

## 6. Multiple comparisons

Holm over {H1, H2, H3}. Secondary results: raw p-values and intervals, labelled secondary. Exploratory grids: intervals only, no significance language.

## 7. The single unblinding

1. All readers, baselines, preprocessing and analysis code are frozen; every frozen file is hashed into `protocol/LOCKED_PROTOCOL.json`.
2. Gates G0–G4 (`plan/05_execution_plan.md`) are passed and independent verification V01–V03 agrees.
3. The student and the supervisor sign `protocol/LOCKED_PROTOCOL.md` (name, date, git commit).
4. `python -m ladder.final_eval --protocol protocol/LOCKED_PROTOCOL.json` runs once. It writes `LOCK_CONSUMED` **before** reading any label, refuses to run if that file exists, and scores MNLI test and SNLI in the same run.
5. Nothing is retrained afterwards. Later analyses of SNLI labels are labelled post-hoc.

## 8. Draft of `protocol/LOCKED_PROTOCOL.md`

```
LOCKED PROTOCOL — information ladder
Git commit: <sha>        Date: <date>
Status of labels: no model has been scored on the MNLI test split or on any SNLI item.
  Aggregate descriptive statistics over all 1,599 MNLI items, including test items'
  human labels, were computed in Phase 1 and in the audit scripts.
Frozen artifacts (sha256): features manifest, preprocessing, readers R-LIN and R-MLP
  for rungs 1-5, encoder baseline, legacy checkpoints, analysis code.
Metric: mean per-item base-2 Jensen-Shannon divergence.
Confirmatory tests on MNLI test (n=321), two-sided, alpha 0.05, Holm over three:
  H1 rung2 vs rung4;  H2 rung2(A+C) vs rung4(A);  H3 rung3 vs rung4.
Equivalence margin: +/-0.004 bits (TOST, alpha 0.05).
Test: paired sign-flip permutation, 20,000 flips, seed 2026.
Interval: premise-cluster bootstrap, 10,000 resamples, seed 2026.
Secondary analyses: <list from 01 section 4>.
Sensitivity: unseen-premise items; header_found items.
Rule: final_eval runs once; no retraining after; every result is reported.
Signed (student): ________    Signed (supervisor): ________
```
