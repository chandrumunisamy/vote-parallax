# plan/STATUS.md

Written by the architect session on 16 Nov 2026. Three lines per file.

## 00_extraction_spec.md + T01_extraction_script.md — DONE
1. One Kaggle pass per model saves final answers, label confidences, the full next-token distribution, all-layer answer-position states and the legacy vectors, for MNLI and SNLI under both prompts; about 22 GB in total.
2. Legacy settings are tabulated with file and line; six mismatches are flagged, the main one being that the original driver script and the generated texts are missing from the folder (task T00 recovers them).
3. Gate G0 compares 48 dev items per model with the legacy cache before the full pass; all ladder experiments use only the new features, so a soft failure does not block the work.

## 01_scope_and_protocol.md — DONE
1. Three confirmatory tests on MNLI test (H1 confidence vs last-layer state; H2 two-prompt confidence vs state; H3 full distribution vs state), all two-sided, Holm over three, equivalence margin ±0.004 bits.
2. Development moves from the reused 319-item split to premise-grouped cross-fitting over 1,275 items; SNLI labels are scored once together with MNLI test.
3. Power table: test n=321 detects about 0.0046 bits; the cross-fitted pool and SNLI about 0.0023. Draft locked-protocol text included.

## 02_experiment_matrix.md — DONE
1. Five rungs, one preprocessing pipeline, two matched readers (linear primary, small MLP for robustness); exact metric, permutation and cluster-bootstrap definitions.
2. Experiments E0–E11 and ablations X1–X9 cover the two-prompt control, the full-distribution rung, layers, encoder baseline, panel size, pooling, transfer.
3. Gate G2 switches the primary reader to the MLP if the linear reader is more than 0.002 bits worse than the legacy model.

## 03_architecture.md — DONE
1. New repository outside OneDrive; legacy folder read-only; modules, signatures, schemas, run-id and registry rules defined.
2. Test and SNLI labels live encrypted in a vault that only `final_eval.py` can open, behind a single-use lock written before any label is read; an AST test forbids other access.
3. Four independent verification scripts re-derive gate, metric, headline and final numbers from raw files.

## 04_tasks.md — DONE
1. Cards T00–T20 plus V01–V04, each with goal, outputs, acceptance tests, size, worker model, location, dependencies and experiment IDs.
2. Opus is assigned to T01, T03, T07, T08, T16 and V03; everything else is Sonnet or done by the student from a guide.
3. Tasks tagged [VERIFY]: T01/T04 (by V01), T03 and T16 (Opus review), T07 (V02), T10 (V03).

## 05_execution_plan.md — DONE
1. The full scope cannot finish in one day: about 21–34 wall-clock hours of pipeline plus the supervisor's sign-off; realistic minimum 2–3 days.
2. Bottleneck is Kaggle GPU time for prompt-C generation (12-hour sessions, 30 hours per week verified; concurrency unverified); worker-session windows are second.
3. Nine ways to cut wall-clock time without cutting scope, six result-based gates, and branches for the supervisor's decisions.

## 06_decisions_and_risks.md — DONE
1. Sixteen decisions with rejected alternatives (one extraction pass, linear primary reader, cross-fitting, two-sided tests, vault and lock, SNLI kept for a single scoring).
2. Thirteen risks with mitigations; the largest are quota-bound extraction, an unrecoverable legacy driver, and worker output that looks right but is wrong.
3. Workers append rows; they do not rewrite existing ones.

## CLAUDE.worker.md — DONE
1. Standing rules for worker sessions: read order, hard prohibitions, conventions, report format.
2. Prohibitions cover test and SNLI labels, legacy files, frozen artifacts, withdrawn claims, and changing any hypothesis or threshold.
3. T02 copies this file to the new repository as `CLAUDE.md`.

## 07_learning_path.md — DONE
1. Four phases, each with five concepts, the reasons for its design decisions in plain English, and three questions to answer before moving on.
2. Written for the student who will run and defend the work.
3. Points to `audit/09_status_and_plan.md` for the plain-language background.

## 08_review_checklist.md — DONE
1. Student checklist after every task; Opus reviewer checklist for the five [VERIFY] tasks with task-specific re-derivations.
2. Rule zero: numbers are checked against raw files, not the worker's summary.
3. Separate lists for before the lock and after the final evaluation.

## 09_portfolio_layer.md — DONE (optional)
1. Repository polish, CI, tags, and a small demo on precomputed development-item predictions.
2. No data redistribution (non-commercial licence) and no live model.
3. Starts only after the final evaluation.

## Consistency pass — DONE
1. Every task card carries experiment IDs; every licensed claim maps to H1–H3 or a named experiment (`01` §2).
2. Cited legacy line numbers were checked against the files read; audit line references were spot-checked and one corrected.
3. Known deviation: the package is about 12,800 words by `wc -w` (tables inflate the count), above the 8,000-word target.
