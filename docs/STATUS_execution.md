# Execution status

Updated 29 Nov 2026. Task ids: `docs/plan/04_tasks.md`. One line per task; details in `docs/reports/`.

Post-review-2 work (28-29 Nov, branch `astra-resume-upgrades`), from the external review in
an external code review (not included in this copy); all exploratory, development pool only:

| Item | State | Note |
|---|---|---|
| V03 headline verifier | done | `verify/v03_headline.py` (no `ladder` imports): coverage, premise-in-one-fold, registry metric, documented Delta/CI/p, premise-level sign flip, all-parsed subset; all pass, `docs/verify_v03.md` |
| Gain decomposition | done | exact chain-rule split of JSD into top-label share + minority split (`metrics.jsd2_plurality_split`), `docs/results_dev.md` §9 |
| X10 width / scaling control | done | L3 at k = 3/16/64 per model, whitened or not, preprocessing refitted inside inner lam splits; block cache key now includes clip, eps, whitening and a content digest; `docs/results_dev.md` §10 |
| E5 learning-rate check | done | fold cache keyed by recipe + held-out uids (an lr change could silently reuse old parts before). lr 3e-6: 0.0529 (worse than 0.0477 at 1e-5); per-fold choice by training-side stop loss keeps 1e-5 in 13 of 15 folds (0.0485). `docs/results_dev.md` §4b |
| RS router sensitivity | done | disjoint reference votes and one item per premise; `docs/results_router_sensitivity.md` |
| Report and slide 6 | corrected | L2 sums whole label words (2-5 tokens), so it is not a projection of L3; parse fallback (76 items) stated; AI-use statement rewritten (students to confirm). Report rebuilt, 6 pages; deck .pptx and .pdf rebuilt 29 Nov (pptx skill theme script, PDF via PowerPoint) |

| Task | State | Commit | Note |
|---|---|---|---|
| T02 repository and environment | done | 6abcb80 | Python 3.12 venv, `requirements.lock`; torch added later (T08/T14) |
| T00 legacy driver and texts | done | 732685c | Driver found (Kaggle notebook + `run_e0/e1/e2.py`); prompt-C texts downloaded by the student 19 Nov (5 x 1,599 rows); test-split exposure recorded in `docs/review_log.md` (student: never run). `docs/T00_report.md` |
| T03 inputs, dev labels, guard | done, review pending | 3e76f4a | Seal step awaits the student; [VERIFY] Opus review not yet done |
| T07 data, metrics, statistics | done, V02 pending | 3392d75 | Reproduces audit H1: Δ +0.00480, CI [+0.00157, +0.00803] |
| T01 extraction script | done on laptop; independent review done (verdict: OK to run the pilot), fixes applied | see git log | 125 tests pass on a tiny CPU model; not yet run on a real model or GPU. Review: `docs/reviews/T01_review_report.md`; response: `docs/reviews/T01_review_response.md`. Student: `kaggle/README_kaggle.md` (pilot first; three datasets). V01 still pending until pilot chunks exist |
| T06 feature loader (legacy adapter) | done on legacy cache; v3 branch untested | d2a9f06 | `docs/reports/T06_report.md` |
| T08 preprocessing and readers | done | 86cbe9e | R-LIN reproduces audit val JSD 0.04723; `docs/reports/T08_report.md` |
| T09 cross-fitting runner, registry | done | f0aca2b, d0d3f21, 6925d6c | 160 clean registry rows on legacy features (E1, E2, E6, E9, X1, X5, X6, X7, X9, S1); `docs/results_dev.md`, `docs/reports/T09_report.md` |
| T14 encoder baseline (E5) | done | a53ab88 | roberta-large-mnli zero-shot / MC dropout / temperature / soft-label fine-tune on laptop GPU; `docs/reports/T14_report.md` |
| RT disagreement router (review-2) | done | 7ec173d, 2182893 | run `RT-785a7a35-7ec173d9`; APS label sets calibrated inside folds, detection AUROC, budget simulation; `docs/results_router.md`, `docs/reports/RT_report.md`. Routing uses the exclusive APS score, not brief eq. (10) as written (reason in the report) |
| Explorer (review-2) | done | 2182893 | `python -m ladder.explorer` -> `artifacts/explorer/index.html` (offline, not committed: contains ChaosNLI text) |
| IA inter-annotator agreement (review-2) | done | d1fa9ea | run `IA-0c85bdd7-d1fa9ea3`: Fleiss kappa of the 100 annotators, Spearman of predicted vs measured per-item agreement per reading, the 5 LLMs as annotators; `docs/results_iaa.md` |
| Review-2 report | submission version 23 Nov | see git log | `docs/review2/report/report_review2.pdf` (6 pages: mid-review-style title page with the IIITDM logo + 5 pages in standard paper structure, max 5-6 pages as the student required). Title "How Well Do Large Language Models Predict Conflict Between Human Annotators?", IAA in sections 3 and 6, full read-out / reader maths with the worked item refitted (`wf.*` numbers). Numbers, tables and plot data come from `python -m ladder.report` (registry + RT and IA summaries); `make report` rebuilds the PDF. Study notes for the panel: `docs/review2/defense_notes_21nov.html` |
| T04, T05, T10-T13, T15-T20, V01, V04 | not started | | T10-T13 need v3 features; V03 done 29 Nov on the legacy-feature runs (see top) |

## Waiting on the student

1. Run the sealing step in your own terminal and hand the printed key to the supervisor:
   `.venv/Scripts/python.exe -m ladder.build_inputs seal`
   Then move `Downloads/chaosNLI_v1.0/` and `Downloads/chaosNLI_v1.0.zip` somewhere you will not open by accident.
2. (done 19 Nov) prompt-C texts downloaded; test-split exposure recorded in `docs/review_log.md`.
3. Follow `kaggle/README_kaggle.md`: build the three upload folders (`ladder-code`, `ladder-inputs`, `ladder-legacy-a`), upload them as private datasets, run the **pilot** (MODE = "g0") for one model, send back `gate_g0_<model>.json` and the timing lines.
4. Do review checklist A (`docs/plan/08_review_checklist.md`) for T00, T02, T03, T07.

## Next for worker sessions

- T04 (Kaggle runs) starts after the student's pilot result; V01 (independent re-derivation of G0/G1 from the chunk files) can start any time.
- Review-2 scope: legacy-feature runs, encoder baseline, router and explorer done (21 Nov); report draft written 21 Nov (student to edit and check against the guide's format); next the slides.
- Independent reviews: T03 (Opus), V02 for T07 — in sessions that did not write the code.
