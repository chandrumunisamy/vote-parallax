# RT report: disagreement router

```
Task: RT — disagreement router (review-2 addition; not a card in plan/04_tasks.md, scoped with the project guide)
Status: DONE (development pool, exploratory)
```

## Files created or changed

- `ladder/router.py`: pure functions. H(p); APS scores (exclusive and inclusive); conformal threshold; label sets; vote handling; routing; budget allocations; AUROC with a premise-cluster bootstrap.
- `ladder/experiments/route.py`: experiment RT. It loads prediction files, calibrates inside each cross-fitting fold, scores coverage, detection and the annotation budget, then writes the registry row, `docs/results_router.md` and the figures.
- `ladder/svgplot.py`: small SVG line/scatter charts (the pinned environment has no plotting library).
- `ladder/explorer.py`, `ladder/explorer_template.html`: the offline explorer (see below).
- `configs/experiments/RT.yaml`, `tests/test_router.py` (16 tests).
- `docs/results_router.md`, `docs/figures/router_{coverage,budget,roc}.svg`.

## Acceptance checks

- `pytest -q`: all 154 tests pass, including the guard tests and 16 router tests. The router tests cover hand-computed APS scores for both versions and the threshold rank. They check that sets are never empty and that coverage is ≥ 1 − α on synthetic exchangeable data for both scores. They also check the vote handling, tie rules, the allocations and AUROC against scikit-learn.
- `python -m ladder.experiments.route configs/experiments/RT.yaml`: run `RT-785a7a35-7ec173d9`, git `7ec173d9`, `dirty=False`. It took 133 s on the laptop CPU.
- Empirical coverage at α = 0.10 is 0.904 to 0.906 for every reader and every variant, except the inclusive/annotator variant, which is conservative (0.938 to 0.961) because of the coarse score. See `docs/results_router.md` §1.

## Numbers produced (all from run `RT-785a7a35-7ec173d9`; source runs in `docs/results_router.md`)

| Quantity | Value |
|---|---|
| AUROC of H(p) for contested items (top third by human entropy), L3 | 0.742 [0.712, 0.771] |
| same, L2 / RoBERTa fine-tuned / L1 | 0.721 / 0.718 / 0.677 |
| AUROC difference L3 − L2 | +0.021 [+0.003, +0.038] |
| AUROC difference L3 − RoBERTa fine-tuned | +0.024 [−0.006, +0.056] |
| Auto-labelled at α = 0.10 (exclusive score, plurality target), L3 / L2 / L1 / RoBERTa-FT | 57.2% / 52.6% / 42.3% / 47.3% |
| L3 − L2 auto-labelled share | +4.6 points [+2.7, +6.4] |
| L3 − RoBERTa-FT auto-labelled share | +9.8 points [+7.3, +12.4] |
| Error of auto-labelled items, L3 | 13.0% (vs 23.0% when L3 labels every item) |
| Router at α = 0.10: annotators per item, label error | 1.29, 20.4% |
| Same budget placed on random items | 23.7% (router better by 3.31 points [2.5, 4.1]) |
| Every item 3 annotators / 5 annotators | 24.6% / 20.5% |

## Decisions I made

1. **Calibration inside folds.** Every outer fold was predicted by one reader that never saw it. Inside each fold, premises are split into a calibration half and an evaluation half, 100 times. Each split is then ordinary split conformal prediction with a fixed predictor. Calibrating across folds would mix five different readers.
2. **Two calibration targets.** "annotator" is brief eq. (10): one random annotator's label. "plurality" is the label most of the 100 people chose. With the annotator target, 90% coverage needs two labels on about 90% of items (people disagree that much), so the router would auto-label almost nothing. Routing therefore uses the plurality target, and the annotator target is reported as the eq. (10) check.
3. **Score: exclusive instead of inclusive.** Brief eq. (10) includes the label's own probability (the U = 1 end of Romano et al.'s randomised score). With three labels, that score adds the second label only when the *least* likely label is heavy (p₃ ≥ 1 − q). The exclusive score (U = 0 end) adds it when the top label is weak (p₁ ≤ q). Both are valid conformal scores, and both are reported. Routing uses the exclusive score. At the same coverage, it auto-labels more items at the same measured coverage (L3: 57.2% vs 41.4%, `docs/results_router.md` §1e). **This changes eq. (10) as written in the guide brief; the guide should know.**
4. **Top label always in the set**, so no set is empty. This can only raise coverage.
5. **Simulated annotators** are real votes drawn without replacement from the item's 100. A label is correct if it is a 100-vote plurality label (ties count, as in `metrics.majority_correct`). Ties among the drawn annotators, and items with k = 0, are decided by the reader.
6. **The |C| = 3 tier costs 10 annotators.** This is an assumption. It barely matters: at α ≥ 0.10 no L3 set has three labels.
7. Contested = the X8 high tercile (rank split of human entropy), the same definition as in `compare.py`.

## Findings worth stating plainly

- The L3 reader alone is about as good as **three** annotators at guessing the 100-vote plurality: 23.0% vs 24.6% error. One annotator is much worse (34.3%).
- Sending the people to the items with the **highest human entropy** (the oracle row) does *worse* than the router at the same budget: 23.7% vs 20.4%. On truly split items, a few extra annotators do not settle the plurality. The router sends people where the *reader* is unsure, which is where they change the label.
- The brief's worked item (59 / 18 / 23) is auto-labelled E by L3, L2 and L1. E is the plurality label, so the label is correct, but this contested item is not flagged. RoBERTa-FT and the temperature-scaled average would send it to people.

## Explorer

`python -m ladder.explorer` writes `artifacts/explorer/index.html`: one 1.2 MB file that needs no network or server.
- **Items:** search and filter all 1,275 development items. Each item shows the human split, the five LLMs' answers and confidences, the predicted split and JSD of every reading, the probability triangle with the router's auto-label regions, and the router decision with its scores and threshold.
- **Ladder** and **Panel size:** charts from the registry.
- **Router:** budget curve, all 1,275 L3 predictions on the triangle (click a point to open the item), and the coverage table.
- **Method:** the equations.

The page contains ChaosNLI text and development vote shares, so it stays under `artifacts/`. It is not committed and should not be published.

## Deviations

- The router is not in `plan/02_experiment_matrix.md`; it was added for review-2 (guide brief, 20 Nov).
- Eq. (10): exclusive score used for routing (decision 3).

## Not done / not verified

- No independent re-derivation of the router numbers in a separate session.
- The coverage guarantee is checked empirically on development items only. The finite-sample guarantee assumes exchangeable premises within a fold.
- No test-split or SNLI number.
- The explorer has no automated test. It was checked by hand in a browser at 1440 × 900: all five tabs, search, sort, and opening an item by clicking the triangle.

## Suggested next

Report section for the router (`docs/review2/report/`); independent check of `RT-785a7a35-7ec173d9` (recompute coverage and the paired budget difference from `items.parquet` and the prediction files).
