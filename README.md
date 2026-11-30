# Predicting human annotator disagreement from frozen LLMs

**Live demo:** [chandrumunisamy.github.io/ladder](https://chandrumunisamy.github.io/ladder/), a 3D landscape of all 1,275 items over the vote triangle: switch between the model's three levels and watch every item move toward (or away from) where the 100 people actually voted. A simpler [2D version](https://chandrumunisamy.github.io/ladder/2d/) steps through example items one at a time.

On many natural-language-inference items, people do not agree. ChaosNLI asked 100 annotators to label each of
1,599 MNLI items (entailment / neutral / contradiction); on the development items Fleiss' kappa is only 0.28. This project asks
**how well frozen open-weight LLMs predict how those 100 votes split, and how much depends on how deeply the model
is read**: its written answer (L1), its label confidences (L2), or its hidden state at the answer position (L3).
Every level goes through the same small linear reader, so differences come from what is read out (and, as the
width control below shows, partly from how many inputs the reader gets), not from a different model on top.

![Mean JSD per reading](docs/figures/headline_jsd.svg)

All numbers are from the 1,275-item **development pool** with premise-grouped cross-fitting (5 folds x 3
repeats; every item is predicted by a reader that never saw it or its premise). They are exploratory. The
321-item test split is held out (`vault/`; the formal sealing step is still pending) and has **not** been scored; aggregate descriptive statistics over all items,
including test items' human labels, were computed in an earlier phase.

## Results

Lower Jensen-Shannon divergence (JSD, bits) is better; the L2 → L3 gain of 0.0058 bits is about 1.3 fewer
misplaced votes out of 100 per item. Intervals are 95% premise-cluster bootstrap.

| Finding | Number | Where |
|---|---|---|
| Deeper access helps at every step: L1 → L2 → L3 | 0.0560 → 0.0460 → 0.0402 | `docs/results_dev.md` §1, §3 |
| L2 → L3 gain | +0.00578 [+0.00445, +0.00712], L3 better on 60% of items | §3 |
| **Not just width.** L3 squeezed to 15 inputs (3 PCA components per model, as many as L2) still beats L2 | +0.00153 [+0.00069, +0.00239], a quarter of the full gain | §10 (control X10) |
| **Where the gain lives.** Exact chain-rule split of JSD into "share of the top label" + "split between the two minority labels" | 45% of the L2 → L3 gain is the minority split: 0.00262 bits [+0.00197, +0.00327]. At equal width (15 inputs) the minority-split part is not resolved | §9 |
| ...but against fine-tuned RoBERTa, L3's edge is almost all top-label share | 83% share, minority-split part not significant | §9 |
| Same reader as an MLP gives the same ordering | L2 → L3 +0.00527 | §5 |
| Fine-tuned RoBERTa-large-MNLI on the same votes and folds | 0.0477: level with L2, behind L3. A lower lr (3e-6) is worse (0.0529); a training-side per-fold choice keeps 1e-5 in 13 of 15 folds | §4, §4b |
| Predicted vs measured per-item agreement (Spearman) | 0.35 → 0.44 → 0.48 (L1 → L2 → L3) | `docs/results_iaa.md` |
| Annotation router (conformal label sets), graded on votes the simulated annotators never saw | 21.4% error at 1.29 annotators/item vs 22.1% entropy-first, 24.5% random; entropy-first error minus router error +0.71 [+0.13, +1.28] points (coverage is still measured against the 100-vote plurality) | `docs/results_router_sensitivity.md` |
| Independent re-derivation of the headline numbers (no shared code) | all checks pass | `docs/verify_v03.md` |

![Width control](docs/figures/width_control.svg)

![Where each gain comes from](docs/figures/gain_split.svg)

### What did not hold up, or holds only in part

- **Most of the L3 gain needs more than 15 inputs.** At equal width the gain is a quarter of the 320-input gain.
- **Whitening the PCA scores removes most of the gain** at 64 components (+0.0014, interval crosses 0): the
  unwhitened eigenvalue scale acts as a prior that the shared L2 penalty relies on.
- **"Helps most on contested items" is true against RoBERTa, not against L2.** L2 → L3 gains 0.0074 bits on the
  least contested third and 0.0029 on the most contested third.
- **The router's edge over simply ranking by predicted entropy is small** (about 0.7-0.8 points of label error).
- **L2 is not a projection of L3.** Label words are 2-5 tokens; only the first is scored from the hidden state at
  the answer position (the mid-review slides said otherwise; corrected in the report and slide sources).
- One dataset, one main prompt, open-weight 7-9B models only; the test split is still sealed.

## Method in four equations

For item *i* with human vote shares *y_i* and five models *j*:

- **Read-outs.** L1: one-hot of the parsed answer. L2: *r_j,c = l_j,c - log sum_c' exp(l_j,c')* with *l_j,c* the
  teacher-forced log-probability of the whole label word *c*. L3: last-layer hidden state *h_j* at the token before
  the label.
- **Preprocessing (training rows only).** Standardise and clip each feature; PCA each L3 block to *k* = 64
  components; concatenate the five models: *z_i* in R^15 (L1, L2) or R^320 (L3).
- **Reader.** *p_i = softmax(W z_i + b)*, fitted by L-BFGS on the soft cross-entropy
  *-(1/n) sum_i sum_c y_ic log p_ic + lambda ||W||^2*, lambda chosen by inner grouped 4-fold CV.
- **Score.** *JSD(p, y) = 1/2 KL(p || m) + 1/2 KL(y || m)*, *m = (p + y)/2*, base 2; paired differences between
  readings with premise-cluster bootstrap intervals and sign-flip tests.

Full derivations, a worked item and every figure: `docs/review2/report/report_review2.pdf` (6 pages).

## Reproduce (Windows, Python 3.12)

```bash
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.lock
.venv/Scripts/python.exe -m pip install -e . --no-deps
.venv/Scripts/python.exe -m pytest -q                               # 178 tests, CPU only
.venv/Scripts/python.exe -m ladder.experiments.run configs/experiments/E1.yaml --jobs 4
.venv/Scripts/python.exe -m ladder.experiments.compare              # docs/results_dev.md
.venv/Scripts/python.exe verify/v03_headline.py                     # independent check, exit 1 on mismatch
```

`make reproduce` runs tests, every table and the verifier (the `Makefile` lists the commands for machines
without make). The runs need the cached LLM features in `artifacts/` (about 1.4 GB, not committed): they were
extracted once on Kaggle GPUs (`kaggle/`, `ladder/extract/`). The RoBERTa baseline needs a CUDA GPU
(`python -m ladder.baselines.encoder finetune`, about 40 minutes on an 8 GB laptop GPU).

Every run writes per-item predictions and a registry row (`artifacts/registry.jsonl`) with its config hash, git
commit and input-file hashes; documents quote numbers with their `run_id`, and a run from a dirty tree is
refused by the comparison scripts.

## Layout

| Path | What |
|---|---|
| `ladder/` | readers, preprocessing, cross-fitting, metrics, statistics, router, explorer |
| `ladder/experiments/` | experiment runner, comparisons, router and its sensitivity, README figures |
| `configs/experiments/` | one YAML per experiment (E1 ladder, E2 two prompts, E5 RoBERTa, E6 model subsets, E9 MLP, X1-X10 controls, RT/RS router) |
| `verify/` | independent re-derivation of headline numbers |
| `tests/` | unit, leakage and guard tests |
| `docs/` | results, reports, plan (`docs/plan/`), reviews (`docs/reviews/`); `docs/index.html` is the 3D demo (assets in `docs/3d/`), `docs/2d/` the 2D demo |
| `site/` | demo site source: `build_data.py` (reads the cached dev-pool runs) and `make_page.py` (2D demo) |

Sealed labels live in `vault/` and large arrays in `artifacts/`; neither is committed. A static guard test keeps
every module except the final evaluator from touching the sealed labels. ChaosNLI is under a non-commercial
licence and is not redistributed here.

## How this was built

B.Tech final-year project (IIITDM Kurnool, Artificial Intelligence and Data Science, 2026), registered as
group G7. **M. Chandru** designed the study, ran the LLM feature extraction, directed every experiment and checked
the results. Most of the code and documentation was written by AI coding assistants (Claude Code) from task
cards Chandru reviewed and approved, under the guidance of the project supervisor. Because of that, the
repository leans on checks that do not depend on trusting the code: leakage tests that change held-out targets
and require identical predictions, a registry that flags runs from uncommitted code (and comparison scripts that ignore them), a guard on the sealed
labels, and an independent verifier with no shared code. An independent review of the extraction code is in
`docs/reviews/`.

## Licence

Code and documentation: MIT (`LICENSE`). The ChaosNLI and MultiNLI data are not included and keep their own
licences; the few example sentences quoted in `docs/` come from ChaosNLI-MNLI.
