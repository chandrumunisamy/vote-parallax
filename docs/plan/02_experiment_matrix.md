# 02 — Experiment matrix

Depends on `plan/00_extraction_spec.md` (features) and `plan/01_scope_and_protocol.md` (hypotheses, data roles). All experiments use v3 features only. "Dev pool" = the 1,275 MNLI development items. Nothing here touches MNLI test labels or SNLI labels except E11.
Tags: **[FILE]** · **[WEB]** · **[INFERENCE]** · **[JUDGMENT]**.

## 1. Rungs and readers

| Rung | Input per model | Raw size |
|---|---|---|
| R1 final answer | one-hot of `label_idx` | 3 |
| R2 label confidence | `tf_logp` | 3 |
| R3 full next-token distribution | `next_logp` | V (32k–152k+) |
| R4 last-layer state | `h_all_answer_pos[L]` | d |
| R5 middle-layer state | `h_all_answer_pos[ℓ]`, default ℓ = round(2L/3) | d |

**One preprocessing pipeline for every rung** (fitted on training folds only): per model, standardise each dimension, clip to ±10, and if the block has more than k = 64 dimensions reduce it to 64 by PCA. Concatenate the blocks of the models in the panel.

**Matched readers: same architecture for every rung; only the input changes.**
- **R-LIN (primary).** Multinomial logistic regression on soft targets (loss = −Σ y log p), L2 penalty λ ∈ {1e-4, 1e-3, 1e-2, 1e-1, 1, 10} chosen by inner grouped 4-fold CV, solved by L-BFGS. Deterministic, no seeds. Chosen because legacy linear probes matched 53k-parameter MLPs and because the student can explain it in one sentence. [FILE: reports/supplementary_controls_report.json → models.probe_linear_A_olmo, probe_mlp_A_olmo] [JUDGMENT]
- **R-MLP (robustness).** One hidden layer of 128, GELU, dropout 0.1, AdamW lr 1e-3, weight decay 1e-4, batch 32, early stopping on an inner grouped 15% slice, patience 20, 5 seeds averaged in probability space. Same recipe for every rung, including gradient clipping at 1.0 for all (the legacy code clipped some models and not others). [FILE: run_supplementary_controls.py:237] [FILE: run_pretest_controls.py:604-606]

Input width differs between rungs (15 vs 320). Experiment X1 equalises it.

## 2. Metrics and statistics (exact)

- **Primary:** JSD₂(p, y) = ½·KL₂(p‖m) + ½·KL₂(y‖m), m = (p + y)/2, logs base 2, 0·log 0 = 0. Report the mean over items.
- **Secondary:** JS distance = sqrt(JSD₂ · ln 2), for comparison of scale with the literature only; votes misplaced = 50 · Σ_c |p_c − y_c|; soft cross-entropy; Pearson correlation between predicted and human entropy; majority-label accuracy.
- **Paired difference:** d_i = loss_i(reader 1) − loss_i(reader 2). With repeated cross-fitting, first average each item's loss over the 3 repeats, then test over items.
- **Test:** sign-flip permutation, B = 20,000, seed 2026: p = (1 + #{|mean(s·d)| ≥ |mean(d)|}) / (B + 1), two-sided.
- **Interval:** premise-cluster bootstrap, 10,000 resamples of premises with all their items, percentile 95% (90% for equivalence).
- **Caveat to print with every dev-pool result:** folds share training data, so standard errors are slightly optimistic. [INFERENCE]

**Cross-fitting.** Outer: 5 folds grouped by premise, 3 repeats (fold seeds 11, 22, 33). Inner: grouped 4-fold for λ. Preprocessing is refitted inside every training fold. Final models for E11: λ by grouped 5-fold on all 1,275 items, then refit on all 1,275. I judge this better than the single legacy split: four times the evaluation items and no dependence on the reused 319. [JUDGMENT] Legacy-split numbers are still reported once (X9) for continuity.

**Seeds.** Folds 11/22/33; R-MLP 0–4; encoder 0–2; statistics 2026. PCA is computed by eigen-decomposition of the n×n Gram matrix, which is deterministic.

## 3. Experiments

| ID | Purpose | Inputs, panel, reader | Data | Outcome meaning |
|---|---|---|---|---|
| **E0** | Extraction and gate G0 | 5 models, both prompts | all items, no labels | PASS/SOFT/HARD per spec §5 |
| **E1** | Main ladder | R1–R5, 5 models, prompt A, R-LIN | dev pool CV; final fit feeds H1, H3 | each step's Δ with interval: which access level adds what |
| **E2** | Two-prompt output control | R2 with A, C, A+C; R4 with A, A+C; R-LIN | dev pool CV; feeds H2 | if R2(A+C) ≈ R4(A): a second prompt substitutes for internal access |
| **E3** | Full-distribution rung, in detail | R3 by PCA of full vector (primary); variant restricted to the union of top-64 tokens seen in training; check that `unembed · h_last` reproduces `next_logp` | dev pool CV | if R3 ≈ R4: the advantage of internal states is already in the outputs |
| **E4** | Layer-wise comparison | R-LIN on every layer 0..L per single model; pooled at relative depths 0.2, 0.4, 0.6, 0.8, 1.0 | dev pool CV | where in depth the information peaks; picks the secondary "best middle layer" |
| **E5** | Fine-tuned NLI encoder baseline | `FacebookAI/roberta-large-mnli`: (a) as is, (b) one temperature, (c) soft-label fine-tuning, 3 seeds, cross-fitted with the same folds | dev pool CV; final model for E11 | places the ladder against the conventional approach; if the encoder wins, say so |
| **E6** | Panel size | all 31 non-empty subsets of the 5 models × R1–R4 (prompt A) and R2 (A+C); R-LIN | dev pool CV | curve of loss vs number of models per rung; k\* = fewest models at R2 matching one model at R4 |
| **E7** | Pooling method | concatenate (primary); average of per-model readers; stacked per-model readers; legacy AttnPool retrained on v3 features, 5 seeds | dev pool CV | whether the combiner matters; expected not to [FILE: run_calibration_audit.py:416-425] |
| **E8** | Cross-dataset transfer | final E1/E2 readers applied to SNLI; after E11 only: SNLI in-domain CV and SNLI→MNLI | SNLI via E11 | whether a reader generalises; the October 2026 paper found transfer weak [WEB: https://arxiv.org/html/2610.37868] |
| **E9** | Reader robustness | E1 and E2 repeated with R-MLP | dev pool CV | conclusions must not depend on the reader |
| **E10** | Conditional: AmbiK ask-or-act | same rungs on AmbiK prompts; pair-level split; bag-of-words control | AmbiK | only if the supervisor chooses it; stop if bag-of-words matches the probe |
| **E11** | Final evaluation | frozen models from E1, E2, E5, E9, legacy checkpoints | MNLI test + SNLI, once | H1–H3 and all secondary results |

**Ablations and controls (dev pool, R-LIN unless stated).**

| ID | What | Why |
|---|---|---|
| X1 | Capacity padding: give R1 and R2 extra inputs up to R4's width, taken from R4 features with rows shuffled across items | equal parameter count, zero extra information |
| X2 | PCA width k ∈ {16, 32, 64, 128, 256} for R3, R4, R5 | results must not hinge on k = 64 |
| X3 | Items with `header_found` only | spec mismatch M5 |
| X4 | Items whose premise never appears in the training fold (already true under grouped folds); on test: unseen-premise subset | premise overlap |
| X5 | Targets shuffled across items in training | reader must fall to the constant baseline; replaces the unverifiable legacy shuffle control |
| X6 | Untrained readings: constant prior, vote shares, mean confidence, one temperature | reference points [FILE: audit/toy_example_output.txt:3-8] |
| X7 | Region: answer position vs item mean vs last token (legacy vectors, last and mid layers) | does position matter |
| X8 | Every headline Δ by human-entropy tercile, with intervals and an interaction test | the legacy gain shrank with disagreement, p = 0.064 [FILE: audit/checks2_output.txt:67-75] |
| X9 | Continuity: R-LIN for R2 and R4 on the **legacy** cached features and legacy 813/143/319 split, next to the same on v3 | shows what changed and why |

## 4. Reader adequacy gate (G2)

On the legacy validation items, R-LIN at R4 with prompt-A features must score within 0.002 bits of the legacy AttnPool (0.0415). If it is worse by more, R-MLP becomes the primary reader for H1–H3; this is decided on the dev pool before the lock and recorded in `plan/06_decisions_and_risks.md`. [FILE: audit/checks2_output.txt:24] [JUDGMENT]
