Task: T08 — Preprocessing and readers
Status: DONE.
Files created or changed: ladder/preprocess.py, ladder/readers.py, tests/test_preprocess_readers.py.

Acceptance tests (pytest -q tests/test_preprocess_readers.py -> 6 passed):
  dual PCA = sklearn PCA(svd_solver="full") up to sign on a 200x500 matrix
                                    -> test_dual_pca_matches_sklearn_up_to_sign (max abs diff 2.6e-12)
  R-LIN on the legacy 25 output features (15 log-probs + 10 pairwise agreements, prompt A),
  legacy split (fit 813, lam on 143 by JSD, score 319): 0.047 +/- 0.001
                                    -> test_rlin_reproduces_legacy_output_reader
       ours: lam 1e-4, stop JSD 0.04338, VAL JSD 0.04723   (audit/checks_output.txt:17: lam 0.0001, 0.04338, 0.04723)
       15 log-probs only: VAL JSD 0.04713                   (audit line 16: 0.04713)
       mean confidence, prompt A, val: 0.08252              (audit line 14: 0.08252)
  identical results on two runs     -> test_rlin_deterministic_and_normalised, test_rmlp_deterministic_and_learns

Numbers produced: the reproduction values above (script: tests/test_preprocess_readers.py).
Decisions I made:
  1. R-LIN objective = mean soft cross-entropy + lam * ||W||^2, bias unpenalised, L-BFGS-B from zeros
     (exactly audit/checks.py:71-78), so lam values mean the same as in the audit.
  2. Standard deviation with ddof = 0 (as the audit).
  3. R-MLP early stopping uses soft cross-entropy on the grouped 15% stop slice (the training loss), keeps the
     best epoch's weights; the stop slice is drawn per seed.
Deviations from the card or the plan: none.
Not done / not verified: R-MLP has not been compared with any legacy MLP number.
Suggested next task: T09.
