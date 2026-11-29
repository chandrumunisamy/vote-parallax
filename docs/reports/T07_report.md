Task: T07 — Data, metrics and statistics
Status: DONE. [VERIFY by V02] pending (a different session writes verify/v02_metrics.py).
Files created or changed: ladder/data.py (make_folds), ladder/metrics.py, ladder/stats.py,
  tests/test_metrics.py, tests/test_stats.py, tests/test_folds.py.

Acceptance tests (pytest -q -> 38 passed):
  JSD of identical rows = 0        -> test_identical_rows_are_zero (exactly 0.0 on 200 random rows)
  JSD of disjoint one-hots = 1     -> test_disjoint_one_hots_are_one (|x-1| < 1e-15)
  Reproduce audit/checks2_output.txt:57-59 from LEGACY_ROOT/reports/pretest_controls_report.json
    (per_item_val_losses: tf_only_mlp_capacity_A minus attn_pool_answer_only_A, 319 items)
                                   -> test_reproduces_audit_delta_and_item_interval
       stats.paired(d)             : delta +0.00480, ci95 [+0.00157, +0.00803]   (audit: +0.00480, [+0.00157, +0.00803])
                                     p (two-sided, +1 corrected) 0.00345          (audit: 0.0036, no +1 correction, other RNG stream)
       stats.paired(d, premise ids): ci95 [+0.00155, +0.00814], 308 clusters     (audit: [+0.00157, +0.00806], 4,000 resamples)
                                   -> test_reproduces_audit_premise_cluster_interval (tolerance 1e-4)
  No premise spans two folds       -> test_real_dev_pool_folds on the 1,275 dev pool, seeds 11/22/33;
       fold sizes: seed 11 [255,255,255,255,255]; seed 22 [256,255,256,254,254]; seed 33 [255,255,256,255,254]
  Extra: jsd2 agrees with scipy jensenshannon(base=2)**2 on 1,000 random pairs with zeros (max diff < 1e-12);
         the audit's worked example (59/18/23 vs 80/20/0) gives 23 votes misplaced and JSD 0.127.

Numbers produced: only the reproduction values above (script: tests/test_stats.py; no registry yet, T09).
Decisions I made:
  1. Bootstrap stream = np.random.default_rng(seed), first draw integers(0, K, (n_boot, K)); with singleton
     clusters this is draw-for-draw the audit's item bootstrap, which is why the interval matches to 5 decimals.
     Sign flips use np.random.default_rng([seed, 1]) so the two streams are independent.
  2. Cluster-bootstrap mean = (sum of d over drawn clusters' items) / (number of those items), i.e. the mean
     over the concatenated items, as in the audit.
  3. make_folds: premises sorted, shuffled by default_rng(seed), each assigned to the currently smallest fold.
     Deterministic and independent of input order.
  4. soft_ce uses natural log (it is the readers' training loss); all divergences are base 2.
  5. Majority accuracy: when humans tie for the top label, predicting any tied label counts as correct.
Deviations from the card or the plan: none.
Not done / not verified:
  - Sign flips are per item, as the plan specifies. With premise clusters a cluster-level sign flip would be
    slightly more conservative; I did not change it (proposal only, for the supervisor).
  - V02 (independent re-derivation) not done; by design it must be a different session.
Suggested next task: T08 (preprocessing and readers), then T09.
