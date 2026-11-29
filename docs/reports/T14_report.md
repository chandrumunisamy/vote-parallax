Task: T14 — Fine-tuned NLI encoder baseline (E5)
Status: DONE (exploratory, development pool).
Files created or changed: ladder/baselines/encoder.py, tests/test_encoder.py, .gitignore (.venv-gpu/).
  GPU environment: .venv-gpu (torch 2.15.0+cu132, transformers 5.23.0; the main .venv keeps torch 2.15.0+cpu
  and requirements.lock unchanged). Model: FacebookAI/roberta-large-mnli, hub snapshot
  2a8f12d27941090092df78e4ba6f0928eb5eac98 (read from the local cache; the registry rows record revision None
  because transformers 5 no longer exposes _commit_hash).
  Written (git-ignored): artifacts/encoder/zeroshot.npz, artifacts/encoder/finetune_parts/*.npz (15 folds),
  artifacts/runs/E5-*/, artifacts/logs/encoder_19nov.log.

Acceptance tests:
  label order read from id2label: {0: CONTRADICTION, 1: NEUTRAL, 2: ENTAILMENT} -> columns [2, 1, 0] for (e, n, c)
                                     -> tests/test_encoder.py (1 passed)
  variant (a) accuracy against the human majority on the dev pool far above chance:
       0.646 (chance for three labels 0.333; constant-prior reader 0.410)      run E5-5ba43f58-a53ab887
  predictions in the standard parquet schema (uid, repeat, fold, p_e, p_n, p_c), same folds as T09 (seeds 11/22/33)

Numbers produced (1,275 dev items; JSD bits; repeat-averaged per item):
  (a)  zero-shot             0.1685   votes 34.6   acc 0.646   E5-5ba43f58-a53ab887
  (a') MC dropout, 30 passes 0.1352   votes 31.3   acc 0.641   E5-f2517658-a53ab887
  (b)  one temperature       0.0718   votes 22.9   acc 0.646   E5-bbe52602-a53ab887   (T = 4.0-4.2 across folds)
  (c)  soft-label fine-tune  0.0477   votes 17.8   acc 0.745   E5-13a86d1d-6925d6c8
  Paired (docs/results_dev.md §4): fine-tuned RoBERTa vs five LLMs at L2: Delta +0.00175 [-0.00172, +0.00530],
  p 0.316; vs five LLMs at L3: Delta +0.00753 [+0.00419, +0.01089], p 5e-05. The L3 advantage is largest in
  the high-disagreement tercile (+0.0176 [+0.0120, +0.0235]).

Decisions I made (the plan fixes the variants, not the training recipe):
  1. Fine-tuning: AdamW lr 1e-5, weight decay 0.01, 5 epochs, batch 16, linear warm-up 10% then decay,
     gradient clipping 1.0, bf16 autocast, gradient checkpointing, max length 256 (longest dev item 229 tokens).
  2. Word-embedding matrix frozen to fit 8 GB (peak 7.1 GB with it trainable in a 10-step test).
  3. Held-out predictions are taken at the epoch with the lowest soft cross-entropy on a premise-grouped 15% stop
     slice of the training rows (no weight copies needed). Best epoch: 0 in 7 folds, 1 in 3, 2 in 5 — the recipe
     overfits after one or two epochs, so a lower learning rate might do better. Not tuned.
  4. Repeat r pairs fold seed (11, 22, 33)[r] with training seed (0, 1, 2)[r]: 15 fine-tunes, 37.8 min in total.
  5. MC dropout (not in the plan's list; it is one of the Distributed NLI methods): 30 passes, torch seed 0.
  6. A separate .venv-gpu so the pinned CPU environment is untouched.

Deviations from the card or the plan: variant (a') added. CUDA torch (2.1 GB) and the model (1.4 GB) were
  downloaded on the student's instruction to start the RoBERTa runs on 19 Nov; this exceeds the 1 GB rule in
  CLAUDE.md, which the card did not mention.
Not done / not verified: no hyperparameter search for (c); no ensemble variant; final model for E11 not trained.
  The uid arrays in the npz files were saved as object arrays (fixed after the run: dtype=str); predictions and
  registry rows are unaffected.
Suggested next task: V03 re-derivation; a short learning-rate check for (c) if the supervisor wants the encoder
  baseline at its best before claiming L3 beats it.
