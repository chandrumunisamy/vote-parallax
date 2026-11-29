Task: T03 — Label-free inputs, dev labels, sealed labels and guard
Status: DONE for code, tests and label-free inputs. The sealing step is left for the student to run
  (it prints the key, which must not pass through a chat session). [VERIFY] review by a separate session pending.
Files created or changed: ladder/guard.py, ladder/build_inputs.py, ladder/data.py (loaders),
  ladder/paths.py (raw-file paths), configs/base.yaml (data section), .gitignore (lock file now visible to git),
  tests/test_guard_static.py, tests/test_guard_runtime.py, tests/test_build_inputs.py.
  Not committed (git-ignored): artifacts/inputs/{items_mnli.jsonl, items_snli.jsonl, split_roles_mnli.json, labels_dev.parquet}.

Acceptance tests:
  pytest -q                                   -> 18 passed
  static AST test                             -> tests/test_guard_static.py: 6 passed (includes a planted-violation
                                                 check so the scanner cannot pass vacuously)
  load_dev_labels() returns 1,275 rows, no test uid -> tests/test_build_inputs.py::test_real_dev_labels_acceptance passed
  guard.open_vault from a test raises         -> test_open_from_a_test_is_refused_and_leaves_no_lock passed
                                                 (also refused with LADDER_UNBLIND set)
  dry run exercises every lock condition      -> python -m ladder.guard --dry-run, exit 0:
      PASS 1 wrong caller | PASS 1 right name, wrong file | PASS 2 env not set | PASS 3 dirty tree
      PASS 3 HEAD != protocol commit | PASS 4 frozen artifact changed
      PASS all conditions met: opens once, lock written | PASS 5 second run refused
      PASS sealed file cannot be overwritten
  items_*.jsonl contain no label fields       -> test_real_items_have_no_label_fields passed (keys exactly
                                                 uid, premise, hypothesis, premise_id; 1,599 and 1,514 lines)

Numbers produced (python -m ladder.build_inputs items; counts only):
  items_mnli 1599, dev_label_rows 1278 (1,275 dev pool + 3 exemplars), test items without labels 321,
  MNLI premises 1359, SNLI items 1514, SNLI premises 1268.
  Premise check against the audit (ids only, no labels): val items whose premise is in the legacy 813 = 42,
  test = 49; same as audit/checks_output.txt line 25. Test items whose premise occurs in the 1,275 dev pool = 76,
  so the unseen-premise subset for X4 has 245 test items. Largest premise group in the dev pool = 3 items.

Decisions I made:
  1. Two steps instead of one: `items` (I ran it) and `seal` (student runs it in their own terminal). The card
     says the key "is printed once for the student"; if a worker session ran the step, the key would sit in a
     chat transcript.
  2. Key = random Fernet key (AES-128-CBC + HMAC-SHA256, `cryptography` package), not a passphrase.
  3. The word "vault" is confined to guard.py and final_eval.py, so build_inputs calls guard.seal(); paths.py
     does not define the sealed-file location.
  4. The static scan covers ladder/, verify/, kaggle/. tests/ is exempt because tests build synthetic raw files
     and must call the guard to show it refuses. Forbidden label names extended from the plan's three
     (label_counter, label_dist, majority_label) to also include label_count and old_label(s), which carry the
     same kind of information. Two extra rules: only build_inputs may call paths.legacy_mnli_jsonl/snli_raw, and
     the guard's private helpers (_open, _LockContext, _make_dummy_setup) are used only inside guard.py.
  5. Caller check uses the module spec name, because `python -m ladder.final_eval` runs as __main__, and also
     checks that the calling file is this repository's ladder/final_eval.py.
  6. protocol/LOCK_CONSUMED is no longer git-ignored, so the single run shows up in `git status` and gets committed.
  7. labels_dev.parquet has extra columns role, legacy_split (train/stop/val/exemplar from the legacy
     pca_manifest fit list) and n_votes, for the X9 continuity run. premise_id = "p" + sha1(premise.strip())[:12].
  8. The SNLI raw file was already on the laptop (Downloads/chaosNLI_v1.0/chaosNLI_v1.0/chaosNLI_snli.jsonl,
     sha256 99f9015d...c1, 1,514 lines), so nothing was downloaded. I did not delete it: it is the student's own
     file outside the repository. The seal step prints a reminder to move it and the zip out of reach.

Deviations from the card or the plan: decision 1 (sealing not run by the worker); decision 8 (raw SNLI file not deleted).
Not done / not verified:
  - vault/labels_mnli_test.enc and vault/labels_snli.enc do not exist yet: the student must run
        .venv/Scripts/python.exe -m ladder.build_inputs seal
    in their own terminal and hand the printed key to the supervisor.
  - The SNLI file's hash was not compared with an official published hash (assumption 10 in 06_decisions_and_risks.md).
  - ChaosNLI uids end with the letter of the original 5-annotator label (e.g. 50830c). Readers never see uids,
    so this cannot reach a prediction; noted in build_inputs.py.
  - Disclosure (also in docs/T00_report.md): the ChaosNLI README sample block printed in this session shows one
    SNLI item's vote counts (uid 193596775.jpg#3r1n). No SNLI data file was read for labels.
Suggested next task: Opus review of T03 per docs/plan/08_review_checklist.md §B; T07 in parallel.
