Task: T06 — Feature loader and manifest (legacy adapter)
Status: PARTIAL by design. Done on the legacy cache; the v3 path is written but untested until T05 chunks exist.
Files created or changed: ladder/features.py, tests/test_features.py, .gitignore (.venv-gpu/).
  Written (git-ignored): artifacts/features_legacy/mnli_{model}_{A,C}/*.npy (952 MB), artifacts/MANIFEST.json.

Acceptance tests (pytest -q tests/test_features.py -> 3 passed):
  shapes and finiteness on the legacy cache   -> test_shapes_finite_and_aligned
     1,599 unique sorted uids, identical for all 10 model x prompt jobs; h_* arrays (1599, d) finite;
     tf_logp (1599, 3) finite and exp() rows sum to 1 within 1e-3.
  uid alignment and requested order           -> test_load_follows_requested_order_and_rungs
  manifest hashes reproducible                -> test_manifest_hashes_reproducible
  48-item pilot chunks                        -> NOT RUN: no pilot chunks exist yet (T04 waits on the student).

Command: .venv/Scripts/python.exe -m ladder.features build legacy   (about 10 s; reads LEGACY_ROOT, writes artifacts only)

Numbers produced: none (data plumbing only). label_idx values are always 0..2 in the legacy cache (the legacy
  rule takes the argmax of tf_logp when parsing failed); parse_ok rates match audit/checks_output.txt:13-14.
Decisions I made:
  1. The cache stores one .npy per key per job, sorted by uid, so `load` memory-maps and indexes by uid.
  2. Legacy "mid" layer = hidden_states[round(2L/3)] (artifacts/legacy_recovered/consensustrap_v2_scripts/ct_infer.py:58);
     "last" = hidden_states[L] after the final norm (ct_config.py:120). R5 on the legacy cache means this layer.
  3. R1 = one-hot of label_idx; R3 raises FeatureError on the legacy source (no next_logp stored).
Deviations from the card or the plan: none for the legacy adapter. The v3 branch of `build_cache` follows
  schema.py names but is untested.
Not done / not verified: v3 chunks; MANIFEST entries for v3.
Suggested next task: T09 (done in the same session), then T10 once v3 features exist.
