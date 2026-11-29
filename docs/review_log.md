# Review log

## Test-split exposure check (19 Nov 2026)

Question: was `run_test_evaluation_v2.py --unblind-test` (or `run_test_evaluation.py`) ever run anywhere?

Evidence (Claude, read-only, via Kaggle notebook Find on the live draft of `flyingsinclair/consensustrap-exp-2`,
the notebook the student says was used for the whole experiment):
- search `unblind`: 0 matches
- search `run_test`: 0 matches
- search `evaluation`: 0 matches
- control search `vram`: 6 matches (the search works)
- notebook contents seen: GPU preflight/smoke-test cells, last output dated 9 Sep 2026; "Save Version" count 0

Limits: this covers the current draft only (cells and stored outputs). It cannot show anything run in a
cell that was later deleted, in other Kaggle notebooks (63 in the account) or on another computer.

Student statement (chat, 19 Nov 2026): confirmed they never ran `run_test_evaluation_v2.py --unblind-test` or
`run_test_evaluation.py` anywhere (Kaggle or any computer).
Status of test split: UNSPENT (student statement + no trace in the notebook). Basis is self-report plus the search above.
