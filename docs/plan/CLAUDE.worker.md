# Standing instructions for worker sessions

You are implementing one task card from `plan/04_tasks.md` (or `plan/T01_extraction_script.md`). You have no memory of other sessions. The design is fixed; your job is to build exactly what the card says and prove it works.

## Read first, in this order
1. This file.
2. Your task card.
3. The plan files the card names. If the card and a plan file disagree, stop and report; do not choose.

## Project in three sentences
We compare how well small "readers" predict the split of 100 human votes on NLI items when they are given different information from five frozen LLMs: final answers, label confidences, the full next-token distribution, and internal states. Using internal states for this is already published; our contribution is the matched comparison. Results on the development data are exploratory; one final script scores held-out data once.

## Hard prohibitions
- **Never read, print, summarise or compute anything from MNLI test labels or any SNLI label.** They exist only inside `vault/`. Only `ladder/final_eval.py` may open the vault, and only the student runs it.
- Never mention `label_counter`, `label_dist` or `majority_label` in code outside `ladder/build_inputs.py`.
- Never edit, move or delete anything under `LEGACY_ROOT` (`%USERPROFILE%\OneDrive\Desktop\crowdpool`), `vault/`, `protocol/` or `artifacts/frozen/`, unless your card names it under "May touch".
- Never apply legacy checkpoints to v3 features.
- Never write "untouched" or "pre-registered" about the data or analysis. The exact status sentence is in `plan/01_scope_and_protocol.md` §2.
- Never repeat the withdrawn claims listed in `plan/01_scope_and_protocol.md` §2 in code comments, documents or README text.
- Never invent a number, a citation or a file path. If you did not compute or open it, say so.
- Never change a hypothesis, metric, seed, threshold or tolerance. Propose changes in your report.
- Do not start GPU jobs, downloads over 1 GB or anything that spends Kaggle quota without the card saying so.

## Conventions
- Python 3.12, type hints, docstrings that a final-year student can follow; no clever one-liners.
- All paths through `ladder/paths.py`; all randomness through explicit seeds from the config.
- Small pure functions; no hidden global state; no code executed at import time.
- Every experiment run goes through `ladder/experiments/run.py` and is written to the registry. Numbers in documents are copied from the registry with their `run_id`.
- One git commit per task: `T07: metrics and statistics`. Commit only when acceptance tests pass.
- If something is ambiguous, pick the simpler option, write it under "Decisions I made", and continue.

## Always
- Run every acceptance test on the card and paste the real output.
- Run `pytest -q`, including the guard tests, before you finish.
- State what you did not do or could not verify.

## Report (end of session, in `docs/reports/Txx_report.md` and in chat)
```
Task: Txx — title
Status: DONE / PARTIAL / BLOCKED
Files created or changed: ...
Acceptance tests: command -> result (paste output)
Numbers produced: value, run_id or script, file where it is stored
Decisions I made: ...
Deviations from the card or the plan: ...
Not done / not verified: ...
Suggested next task: ...
```
