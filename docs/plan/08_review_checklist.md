# 08 — Review checklist

Used after **every** worker task by the student, and additionally by an Opus reviewer session for tasks tagged **[VERIFY]** in `plan/04_tasks.md` (T01, T03, T07, T10, T16). The reviewer session gets this file, the task card, the worker's report and the repository; it does not get the worker's chat.

**Rule zero: trust files, not summaries.** Every number in a worker report is checked against the raw output it came from.

## A. Student, after every task (10–20 minutes)

1. **Scope.** `git diff --stat` shows only files the card allowed. Nothing under `LEGACY_ROOT`, `vault/`, `protocol/`, `artifacts/frozen/` changed.
2. **Tests.** Run `pytest -q` yourself. Run each acceptance command on the card yourself. Do the outputs match what the report pasted?
3. **Guard.** `pytest tests/test_guard_static.py` passes. Search the diff for `label_counter`, `label_dist`, `majority_label`, `vault`.
4. **Numbers.** Pick two numbers from the report. Find each in the file the report names (registry row, JSON, log). Do they match to the digits shown?
5. **Withdrawn claims.** Search new text for: "Consensus Trap", "CoT paradox", "17", "ceiling", "first to", "synergy", and the two forbidden status words listed in `plan/CLAUDE.worker.md`.
6. **Understanding.** Can you say in two sentences what the new code does and why? If not, ask the worker to explain before accepting, and note it in `docs/review_log.md`.
7. **Record.** Add a line to `docs/review_log.md`: task, commit, accepted or returned, what you checked.

## B. Opus reviewer, for [VERIFY] tasks

1. Read the card and the plan sections it cites. List every requirement; mark each met, not met or not checkable, with file and line.
2. Re-derive, do not re-read:
   - **T01/T04:** run `verify/v01_gate_g0.py`; open three chunks and check gate G1 by hand; confirm prompts are byte-identical to legacy for three items; confirm no label field in any Kaggle input.
   - **T03:** try five ways to reach test or SNLI labels from outside `final_eval.py` (direct file read, import of `guard`, environment variable, copying the vault, re-running `build_inputs`); each must fail or be caught by a test. Confirm `build_inputs` prints no label statistic.
   - **T07:** run `verify/v02_metrics.py`; recompute one paired comparison by hand in numpy; check that no premise spans two folds.
   - **T10:** run `verify/v03_headline.py`; confirm preprocessing is fitted inside training folds by reading `crossfit.py`; confirm the shuffled-target control used the same code path.
   - **T16:** dry-run the lock twice; confirm the second is refused; confirm every hash in the protocol matches a file; confirm the list of analyses equals `plan/01_scope_and_protocol.md` §4.
3. Look for silent problems: test rows inside any array used for fitting; seeds not taken from config; results logged from a dirty tree; tolerances or thresholds changed; a metric averaged before pairing.
4. Output: `docs/reviews/Txx_review.md` with verdict ACCEPT / RETURN, findings ordered by severity, each with a file and line, and the exact command that shows it.

## C. Before the lock (student and supervisor together)

1. Gates G0–G4 in `plan/05_execution_plan.md` §5: each has a file showing it passed.
2. V01–V03 agree with the registry within tolerance.
3. Power table recomputed (`docs/power_recomputed.md`).
4. `docs/T00_report.md` confirms no earlier test scoring was found, or states what was found.
5. Protocol text read aloud; margin and hypotheses agreed; both sign.

## D. After the final evaluation

1. `LOCK_CONSUMED` exists and matches the protocol hash and commit.
2. V04 reproduces every reported test and SNLI number.
3. Every pre-listed analysis appears in the report, including nulls and reversals.
