Task: T02 — Create the repository and pinned environment
Status: DONE
Files created or changed: .gitignore, pyproject.toml, requirements.lock, README.md, Makefile,
  CLAUDE.md (copy of plan/CLAUDE.worker.md), configs/base.yaml, ladder/paths.py,
  docstring-only stubs for every module in docs/plan/03_architecture.md §2, docs/plan/* (copy of legacy plan/).
Acceptance tests:
  .venv/Scripts/python.exe -m pytest -q            -> "no tests ran", exit 5 (0 tests; card allows this)
  .venv/Scripts/python.exe -c "import ladder.paths" -> OK; repo_root %USERPROFILE%\FINAL_YEAR\ladder,
                                                      legacy_root exists = True
  git status after first commit                    -> clean (checked after commit)
Numbers produced: none.
Decisions I made:
  - paths.py does not define the sealed-label location; only ladder/guard.py knows it, so the static
    guard test (T03) can forbid the word in every other module.
  - torch is not installed yet; it is added when T08 (R-MLP) or T14 (encoder) needs it, and
    requirements.lock is regenerated then.
  - numpy 2.x / scikit-learn 1.9.1 in this environment. The legacy PCA pickles need scikit-learn 1.7.2
    and numpy < 2; loading legacy checkpoints (secondary analysis in E11, X9) will use a separate
    legacy environment rather than downgrading this one.
  - Package installed editable (pip install -e . --no-deps) so tests and scripts import `ladder` from any folder.
Deviations from the card or the plan: GNU make is not on PATH on this laptop; the Makefile is written
  and its README section lists the equivalent commands.
Not done / not verified: nothing pushed anywhere (no remote exists).
Notes: C: drive has about 39 GB free; the plan expects about 25 GB of artifacts. Keep an eye on it.
Suggested next task: T00 (no dependencies), then T03.
