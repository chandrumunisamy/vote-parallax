# Targets for the ladder repository. On Windows without GNU make, run the
# commands after each target by hand from an activated .venv.
PY ?= .venv/Scripts/python.exe

.PHONY: test guard reproduce verify tables

test:
	$(PY) -m pytest -q

guard:
	$(PY) -m pytest -q tests/test_guard_static.py tests/test_guard_runtime.py

# Development-pool tables from the registered prediction files (needs the local artifacts/ folder:
# registry.jsonl, runs/*/pred.parquet, inputs/labels_dev.parquet). Retrains nothing.
tables:
	$(PY) -m ladder.experiments.compare
	$(PY) -m ladder.experiments.iaa
	$(PY) -m ladder.experiments.figures
	$(PY) -m ladder.experiments.route configs/experiments/RT.yaml
	$(PY) -m ladder.experiments.route_sensitivity configs/experiments/RS.yaml

# Independent re-derivation of the headline numbers (imports nothing from ladder); exit 1 on mismatch.
verify:
	$(PY) verify/v03_headline.py

# Tests, every development table, then the independent check of the headline numbers.
reproduce: test tables verify

# Review-2 add-ons: router experiment, offline explorer, report numbers + PDF.
.PHONY: router explorer report
router:
	$(PY) -m ladder.experiments.route configs/experiments/RT.yaml

explorer:
	$(PY) -m ladder.explorer

report:
	$(PY) -m ladder.report
	cd docs/review2/report && pdflatex -interaction=nonstopmode report_review2.tex && pdflatex -interaction=nonstopmode report_review2.tex
