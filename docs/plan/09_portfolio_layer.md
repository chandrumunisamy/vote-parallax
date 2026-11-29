# 09 — Portfolio layer (optional, lowest priority)

Start only after T17. Task T20 in `plan/04_tasks.md`. Nothing here may change results.

## Repository polish
- `README.md`: the objective sentence, the ladder figure, the results table with intervals, "how to reproduce in three commands", and a "what this is not" paragraph naming Human-Residual Steering as prior work and stating that this is a matched read-out comparison.
- `docs/`: protocol, review log, verification outputs. These show process, which is what an engineering interviewer looks for.
- Continuous integration: GitHub Actions running `pytest` (including the guard tests) on every push.
- No data in the repository: ChaosNLI is licensed for non-commercial use, so ship a download script and hashes only. [WEB: https://github.com/easonnie/ChaosNLI]
- Tag `v1.0-locked` at the protocol commit and `v1.0-results` after the final evaluation.

## Small demo
- A static page or a small Gradio app that loads **precomputed** predictions for about 30 development items (never test or SNLI items): shows the premise and hypothesis, the human split, and each rung's predicted split with votes misplaced.
- No live model: the LLMs do not fit on free hosting, and the laptop GPU has 8 GB. [WEB: https://www.nvidia.com/en-us/geforce/laptops/50-series/]
- Item texts shown in the demo count as redistributing data; keep the selection small and link to the source, or ask the supervisor first.

## CV lines (write only what is true at the time)
- "Designed and ran a matched comparison of what final answers, confidences and internal states of five open LLMs reveal about human label disagreement; locked evaluation protocol with independent verification."
- "Built a reproducible pipeline (extraction on Kaggle GPUs, cross-fitted readers, results registry, single-use test lock)."
