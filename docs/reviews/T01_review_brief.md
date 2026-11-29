# Independent review of T01 (extraction script): brief for the reviewer session

You are an **independent reviewer**. You did not write this code and you have not seen the chat that produced it. Your job is to find what is wrong, not to confirm that it works. The author's report is `docs/reports/T01_report.md`; read it last, after you have formed your own view, and treat every claim in it as unverified until you have checked it.

## Rules

- **Read-only.** Do not edit, move or delete any file except your own report `docs/reviews/T01_review_report.md`. Do not run `git commit`, `git add` or any git command that changes state. Propose fixes in the report; the student decides.
- The legacy folder `%USERPROFILE%\OneDrive\Desktop\crowdpool` is read-only. Do not write anything there. (The tests import legacy modules with bytecode writing off and `CT_OUT` pointed to a temp folder; keep it that way if you import them yourself.)
- **No labels.** Never open `vault/`, `artifacts/inputs/labels_dev.parquet`, `%USERPROFILE%\Downloads`, or any ChaosNLI raw file, and never run `ladder.build_inputs`, `ladder.guard` (other than its tests) or `ladder.final_eval`. Item files (`artifacts/inputs/items_*.jsonl`) are label-free and fine to read.
- No GPU jobs, no downloads over 1 GB, no Kaggle access. A CPU torch and transformers are already installed in `.venv`.
- Run Python through `%USERPROFILE%\FINAL_YEAR\ladder\.venv\Scripts\python.exe`. Set `PYTHONIOENCODING=utf-8`.
- Do not state a number you did not compute or open. If you could not check something, say so.

## What to read

1. `docs/plan/T01_extraction_script.md` (the task card) and `docs/plan/00_extraction_spec.md` (the spec; sections 1, 2, 3, 5, 6, 7 matter most).
2. `docs/plan/CLAUDE.worker.md` (the standing rules the author had to obey).
3. The code under review: `ladder/extract/` (`prompts.py`, `runner.py`, `schema.py`, `items.py`, `gate.py`, `models.py`, `run_extraction.py`, `make_upload.py`, `icl_exemplars.json`), `kaggle/` (`build_notebook.py`, `ext_template.ipynb`, `README_kaggle.md`), and the tests `tests/test_extract_*.py`, `tests/_extract_common.py`.
4. The legacy code it must match, all read-only:
   - `%USERPROFILE%\OneDrive\Desktop\crowdpool\ct_infer.py`, `ct_prompts.py`, `ct_config.py`;
   - the drivers that actually ran on Kaggle: `artifacts/legacy_recovered/notebook_cells/inline_cell08__run_e0.py` (prompt A) and `writefile_cell12__run_e2.py` (prompt C);
   - `docs/T00_report.md` (what was recovered and how the legacy features were made).

## What to check (in this order)

**A. Faithfulness to the legacy extraction** (an error here invalidates every later result)
1. `Runner.score` against `ct_infer.py` `tf_and_states` line by line. List every difference. The author claims the only changes are: all-layer hidden state at the answer position, full-vocabulary log-softmax with entropy and top-64, per-label raw/ntok/first-token values, and slicing logits before converting to float32. Is that true? Does each addition leave the legacy quantities (`tf_logp`, the eight `h_*` vectors) numerically unchanged?
2. `process_item` against `run_e0.py` and `run_e2.py`: prefix construction for A and C, label rule when parsing fails, the rationale retry on `SpanError`/`BoundaryError`, `chosen` handling and the re-score when `argmax != 0`.
3. Spec section 2, setting by setting (precision, tokenizer, chat template, prompts, generation settings and batch sizes, scored prefix, label scoring, layers, hidden-state source row, storage). For each: matches, differs, or cannot tell. The author chose the recovered driver over the spec wording for the prompt-A prefix (decision D21 in `docs/plan/06_decisions_and_risks.md`): judge whether that is right using `docs/T00_report.md` and the notebook cells.
4. `prompts.py`: is the verbatim block really verbatim, and are `TASKS` (header, `max_new`) correct?
5. Layer indexing: `mid_layer`, `hidden_states` length, what "last" means for models whose last hidden state is post-norm or not.

**B. Gates**
6. `gate.py` against spec section 5: thresholds, directions, the label-agreement fractions (47/48, 45/48), the use of `abs`, percentile definition, which keys are compared. Are G0 and G1 able to fail when they should? Try to construct inputs that wrongly pass.
7. The G1 design decisions in D23 (float16 allowance, comparable-label rule). Is anything weakened that should not be?

**C. Real-model risks that the tiny-model tests cannot see.** Think about each and say whether the code handles it:
8. `device_map="auto"` across two GPUs: tensor devices in `score` (`logits`, `ids`, `pos`, hidden states, `torch.equal`), `generate`.
9. bfloat16 CPU/GPU conversions (`.float()`, `.numpy()` on bf16), memory use with `output_hidden_states=True` for a C prompt, and for Gemma with a 256k vocabulary (a float32 row is 1 MB; the full `logits` tensor stays in bf16).
10. Tokenizers: offsets, leading-space handling, `add_special_tokens=False`, chat templates that include BOS text, Gemma's `<bos>`.
11. Transformers version differences (`dtype` vs `torch_dtype`, `get_output_embeddings`, tied embeddings, `model.model.norm` for all five models).
12. `models.write_unembed`/`model_meta`, size projection, the 18 GB guard, Kaggle's 20 GB output limit.

**D. Engineering**
13. Resume and atomic writes in `run_extraction.run_job`: crash points, partial files, `DONE.json` only when complete, a changed item list or chunk size, `--resume-from` layout, time guard exit code, `max_chunks`. Anything that can silently produce a wrong or duplicated chunk is a blocker.
14. Item ordering and chunk composition versus legacy (sorted by uid; legacy chunks of 160; generation batches within a chunk). Does `--limit` or `--gate-uids` change composition in a way that matters for G0?
15. Label hygiene: can any code path read a human label? `items.load_items` field check, `make_upload`, the notebook, the stored-generation files. Confirm the uploaded folders (`artifacts/kaggle_upload/`, rebuilt by `make_upload`) contain no label-bearing field (open them; they are small).
16. `kaggle/ext_template.ipynb` and `README_kaggle.md`: would a first-time user following them succeed? Wrong names, missing inputs, steps in the wrong order, claims about Kaggle that are not verified.

**E. Tests**
17. Run `pytest -q` (expect 104 passed; report what you get) and `pytest tests/test_extract_*.py -q`.
18. Judge the tests critically: which important behaviour has no test, and which assertions are vacuous? Try at least **three mutations** of the code (for example: shift the answer position, use `hidden_states[L-1]` as "last", drop the `+1` in a threshold, change the prefix for prompt C, skip the atomic rename). Do each on a **copy** of the repository in your scratchpad folder (never in the real tree), run the tests, and record which mutations the tests catch and which they miss.

## Deliverable

Write `docs/reviews/T01_review_report.md` with exactly these parts:

```
Reviewer model and date:
Verdict: ONE OF
  - OK to run the Kaggle pilot as is
  - Fix the blockers below first
  - Not safe to run
Findings (ranked; blocker / major / minor):
  1. [severity] file:line, what is wrong, a concrete failure scenario (inputs -> wrong output), suggested fix
  ...
Checked and found correct (list what you verified, with the command or the lines you compared):
Could not check (and why):
Mutation results (mutation -> caught by which test, or MISSED):
Differences between the author's report and what you found:
Test run output (pasted):
```

A finding without a concrete failure scenario is a comment, not a finding: label it "minor" or leave it out. Do not pad the report with praise. If you find nothing in an area, say what you tried.
