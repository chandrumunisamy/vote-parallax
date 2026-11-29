# T00 — Recover the legacy extraction driver and generated texts

Searched on 18 Nov 2026: `%USERPROFILE%\FINAL_YEAR` (all of it, including the zips at its top level),
`%USERPROFILE%\Downloads`, `%USERPROFILE%\OneDrive\Desktop`, and the whole user folder for directories
named `{model}_C` / `{model}_B`. Search strings: `tf_and_states(`, `split_at_header(`.
Copies (never moves) are in `artifacts/legacy_recovered/`. No file was modified in place.

## Found / not found

| Item | Status | Where |
|---|---|---|
| Driver: Pass-1 panel runner | **found** | `FINAL_YEAR/consensustrap_v2/ct_run_panel.py` (conditions A, B, C, V) |
| Driver actually used on Kaggle for prompt A | **found** | Kaggle notebook `Downloads/consensustrap-exp-2.ipynb`, cell 8: writes `ct_prompts.py`, `ct_config.py`, `run_e0.py` inline and runs E0 |
| Driver actually used on Kaggle for prompts B and C | **found** | same notebook, cells 10 and 12 (`run_e1.py`, `run_e2.py`), run via `run_e1_e2_pipeline.py` (cell 17) |
| `gen/` for prompt A, 5 models | **found** (10 chunks each, 1,599 rows) | `consensustrap_v2/ctv2/gen/{model}_A/` → copied to `artifacts/legacy_recovered/gen/` |
| `gen/` for prompt C (and B), 5 models | **not on this laptop.** On Kaggle, in the student's private dataset `flyingsinclair/ctv2-complete-artifacts`, path `kaggle/working/ctv2/gen/{model}_C/` (notebook cells 32-33 list `gen=10, vec=10` for all five models) | must be downloaded by the student (see "Action for the student") |
| `pca_manifest.json` | **found** | `consensustrap_v2/pca_manifest.json` → copied |
| `ctv2/agg_cache/` | **found** (6 files, prompt C only) | `consensustrap_v2/ctv2/agg_cache/` → copied |
| `final_test_evaluation_report.json` | **not found** anywhere searched | searched by name under `FINAL_YEAR` and `OneDrive/Desktop`; nothing opened |

`consensustrap_v2/reports/` also holds `legacy_test_influence_audit_report.json` (an audit, not a scoring);
only its top-level keys were read. Its `test_set_state` field reads `quarantined_and_blinded`.

**What "not found" does and does not mean.** No local file shows that a model was scored on the MNLI
test split. A run on Kaggle would leave its report in a Kaggle notebook output, which was not searched;
the student should confirm in writing (plan task list, T00 milestone in `audit/09_status_and_plan.md` §6).

## How the legacy features were made

**Prompt text.** The notebook's inline `ct_prompts.py` (cell 8) and the local `ct_prompts.py` render
byte-identical prompts for all 1,599 items under A, B and C, and give the same `prompt_A_hash`
(`e64fca36d5cc26f8683b2a8b46a5d3e9`). They differ only in comments and in the label-parsing regex
(the local copy also accepts markdown asterisks around the label); on the 7,995 stored prompt-A
generations the two parsers agree on every item. Script: scratch `cmp_prompts.py`, run with the
legacy data file's premise and hypothesis text only.

**Data files.** sha256 of the legacy `chaosNLI_mnli_m.jsonl`, `locked_data_splits.json` and
`icl_exemplars.json` equal the values printed on Kaggle (notebook cell 52):
`8eb49b58…664d`, `af0d07f8…a33a`, `59c67c1e…9562`.

**Prompt A prefix and label** (`run_e0.py`, `ct_run_panel.py`):
- Greedy generation, at most 16 new tokens, from `chat(prompt_A(item))`.
- `label_idx = parse_label(gen, "LABEL")`. If parsing fails: `label_idx = argmax(tf_logp)`, `parse_ok = False`.
- Teacher-forced prefix = `chat + "LABEL:"` (the generation is **not** part of the prefix).
- `tf_and_states(prefix, item, None, chosen=label_idx)`; the answer position `t*` is the token just
  before the first token of `" " + LABEL[chosen]`.

**Prompt C prefix and label** (`run_e2.py`, notebook cell 12 and local copy identical in lines 1-73):
- Greedy generation, at most 256 new tokens, from `chat(prompt_C(item, EX))`, EX = the 3 fixed exemplars.
- `parse_C(gen)` gives label and reasoning. Reasoning is kept only if `reasoning_ok` and non-empty.
- Teacher-forced prefix = `chat + split_at_header(gen, "INITIAL_LABEL")`: the generation up to and
  including `INITIAL_LABEL:`; if the header is absent, the whole generation plus `"\nINITIAL_LABEL:"`.
- If `tf_and_states` raises `SpanError` or `BoundaryError` with the reasoning span, it is retried with
  `reasoning=None` (no rationale-mean region). `ct_run_panel.py` lacks this retry, so the panel runner
  is **not** the exact driver of the stored prompt-C features; `run_e2.py` is.
- Same label fallback as prompt A.

**Consequence for T01.** Prompt-C prefixes can be rebuilt exactly only from the stored `gen/{model}_C`
texts. With them, T01 can teacher-force the legacy generations and skip prompt-C generation for MNLI
(execution plan §4 item 5).

## Action for the student

Download from Kaggle the five folders `ctv2/gen/{qwen,gemma,olmo,mistral,granite}_C/` from the private
dataset `ctv2-complete-artifacts` (about 10 small jsonl files each) and place them in
`artifacts/legacy_recovered/gen/`. Then confirm in writing whether any notebook ever ran
`run_test_evaluation_v2.py --unblind-test` or `run_test_evaluation.py`.

## Report

```
Task: T00 — Recover the legacy extraction driver and generated texts
Status: PARTIAL — everything found except the prompt-C generations, which exist only on Kaggle
Files created or changed: docs/T00_report.md; artifacts/legacy_recovered/ (copies; git-ignored):
  consensustrap-exp-2.ipynb, notebook_cells/*.py, consensustrap_v2_scripts/*, gen/{model}_A/*, agg_cache/*
Acceptance tests: report lists each item with path or "not found" -> yes; no file modified in place -> yes
  (only cp and reads were used)
Numbers produced: prompt-text mismatches 0/1,599 for A, B, C; parser disagreements 0/7,995.
Decisions I made: treated the notebook (not ct_run_panel.py) as the authoritative driver, because it
  is what ran on Kaggle and its prompt-C path has a retry that ct_run_panel.py lacks.
Deviations: none.
Not done / not verified: Kaggle notebook outputs were not searched (no access from here);
  prompt-C gen texts not downloaded.
Disclosure: while locating the SNLI file for T03 I printed
  Downloads/chaosNLI_v1.0/chaosNLI_v1.0/README.txt. Its sample block shows the vote counts of one
  ChaosNLI-SNLI item (uid 193596775.jpg#3r1n). This is the dataset's public README, one item of 1,514;
  no SNLI data file was read. Recorded here so the supervisor can decide whether to exclude that uid.
Suggested next task: T03, then T01 once the prompt-C gen folders are downloaded.
```
