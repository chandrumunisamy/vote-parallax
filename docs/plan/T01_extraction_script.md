# T01 — Write the v3 extraction script (and its Kaggle notebook wrapper)

**You are a worker with no memory of earlier sessions.** Read `plan/CLAUDE.worker.md`, then `plan/00_extraction_spec.md` in full. This card tells you what to build; the spec tells you what it must do.

| Field | Value |
|---|---|
| Experiment IDs served | E0 (extraction), and through it every experiment in `plan/02_experiment_matrix.md` |
| Size | **L** |
| Worker | **Opus 5.5, high effort** (subtle token alignment; an error here invalidates everything downstream) |
| Where | written and unit-tested on the laptop (CPU, no model weights); executed on Kaggle T4 ×2 |
| Depends on | T00 (recovered legacy driver and generations, or a written note that they are lost), T02 (repository exists) |
| Independent re-derivation | **REQUIRED**: gate G0 numbers are recomputed by task V01 in a different session from the raw chunk files |

## Goal

One script, `ladder/extract/run_extraction.py`, that for one model runs the jobs MNLI-A, SNLI-A, MNLI-C, SNLI-C and writes the arrays listed in spec §1, resumably, plus a thin notebook `kaggle/ext_template.ipynb` that calls it.

## Why

All later work is CPU-only analysis of these files. A second GPU pass would cost a week of quota, so the first pass must capture everything and must match the legacy settings (spec §2).

## Inputs

- Legacy code, **read-only**: `%USERPROFILE%\OneDrive\Desktop\crowdpool\ct_infer.py`, `ct_prompts.py`, `ct_config.py`, `data/icl_exemplars.json`.
- T00 output: `artifacts/legacy_recovered/` (driver script and `gen/*.jsonl` if found) and `docs/T00_report.md`.
- `artifacts/inputs/items_mnli.jsonl`, `items_snli.jsonl` (uid, premise, hypothesis only; built by T03).

## Outputs

- `ladder/extract/prompts.py`: prompt builders and parsers copied verbatim from legacy `ct_prompts.py` (A, C, `split_at_header`, `parse_label`, `parse_C`).
- `ladder/extract/runner.py`: model loading, generation, scoring, state capture.
- `ladder/extract/run_extraction.py`: CLI `--model {qwen,gemma,olmo,mistral,granite} --jobs mnli_A,snli_A,mnli_C,snli_C --limit N --resume-from DIR --out DIR --gate-uids FILE`.
- `ladder/extract/schema.py`: the array names, shapes and dtypes of spec §1 as one dictionary, used by writer and reader.
- `kaggle/ext_template.ipynb` and `kaggle/README_kaggle.md` (exact click-by-click run and resume steps for the student).
- `tests/test_extract_*.py`.

## Files NOT to touch

Anything in the legacy folder. Anything under `vault/`. `ladder/guard.py`. No file containing human labels may be opened by this code.

## Steps

1. Copy the legacy prompt and parser functions verbatim. Do not "improve" wording or whitespace.
2. Re-implement `tf_and_states` from `ct_infer.py:84-138` with these additions only: gather the answer-position state for all layers; take `log_softmax` of the logits row at `t*` for the `chosen` sequence in float32, compute entropy and top-64, then cast the full vector to float16; slice logits before converting to float32.
3. Keep every setting in spec §2. If T00 recovered the driver, follow it wherever it differs from the spec and list each difference in your report.
4. If `gen/*.jsonl` was recovered, add `--reuse-gen DIR` to skip generation and reuse the stored text.
5. Writer: 160-item chunks, atomic rename, `DONE.json` per job, resume by scanning `--resume-from` and `--out`.
6. Write `model_meta.json` and `unembed.npz` once per model. Print L, d, V and the projected output size first; abort above 18 GB.
7. Print seconds per item for A and for C after the first chunk.
8. Implement gate G1 (spec §5) as assertions executed on every chunk.
9. Notebook wrapper: installs nothing unless required; pins and prints library versions; runs the CLI; stops at 11 hours.

## Acceptance tests (run them; paste the output in your report)

1. `pytest tests/test_extract_prompts.py`: `md5(prompt_A(dummy))` equals the legacy `prompt_A_hash()` value obtained by importing the legacy module; `prompt_C` output is byte-identical to legacy for three dev items.
2. `pytest tests/test_extract_alignment.py`: with a tiny public tokenizer and a 2-layer random model, the answer position is the token before the first label token for all three labels, and G1 holds.
3. `pytest tests/test_extract_resume.py`: kill after chunk 1 of 3, resume, final arrays identical to an uninterrupted run.
4. `python -m ladder.extract.run_extraction --model tiny --jobs mnli_A --limit 8 --out /tmp/x` exits 0 and the output validates against `schema.py`.
5. `grep -R "label_counter\|label_dist\|majority_label" ladder/extract kaggle` returns nothing.
6. On Kaggle (student runs, worker prepares the command): G0 pilot on 48 dev uids for one model finishes and writes `gate_g0_{model}.json`.

## Report format

Follow `plan/CLAUDE.worker.md` §"Report". Additionally list every deviation from spec §2 and the measured seconds per item.
