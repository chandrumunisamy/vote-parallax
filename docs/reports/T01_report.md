Task: T01 — Extraction script and Kaggle notebook wrapper
Status: DONE on the laptop (CPU, tiny random model). NOT run on a real model or a GPU. [VERIFY by V01] pending.

Files created or changed:
  ladder/extract/prompts.py       prompt A, prompt C, parsers, split_at_header copied verbatim from legacy ct_prompts.py; Task records
  ladder/extract/icl_exemplars.json   the 3 fixed exemplars (uid, premise, hypothesis only; vote shares not copied)
  ladder/extract/runner.py        Runner: load, chat, generate, score (= legacy tf_and_states + additions)
  ladder/extract/schema.py        array names, shapes, dtypes (spec section 1); validate_arrays, load_job
  ladder/extract/items.py         label-free item loader (refuses any other field), exemplars, stored generations
  ladder/extract/gate.py          gate G1 (per item and per chunk) and gate G0 (compute and write json)
  ladder/extract/models.py        Kaggle model paths (legacy candidates), model_meta.json, unembed.npz, size projection, tiny test model
  ladder/extract/run_extraction.py   the CLI: jobs, chunks, resume, time guard, size guard
  ladder/extract/make_upload.py   builds artifacts/kaggle_upload/{ladder-code,ladder-inputs} + manifest
  kaggle/build_notebook.py, kaggle/ext_template.ipynb, kaggle/README_kaggle.md
  tests/_extract_common.py, tests/test_extract_{prompts,alignment,resume,cli}.py
  requirements.lock (torch 2.15.0+cpu, transformers 5.23.0 and their dependencies added; CPU wheel index line on top)
  docs/plan/06_decisions_and_risks.md (D21-D25), docs/STATUS_execution.md, docs/review_log.md (earlier commit)

Acceptance tests (commands run on 19 Nov 2026; output pasted):
  1. pytest tests/test_extract_prompts.py            -> 7 passed
       prompt_A_hash() equals legacy prompt_A_hash() equals e64fca36d5cc26f8683b2a8b46a5d3e9 (docs/T00_report.md value)
       prompt_A and prompt_C byte-identical to legacy for 25 items; icl_block identical
       parse_label, split_at_header, parse_C identical to the legacy module on all 7,995 stored prompt-A and all
       7,995 stored prompt-C generations (5 models x 1,599)
       the verbatim block is a substring-copy of the legacy source (4 segments)
  2. pytest tests/test_extract_alignment.py          -> 24 passed (6 tests x 4 tokenizer variants)
       variants: one-token labels; labels split into 2-3 pieces with a bare-space token before them; offsets with
       and without the leading space. Checked: answer position equals an independently written rule; label tokens
       follow it and the prefix ends at "LABEL:"; the state at t* and the next-token distribution equal a
       forward pass over the prefix alone (causality) for all three chosen labels; tf_raw/tf_logp equal a token-by-token
       recomputation; G1 holds on a built chunk and fails when a hidden state or a stored log-prob is altered;
       prompt C: prefix cut after INITIAL_LABEL:, rationale span found, parse failure falls back to argmax.
       Mutation check: shifting t* by one makes these tests fail (done once by hand, then restored).
  3. pytest tests/test_extract_resume.py             -> 8 passed
       stop after chunk 1 of 3 then resume in the same folder; resume from a previous output folder (2 chunks copied
       forward, 1 computed); both give arrays bit-identical to the uninterrupted run (every key, every chunk);
       truncated chunk is recomputed; leftover .tmp.npz ignored; chunk with other uids not reused;
       time guard (exit 3, nothing written); size guard (exit 2, nothing written); --skip-unembed.
  4. python -m ladder.extract.run_extraction --model tiny --jobs mnli_A --limit 8 --out /tmp/x4
       -> exit 0; output validated against schema.py by tests/test_extract_cli.py::test_acceptance_command_output_validates_against_schema
       last lines of the run: "[tiny][mnli_A] chunk 000/0 8 items in 0.2s | parse_ok 0.0% | ... | G1 max dev 0.0019", "DONE: 1 chunks computed"
  5. grep -R "label_counter\|label_dist\|majority_label" ladder/extract kaggle   -> no output (exit 1)
  6. Kaggle G0 pilot: NOT RUN (student step, kaggle/README_kaggle.md section 4).
  Full suite: pytest -q -> 104 passed (38 earlier + 66 new), including the guard tests.
  Extra: tests/test_extract_cli.py also covers G0 thresholds (47/48 and 45/48 label agreement, 0.02 and 0.05 probability
  difference, 0.999 and 0.98 cosine), the real legacy cache format (qwen_A, 1,599 rows), the stored-generation path,
  the size projection against the spec table (569 KB per item-pass for Qwen; about 880 KB for Gemma if L=42, V=256000),
  the upload folders, and the notebook (cells compile; discovery cell run against a fake /kaggle/input).
  Standalone check: a run from artifacts/kaggle_upload/ladder-code with pandas blocked exits 0 and never imports ladder.paths.

Numbers produced: none from a real model. Test counts and the prompt hash above.

Decisions I made (also in docs/plan/06_decisions_and_risks.md D21-D25):
  1. Prompt A prefix = chat + "LABEL:" (recovered driver), not the cut generation described in spec section 2 / M5.
  2. Stored generations reused for mnli_C only (flag); prompt A and SNLI C are generated.
  3. G1 at chunk level allows float16 storage rounding; labels are compared only where the token ids up to the answer
     position match the hidden-state row; extra arrays tf_first_logp, tf_first_id, tf_first_comparable store this.
  4. Pilot = mnli_A + mnli_C on 48 uids, C regenerated (timing), unembed skipped; gate_uids_g0.txt = first 48 development-pool uids.
  5. The package is self-contained so the Kaggle code upload is small and carries no lock or label code.
  6. `overflow` counts clipped values over all stored hidden vectors, including the all-layer array.
  7. On resume a chunk is accepted only if it loads, matches the schema and holds exactly the expected uids.
  8. Model vocabulary V is read from the output embedding (it can be larger than the tokenizer length).

Deviations from the card or the plan:
  - Spec section 2 row "Scored prefix" for prompt A (see decision 1). Recovered driver followed, as card step 3 says.
  - Extra files and flags beyond the card: items.py, gate.py, models.py, make_upload.py, build_notebook.py,
    --chunk-size, --max-hours, --max-gb, --max-chunks (test hook), --skip-unembed, --reuse-gen-jobs, --g0-legacy-vec.
  - Added arrays beyond spec section 1: has_rationale (legacy field), tf_first_*.
  - Acceptance test 6 not run (needs Kaggle).

Not done / not verified:
  - Nothing here ran on a real model, a real tokenizer of the panel, bfloat16 or a GPU. The scoring logic is the legacy
    logic, but tokenizer behaviour (offsets, label splitting) for Qwen, Gemma, OLMo, Mistral and Granite is untested here.
  - Gate G1 at 1e-2 on bfloat16 GPU logits is untested. If it fires, the run stops at the first chunk with a G1Error naming the item; the pilot will show this.
  - Gemma-2-9B layer count and vocabulary size are still unverified (the script prints and records the real values).
  - Seconds per item are unknown (tiny model numbers mean nothing). The pilot measures them.
  - Library versions differ between this laptop (transformers 5.23.0, torch 2.15.0+cpu) and Kaggle; the run prints and
    records Kaggle's. The loader tries `dtype=` first and falls back to `torch_dtype=`.
  - Whether the pilot comparison with the legacy cache passes depends on GPU and library versions (spec M3).
  - The Kaggle notebook cells were compiled and the discovery cell was run on a fake layout; the notebook has not run on Kaggle.
  - V01 (independent re-derivation of the gate numbers from the chunk files) is a separate session.

Suggested next task: student runs the pilot for one model (kaggle/README_kaggle.md); V01 in a fresh session; meanwhile T08/T06 (laptop only).

Addendum, 19 Nov 2026 (after the independent review): see docs/reviews/T01_review_response.md. Findings 1-2 and 4-8, 10 and 11 were fixed
(Granite date pin, estimate-based time guard, unembedding scale and check, stale-chunk cleanup, slim legacy-cache dataset, dtype check,
21 new tests); findings 3 and 9 are documented in the README and decisions D26-D28. pytest -q: 125 passed. The test counts and the
"Not done / not verified" list above still stand for everything that needs a GPU, a real model or Kaggle.
