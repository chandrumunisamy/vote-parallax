# T01 independent review: extraction script

```
Reviewer model and date: Claude Opus 5.5 (claude-opus-5-5), 19 Nov 2026. Read-only review of commit 1297a8a
  (plus 74e84b9, 6f32970, which only change docs). No file other than this report was written in the repository.
  Scratch work (scripts, a copy of the repo used for mutations, three public tokenizers from Hugging Face, about
  25 MB) is in the session scratchpad, outside the repository. One side effect to disclose: two of my scratch
  scripts imported `ladder.extract` from this repository without bytecode writing switched off, which created
  `ladder/extract/__pycache__/` (5 `.pyc` files, 11:04-11:06 on 19 Nov; git-ignored, `git status` stays clean).
  I left it in place because the brief forbids deleting files; it can be removed safely.

Verdict: OK to run the Kaggle pilot as is
  (for qwen, olmo, mistral or gemma; not for granite before finding 1 is fixed). I found no blocker: nothing
  silently corrupts the v3 features, and the legacy quantities are reproduced line by line. Fix majors 1 and 2
  before any FULL pass, and read major 3 before spending quota.
```

## Findings (ranked; blocker / major / minor)

1. **[major] `ladder/extract/runner.py:91-94` (`Runner.chat`): Granite's chat template writes today's date into every prompt.**
   The Granite-3.3-8B-Instruct template on Hugging Face (`ibm-granite/granite-3.3-8b-instruct`, revision `51dd4bc`) builds a default system message `"Knowledge Cutoff Date: April 2024.\nToday's Date: " + strftime_now('%B %d, %Y') + ".\nYou are Granite, ..."` when no system message is given. I rendered it with `apply_chat_template` in this session and the output starts `...Today's Date: November 19, 2026.\nYou are Granite...`. The legacy run used the same `chat()` call, so its prompts carried *its* run date.
   Failure scenario: (a) the Granite G0 pilot scores prompts whose system text differs from the legacy prompts (different date), so the hidden-state cosines and probabilities compare different inputs and the gate partly measures the date change; (b) the full Granite pass resumed over several days (one Kaggle session per 11 h) produces chunks with different prompts inside one job, and a chunk that runs across midnight UTC mixes two dates; (c) `mnli_C` teacher-forces the legacy generations after a system message they were not generated under, so the README's claim "the scored prefix is exactly the legacy one" is false for Granite; (d) `prefix_sha1` of the same item differs between sessions. Token positions do not reveal this: with the real Granite tokenizer, `t_star`, `t_end`, `n_item`, `T` match the legacy-stored positions for 60/60 prompt-A items with today's date AND for 20/20 with a different date (`May 05, 2025`), so every date renders to the same number of tokens and nothing in the current checks would notice.
   I only checked the Hugging Face copy; whether the Kaggle copy in `consensustrap-extra-models` has the same template is unverified (its `tokenizer_config.json` sha256 will be in `model_meta.json`).
   Suggested fix: pin the date. For example, when the template contains `strftime_now`, replace the call with a fixed string literal before rendering (or render with a jinja environment whose `strftime_now` returns a constant), record the string in `model_meta.json`, and use the legacy run date if it can be recovered (the recovered notebook `consensustrap-exp-2.ipynb` holds timestamps on 2026-09-09; I did not establish that the Granite runs happened that day). Add a test that `chat()` is identical on two different system dates.

2. **[major] `ladder/extract/run_extraction.py:172` (time guard) with `kaggle/build_notebook.py` `MAX_HOURS = 11`: the guard only checks the clock before a chunk starts, with a fixed 1 h margin, whatever a chunk costs.**
   Failure scenario: a prompt-C chunk (160 items, up to 256 new tokens, Gemma batch 8) that takes longer than about 55 min (about 20 s per item; the real figure is unknown, see finding 3) starts at 10 h 58 min and is still running when Kaggle stops the session at 12 h. The finished chunks of that session are then saved only if Kaggle keeps the output of a session it stopped for time; I could not verify that it does, and the README (step 5.3) promises "the version is still saved with every finished chunk". Model loading and `unembed.npz` writing also come out of the same margin.
   Suggested fix: keep the duration of the slowest chunk computed so far (per job) and stop before a chunk when `now + 1.5 x slowest_chunk > deadline`; for the first chunk of a job with no estimate, use the other jobs' estimate scaled by `max_new`. Print the margin. Optionally lower `MAX_HOURS` after the pilot gives seconds per item.

3. **[major, risk; not a code bug] The legacy features were made on one NVIDIA RTX PRO 6000 Blackwell (95 GB), not on T4s.**
   Recovered notebook `artifacts/legacy_recovered/consensustrap-exp-2.ipynb`, output of cell 1: `Device: NVIDIA RTX PRO 6000 Blackwell Server Edition | Total VRAM: 94.97 GB`, and the cell asserts more than 80 GB. Spec M3 says the hardware is "not recorded"; T00 did not report this. The v3 plan runs bfloat16 on T4 x2 (Turing, compute capability 7.5), which has no bfloat16 tensor-core support.
   Failure scenario: (a) seconds per item on T4 in bfloat16 may be far above the planning guess (if matrix products fall back to non-tensor-core paths), which feeds finding 2; (b) G0 compares Blackwell bfloat16 numerics with Turing bfloat16 numerics on a different number of GPUs (layer split across two devices), so a SOFT-FAIL is plausible even if the code is perfect. I could not measure either (no GPU, no Kaggle).
   Suggested action: record this in spec M3 and in the pilot instructions so that a SOFT-FAIL is read correctly; look at the pilot's seconds per item before starting any full pass.

4. **[minor] `ladder/extract/models.py:118-137` (`write_unembed`) and `model_meta`: the files meant for later layer-wise decoding omit the output scaling of two models.**
   Granite divides the logits by `config.logits_scaling` (16.0 in the Hugging Face config I downloaded); Gemma-2 applies `final_logit_softcapping`. Neither value is saved: `unembed.npz` has `W_U` and the norm parameters, `model_meta.json` has only the sha256 of `config.json`. I checked with transformers 5.23.0 on a random `GraniteForCausalLM`: `lm_head(hidden_states[-1]) / 16 == logits`, `lm_head(hidden_states[-1]) != logits`.
   Failure scenario: a later CPU analysis computes `W_U @ h_all_answer_pos[L]` for Granite and gets logits 16 times too large, so its next-token distribution at the last layer does not match the stored `next_logp`.
   Suggested fix: copy the whole `config.json` dict into `model_meta.json` (it is a few kB), and add a G1-style check that `log_softmax(W_U h_L / scale)` reproduces `next_logp` for one item per model.

5. **[minor] `ladder/extract/models.py:120`: `out_emb.weight.detach().float().cpu()` makes a float32 copy of the whole unembedding matrix on the GPU before moving it.**
   For a 256,000 x 3,584 matrix (Gemma, if V = 256,000; unverified) that is about 3.7 GB extra on the GPU that holds `lm_head`. The pilot passes `--skip-unembed`, so the first time this line runs on a real model is the first full pass.
   Failure scenario: CUDA out-of-memory on Gemma at the start of the full pass, after model loading (a loud failure costing minutes, not a silent one).
   Suggested fix: `out_emb.weight.detach().to("cpu", torch.float16).numpy()`, and the same order for the norm parameters.

6. **[minor] `ladder/extract/run_extraction.py:201-209` and `ladder/extract/schema.py:136-150`: stale chunks and a stale `DONE.json` are never removed, and `load_job` reads every `chunk_*.npz` in the folder.**
   Reproduced with the tiny model in the scratchpad: a full run of 10 items (chunk size 4) followed by a `--limit 3` run into the same `--out` gives `DONE.json` with `n_items: 3` while `load_job` returns 9 items (3 new plus 6 from stale chunks 1 and 2). In the other direction a `DONE.json` from an earlier, smaller run survives a later run that stops on the time guard.
   Failure scenario on Kaggle is unlikely (the notebook writes to fresh folders), but V01 or any laptop re-run into an existing folder would silently mix runs.
   Suggested fix: at job start delete `DONE.json` and any chunk index `>= n_chunks`; in `load_job`, require `DONE.json` and check `n_chunks` and `uids_sha1` against what was loaded.

7. **[minor] `kaggle/README_kaggle.md` step 3.4 and the notebook: attaching `ctv2-complete-artifacts` probably puts human vote shares into the Kaggle input, contrary to spec section 6 ("The Kaggle input contains no human labels").**
   The legacy pipeline wrote `icl_exemplars.json` with each exemplar's `p_human` into `OUT_DIR` = `/kaggle/working/ctv2` (`ct_data.select_icl_exemplars`, default `freeze_path`), and the dataset was made from that folder. The README calls the dataset "pilot only, but harmless to keep". I could not open the Kaggle dataset, so its exact content is unverified; the extraction code does not read it.
   Suggested fix: make a small private dataset containing only `vec/{model}_A/` for the pilot, or tell the student to detach `ctv2-complete-artifacts` for the full pass.

8. **[minor] `ladder/extract/run_extraction.py:320` vs `kaggle/build_notebook.py` (discovery cell): the notebook finds the legacy folder case-insensitively (`x.lower() == f"{MODEL}_a"`), the script joins `f"{args.model}_A"` exactly, and only after both jobs have run.**
   Failure scenario: if the Kaggle dataset folder is named `Qwen_A` (as the downloaded prompt-C generation folders are named `Qwen_C`, `OLMO_C` on this laptop), the pilot runs completely, then fails with FileNotFoundError on Linux and writes no `gate_g0_*.json`. The local legacy cache uses lower-case names (`crowdpool/ctv2/vec/qwen_A`), so this probably does not happen.
   Suggested fix: resolve the folder with the same case-insensitive search the stored-generation loader uses (`items.find_gen_dir`), and check it before loading the model.

9. **[minor] G0 pilot batch composition differs from the legacy run (`--gate-uids`, `items.select`).**
   The 48 pilot uids sit at positions 2 to 60 of the legacy uid order, i.e. in legacy generation batches 0-3 of 16, mixed with test and exemplar items; the pilot generates them as 3 batches of 16 of its own. Left padding then differs, and greedy bfloat16 decoding can change a borderline reply, so the label-agreement row of G0 can be slightly worse than the code deserves. Teacher-forced numbers (`tf_logp`, all hidden states) are computed one item at a time and are not affected. Suggested handling: none needed in code; mention it when reading a label-agreement SOFT-FAIL. (The full pass uses the legacy composition exactly: 160-item chunks over all 1,599 uids sorted.)

10. **[minor] No check after loading that the weights are bfloat16 (`runner.py:84-87`).** The `dtype=` / `torch_dtype=` fallback relies on a TypeError. If some transformers version accepted and ignored `dtype=`, a 7B model would load in float32 (about 28 GB), `device_map="auto"` would offload part of it to CPU, and the run would be very slow with no error. Suggested fix: `assert next(model.parameters()).dtype == torch_dtype` in `Runner.load`.

11. **[minor, test gap] Several legacy rules can be broken without any test failing** (mutations below, all MISSED with 66 passed):
    - M5: prompt-A prefix changed to the spec wording (`chat + generation cut at LABEL:`). This is exactly the D21 decision, and nothing pins it. Scenario: a later "fix to match the spec" silently changes every prompt-A feature and makes G0 compare unlike things.
    - M8 and M13: the hidden-state row is never checked to be the `chosen` (= final label) row. Removing the argmax re-score, or taking regions from row 0, passes. Scenario: `h_*_last_tok` (the only legacy region that depends on `chosen`) comes from the wrong label's sequence for every parse failure.
    - M9: the SpanError/BoundaryError retry without the rationale is untested.
    - M17: `rfind` vs `find` for the query item block. The three exemplar uids (`65353n`, `38557n`, `48557c`) are also MNLI items; under prompt C their item block appears twice (in the examples and as the query), so `find` would put `item_mean` on the exemplar copy. No test uses an exemplar as the query.
    - M18, M19: Gemma's `attn="eager"` and generation batch 8 are not pinned by a test (only `max_new` is).
    - M20: clipping `next_logp` at -20 instead of -6e4 passes, because the tiny model's log-probs never go that low.
    - M6 (no temporary file before rename) and M16 (`DONE.json` with chunks missing) also pass; the resume tests never interrupt a write or leave a hole.
    Suggested fix: add `prefix_sha1 == sha1(chat + "LABEL:")` for prompt A; for a parse failure with argmax != 0 assert `h_last_last_tok` equals the state at `t_end` of the argmax row; a stub runner whose first `score` with a rationale raises SpanError; a prompt-C test with an exemplar as the query; pin `LOAD` and `GEN_BATCH` against `ct_config`; a G1 test with a forced very negative log-prob.

Comments (no failure scenario, for the author): README step 1 says items with "any field other than id, premise and hypothesis" are refused, but `premise_id` is also allowed; `compute_g0` does not check that it received 48 items; the clipped `next_logp` values (below -6e4) are not counted in `overflow`.

## Checked and found correct (what I verified, with the command or the lines compared)

- **`Runner.score` vs legacy `ct_infer.py:84-138`, line by line.** Same: header assert, right padding, `texts = [prefix + " " + y]`, offsets and attention mask, `cont`/`lab` rules (`o[t][0] >= P`, `o[t][1] > P + 1`), both BoundaryError conditions and the decode check, `pos = cont - 1`, sum of token log-probs, `logaddexp` renormalisation and finiteness assert, `t_star = first_lab[chosen] - 1` with both asserts, `t_end`, item block found with `rfind` and spans with interval overlap, rationale `rfind(..., 0, P)` and the ordering assert, layers `{last: L, mid: round(2L/3)}`, regions from row `chosen`, `torch.zeros(d)` when no rationale, clip at 6e4 and overflow count. Differences: (1) `logits[k, pos].float()` instead of `out.logits.float()` then slicing; elementwise conversion, so identical values; (2) `ids` and `pos` are put on the logits' device (needed with `device_map="auto"`; legacy ran on one GPU); (3) float16 cast happens in `score` rather than in the writer (same values); (4) additions only: `tf_raw`, `tf_ntok`, first-token log-prob and id, `tf_first_comparable`, the full-vocabulary row with entropy and top-64 computed in float32 then float16, `h_all` from `hs[li][chosen, t_star]`, a `len(hidden_states) == L + 1` check, `prefix_sha1`. None of the additions feeds back into `tf_logp` or the eight `h_*` vectors. The author's claim in the runner docstring is accurate.
- **Real-tokenizer positions against legacy-stored positions.** The legacy `gen/*.jsonl` rows store `positions` (`t_star`, `t_end`, `n_item`, `n_rat`, `T`) from the original run. With the Hugging Face tokenizers and a 1-layer random model of the right vocabulary size, `Runner.score` (prompt A: `chat + "LABEL:"`, `chosen` = stored `label_idx`; prompt C: `chat + split_at_header(gen)`, stored reasoning) reproduces them exactly: Qwen A 60/60, Qwen C 15/15, Granite A 60/60, Granite C 15/15 (rationale spans included). OLMo A 0/60: the current Hugging Face OLMo-2 template gives prompts 12 tokens shorter than the legacy ones, so the Kaggle copy's template differs from Hugging Face `main`; this says nothing about T01 but shows that the pinned Kaggle model version matters. Mistral and Gemma tokenizers are gated; not checked. Script: scratchpad `positions_check.py`.
- **`process_item` vs `run_e0.py` / `run_e2.py`** (notebook cells 8 and 12; the local copies in `consensustrap_v2_scripts` are identical apart from the post-run analysis). Prefix A = `chat + "LABEL:"`; prefix C = `chat + split_at_header(gen, "INITIAL_LABEL")`; reasoning kept only if `reasoning_ok` and non-empty after strip; first score with `chosen = lab or 0`; retry without rationale on SpanError/BoundaryError (and the retried `reasoning = None` carries into the re-score, as in legacy); on parse failure `lab = argmax(tf_logp)` and re-score with `chosen = lab` only if `lab != 0`. Same semantics. `ct_run_panel.py` also uses `chat + "LABEL:"` for A, so D21 does not depend on which driver made the cache.
- **D21 (prompt-A prefix).** Correct: both recovered drivers score A after `chat + "LABEL:"`, T00 documents that `run_e0.py` produced the A cache, and the position check above (legacy `T` reproduced with the generation excluded from the prefix) confirms it independently. The spec row and M5 are wrong for prompt A and should be corrected.
- **Parsers against what the legacy run actually stored.** For all 5 models x 1,599 items, A and C: `prompts.parse_label` gives `parse_ok` and (where parsed) `label_idx` equal to the values stored in the legacy `gen` rows (0 mismatches of 15,990); for C the parsed rationale equals the stored `reasoning` on every row. The notebook's inline `ct_prompts.py` (cell 8) has a narrower label regex than the copied `crowdpool` version (no `*` around the label); on the same stored texts it also gives 0 mismatches, so the choice of version makes no difference on this data. Script: scratchpad `parse_vs_stored.py`.
- **`prompts.py` verbatim block.** Compared with `crowdpool/ct_prompts.py` by eye and by the existing substring test: identical (including comments). `TASKS`: A header `LABEL`, `max_new` 16; C header `INITIAL_LABEL`, `max_new` 256 (legacy `MAX_NEW`). `GEN_KWARGS`, `GEN_BATCH` (16, Gemma 8), `LOAD` (bfloat16, Gemma eager, no quantisation) equal `ct_config.py:99-114`. `icl_exemplars.json` uid/premise/hypothesis equal the legacy file for all three labels and carry no vote shares (checked with a script that printed only booleans and key names).
- **Layer convention.** With transformers 5.23.0, `len(hidden_states) == L + 1` and `lm_head(hidden_states[-1]) == logits` for Llama and Gemma-2 (random small models), i.e. the last entry is after the final norm, matching the legacy `LAYER_SPEC`. `mid_layer` = `int(round(2L/3))`; for L = 28, 32, 40, 42 there is no .5 case, so Python's rounding rule does not matter.
- **Gates.** G0 thresholds and directions match spec section 5 (`>=` 47/48 and 45/48; `<=` 0.02 and 0.05 on the 95th percentile of the per-item max absolute probability difference; `>=` 0.999 and 0.98 on the minimum cosine over both layers); overall = worst row. NaN metrics fall to HARD-FAIL (comparisons with NaN are false). G1: per item on the float32 row at 1e-2, per chunk on stored arrays with 1e-2 + |x| 2^-11, which is the float16 half-spacing bound; layer identities exact; finiteness of every float array; plus renormalisation and top-1 checks. D23 restricts the first-token check to labels whose ids up to t* equal the hidden-state row; for the `chosen` label the check compares a row with itself (always 0), so G1's first-token part detects position misalignment between `t_star` and `pos`, which is its purpose (mutations M1 and M10 are caught). I could not construct inputs that make G0 pass wrongly; the closest is that `compute_g0` accepts fewer than 48 items (e.g. a pilot run with `--limit`), which changes what the fraction thresholds mean.
- **Devices with `device_map="auto"`.** `ids`, `pos` and the `arange` index live on the logits' device; `torch.equal` compares two slices of the same tensor; hidden states are moved to CPU layer by layer before stacking; `generate` sends inputs to the first parameter's device. No mixed-device operation found by reading; not run on two GPUs.
- **Resume.** Writes go to `.tmp.npz` then `os.replace`; a chunk is reused only if it loads, validates against the schema for the current L, d, V and holds exactly the expected uids; copies from `--resume-from` also go through a temporary name; `DONE.json` is written only after every chunk re-validates. A changed item list or chunk size changes the uid lists and forces recomputation (`test_chunk_with_other_uids_is_not_reused`). `--resume-from` accepts both `DIR` and `DIR/model`. The notebook picks the attached previous output with the most chunk files.
- **Chunk composition.** Items sorted by uid (`items.load_items`), premise/hypothesis stripped as in `ct_data.load_items`, 160 per chunk, generation in batches of 16 (Gemma 8) in that order: the same as legacy for the full MNLI pass.
- **Label hygiene.** `items.load_items` whitelists `uid, premise, hypothesis, premise_id` and raises on anything else; `make_upload` calls it before copying. I opened the current `artifacts/kaggle_upload/`: item files hold only those four fields (1,599 and 1,514 rows); `gate_uids_g0.txt` holds 48 sorted uids, all in the item file; the 50 generation files hold `uid, gen, label_idx, reasoning, change, parse_ok, positions` (the model's own outputs; `label_idx` there is the model's label, not a human one), 1,599 uids per model, five distinct generation sets; the code folder is byte-identical to `ladder/__init__.py` and `ladder/extract/*`. The grep of acceptance test 5 is clean. No extraction code path opens `vault/` or `labels_dev.parquet`.
- **Size projection.** `projected_bytes` = 2[(L+1)d + V + 8d] per item-pass (+2 kB) + 2Vd, the spec formula; the 18 GB check happens before anything is written.

## Could not check (and why)

- Anything on a real model, a GPU, bfloat16, two devices, or Kaggle (no GPU, no Kaggle access by rule): G1 at 1e-2 on bfloat16 GPU logits, memory with `output_hidden_states=True` for long prompt-C sequences and Gemma's vocabulary, seconds per item, whether Kaggle keeps the output of a session stopped at 12 h, whether `File > Import Notebook` and "Add Input > Notebook Output > specific version" work as the README says.
- Mistral and Gemma tokenizers and templates (gated on Hugging Face; I did not request access). OLMo: the Hugging Face template is not the one the legacy run used (finding under "Checked"), so OLMo positions could not be confirmed.
- Whether the Kaggle copies of the Granite and OLMo models have the same chat templates as Hugging Face `main`.
- The content of the Kaggle dataset `ctv2-complete-artifacts` (finding 7).
- Behaviour under older transformers versions (the `dtype=` fallback, hidden-state conventions); only 5.23.0 is installed here.
- The legacy run date(s) needed to pin Granite's date (finding 1).

## Mutation results (mutation -> caught by which test, or MISSED)

Each mutation was applied to a copy of `ladder/`, `tests/`, `kaggle/`, `configs/` and the label-free inputs in the
scratchpad (no `vault/`, no `labels_dev.parquet`), then `pytest tests/test_extract_*.py` was run, then the file was
restored. Script: scratchpad `mutate.py`. "Caught" lists the failing test functions (one per test function, not
per tokenizer variant).

| # | Mutation | Result |
|---|---|---|
| M1 | `t_star = first_lab[chosen] - 2` (answer position one further back) | CAUGHT, 16 failed + 6 errors: `test_answer_position_is_token_before_first_label_token`, `test_condition_c_prefix_cut_and_rationale_span`, `test_g1_holds_on_a_built_chunk_and_detects_corruption`, plus every end-to-end run via G1 |
| M2 | "last" = `hidden_states[L-1]` | CAUGHT, 8 failed + 6 errors: `test_g1_holds_on_a_built_chunk_and_detects_corruption` and the end-to-end runs (G1 layer identity) |
| M3 | `mid_layer` = floor(2L/3) | CAUGHT: `test_schema_has_the_spec_keys` (pins L = 28, 32, 40) |
| M4 | prompt-C prefix = chat + whole generation + `\nINITIAL_LABEL:` | CAUGHT: `test_condition_c_prefix_cut_and_rationale_span` (4 variants) |
| M21 | prompt-C prefix altered after the cut (`INITIAL_LABEL :`) | CAUGHT: same test (prefix_sha1) |
| M22 | label-token rule `o[t][1] > P` (drop the `+1`) | CAUGHT: `test_answer_position_is_token_before_first_label_token` (one tokenizer variant only) |
| M23 | boundary rule `o[cont[0]][0] > P` (drop the `+1`) | CAUGHT, 19 failed + 6 errors |
| M5 | prompt-A prefix = chat + generation cut at `LABEL:` (spec wording) | **MISSED** |
| M6 | `np.savez` straight to the final name (no `.tmp` + rename) | **MISSED** |
| M7 | G0 comparisons `>` instead of `>=` | CAUGHT: `test_g0_label_agreement_thresholds` |
| M8 | no re-score with the argmax label after a parse failure | **MISSED** |
| M9 | SpanError/BoundaryError retry removed | **MISSED** |
| M10 | next-token row taken at `t* + 1` | CAUGHT: `test_states_equal_a_prefix_only_forward_pass`, G1 tests, end-to-end runs |
| M11 | resume accepts a chunk whatever its uids | CAUGHT: `test_chunk_with_other_uids_is_not_reused` |
| M12 | per-item G1 never raises | **MISSED** (the chunk-level G1 checks the same quantity, so this is redundancy, not a gap) |
| M13 | regions taken from row 0 instead of row `chosen` | **MISSED** |
| M14 | G0 uses the 50th instead of the 95th percentile | CAUGHT: `test_g0_probability_difference_thresholds` |
| M15 | G0 cosine on the last layer only | CAUGHT: `test_g0_cosine_thresholds_and_overall_is_the_worst` |
| M16 | `DONE.json` written even when chunks are missing | **MISSED** |
| M17 | query item block found with `find` instead of `rfind` | **MISSED** |
| M18 | Gemma without `attn_implementation="eager"` | **MISSED** |
| M19 | Gemma generation batch 16 instead of 8 | **MISSED** |
| M20 | `next_logp` clipped at -20 instead of -6e4 | **MISSED** |

Summary: 14 of 23 caught. Everything that moves the answer position, the layers, the prompt-C prefix or the G0
thresholds is caught. The misses are the `chosen`-row logic, the prompt-A prefix decision, the retry, the
exemplar-as-query case, the Gemma settings, and crash-time file handling (finding 11).

## Differences between the author's report and what I found

- The report says no real tokenizer was used. I ran the real Qwen and Granite tokenizers: answer positions, item and rationale spans and sequence lengths equal the legacy-stored values exactly (counts above). This is stronger evidence for the alignment code than the tiny-model tests.
- The report does not mention the Granite date (finding 1), the legacy Blackwell GPU (finding 3), the missing logit scale factors (finding 4), the GPU float32 copy in `write_unembed` (finding 5), or the fixed-margin time guard (finding 2). README step 5.3's "the version is still saved with every finished chunk" depends on finding 2 and on unverified Kaggle behaviour.
- "parse_C identical to the legacy module on all 7,995 stored prompt-C generations": confirmed, and in addition the parser reproduces the labels, parse flags and rationales that the legacy run itself stored.
- "Mutation check: shifting t* by one makes these tests fail": confirmed (M1, and M10 for the next-token row). The report does not say that the `chosen`-row logic, the prompt-A prefix and the retry are untested (finding 11).
- Spec M3 says the legacy hardware is not recorded; the recovered notebook records it (finding 3). This is a gap in T00 and the spec rather than in the T01 report.
- Acceptance test 4 in the report uses `/tmp/x4`; I did not re-run that exact command, but the same flow runs inside `test_acceptance_command_output_validates_against_schema`, which passes.
- Test counts: the report says 104 passed and 66 extraction tests; I get the same.

## Test run output (pasted)

Run in the real repository (read-only: bytecode writing and the pytest cache were switched off), 19 Nov 2026,
transformers 5.23.0, torch 2.15.0+cpu, tokenizers 0.23.3. `-o addopts=""` only removes the project's default `-q`
so that the summary line prints.

```
$ PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 .venv/Scripts/python.exe -m pytest -q -p no:cacheprovider -o addopts="" -rs
........................................................................ [ 69%]
................................                                         [100%]
104 passed in 26.62s

$ PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 .venv/Scripts/python.exe -m pytest tests/test_extract_alignment.py tests/test_extract_cli.py tests/test_extract_prompts.py tests/test_extract_resume.py -q -o addopts="" -p no:cacheprovider -rs
..................................................................       [100%]
66 passed in 17.60s
```

No skips were reported (`-rs` printed nothing), so the tests that need the legacy folder, the stored generations
and the real item files all ran. `git status --short` was empty after the runs.
