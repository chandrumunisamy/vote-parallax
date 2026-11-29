# T01: response to the independent review (19 Nov 2026)

Review: `docs/reviews/T01_review_report.md` (Opus 5.5, verdict "OK to run the Kaggle pilot as is"; no blocker).
Fixes written by the author session (Sonnet 5.5) after the review. They are not independently reviewed again.
Test run after the fixes: `pytest -q` -> 125 passed (104 before, 21 new in `tests/test_extract_review_fixes.py`).

| # | Finding | Action | Where |
|---|---|---|---|
| 1 | major: Granite template writes today's date into the prompt | Fixed. Date pinned to `--chat-date` (default 2026-09-09, the only date visible in the legacy notebook; the real legacy Granite date is **not recorded**). The pin is proven at start-up (two dates must render differently if the template uses a date, else the run refuses). Probe prompt hash stored in `model_meta.json`; a resumed session whose probe differs is refused. | `chatdate.py`, `runner.py`, `run_extraction.py`, decision D26 |
| 2 | major: time guard only checks the clock before a chunk | Fixed. `TimeGuard`: a chunk starts only if now + 1.5 x (slowest s/item so far x chunk size) <= deadline; first chunk of a job uses 4 x the slowest earlier rate, else 30 min. README no longer promises what Kaggle does at 12 h. | `run_extraction.py`, README step 5, decision D27 |
| 3 | major, risk: legacy features came from one RTX PRO 6000 Blackwell (95 GB), not T4 | Recorded, not a code change. README step 4 now tells the student how to read a SOFT-FAIL and seconds per item. Spec M3 should say the hardware is recorded in the notebook. | README, decision D28 |
| 4 | minor: unembed.npz omitted Granite logit scale and Gemma softcap | Fixed. `logit_scale` and `softcap` stored; whole `config.json` dict stored in `model_meta.json`; `decode_check` recomputes next-token log-probs from `unembed.npz` for 3 items per session and writes `unembed_check.json` (warning above 0.5 on the top-64 tokens; not fatal). | `models.py`, `gate.py`, `run_extraction.py` |
| 5 | minor: float32 copy of the unembedding on the GPU | Fixed. Converted to float16 on the way to the CPU. | `models.py` |
| 6 | minor: stale chunks / DONE.json from an earlier run | Fixed. Job start removes DONE.json, chunks beyond the job and temp files; `load_job` requires DONE.json and checks chunk count and uid hash. | `run_extraction.py`, `schema.py` |
| 7 | minor: attaching the legacy dataset may bring vote shares into Kaggle | Fixed. New upload folder `ladder-legacy-a` (five arrays per model, about 120 MB). README no longer attaches `ctv2-complete-artifacts`. | `make_upload.py`, README, notebook |
| 8 | minor: legacy folder case and late failure | Fixed. Case-insensitive lookup, resolved before the model loads. | `gate.py`, `run_extraction.py` |
| 9 | minor: pilot batch composition differs from legacy | Documented in README step 4. No code change. | README |
| 10 | minor: no dtype check after load | Fixed. `Runner.load` raises if the weights are not in the requested dtype. | `runner.py` |
| 11 | test gaps (M5, M6, M8, M9, M13, M17, M18, M19, M20; M12 and M16 judged redundant or equivalent) | Closed. Every one of the missed mutations is now caught (re-run on a copy of the repository: 15 of 15 by the new tests; M6 was first missed by my own new test because `unembed.npz` also uses `np.savez`, fixed and re-run). M12 stays redundant (chunk-level G1 checks the same quantity). M16 is an equivalent mutant: the final all-chunks check cannot fail after the loop. | `tests/test_extract_review_fixes.py` |
| comments | `premise_id` allowed; G0 with fewer than 48 items; clipped values not counted in `overflow` | README names `premise_id`. `compute_g0` writes a `note` when the pilot is not 48 items. The `overflow` count is left as is (clipping below -6e4 is a documented, test-pinned behaviour). | README, `gate.py` |

Not done: nothing here was run on a GPU or a real model. OLMo's Kaggle chat template differs from Hugging Face `main` (reviewer saw 12 tokens fewer on HF); the pilot's gate G0 will show whether the Kaggle copy matches the legacy prompts. Mistral and Gemma tokenizers remain unchecked (gated on Hugging Face). Whether Kaggle keeps the output of a session it stops at 12 h is unverified.
