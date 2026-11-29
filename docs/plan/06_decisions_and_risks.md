# 06 — Decisions and risks

Tags: **[FILE]** · **[WEB]** · **[INFERENCE]** · **[JUDGMENT]**. All decisions are [JUDGMENT] unless tagged otherwise. Workers append new rows; they do not rewrite old ones.

## Decision log

| # | Choice | Alternatives rejected | Reason |
|---|---|---|---|
| D1 | One new extraction pass ("v3") supplies every rung; legacy caches are frozen references | Mix legacy and new features | All rungs then come from identical forward passes, so differences between rungs cannot come from extraction drift; gate G0 measures continuity instead of assuming it |
| D2 | Save the full next-token log-probability vector (float16) and the unembedding matrix | Top-k only; recompute from hidden states later | A fixed-width, unbiased input for rung 3; storage fits (≈ 22 GB); no second GPU pass if a new idea appears |
| D3 | Save the answer-position state for every layer | Last and middle only | The layer-wise study needs it and it costs under 0.5 GB per job |
| D4 | Primary reader is linear (R-LIN) | Legacy AttnPool; MLP | Deterministic, explainable by the student, and legacy linear probes matched larger models; MLP kept as robustness, AttnPool as a pooling variant. Gate G2 can overturn this |
| D5 | Matching = same reader and preprocessing at every rung, input width equalised in X1 | Parameter-count matching across different architectures (legacy) | "Differs only in input" must be literally true |
| D6 | Premise-grouped, repeated cross-fitting on 1,275 items replaces the single 319-item validation split | Keep the legacy split | The split was reused four times; cross-fitting gives twice the precision and removes premise leakage |
| D7 | Confirmatory tests are two-sided, Holm over three | One-sided as in the legacy script | Reversals are reportable; H3 expects a null; small power cost |
| D8 | Equivalence margin ±0.004 bits | No equivalence claim; another margin | Ties "no practical difference" to annotator sampling noise; supervisor may change it before the lock |
| D9 | Confirmatory comparisons use the last layer; the best middle layer is secondary | Pick the best layer for the confirmatory test | Avoids selecting on the development data and then testing the selection |
| D10 | H2 (two-prompt outputs vs state) is confirmatory although likely null | Drop it | It is the control that changed the story; hiding a likely null would repeat the original omission [FILE: audit/08_red_team_log.md:118-120] |
| D11 | SNLI labels are scored once, in the same run as MNLI test | Use SNLI freely for development | SNLI is the only data whose labels this project has never loaded; keeping it clean is worth more than extra development data |
| D12 | New repository outside OneDrive; legacy folder read-only | Refactor in place | Legacy files carry withdrawn claims and unknown provenance; large arrays and git do not mix with sync |
| D13 | Encrypted vault with the key held by the supervisor, single-use lock file written before labels are read | Honour-system flag as in the legacy script | The legacy script can be run repeatedly [FILE: run_test_evaluation_v2.py:591-594] |
| D14 | Encoder baseline is `roberta-large-mnli` | DeBERTa-v3 checkpoints trained on more NLI data | Matches the published ChaosNLI baseline family and was fine-tuned on MNLI only [WEB: https://huggingface.co/FacebookAI/roberta-large-mnli] [WEB: https://ar5iv.labs.arxiv.org/html/2104.08676] |
| D15 | Robotics is out; AmbiK text study is a conditional branch after the final evaluation | Simulator work | See `audit/04_robotics_assessment.md` |
| D16 | Independent verification by a different session, without importing project metrics | Trust worker summaries | The first audit made errors that only re-derivation caught [FILE: audit/07_unverified_and_open_questions.md:7-18] |
| D17 | Label sealing is a separate step (`build_inputs seal`) that the student runs in their own terminal; the key is printed only there (T03, 18 Nov) | Worker session runs it and relays the key | A key printed in a chat transcript is no longer held only by the supervisor |
| D18 | Static guard scans `ladder/`, `verify/`, `kaggle/`; forbidden label names extended with `label_count`, `old_label`; only `build_inputs` may call the raw-file path functions; guard's private helpers used only in `guard.py` (T03) | Scan tests too; plan's three names only | Tests must build synthetic raw files and call the guard; the extra names carry the same information |
| D19 | Bootstrap stream `default_rng(2026)`, sign flips `default_rng([2026, 1])` (T07) | One shared generator | Independent streams; the bootstrap then reproduces the audit's interval draw for draw |
| D20 | Prompt-C features for MNLI will be teacher-forced on the legacy `gen/{model}_C` texts once downloaded from Kaggle (T00) | Regenerate prompt C | Prompt text is byte-identical across both legacy `ct_prompts.py` versions; reusing the texts removes the costliest GPU step and keeps continuity |
| D21 | Prompt A: scored prefix = chat text + `LABEL:` exactly as in the recovered driver (`run_e0.py`); the generation is not part of it. Spec section 2 and M5 describe a cut-generation prefix for A; the driver wins (T01, 19 Nov) | Follow the spec wording | The card says to follow the recovered driver; the legacy cache was made that way, so gate G0 compares like with like. M5 then applies to prompt C only; `header_found` is still stored for both |
| D22 | Stored generations are reused only for the jobs named in `--reuse-gen-jobs` (default `mnli_C`); prompt A is always regenerated (T01) | Reuse A texts too | Regenerating A is what gate G0 tests (label agreement with the legacy cache) and costs 16 new tokens per item |
| D23 | Gate G1 first-token check: per item on the float32 row with tolerance 1e-2; per chunk on stored arrays with 1e-2 + `abs(x)*2^-11` (float16 spacing); only labels whose token ids up to the answer position equal those of the hidden-state row are compared (T01) | Compare float16 values at exactly 1e-2 | A float16 log-prob below -32 has spacing 0.03, so an exact 1e-2 test on stored values could fail on correct data. Arrays `tf_first_logp`, `tf_first_id`, `tf_first_comparable` were added so V01 can repeat the check from the files |
| D24 | G0 pilot runs `mnli_A` and `mnli_C` on the 48 pilot uids (the first 48 development-pool uids, `gate_uids_g0.txt`); C is regenerated there to time generation; `unembed.npz` is skipped (T01) | Pilot on A only | The spec asks for seconds per item for A and for C; the stored-text run of C would hide the generation cost |
| D25 | The extraction package imports nothing from the rest of `ladder` (no `paths`, `yaml`, `pandas`, guard or vault), so the Kaggle code dataset is the `ladder/__init__.py` plus `ladder/extract/` (T01) | Upload the whole package | Smaller upload, and the lock and label code never leave the laptop. Tested: a run from the upload layout with pandas blocked and `ladder.paths` never imported |
| D26 | Chat-template dates are pinned: `--chat-date` (default 2026-09-09, the only date in the recovered legacy notebook; the real date of the legacy Granite run is not recorded). The pin is proven at start-up, the probe prompt hash is stored and a resumed session with a different hash is refused (T01 review finding 1) | Leave `strftime_now` live | Granite's template writes today's date; unpinned, chunks from different days differ and `mnli_C` would be scored under a system text the stored generations never saw |
| D27 | Time guard estimates chunk time (1.5 x slowest s/item x chunk size; 4 x the slowest earlier rate for a first chunk; 30 min with no data) instead of a fixed margin (T01 review finding 2) | Fixed one-hour margin | A prompt-C chunk longer than about 40 minutes could still be running when Kaggle stops the session; what Kaggle keeps then is unverified |
| D28 | The legacy features were made on one NVIDIA RTX PRO 6000 Blackwell (95 GB), recorded by the recovered notebook (cell 1 output); spec M3 says the hardware is not recorded. A G0 SOFT-FAIL on T4 x2 is read with that in mind (T01 review finding 3) | Treat any SOFT-FAIL as a code fault | Different GPU generation, device split and library versions change bfloat16 numerics; T4 also lacks native bfloat16, so seconds per item may be far above the planning guess |

## Risk register

| # | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| R1 | Legacy driver and generated texts cannot be recovered | Medium | Medium: prompt C not reproducible against legacy | D1 makes v3 self-sufficient; report agreement only |
| R2 | Gate G0 hard-fails (different hardware, revision or library) | Medium | Medium | Try float16; record; continue standalone |
| R3 | Extraction slower than estimated; quota exhausted | Medium | High on wall-clock | Job order A before C; teammate's account; resume across weeks if needed; scope unchanged |
| R4 | Gemma output exceeds 18 GB or memory on T4 ×2 | Low–Medium | Medium | Size printed before writing; slice logits before conversion; if needed write the unembedding in a separate notebook |
| R5 | A worker reads test or SNLI labels by accident | Low | Severe | Vault, AST test, review checklist; any breach is reported and the affected split is declared spent |
| R6 | Test already scored in the original working tree | Unknown | High | T00 checks for the report file; if found, MNLI test is declared spent and SNLI becomes the only confirmatory set |
| R7 | Student cannot explain the pipeline at review | Medium | High | Linear reader; `07_learning_path.md`; student runs the manual tasks and fills the review checklist |
| R8 | Worker output looks right but is wrong | Medium | High | Acceptance tests with known numbers; V01–V04; registry-only reporting |
| R9 | All higher rungs turn out equivalent to outputs | Medium–High | Low | Pre-declared as a finding (H2, H3) |
| R10 | A prior paper already has the matched read-out comparison | Medium | Medium for publication | Claim wording in `01` §2; publication branch reads the unopened papers first |
| R11 | Supervisor unavailable to sign or hold the key | Medium | Blocks the final step only | Send `01_scope_and_protocol.md` now; teammate may hold the key if the supervisor delegates in writing |
| R12 | ChaosNLI licence is non-commercial | Certain | Low | Do not redistribute data in the repository or demo; download script only [WEB: https://github.com/easonnie/ChaosNLI] |
| R13 | bfloat16 unsupported or slow on T4 | Unknown | Medium | Measured in the T04 pilot; float16 fallback compared under G0 |

## Assumptions made by the architect (unverified; each is checked by the task named)

1. The original working tree `%USERPROFILE%\FINAL_YEAR\consensustrap_v2` still exists (T00).
2. The Kaggle model inputs used originally, including the private dataset holding Mistral and Granite, can still be attached (T04).
3. Extraction takes 3–6 GPU-hours per model; no legacy timing exists (T04 measures it).
4. Gemma-2-9B has 42 layers and a 256,000-token vocabulary; its config is gated and was not opened (T01 prints the real values).
5. The number of GPU notebooks a Kaggle account may run at once is unknown (T04 records it).
6. bfloat16 runs on T4 GPUs as the legacy config implies (T04).
7. The supervisor will sign the protocol and hold the vault key (R11).
8. The teammate is willing to run notebooks from their own Kaggle account.
9. Worker-session cost per task size (S ¼, M ½–¾, L 1 window) is a guess; the Pro allowance is not published as a number.
10. The ChaosNLI repository's downloader and its mirror are acceptable sources for the SNLI file (T03 checks the hash it reports).
