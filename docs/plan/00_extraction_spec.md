# 00 — Extraction spec ("v3 extraction")

**Read this first if you are a worker.** This file specifies one GPU pass per model that saves everything every later experiment needs. Nothing else in the project needs a GPU except one small baseline. Task card: `plan/T01_extraction_script.md`.

Tags: **[FILE: path:line]** in the legacy folder `%USERPROFILE%\OneDrive\Desktop\crowdpool` (read-only) · **[WEB: url]** opened 16 Nov 2026 · **[INFERENCE]** · **[JUDGMENT]**.

## 1. What one pass produces

One Kaggle notebook per model. It loads the model once and runs four jobs in this order (cheapest and most needed first): **MNLI-A, SNLI-A, MNLI-C, SNLI-C**. A = zero-shot prompt; C = three fixed examples + written reasoning. MNLI = 1,599 items, SNLI = 1,514 items. [WEB: https://github.com/easonnie/ChaosNLI]

Per item and job, save:

| Key | Shape, dtype | What it is | Needed by |
|---|---|---|---|
| `uid` | str | item id | all |
| `gen_text`, `parse_ok`, `header_found`, `label_idx` | str, bool, bool, int | the model's generated reply, whether the answer header was found, parsed label | rung 1 (final answer); audits |
| `tf_logp` | (3,) float32 | log-probability of each label string, renormalised over the three labels; identical definition to legacy | rung 2 |
| `tf_raw`, `tf_ntok` | (3,) float32, (3,) int8 | un-normalised summed log-prob per label and its token count | checks |
| `next_logp` | (V,) float16 | log-softmax over the **whole vocabulary** at the answer position | rung 3 |
| `next_top_ids`, `next_entropy` | (64,) int32, float32 | top-64 token ids; entropy in nats computed in float32 | inspection, demo |
| `h_all_answer_pos` | (L+1, d) float16 | hidden state at the answer position for **every** layer 0..L | rungs 4, 5; layer-wise study |
| `h_{last,mid}_{answer_pos,last_tok,item_mean,rationale_mean}` | (d,) float16 ×8 | the eight legacy vectors, same key names | reproduction gate; ablations |
| `positions`, `prefix_sha1`, `overflow` | dict, str, int | token indices, hash of the scored prefix, clip count | audits |

Once per model: `model_meta.json` (L, d, V, dtype, device map, GPU names, torch/transformers versions, model path, sha256 of config and tokenizer files, sha1 of the chat template, label token ids) and `unembed.npz` (unembedding matrix float16 plus the final-norm parameters), so layer-wise decoding can be done later without a GPU.

**The answer position** is the token just before the first label token: `t* = first_label_token_index − 1`. [FILE: ct_infer.py:113]

## 2. Settings that MUST be reproduced from the legacy extraction

| Setting | Legacy value | Source |
|---|---|---|
| Precision | `torch_dtype=bfloat16`, **no quantisation**, `device_map="auto"`; Gemma with `attn_implementation="eager"` | [FILE: ct_config.py:99-105] [FILE: ct_infer.py:37-47] |
| Tokenizer | fast tokenizer; pad token = EOS if missing; `add_special_tokens=False` everywhere | [FILE: ct_infer.py:52-54, 72, 90] |
| Chat format | one user message, `apply_chat_template(..., tokenize=False, add_generation_prompt=True)` | [FILE: ct_infer.py:63-64] |
| Prompts | `prompt_A`, `prompt_C` byte-for-byte; three fixed exemplars in order E, N, C | [FILE: ct_prompts.py:19-47] [FILE: data/icl_exemplars.json] |
| Generation | greedy (`do_sample=False`, `num_beams=1`, `repetition_penalty=1.0`), max new tokens A=16, C=256, left padding, batch 16 (Gemma 8) | [FILE: ct_config.py:112-114] [FILE: ct_infer.py:66-75] |
| Scored prefix | chat text + generated text cut just after the header colon (`LABEL:` for A, `INITIAL_LABEL:` for C); if the header is absent it is appended to the whole generation | [FILE: ct_prompts.py:135-140] [FILE: ct_tests.py:157-158] |
| Label scoring | three sequences `prefix + " " + LABEL`, right padding, sum of token log-probs over the label's tokens, then renormalise over the three labels | [FILE: ct_infer.py:89-109] |
| Layers | last = `hidden_states[L]`; mid = `hidden_states[round(2L/3)]` | [FILE: ct_infer.py:58, 130] |
| Hidden-state source row | the sequence with label index `chosen=0` appended (does not affect the answer position, which precedes the label) | [FILE: ct_infer.py:84, 112-116] |
| Storage | clip to ±6e4, float16, chunks of 160 items, items sorted by uid | [FILE: ct_config.py:115-117] [FILE: ct_infer.py:135-136] [FILE: ct_data.py:33] |

## 3. Mismatches and unknowns found in the legacy code (flagged)

| # | Issue | Consequence | Handling |
|---|---|---|---|
| M1 | **The driver that ran the extraction is not in the folder.** No file calls `Runner`, `generate` or `tf_and_states`. | We do not know for certain how the prefix was assembled for condition A, what `label_idx` holds when parsing fails, or which `chosen` was passed. | Task T00 recovers the driver from the original tree (`%USERPROFILE%\FINAL_YEAR\consensustrap_v2`) or the Kaggle notebook history. If not found, use §2 and rely on gate G0. |
| M2 | **Generated texts (`ctv2/gen/`) are missing.** Condition-C prefixes contain each model's own rationale. | Without the original text, C features match legacy only if regeneration is token-identical. | If T00 recovers `gen/`, reuse the text and skip generation. Otherwise regenerate and report agreement; do not expect C to pass the gate. |
| M3 | Original hardware and library versions are not recorded; the config mentions another GPU for a larger model. | bfloat16 results can differ slightly across GPUs and versions. | Gate G0 decides. If it fails softly, see §5. |
| M4 | Mistral and Granite were loaded from a private Kaggle dataset; the others from Kaggle Models at fixed version suffixes. | A different revision changes everything. | Use the same Kaggle inputs. [FILE: ct_config.py:55-84] Record file hashes. |
| M5 | When the header is missing, the prefix includes the model's own unparsed answer, so the "state before answering" has already seen an answer. Gemma under A parsed 94.8% of items. | A legacy property that weakens "before answering" for those items. | Reproduce it for comparability, save `header_found`, and run every headline result with and without those items (experiment X3). [FILE: audit/checks_output.txt:14] |
| M6 | Legacy code converts the whole logits tensor to float32. | Memory only. | Slice the needed positions first, then convert; values are identical. [FILE: ct_infer.py:94] |

## 4. Storage (per model, both datasets, both prompts = 6,226 item-passes)

Bytes per item-pass ≈ 2 × [(L+1)·d + V + 8·d].

| Model | L, d, V | Per item-pass | Features | + unembedding | Source of L, d, V |
|---|---|---|---|---|---|
| Qwen2.5-7B | 28, 3584, 152,064 | 569 KB | 3.5 GB | 4.6 GB | [WEB: https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/raw/main/config.json] |
| OLMo-2-7B | 32, 4096, 100,352 | 537 KB | 3.3 GB | 4.2 GB | [WEB: https://huggingface.co/allenai/OLMo-2-1124-7B-Instruct/raw/main/config.json] |
| Mistral-7B-v0.3 | 32, 4096, 32,768 | 401 KB | 2.5 GB | 2.8 GB | [WEB: https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3/raw/main/config.json] |
| Granite-3.3-8B | 40, 4096, 49,159 | 500 KB | 3.1 GB | 3.5 GB | [WEB: https://huggingface.co/ibm-granite/granite-3.3-8b-instruct/raw/main/config.json] |
| Gemma-2-9B | d = 3584; **L and V unverified** (config is gated) | ≈ 880 KB if L=42, V=256,000 | ≈ 5.5 GB | ≈ 7.3 GB | d: [FILE: reports/pretest_controls_report.json → condition_a_feature_audit.gemma] ; rest [INFERENCE] |

Total ≈ 22 GB. Each model stays under Kaggle's 20 GB saved-output limit. [WEB: https://www.kaggle.com/docs/notebooks] The script must print the real L, d, V and projected size before writing anything, and abort if the projection exceeds 18 GB.

## 5. Gates

**G0, reproduction gate (run before the full pass, per model).** Extract MNLI-A for the 48 alphabetically first dev uids and compare with the legacy cache `ctv2/vec/{model}_A`:

| Check | PASS | SOFT-FAIL | HARD-FAIL |
|---|---|---|---|
| `label_idx` agreement | ≥ 47/48 | ≥ 45/48 | below |
| max abs difference of the three label probabilities, 95th percentile over items | ≤ 0.02 | ≤ 0.05 | above |
| cosine of `h_last_answer_pos` (and `h_mid_answer_pos`), minimum over items | ≥ 0.999 | ≥ 0.98 | below |

Thresholds are [JUDGMENT]. PASS: v3 continues the legacy features. SOFT-FAIL: proceed; v3 is a new self-consistent feature set and legacy checkpoints must never be applied to it. HARD-FAIL: stop, try float16, check model revision and chat template, report.

**Design rule that makes the gate non-blocking for science:** every ladder experiment uses v3 features only, so all rungs come from the same pass and are comparable with each other whatever the gate says. Legacy caches stay frozen as a reference. [JUDGMENT]

**G1, self-consistency (every chunk):** the first-token log-prob implied by `next_logp` at each label's first token id equals the value used inside `tf_raw` to 1e-2; `h_all_answer_pos[L]` equals `h_last_answer_pos` exactly; `h_all_answer_pos[round(2L/3)]` equals `h_mid_answer_pos` exactly; all arrays finite.

## 6. Label hygiene

The Kaggle input contains **no human labels**: `items_mnli.jsonl` and `items_snli.jsonl` hold only `uid`, `premise`, `hypothesis`. Features are extracted for all items including test items; that is label-free and allowed. The three exemplars are stored as text plus label name only.

## 7. Resumable job plan

- One notebook per model: `ext-qwen`, `ext-gemma`, `ext-olmo`, `ext-mistral`, `ext-granite`. Accelerator T4 ×2 (2 GPUs, 4 CPU cores, 29 GB RAM). [WEB: https://www.kaggle.com/docs/notebooks]
- Run with **Save & Run All** so outputs persist; a run must finish within 12 hours. [WEB: https://www.kaggle.com/docs/notebooks]
- Chunks of 160 items written atomically (`.tmp` then rename), one `DONE.json` per job.
- Resume: attach the previous version's output as an input; the script treats every chunk found there as done and copies it forward.
- Time guard: stop cleanly after 11 hours of wall-clock.
- Weekly GPU quota "is 30 hours or sometimes higher"; the student must read the current figure and the concurrent-session allowance from their Kaggle account page before launching. [WEB: https://www.kaggle.com/docs/efficient-gpu-usage] Concurrency is **unverified**.
- Throughput is unknown (no legacy logs). Planning guess 3–6 GPU-hours per model. [INFERENCE] The G0 pilot must print seconds per item for A and C; `plan/05_execution_plan.md` is updated from that number.
- The laptop GPU has 8 GB of memory and cannot hold these models unquantised, so extraction is Kaggle-only. [WEB: https://www.nvidia.com/en-us/geforce/laptops/50-series/] [INFERENCE]

## 8. Extension hook (AmbiK branch)

The script takes a `task` object (prompt builder, label strings, header name). A new dataset or task adds one task file; the pass itself does not change.
