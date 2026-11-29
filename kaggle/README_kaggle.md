# Running the extraction on Kaggle (student steps)

One notebook per model, five models: `qwen`, `gemma`, `olmo`, `mistral`, `granite`. Do the **pilot** (step 4) for one model first. Do not start the full pass for any model until its pilot says PASS or SOFT-FAIL and the supervisor has seen the seconds per item.

Menu names on kaggle.com change from time to time; if a name below does not match, use the closest one and tell the supervisor what you saw.

## 1. Once, on the laptop: build the three upload folders

```bash
cd %USERPROFILE%\FINAL_YEAR\ladder
.venv\Scripts\python.exe -m ladder.extract.make_upload
```

This writes `artifacts\kaggle_upload\` with three folders and a manifest. None contains human vote shares: the script refuses to copy an item file that has any field other than `uid`, `premise`, `hypothesis` and `premise_id`, and the legacy cache folder keeps only five arrays (ids, label, label probabilities, two hidden-state vectors).

* `ladder-code`: the extraction code (about 100 kB).
* `ladder-inputs`: the 1,599 MNLI items, the 1,514 SNLI items, the 48 pilot ids, and the stored prompt-C texts (`gen\`).
* `ladder-legacy-a`: the legacy prompt-A arrays that the pilot compares with (about 120 MB).

Run this step again whenever the code changes, and upload `ladder-code` again.

## 2. Once, on Kaggle: upload the folders as private datasets

1. kaggle.com, **Datasets**, **New Dataset**.
2. Drag in the *contents* of `artifacts\kaggle_upload\ladder-code` (the folder `ladder` must be at the top level of the dataset). Title it `ladder-code`. Visibility **Private**. Create.
3. Repeat with the contents of `artifacts\kaggle_upload\ladder-inputs` (files `items_mnli.jsonl`, `items_snli.jsonl`, `gate_uids_g0.txt` and folder `gen` at the top level). Title it `ladder-inputs`. **Private**.
4. Repeat with the contents of `artifacts\kaggle_upload\ladder-legacy-a` (the folder `vec` at the top level). Title it `ladder-legacy-a`. **Private**.

## 3. Create the notebook for one model

1. **Code**, **New Notebook**. Name it `ext-qwen` (or the model you are doing).
2. **File**, **Import Notebook**, upload `kaggle\ext_template.ipynb` from the repository.
3. Right-hand panel, **Session options**: Accelerator **GPU T4 x2**. Internet can stay off.
4. **Add Input** and add these four:
   * your datasets `ladder-code`, `ladder-inputs` and `ladder-legacy-a`;
   * the **model**, exactly the one the legacy run used: Qwen2.5 `7b-instruct` v1, Gemma-2 `gemma-2-9b-it` v2 and OLMo-2 `1124-7b-instruct` v1 come from Kaggle *Models*; Mistral-7B-Instruct-v0.3 and Granite-3.3-8B come from your dataset `consensustrap-extra-models`.
5. In the first code cell set `MODEL = "qwen"` (or `gemma`, `olmo`, `mistral`, `granite`).

## 4. Pilot (duration unknown until the first run; the run measures it)

1. Set `MODE = "g0"`.
2. **Save Version**, choose **Save & Run All (Commit)**, then **Save**.
3. When it finishes, open the version's **Output** tab and read the last cell. It prints:
   * `gate G0: PASS | SOFT-FAIL | HARD-FAIL` and three numbers (label agreement, 95th percentile of the probability difference, minimum cosine of the hidden states);
   * seconds per item for prompt A and for prompt C (prompt C is regenerated in the pilot on purpose, so this is the real generation cost);
   * a line `chat template uses a date: True|False`. It is True only for Granite (see below).
4. Send the supervisor the file `gate_g0_<model>.json` from the Output tab and the two timing lines.

What the verdict means (spec section 5):

| Verdict | What you do |
|---|---|
| PASS | Go to step 5. |
| SOFT-FAIL | Go to step 5. The v3 features are then their own consistent set; legacy checkpoints are never applied to them. |
| HARD-FAIL | **Stop.** Do not run the full pass. Send the json and the full log to the supervisor. |

Read a SOFT-FAIL with these three facts in mind (none of them is a code fault):

* **Different hardware.** The legacy features were made on one NVIDIA RTX PRO 6000 Blackwell (95 GB), recorded in the legacy notebook. Kaggle gives two T4 GPUs, so numbers can differ slightly even if everything is right. The same applies to seconds per item: T4 has no native bfloat16 support, so it may be much slower than planned.
* **Different batches.** The pilot generates its 48 items in batches of its own, not in the legacy batches, so the label-agreement row can be a little worse than the code deserves. The teacher-forced numbers (probabilities and hidden states) are not affected.
* **Granite only: the date.** Granite's chat template writes a date into the prompt. The program pins it to 2026-09-09 (the only date visible in the legacy notebook; the real date of the legacy Granite run is not recorded), so the pilot prompt can differ from the legacy prompt in those few tokens.

If the notebook says it refused to start or shows a traceback, copy the red text and send it. Do not change settings in the code.

## 5. Full pass for one model

1. Set `MODE = "full"`, `RESUME = True`.
2. **Save Version**, **Save & Run All (Commit)**.
3. The program watches the clock: it stops cleanly before starting a chunk that would not finish by `MAX_HOURS = 11` (it assumes a chunk may take 1.5 times as long as the slowest one so far). The last cell then says `stopped by the time guard`. Kaggle should keep the output of a version that ends normally; whether it keeps the output of a session that Kaggle itself stops at 12 hours has **not** been verified, which is why the program stops earlier on its own.
4. **To continue**: open the notebook, **Add Input**, choose **Notebook Output**, pick the previous version of the *same* notebook, and run step 2 again. Finished chunks are copied forward; only the missing ones are computed. The program refuses to continue if the prompts it would write differ from those in the attached output (different template, date or tokenizer). Repeat until the last cell says `finished`.
5. Check the last cell: every job shows `DONE`, the total written is below 18 GB, and the line `unembed check` does not say WARNING.

Before launching, read your weekly GPU quota and the number of sessions you may run at the same time on your Kaggle account page. The plan assumes about 30 GPU hours per week; the real figure and the concurrent-session allowance are not verified. Do not run two notebooks at once unless the page says you may.

## 6. Bring the result to the laptop

On the finished version's **Output** tab, download the folder `extraction\<model>\` (several GB). Put it in `%USERPROFILE%\FINAL_YEAR\ladder\artifacts\features_v3\<model>\` so that the folder `mnli_A\` sits directly inside. Keep the Kaggle version until the supervisor has checked the files.

## What the program does (short)

* Same settings as the legacy extraction: bfloat16, no quantisation, greedy decoding, the legacy prompts, labels scored after `LABEL:` (prompt A) or after the model's own reasoning (prompt C).
* Prompt C for MNLI re-uses the stored legacy texts (`gen\`), so the scored prefix is the legacy one (for Granite: up to the pinned date). SNLI prompt C and both prompt-A jobs are generated fresh.
* Per item it saves the final answer, the three label log-probabilities, the log-probability of every vocabulary token at the answer position, and the hidden state of every layer at that position (spec section 1).
* A chunk of 160 items is written under a temporary name and renamed when complete, so a stop at any moment loses at most one chunk.
* Exit codes: 0 finished, 2 refused to start, 3 stopped by the time guard (run again), 4 gate G0 hard-fail.
