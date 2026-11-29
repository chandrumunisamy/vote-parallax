# 07 — Learning path for the student

Purpose: you must be able to explain every phase to your supervisor without an AI in the room. Do not start a phase's worker tasks until you can answer its three questions aloud. Decisions (D-numbers) are in `plan/06_decisions_and_risks.md`. Plain-language background: `audit/09_status_and_plan.md`.

---

## Phase 1 — Extraction (T00–T05)

**Five concepts**
1. **Token and position.** A model reads text as tokens; "the answer position" is the token just before the label is written.
2. **Hidden state.** At every layer and position the model holds a vector of a few thousand numbers; we save the one at the answer position.
3. **Logits and the next-token distribution.** The last hidden state is turned into a score for every vocabulary word; softmax makes them probabilities.
4. **Teacher forcing.** We append each label ourselves and read how probable the model found it, instead of letting it generate.
5. **Greedy decoding and determinism.** Always taking the most probable token makes generation repeatable, except for tiny hardware differences.

**Why it is designed this way**
- *One new pass for everything (D1).* If different rungs came from different runs, any difference between rungs could be an accident of the run. Taking all rungs from the same forward pass removes that doubt. The old files are kept only to check that the new run behaves like the old one.
- *Save the whole distribution and all layers (D2, D3).* GPU time is the scarcest resource you have. Saving more now costs disk space, which you have plenty of. It means no later question forces a second pass.

**Before moving on, answer**
1. Why can the state at the answer position not "see" the label?
2. What does gate G0 compare, and what happens if it fails softly?
3. Why does the Kaggle upload contain no human labels?

---

## Phase 2 — Readers and evaluation machinery (T06–T09)

**Five concepts**
1. **Soft-label logistic regression.** A linear model trained to output three probabilities that match the human vote shares.
2. **Standardisation and PCA.** Rescale each feature, then keep the 64 directions with most variation, so every rung enters the reader in the same form.
3. **Regularisation (λ).** A penalty that stops the reader from memorising 1,275 items.
4. **Cross-fitting.** Every item is predicted by a reader that never saw it, so all 1,275 items give honest errors.
5. **Grouping by premise.** Items sharing a premise always stay in the same fold, so a reader cannot recognise a premise it trained on.

**Why it is designed this way**
- *A linear reader first (D4).* It has no random seeds and you can describe it in one sentence. Earlier results showed bigger readers did no better. A small neural reader is run as a check, not as the main result.
- *Cross-fitting instead of the old validation split (D6).* The old 319 items were looked at many times, which makes results on them optimistic. Cross-fitting uses four times as many items, so estimates are twice as precise. It also handles the shared-premise problem cleanly.

**Before moving on, answer**
1. What exactly is fitted on the training fold only, and why does that matter?
2. Why is PCA applied to hidden states and to the full distribution but not to the three label confidences?
3. What would the "leakage test" in T09 catch?

---

## Phase 3 — Experiments (T10–T15)

**Five concepts**
1. **Jensen–Shannon divergence** and its plain cousin, votes misplaced out of 100.
2. **Paired difference.** Compare two readers item by item, not by their averages alone.
3. **Permutation test and bootstrap interval.** One asks "could this be chance?", the other "how big could it really be?".
4. **Control experiment.** A run designed to fail if the pipeline is cheating (shuffled targets, padded inputs).
5. **Exploratory versus confirmatory.** Anything chosen after looking at results is exploratory.

**Why it is designed this way**
- *Matched readers and the padding control (D5).* A comparison is only fair if the two readers differ in one thing. Here that one thing is the information given. The padding control checks that a wider input alone does not explain a gain.
- *The two-prompt control stays in (D10).* It is the result that overturned the project's earlier headline. Leaving it out would repeat that mistake. A likely null is still a finding.

**Before moving on, answer**
1. If rung 3 and rung 4 are equivalent, what does that say about needing open models?
2. What does the shuffled-target control prove when it scores like the constant baseline?
3. Which numbers in your report are exploratory, and how can a reader tell?

---

## Phase 4 — Lock and final evaluation (T16–T18)

**Five concepts**
1. **Held-out data** and why it can be used only once.
2. **Freezing and hashing.** A fingerprint proves a file did not change.
3. **Two-sided test and Holm correction.** Testing three claims needs a stricter bar than testing one.
4. **Equivalence test.** Showing two things are practically the same needs its own test and margin.
5. **Power.** A sample of 321 can only detect differences above a certain size.

**Why it is designed this way**
- *A vault and a single-use lock (D13).* The old script could be run again and again, which invites choosing the best run. The lock is written before any label is read, so even a crash uses it up. The key sits with your supervisor, which makes the step a shared act.
- *Two-sided tests with a stated margin (D7, D8).* You commit to reporting a result in either direction. The margin says in advance how small a difference counts as none. Both choices are fixed before the labels are seen.

**Before moving on, answer**
1. State the test-set status sentence from `plan/01_scope_and_protocol.md` §2 from memory. Why is each half of it there?
2. What can the 321-item test detect, and what can it not?
3. What will you write if H1 comes out reversed?
