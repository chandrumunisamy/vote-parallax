# 10 — One-page summary (plain English)

## What we will build and measure

For many language-reasoning questions, 100 people do not agree. We ask: **how much better can we predict that split of opinions as we read more from a frozen language model?**

We read the model at several "rungs": final answers, confidence in each label, the full next-token probabilities, and the internal state at the answer position. We use five models and two prompts. Every rung goes through the same small linear reader, so only the information differs.

The score is Jensen–Shannon divergence between predicted and human splits. Lower is better; think "votes misplaced out of 100".

Data: 1,275 MNLI items for building and exploring, 321 MNLI items held back as the test, 1,514 SNLI items to check transfer.

## In what order

1. **Extraction.** One pass per model on Kaggle GPUs (20 jobs), saving everything. First check it reproduces the old features (gate G0).
2. **Meanwhile, on the laptop:** build and test the readers on the old data.
3. **Experiments** on the 1,275 development items by cross-fitting (every item is predicted by a reader that never saw it), plus control runs such as shuffled targets.
4. **Verification and lock.** Independent checks, then freeze and hash every file, then you and your supervisor sign.
5. **Final run, once.** Three confirmatory tests (H1–H3) on the MNLI test, plus SNLI transfer. No retraining afterwards.

Realistic time: 2–3 days elapsed.

## What can go wrong

- **Kaggle quota** (about 30 GPU-hours a week) is borderline; the concurrency limit is unknown.
- **Claude usage windows:** about 11 five-hour windows are needed.
- **Reproduction fails** (G0): we drop comparisons with the old features.
- **A control or check fails** (G3, G4): no number is trusted until fixed.
- **The test is small.** 321 items detect only differences of about 0.0046 bits or more, so some results may be inconclusive.
- **Wrong wording.** We may not say the test labels were never seen or that the analysis was pre-registered. Use the exact sentence in `plan/01_scope_and_protocol.md` §2.
- **Novelty.** Others already used internal states and pooled answers. We claim a measured comparison only.

## What you must decide or do

With your supervisor, before the lock:
- Include the robotics element (text-only)?
- Is a second dataset required?
- Thesis only, or publication too?
- Is the equivalence margin ±0.004 bits acceptable?

Yourself:
- Read Kaggle's concurrency limit (T04).
- Decide whether your teammate runs notebooks from their own account.
- Run T04, T05 and T17 by hand.
- Sign the lock; it runs once.
- Answer each phase's three questions aloud first.
