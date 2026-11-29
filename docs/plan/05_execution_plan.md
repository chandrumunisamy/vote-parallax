# 05 — Execution plan

No calendar. Everything is ordered by dependency and gated by results. Task IDs: `plan/04_tasks.md`. Tags: **[WEB]** opened 16 Nov 2026 · **[FILE]** · **[INFERENCE]** · **[JUDGMENT]**.

## 1. Can the full scope finish today? No.

| Constraint | Verified fact | Effect |
|---|---|---|
| Extraction needs Kaggle | The laptop GPU has 8 GB; unquantised 7–9B models do not fit, and quantising would break comparability with the legacy features. [WEB: https://www.nvidia.com/en-us/geforce/laptops/50-series/] [FILE: ct_config.py:99-105] | all 20 extraction jobs run on Kaggle |
| Kaggle session | "12 hours execution time for CPU and GPU notebook sessions"; 20 GB saved output; T4 ×2 with 4 CPU cores and 29 GB RAM. [WEB: https://www.kaggle.com/docs/notebooks] | one model per notebook fits in one session if under 12 h |
| Kaggle quota | "The quota resets weekly and is 30 hours or sometimes higher depending on demand and resources". [WEB: https://www.kaggle.com/docs/efficient-gpu-usage] | total need is 15–30 GPU-hours by my estimate, so one account is borderline |
| Kaggle concurrency | **not stated in the pages I opened** | read it from the account page in T04 |
| Worker sessions | Paid Claude plans have "a session limit that resets every five hours" plus weekly limits, shared with Claude Code; no Pro numbers are published on the page. [WEB: https://support.claude.com/en/articles/11647753-how-do-usage-and-length-limits-work] | about 11 windows of work (§3) cannot fit in one day |
| Human sign-off | the lock needs the supervisor's signature and key | not compressible |

**True critical path (wall-clock hours, everything working first time):**

| Stage | Hours | Basis |
|---|---|---|
| T02 → T03 ∥ T00 → T01, with review | 4–5 | worker time [JUDGMENT] |
| T04 pilot and gate G0, five models | 1–2 | model loading dominates [INFERENCE] |
| T05 full extraction | **9–18** with two notebooks at a time; 15–30 one at a time; 3–6 with five at a time | 3–6 GPU-hours per model [INFERENCE], replaced by the T04 measurement |
| Download 22 GB, T06 manifest | 1–2 | connection speed unknown |
| T10–T13 runs on real features | 2–3 | CPU; code is already built and tested on legacy features |
| V01–V03, T15, T16 | 3 | |
| Signatures, T17, V04 | 1 + waiting for the supervisor | |
| **Total** | **≈ 21–34 hours of pipeline**, plus sign-off | |

A second, independent limit: about 11 five-hour usage windows of worker sessions. If each window is exhausted, that alone is about 2.5 days of elapsed time on one subscription. **Realistic minimum: 2 to 3 days elapsed; the bottleneck is Kaggle GPU time for the prompt-C generation jobs, with worker-session windows a close second.** [JUDGMENT]

## 2. Dependency graph and parallel lanes

```
T02 ─┬─ T03 ──┐
     ├─ T00 ──┼─ T01 ── T04(G0) ── T05 ─────────────┐
     │        │            └─ V01                    │
     ├─ T07 ── T08 ── T09 ── X9 on legacy features ──┼─ T10(G2) ─┬─ T11 ─┐
     │   └─ V02                                      │           ├─ T12 ─┤
     ├─ T06 (legacy adapter first) ──────────────────┘           └─ T13 ─┤
     └─ T14 (laptop GPU, independent) ───────────────────────────────────┼─ T15 ─ V03 ─ T16 ─ sign ─ T17 ─ V04 ─ T18
                                                                           (T19, T20 optional, after T17)
```

**Lane A, Kaggle GPU:** T04, T05. **Lane B, laptop CPU, runs while Lane A waits:** T06–T09, X9, V02. **Lane C, laptop GPU:** T14. **Lane D, human:** uploads, launches, downloads, signatures.

## 3. Resource budget

| Resource | Need | Limit | Note |
|---|---|---|---|
| Kaggle GPU-hours | pilot ≈ 1.5; full ≈ 15–30 (Gemma largest) | 30 per week per account [WEB] | **update after T04** with measured seconds per item × 6,226 item-passes per model |
| Kaggle output | ≤ 7.3 GB per model | 20 GB per notebook [WEB] | spec §4 |
| Laptop GPU | T14: about 1–2 hours | 8 GB | roberta-large with mixed precision [INFERENCE] |
| Laptop CPU | T10–T13: about 3–4 hours total | 24 GB RAM | cache per-fold blocks |
| Laptop disk | ≈ 25 GB outside OneDrive | | |
| Worker sessions | 7 small, 8 medium Sonnet, 5 medium Opus, 1 large Opus (optional T19, T20 not counted) | | |
| Claude Pro windows | ≈ 1.75 + 4 + 3.75 + 1 ≈ **11** | resets every five hours; weekly cap exists [WEB] | counts are my estimate at S = ¼, M-Sonnet = ½, M-Opus = ¾, L-Opus = 1 window |

## 4. Cutting wall-clock time without cutting scope

1. **Launch GPU work first.** Do T02, T03, T00, T01 before anything else; nothing else is on the critical path until features exist.
2. **Order jobs inside each notebook MNLI-A, SNLI-A, MNLI-C, SNLI-C.** The cheap prompt-A features for all models arrive in the first hour or two, so E1, E3, E4, E6 can run while prompt C is still generating.
3. **Build Lane B on the legacy cache.** Rungs 2, 4 and 5 exist there for MNLI; the whole reader pipeline, registry and verification scripts are finished and tested before v3 features land.
4. **Run notebooks in parallel** up to the account's allowance. The teammate can run notebooks from their own Kaggle account with the same private dataset shared to them; that doubles quota and concurrency. One person must not use two accounts. [JUDGMENT]
5. **If `gen/` is recovered in T00,** prompt-C generation is skipped for MNLI, removing the most expensive step for half the data.
6. **Student performs T04, T05, T17 by hand** from the click-by-click guide instead of spending a worker window.
7. **Run T14 on the laptop GPU** during extraction.
8. **Prepare T16 early** (protocol text, dry-run vault) so only the final fit waits for results.
9. **Send the supervisor `plan/01_scope_and_protocol.md` now,** so margin and hypotheses are agreed before the lock is needed.

## 5. Gates (results decide, not dates)

| Gate | Condition | If not met |
|---|---|---|
| **G0** reproduction | spec §5 table | SOFT: continue, legacy checkpoints never applied to v3. HARD for a model after trying float16 and checking revision: continue with v3 as a standalone feature set, drop legacy-continuity analyses for that model, record it |
| **G1** chunk self-consistency | spec §5 | stop the job; fix; rerun the chunk |
| **G2** reader adequacy | R-LIN at R4 within 0.002 bits of legacy 0.0415 on legacy validation | R-MLP becomes primary before the lock |
| **G3** sanity | shuffled-target run within 0.005 of constant; untrained references reproduced | stop; debug the pipeline before any interpretation |
| **G4** verification | V01–V03 agree within tolerance | no result enters the report; fix and rerun |
| **G5** lock readiness | G0–G4 passed, power table recomputed, protocol signed | no test scoring |

**Pivots that change the story, not the scope.**
- R3 ≈ R4 and R2(A+C) ≈ R4 on the dev pool: the headline becomes "output access is enough"; everything still runs.
- Encoder baseline beats R4 by more than 0.004 bits on the dev pool: say so prominently; the ladder remains a study of access levels.
- AmbiK branch (T19): stop if a bag-of-words classifier is within 0.02 AUROC of the probe.

**Kill criterion for trusting any number:** a failed G3 or G4.

## 6. Branches for the supervisor's open decisions

| Decision | If yes | If no |
|---|---|---|
| Robotics element | T19 (text-only AmbiK) after T17; no simulator | nothing changes |
| Second dataset required | already inside the single extraction pass; E8 is confirmatory-adjacent | SNLI jobs still run (prompt A is cheap); E8 reported as secondary |
| Publication, not only thesis | add: read the unopened probe papers listed in `audit/07_unverified_and_open_questions.md` §3 item 7; a clean-clone reproduction by the teammate; JS-distance tables for comparison of scale | thesis uses the same tables |
| Equivalence margin other than ±0.004 | edit `01` §4 before T16 | keep |
