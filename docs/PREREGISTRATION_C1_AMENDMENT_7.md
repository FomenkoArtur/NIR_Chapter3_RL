# C1 G1 baseline-precheck recovery amendment 7

**Date:** 2026-12-09  
**Status:** author DRAFT, before any G1 baseline precheck or learner update; supervisor confirmation pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_5.md`  
**Purpose:** recover the same G1 attempt after a pre-evaluation dictionary-slicing defect and close the accidentally pre-consumed revision-4 noise allocation.

## Attempt state

- The first revision-4 `--sanity` call failed at group setup (`profiles[:1]` on a parameter dictionary). It failed before calling the evaluator; no baseline-precheck metrics, CNN predictions, training updates, or checkpoints were produced.
- The runner had conservatively marked the revision-4 sanity-evaluation block `consumed` immediately before this invalid group construction. To honor that registry state, the entire revision-4 evaluation allocation is closed without metrics and will not be reused: overfit `171,000,000–171,000,019`, family `171,001,000–171,001,159`, DAgger `171,002,000–171,002,159`.
- G1 baseline screen `39/40 PASS`, selected profile IDs `0–7`, G0 PASS, revision-3 parity `PASS` on `171,003,000–171,003,004`, and revision-4 parity `PASS` on `171,004,000–171,004,004` (`max command/IAE difference=0.0`) remain unchanged. `attempt_id` remains `C1-G1-sanity-20261209`, `attempt_count=1`; no baseline-precheck metric or learner optimizer update exists.

## Fresh evaluation allocation and fail-closed journal

- Revision 5 uses fresh, disjoint baseline-precheck/learner-evaluation noise: overfit `172,000,000–172,000,019`, family `172,001,000–172,001,159`, and DAgger `172,002,000–172,002,159`. Profile, PID-fit, screen and optimizer records are not repeated.
- Before evaluating a group, atomically save an `active_group` journal entry and mark the new evaluation block `consumed`. After the group completes, atomically save its metrics and clear `active_group`.
- If resuming with a completed group record, reuse the record. If the journal names an active group without a completed row, mark that group `NOT EVALUATED / TECHNICAL FAILURE` and stop; never replay that group's seed block. Later groups and CNN training remain `NOT RUN`.
- Revision-5 freeze/registry must preserve the same G1 attempt and baseline screen, record revision-4 seeds as closed-without-metrics, keep revision-5 evaluation blocks `reserved`, and pass a read-only SHA-256/disjointness check before the next baseline-precheck call.
- Scientific gates, profile selection, PID teacher/switch schedule, architecture, thresholds and budgets do not change. Validation and independent-test blocks stay sealed.