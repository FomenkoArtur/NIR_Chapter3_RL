# C1 G1 baseline-precheck transaction-order amendment 8

**Date:** 2026-12-09  
**Status:** author DRAFT, before any revision-6 baseline-precheck metric; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_7.md`  
**Purpose:** close the precheck journal/registry crash window and recover the same G1 attempt without changing scientific gates or learner budget.

## State and correction

- The current G1 registry is `RUNNING / attempt_count=1`; revision-5 evaluation blocks `172,000,000–172,002,159` remain `reserved`. The malformed group mapping failed before the evaluator and before any precheck row, CNN update/checkpoint, validation metric, or independent-test output.
- Runner review found that the code marked the evaluation block consumed before writing the precheck `active_group` journal. Amendment 8 changes the order: atomically persist `active_group`, then atomically mark the block consumed, then call the evaluator.
- If resuming with an active group that has no completed atomic metric row, stop as `NOT EVALUATED / TECHNICAL FAILURE`; never replay that group. Completed group rows are reused; subsequent groups may proceed only if earlier groups passed.
- Scientific thresholds, objective, scenarios, profile selection, S5 schedules, PID gains, loss weights, and learner budgets are unchanged. The new source hash manifest is revision 6; revision 5 remains immutable history.

## Stop condition

The same G1 attempt continues with `attempt_count=1` and the still-reserved revision-5 noise blocks `172,000,000–172,002,159`; no evaluation metric has used them. Revision-4 blocks `171,000,000–171,002,159` remain closed without metrics. If a technical interruption occurs after a group starts but before its atomic row is saved, the G1 learner chain stops without replaying that group or opening validation/independent-test. No learner update is permitted until all baseline-only prechecks and the revision-4 PID parity gate pass.