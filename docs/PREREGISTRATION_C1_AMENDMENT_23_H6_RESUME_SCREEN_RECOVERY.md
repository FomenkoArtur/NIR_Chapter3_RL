# C1 H6 resume screen-path recovery amendment 23

**Date:** 2026-12-10  
**Status:** author DRAFT, before the next DAgger optimizer update; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_22_H6_SCREEN_BINDING.md`

## H6 resume-revision-2 technical record

- The revision-2 continuation stopped before DAgger round-1 training because its freezer omitted the already-frozen `G1_SCREEN` path from the Python module interface.
- Preserve `resumed_result.json` and the revision-2 manifest/registry as immutable technical-failure history. No DAgger optimizer update, H6 evaluation, validation, or independent-test metric was produced; seed `182,000,001` remains reserved.
- The 8,000-update family-BC checkpoint, family dataset, DAgger round-1 labels, G1 screen, and profile/PID gains are unchanged.

## Revision-3 same-run continuation

- Add `G1_SCREEN` to the resume-freezer interface and include it in revision-3 source hashes. Write the new attempt result to a revision-3-specific output path; do not overwrite the old technical result.
- Preserve the same H6 run id/count, run-6 technical history, completed BC checkpoint, and saved DAgger round-1 dataset. No reinitialization, family-BC retraining, or DAgger data recollection is allowed.
- Only after read-only revision-3 freeze verification may the runner start DAgger round 1 with seed `182,000,001`, followed by the remaining registered rounds. If another technical stop occurs, preserve its full traceback and do not open validation/test.