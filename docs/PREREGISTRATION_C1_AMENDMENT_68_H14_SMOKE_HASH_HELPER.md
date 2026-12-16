# C1 H14 design-smoke hash helper correction amendment 68

**Date:** 2026-12-12  
**Status:** author DRAFT, before H14 source/seed freeze; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_67_H14_CORRECTED_GAIN_SUPERVISION.md`

## Record

- The H14 two-profile/four-repeat design smoke reached the repeat-wise collector and produced the combined sequence/gain dataset in memory, then stopped because the report step called a missing H14 combined-dataset hash helper.
- Only design-smoke seed block `204,500,000–204,500,039` was used; there was no learner update, controller acceptance metric, H14 train/evaluation seed use, or holdout access. H13 history is unchanged.

## Corrected smoke procedure

- Add a deterministic H14 hash helper over the C1 sequence dataset hash plus the aligned gain-target hash.
- Re-run only the same design-only smoke block to verify end-to-end serialization/reporting. The smoke remains infrastructure/design evidence and is not included in H14 scientific train/evaluation blocks.
- H14 scientific seed blocks, acceptance gates, one-run budget and stop rules remain unchanged. Freeze all corrected sources/tests/smoke evidence before any H14 train profile/noise use.