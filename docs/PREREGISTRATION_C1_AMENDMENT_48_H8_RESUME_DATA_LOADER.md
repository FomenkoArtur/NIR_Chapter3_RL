# C1 H8 resume dataset-loader binding amendment 48

**Date:** 2026-12-11  
**Status:** author DRAFT, before H8 DAgger-3 optimizer update; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_47_H8_RESUME_LOADER.md`

## H8 run-8 state

- H8 revision-4 resume stopped before DAgger-3 training because the runner referenced an undefined `_load_dataset` name instead of the existing scenario-aware dataset loader.
- The saved round-3 balanced dataset/statistics and their frozen revision-4 hashes remain intact. DAgger-3 optimizer seed `192,000,003`, H8 evaluation, validation and independent-test blocks remain reserved/unopened.
- The revision-4 technical result is preserved; no plant rollout, optimizer update, or controller metric occurred after the failed loader call.

## Revision-5 continuation

- Bind the resume runner to the existing loader and include this correction plus the revision-4 result/registry in the new source freeze.
- Preserve run-8 ID/count and the existing round-3 balanced dataset; do not rerun or resample the balanced replay.
- After revision-5 read-only verification, execute only the existing DAgger-3 `1,000`-update stage with seed `192,000,003`; then perform the registered train-only evaluation once. Keep holdouts sealed until all train-only gates pass.