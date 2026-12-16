# C1 H8 DAgger-3 resume loader correction amendment 47

**Date:** 2026-12-11  
**Status:** author DRAFT, before H8 DAgger-3 optimizer update; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_46_H8_LAYERED_STOP_CORRECTION.md`

## H8 run-8 state

- Revision-4 freeze/read-only verification passed and deterministically saved the balanced round-3 dataset/statistics with seed `191,003,001`.
- The continuation stopped before the first DAgger-3 optimizer update because the runner called an undefined `_load_dataset` helper. No DAgger-3 update, profile evaluation, validation or independent-test metric occurred.
- The round-3 balanced file/statistics are frozen and hashed. The sampler seed is consumed; optimizer seed `192,000,003` and train-only evaluation block remain reserved.

## Revision-5 same-run continuation

- Correct the resume runner to load the existing balanced dataset using the already implemented scenario-aware dataset loader. Do not resample or rerun DAgger rollouts.
- Create-only revision-5 manifest/registry includes revision 4, its source/result records, balanced round-3 artifacts and the corrected runner/test sources.
- Preserve run id/count, completed `10,000` updates, and same model state. After verify PASS, execute only the existing DAgger-3 `1,000`-update stage with seed `192,000,003`; then perform the registered train-only evaluation once. Holdouts remain sealed until train-only gates pass.