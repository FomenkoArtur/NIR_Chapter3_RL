# C1 H8 DAgger-3 balanced-dataset loader amendment 49

**Date:** 2026-12-11  
**Status:** author DRAFT, before H8 DAgger-3 optimizer update; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_48_H8_RESUME_DATA_LOADER.md`

## H8 run-8 state

- H8 revision 5 stopped before DAgger-3 training because the resume runner referenced an undefined `_load_dataset` symbol while loading the already frozen balanced-round-3 NPZ.
- The balanced-round-3 NPZ/statistics, DAgger-3 rollout dataset, previous H8 revisions/results and seed registry remain unchanged. No optimizer update or train/evaluation metric occurred.
- Sampler seed `191,003,001` is consumed by the deterministic data reconstruction. DAgger-3 optimizer seed `192,000,003` and the train-only evaluation block remain reserved.

## Revision-6 same-run continuation

- Bind the runner to the existing C1 sequence-dataset loader and create a new source/seed manifest that includes revision 5 and its technical result.
- Load and hash-verify the saved balanced dataset/statistics; do not resample or replay any plant rollout.
- Preserve run id/count, completed 10,000 updates and unchanged gates. After revision-6 verification, execute only the existing DAgger-3 `1,000`-update stage with seed `192,000,003`; evaluation/holdouts remain closed until that stage completes.