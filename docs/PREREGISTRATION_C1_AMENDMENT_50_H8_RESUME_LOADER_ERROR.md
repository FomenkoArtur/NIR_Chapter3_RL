# C1 H8 resume-loader failure correction amendment 50

**Date:** 2026-12-11  
**Status:** author DRAFT, before H8 DAgger-3 optimizer update; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_49_H8_RESUME_DATA_LOADER.md`

## Correct H8 run-8 technical record

- The saved `resumed_result_revision4.json` traceback is `NameError: _load_dataset is not defined` at balanced-round-3 NPZ loading. It is not a family-BC hash failure: the family-BC registry/data/checkpoint checks passed before this line.
- The round-3 balanced dataset/statistics already exist from the deterministic reconstruction and are frozen by the H8 revision-4 inputs. No DAgger-3 optimizer update, paired profile evaluation, validation or independent-test metric occurred.
- The balanced sampler seed `191,003,001` is consumed; DAgger-3 optimizer seed `192,000,003` and train-only evaluation block remain reserved.

## Revision-5 continuation

- Bind the resume runner to the existing C1 sequence loader and freeze the exact revision-4 error record, balanced dataset/statistics, model state and seed registry.
- Reuse the saved round-3 balanced dataset; do not resample or rerun rollouts. Preserve run id/count and the 10,000 completed optimizer updates.
- After revision-5 verification, run only the existing DAgger-3 `1,000`-update stage with seed `192,000,003`; evaluate once on the registered train-only block, with validation/holdout still closed until gates allow progression.