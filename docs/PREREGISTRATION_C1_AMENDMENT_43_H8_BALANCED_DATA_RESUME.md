# C1 H8 DAgger-3 balanced dataset persistence amendment 43

**Date:** 2026-12-11  
**Status:** author DRAFT, before DAgger-3 optimizer update; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_42_H8_REGISTRY_DAGGER_HASHES.md`

## H8 run-8 technical state

- The H8 resume computed the preregistered round-3 balanced replay dataset from saved BC/DAgger training sources using sampler seed `191,003,001`, then stopped before atomic persistence because `_atomic_dataset` was not defined in the resume runner.
- No optimizer update, model checkpoint, paired metric, validation or independent-test metric was produced after that in-memory sampling. The technical result `resumed_result_revision3.json` is preserved.
- Sampler seed `191,003,001` is considered consumed. DAgger optimizer seed `192,000,003` and train-only evaluation block remain reserved.

## Same-run deterministic persistence repair

- Add the missing atomic NPZ writer and create revision-3 source/registry hashes. Reconstruct the round-3 balanced dataset using the identical saved inputs, H8 sampler code, and same sampler seed `191,003,001`; verify its source/content hash and save it atomically before any optimizer step.
- This is deterministic persistence recovery inside H8 run 8, not a new sampling allocation or second scientific run. Do not recollect rollouts, retrain completed stages, or change the balanced sampling formula.
- After revision-3 preflight passes, continue only the registered DAgger-3 optimizer update with seed `192,000,003`; evaluation/validation/independent-test remain closed until the train-only stage completes.