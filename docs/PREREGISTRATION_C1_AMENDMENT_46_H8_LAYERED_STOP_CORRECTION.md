# C1 H8 layered technical-stop correction amendment 46

**Date:** 2026-12-11  
**Status:** author DRAFT, before revision-4 freeze; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_45_H8_SEED_USAGE_CORRECTION.md`.

## Corrected H8 run-8 history

- The initial H8 run failed at round-3 `BALANCED_SAMPLER_SEEDS[2]` before calling the balanced sampler; this is `result.json` and the original seed `191,003,001` was not used there.
- The later same-run resume (`resumed_result_revision3.json`) reached `scenario_balanced_replay(..., seed=191,003,001)`, created the balanced array in memory, then failed at the undefined `_atomic_dataset` call. Therefore the sampler seed **was used once**; its balanced dataset was not persisted and the DAgger-3 optimizer seed `192,000,003` was not used.
- Amendment 45 described only the initial run and incorrectly treated it as the latest H8 state. Preserve it as history; this amendment supersedes that interpretation. No rollout, optimizer, evaluation, validation or independent-test data are repeated.

## Revision-4 deterministic persistence

- Before any H8 DAgger-3 update, reconstruct the same balanced dataset deterministically from the exact saved family-BC and DAgger-1/2/3 datasets using the same sampler implementation and the already-consumed sampler seed `191,003,001`. This is persistence recovery, not a new random sample or independent evaluation.
- Record H8 base/revision-3 manifests, registries, both technical result records, exact dataset/checkpoint hashes, and Amendment 46 in a create-only revision-4 manifest/registry.
- Revision-4 registry records sampler seed `191,003,001` consumed by reconstruction and optimizer seed `192,000,003` reserved. After read-only verify, use only that optimizer seed to complete the existing run’s final 1,000 DAgger updates; holdouts stay closed until the registered train-only evaluation.