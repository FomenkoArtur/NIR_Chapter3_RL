# C1 H8 revision-4 balanced-data reconstruction amendment 44

**Date:** 2026-12-11  
**Status:** author DRAFT, before DAgger-3 optimizer update; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_43_H8_BALANCED_DATA_RESUME.md`

## Record

- H8 revision 3 is the frozen continuation used by the same run-8 attempt. Its runner stopped on `NameError: _atomic_dataset` after generating the round-3 balanced dataset in memory with the registered sampler seed `191,003,001`; no balanced dataset file or DAgger-3 optimizer update was written.
- Revision-3 manifest/registry and `resumed_result_revision3.json` are preserved as immutable technical history. H8 profile/noise, validation, independent-test and production data were not opened.
- Round-3 sampler seed `191,003,001` is consumed. DAgger-3 optimizer seed `192,000,003` and train-only evaluation block remain reserved.

## Revision-4 continuation

- Deterministically reconstruct the balanced replay dataset from the exact frozen family-BC and DAgger-1/2/3 datasets using the same sampler implementation and seed `191,003,001`; verify its source/content hashes and persist it atomically. Do not generate any new plant rollout or change the sampler rule.
- Create-only revision-4 manifest/registry includes revision 3, its technical result, reconstructed dataset/statistics, and updated recovery code. Keep `run_id=8`, `run_count=1`, completed updates `10,000`, and DAgger-3 update seed `192,000,003` reserved until revision-4 verify PASS.
- After verify PASS, train only the registered final DAgger round (`1,000` updates), then evaluate once on the pre-registered fresh train-only block. Validation/independent-test remain closed until train-only gates pass.