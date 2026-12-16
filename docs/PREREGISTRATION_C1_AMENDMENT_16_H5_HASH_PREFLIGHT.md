# C1 H5 recovery preflight amendment 16

**Date:** 2026-12-10  
**Status:** author DRAFT, before recovery training; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_15_H5_RECOVERY_DATA_HASH.md`

## Revision-2 preflight record

- The first H6 read-only `--verify` failed because the shared historical-state validator rejected the create-only recovery manifest/registry that it was verifying. It failed before recovery seed `178,000,003` was consumed.
- The recovery command was also corrected to validate the NPZ file SHA against the frozen manifest/registry and the decoded sequence hash against the registry’s content hash, then complete all data preflight before marking the recovery seed consumed.
- H6 revision-2 manifest/registry remain immutable history. No recovery optimizer update, H5 evaluation row, validation, or independent-test metric exists.

## Revision-3 continuation

- Create a new create-only recovery revision-3 manifest/registry over the corrected source/tests, revision-2 manifest/registry, saved DAgger data/checkpoints, run-3 failure, and read-only audit.
- Preserve the same recovery seed `178,000,003` as `reserved`; preserve H5 paired evaluation seeds `176,000,000–176,000,159` as `reserved`. No seed may be reused after a recorded metric or optimizer update.
- Read-only preflight must pass on both file/content hashes for all DAgger rounds, run-2/round-2 checkpoint hashes, the single-run registry and sealed validation/test flags before beginning training.
- If preflight fails, stop before seed consumption; do not retry an optimizer run. H5 thresholds, objectives, DAgger datasets, recovery budget and final holdout rules do not change.