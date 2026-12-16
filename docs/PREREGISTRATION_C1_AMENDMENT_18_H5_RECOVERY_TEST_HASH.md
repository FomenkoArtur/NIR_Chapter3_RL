# C1 H5 recovery pre-run test-hash amendment 18

**Date:** 2026-12-10  
**Status:** author DRAFT, before recovery training; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_17_H5_DATA_HASH_RECOVERY.md`

## Record

- Read-only verification of the create-only recovery revision-3 manifest stopped on one source input: `ensemble/acceptance/test_c1_h5_recovery.py` changed after that freeze during assertion/import cleanup.
- No H5 recovery command, Python test, optimizer update, paired metric, validation, or independent-test evaluation ran after revision 3 was created. Recovery seed `178,000,004` remains reserved.
- The revision-3 manifest/registry are immutable history and are not rewritten.

## Revision-4 freeze

- Create a new revision-4 manifest/registry that includes the exact current recovery test file and revision-3 manifest/registry; all scientific protocols, data, source behavior, thresholds, run budget, and seed values remain unchanged.
- The read-only verifier must pass on all frozen hashes, `run_status=NOT_STARTED`, `run_count=0`, recovery seed `178,000,004=reserved`, paired evaluation seeds `176,000,000–176,000,159=reserved`, and sealed validation/independent-test flags before the recovery run.