# C1 H7 resume verification amendment 32

**Date:** 2026-12-10  
**Status:** author DRAFT, before DAgger round-1 recovery; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_31_H7_DAGGER_COLLECTOR_RECOVERY.md`

## Record

- H7 revision-2 manifest/registry were created in reserved, holdout-closed state; subsequent read-only verification failed because a shared preflight helper rejected the manifest/registry pair it was verifying.
- The failure occurred before DAgger round-1 recovery seed `186,000,000–186,000,159` was consumed and before any optimizer update. Preserve revision-2 artifacts as immutable pre-run history.

## Revision-3 verification

- Separate create-only checks from read-only verification; revision 3 includes revision-2 manifest/registry and corrected source/tests.
- Preserve the same H7 run id/count, family-BC checkpoint, retired original round-1 block and fresh round-1 recovery block. Recovery noise `186,000,000–186,000,159`, optimizer seed `188,000,001`, and evaluation block `185,002,000–185,002,159` remain `reserved` until used by their respective stages.
- Read-only verify must pass every frozen hash and verify that no DAgger-1 dataset/checkpoint/update exists before round 1 starts. Holdouts remain sealed.