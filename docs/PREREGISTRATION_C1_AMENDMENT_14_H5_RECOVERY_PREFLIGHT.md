# C1 H5 recovery preflight amendment 14

**Date:** 2026-12-09  
**Status:** author DRAFT, before recovery training; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_13_H5_RECOVERY.md`  
**Purpose:** correct a read-only verifier that rejected the create-only recovery manifest it was meant to verify.

## Record

- H6 recovery revision 1 manifest/registry were created successfully with the recovery seed still `reserved`; the subsequent `--verify` failed in a shared helper because it treated any existing recovery manifest/registry as an overwrite conflict.
- The failure occurred before run 4, before any recovery/evaluation seed was consumed, and before any result/checkpoint was written. Preserve revision-1 manifest/registry as immutable history.

## Revision-2 verification

- Separate the create-only guard (used when producing a new manifest) from the read-only verifier (which must accept the manifest/registry pair it verifies).
- Create-only recovery revision 2 includes revision-1 manifest/registry, Amendment 14, current source/tests, H5 failure audit, saved DAgger datasets/checkpoints, and run-2 checkpoint.
- Keep recovery seed `178,000,003`, H5 paired evaluation block `176,000,000–176,000,159`, and bootstrap block unchanged and `reserved`. No H5 recovery optimizer update, validation, or independent-test metric has been computed.
- Read-only verification must confirm the same technical-failure parent, no result/checkpoint from run 4, reserved recovery/evaluation seeds, and sealed validation/independent-test flags before the continuation starts.

No scientific gate, training objective, profile, seed value, or recovery budget is changed.