# C1 H7 family-BC content-hash field correction amendment 36

**Date:** 2026-12-10  
**Status:** author DRAFT, before H7 DAgger round-1 rollout; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_35_H7_FAMILY_DATA_HASH.md`

## Record

- H7 resume revision 6 stopped before DAgger collection because the continuation registry names the sequence-content hash `family_bc_dataset_sha256`, while the runner queried the initial-run key `family_bc_dataset_hash`.
- The saved family-BC NPZ file SHA-256 matches the registry exactly; the checkpoint/content hash and source map are preserved. No DAgger rollout, optimizer update, paired metric, or holdout access occurred.
- Recovery round-1 noise `186,000,000–186,000,159` and DAgger optimizer seed `188,000,001` remain reserved.

## Revision-7 continuation

- Correct only the registry field lookup and create a new source/seed manifest that includes revision-6 manifest/registry and this technical failure.
- Preserve run id/count, family-BC checkpoint/data and the same H7 run. Do not retrain family BC or change any scientific gate.
- Read-only preflight must validate the NPZ file hash, sequence-content hash, checkpoint update/seed/source hashes, profile fingerprints, and sealed holdouts before collecting DAgger round 1.