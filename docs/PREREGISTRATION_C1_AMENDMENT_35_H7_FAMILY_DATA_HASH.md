# C1 H7 family-BC file-hash registry correction amendment 35

**Date:** 2026-12-10  
**Status:** author DRAFT, before H7 DAgger round-1 rollout; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_34_H7_FINAL_RESUME_FREEZE.md`

## H7 revision-5 technical record

- The revision-5 continuation stopped before DAgger collection because its registry omitted `family_bc_dataset_file_sha256`; the saved BC dataset/checkpoint content hashes match. No DAgger rollout, optimizer update, paired metric, or holdout access occurred.
- The fresh recovery round-1 noise block `186,000,000–186,000,159` and optimizer seed `188,000,001` remain reserved; family-BC seed block is consumed.

## Revision-6 same-run resume

- Create-only revision 6 preserves revisions 1–5 and the technical failure, and adds the verified family-BC file hash alongside its content/checkpoint hashes.
- Preserve run id/count, family-BC checkpoint/data and fresh DAgger round-1 seed. Do not retrain family BC.
- Read-only verification must confirm the family-BC file/content/checkpoint/source hashes and holdouts closed before starting the fresh recovery round-1 block. No thresholds, teacher gains or gates change.