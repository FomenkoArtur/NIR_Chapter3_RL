# C1 H6 partial-freeze recovery amendment 24

**Date:** 2026-12-10  
**Status:** author DRAFT, before any DAgger optimizer update; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_23_H6_RESUME_SCREEN_RECOVERY.md`

## Record

- H6 revision-3 create-only freeze wrote its manifest but stopped before writing the paired registry because the saved family-BC data field name differed between the base registry and resume registry.
- Revision-3 manifest is preserved as immutable partial-freeze history. Revision-3 registry does not exist; no H6 run update, DAgger optimizer seed, validation seed, or independent-test seed was consumed by this freeze command.

## Revision-4 continuation

- Correct the metadata mapping and create a new create-only revision-4 manifest/registry that includes revision-3 manifest, amendment 24, saved family-BC checkpoint/data and DAgger-round-1 labels.
- Preserve the same H6 run (`run_id=6`, `run_count=1`), family-BC completion, round-1 dataset, and reserved DAgger optimizer seeds `182,000,001–182,000,003`.
- Revision-4 read-only verification must pass source hashes, checkpoint update/seed/source map, family dataset content/file hashes, DAgger dataset hashes, and sealed holdout flags before the first DAgger update.
- No gates, budgets, or training data change; no optimizer update is authorized until the revision-4 registry is verified.