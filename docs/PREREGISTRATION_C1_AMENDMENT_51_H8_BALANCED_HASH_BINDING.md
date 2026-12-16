# C1 H8 DAgger-3 balanced-file hash binding amendment 51

**Date:** 2026-12-11  
**Status:** author DRAFT, before H8 DAgger-3 optimizer update; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_50_H8_RESUME_LOADER_ERROR.md`

## H8 run-8 state

- H8 revision-5 continuation loaded and validated the saved balanced-round-3 dataset, then stopped before DAgger-3 training because the runner passed an undefined local `balanced3_sha` into the run registry.
- The balanced-round-3 dataset/statistics and sampler seed `191,003,001` remain consumed and unchanged. DAgger-3 optimizer seed `192,000,003` remains reserved; no optimizer update, evaluation or holdout metric occurred.

## Revision-6 same-run continuation

- Bind `balanced3_sha` directly to the saved balanced NPZ SHA-256 after validating its content/registry hash; include the revision-5 technical result and saved artifacts in a create-only revision-6 freeze.
- Preserve run id/count, `10,000` completed updates, and balanced-round-3 data; do not resample or replay any rollout.
- After revision-6 read-only verification, execute only the existing DAgger-3 `1,000`-update stage using the still-reserved optimizer seed `192,000,003`; evaluation/holdouts remain closed until the registered train-only evaluation.