# C1 H8 resume registry DAgger-hash correction amendment 42

**Date:** 2026-12-11  
**Status:** author DRAFT, before H8 DAgger-3 balanced sampler/update; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_41_H8_ROUND3_RESUME.md`

## H8 run-8 state

- H8 revision-2 resume stopped before DAgger-3 balanced sampling because the continuation registry copied round-3 DAgger hashes but omitted the already frozen round-1/2 dataset file/content hashes required by the runner.
- Original run-8 training remains at `10,000` completed updates (family BC `8,000`, DAgger rounds 1/2 `2,000`). DAgger-3 dataset is saved; no DAgger-3 balanced dataset/checkpoint, evaluation row, validation or independent-test metric exists.
- Round-3 sampler seed `191,003,001`, optimizer seed `192,000,003`, H8 evaluation noise, and bootstrap remain reserved.

## Same-run registry correction

- Revision 3 preserves revision-1/2 manifests/registries and the technical failure record; copy the base-registry round-1/2 file/content hashes into the continuation registry and verify them against saved datasets.
- Preserve run id/count (`run_id=8`, `run_count=1`), all completed checkpoints/updates, saved round-3 rollout data and the fixed seed mapping `(191,003,000, 191,003,002, 191,003,001)`.
- No retraining or replay is allowed. Only after revision-3 read-only verification may H8 build round-3 balanced replay with seed `191,003,001` and execute the already registered final 1,000 DAgger updates.