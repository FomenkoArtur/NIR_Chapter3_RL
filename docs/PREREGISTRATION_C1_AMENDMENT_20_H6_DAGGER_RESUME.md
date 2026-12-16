# C1 H6 run 6 — DAgger seed/runner continuation amendment 20

**Date:** 2026-12-10  
**Status:** author DRAFT, before any DAgger optimizer update; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_19_H6_FAMILY_BC_DAGGER.md`  
**Purpose:** resume the same H6 run after a code-level missing-seed-symbol failure, without starting a second scientific run.

## H6 run-6 history

- The run completed the registered family-BC stage (`8,000` updates) and atomically saved `family_bc_latest.pt`, the family-BC dataset, and the round-1 DAgger-labelled policy trajectories.
- It stopped before the first DAgger optimizer update because `c1_h6_protocol.DAGGER_UPDATE_SEEDS` was undefined. No DAgger update, train-only evaluation, validation metric, or independent-test metric was produced; the checkpoint/run-6 technical failure JSON is preserved.
- Family-BC training noise and the round-1 DAgger rollout block are consumed and remain unchanged. The saved round-1 DAgger dataset is reused; do not recollect the rollout or restart family BC.
- Verify the family-BC checkpoint update count, dataset hash and parent-manifest source map, then load its model state directly. Do not call `train_updates()` for the completed family-BC stage under a different source manifest.
- The run-6 registry records the round-1 dataset file/content hashes; DAgger update seed `182,000,001` remains unused, and no `h6_dagger_1_latest.pt` or DAgger update summaries exist.

## Narrow code/protocol fix

- Define the three already registered per-round optimizer seeds explicitly: `182,000,001–182,000,003`; run seed `182,000,000` remains consumed by family BC. These values were already present in Amendment 19’s run/optimizer seed interval; no new scientific seed block or gate is introduced.
- Create H6 revision-2 manifest/registry that includes the original H6 run-6 manifest/registry, technical failure JSON, exact family-BC checkpoint/dataset, round-1 DAgger dataset/hash, current source/tests and this amendment.
- Registry revision 2 preserves `run_id=C1-H6-family-BC-DAgger-run6`, `run_count=1`, family BC completed (8,000 updates), round-1 data saved, DAgger optimizer update count `0`, and holdouts sealed. Resume only from the saved family-BC checkpoint; do not reinitialize or rerun family BC; finish the registered three DAgger rounds and 11,000-update total.
- If a continuation error occurs, stop run 6 with tracebacks and saved state; do not reset family BC, re-collect consumed round-1 noise, or start a second H6 run. Validation/independent-test remain closed until the registered train-only H6 gates pass.