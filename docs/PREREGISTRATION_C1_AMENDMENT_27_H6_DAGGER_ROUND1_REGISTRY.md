# C1 H6 round-1 checkpoint/registry reconciliation amendment 27

**Date:** 2026-12-10  
**Status:** author DRAFT, before H6 DAgger round 2; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_26_H6_ROUND1_REGISTRY_RECOVERY.md`

## H6 run-6 technical state

- The run completed family BC (`8,000` updates) and DAgger round 1 (`1,000` updates). The round-1 checkpoint, update summaries, and dataset are present and paired hashes are available.
- The runner stopped before round-2 data collection because it left the round-1 `active_dagger_round` marker set after checkpoint completion. Round-2/3 noise and optimizer seeds and the H6 evaluation block are untouched.
- The revision-4 registry has a stale `dagger_round_1_status=DATA_SAVED / UPDATE_NOT_STARTED` field, despite `completed_dagger_rounds=1`, optimizer status `COMPLETED`, and the saved update-1,000 checkpoint. Preserve this discrepancy as history; do not edit the registry.

## Same-run resume

- Revision-5 freeze validates round-1 dataset/file/content hashes, checkpoint update `1,000`, optimizer seed `182,000,001`, source-map hash against H6 revision 4, and all 1,000 update summaries.
- Normalize only the new revision-5 registry to `completed_dagger_rounds=1`, round 1 `COMPLETE`, `active_dagger_round=null`; keep `run_id=6`, `run_count=1`, and H6 gates unchanged.
- Resume by loading the completed round-1 checkpoint and skipping round 1. Continue only rounds 2/3 using optimizer seeds `182,000,002–182,000,003` and their still-reserved DAgger rollout blocks. Do not retrain family BC, rerun DAgger round 1, or open evaluation/validation/test early.
- If hash validation fails, stop before a new optimizer update. If round 2/3 or final evaluation has a technical/defined failure, retain it and stop; no new H6 run is authorized by this amendment.