# C1 H6 round-1 registry reconciliation amendment 26

**Date:** 2026-12-10  
**Status:** author DRAFT, before H6 DAgger round 2; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_20_H6_DAGGER_RESUME.md` and Amendment 25.

## H6 run-6 technical state

- H6 family BC completed at 8,000 updates. DAgger round 1 completed at 1,000 updates; checkpoint `h6_dagger_1_latest.pt`, atomic update summaries `1–1,000`, and the saved DAgger-1 dataset are present.
- The run stopped before round-2 rollout because registry transition left `active_dagger_round=1` after round-1 completion. No round-2/3 rollout, paired H6 evaluation, validation or independent-test metric was produced.
- Round-1 rollout noise `181,001,000–181,001,159` and optimizer seed `182,000,001` are consumed. They must not be replayed.

## Same-run resume from completed round 1

- Revision-3 create-only manifest/registry must hash revision-2 manifest/registry, round-1 checkpoint/update logs/dataset, family-BC checkpoint/dataset, and this amendment.
- Validate the completed DAgger-1 checkpoint is update `1,000`, uses seed `182,000,001`, and its recorded aggregate training-dataset hash matches family-BC plus DAgger-1 datasets. Validate the checkpoint source map against H6 revision 2.
- Reconcile the stale registry to `completed_dagger_rounds=1`, `active_dagger_round=null`, DAgger-1 `COMPLETE`; continue only rounds 2 and 3 with update seeds `182,000,002–182,000,003` and new rollout blocks. Do not retrain family BC or DAgger round 1.
- Keep run id/count unchanged (`run_id=6`, `run_count=1`). If reconciliation/hash checks fail, or another technical failure occurs, stop without a new H6 run. Paired H6 evaluation block `181,002,000–181,002,159` remains sealed until rounds 2/3 finish; validation/independent-test remain closed.