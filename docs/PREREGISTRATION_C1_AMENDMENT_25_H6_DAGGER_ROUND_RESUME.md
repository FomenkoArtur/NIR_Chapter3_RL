# C1 H6 DAgger round-1 resume amendment 25

**Date:** 2026-12-10  
**Status:** author DRAFT, before DAgger round 2; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_20_H6_DAGGER_RESUME.md`

## H6 run-6 state

- Family BC completed at `8,000` updates; DAgger round 1 completed at `1,000` updates and its dataset/checkpoint/update summaries were saved.
- The run stopped before round-2 rollout because the registry retained `active_dagger_round=1` after the round-1 checkpoint had completed. No round-2/3 rollout, H6 paired evaluation, validation or independent-test metric was produced.
- Round-1 rollout noise `181,001,000–181,001,159` and optimizer seed `182,000,001` are consumed and frozen. Do not recollect or repeat round 1.

## Same-run continuation

- Correct the post-round completion transition to atomically clear `active_dagger_round` and record round-1 `COMPLETE` after its final checkpoint.
- Create H6 revision-3 manifest/registry covering revision-2, the technical stop record, family-BC/round-1 checkpoints and update logs. Preserve the same `run_id=6`, `run_count=1`, 9,000 completed updates, and remaining DAgger seeds `182,000,002–182,000,003` as reserved.
- Resume the same run from the round-1 DAgger checkpoint and saved round-1 data; continue only rounds 2/3. Do not retrain family BC or replay round-1 rollout data.
- Evaluation block `181,002,000–181,002,159` remains reserved and must not be used until DAgger rounds 2/3 complete. Validation/independent-test remain sealed; no gate or budget changes.