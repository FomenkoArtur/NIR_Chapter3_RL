# C1 H8 run-8 balanced-sampler seed resume amendment 40

**Date:** 2026-12-10  
**Status:** author DRAFT, before H8 DAgger round-3 optimizer update; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_39_H8_SCENARIO_AWARE_DAGGER.md`

## H8 run-8 technical state

- H8 family BC (`8,000` updates), DAgger rounds 1 and 2 (`1,000` each), and all three DAgger rollout datasets completed and were saved. The run stopped before DAgger round-3 balanced dataset/optimizer update because `BALANCED_SAMPLER_SEEDS` was stored as a two-element range but indexed as three per-round seeds.
- Run seed `192,000,000`, DAgger optimizer seeds `192,000,001–192,000,002`, H8 BC/DAgger rollout noise, and balanced-sampler seeds `191,003,000` (round 1) and `191,003,002` (round 2) are consumed. Round-3 optimizer seed `192,000,003`, balanced-sampler seed `191,003,001`, train-only evaluation block `191,002,000–191,002,159`, and bootstrap block remain reserved.
- No H8 paired evaluation, validation or independent-test metric was produced; the original H8 technical result and revision-1 manifest/registry remain immutable.

## Same-run continuation

- Record an explicit per-round seed mapping: round 1 `191,003,000`, round 2 `191,003,002`, round 3 `191,003,001`; all are inside the registered unused/used block `191,003,000–191,003,002`, with no reuse.
- Create H8 revision-2 manifest/registry over revision 1, the technical failure, H8 family-BC and DAgger-1/2 checkpoints/update summaries/data, DAgger-3 rollout dataset, and current source/tests.
- Preserve `run_id=8`, `run_count=1`, and the completed `10,000` updates. Resume from the DAgger-2 checkpoint; do not retrain BC or DAgger rounds 1/2, and do not replay any rollout noise.
- Use only balanced-sampler seed `191,003,001` and optimizer seed `192,000,003` for DAgger round 3. Evaluation and holdouts remain closed until round 3 completes and the one-use train-only evaluation begins.