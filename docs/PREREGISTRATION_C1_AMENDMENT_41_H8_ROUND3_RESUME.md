# C1 H8 run-8 DAgger round-3 continuation amendment 41

**Date:** 2026-12-10  
**Status:** author DRAFT, before H8 DAgger round-3 update; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_39_H8_SCENARIO_AWARE_DAGGER.md`

## H8 run-8 technical state

- Family BC completed `8,000` updates and DAgger rounds 1/2 completed `1,000` updates each. DAgger round-3 student rollout data were collected and saved.
- The run stopped before round-3 balanced dataset/training because the sampler seed container held only start/end values but was indexed as one seed per round.
- Balanced sampler seeds `191,003,000` (round 1) and `191,003,002` (round 2), optimizer seeds `192,000,000–192,000,002`, family-BC data, and all three DAgger rollout blocks are consumed. Balanced sampler seed `191,003,001`, optimizer seed `192,000,003`, H8 train-only evaluation and bootstrap remain reserved.
- No H8 train/evaluation metric, validation, or independent-test metric was produced; the technical failure record and revision-1 manifest/registry remain immutable.

## Same-run continuation

- Explicitly map balanced sampler seeds as `(191,003,000, 191,003,002, 191,003,001)` for rounds 1/2/3. The first two reproduce the already frozen balanced replay datasets; the third is the sole unused value in the originally registered block `191,003,000–191,003,002`.
- Create H8 revision-2 manifest/registry with the technical failure, H8 revision-1 manifest/registry, family-BC/Dagger-1/Dagger-2 checkpoints, all completed update summaries, three DAgger datasets, and balanced-round-1/2 datasets.
- Preserve `run_id=8`, `run_count=1`, and the completed `10,000` updates. Load the DAgger-round-2 checkpoint and continue only the registered round-3 balanced replay/update (`seed=192,000,003`); do not repeat family BC or rounds 1/2.
- H8 train-only evaluation remains reserved until round 3 completes. Validation/independent-test remain sealed; no gate or budget changes.