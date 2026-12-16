# C1 H15 — corrected supervised-gain pipeline replication

**Date:** 2026-12-12  
**Status:** author DRAFT, before H15 scientific data/training; supervisor approval pending.  
**Purpose:** a new one-run replication of the H13 supervised-gain hypothesis after H13 stopped in DAgger shape handling and H14 stopped before BC collection on a missing freeze attribute. H13/H14 remain unchanged `NOT EVALUATED / TECHNICAL FAILURE` records.

## H13/H14 history and recovery

- H13 completed family BC `8,000` updates, then failed before DAgger rollout on a 3-D-to-2-D noise shape mismatch. Its BC and first DAgger seed blocks remain retired.
- H14’s separate one-run attempt passed its source freeze and H14 design-only collector smoke, then stopped before family-BC data collection because `run_c1_h14.py` referenced absent `Freeze.GAIN_BOUNDS` instead of `GAIN_BOUNDS_PATH`. H14’s run budget is spent; no H14 scientific profile/noise, optimizer or controller metric was produced.
- H15 keeps the supervised gain-estimation method and corrected repeat-wise collector, while explicitly binding/asserting the frozen gain-bounds path before collection. It is a new DRAFT/seed allocation, not an H13/H14 retry or reuse.

## H15 scientific protocol

- Actor is history-only and estimates bounded per-channel `kp/ki/kd`; its analytic incremental-PID equation computes `du`. Expert gain targets are supervised labels, never actor inputs. Preserve the H14/H13 C1 loss weights, scenario-balanced DAgger, quiet-mask behavior, actuator limits and unchanged train-only gates.
- One run only: family BC `8,000` updates followed by three DAgger rounds × `1,000`; no PPO, no warm-start, no H13/H14 datasets/checkpoints. The corrected DAgger helper calls the rollout collector once per repeat with a 2-D `(profile,scenario)` noise slice.
- Before H15 freeze, execute a deterministic 2-profile/four-repeat design-only smoke using the fresh block `206,500,000–206,500,039`; assert gain-bound attribute existence, each 2-D collector call, row/gain alignment, atomic output and hashes. Smoke is not scientific evaluation.

## Fresh H15 blocks and stop rules

- H15 BC noise `207,000,000–207,000,159`; DAgger rollout noise `207,001,000–207,001,479`; paired train-only evaluation `207,002,000–207,002,159`; sampler seeds `207,003,000–207,003,002`; profile-cluster bootstrap `207,004,000–207,013,999`; initialization/optimizer seeds `208,000,000–208,000,003`. Verify disjointness against all previously allocated H13/H14 and sealed blocks.
- Acceptance remains unchanged: overfit closure `>=0.90`, family ratio-of-means closure `>=0.70`, zero divergence, maximum S4 FA `<=0.02`, paired IAE-improvement LCB95 versus run-2 BC `>0`.
- Freeze code/protocol/tests/seed registry before H15 scientific data. One learner run and one train-only paired evaluation; technical failure or defined FAIL/UNDEFINED stops H15. No validation/independent-test unless all train-only gates PASS and one candidate is frozen.