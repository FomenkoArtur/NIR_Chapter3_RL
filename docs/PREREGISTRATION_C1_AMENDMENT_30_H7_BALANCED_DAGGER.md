# C1 H7 — balanced family-BC + DAgger

**Date:** 2026-12-10  
**Status:** author DRAFT, before H7 optimizer update; supervisor approval pending.  
**Hypothesis:** equal replay of family expert demonstrations and student-trajectory DAgger labels, with explicit quiet-window coverage, avoids the H6 drift toward student-only states and improves control on the eight baseline-qualified profiles.

## H6 diagnosis incorporated

- H6 DAgger improved IAE over H6 family BC on all eight profiles but still had negative family/overfit closure, max S4 FA `0.0651`, and H6 action loss rose across DAgger rounds (`0.1323 -> 0.1683 -> 0.2095`) from the family-BC final `0.0674`.
- The H6 DAgger pool grew to three times the size of the original family-BC corpus. This motivates balanced replay, but remains a hypothesis, not a proven causal diagnosis.
- H5/H6/G1 results, including the H6 candidate, remain immutable. H6 checkpoints, H6 training noise, and H6 evaluation noise are not used as H7 training inputs or initialization; they are frozen comparators only.

## H7 model, procedure and budget

- Train a fresh shared C1 CNN from the registered zero-initialized action head; no checkpoint warm-start. Deployment inputs remain history-only. Use the same frozen profile-tuned incremental-PI teachers, gain switch, architecture, action limits, and multitask loss weights.
- Stage 1: family expert BC for `8,000` updates on the same eight screen-qualified train profiles using new H7 demonstration noise.
- Stage 2: three DAgger rounds (`1,000` updates each) on student-generated trajectories. At every update, sample a `128`-row balanced batch: 50% family-BC teacher rows and 50% aggregated DAgger rows; within each source, target a 50/50 split of fully quiet (`quiet_mask.all(axis=1)`) and other windows, with replacement only within that training source when needed. This changes sampling only; gates and loss weights remain fixed.
- Total budget is one H7 run and `11,000` optimizer updates; fresh seeds: initialization/BC `188,000,000`, DAgger updates `188,000,001–188,000,003`, balanced sampler streams `185,003,000–185,003,002`.
- Fresh, disjoint noise blocks: BC demos `185,000,000–185,000,159`; DAgger rollouts `185,001,000–185,001,479`; paired train-only evaluation `185,002,000–185,002,159`; profile-cluster bootstrap `185,004,000–185,013,999`. No H5/H6 noise or evaluation block is reused.

## Gates and stop rules

- Keep H6 gates unchanged: overfit closure `>=0.90`, family ratio-of-means closure `>=0.70`, zero divergence, maximum S4 FA `<=0.02`, and one-sided profile-cluster LCB95 paired IAE improvement versus run-2 BC `>0`.
- First defined train-only gate failure is H7 `FAIL`; undefined denominators/metrics remain `UNDEFINED`. One technical continuation is allowed only by a separate amendment with no metric/seed-block reuse; no second scientific run.
- Validation and independent-test remain sealed until all train-only H7 gates pass and one candidate is frozen. Independent `N>=300` certificate and real-equipment claims are not authorized by this amendment.