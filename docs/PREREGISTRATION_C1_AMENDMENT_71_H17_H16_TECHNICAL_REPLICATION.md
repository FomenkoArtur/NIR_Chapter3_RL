# C1 H17 — corrected one-run replication of the activity-gated PID hypothesis

**Date:** 2026-12-12  
**Status:** author DRAFT, before H17 data/training; supervisor approval pending.  
**Purpose:** reproduce H16’s activity-gated structured PID after H16 stopped on an orchestration tuple-unpack error before DAgger optimization/evaluation. H16 remains `NOT EVALUATED / TECHNICAL FAILURE`; it is not reclassified as a scientific failure.

## H16 failure and correction

- H16 completed `8,000` BC updates and one DAgger student rollout collection, then unpacked only two values from the three-value repeatwise collector return `(dataset, gain_targets, collector_stats)`.
- H16’s family-BC block `209,000,000–209,000,159` and first DAgger block `209,001,000–209,001,159` are retired; no H16 candidate/metrics exist. H17 uses no H16 data/checkpoint as initialization or training data.
- Add a regression test that the runner handles all three collector return values and retains per-repeat statistics before H17 source freeze.

## H17 unchanged scientific setup

- Use H16’s author-DRAFT activity-gated structured PID, `p_quiet` supervision from `quiet_mask`, incremental-PID action equation, frozen base encoder/ID heads during DAgger, scenario-balanced sampler, optimizer schedule, loss weights, and existing controller gates without changes.
- Run one fresh family-BC stage (`8,000` updates), three DAgger rounds (`1,000` each), and one paired train-only evaluation. No PPO/warm-start.
- Seed blocks: BC noise `213,000,000–213,000,159`; DAgger noise `213,001,000–213,001,479`; train-only evaluation `213,002,000–213,002,159`; sampler `213,003,000–213,003,002`; profile bootstrap `213,004,000–213,013,999`; initialization/optimizer `214,000,000–214,000,003`. Verify disjointness against H13–H16 and sealed blocks before use.
- Gates remain unchanged: overfit closure `>=0.90`, family ratio-of-means closure `>=0.70`, zero divergence, max S4 FA `<=0.02`, paired IAE-improvement LCB95 versus run-2 BC `>0`.
- One run/evaluation only. Technical failure or defined FAIL/UNDEFINED stops H17; validation/independent-test stay sealed unless all train-only gates pass and one candidate is frozen.