# C1 H14 — corrected supervised-gain pipeline replication

**Date:** 2026-12-12  
**Status:** author DRAFT, frozen before H14 scientific data/training; supervisor approval pending.  
**Purpose:** a new one-run replication of the supervised history-to-expert-gain method after H13 stopped technically before DAgger rollout. H13 remains `NOT EVALUATED / TECHNICAL FAILURE`; no H13 controller metric is reclassified.

## H13 stop and H14 technical correction

- H13 family BC completed `8,000` updates. DAgger round 1 stopped before any rollout because the runner passed noise shaped `(profiles, scenarios, repeats)` to an API expecting `(profiles, scenarios)`.
- H13 BC block `203,000,000–203,000,159` and first DAgger block `203,001,000–203,001,159` are spent/retired; H14 uses no H13 dataset/checkpoint as initialization or training data.
- H14 DAgger collection iterates the registered repeat axis and makes one valid 2-D `(profile, scenario)` noise call per repeat. A deterministic unit test and a design-only 2-profile/four-repeat collector smoke using only reserved design seed block `204,500,000–204,500,039` (2 profiles × 5 scenarios × 4 repeats) must pass before H14 source freeze; the smoke generates no registered H14 scientific outcome and is disjoint from all H13/H14 scientific blocks.

## H14 scientific method and gates

- Keep the H13 architecture/loss: history-only CNN estimates bounded per-channel `kp/ki/kd` gains; the incremental PID law computes `du`; expert gains are labels only, not actor inputs. Use the same frozen G0/G1 gain bounds, G1 profile registry, scenario-balanced BC/DAgger replay, and one `8,000 + 3×1,000` update run.
- Keep all C1 gates unchanged: overfit closure `>=0.90`, family ratio-of-means closure `>=0.70`, zero divergence, maximum S4 FA `<=0.02`, paired IAE-improvement LCB95 versus run-2 BC `>0`.
- Fresh seed blocks: H14 BC noise `205,000,000–205,000,159`; DAgger rollout noise `205,001,000–205,001,479`; train-only paired evaluation `205,002,000–205,002,159`; balanced-sampler seeds `205,003,000–205,003,002`; profile-cluster bootstrap `205,004,000–205,013,999`; initialization/optimizer seeds `206,000,000–206,000,003`. Verify disjointness against all earlier and sealed blocks.
- Exactly one learner run and one train-only evaluation. No retries, threshold changes, validation or independent-test before all train-only gates pass and one candidate is frozen; any H14 technical failure or gate failure closes this replication.