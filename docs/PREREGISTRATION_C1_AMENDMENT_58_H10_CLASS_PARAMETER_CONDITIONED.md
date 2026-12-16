# C1 H10 — history-inferred class and parameter-conditioned DAgger

**Date:** 2026-12-12  
**Status:** author DRAFT, frozen before H10 profile rollout/training; supervisor approval pending.  
**Hypothesis:** conditioning the incremental action head on the policy’s own history-inferred per-channel class probabilities and normalized plant-parameter estimates improves transfer over H9’s class-only conditioning, without providing privileged labels to the deployed actor.

## H9 evidence motivating H10

- H9 class-conditioned DAgger was a defined train-only **FAIL**: overfit/family closure `−3.4596/−4.3953`, paired IAE-improvement LCB95 versus run-2 BC `+49.9311`, max S4 FA `0.0672`, divergence `0/8`.
- H9 DAgger improved IAE over H9 family BC on `8/8` profiles, but over run-2 BC on only `6/8`. Final action loss rose `0.0649 -> 0.1287` across BC/DAgger, and auxiliary class loss rose `0.00083 -> 0.0587`. These are observed associations, not a causal proof.
- H10 changes one architectural mechanism: feed normalized per-channel parameter predictions into the action head alongside predicted class probabilities. H9 weights/data remain comparators only; no H9 checkpoint or training row initializes H10.

## H10 architecture and training

- Actor input is strictly the measured history `(N,u,e)`; `scenario_id`, true class, true plant parameters, expert gains and profile IDs are never action inputs.
- A shared temporal CNN predicts normalized log-parameter estimates and per-channel class logits from history. The action head receives the latent vector, softmax class probabilities, and bounded predictions from that same network; no privileged target is concatenated into the actor.
- Initialize the action head to exact zero. Use the existing expert incremental-PI/PID labels, scenario-aware balanced BC/DAgger sampler, per-channel in-band `quiet_mask`, loss weights, actuator constraints and C1 H9 acceptance gates unchanged.
- Budget: one fresh `8,000`-update family-BC stage plus three `1,000`-update DAgger rounds; no PPO, no warm-start. Select/evaluate only on the fresh H10 train-only paired block. No second scientific run.

## Fresh seed blocks and stop rules

- H10 BC demo noise `195,000,000–195,000,159`; DAgger rollout noise `195,001,000–195,001,479`; train-only paired evaluation `195,002,000–195,002,159`; balanced-sampler seeds `195,003,000–195,003,002`; profile-cluster bootstrap `195,004,000–195,013,999`; initialization/optimizer seeds `196,000,000–196,000,003`.
- Validate all H10 blocks against every B5/C1 G1/H5/H6/H7/H8/H9 block and sealed validation/independent-test ranges before freeze. Training/holdout remain disjoint.
- Preserve unchanged gates: overfit closure `>=0.90`, family ratio-of-means closure `>=0.70`, zero divergence, maximum S4 FA `<=0.02`, paired IAE-improvement LCB95 versus run-2 BC `>0`.
- Defined FAIL/UNDEFINED or technical failure stops H10; no threshold relaxation, second run, validation or independent-test before all train-only gates pass and one candidate is frozen.