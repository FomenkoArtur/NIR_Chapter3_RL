# C1 H16 — quiet-state activity gate for the supervised-gain PID policy

**Date:** 2026-12-12  
**Status:** author DRAFT, before H16 data collection/training; supervisor approval pending.  
**Hypothesis:** an additional per-channel activity estimator trained on the registered in-band quiet mask can suppress false PID increments on quiet channels while preserving the bounded gain-scheduled incremental-PID law on disturbed channels.

## H15 evidence motivating H16

- H15 was a defined train-only **FAIL**: closure `−0.3567/−0.6341`, paired IAE-improvement LCB95 `+300.6831`, max S4 FA `0.1043`, divergence `0/8`.
- H15 DAgger improved IAE over H15 BC on `8/8` profiles, but the gain-conditioned action still had S4 FA above `0.02` on `8/8`; the dominant registered failure is false action, not divergence.
- H16 is a new architecture hypothesis, not a threshold change or H15 retry. It estimates per-channel `p_quiet` from history and applies `du_i = (1−p_quiet_i) × du_PID_i`; `quiet_mask` is training supervision only and is never supplied to the actor at deployment.

## Policy and loss

- Preserve the H15 history encoder, normalized class/parameter estimation, G0 baseline gains, H14/H15 gain envelope, and analytic incremental-PID equation/action scaling. Add a zero-initialized bottleneck-4 latent residual adapter and a per-channel `quiet_logit` head. The activity gate is `1−sigmoid(quiet_logit)` and multiplies the structured PID `du` before existing `DU_MAX` clipping/actuator limits. Initialize the quiet head with zero weights and bias `−8`, so the initial gate is `>0.999` and the initialized controller matches fixed-PID commands within `0.001` normalized action.
- The registered target is `quiet_mask` per output/time sample. Add `L_activity = BCEWithLogits(quiet_logit, quiet_mask)` at fixed weight `1.0` to the existing action/gain/class/parameter/quiet-mask losses; labels remain training-only and actor inputs are history-only. Use class-balanced batches and the existing 50/50 expert/aggregated-student scenario-balanced replay.
- Family BC trains all heads (`8,000` updates, LR `1e-3`). During three DAgger rounds (`1,000` each), freeze the base temporal encoder and class/parameter heads; train only the zero-initialized latent adapter, gain head and quiet-probability head at LR `2e-4`. No PPO or warm-start from H15/H14 checkpoints.

## Fresh seed blocks, gates and stops

- H16 BC noise `209,000,000–209,000,159`; DAgger rollout noise `209,001,000–209,001,479`; train-only paired evaluation `209,002,000–209,002,159`; sampler seeds `209,003,000–209,003,002`; profile-cluster bootstrap `209,004,000–209,013,999`; initialization/optimizer seeds `210,000,000–210,000,003`. Verify disjointness against all earlier and sealed blocks before freeze.
- Keep the H9–H15 gates unchanged: overfit closure `>=0.90`, family ratio-of-means closure `>=0.70`, zero divergence, maximum S4 FA `<=0.02`, paired IAE-improvement LCB95 versus run-2 BC `>0`.
- One run and one train-only evaluation only. Any technical failure or defined FAIL/UNDEFINED stops H16; no threshold relaxation, second run, validation or independent-test before all train-only gates pass and one candidate is frozen.