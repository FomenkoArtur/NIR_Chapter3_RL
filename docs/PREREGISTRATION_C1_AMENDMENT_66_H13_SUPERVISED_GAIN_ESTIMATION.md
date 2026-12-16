# C1 H13 — supervised history-to-PID-gain estimation

**Date:** 2026-12-12  
**Status:** author DRAFT, before H13 data collection/training; supervisor approval pending.  
**Hypothesis:** directly supervising the CNN’s bounded per-channel PID-gain estimates with profile-expert gain labels, then applying the incremental-PID equation analytically, improves transfer compared with H11/H12 where gain adaptation was driven only by action loss.

## H12 evidence and distinction

- H12’s defined train-only FAIL was `closure=−0.3947/−1.3500`, paired IAE-improvement LCB95 `+258.0287`, S4 FA max `0.0381`, divergence `0/8`; DAgger improved over H12 BC on `6/8`, but mean IAE remained worse than fixed/matched PID.
- H11/H12 used bounded gain residuals trained through action imitation without direct per-profile expert-gain regression. H13 adds a dedicated supervised gain target on expert and student-DAgger histories; H11/H12 checkpoints/data remain comparators only.

## H13 architecture and learning target

- Deployment actor input is only the rolling `(y,e,u)` history. True object class, scenario label, expert gains and plant parameters are never actor inputs.
- Shared temporal encoder predicts normalized per-channel `log(kp,ki,kd)` and auxiliary class/plant-parameter estimates. The action is computed by the fixed incremental-PID law `du=kp*(e_t−e_{t−1})+ki*e_t+kd*(e_t−2e_{t−1}+e_{t−2})`; output normalization, `DU_MAX`, actuator amplitude and slew limits remain unchanged.
- Gain labels come only from the frozen G1 profile tuning registry: initial/switch expert gains are assigned to each sequence from its registered profile and program phase. The gain head is bounded by the frozen H11 expert envelope and starts exactly at the G0 robust-PID gains. No H11/H12 model or learner data initializes H13.
- Loss: existing action/class/parameter/quiet-mask losses plus normalized `L_gain = MSE(log1p(gain_pred), log1p(gain_expert))` with fixed weight `1.0`. In DAgger the same expert gain target labels student-state histories; apply the unchanged scenario-balanced BC/DAgger replay.

## Budget, fresh seeds and stop rules

- One fresh run: family BC `8,000` updates, then three DAgger rounds × `1,000`; no PPO. H13 BC noise `203,000,000–203,000,159`; DAgger rollout noise `203,001,000–203,001,479`; paired train-only evaluation `203,002,000–203,002,159`; sampler seeds `203,003,000–203,003,002`; profile-cluster bootstrap `203,004,000–203,013,999`; initialization/optimizer seeds `204,000,000–204,000,003`.
- Validate all H13 blocks against every earlier C1 block and sealed validation/independent-test ranges before freeze. Keep acceptance thresholds unchanged: overfit closure `>=0.90`, family ratio-of-means closure `>=0.70`, zero divergence, max S4 FA `<=0.02`, paired IAE-improvement LCB95 vs run-2 BC `>0`.
- Exactly one learner run and one train-only evaluation. Defined FAIL/UNDEFINED or technical failure stops H13; do not relax gates, repeat training, or open validation/independent-test before all train-only gates pass and one candidate is frozen.