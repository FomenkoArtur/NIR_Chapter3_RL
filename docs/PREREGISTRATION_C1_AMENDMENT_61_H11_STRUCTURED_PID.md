# C1 H11 — bounded history-inferred incremental-PID gain scheduler

**Date:** 2026-12-12  
**Status:** author DRAFT, fixed before H11 scientific rollouts/training; supervisor approval pending.  
**Hypothesis:** replacing a freely learned `du` output with a CNN-predicted bounded PID gain vector and a fixed incremental-PID equation improves closed-loop transfer after the class/parameter-conditioned H10 learner failed its train-only gates.

## H10 evidence and distinction

- H10’s defined train-only result is FAIL: overfit/family closure `−4.9879/−5.9829`, paired IAE-improvement LCB95 `−65.5765`, S4 FA max `0.0591`, divergence `0/8`.
- H10 DAgger improved IAE over H10 BC on all eight profiles but still had higher mean IAE than fixed/matched PID; action loss rose `0.0748 -> 0.1795`, class loss `0.00116 -> 0.1658`, while parameter loss stabilized around `0.11–0.12`. These are observations, not proof of cause.
- H11 changes the action parameterization: the CNN predicts a gain residual; the command increment is analytically computed by incremental PID. H8/H9/H10 checkpoints and data are comparators/provenance only, never H11 training input or initialization.

## Policy and frozen gain envelope

- Deployment input is history-only `history[:, 8:16, :]` for the error sequence plus the full history encoder `(y,e,u)`. The policy predicts class/normalized parameter context from history; true labels/parameters are auxiliary training targets only.
- For each channel `i` and gain component `(kp,ki,kd)`, compute `base_gain[i,j]` from the fixed G0 robust PID and `expert_max[i,j]` as the maximum of initial/switch expert targets in the eight G1 screen-selected profiles. Freeze `gain_upper = max(1.5 * expert_max, 1.25 * base_gain, base_gain + 1e-6)` before H11 data collection.
- Gain head starts at zero residual, so the initialized controller exactly matches the fixed robust PID. At inference: `gain = clip(base_gain + gain_upper * tanh(delta_gain), 0, gain_upper)`; compute `du = kp*(e_t−e_{t−1}) + ki*e_t + kd*(e_t−2e_{t−1}+e_{t−2})`, then normalize/clip by the existing `DU_MAX`. The environment remains responsible for applied-input/slew limits.
- Family BC trains all heads. In DAgger, freeze the temporal encoder, class head and parameter head; update only the gain-residual head on balanced expert/DAgger replay. This specifically tests whether H10’s rising auxiliary/action losses reflect representation drift during DAgger; it is an intervention hypothesis, not a proven H10 cause.

## Budget, data and gates

- One fresh run, `8,000` family-BC + three DAgger rounds × `1,000` updates; no PPO and no warm-start. Scenario-aware 50/50 S4/non-S4 sampler, unchanged per-channel `quiet_mask`, loss weights, PID experts, actuator limits and evaluation gates.
- Fresh seed blocks: BC noise `195,000,000–195,000,159`; DAgger noise `195,001,000–195,001,479`; train-only paired evaluation `195,002,000–195,002,159`; sampler seeds `195,003,000–195,003,002`; bootstrap `195,004,000–195,013,999`; initialization/optimizer seeds `196,000,000–196,000,003`. Verify disjointness against all C1/H5–H10 and sealed blocks before freeze.
- Keep gates unchanged: overfit closure `>=0.90`, family ratio-of-means closure `>=0.70`, zero divergence, maximum S4 FA `<=0.02`, paired IAE-improvement LCB95 versus run-2 BC `>0`.
- Exactly one learner run and one train-only evaluation. Defined FAIL/UNDEFINED or technical failure stops H11; no threshold relaxation, second run, validation or independent-test before all train-only gates pass and one candidate is frozen.