# C1 H12 — adapter-based DAgger for the structured PID gain scheduler

**Date:** 2026-12-12  
**Status:** author DRAFT, before H12 data collection/training; supervisor approval pending.  
**Hypothesis:** a small trainable latent adapter plus low-rate class/parameter-head updates during student-state DAgger can address H11’s distribution shift while the analytic incremental-PID law keeps the action structure constrained.

## H11 evidence and design distinction

- H11’s train-only result is defined **FAIL**: closure `−1.0798/−1.3638`, paired IAE-improvement LCB95 `+262.2771`, max S4 FA `0.0706`, divergence `0/8`.
- Saved H11 losses show DAgger action loss rising `0.0649 -> 0.1582`, class loss `0.00121 -> 2.3707`, and parameter loss `0.0323 -> 0.2083`; IAE improved versus H11 BC on `8/8` profiles but remained worse than fixed/matched PID. This is compatible with student-state distribution shift and frozen feature/ID-head mismatch, but does not prove a unique cause.
- H12 is a new hypothesis, not a retry of H11: keep H11’s bounded incremental-PID gain law and bound formula, but add a zero-initialized latent residual adapter and permit slow class/parameter-head adaptation during DAgger. Do not warm-start from H11/H10 learner weights or reuse their training rows.

## Architecture and optimizer schedule

- Deployment input stays history-only `(y,e,u)`. The encoder predicts class probabilities and normalized parameter estimates; no true class, scenario ID, profile label, or plant parameter is passed to the actor.
- Add `z' = z + A₂(ReLU(A₁(z)))`, adapter bottleneck `4`, zero-initialized final projection. The PID gain head continues to predict bounded residual gains around the registered robust-PID base, and the same analytic incremental-PID equation computes `du`.
- Family BC: `8,000` updates, all trainable parameters at LR `1e-3`. DAgger: three rounds × `1,000` updates on the 50/50 expert/aggregated-student scenario-balanced replay; freeze the base convolutional encoder, train the latent adapter/class/parameter/gain heads at a single frozen LR `2e-4`. No PPO.
- Preserve the per-channel in-band `quiet_mask`, all registered loss weights, `|u|/|du|` limits, PID expert registry, and H9 gates. The DAgger action labels remain the incremental expert targets; no zero action is invented for out-of-band S4 states.

## H12 fresh seed/budget ledger and stop rule

- Exactly one fresh run (`11,000` optimizer updates). H12 BC noise `199,000,000–199,000,159`; DAgger rollout noise `199,001,000–199,001,479`; train-only paired evaluation `199,002,000–199,002,159`; balanced-sampler seeds `199,003,000–199,003,002`; profile-cluster bootstrap `199,004,000–199,013,999`; initialization/optimizer seeds `200,000,000–200,000,003`.
- Check disjointness against all B5/C1 G1/H5–H11, calibration, validation, and sealed independent-test blocks before freeze. H10/H11 outputs are comparators only.
- Keep the unchanged gates: overfit closure `>=0.90`, family ratio-of-means closure `>=0.70`, zero divergence, max S4 FA `<=0.02`, and paired IAE-improvement LCB95 vs run-2 BC `>0`.
- Any defined FAIL/UNDEFINED or technical failure stops H12; no second run, threshold change, validation, or independent-test before all train-only gates pass and one candidate is frozen.