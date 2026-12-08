# B4 Amendment 1 — fixed sampling and excitation rules

**Date:** 2026-12-09
**Status:** Author DRAFT, recorded before B4 scientific runs; supervisor confirmation is pending.
**Parent:** `prereg-B4-20261209-v1` (`7734943`)
**Scope:** Resolve operational details that were left as implementation rules in B4.0. No B4 identification, baseline qualification, learner, validation, holdout, or transfer outcome has been inspected. This amendment does not change hypotheses, profile counts, gates, thresholds, run budgets, or stop rules.

This amendment overrides the B4.0 identification response-window length from 60 to 80 ticks to match the already registered fit-design window in `tools/identify_reduced_model.py`. The command excitation remains `±0.05` normalized actuator units; the held-out amplitude check is `±0.025`. Responses are evaluated at every registered product and operating tick `40,70,85,100`. A channel with no oscillatory response in the full ODE is not relabeled as an identified oscillator; class D remains an explicitly synthetic extension as stated in B4.0.

## Frozen profile sampling rules

- Every 8-channel profile contains exactly two channels from each of classes A, B, C, and D. The class-to-channel assignment is a uniform random permutation from that profile's parameter RNG stream.
- Positive `K`, `T`, `T1`, and `wn` are drawn log-uniformly within the currently frozen class interval. `theta`, `zeta`, and `T2/T1` are drawn uniformly within their frozen intervals. There is no post-draw rejection/resampling except rejecting invalid/non-finite values; invalid design envelopes are repaired using baseline-only design data before qualification.
- Level 0 uses the identity input-coupling matrix. At Level 1, each row's off-diagonal absolute mass is first drawn uniformly from `[0,0.30]`, split with `Dirichlet(1,…,1)` across the other seven channels, then assigned independent equiprobable signs; the diagonal remains one. This produces the preregistered maximum row sum and a reproducible signed coupling matrix.
- Sensor noise is additive Gaussian AR(1) on normalized measurements with marginal standard deviation `0.01` and coefficient `0.35`, independently seeded by profile/channel. The same noise realization is paired across controllers. No quantization or bias is added in B4 unless a later pre-run amendment explicitly adds it.
- The reference is piecewise constant on all eight normalized outputs: zero before tick 20, `+0.15` on `[20,55)`, `−0.15` on `[55,90)`, and `+0.10` from tick 90 to the end. Episode horizon is 140 ticks. The controller receives the reference and error history.
- The bounded disturbance definitions used in B4 are fixed to the reduced-model S1–S5 implementation: onset tick 40; S1 is an `x1` ramp to `+0.35` over 30 ticks; S2 is an `x6` pulse of `+0.45` for 2 ticks; S3 is an `x8` step of `+0.30`; S4 is zero disturbance; S5 is an `x7` step of `+0.25`. These normalized profiles are not claims of measured production disturbances.

## Validation and holdout allocation

The 40 validation profiles comprise 20 interpolation profiles sampled within the frozen train envelope and 20 mild-extrapolation profiles. For the latter, exactly one mechanism per profile is selected uniformly from `K`, `theta`, or `zeta`; the selected value is extended by a factor `1.25` beyond one randomly selected train-range boundary, while other parameters stay within range. This validation extrapolation does not include the held-out `K x3`, `theta x3`, or lower-`zeta` final mechanisms.

Exact numeric validation/final intervals still depend on the fit-derived source ranges. A separate range-freezing amendment, including the identified parameter report hash and expanded intervals, remains mandatory before one-use baseline qualification. Final and control profile generation remains prohibited before the single candidate is frozen. The control eligibility rule remains baseline-only: fixed nominal PID has no divergence and its mean IAE is at most `1.10` times the retuned-expert mean IAE over the registered suite; selection and eligibility yield are reported, not tuned using CNN results.

The existing master seed blocks and all gates in B4.0 are unchanged. Within each profile, parameter, disturbance, and sensor streams use deterministic child seeds and are recorded separately. Technical tests do not consume scientific profile blocks.