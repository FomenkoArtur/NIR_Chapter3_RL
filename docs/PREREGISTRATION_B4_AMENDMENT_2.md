# B4 Amendment 2 — source-fit procedure and range construction

**Date:** 2026-12-09
**Status:** Author DRAFT, recorded before B4 full-ODE source fitting; supervisor confirmation is pending.
**Parent protocol:** B4.0 and Amendment 1 (`prereg-B4-20261209-amend1`).
**Scope:** Freeze the model-reduction estimator and deterministic conversion of source fits into B4 design envelopes. Only B4 implementation/unit tests have been run; no source-fit, baseline, learner, validation, control/final, or transfer result has been inspected. This amendment does not change hypotheses, sample counts, acceptance thresholds, or learner gates.

## Source step responses

Use the five products in `plant_equations.PRODUCTS`, ticks `40,70,85,100`, the existing 8-by-8 paired command-step response construction, `±0.05` normalized command amplitude, and an 80-tick response window. The `±0.025` amplitude responses are reserved as held-out amplitude-fit diagnostics and are not used to select ranges. No learner or profile-selection outcome is available to this estimator. Record raw response curves and code/config/source hashes.

The fixed channel-to-source-class map is `x1/x4 → B`, `x2/x5 → C`, `x3/x6 → D`, and `x7/x8 → A`. Use the diagonal command-to-output response for each channel's direct fit. Keep cross-channel responses separately for reporting; they do not alter the Level-0 independent-channel source fits. The fitted command-to-output sign is converted to positive B4 gain magnitude `K=abs(K_signed)` and a separate control-polarity label; no sign is hidden in `K`.

## Estimator frozen before fitting

- A/B use a first-order delayed step response `K_signed*(1-exp(-max(t-theta,0)/T))*1[t>=theta]`.
- C uses the existing robust two-lag step-response estimator and records sorted `T1,T2` and `theta`.
- D uses the underdamped second-order step-response form with `wn∈[0.2,0.8]`, `zeta∈[0.15,0.6]`, signed gain, and effective delay. The source full ODE is called oscillatory only when the normalized diagonal response has a peak/trough overshoot of at least `2%` of its final absolute response and at least two derivative-sign reversals whose magnitudes exceed `1e-3` of the largest absolute response increment. Otherwise D is marked `SYNTHETIC_EXTENSION`; its fit values are diagnostic only and are excluded from source ranges.
- All fits use finite ticks, time constants in `[0.25,120]`, `theta` grid `0..18` in `0.25`-tick increments, response-standard-deviation scaling, SciPy `least_squares` with `soft_l1`, `f_scale=1`, and at most 300 function evaluations per grid point. A zero/near-zero response (`ptp<1e-8`) is `UNIDENTIFIABLE`, not silently substituted.
- Report RMSE, normalized RMSE, `R²`, delay/time-constant boundary flags, source response, and the fit's paired-amplitude validation error. The latter is descriptive and cannot be used to tune against a learner.

## Range construction before qualification

For eligible A/B/C fits, source `K` is the minimum/maximum absolute fitted gain over all products/ticks/channel members of that class; source `theta` is the minimum/maximum fitted effective delay; source `T` or `T1/T2` ranges are the observed fitted extrema (no extra time-constant expansion). B4 family `K` bounds are `[source_K_min/3, source_K_max*3]`. Define `theta_low=max(0.25, source_theta_min)` and `theta_high=max(theta_low, source_theta_max)`; B4 delay bounds are `[max(0.25, theta_low/3), min(18, theta_high*3)]`. If all fits are at zero, the resulting `0.25`-tick lower floor is synthetic and must be labelled as such. C retains the observed `T2/T1` ratio range. Every interval is intersected with the model's validated numerical bounds and any truncation is explicitly reported; an empty/invalid interval blocks qualification and requires a baseline-only redesign amendment.

If D has no qualifying oscillatory signature, its B4 source interval remains the explicit preregistered synthetic prior (`K 0.5..2`, `wn 0.2..0.8`, `zeta 0.15..0.6`, `theta 0.5..2`); final lower-damping extrapolation is separately frozen before qualification. The B4 fit/range report must be committed with a new range-freeze amendment, hash, and `prereg-B4-*` tag before the one-use baseline qualification block is opened. No CNN or learner data may influence these intervals.