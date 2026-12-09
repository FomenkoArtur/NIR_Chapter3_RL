# B4 Amendment 3 — synthetic B class and source-range freeze

**Date:** 2026-12-09
**Status:** Author DRAFT, recorded after the design-only source fit and before baseline qualification; supervisor confirmation is pending.
**Parent protocol:** B4.0, Amendments 1–2.
**Decision basis:** user decision to retain B as a synthetic class; no learner results, validation outcomes, control, or final data were inspected.
**Source-fit artifact SHA-256:** `4e91ec99eb223f9a7e66c3c577a9ae1bc6e9ad2849713ff0183c7c806571f45f`.

This amendment freezes the first B4 family candidate and the conditions for the one-use baseline qualification. It does not change hypotheses, acceptance thresholds, profile counts, learner budgets, or fail-closed ordering. B4 remains an author DRAFT pending supervisor confirmation.

## Explicit class provenance

- **A (`x7/x8`) and C (`x2/x5`):** candidate ranges are derived from the recorded full-ODE design fits, with the fit limitations below retained as part of the evidence. These are digital-twin response fits, not physical equipment calibration.
- **B (`x1/x4`):** synthetic delay-dominant extension. Keep the prior `K=0.5..2`, `T=1..4`, `theta=2..6`; do not use the ODE fit's `T=120` as a parameter. Record the ODE result as a slow/ramp-like, finite-window response for which all 40 fitted time constants hit the estimator ceiling, so separate `K` and `T` are not identified.
- **D (`x3/x6`):** synthetic damped oscillator prior. The frozen signature occurred in `0/40` source fits, so no ODE-derived `wn/zeta` interval is claimed.

## Frozen candidate intervals

These intervals apply to training, family baseline qualification, and the in-envelope portion of validation. Positive scale/time constants use the Amendment-1 sampling distributions; class assignment remains two channels per class with a seeded permutation.

| Class | `K` | Time constants / ratio | `theta` |
|---|---:|---|---:|
| A | `0.004958441338001265..5.248385572516923` | `T=0.25..73.70785878413925` | `0.25..18` (source lower fit was 0; preregistered floor applies) |
| B, synthetic | `0.5..2` | `T=1..4` | `2..6` |
| C | `1.1468557940521271..4.595541247873651` | `T1=0.6272189371761077..3.0004091155878654`; `T2/T1=1.0000058851570064..1.9577601277384995` | `0.25..1.5` (source lower fit was 0; floor applies) |
| D, synthetic | `0.5..2` | `wn=0.2..0.8`, `zeta=0.15..0.6` | `0.5..2` |

No additional `K/theta` expansion is applied to training ranges: those mechanisms are held out for final extrapolation. This resolves the B4.0 phrase “`K/theta x3` expansion” as a **final mechanism**, not a training-range expansion, so the final mechanism remains out of training distribution.

The 300 final profiles, generated only after candidate freeze, are split into 100 profiles per held-out mechanism: (1) high-gain extrapolation, selecting a class uniformly and applying a factor sampled uniformly from `2..3` times that class's training `K` upper bound to its two channels; (2) delay extrapolation, selecting among eligible classes B/C/D and multiplying the class's training `theta` upper bound by a factor sampled uniformly from `2..3`, capped by the model's validated maximum delay `18`; A is ineligible because its source upper delay is already at that cap; (3) low damping, class D `zeta=0.05..0.149`. Other parameters remain within their training ranges. Profiles are independent clusters and stratified seeds remain sealed until freeze.

The 40 validation profiles retain Amendment 1's 20 interpolation / 20 mild-extrapolation split. Mild extrapolation draws uniformly from valid mechanism/class pairs: `K` for A–D, `theta` for B–D, or `zeta` for D; it applies the `1.25` factor to a randomly selected boundary and rejects no values after profile generation. Any pair that would exceed validated model bounds is omitted from the pair list before sampling.

## Baseline-only qualification and stop rules

- Use the one-use qualification block and the unchanged thresholds: profile-cluster-bootstrap one-sided 95% lower bound of the ratio of mean `IAE_fixed_PID / IAE_class_expert >=1.5`, zero expert divergence, and every off-diagonal class cross-tuning cell lower bound `>=1.5`.
- The cross-tuning matrix includes the synthetic B expert as registered; B is not retuned or narrowed after seeing the matrix. At most three baseline-only design iterations are allowed before qualification. No CNN outcomes can influence those iterations.
- If B's cross-tuning cells fail, record B as `EXCLUDED_BY_REGISTERED_BASELINE_RULE`, publish the complete matrix and baseline summaries with/without its channel pair, and stop the registered four-class learner gate. Any A/C/D-only learner study would require a new protocol amendment before training; it is not automatically authorized here.
- If any fit-derived interval or baseline ratio is undefined, do not call it PASS. Only baseline-only design/requalification on fresh reserved blocks is permitted under a new amendment, within the preregistered attempt budget.
- `control/final`, learner training, Level-2 transfer, and `N=300` remain closed until the gates and single-candidate freeze rules in B4.0 are satisfied.

## Limits kept visible

The A fit envelope includes a high NRMSE of `0.3121` and `18/40` delay-grid boundaries; C includes a high NRMSE of `0.3083` and `20/40` delay-grid boundaries. Those values are not silently filtered. Class B and D are synthetic. If baseline qualification fails, the result is that this preregistered family is not qualified; do not repair it using learner outcomes or reinterpret the B `T=120` fit as a finite time constant.