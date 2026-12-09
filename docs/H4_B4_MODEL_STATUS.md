# H4 B4 reduced-model implementation status

**Study:** B4, separate from the historical B3 learner line.
**Status:** reduced-model implementation and technical checks are complete; source fits are design-only, candidate ranges are frozen by Amendment 3, and one-use baseline qualification is a defined `FAIL`; learner gates are stopped/not run.
**Frozen model-code tag:** `prereg-B4-20261209-level0-model` (`5cfd5ff`).
**Protocol:** `docs/PREREGISTRATION_B4.md` plus Amendments 1–5; all are author DRAFTs pending supervisor confirmation.

## Implemented

- `plant_reduced_b4.py` adds per-channel classes A/B/C/D: first-order lag, delayed first-order lag, two first-order lags in cascade, and a damped second-order oscillator. It supports fractional measurement/transport delay through a newest-first finite output history, batch NumPy/Torch operations, a sampled `(A,B,C)` linearization, and finite parameter/coupling validation.
- The B4 state has 16 process coordinates plus 18 delayed output samples for each of 8 channels (`N_S=160`). First-order modes use exact exponential sample updates, the two-lag cascade uses exact lag updates, and the oscillator uses one registered RK4 sample step. This is a declared synthetic model, not an identified physical model.
- Level 1's signed off-diagonal coupling is generated with row absolute sum at most `0.30`; Level 0 is identity-coupled. Magnitude and command-slew bounds are a separate environment operation (`|u|<=1`, `|du|<=0.25`).
- The B3 `plant_reduced.py` schema and state dimension remain unchanged (`N_S=112`) and retain the exact SHA-256 frozen by the B3 A4 amendment. B4 is isolated in `plant_reduced_b4.py`; no B4 aliases are added to the hash-frozen B3 module.
- Reference steps and bounded S1–S5 disturbances are implemented as fixed profile helpers. `h4_b4_rollouts.py` adds the paired AR(1) measurement-noise and actuator-limited rollout path for the baseline screen.
- `tools/identify_b4_source_ranges.py` implements the B4 first-/two-lag/underdamped response fits, the frozen oscillation signature, source-range summary, protocol-hash guard, and atomic design-report writing. Its full-ODE source fit has run once for design only; see `docs/H4_B4_SOURCE_FIT_DESIGN.md`.

## Technical verification

- B4 model tests: `12 passed` under the frozen Level-0 model commit.
- Combined B3 reduced-model, FOPDT, rollout, and B4 model tests: `54 passed` under the frozen Level-0 model commit.
- Combined B4 model and source-fitter unit tests: `18 passed` under identification code tag `prereg-B4-20261209-identification-code-v2`.
- Combined B4 model, source-fit, and baseline implementation tests: `29 passed` before the one-use qualification.

## Design-only full-ODE source-fit result

The source fit was run once under code tag `prereg-B4-20261209-identification-code-v2` (`28fd50e`) and protocol SHA-256 `03fca5b7c1b9931a6156eb32e0021a3bf27679bb377e8305654630f24647ce8f`. It is stored in `diagnostics/h4_b4_source_ranges_design_20261209.json`. This is a design diagnostic and input to the pre-qualification range amendment; it is not itself a family qualification or learner result.

| Source class | Fitted magnitude/range | Fit diagnostic | Interpretation |
|---|---|---|---|
| A, `x7/x8` | `K=0.00496..5.248`, `T=0.25..73.71`, `theta=0..18` | median NRMSE `0.127`, max `0.312`; delay boundary `18/40` | Fit quality and delay identifiability vary materially by product/tick. |
| B, `x1/x4` | `K=17.84..25.95`, `T=120` in all `40/40`, `theta=4` | median NRMSE `0.0229`; `T` reached the optimizer's upper bound in every row | The low residual does not identify separate `K` and `T`; the fitted response is effectively very slow/ramp-like, not the preregistered delay-dominant `T=1..4` class. |
| C, `x2/x5` | `K=1.147..4.596`, `T1=0.627..3.000`, `T2=0.628..4.043`, `theta=0..1.5` | median NRMSE `0.0148`, max `0.308`; delay boundary `20/40` | Mixed fit quality and boundary-sensitive delay estimates. |
| D, `x3/x6` | Kept at the synthetic prior | Oscillatory signature `0/40`; both vibration channels fail the frozen signature | D is a synthetic extension, not identified from this full ODE. |

At the source-fit result snapshot, numeric ranges were not frozen. Amendment 3 later retained B as an explicitly synthetic prior and froze candidate ranges before qualification; it did not reinterpret the B `T=120` boundary fit as a parameter. The resulting baseline qualification is reported separately in `docs/H4_B4_BASELINE_QUALIFICATION_RESULT.md`.

## Scientific work not performed

- Fit-derived range selection and one-use baseline-only qualification have run; cross-tuning failed. Learner training, sanity, validation selection, control/final evaluation, Level-2 transfer, and `N=300` certification have not run.
- `plant_reduced_b4.py` retains its broad design priors; Amendment 3 freezes the candidate ranges in `h4_b4_experts.FROZEN_RANGES` for the one-use baseline screen. These ranges are not evidence of physical calibration.
- Class D is a synthetic extension unless the registered full-ODE step response demonstrates an oscillatory mode. No such demonstration is claimed here.
- B3 overfit attempt 1 and attempt 2 remain historical FAILs; no prior B3 result is reinterpreted as B4 evidence.