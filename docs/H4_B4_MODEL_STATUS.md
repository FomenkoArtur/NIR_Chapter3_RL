# H4 B4 reduced-model implementation status

**Study:** B4, separate from the historical B3 learner line.
**Status:** model implementation and technical regression checks are complete; source-range identification, baseline qualification, and all learner gates are `NOT RUN`.
**Frozen model-code tag:** `prereg-B4-20261209-level0-model` (`5cfd5ff`).
**Protocol:** `docs/PREREGISTRATION_B4.md` plus Amendments 1–2; all are author DRAFTs pending supervisor confirmation.

## Implemented

- `plant_reduced_b4.py` adds per-channel classes A/B/C/D: first-order lag, delayed first-order lag, two first-order lags in cascade, and a damped second-order oscillator. It supports fractional measurement/transport delay through a newest-first finite output history, batch NumPy/Torch operations, a sampled `(A,B,C)` linearization, and finite parameter/coupling validation.
- The B4 state has 16 process coordinates plus 18 delayed output samples for each of 8 channels (`N_S=160`). First-order modes use exact exponential sample updates, the two-lag cascade uses exact lag updates, and the oscillator uses one registered RK4 sample step. This is a declared synthetic model, not an identified physical model.
- Level 1's signed off-diagonal coupling is generated with row absolute sum at most `0.30`; Level 0 is identity-coupled. Magnitude and command-slew bounds are a separate environment operation (`|u|<=1`, `|du|<=0.25`).
- The B3 `plant_reduced.py` schema and state dimension remain unchanged (`N_S=112`). Its B4 additions are explicitly namespaced aliases; B3 callers continue to use their existing functions.
- Reference steps and bounded S1–S5 disturbances are implemented as fixed profile helpers. Measurement-noise generation and rollout orchestration are not yet integrated in this model-only step.
- `tools/identify_b4_source_ranges.py` implements the B4 first-/two-lag/underdamped response fits, the frozen oscillation signature, source-range summary, protocol-hash guard, and atomic design-report writing. Its full-ODE source fit has not been run.

## Technical verification

- B4 model tests: `12 passed` under the frozen Level-0 model commit.
- Combined B3 reduced-model, FOPDT, rollout, and B4 model tests: `54 passed` under the frozen Level-0 model commit.
- B4 source-fitter unit tests are added but have not yet been executed in this commit.
- Tests cover balanced seeded profiles, Level-1 coupling bounds, exact lag recurrences, fractional-delay interpolation, setpoint/scenario bounds, actuator limits, finite-state/linearization shapes, stability over the declared oscillator corners, and NumPy/Torch parity with a finite action gradient.

## Scientific work not performed

- No B4 step-response identification, fit-derived range selection, baseline-only family qualification, cross-tuning screen, learner training, sanity, validation selection, control/final evaluation, Level-2 transfer, or `N=300` certification has run.
- The current intervals in `plant_reduced_b4.py` are the preregistered design priors. They are not frozen training/final envelopes. A separate hash-bound range amendment must be published before qualification.
- Class D is a synthetic extension unless the registered full-ODE step response demonstrates an oscillatory mode. No such demonstration is claimed here.
- B3 overfit attempt 1 and attempt 2 remain historical FAILs; no prior B3 result is reinterpreted as B4 evidence.