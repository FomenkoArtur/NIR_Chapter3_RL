# B3 preregistration — reduced process model and adaptive PI policy

**Version:** B3.0 DRAFT
**Date:** 2026-12-07
**Status:** Authored before B3 training; supervisor confirmation is pending. This is not supervisor approval, evidence of real-equipment readiness, or authorization for production testing.
**Active family amendment:** [`PREREGISTRATION_B3_AMENDMENT_2.md`](PREREGISTRATION_B3_AMENDMENT_2.md) supersedes the earlier candidate-range selection and requires publishing `prereg-B3` before the fresh baseline qualification, not merely before learning.
**Study boundary:** B3 is a new, separately reported study. It is not a continuation or reclassification of the negative H4/B2 results. The transition to a reduced model is motivated by the negative results and interface limitation found on the full-ODE/H4 path; those results remain in their original reports.
**Frozen implementation base:** commit `f2fbc23645684c30e8d1c724bf593e8e4f75dfee`; source-file SHA-256 values and the full frozen family are recorded in [`PREREGISTRATION_B3_AMENDMENT_2.md`](PREREGISTRATION_B3_AMENDMENT_2.md). The `prereg-B3` tag must point to the separate frozen pre-qualification amendment commit, be pushed before consuming the one-use qualification seed, and be recorded with the outcome.
**Sealed data:** no control/final evaluation, `N=300` certification, or main training budget is authorized in the present task.

## 1. Research claim and model hierarchy

B3 asks whether a history-based policy can regulate a declared family of reduced process models after significant changes in process dynamics, using measurements and applied commands rather than privileged plant parameters. The intended result is limited to the declared synthetic model family. It does not establish robustness on real manufacturing equipment.

The full `plant_equations.py` digital twin remains the detailed Level-2 model required by the original technical specification. B3 uses it to identify reduced-model parameters and, only after the reduced-model sanity ladder passes, as a descriptive Level-2 transfer check. The robustness evidence sought in B3 is on the reduced model; any such limitation must be explicit in `REQUIREMENTS_TRACEABILITY.md` and discussed with the supervisor.

The reduced model preserves four process areas and eight measured outputs. Each channel has two stable, aperiodic first-order lags and an effective output-response delay. The full ODE has no independent sensor-delay state, so `theta` fitted from its command/output step response is only a delay proxy and must not be described as a separately measured sensor delay; boundary fits are weakly identified. Oscillatory vibration states, irreversible size/wear integrators, and nonlinear furnace/quench laws are intentionally not represented in B3. Weak cross-channel effects are retained and are constrained by the registered bound. A time-varying reference/program, bounded S1–S5 disturbances, nonzero low-level sensor noise, and actuator magnitude and slew limits remain part of the test environment.

## 2. Expert and action interface

The B3 baseline expert is a stateless incremental PI law:

`du_t = kp * (e_t - e_(t-1)) + ki * Ts * e_t`

The expert emits the raw request `u_request = u_prev + du_t`; it has no separately accumulated integral state, deadband, command clip, or controller-side anti-windup branch. The environment/actuator interface applies `clip(u_request, -u_max, u_max)` and then the slew-rate limit identically to expert and policy requests. The time step `Ts`, error scaling/sign, command units, and limiter order must be explicit in the implementation and covered by deterministic parity tests, including saturation and slew limiting.

Replacing the prior SIMC expert changes the reference controller. Therefore B2 and earlier qualification outcomes remain historical; the B3 expert and family must be requalified from fresh development profile/seed blocks before any B3 learning run.

## 3. Identification procedure and model-family freeze

`tools/identify_reduced_model.py` estimates `K`, `T1`, `T2`, and effective response delay `theta` for every measured output, product, and registered process operating regime from step responses of the full ODE. Step experiments, fit windows, fit loss, delay search resolution, parameter bounds, residual diagnostics, and seed blocks must be fixed in the tool/config before inspecting fitted values. The analysis will also estimate the normalized cross-channel response matrix; off-diagonal coupling is retained only when it is supported by the step-response fit and remains within the registered absolute bound `|coupling| <= 0.30` with diagonal dominance.

The base family ranges are derived from identified product/regime parameter values from the full twin. The initial baseline-only family qualification failed its one-sided lower-bound rule (`1.4922 < 1.5`); the registered 2× revision is preserved historically in [`PREREGISTRATION_B3_AMENDMENT_1.md`](PREREGISTRATION_B3_AMENDMENT_1.md). Amendment 2 changes the candidate family to source-relative `K×3`, `theta×3`, and unchanged identified `T1/T2`; a zero-boundary delay fit uses a declared synthetic `0.25`-tick resolution floor. The exploratory `64,900,000` block is design-only and is never pooled into the one-use qualification. Exact source-relative bounds and reserve-screen limitations are recorded in [`H4_B3_FAMILY_DESIGN_SCREEN.md`](H4_B3_FAMILY_DESIGN_SCREEN.md). Do not select or narrow ranges using learner outcomes.

The reduced environment must expose a batched interface compatible with the H4 rollout/evaluation path: time-varying reference, measured normalized outputs and applied commands, bounded S1–S5 perturbations, reproducible noise, product/regime parameters for privileged training labels only, and explicit train/development/validation/final split identifiers. The actor at evaluation must not receive hidden parameters or product identity.

## 4. Baseline-only family qualification

Before any network fitting, compare the fixed base PI and the newly defined profile-tuned incremental-PI expert on paired development profiles and independent disturbance/noise seeds. A family is qualified only if:

1. the one-sided 95% profile-clustered lower confidence bound for the ratio of mean `IAE_fixed_PI / IAE_expert` is at least `1.5`; and
2. the expert has zero divergent episodes in the qualification sample.

Use profile clusters as the independent units; average paired noise seeds within each profile, then bootstrap profiles stratified by scenario. The absolute gap interval is descriptive only; it is not an additional qualification condition. If the family is not qualified, the network closure gates are `UNDEFINED`; stop and revise the family using baseline-only evidence, then freeze a new amendment and fresh split before any learning. Do not change the `1.5` threshold after network results.

## 5. Sanity sequence and stop rules

Only after expert parity, model identification, parameter-range freeze, and baseline family qualification may the level-0 learning sanity begin. Preserve the previously registered sanity thresholds unless a dated B3 amendment states otherwise before training: single-profile overfit closure `>=0.90`, family closure `>=0.70` on 5–10 profiles without divergence, and DAgger/adaptation retention `>=0.90` relative to the privileged policy. Each closure statistic must report its numerator and denominator; if its reference gap is non-positive or not estimable, label it `UNDEFINED`, not PASS or FAIL.

The sequence is strictly fail-closed: a failed or undefined gate stops progression. The current task does not authorize the main H4 training budget, control/final access, `N=300` certification, or any production-checkpoint update. A Level-2 full-ODE transfer check is descriptive only and is allowed only after the reduced-model sanity sequence passes; it is not a replacement for a sealed confirmatory test.

## 6. Required outputs and honest reporting

Preserve all historical full-ODE/H4/B2 reports and checkpoints. B3 reports must distinguish software checks from controller outcomes, and mark every scientific result `PASS`, `FAIL`, `UNDEFINED`, or `NOT RUN`. Record source/config/seed hashes, fitted parameter tables, fit residuals, coupling estimates, baseline qualification, saturation/slew frequencies, and the exact noise/profile split. Never describe synthetic model performance as real-equipment validation.

Before fresh family qualification: freeze this protocol, reduced-model source, expert registry, candidate family, evaluator, and split manifest in a hash-bound commit and tag it `prereg-B3`. Qualification uses root seed `65,000,000`; design root `64,900,000` is not reused as qualification. Publish the tag before consuming the qualification seed. Only after a qualification PASS may a separate decision authorize level-0 overfit/family/DAgger sanity; the present task does not authorize that learning. Supervisor approval remains pending unless separately documented by the supervisor.
