# Preregistration B4 — history-adaptive CNN for heterogeneous reduced plants

**Version:** B4.0
**Status:** DRAFT; recorded by the author before B4 experiments; supervisor confirmation is pending. This is not a claim of approval or real-equipment readiness.
**Date:** 2026-12-09
**Source baseline:** `9f30d844e06b81d9fe364bb32735fa76282398fe` (`B3: record overfit attempt 2 failure`).
**Study identity:** B4 is a new hypothesis with a changed plant family, controller architecture, and training procedure. B3 attempt-1 and attempt-2 FAIL outcomes remain historical and are not overwritten or pooled with B4.

This document and all amendments are to be committed, pushed, tagged, and SHA-256 recorded before the corresponding scientific run. A tag is immutable; each later protocol amendment or run uses a new unique `prereg-B4-*` tag. Checkpoints, private data, archives, and local settings are not committed.

## 1. Question and bounded claim

The study tests whether one frozen-weight controller can regulate a declared family of heterogeneous synthetic process models without per-profile weight changes. At deployment the policy receives measurement/action/setpoint history only; its internal context may adapt from that history, but no profile identifier, true plant parameter, simulator state, privileged encoder, PID/MPC command, or retraining is available. The desired claim, if every gate passes, is limited to the preregistered synthetic family and its simulator. The full `plant_equations.py` plant remains Level 2 transfer-only and is not replaced by this reduced family.

The study does **not** claim that a CNN is universally better than PID, that every real product requires a distinct controller, or that results establish factory readiness. The intended comparison is one no-retuning policy against a family of class-specific experts on objects where baseline-only screening shows that retuning is materially necessary.

### Hypotheses

- **B4-H1 — family regulation:** one history-only policy, with weights frozen at inference, passes the registered profile-level criteria across the qualified Level-0 family and then the Level-1 coupled family.
- **B4-H2 — useful transfer across controller classes:** on baseline-qualified challenge profiles the frozen policy meets the profile-level criterion in Section 9, with outcomes and IAE-gap closure reported by held-out mechanism and class.
- **B4-H3 — adaptation is observable:** the history-only context identifies the operating class and predicts selected normalized plant parameters on held-out trajectories; report per-class accuracy and per-channel `R²`/error, including failures.

No positive result is presumed. `PASS`, `FAIL`, `UNDEFINED`, and `NOT RUN` are distinct outcomes. A defined scientific FAIL stops progression at that gate. An undefined baseline qualification may trigger only a baseline-only redesign/requalification as specified below.

## 2. Reduced plant family and levels

Each object profile has eight channels, with two channels assigned to each class. Channel-class assignment is balanced and permuted deterministically from the profile seed. All class parameters and profile fingerprints are saved. The sample interval is `Ts=1` tick. The controller request is converted to applied input by the environment with unchanged limits `|u|<=1` and `|du|<=0.25`; plant equations do not silently apply a second actuator limiter. Measurement noise is nonzero and fixed by the registered split generator.

The starting model forms and parameter intervals below are **design priors**, not fitted facts. They are refined using design-only step responses of the existing full ODE; the exact fit-derived intervals and deterministic expansion are to be frozen in a hash-bound B4 amendment before one-use baseline qualification. The CNN is not used in identification, range choice, qualification, or control-profile selection.

| Class | Intended response | Starting parameter interval |
|---|---|---|
| A | Lag-dominant aperiodic, `G(s)=K/(Ts+1)` | `K=0.5..3`, `T=8..40`, `theta=0.5..2` ticks |
| B | Delay-dominant aperiodic, `G(s)=K/(Ts+1)` with measurement/transport delay | `K=0.5..2`, `T=1..4`, `theta=2..6` ticks |
| C | Two aperiodic lags, `G(s)=K/((T1s+1)(T2s+1))` | `K=0.5..2`, `T1=2..12`, `T2/T1=1..5`, `theta=1..3` ticks |
| D | Damped oscillatory, `G(s)=K*wn^2/(s^2+2*zeta*wn*s+wn^2)` | `K=0.5..2`, `wn=0.2..0.8 rad/tick`, `zeta=0.15..0.6`, `theta=0.5..2` ticks |

Fractional delays are represented by a fixed, documented interpolation rule. Every state-space realization must be stable for the entire declared envelope; no unstable or marginal pole is introduced to make a controller fail. Class A is associated with thermal outputs `x7/x8`, B with dimensional outputs `x1/x4`, C with roughness `x2/x5`, and D with vibration `x3/x6` for the step-response identification report. If the full ODE does not exhibit an oscillatory response for `x3/x6`, class D is explicitly reported as a synthetic extension, not described as identified from the ODE.

- **Level 0:** independent channels; no cross-channel coupling.
- **Level 1:** the same marginal channel family plus signed cross-channel coupling, with each absolute off-diagonal row sum bounded by `0.30`; matrices are generated from a frozen algorithm and fingerprinted.
- **Level 2:** the existing complete `plant_equations.py` / `plant_batch.py` digital twin, used only for descriptive transfer after candidate freeze. It is not a qualification or certification gate and its outcomes cannot be used to change the frozen candidate.

An object profile is a statistical cluster; multiple scenarios, ticks, and noise seeds within one profile are paired repeats, not independent objects.

## 3. Identification, ranges, and profile splits

Identification uses bounded step-reference experiments on Level 2 for every product in `plant_equations.PRODUCTS` at operating ticks `40,70,85,100`, with a command-step amplitude of `0.05` normalized actuator units, a 60-tick response window, and separate input, disturbance, and sensor-noise streams. Fit `K,T` for A/B, `K,T1,T2` for C, and `K,wn,zeta` for D; estimate delay and report residuals, fit uncertainty, conditioning, and failures per channel. Coupling estimates are projected using the declared Level-1 row-sum constraint. Identification is a synthetic model-to-model exercise, not physical calibration.

The range-freezing amendment must state exact source ranges, the application of the requested `K x3` and `theta x3` expansion, the lower delay floor and its provenance, the `zeta` extrapolation interval, clipping rules, profile generator, and all hashes. It must be published before qualification. The expansion must not silently exceed the model's validated delay/state bounds; code must be extended and tested first if required. The three mechanisms held out from training are gain extrapolation (`K x3` relative to the frozen source scale), delay extrapolation (`theta x3` relative to source scale), and lower damping (`zeta` below the training interval). Validation uses interpolation and a predeclared mild extrapolation of seen mechanisms. Final profiles use new parameter vectors and held-out mechanisms, not previously inspected B3/H4 stress profiles.

Profile counts and seed blocks are fixed as follows; parameter, disturbance, and sensor RNGs are separate deterministic substreams. These blocks are new and disjoint from recorded B1/B2/B3 blocks.

| Split / use | Profile count or budget | Master seed block | Access rule |
|---|---:|---:|---|
| Design / Level-2 identification / baseline tuning | Up to 3 family-design iterations; at most 1,000 CMA-ES objective evaluations per declared tuning task | `80,000,000–80,999,999` | Development only; no learner outcomes |
| Baseline qualification attempt 1 | 60 independent mixed-class profiles; cross-class matrix uses at least 40 independent channel-profile clusters per off-diagonal cell | `81,000,000–81,499,999` | One use after envelope freeze |
| Baseline qualification attempt 2 | Same fixed design, fresh profiles only | `81,500,000–81,999,999` | Only after `UNDEFINED`, with a new hash-bound amendment; never after a defined FAIL |
| Train | 24 independent 8-channel profiles; balanced two channels/class/profile; registered scenarios and paired repeats | `82,000,000–82,999,999` | Training only |
| Validation | 40 new profiles, including interpolation and registered mild extrapolation | `83,000,000–83,499,999` | Selection/ADR only; no final mechanisms |
| Sanity | One-profile overfit and 8-profile family/DAgger subset with new noise streams; attempt seeds `83,500,001/002` (overfit), `83,600,001/002` (family), `83,700,001/002` (DAgger) | `83,500,000–83,999,999` | Strict ordered sanity gates only; second seed only after a technical interruption, never after defined FAIL |
| Control | At least 32 new profiles, selected only using PID baselines; at least 8 profiles represented in each class stratum | `84,000,000–84,499,999` | Sealed until candidate freeze |
| Final | `N=300` independent eligible profiles, balanced over held-out mechanism strata; maximum 3,000 baseline-screened draws | `85,000,000–85,999,999` | One use after candidate freeze only |
| Level-2 transfer | Separate transfer-only objects and noise | `86,000,000–86,499,999` | After candidate freeze only; descriptive, no gate |
| SPC S4 calibration | 1,000 complete episodes | `87,000,000–87,009,999` | Calibrate `mu/sigma/L` only |
| SPC S1–S3 design | 96 episodes per scenario | `87,020,000–87,049,999` | Select `lambda` only |
| SPC independent evaluation | 1,000 S4 episodes and 100 episodes per disturbed scenario | `87,100,000–87,199,999` | No calibration/design parameter selection |

Within the training master block, Phase-1 run seeds are `82,000,001/002`, Phase-2 run seeds `82,100,001/002`, and optional Phase-3 seed `82,200,001`. Development iteration `i` uses the non-overlapping 100,000-seed slice beginning at `80,000,000 + (i−1)*100,000`; the one-use qualification blocks above remain reserved and cannot be consumed by design work.

Every generated profile records the seed, split, profile fingerprint, class assignment, parameter vector, scenario, environment/software versions, and code/config/protocol hashes. If a budget cannot produce the planned count, report the shortfall; do not extend a seed block silently.

## 4. Baseline controllers, experts, and qualification

Each class has a model-informed incremental expert. A/B use SIMC/IMC PI rules, C uses the preregistered SIMC PID rule, and D uses a damped PID design for the second-order response. The sampling interval is one tick. The expert request is expressed in incremental form (`du`); amplitude and slew limits are applied only once by the environment. If the declared analytic tuning rule is undefined for a fitted profile, that profile is a baseline-design failure and is not replaced after observing a learner result.

Comparators are: (1) one nominal fixed PID, (2) one robust family PID selected by CMA-ES on design profiles and then frozen, (3) the preregistered RLS-PID with bounded online gain scaling, and (4) profile-retuned class expert as a model-informed upper performance reference. RLS forgetting/deadband/gain bounds and CMA-ES objective/budget are fixed on design only. No baseline is selected using CNN outcomes.

The class cross-tuning matrix applies the `>=1.5` lower confidence-bound requirement to **off-diagonal** cells only: controller tuned for class `i` is evaluated on class `j`, `i != j`, and the one-sided 95% profile-cluster-bootstrap lower bound of the ratio of mean `IAE(class-i controller on class-j) / IAE(class-j expert)` must be at least `1.5`. Diagonal cells are matched-expert parity/quality checks and are not required to have ratio `>=1.5` (which would contradict matching by definition). This explicit interpretation is part of the DRAFT protocol.

The family is eligible for learner gates only if the baseline-only qualification passes: (a) the lower one-sided 95% profile-cluster-bootstrap bound of the ratio of mean `IAE_fixed_PID / IAE_retuned_expert` is at least `1.5`; (b) no expert divergence/non-finite output occurs; and (c) all 12 off-diagonal cross-tuning cells pass the class-specific requirement above. Bootstrap resamples profiles first and paired noise/scenario repeats within selected profiles; report point estimates, interval bounds, and raw profile counts. If the interval overlaps the boundary or the result is otherwise undefined, only baseline-only redesign/requalification may occur, with a new amendment and fresh block, at most twice. A defined FAIL closes B4 learner training on that family.

## 5. Policy architecture and information boundary

The deployment input is a fixed `32`-tick history of measured normalized output `N`, applied input `u`, error `e`, and setpoint. No privileged variables are in the student input. One shared temporal 1D-CNN combines channels and produces a context `z` of dimension 16. A linear window path maps history to action increments and is initialized by ridge regression on development expert trajectories. `z` modulates the linear path using FiLM/hypernetwork conditioning. A small nonlinear residual correction has a zero-initialized final layer. Auxiliary heads predict class and normalized/log parameter labels `K,T,T1,T2,theta,wn,zeta`; these predictions are diagnostics/training losses, not ground truth supplied at inference.

The privileged teacher has access to a privileged parameter encoder and produces teacher latent/action targets. The student distills the teacher latent and actions using only history. The deployed action is `du`; the environment applies `u_t = actuator(u_{t-1}+du_t)` with the common registered magnitude/slew limits. No PID, MPC, or expert command is added to the CNN at inference. The same frozen CNN weights serve every profile; adaptation is solely the recurrent/history-derived context computed by the model.

## 6. Training stages and run budget

The architecture is fixed; no architecture search is included in B4. Every stage has at most two runs. A second run is permitted only for an objectively technical/infrastructure failure before a defined scientific result, on its preregistered fresh run seed. A defined gate FAIL stops the ladder immediately; it does not authorize another seed, hyperparameter search, or a new training mode. Any substantive protocol change requires a new amendment/tag before a new run.

1. **Privileged teacher (Phase 1):** class-balanced expert imitation over the 24 train profiles, normalized action loss and parameter-conditioned context; maximum 200 epochs/run. ADR starts at a predeclared narrow interval and expands only when the frozen validation quality rule is met; exact ranges and rule are fixed with the range amendment.
2. **History-only student (Phase 2):** latent distillation plus normalized `du` imitation and auxiliary class/parameter losses. DAgger uses exactly 5 rounds on student-generated trajectories; expert action relabeling uses current `e_t,e_{t-1}` and the registered class law. Maximum 200 supervised epochs/run, with checkpoint and validation summary atomically saved after each epoch/round.
3. **Optional PPO (Phase 3):** at most one run, only if Phase 2 has a validation-qualified policy and PPO is specified to improve a preregistered validation metric. Freeze the adaptation encoder and retain the registered BC/KL regularizer. PPO cannot rescue a failed overfit/family/DAgger gate or use final/control data.

At most two independently seeded learner runs are allowed per mandatory training stage; a technically interrupted run counts as used. Every run stores atomic checkpoints, resume state, metrics, elapsed time, memory/device telemetry, RNG states, git commit, protocol/config hashes, and checkpoint SHA-256. Temporary/checkpoint weights remain outside Git. No training starts before the range amendment and family qualification have been published and passed.

## 7. Excitation, disturbances, and metrics

The input reference includes a bounded, deterministic step sequence at predeclared ticks `20`, `55`, and `90` (amplitudes `+0.15`, `−0.15`, `+0.10` in normalized units) so class/parameter identifiability can be evaluated; it is applied identically to all controller baselines. The registered reduced-model scenarios preserve `plant_reduced.scenario_profile`: S1 is a ramp on `x1`, S2 a bounded impulse on `x6`, S3 a step on `x8`, S4 is quiet, and S5 is a step on `x7`; their exact onset, amplitude, duration, and scaling are captured in the code/config hash before train generation. Small nonzero measurement noise is included; no noise floor is removed to improve a controller result.

Report per profile/class/level: IAE, final/tail static error, `Ts`, overshoot, false-action rate, divergence/non-finite output, actuator saturation/slew activity, class accuracy, parameter-head `R²`/RMSE, raw measured `K`, noiseless true `K`, EWMA signal/recovery, profile fingerprint, and provenance. IAE closure is calculated as a **ratio of means**, not a mean of per-profile ratios:

`closure = (mean(IAE_fixed) - mean(IAE_policy)) / (mean(IAE_fixed) - mean(IAE_expert))`.

If the denominator is non-positive or not estimable under the frozen baseline screen, closure is `UNDEFINED`; do not clip or regularize the ratio. Report all numerator/denominator values and profile-cluster bootstrap intervals.

### Report-only SPC and unchanged official gates

The physical `K` band `G±DELTA`, official raw measured-`K` gate, and existing absolute acceptance thresholds are unchanged. Preserve raw measured `K` and noiseless true `K` separately. The existing two-sided, variance-standardized EWMA stays report-only until supervisor approval: `lambda` candidates `{0.05,0.10,0.20,0.30}` selected on design only, time-varying `mu_K(t), sigma_K(t)` estimated from S4 calibration only (`sigma_floor=1e-6`), empirical limit calibrated on whole S4 episodes to one-sided 95% Wilson UCB `<=3%`, and independent S4 evaluation objective Wilson UCB `<=5%`. Report controller-vs-none paired false-alarm differences as a secondary no-harm check.

Recovery is a report-only B4 outcome: following a post-onset EWMA signal, return within `±L` for 9 consecutive ticks and remain inside through the episode; report recovery fraction and time. A profile is not credited with recovery if the true `K` remains outside its registered operating band without a post-onset signal. EWMA does not replace or relabel the official raw-`K` result. S1–S5 also retain independent `FA`, static, `Ts`, and overshoot gates so filtering cannot hide poor control.

## 8. Sanity ladder and fail-closed rules

Sanity order is fixed: exact policy/expert parity, one-profile privileged overfit, 8-profile family, then DAgger adaptation. The thresholds are not changed: overfit closure `>=0.90`; family closure `>=0.70` with no divergence; DAgger retention `>=0.90` relative to the privileged policy. Each closure uses the formula above, paired scenarios/seeds, and profile-level reporting. DAgger retention is `(mean(IAE_fixed)-mean(IAE_adapted))/(mean(IAE_fixed)-mean(IAE_privileged))` and is undefined when its denominator is non-positive.

- Exact parity is checked first with deterministic noise-free fixed trajectories, including environment saturation/slew; maximum command and applied-action discrepancy and IAE discrepancy must each be `<=1e-6`.
- Any defined FAIL stops immediately. `UNDEFINED` closure does not count as PASS or FAIL; it permits only baseline-only family redesign/requalification under Section 4, never learner-based profile selection.
- Level 1 is allowed only after every required Level-0 sanity gate is defined and PASS. Level-2 transfer, control/final, and N=300 are prohibited until a single candidate is frozen after validation.
- Log privileged teacher and history-only student metrics separately. An auxiliary parameter-prediction score is not a substitute for closed-loop quality.

## 9. Candidate validation and one-use certification

Validation may select among the preregistered run seeds and control ADR progression only. It must not inspect final/control profiles or their fingerprints. Freeze one candidate only after all applicable sanity gates pass; record checkpoint SHA-256, architecture/config, source/protocol commit hashes, run seed, ADR envelope, and exact evaluator command before opening any holdout.

After freeze, open the independent control set once to assess no-harm and the final set once. Final has `N=300` independent eligible object profiles; repeated scenarios/seeds do not increase `N`. A profile-level binary outcome is PASS only if across the registered S1–S5/quiet suite it has: no divergence/non-finite value; `IAE_policy <= 1.5 * IAE_retuned_expert`; B4 false-action rate `<=0.02` on quiet-channel/tick exposure using the unchanged actuator idle threshold; and any signaled disturbance recovers into frozen SPC limits within 20 ticks of the first signal, remains there for 9 consecutive ticks and then through episode end. If no EWMA signal occurs, the profile passes the SPC component only if measured and true `K` remain in the registered operating band; otherwise it fails. Report the unchanged official raw-`K` gate separately. This composite criterion is an author-DRAFT proposal and does not amend the project's earlier official acceptance rules.

For `k` failed profiles out of `N`, compute the exact one-sided 95% Clopper–Pearson upper confidence bound; for `k=0`, `epsilon_U=1−0.05^(1/N)` (about `0.00994` at `N=300`). Publish `N`, `k`, bound, failures, eligible-screen yield, and profile-level data. A nonzero `k` is not a certificate of zero failures. If fewer than 300 eligible profiles are generated within the preregistered draw budget, report the shortfall and do not claim certification. The conclusion is only about the declared synthetic distribution.

## 10. Stop rules, publication, and exclusions

- Do not overwrite or modify `controller_rl.pt` or prior checkpoints. B4 weights use a separate ignored/local path and are never committed.
- Do not open or evaluate control/final, run N=300, or run Level-2 transfer before candidate freeze. Do not start a later level after an earlier defined failure or undefined gate.
- Before **each** identification/qualification/training/sanity/transfer/final scientific run, publish the exact code/protocol commit and a unique immutable `prereg-B4-*` tag, record protocol SHA-256 and device/software versions, and confirm the run's seed block is unused. Technical tests are reported separately from scientific experiments.
- Publish negative and undefined results without changing gates. Supervisor approval remains pending until explicitly recorded by the supervisor.
- No real equipment, real production data, CUDA GPU, or industrial readiness is claimed without direct verification. Level-2 full ODE remains transfer-only for this B4 claim.

## 11. Literature interpretation

Privileged-teacher/history-student adaptation, DAgger relabeling on learner trajectories, and domain randomization are architectural inspirations from robotics. They motivate the experiment but do not validate this plant family, controller, statistical gates, or any industrial claim. Bibliographic details must be checked against original sources before inclusion as authoritative evidence in the thesis.