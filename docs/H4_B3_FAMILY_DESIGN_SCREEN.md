# B3 reduced-family design screen

**Date:** 2026-12-08

**Status:** range screens are design-only, author DRAFT; supervisor confirmation is pending. The separate one-use baseline-family qualification passed; this screen is not a learner result or real-equipment claim.

## Decision and scope

The previous exploratory baseline block with root seed `64,900,000` is retained as **design data only**, per the B3 range-revision instruction. Its earlier ratio lower bound `1.4136` is not pooled with other blocks and is not treated as the new qualification result. The initial `64,700,000` and registered `64,800,000` results remain separate historical records.

A small-signal, unsaturated discrete-time pole screen was used before any new rollout simulation. The design-only reserve indicator is `rho >= 0.99`; at a 100-tick horizon this corresponds to retaining about `0.366` of an initial modal amplitude. This indicator is **not** an official controller acceptance threshold and is not a nonlinear stability certificate. A profile counts as a *new reserve crossing* if at least one channel that was below `0.99` at that profile's unexpanded identified source product/regime reaches or exceeds `0.99` after range expansion. Pre-existing baseline violations are counted separately.

## Range iterations

Both analytic iterations used 2,000 source-relative profiles generated from the full-ODE identification table, root seed `64,900,000`, the same fixed-base incremental PI (`Вал Ø32, сталь 45`, operating tick 70), and the same reserve definition. No process rollouts were run for these screens.

| Design iteration | `K` factor | `T1/T2` factor | `theta` factor | New profile crossings from joint `K+theta` variation | 95% Wilson interval | Decision |
|---|---:|---:|---:|---:|---:|---|
| 1 | 3.0 | 1.5 | 3.0 | `46.4%` | `[44.2%, 48.6%]` | Joint `K+theta` alone is within the 30–50% target, but adding the expanded `T1/T2` range raises the full-family crossing fraction to `79.95%`; do not use that broader envelope. |
| 2 | 3.0 | 1.0 | 3.0 | `46.4%` | `[44.2%, 48.6%]` | Candidate envelope selected for baseline qualification: preserve each source fit's `T1/T2`, expand only `K` and `theta`. |

For iteration 2, the `K`-only crossing fraction was `40.4%` (95% Wilson `[38.3%, 42.6%]`) and `theta`-only was `35.2%` (`[33.1%, 37.3%]`). The joint profile-level fraction is `46.4%`; it is not the average of channel-wise percentages. The `K+theta` absolute whole-profile indicator was outside reserve in `96.6%` of sampled profiles, while `92.95%` had at least one unsaturated pole radius `>=1`. This differs from the *new-crossing* result because the source-reference loop already had violations.

Every source profile had at least one channel with a pre-existing radius `>=0.99`. At the fixed base profile, channel `x3` has `rho=7.0108`; other nominal channel radii are recorded in the machine-readable screen. The linear calculation omits the actuator magnitude/slew nonlinearities and sensor noise, so it only diagnoses the active local linear model. It must not be interpreted as proof that the bounded nonlinear rollout diverges or as a reason to alter the registered IAE qualification rule.

## Candidate family definition

The candidate sampler is `source_relative`: for every identified source product/regime, it independently draws each positive parameter log-uniformly around that source fit. The selected factors are `K: 1/3..3`, `T1/T2: 1..1` (no additional expansion), and `theta: 1/3..3`, with the model's `theta <= 12` bound. Where an identified delay is exactly zero at the fit grid boundary, its interval is `[0, 0.75]` ticks: the `0.25`-tick floor is a **synthetic resolution-based stress**, not an identified physical delay. For positive source delay, the interval is `[theta_source/3, min(12, 3*theta_source)]`.

The `theta` fit is only an effective command-to-output response-delay proxy, not a separately identified sensor delay. The full ODE has no sensor-delay state; `x8` delay is pinned at the `12`-tick search boundary and has poor held-out fit, while some `T2` fits for `x1/x4` are censored at the `120`-tick search limit. The envelope is therefore a synthetic robust-test family derived from the twin, not a calibrated factory distribution. The full ODE remains Level 2 descriptive transfer only.

### Synthetic zero-delay floor sensitivity (design-only)

The zero-boundary `theta` floor is an explicit synthetic assumption. To show its effect, a separate paired design block (`64,900,001`, 60 baseline profiles with four noise replicates and 2,000 analytic reserve-screen profiles per floor) was evaluated at floors `0`, `0.25`, and `0.5` ticks. The displayed IAE ratio is descriptive and is **not** a fresh qualification; the qualification block `65,000,000` remains the sole registered family qualification. `rho=0.99` remains a design diagnostic only.

| Synthetic zero-delay floor (ticks) | Ratio of mean `IAE_fixed_PI / IAE_expert` (design-only) | New `K+theta` reserve-crossing profiles | Wilson 95% interval |
|---:|---:|---:|---:|
| `0` | `2.014` | `42.80%` | `[40.65%, 44.98%]` |
| `0.25` | `2.229` | `48.05%` | `[45.87%, 50.24%]` |
| `0.5` | `2.536` | `69.35%` | `[67.29%, 71.33%]` |

The previously reported `46.4%` at floor `0.25` came from the earlier design seed `64,900,000`; it is preserved as historical design evidence and is not pooled with this sensitivity block. The sensitivity shows that the 30–50% reserve-crossing target depends on the chosen synthetic floor: it is within range at `0` and near the upper edge at `0.25`, but is exceeded at `0.5`. This is a limitation of the synthetic family definition, not grounds to revise the one-use qualification after seeing learner results. Machine-readable values and provenance are in [`../diagnostics/h4_b3_delay_floor_sensitivity_design_20261208.json`](../diagnostics/h4_b3_delay_floor_sensitivity_design_20261208.json).

The union of per-source bounds in the 2,000-profile design sample is shown below for traceability. Qualification uses the per-source formulas above, not these pooled unions.

| Channel | `K` union | `T1` union (ticks) | `T2` union (ticks) | `theta` union (ticks) |
|---|---:|---:|---:|---:|
| x1 | `[8.850, 79.654]` | `[3.507, 7.891]` | `[80.000, 180.000]` | `[0, 0.75]` |
| x2 | `[1.126, 13.787]` | `[1.226, 4.501]` | `[1.227, 6.065]` | `[0, 3.75]` |
| x3 | `[0.430, 6.055]` | `[0.167, 0.898]` | `[0.281, 4.174]` | `[0, 0.75]` |
| x4 | `[6.085, 54.762]` | `[3.507, 7.891]` | `[80.000, 180.000]` | `[0, 0.75]` |
| x5 | `[0.382, 9.942]` | `[0.418, 4.443]` | `[0.419, 6.053]` | `[0, 4.50]` |
| x6 | `[0.447, 6.762]` | `[0.167, 1.432]` | `[0.277, 4.163]` | `[0, 0.75]` |
| x7 | `[1.724, 15.667]` | `[0.998, 8.914]` | `[3.267, 20.804]` | `[0, 0.75]` |
| x8 | `[0.00172, 1.762]` | `[1.540, 180.000]` | `[1.541, 180.000]` | `[4, 12]` |

## Qualification rule and data separation

Before the one-use qualification, the candidate family, evaluator, and seed blocks were hash-bound by the author-DRAFT amendment and published under tag `prereg-B3`. The rule is unchanged: 20 profiles per scenario for `S1/S2/S3`, four paired sensor-noise replicates per profile, ratio of the means `IAE_fixed_PI / IAE_expert`, profile-cluster bootstrap, one-sided 95% lower confidence bound `>=1.5`, and zero expert-divergent profiles. Earlier baseline blocks were not pooled.

| Use | Root seed block | Status |
|---|---:|---|
| Design | `64,900,000` | Used for design only; not qualification. |
| One-use family qualification | `65,000,000` | Consumed once; baseline family PASS. |
| Train | `65,100,000–65,199,999` | Reserved; not run. |
| Validation | `65,200,000–65,299,999` | Reserved; not run. |
| Final | `65,300,000–65,399,999` | Sealed and not accessed. |

Exact seed roots were checked against existing `.py` and `.json` files before recording this manifest. Qualification root `65,000,000` is consumed and must not be rerun. At the time this qualification report was frozen, the PASS only permitted a separate decision about learner sanity. The later author-DRAFT [`PREREGISTRATION_B3_AMENDMENT_3_SANITY.md`](PREREGISTRATION_B3_AMENDMENT_3_SANITY.md) authorized only the ordered level-0 sanity sequence; its overfit gate is now a defined **FAIL**, so family/DAgger, Level 1/2, main training, control/final, `N=300`, full-ODE transfer, and production-weight updates remain blocked/not run. See [`H4_SANITY_RESULTS.md`](H4_SANITY_RESULTS.md) for the frozen thresholds, hashes, seeds, and outcome.

## Baseline qualification outcome

The one-use source-relative baseline qualification **PASSED**: mean `IAE_fixed_PI=135.7394`, mean `IAE_expert=56.4708`, ratio of means `2.4037`, one-sided profile-clustered lower 95% bound `1.8889`, and zero divergence for both controllers. This qualifies the synthetic baseline family only; at qualification time no learner was loaded and no network gate was evaluated. The subsequent Amendment-3 overfit is a separate learner result and is a defined **FAIL**; it does not change this baseline qualification. Full qualification details are in [`H4_B3_FAMILY_QUALIFICATION_RESULT.md`](H4_B3_FAMILY_QUALIFICATION_RESULT.md) and [`../diagnostics/h4_b3_reduced_family_qualification_B3_20261207_run1.json`](../diagnostics/h4_b3_reduced_family_qualification_B3_20261207_run1.json); learner outcomes are in [`H4_SANITY_RESULTS.md`](H4_SANITY_RESULTS.md).

## Provenance

- Identification input: `diagnostics/h4_b3_reduced_model_identification_20261207_run4.json`, SHA-256 `708cfdfa8ad9a838a9973db200c972dbdaecfa7cd9a81eba954d9d069ef8c00b`.
- Machine-readable design iterations: `diagnostics/h4_b3_fixed_pi_analytic_screen_source_relative_design_20261207.json` and the final design-only `diagnostics/h4_b3_fixed_pi_analytic_screen_source_relative_task_recheck_20261207.json`.
- Analytic-screen source SHA-256: `6118b3ffb4fa16955798de98899d9361cc14d3ed8691427f1a16502b8093fb6c` for the analyzer version used by iteration 2.
- Final design-screen JSON SHA-256: `ba1823c4a621f8d77c60dda9f77243da59cbef172d2a0aab15dfb759de6f7a5d`.
- Fresh qualification JSON SHA-256: `B3BB3226DE73BFBC4875153037760222A47DD37449FF0CD06A039BFA799EA76C`.
- Focused validation of the sampler, rollout integration, PI matrix parity, registered qualification rule, and existing B3/H4 interfaces: `62 passed`.
- Supervisor confirmation is pending; CUDA hardware and real equipment have not been tested.
