# H3 nonlinear gain-scheduler feasibility — validation only

Training: `false`; CNN weights loaded: `false`; control/final opened: `false`; production weights modified: `false`.
Validation profiles: `16`; paired seeds per profile/scenario: `40`; scenarios: `S1, S2, S3, S4`.

The ideal planner receives exact profile identity and the matched PID gains. It is an optimistic oracle upper bound, not a trained or measurement-only scheduler.

## IAE and dynamic-K gap closure

A profile enters a gap-closure calculation only when the fixed-PID mean IAE is at least 10% above matched retuned PID, based on the PID-only paired baseline. Confidence intervals resample profile clusters and paired seeds within profile.

### S1

Eligible profile clusters: `16` / `16`.

| Controller | IAE | IAE gap closure [95% CI] | True-K IAE gap closure [95% CI] | FA | Raw-K episode exits | Divergence | max|u| | max|du| |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pid_shaft_fixed` | 40.79 | reference | reference | 0.5456 | 0.9938 | 0 | 0.9899 | 0.9974 |
| `pid_profile_retuned` | 18.16 | reference | reference | 0.2876 | 0.9797 | 0 | 0.6278 | 0.6568 |
| `ideal_full_retune_ramp` | 18.22 | 0.997 [0.983, 1.013] | 1.012 [0.982, 1.052] | 0.2853 | 0.9812 | 0 | 0.6314 | 0.669 |
| `ideal_h3_mapping_ramp` | 18.05 | 1.005 [0.974, 1.031] | 1.032 [0.969, 1.108] | 0.2946 | 0.9828 | 0 | 0.6403 | 0.6555 |
| `pid_shaft_rls_adaptive` | 30.63 | 0.449 [0.380, 0.514] | 0.518 [0.434, 0.600] | 0.4371 | 0.9922 | 0 | 0.8537 | 0.9518 |
| `h3_gain_interpolation_0.25` | 30.82 | 0.440 [0.383, 0.498] | 0.489 [0.406, 0.592] | 0.4857 | 0.9953 | 0 | 0.9261 | 0.9825 |
| `h3_gain_interpolation_0.50` | 23.54 | 0.762 [0.717, 0.810] | 0.795 [0.720, 0.884] | 0.4403 | 0.9797 | 0 | 0.8211 | 0.8957 |
| `h3_gain_interpolation_0.75` | 17.91 | 1.011 [0.962, 1.067] | 1.051 [0.975, 1.149] | 0.3775 | 0.9828 | 0 | 0.7087 | 0.7477 |

Validation-only point diagnostics versus fixed shaft PID (not inferential gates):

| Controller | IAE/fixed | ΔFA | No divergence | IAE≤1.5× | ΔFA≤0.01 | Combined |
|---|---:|---:|:---:|:---:|:---:|:---:|
| `pid_shaft_fixed` | 1 | 0 | True | True | True | True |
| `pid_profile_retuned` | 0.4452 | -0.2581 | True | True | True | True |
| `ideal_full_retune_ramp` | 0.4466 | -0.2603 | True | True | True | True |
| `ideal_h3_mapping_ramp` | 0.4426 | -0.251 | True | True | True | True |
| `pid_shaft_rls_adaptive` | 0.7509 | -0.1085 | True | True | True | True |
| `h3_gain_interpolation_0.25` | 0.7556 | -0.05997 | True | True | True | True |
| `h3_gain_interpolation_0.50` | 0.577 | -0.1053 | True | True | True | True |
| `h3_gain_interpolation_0.75` | 0.4392 | -0.1682 | True | True | True | True |

### S2

Eligible profile clusters: `16` / `16`.

| Controller | IAE | IAE gap closure [95% CI] | True-K IAE gap closure [95% CI] | FA | Raw-K episode exits | Divergence | max|u| | max|du| |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pid_shaft_fixed` | 86.4 | reference | reference | 0.4732 | 1 | 0 | 0.8373 | 0.8437 |
| `pid_profile_retuned` | 12.7 | reference | reference | 0.2914 | 0.9906 | 0 | 0.3782 | 0.7161 |
| `ideal_full_retune_ramp` | 12.95 | 0.997 [0.993, 1.000] | 0.998 [0.993, 1.004] | 0.2836 | 0.9906 | 0 | 0.386 | 0.7276 |
| `ideal_h3_mapping_ramp` | 13.49 | 0.989 [0.977, 0.999] | 0.990 [0.972, 1.004] | 0.2762 | 0.9906 | 0 | 0.3618 | 0.6388 |
| `pid_shaft_rls_adaptive` | 57.27 | 0.395 [0.344, 0.438] | 0.438 [0.391, 0.484] | 0.3949 | 1 | 0 | 0.5426 | 0.6806 |
| `h3_gain_interpolation_0.25` | 36.73 | 0.674 [0.628, 0.720] | 0.706 [0.656, 0.754] | 0.4359 | 1 | 0 | 0.6071 | 0.7454 |
| `h3_gain_interpolation_0.50` | 24.47 | 0.840 [0.815, 0.864] | 0.857 [0.834, 0.880] | 0.4052 | 1 | 0 | 0.4999 | 0.6972 |
| `h3_gain_interpolation_0.75` | 16.29 | 0.951 [0.940, 0.962] | 0.952 [0.938, 0.965] | 0.3319 | 1 | 0 | 0.3983 | 0.6356 |

Validation-only point diagnostics versus fixed shaft PID (not inferential gates):

| Controller | IAE/fixed | ΔFA | No divergence | IAE≤1.5× | ΔFA≤0.01 | Combined |
|---|---:|---:|:---:|:---:|:---:|:---:|
| `pid_shaft_fixed` | 1 | 0 | True | True | True | True |
| `pid_profile_retuned` | 0.147 | -0.1818 | True | True | True | True |
| `ideal_full_retune_ramp` | 0.1499 | -0.1896 | True | True | True | True |
| `ideal_h3_mapping_ramp` | 0.1561 | -0.197 | True | True | True | True |
| `pid_shaft_rls_adaptive` | 0.6628 | -0.07831 | True | True | True | True |
| `h3_gain_interpolation_0.25` | 0.4252 | -0.03737 | True | True | True | True |
| `h3_gain_interpolation_0.50` | 0.2833 | -0.06799 | True | True | True | True |
| `h3_gain_interpolation_0.75` | 0.1885 | -0.1413 | True | True | True | True |

### S3

Eligible profile clusters: `16` / `16`.

| Controller | IAE | IAE gap closure [95% CI] | True-K IAE gap closure [95% CI] | FA | Raw-K episode exits | Divergence | max|u| | max|du| |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pid_shaft_fixed` | 32.93 | reference | reference | 0.6288 | 1 | 0 | 0.6801 | 0.9997 |
| `pid_profile_retuned` | 15.58 | reference | reference | 0.2842 | 1 | 0 | 0.45 | 0.9494 |
| `ideal_full_retune_ramp` | 15.6 | 0.999 [0.986, 1.014] | 1.021 [0.999, 1.053] | 0.2851 | 1 | 0 | 0.4545 | 0.9508 |
| `ideal_h3_mapping_ramp` | 16.35 | 0.956 [0.852, 1.028] | 0.905 [0.531, 1.147] | 0.2862 | 1 | 0 | 0.452 | 0.8687 |
| `pid_shaft_rls_adaptive` | 25.38 | 0.435 [0.345, 0.515] | 0.627 [0.483, 0.858] | 0.5093 | 1 | 0 | 0.4742 | 0.9887 |
| `h3_gain_interpolation_0.25` | 25.36 | 0.436 [0.355, 0.516] | 0.574 [0.447, 0.753] | 0.5654 | 1 | 0 | 0.6213 | 0.9893 |
| `h3_gain_interpolation_0.50` | 20.69 | 0.705 [0.641, 0.766] | 0.860 [0.745, 1.053] | 0.5069 | 1 | 0 | 0.5411 | 0.95 |
| `h3_gain_interpolation_0.75` | 16.22 | 0.963 [0.919, 1.009] | 1.081 [0.959, 1.274] | 0.3959 | 1 | 0 | 0.4587 | 0.8902 |

Validation-only point diagnostics versus fixed shaft PID (not inferential gates):

| Controller | IAE/fixed | ΔFA | No divergence | IAE≤1.5× | ΔFA≤0.01 | Combined |
|---|---:|---:|:---:|:---:|:---:|:---:|
| `pid_shaft_fixed` | 1 | 0 | True | True | True | True |
| `pid_profile_retuned` | 0.473 | -0.3446 | True | True | True | True |
| `ideal_full_retune_ramp` | 0.4736 | -0.3438 | True | True | True | True |
| `ideal_h3_mapping_ramp` | 0.4964 | -0.3426 | True | True | True | True |
| `pid_shaft_rls_adaptive` | 0.7705 | -0.1195 | True | True | True | True |
| `h3_gain_interpolation_0.25` | 0.7702 | -0.06344 | True | True | True | True |
| `h3_gain_interpolation_0.50` | 0.6283 | -0.1219 | True | True | True | True |
| `h3_gain_interpolation_0.75` | 0.4926 | -0.2329 | True | True | True | True |

### S4

Eligible profile clusters: `0` / `16`.

| Controller | IAE | IAE gap closure [95% CI] | True-K IAE gap closure [95% CI] | FA | Raw-K episode exits | Divergence | max|u| | max|du| |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pid_shaft_fixed` | 27.82 | not applicable (quiet reference) | not applicable (quiet reference) | 0.7064 | 0.9453 | 0 | 0.6698 | 0.7549 |
| `pid_profile_retuned` | 6.342 | not applicable (quiet reference) | not applicable (quiet reference) | 0.3507 | 0.8953 | 0 | 0.3611 | 0.508 |
| `ideal_full_retune_ramp` | 6.693 | not applicable (quiet reference) | not applicable (quiet reference) | 0.353 | 0.8969 | 0 | 0.3687 | 0.5283 |
| `ideal_h3_mapping_ramp` | 6.709 | not applicable (quiet reference) | not applicable (quiet reference) | 0.3652 | 0.9031 | 0 | 0.3458 | 0.4891 |
| `pid_shaft_rls_adaptive` | 20.29 | not applicable (quiet reference) | not applicable (quiet reference) | 0.6079 | 0.9484 | 0 | 0.4575 | 0.6236 |
| `h3_gain_interpolation_0.25` | 20.21 | not applicable (quiet reference) | not applicable (quiet reference) | 0.6389 | 0.9344 | 0 | 0.5957 | 0.716 |
| `h3_gain_interpolation_0.50` | 14.42 | not applicable (quiet reference) | not applicable (quiet reference) | 0.5942 | 0.9156 | 0 | 0.5056 | 0.635 |
| `h3_gain_interpolation_0.75` | 8.443 | not applicable (quiet reference) | not applicable (quiet reference) | 0.4887 | 0.9125 | 0 | 0.3891 | 0.5227 |

Validation-only point diagnostics versus fixed shaft PID (not inferential gates):

| Controller | IAE/fixed | ΔFA | No divergence | IAE≤1.5× | ΔFA≤0.01 | Combined |
|---|---:|---:|:---:|:---:|:---:|:---:|
| `pid_shaft_fixed` | 1 | 0 | True | True | True | True |
| `pid_profile_retuned` | 0.228 | -0.3557 | True | True | True | True |
| `ideal_full_retune_ramp` | 0.2406 | -0.3533 | True | True | True | True |
| `ideal_h3_mapping_ramp` | 0.2412 | -0.3412 | True | True | True | True |
| `pid_shaft_rls_adaptive` | 0.7294 | -0.09846 | True | True | True | True |
| `h3_gain_interpolation_0.25` | 0.7264 | -0.06747 | True | True | True | True |
| `h3_gain_interpolation_0.50` | 0.5184 | -0.1122 | True | True | True | True |
| `h3_gain_interpolation_0.75` | 0.3035 | -0.2177 | True | True | True | True |

## RLS adaptation multipliers

one online RLS multiplier is applied to each channel kp, ki and kd

| Scope | Channel | min | median | p95 | max |
|---|---:|---:|---:|---:|---:|
| all profiles | x1 | 0.5 | 1 | 1 | 2 |
| all profiles | x2 | 0.5 | 1 | 1 | 2 |
| all profiles | x3 | 0.5 | 1 | 1 | 2 |
| all profiles | x4 | 0.5 | 1 | 1 | 1 |
| all profiles | x5 | 0.5 | 1 | 1 | 2 |
| all profiles | x6 | 0.5 | 1 | 1 | 2 |
| all profiles | x7 | 0.5 | 1 | 1 | 2 |
| all profiles | x8 | 0.5 | 1 | 2 | 2 |

## Frozen-time rho diagnostic

This is not a nonlinear/switching stability certificate. It freezes the local active PID Jacobian at each listed tick; saturation, anti-windup switching, and dynamic scheduling are not covered by this spectral number.

| Controller | Output rho min–median–max | Δ vs best PID baseline, max | Proposed relative check |
|---|---:|---:|:---:|
| `pid_shaft_fixed` | 1.020602 / 1.055427 / 1.084836 | +0 | 64/64 points |
| `pid_profile_retuned` | 0.9988932 / 0.9992477 / 3.097799 | +0 | 64/64 points |
| `ideal_full_retune_ramp` | 0.9988932 / 0.9992477 / 3.097799 | +0 | 64/64 points |
| `ideal_h3_mapping_ramp` | 0.9988932 / 0.9992569 / 1.514511 | +4.440892e-15 | 64/64 points |
| `pid_shaft_rls_adaptive` | 1.020602 / 1.055427 / 1.085205 | +0.003126995 | 64/64 points |
| `h3_gain_interpolation_0.25` | 0.9992877 / 1.042406 / 1.071073 | -0.005684813 | 64/64 points |
| `h3_gain_interpolation_0.50` | 0.9991511 / 1.024139 / 1.064501 | -0.009384597 | 64/64 points |
| `h3_gain_interpolation_0.75` | 0.998869 / 0.9996581 / 1.103691 | -0.01192519 | 64/64 points |

## Stage 24 conclusion

On validation, the H3-compatible oracle-mapped gain ramp closes IAE gap by `1.005 [0.974, 1.031]` on S1, `0.989 [0.977, 0.999]` on S2, and `0.956 [0.852, 1.028]` on S3. It has exact profile identity and matched-PID targets, so this is a privileged upper bound, not a deployable network result. RLS-PID closes `0.449 [0.380, 0.514]`, `0.395 [0.344, 0.438]`, and `0.435 [0.345, 0.515]`, respectively; all three lower bounds exceed the proposed `q_min=0.30`. Its true-K gap closure lower bounds are also positive (`0.434`, `0.391`, `0.483`). RLS has no divergences and its validation point estimates meet the proposed relative `1.5× IAE`/`+0.01 FA` envelope versus fixed PID. However, S4 FA is still `0.608` for RLS versus `0.706` for fixed PID, far above the absolute `0.02` reference goal; raw-K exits are also common for all controllers. Thus this is a promising non-neural validation comparator, not an accepted production controller.

All 64 validation frozen-time relative-rho checks pass against `max(rho_fixed, rho_matched)+0.005`, but matched-PID output radius reaches `3.0978`. The relative comparison is therefore weak where the linear active-branch model is poorly representative; it must remain diagnostic beside the nonlinear gates. The 20-tick oracle ramp and interpolation results do not prove switched-time stability.

The follow-up development-only nonlinear corner screen is recorded in [`STAGE4_A4_DEV_CORNER_SCREEN.md`](STAGE4_A4_DEV_CORNER_SCREEN.md): none of its 50 predeclared axis/diagonal corners met the combined FA/IAE safety point gate, although none diverged. RLS-PID validation results do not transfer to these hard development profiles: the fixed-to-RLS IAE gap closure is only about `0.096/0.024/0.030` on S1/S2/S3, respectively. Thus RLS is a useful validation comparator, but it does not make the stress-transfer question disappear; H3 training is nevertheless blocked until a safe parameter range passes development nonlinear gates.

## Interpretation limits

- All A2 validation profiles are synthetic parameter-extrapolation profiles; no physical calibration is claimed.
- The ideal scheduler is given the exact profile identity and matched retuned gains; it is a privileged upper bound, not a deployable measurement-only estimator.
- The frozen-time rho values are diagnostics only and do not establish switched or nonlinear stability.
- Validation is used to evaluate a predeclared baseline comparison, not to open control/final or choose a CNN checkpoint.

Fixed/retuned PID parity against the frozen baseline screen: `{'pid_shaft_fixed': 0.0, 'pid_profile_retuned': 0.0}`.
Source validation screen SHA-256: `4cf8f92351c0507ef049a10f8e305ee9b01cf3666e1328dcc7d0be55c335a0c4`; code commit at run: `3998c5102140479726abf9ab02b5cf5bf1a16b8b`.
