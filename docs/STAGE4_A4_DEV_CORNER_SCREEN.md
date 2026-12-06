# H3 development nonlinear corner screen

Status: validation of a predeclared, limited corner grid; combined nonlinear safety gate `0/50`; training `False`, control/final opened `False`.
Profiles `12`, corners `50`, replicates/profile/scenario `6`.
50 points: all-low/all-high plus one-at-a-time low/high on m0, m1, mi per channel around per-channel log-midpoints; not full 2^24 Cartesian enumeration

Every corner stayed finite, but none met both proposed nonlinear safety limits: worst per-profile/scenario IAE ratio reached `2.667`, and the best worst-case FA difference was still at least `+0.1472` versus the fixed PID. The target gain ranges are not reached within a 140-tick episode under the frozen EMA/log-slew limit: realized means span only `0.705–1.393` for P and `0.705–1.169` for I. Frozen-time relative-rho checks passed `2205/2400`; rho remains diagnostic and does not override the failed nonlinear safety screen.

| Corner | Any divergence | Worst profile/scenario IAE/fixed | Worst ΔFA | IAE gate | FA gate | Combined |
|---|:---:|---:|---:|:---:|:---:|:---:|
| `all_low` | False | 1.35 | +0.1556 | True | False | False |
| `all_high` | False | 2.667 | +0.3972 | False | False | False |
| `m0_x1_low` | False | 1.351 | +0.1556 | True | False | False |
| `m0_x1_high` | False | 1.402 | +0.1667 | True | False | False |
| `m0_x2_low` | False | 1.351 | +0.1556 | True | False | False |
| `m0_x2_high` | False | 1.279 | +0.2194 | True | False | False |
| `m0_x3_low` | False | 1.351 | +0.1556 | True | False | False |
| `m0_x3_high` | False | 1.344 | +0.1556 | True | False | False |
| `m0_x4_low` | False | 1.351 | +0.1556 | True | False | False |
| `m0_x4_high` | False | 1.351 | +0.1556 | True | False | False |
| `m0_x5_low` | False | 1.351 | +0.1556 | True | False | False |
| `m0_x5_high` | False | 1.313 | +0.1556 | True | False | False |
| `m0_x6_low` | False | 1.35 | +0.1556 | True | False | False |
| `m0_x6_high` | False | 1.351 | +0.1556 | True | False | False |
| `m0_x7_low` | False | 1.351 | +0.1556 | True | False | False |
| `m0_x7_high` | False | 1.358 | +0.1556 | True | False | False |
| `m0_x8_low` | False | 1.351 | +0.1556 | True | False | False |
| `m0_x8_high` | False | 1.352 | +0.1556 | True | False | False |
| `m1_x1_low` | False | 1.351 | +0.1556 | True | False | False |
| `m1_x1_high` | False | 1.319 | +0.1472 | True | False | False |
| `m1_x2_low` | False | 1.351 | +0.1556 | True | False | False |
| `m1_x2_high` | False | 1.066 | +0.1472 | True | False | False |
| `m1_x3_low` | False | 1.351 | +0.1556 | True | False | False |
| `m1_x3_high` | False | 1.339 | +0.1556 | True | False | False |
| `m1_x4_low` | False | 1.351 | +0.1556 | True | False | False |
| `m1_x4_high` | False | 1.351 | +0.1556 | True | False | False |
| `m1_x5_low` | False | 1.351 | +0.1556 | True | False | False |
| `m1_x5_high` | False | 1.35 | +0.1556 | True | False | False |
| `m1_x6_low` | False | 1.351 | +0.1694 | True | False | False |
| `m1_x6_high` | False | 1.351 | +0.1556 | True | False | False |
| `m1_x7_low` | False | 1.351 | +0.1556 | True | False | False |
| `m1_x7_high` | False | 1.35 | +0.1556 | True | False | False |
| `m1_x8_low` | False | 1.351 | +0.1556 | True | False | False |
| `m1_x8_high` | False | 1.351 | +0.1556 | True | False | False |
| `mi_x1_low` | False | 1.351 | +0.1556 | True | False | False |
| `mi_x1_high` | False | 1.353 | +0.1722 | True | False | False |
| `mi_x2_low` | False | 1.351 | +0.1556 | True | False | False |
| `mi_x2_high` | False | 2.067 | +0.2139 | False | False | False |
| `mi_x3_low` | False | 1.351 | +0.1556 | True | False | False |
| `mi_x3_high` | False | 1.365 | +0.1556 | True | False | False |
| `mi_x4_low` | False | 1.351 | +0.1556 | True | False | False |
| `mi_x4_high` | False | 1.351 | +0.1556 | True | False | False |
| `mi_x5_low` | False | 1.351 | +0.1556 | True | False | False |
| `mi_x5_high` | False | 1.355 | +0.1556 | True | False | False |
| `mi_x6_low` | False | 1.351 | +0.1556 | True | False | False |
| `mi_x6_high` | False | 1.341 | +0.1639 | True | False | False |
| `mi_x7_low` | False | 1.351 | +0.1556 | True | False | False |
| `mi_x7_high` | False | 1.359 | +0.1611 | True | False | False |
| `mi_x8_low` | False | 1.351 | +0.1556 | True | False | False |
| `mi_x8_high` | False | 1.36 | +0.1556 | True | False | False |

## Realized multipliers after EMA and log-slew limits

| Corner | m0 range | m1 range | mi range |
|---|---:|---:|---:|
| `all_low` | 0.7047–0.7047 | 0.7047–0.7047 | 0.7047–0.7047 |
| `all_high` | 1.393–1.393 | 1.393–1.393 | 1.169–1.169 |
| `m0_x1_low` | 0.794–0.794 | 0.794–0.794 | 0.7047–0.7047 |
| `m0_x1_high` | 0.8589–0.8589 | 0.794–0.794 | 0.7047–0.7047 |
| `m0_x2_low` | 0.794–0.794 | 0.794–0.794 | 0.7047–0.7047 |
| `m0_x2_high` | 0.8833–0.8833 | 0.794–0.794 | 0.7047–0.7047 |
| `m0_x3_low` | 0.794–0.794 | 0.794–0.794 | 0.7047–0.7047 |
| `m0_x3_high` | 0.8833–0.8833 | 0.794–0.794 | 0.7047–0.7047 |
| `m0_x4_low` | 0.794–0.794 | 0.794–0.794 | 0.7047–0.7047 |
| `m0_x4_high` | 0.8819–0.8819 | 0.794–0.794 | 0.7047–0.7047 |
| `m0_x5_low` | 0.794–0.794 | 0.794–0.794 | 0.7047–0.7047 |
| `m0_x5_high` | 0.8833–0.8833 | 0.794–0.794 | 0.7047–0.7047 |
| `m0_x6_low` | 0.7047–0.7047 | 0.794–0.794 | 0.7047–0.7047 |
| `m0_x6_high` | 0.794–0.794 | 0.794–0.794 | 0.7047–0.7047 |
| `m0_x7_low` | 0.794–0.794 | 0.794–0.794 | 0.7047–0.7047 |
| `m0_x7_high` | 0.8833–0.8833 | 0.794–0.794 | 0.7047–0.7047 |
| `m0_x8_low` | 0.794–0.794 | 0.794–0.794 | 0.7047–0.7047 |
| `m0_x8_high` | 0.8833–0.8833 | 0.794–0.794 | 0.7047–0.7047 |
| `m1_x1_low` | 0.794–0.794 | 0.794–0.794 | 0.7047–0.7047 |
| `m1_x1_high` | 0.794–0.794 | 0.8589–0.8589 | 0.7047–0.7047 |
| `m1_x2_low` | 0.794–0.794 | 0.794–0.794 | 0.7047–0.7047 |
| `m1_x2_high` | 0.794–0.794 | 0.8833–0.8833 | 0.7047–0.7047 |
| `m1_x3_low` | 0.794–0.794 | 0.794–0.794 | 0.7047–0.7047 |
| `m1_x3_high` | 0.794–0.794 | 0.8833–0.8833 | 0.7047–0.7047 |
| `m1_x4_low` | 0.794–0.794 | 0.794–0.794 | 0.7047–0.7047 |
| `m1_x4_high` | 0.794–0.794 | 0.8819–0.8819 | 0.7047–0.7047 |
| `m1_x5_low` | 0.794–0.794 | 0.794–0.794 | 0.7047–0.7047 |
| `m1_x5_high` | 0.794–0.794 | 0.8833–0.8833 | 0.7047–0.7047 |
| `m1_x6_low` | 0.794–0.794 | 0.7047–0.7047 | 0.7047–0.7047 |
| `m1_x6_high` | 0.794–0.794 | 0.794–0.794 | 0.7047–0.7047 |
| `m1_x7_low` | 0.794–0.794 | 0.794–0.794 | 0.7047–0.7047 |
| `m1_x7_high` | 0.794–0.794 | 0.8833–0.8833 | 0.7047–0.7047 |
| `m1_x8_low` | 0.794–0.794 | 0.794–0.794 | 0.7047–0.7047 |
| `m1_x8_high` | 0.794–0.794 | 0.8833–0.8833 | 0.7047–0.7047 |
| `mi_x1_low` | 0.794–0.794 | 0.794–0.794 | 0.7047–0.7047 |
| `mi_x1_high` | 0.794–0.794 | 0.794–0.794 | 0.794–0.794 |
| `mi_x2_low` | 0.794–0.794 | 0.794–0.794 | 0.7047–0.7047 |
| `mi_x2_high` | 0.794–0.794 | 0.794–0.794 | 0.7545–0.7545 |
| `mi_x3_low` | 0.794–0.794 | 0.794–0.794 | 0.7047–0.7047 |
| `mi_x3_high` | 0.794–0.794 | 0.794–0.794 | 0.794–0.794 |
| `mi_x4_low` | 0.794–0.794 | 0.794–0.794 | 0.7047–0.7047 |
| `mi_x4_high` | 0.794–0.794 | 0.794–0.794 | 0.7133–0.7133 |
| `mi_x5_low` | 0.794–0.794 | 0.794–0.794 | 0.7047–0.7047 |
| `mi_x5_high` | 0.794–0.794 | 0.794–0.794 | 0.7158–0.7158 |
| `mi_x6_low` | 0.794–0.794 | 0.794–0.794 | 0.7047–0.7047 |
| `mi_x6_high` | 0.794–0.794 | 0.794–0.794 | 0.7696–0.7696 |
| `mi_x7_low` | 0.794–0.794 | 0.794–0.794 | 0.7047–0.7047 |
| `mi_x7_high` | 0.794–0.794 | 0.794–0.794 | 0.7666–0.7666 |
| `mi_x8_low` | 0.794–0.794 | 0.794–0.794 | 0.7047–0.7047 |
| `mi_x8_high` | 0.794–0.794 | 0.794–0.794 | 0.794–0.794 |

## Baseline reference

| Controller | Scenario | IAE | true-K IAE | FA | divergent fraction |
|---|---|---:|---:|---:|---:|
| `pid_shaft_fixed` | S1 | 70.63 | 2.059 | 0.5611 | 0 |
| `pid_shaft_fixed` | S2 | 100.9 | 3.03 | 0.5542 | 0 |
| `pid_shaft_fixed` | S3 | 77.62 | 3.047 | 0.6319 | 0 |
| `pid_shaft_fixed` | S4 | 52.5 | 1.581 | 0.7748 | 0 |
| `pid_profile_retuned` | S1 | 16.47 | 0.7559 | 0.2199 | 0 |
| `pid_profile_retuned` | S2 | 24.21 | 0.9375 | 0.315 | 0 |
| `pid_profile_retuned` | S3 | 20.07 | 1.777 | 0.2609 | 0 |
| `pid_profile_retuned` | S4 | 5.995 | 0.3777 | 0.4042 | 0 |
| `pid_shaft_rls_adaptive` | S1 | 65.43 | 1.949 | 0.4669 | 0 |
| `pid_shaft_rls_adaptive` | S2 | 99.05 | 2.784 | 0.5028 | 0 |
| `pid_shaft_rls_adaptive` | S3 | 75.92 | 2.985 | 0.5657 | 0 |
| `pid_shaft_rls_adaptive` | S4 | 51.28 | 1.553 | 0.7023 | 0 |

## Relative frozen-time rho diagnostic

Relative rho points passing: `2205/2400`. This remains diagnostic; the main proposed safety evidence is the nonlinear corner screen.

## Limitations

- Synthetic development profiles only; no physical calibration.
- Axis/diagonal corner screen is not the complete 2^24 parameter cube.
- Gain target uses exact development profile retunes; this is a feasibility/safety screen, not an online estimator or CNN evaluation.
- Frozen-time rho does not certify nonlinear or switched-time stability.

Source revision: `3998c5102140479726abf9ab02b5cf5bf1a16b8b`; target artifact SHA-256: `adaae2bdd77e13a2d63abbaec20b5fde2391b6fcd5b6fc5b27613fc717b17a69`.
