# H3 real gain-target safety diagnostic

Development-only diagnostic; no CNN training/checkpoint loading, no control/final access, and no production-weight changes.
Profiles `12`, profile/scenario cells `48`, paired seeds/cell `6`; scenarios `S1–S4`.
H3 amendment point gates: IAE/fixed ≤ `1.5`, ΔFA ≤ `0.01`, and no divergence.

## Why the preceding corner result needs qualification

| Prior axis-corner result | Count/value |
|---|---:|
| Corners evaluated | 50 |
| IAE gate failures | 2 |
| FA gate failures | 50 |
| Divergence failures | 0 |
| Combined gate passes | 0 |
| Range of worst IAE/fixed values | 1.066–2.667 |
| Range of worst ΔFA values | 0.1472–0.3972 |

| Previous corner | Worst IAE/fixed | Worst ΔFA | IAE | FA | Divergence | Combined |
|---|---:|---:|:---:|:---:|:---:|:---:|
| `all_low` | 1.35 | +0.1556 | True | False | False | False |
| `all_high` | 2.667 | +0.3972 | False | False | False | False |
| `m0_x1_low` | 1.351 | +0.1556 | True | False | False | False |
| `m0_x1_high` | 1.402 | +0.1667 | True | False | False | False |
| `m0_x2_low` | 1.351 | +0.1556 | True | False | False | False |
| `m0_x2_high` | 1.279 | +0.2194 | True | False | False | False |
| `m0_x3_low` | 1.351 | +0.1556 | True | False | False | False |
| `m0_x3_high` | 1.344 | +0.1556 | True | False | False | False |
| `m0_x4_low` | 1.351 | +0.1556 | True | False | False | False |
| `m0_x4_high` | 1.351 | +0.1556 | True | False | False | False |
| `m0_x5_low` | 1.351 | +0.1556 | True | False | False | False |
| `m0_x5_high` | 1.313 | +0.1556 | True | False | False | False |
| `m0_x6_low` | 1.35 | +0.1556 | True | False | False | False |
| `m0_x6_high` | 1.351 | +0.1556 | True | False | False | False |
| `m0_x7_low` | 1.351 | +0.1556 | True | False | False | False |
| `m0_x7_high` | 1.358 | +0.1556 | True | False | False | False |
| `m0_x8_low` | 1.351 | +0.1556 | True | False | False | False |
| `m0_x8_high` | 1.352 | +0.1556 | True | False | False | False |
| `m1_x1_low` | 1.351 | +0.1556 | True | False | False | False |
| `m1_x1_high` | 1.319 | +0.1472 | True | False | False | False |
| `m1_x2_low` | 1.351 | +0.1556 | True | False | False | False |
| `m1_x2_high` | 1.066 | +0.1472 | True | False | False | False |
| `m1_x3_low` | 1.351 | +0.1556 | True | False | False | False |
| `m1_x3_high` | 1.339 | +0.1556 | True | False | False | False |
| `m1_x4_low` | 1.351 | +0.1556 | True | False | False | False |
| `m1_x4_high` | 1.351 | +0.1556 | True | False | False | False |
| `m1_x5_low` | 1.351 | +0.1556 | True | False | False | False |
| `m1_x5_high` | 1.35 | +0.1556 | True | False | False | False |
| `m1_x6_low` | 1.351 | +0.1694 | True | False | False | False |
| `m1_x6_high` | 1.351 | +0.1556 | True | False | False | False |
| `m1_x7_low` | 1.351 | +0.1556 | True | False | False | False |
| `m1_x7_high` | 1.35 | +0.1556 | True | False | False | False |
| `m1_x8_low` | 1.351 | +0.1556 | True | False | False | False |
| `m1_x8_high` | 1.351 | +0.1556 | True | False | False | False |
| `mi_x1_low` | 1.351 | +0.1556 | True | False | False | False |
| `mi_x1_high` | 1.353 | +0.1722 | True | False | False | False |
| `mi_x2_low` | 1.351 | +0.1556 | True | False | False | False |
| `mi_x2_high` | 2.067 | +0.2139 | False | False | False | False |
| `mi_x3_low` | 1.351 | +0.1556 | True | False | False | False |
| `mi_x3_high` | 1.365 | +0.1556 | True | False | False | False |
| `mi_x4_low` | 1.351 | +0.1556 | True | False | False | False |
| `mi_x4_high` | 1.351 | +0.1556 | True | False | False | False |
| `mi_x5_low` | 1.351 | +0.1556 | True | False | False | False |
| `mi_x5_high` | 1.355 | +0.1556 | True | False | False | False |
| `mi_x6_low` | 1.351 | +0.1556 | True | False | False | False |
| `mi_x6_high` | 1.341 | +0.1639 | True | False | False | False |
| `mi_x7_low` | 1.351 | +0.1556 | True | False | False | False |
| `mi_x7_high` | 1.359 | +0.1611 | True | False | False | False |
| `mi_x8_low` | 1.351 | +0.1556 | True | False | False | False |
| `mi_x8_high` | 1.36 | +0.1556 | True | False | False | False |

## Actual target vectors and convex blends

| Controller | IAE/fixed worst | IAE failed cells | ΔFA worst | FA failed cells | Divergent cells | Combined gate | Mean IAE | Mean FA |
|---|---:|---:|---:|---:|---:|:---:|---:|---:|
| `fixed_pid` | 1 | 0 | +0 | 0 | 0 | True | 75.4 | 0.6305 |
| `matched_retuned_pid` | 1.319 | 0 | +0.1833 | 7 | 0 | False | 16.69 | 0.3 |
| `h3_target_direct` | 1.299 | 0 | +0.2417 | 5 | 0 | False | 16.14 | 0.2609 |
| `h3_target_rate_limited` | 1.512 | 1 | +0.3 | 10 | 0 | False | 70.72 | 0.5738 |
| `h3_blend_0.25` | 1.671 | 1 | +0.3111 | 14 | 0 | False | 68.48 | 0.5981 |
| `full_pid_blend_0.25` | 2.154 | 1 | +0.3111 | 14 | 0 | False | 68.28 | 0.5946 |
| `h3_blend_0.50` | 1.672 | 1 | +0.2278 | 8 | 0 | False | 57.69 | 0.53 |
| `full_pid_blend_0.50` | 1.581 | 1 | +0.3194 | 10 | 0 | False | 56.97 | 0.5259 |
| `h3_blend_0.75` | 1.382 | 0 | +0.2972 | 9 | 0 | False | 39.11 | 0.429 |
| `full_pid_blend_0.75` | 1.216 | 0 | +0.1472 | 7 | 0 | False | 38.28 | 0.4144 |

Development target-ratio ranges across profiles/channels: `kp` 0.03487 / 0.4632 / 24.95; `ki` 0.01313 / 0.3553 / 2.397 (min / median / max).

## Rate-limited target reachability by profile

| Profile | P multiplier min / median / max | I multiplier min / median / max |
|---|---:|---:|
| `authority_x2p5_delay_3` | 0.7047 / 0.7047 / 0.7047 | 0.7047 / 0.7047 / 0.7047 |
| `combined_authority_coupling_delay_3` | 0.7047 / 0.7047 / 0.7047 | 0.7047 / 0.7047 / 0.7047 |
| `coupled_slow_process` | 0.7047 / 1.029 / 1.419 | 0.7047 / 0.779 / 1.419 |
| `coupling_x4_slow_delay_2` | 0.7047 / 0.7047 / 1.419 | 0.7047 / 0.7047 / 0.9905 |
| `deadtime_only_final_2` | 0.7047 / 0.7047 / 1.419 | 0.7047 / 0.7047 / 0.7047 |
| `dr_high_coupling` | 0.7047 / 0.7047 / 1.419 | 0.7047 / 0.7047 / 1.302 |
| `dr_low_authority` | 0.7047 / 0.7152 / 1.419 | 0.7047 / 0.9989 / 1.326 |
| `in_envelope_holdout` | 0.7047 / 0.7047 / 1.368 | 0.7047 / 0.7047 / 1.419 |
| `joint_high_variation` | 0.7047 / 0.7346 / 1.419 | 0.7047 / 0.7252 / 1.419 |
| `mild_extrapolation` | 0.7047 / 0.7538 / 1.419 | 0.7047 / 0.7047 / 1.419 |
| `strong_slow_actuators` | 0.7047 / 0.7047 / 1.419 | 0.7047 / 0.7047 / 1.419 |
| `weak_fast_actuators` | 0.7047 / 0.8493 / 1.419 | 0.7047 / 0.7047 / 1.419 |

## Cell-level detail

The JSON artifact contains every profile × scenario × controller cell and per-seed IAE/FA/divergence. A gate is checked cell-by-cell; a good pooled mean cannot hide a failing profile.

## Interpretation and limits

This checks exact profile-retuned gains and fixed-to-target convex mixtures on previously inspected synthetic development profiles. Passing target vectors would show that the axis-corner screen is conservative for those specific gain targets, not that a measurement-only CNN can identify them or that the switched nonlinear system is globally stable. The rate-limited H3 schedule is reported separately because it may not reach its target within one episode.
- Profiles are previously inspected synthetic development profiles; they are not independent confirmatory evidence or calibrated production recipes.
- Exact retuned PID targets use the profile-specific kp, ki, and kd. H3-compatible targets and blends change kp/ki while keeping shaft kd fixed, matching the authored H3 structure.
- Direct-target and convex-blend rows assume the target vector is known at episode start; the rate-limited row separately tests the proposed EMA/log-slew schedule.
- These results do not authorize H3 training or opening control/final. The A4 amendment remains an author DRAFT pending supervisor review.

Source revision: `5649498af099c7714dd008820cde7fc8efc91266`; target SHA-256: `adaae2bdd77e13a2d63abbaec20b5fde2391b6fcd5b6fc5b27613fc717b17a69`.
