# H3 development-only gain targets

Status: author-generated development diagnostic; no CNN was loaded; validation/control/final outcomes were not read.
Development profiles: `12`; PID candidates/profile: `128`; log-space margin factor: `1.1`.

per-channel lower bound = observed development minimum / 1.10; upper bound = observed development maximum * 1.10; frozen before any H3 outcome

| PID gain | Channel | min | p05 | median | p95 | max | proposed low | proposed high |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `kp` | x1 | 0.034868 | 0.074967 | 0.26165 | 0.89967 | 1.1126 | 0.031698 | 1.2239 |
| `kp` | x2 | 0.050989 | 0.060764 | 0.36969 | 1.6457 | 2.0672 | 0.046353 | 2.274 |
| `kp` | x3 | 0.079581 | 0.10608 | 0.33443 | 1.5964 | 2.5763 | 0.072347 | 2.834 |
| `kp` | x4 | 0.17969 | 0.18121 | 0.64973 | 1.1911 | 1.2828 | 0.16336 | 1.4111 |
| `kp` | x5 | 0.043363 | 0.060633 | 0.32988 | 1.567 | 1.7511 | 0.039421 | 1.9262 |
| `kp` | x6 | 0.31816 | 0.40914 | 1.2968 | 13.636 | 24.954 | 0.28923 | 27.449 |
| `kp` | x7 | 0.044311 | 0.10668 | 0.86649 | 2.6032 | 2.7026 | 0.040283 | 2.9729 |
| `kp` | x8 | 0.19965 | 0.24947 | 0.60865 | 1.7324 | 1.7942 | 0.1815 | 1.9736 |
| `ki` | x1 | 0.12186 | 0.14755 | 0.65694 | 1.7198 | 1.9148 | 0.11079 | 2.1062 |
| `ki` | x2 | 0.021371 | 0.044919 | 0.20729 | 0.95242 | 1.0027 | 0.019428 | 1.103 |
| `ki` | x3 | 0.12292 | 0.14811 | 0.56334 | 1.9043 | 1.9241 | 0.11175 | 2.1165 |
| `ki` | x4 | 0.013134 | 0.014499 | 0.1002 | 0.69816 | 0.70355 | 0.01194 | 0.77391 |
| `ki` | x5 | 0.050123 | 0.054017 | 0.25316 | 0.59696 | 0.72134 | 0.045566 | 0.79347 |
| `ki` | x6 | 0.047458 | 0.070217 | 0.37023 | 1.0963 | 1.113 | 0.043143 | 1.2243 |
| `ki` | x7 | 0.049125 | 0.059537 | 0.42456 | 1.0886 | 1.091 | 0.044659 | 1.2001 |
| `ki` | x8 | 0.1206 | 0.12647 | 0.54013 | 2.2509 | 2.3975 | 0.10963 | 2.6372 |

## Matched PID derivative gain reference (absolute `kd`)

| Channel | min | p05 | median | p95 | max |
|---|---:|---:|---:|---:|---:|
| x1 | 0 | 0 | 0.18027 | 1.4614 | 2.1796 |
| x2 | 0 | 0 | 0.36336 | 2.0974 | 2.4983 |
| x3 | 0 | 0 | 0.3654 | 0.9703 | 1.02 |
| x4 | 0 | 0.014755 | 0.42592 | 1.7575 | 2.3243 |
| x5 | 0 | 0 | 0.72166 | 2.4627 | 2.47 |
| x6 | 0 | 0 | 0.16169 | 0.79307 | 0.86646 |
| x7 | 0 | 0 | 0.013164 | 2.4609 | 2.4809 |
| x8 | 0 | 0 | 0.052629 | 0.50635 | 0.74178 |

## Profiles used

| Profile | Delay | Lag | Retune seed |
|---|---:|---:|---:|
| `authority_x2p5_delay_3` | 3 | 0 | 38500000 |
| `combined_authority_coupling_delay_3` | 3 | 0 | 38500001 |
| `coupled_slow_process` | 0 | 0 | 38500002 |
| `coupling_x4_slow_delay_2` | 2 | 0 | 38500003 |
| `deadtime_only_final_2` | 2 | 0 | 38500004 |
| `dr_high_coupling` | 0 | 0 | 38500005 |
| `dr_low_authority` | 0 | 0 | 38500006 |
| `in_envelope_holdout` | 0 | 0 | 38500007 |
| `joint_high_variation` | 0 | 0 | 38500008 |
| `mild_extrapolation` | 0 | 0 | 38500009 |
| `strong_slow_actuators` | 0 | 0 | 38500010 |
| `weak_fast_actuators` | 0 | 0 | 38500011 |

These ranges describe retuned-PID labels on previously inspected synthetic development profiles. They are proposals for an author-drafted H3 envelope, not a stability result or equipment specification; each endpoint/range requires the separate frozen-time diagnostic and nonlinear safety checks before any training.
Code revision: `3998c5102140479726abf9ab02b5cf5bf1a16b8b`; full profile fingerprints and target arrays are in the JSON artifact.
