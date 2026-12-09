# B4 historical cross-tuning diagnosis

**Status:** historical baseline-only diagnostic; no new rollout, learner, or holdout access.

Qualification SHA-256: `7f1c1a817bae66f84c3fc8e183e2020b5af57acf6cde445d1bcd6fb8c58fda85`
Expert-registry SHA-256: `46d2ce8b18e060e5a57a9055fee678d09470a46097a2fd6b2a27dda6650c0573`

## Class-specialist gains

| Class | `kp` | `ki` | `kd` |
|---|---:|---:|---:|
| A_lag | 1.45807 | 0.339666 | 0 |
| B_delay | 0.25 | 0.125 | 0 |
| C_two_lag | 0.846438 | 0.248908 | 0.692744 |
| D_oscillatory | 1.25 | 0.01 | 3.375 |

## All directed cross-tuning cells

Values are ratio-of-means point estimates and one-sided 95% profile-cluster-bootstrap lower bounds. Diagonal entries are references, not gates.

| Target ↓ / source → | A | B | C | D |
|---|---:|---:|---:|---:|
| A_lag | 2.349 / 1.855 (DIAGONAL_REFERENCE_ONLY) | 2.022 / 1.606 (PASS) | 2.056 / 1.673 (PASS) | 1.578 / 1.302 (FAIL) |
| B_delay | 4.710 / 4.116 (PASS) | 1.253 / 1.194 (DIAGONAL_REFERENCE_ONLY) | 2.505 / 2.066 (PASS) | 4.009 / 3.639 (PASS) |
| C_two_lag | 4.066 / 3.359 (PASS) | 1.038 / 1.002 (FAIL) | 2.223 / 1.815 (DIAGONAL_REFERENCE_ONLY) | 8.991 / 7.566 (PASS) |
| D_oscillatory | 2.225 / 1.988 (PASS) | 0.632 / 0.456 (FAIL) | 1.265 / 1.064 (FAIL) | 1.141 / 1.058 (DIAGONAL_REFERENCE_ONLY) |

## Specialist coefficient table

The diagonal class-specialist gains are from the frozen expert registry. No coefficient was refit using these qualification outcomes.

## Qualification ranges versus preregistered starting priors

The qualification used the frozen ranges below, not the initial B4 priors. This is a material mismatch that must be resolved only through a new pre-run amendment; it is not evidence that the revised family will pass.

| Class | Actual qualification ranges | B4 starting prior |
|---|---|---|
| A_lag | `{'K': (0.004958441338001265, 5.248385572516923), 'T': (0.25, 73.70785878413925), 'theta': (0.25, 18.0)}` | `{'K': (0.5, 3.0), 'T': (8.0, 40.0), 'theta': (0.5, 2.0)}` |
| B_delay | `{'K': (0.5, 2.0), 'T': (1.0, 4.0), 'theta': (2.0, 6.0)}` | `{'K': (0.5, 2.0), 'T': (1.0, 4.0), 'theta': (2.0, 6.0)}` |
| C_two_lag | `{'K': (1.1468557940521271, 4.595541247873651), 'T1': (0.6272189371761077, 3.0004091155878654), 'T2_ratio': (1.0000058851570064, 1.9577601277384995), 'theta': (0.25, 1.5)}` | `{'K': (0.5, 2.0), 'T1': (2.0, 12.0), 'T2_ratio': (1.0, 5.0), 'theta': (1.0, 3.0)}` |
| D_oscillatory | `{'K': (0.5, 2.0), 'wn': (0.2, 0.8), 'zeta': (0.15, 0.6), 'theta': (0.5, 2.0)}` | `{'K': (0.5, 2.0), 'wn': (0.2, 0.8), 'zeta': (0.15, 0.6), 'theta': (0.5, 2.0)}` |

## Dimensionless coverage

Coverage uses the exact reconstructed qualification profiles; ranges are descriptive, not new frozen design bounds.

| Class | Feature | Min | Q05 | Median | Q95 | Max |
|---|---|---:|---:|---:|---:|---:|
| A_lag | theta_over_T | 0.01711 | 0.07977 | 4.533 | 28.34 | 52.71 |
| A_lag | theta | 0.8156 | 1.613 | 10.42 | 16.69 | 17.68 |
| A_lag | T | 0.2646 | 0.3394 | 1.932 | 55.88 | 72.44 |
| B_delay | theta_over_T | 0.6568 | 0.7839 | 2.214 | 4.103 | 5.083 |
| B_delay | theta | 2.09 | 2.358 | 4.069 | 5.835 | 5.982 |
| B_delay | T | 1.003 | 1.063 | 1.775 | 3.692 | 3.96 |
| C_two_lag | T2_over_T1 | 1.005 | 1.063 | 1.48 | 1.912 | 1.928 |
| C_two_lag | theta_over_T1 | 0.1224 | 0.2085 | 0.5981 | 1.534 | 2.299 |
| C_two_lag | theta | 0.2688 | 0.3124 | 0.9215 | 1.42 | 1.497 |
| C_two_lag | T1 | 0.6449 | 0.6821 | 1.289 | 2.663 | 2.962 |
| D_oscillatory | zeta | 0.1504 | 0.1631 | 0.3856 | 0.5882 | 0.5936 |
| D_oscillatory | theta | 0.5121 | 0.544 | 1.253 | 1.926 | 1.958 |
| D_oscillatory | wn | 0.2011 | 0.2082 | 0.4419 | 0.7486 | 0.7916 |

## Failed-cell dependence

Spearman coefficients correlate per-profile `IAE(source specialist)/IAE(target expert)` with target-channel feature averages. This is descriptive only (40 clusters/cell).

### D_oscillatory->A_lag

| Feature | Spearman `r` | Feature range (min–max) |
|---|---:|---:|
| theta_over_T | -0.017 | 0.01711–52.71 |
| theta | -0.554 | 0.8156–17.68 |
| T | -0.176 | 0.2646–72.44 |

### B_delay->C_two_lag

| Feature | Spearman `r` | Feature range (min–max) |
|---|---:|---:|
| T2_over_T1 | -0.153 | 1.005–1.928 |
| theta_over_T1 | 0.360 | 0.1224–2.299 |
| theta | 0.470 | 0.2688–1.497 |
| T1 | -0.194 | 0.6449–2.962 |

### B_delay->D_oscillatory

| Feature | Spearman `r` | Feature range (min–max) |
|---|---:|---:|
| zeta | 0.106 | 0.1504–0.5936 |
| theta | -0.033 | 0.5121–1.958 |
| wn | -0.589 | 0.2011–0.7916 |

### C_two_lag->D_oscillatory

| Feature | Spearman `r` | Feature range (min–max) |
|---|---:|---:|
| zeta | -0.335 | 0.1504–0.5936 |
| theta | 0.094 | 0.5121–1.958 |
| wn | -0.308 | 0.2011–0.7916 |

## A/C/D submatrix

Same historical qualification artifact, with B removed; this is descriptive and does not change the original gate.

| Target ↓ / source → | A | C | D |
|---|---:|---:|---:|
| A_lag | 2.349 / 1.855 (DIAGONAL_REFERENCE_ONLY) | 2.056 / 1.673 (PASS) | 1.578 / 1.302 (FAIL) |
| C_two_lag | 4.066 / 3.359 (PASS) | 2.223 / 1.815 (DIAGONAL_REFERENCE_ONLY) | 8.991 / 7.566 (PASS) |
| D_oscillatory | 2.225 / 1.988 (PASS) | 1.265 / 1.064 (FAIL) | 1.141 / 1.058 (DIAGONAL_REFERENCE_ONLY) |
## Interpretation limits

- Correlations do not prove the reason a controller transfers; ratios are influenced by the full profile, paired scenarios, and actuator constraints.
- The overlap hypothesis requires a predeclared design-only family iteration. These historical qualification seeds cannot be used for range selection or a new qualification.
- No CNN, Level 1/2, control/final, or `N=300` outcomes were accessed.
