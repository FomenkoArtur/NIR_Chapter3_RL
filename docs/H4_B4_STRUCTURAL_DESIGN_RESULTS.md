# B4 structural family design screens

**Status:** three baseline-only design iterations completed; all failed the 12-cell off-diagonal gate. The one-use qualification block remains sealed.

The original B4 cross-tuning FAIL remains historical. This report does not inspect learner, control/final, Level-1/2 transfer, or N=300 outcomes.

## Iteration-level outcome

| Iteration | Passed off-diagonal cells | Failed cells | Family / range hash |
|---:|---:|---:|---|
| 1 | 7/12 | 5/12 | `49e768ae5383f64616f797fdb4207caa226011d3746e809319b3b7f82dd30244` |
| 2 | 7/12 | 5/12 | `caca2c11cbd952ca63b7df45bf4666ede8bf0d5b091e8ff5bc696b469d7510af` |
| 3 | 6/12 | 6/12 | `38118ba251cc3f7418eff7e397c2f1e5344147033277cfb9411911e86368a03a` |

## Directed cross-tuning matrices

Each cell reports `ratio of mean IAE / one-sided 95% profile-cluster-bootstrap lower bound (status)`. Diagonal references are omitted from this gate table.

### Iteration 1

| Source → target | Ratio | Lower 95% | Status | Divergences source/expert |
|---|---:|---:|---|---:|
| B_delay → A_lag | 1.647 | 1.607 | PASS | 0/0 |
| C_two_lag → A_lag | 2.112 | 1.921 | PASS | 0/0 |
| D_oscillatory → A_lag | 1.654 | 1.562 | PASS | 0/0 |
| A_lag → B_delay | 4.994 | 4.636 | PASS | 0/0 |
| C_two_lag → B_delay | 4.003 | 3.758 | PASS | 0/0 |
| D_oscillatory → B_delay | 3.429 | 3.206 | PASS | 0/0 |
| A_lag → C_two_lag | 0.817 | 0.773 | FAIL | 0/0 |
| B_delay → C_two_lag | 1.193 | 1.165 | FAIL | 0/0 |
| D_oscillatory → C_two_lag | 0.931 | 0.907 | FAIL | 0/0 |
| A_lag → D_oscillatory | 2.213 | 2.023 | PASS | 0/0 |
| B_delay → D_oscillatory | 0.432 | 0.356 | FAIL | 0/0 |
| C_two_lag → D_oscillatory | 1.348 | 1.282 | FAIL | 0/0 |

A/C/D submatrix:

| Source → target | Ratio | Lower 95% | Status |
|---|---:|---:|---|
| C_two_lag → A_lag | 2.112 | 1.921 | PASS |
| D_oscillatory → A_lag | 1.654 | 1.562 | PASS |
| A_lag → C_two_lag | 0.817 | 0.773 | FAIL |
| D_oscillatory → C_two_lag | 0.931 | 0.907 | FAIL |
| A_lag → D_oscillatory | 2.213 | 2.023 | PASS |
| C_two_lag → D_oscillatory | 1.348 | 1.282 | FAIL |

### Iteration 2

| Source → target | Ratio | Lower 95% | Status | Divergences source/expert |
|---|---:|---:|---|---:|
| B_delay → A_lag | 1.616 | 1.573 | PASS | 0/0 |
| C_two_lag → A_lag | 2.015 | 1.877 | PASS | 0/0 |
| D_oscillatory → A_lag | 1.641 | 1.565 | PASS | 0/0 |
| A_lag → B_delay | 5.375 | 4.992 | PASS | 0/0 |
| C_two_lag → B_delay | 4.314 | 3.952 | PASS | 0/0 |
| D_oscillatory → B_delay | 3.812 | 3.468 | PASS | 0/0 |
| A_lag → C_two_lag | 0.867 | 0.824 | FAIL | 0/0 |
| B_delay → C_two_lag | 1.184 | 1.151 | FAIL | 0/0 |
| D_oscillatory → C_two_lag | 0.913 | 0.898 | FAIL | 0/0 |
| A_lag → D_oscillatory | 2.266 | 2.107 | PASS | 0/0 |
| B_delay → D_oscillatory | 0.374 | 0.314 | FAIL | 0/0 |
| C_two_lag → D_oscillatory | 1.225 | 1.157 | FAIL | 0/0 |

A/C/D submatrix:

| Source → target | Ratio | Lower 95% | Status |
|---|---:|---:|---|
| C_two_lag → A_lag | 2.015 | 1.877 | PASS |
| D_oscillatory → A_lag | 1.641 | 1.565 | PASS |
| A_lag → C_two_lag | 0.867 | 0.824 | FAIL |
| D_oscillatory → C_two_lag | 0.913 | 0.898 | FAIL |
| A_lag → D_oscillatory | 2.266 | 2.107 | PASS |
| C_two_lag → D_oscillatory | 1.225 | 1.157 | FAIL |

### Iteration 3

| Source → target | Ratio | Lower 95% | Status | Divergences source/expert |
|---|---:|---:|---|---:|
| B_delay → A_lag | 1.654 | 1.612 | PASS | 0/0 |
| C_two_lag → A_lag | 1.789 | 1.698 | PASS | 0/0 |
| D_oscillatory → A_lag | 1.500 | 1.448 | FAIL | 0/0 |
| A_lag → B_delay | 5.143 | 4.789 | PASS | 0/0 |
| C_two_lag → B_delay | 4.075 | 3.776 | PASS | 0/0 |
| D_oscillatory → B_delay | 3.573 | 3.291 | PASS | 0/0 |
| A_lag → C_two_lag | 0.942 | 0.905 | FAIL | 0/0 |
| B_delay → C_two_lag | 1.152 | 1.122 | FAIL | 0/0 |
| D_oscillatory → C_two_lag | 0.892 | 0.880 | FAIL | 0/0 |
| A_lag → D_oscillatory | 2.493 | 2.277 | PASS | 0/0 |
| B_delay → D_oscillatory | 0.422 | 0.321 | FAIL | 0/0 |
| C_two_lag → D_oscillatory | 1.259 | 1.199 | FAIL | 0/0 |

A/C/D submatrix:

| Source → target | Ratio | Lower 95% | Status |
|---|---:|---:|---|
| C_two_lag → A_lag | 1.789 | 1.698 | PASS |
| D_oscillatory → A_lag | 1.500 | 1.448 | FAIL |
| A_lag → C_two_lag | 0.942 | 0.905 | FAIL |
| D_oscillatory → C_two_lag | 0.892 | 0.880 | FAIL |
| A_lag → D_oscillatory | 2.493 | 2.277 | PASS |
| C_two_lag → D_oscillatory | 1.259 | 1.199 | FAIL |

## Interpretation and next gate

- The predeclared structural criterion did not pass in any iteration; do not open the original cross-tuning qualification as a PASS candidate.
- This does not show that a CNN fails; no CNN result was used or evaluated.
- Per Amendment 6, the next permitted action is a separate post-hoc Amendment 7. It changes the claim to a descriptive cross-tuning matrix plus two baseline-only family gates: fixed PID / retuned expert and unified CMA-ES robust PID / retuned expert, each with a one-sided 95% lower ratio-of-means bound `>=1.5` and zero expert divergence.
- The robust PID must be tuned only on development profiles, with a maximum of 1,000 CMA-ES objective evaluations. Publish and hash Amendment 7 before tuning or opening the reserved qualification seed block.
