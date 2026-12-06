# H3 PID gain-scheduler: frozen-time range screen

Status: **PASS_ALL_ENUMERATED_CORNERS**. Training: `False`; holdouts opened: `False`.
Checked range: `[0.5, 1.0]`; rule: `rho_H3 <= rho_PID + 0.005`.

| Product | Tick | PID output rho | H3 maximum/counterexample rho | Corners checked | Gate |
|---|---:|---:|---:|---:|:---:|
| Вал Ø32, сталь 45 | 40 | 1.0133264 | 1.0133264 | 2/2 | True |
| Вал Ø32, сталь 45 | 70 | 1.0133442 | 1.0133442 | 2/2 | True |
| Вал Ø32, сталь 45 | 85 | 0.99915928 | 0.99915928 | 2/2 | True |
| Вал Ø32, сталь 45 | 100 | 0.99941706 | 0.99941706 | 2/2 | True |
| Фланец Ø80, сталь 40Х | 40 | 1.0135296 | 1.0135296 | 2/2 | True |
| Фланец Ø80, сталь 40Х | 70 | 1.0135557 | 1.0135557 | 2/2 | True |
| Фланец Ø80, сталь 40Х | 85 | 0.9989006 | 0.9989006 | 2/2 | True |
| Фланец Ø80, сталь 40Х | 100 | 0.99947081 | 0.99947081 | 2/2 | True |
| Корпус, сталь 20 | 40 | 1.013336 | 1.013336 | 2/2 | True |
| Корпус, сталь 20 | 70 | 1.0133611 | 1.0133611 | 2/2 | True |
| Корпус, сталь 20 | 85 | 0.99956884 | 0.99956884 | 2/2 | True |
| Корпус, сталь 20 | 100 | 0.99966482 | 0.99966482 | 2/2 | True |
| Ось Ø60, сталь 45 | 40 | 1.0134133 | 1.0134133 | 2/2 | True |
| Ось Ø60, сталь 45 | 70 | 1.0134376 | 1.0134376 | 2/2 | True |
| Ось Ø60, сталь 45 | 85 | 0.9994744 | 0.9994744 | 2/2 | True |
| Ось Ø60, сталь 45 | 100 | 0.99958408 | 0.99958408 | 2/2 | True |
| Вал Ø40, сталь 40Х (новая) | 40 | 1.0136739 | 1.0136739 | 2/2 | True |
| Вал Ø40, сталь 40Х (новая) | 70 | 1.013706 | 1.013706 | 2/2 | True |
| Вал Ø40, сталь 40Х (новая) | 85 | 0.99932547 | 0.99932547 | 2/2 | True |
| Вал Ø40, сталь 40Х (новая) | 100 | 0.99948563 | 0.99948563 | 2/2 | True |

At zero error, `kp1` does not affect the first-order frozen Jacobian; all endpoint settings for `kp1` therefore collapse to the same local matrix. This screen does not prove nonlinear or switched-time stability. No training or holdout evaluation was performed.
