# H3 PID gain-scheduler: frozen-time range screen

Status: **FAIL_COUNTEREXAMPLE_FOUND**. Training: `False`; holdouts opened: `False`.
Checked range: `[0.95, 1.05]`; rule: `rho_H3 <= rho_PID + 0.005`.

| Product | Tick | PID output rho | H3 maximum/counterexample rho | Corners checked | Gate |
|---|---:|---:|---:|---:|:---:|
| Вал Ø32, сталь 45 | 40 | 1.0133264 | 1.0213547 | 2176 | FAIL |

At zero error, `kp1` does not affect the first-order frozen Jacobian; all endpoint settings for `kp1` therefore collapse to the same local matrix. This screen does not prove nonlinear or switched-time stability. No training or holdout evaluation was performed.
