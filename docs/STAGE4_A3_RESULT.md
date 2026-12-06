# Stage 4 A3 — supervised residual validation result

**Protocol:** [`PREREGISTRATION_A3.md`](PREREGISTRATION_A3.md), tag `prereg-A3`, commit `22c1b057806342af7eb6f87cd66aaf8db2ab9f71`.
**Protocol status:** авторская preregistration до запуска; подтверждение научного руководителя ожидается.
**Evaluation boundary:** validation only. Control/final remained unopened; production weights were not modified.

## Separation of outcomes

- **A1:** valid training/evaluation run; validation H2 was negative.
- **A2:** both preregistered attempts ended in software errors before a usable H2 result. A2 H2 is **not evaluated**, not negative. The failure records lack full traceback, elapsed time, memory, and exact environment details; known errors and this evidence gap are documented in [`STAGE4_A2_RESULT.md`](STAGE4_A2_RESULT.md).
- **A3:** one valid supervised-only validation run completed all 20 epochs. H2 was evaluated and **not passed**. It is not a technical failure and does not qualify a candidate.
- **Overall:** benefit is not demonstrated; A2 is unassessed, while A1 and A3 are valid negative H2 outcomes. Independent control/final confirmation was not performed.

## A3 execution

| Item | Result |
|---|---|
| Attempt / seed | 1 / `9200003` |
| Stage | PID-difference supervised residual regression; PPO was not started because supervised validation did not qualify |
| Updates | 20 of 20 epochs; no technical interruption |
| Elapsed time | `17401.4 s` (about 4 h 50 min) |
| Runtime | Python `3.13.5`, PyTorch `2.15.0+cpu`, NumPy `2.5.4`, `cpu` |
| Memory | Final RSS about `139 MB`; peak working set `2.79 GB` |
| CUDA | Unavailable; CPU/CUDA equivalence could not be run |
| Validation | 16 eligible profile clusters for each of S1, S2 and S3; 5,000 two-level paired bootstrap replicates |
| Production / holdouts | `controller_rl.pt` unchanged; no A3 candidate; control/final unopened |

The two-update infrastructure smoke completed the supervised/data-to-validation path, atomically saved and resumed after epoch 1, and completed epoch 2. It used a reduced training sample and one predeclared seed per validation cluster; it is marked smoke-only and is not part of H2 selection or the A3 attempt budget. CUDA was unavailable during both smoke and training.

## Validation results

| Family | Median gap closure | Paired two-level 95% CI | One-sided 95% lower bound | Eligible profiles |
|---|---:|---:|---:|---:|
| S1 | `−0.9348` | `[−1.2850, −0.6532]` | `−1.2324` | 16 |
| S2 | `+0.0209` | `[−0.0258, +0.0654]` | `−0.0184` | 16 |
| S3 | `−1.4524` | `[−1.9832, −1.0657]` | `−1.8846` | 16 |
| Three-family median | `−0.9348` | `[−1.2669, −0.6532]` | — | — |

The preregistered H2 requires a positive one-sided lower bound in each family and median closure at least `q_min=0.30`. The result fails both: S1 and S3 are negative, S2's interval includes zero, and the aggregate median is below zero. All 16 profile clusters per family were eligible and bootstrap valid fraction was `1.0`, so this is a valid negative result for this supervised candidate, not an underpowered/technical `not evaluated` outcome.

The separate local stability screen passed in 40 frozen cases: maximum output-radius increase `0.004515 ≤ 0.005`; maximum small-gain product `0.055996 ≤ 0.5`. Passing those checks does not compensate for H2 failure and is not a global nonlinear stability proof.

## Post-run pipeline audit (no retraining)

- Fixed-PID evaluator reproduced the frozen baseline screen with maximum relative metric error `1.69e-12`; the scale-1 actor reproduced the stored A3 H2 median within `3.15e-9`. The capped command-difference oracle returned validation closure `0.8863`, inside the previously reported family-bootstrap interval `[0.7885,0.9587]` around its earlier point estimate `0.8365`.
- The actor's offline held-out-window fit was weak (`R²=-0.0398`, RMSE `0.1080`); closed-loop train gap closure was negative for S1/S2/S3 (`−0.152/−0.332/−1.451`). Full-validation output scales `0.1/0.3/1.0` gave `−0.025/−0.174/−0.935`; lower magnitude approaches the fixed-PID zero-residual baseline, while increasing the learned residual worsens closure.
- A paired sign diagnostic on two frozen seeds/profile found all six scales `±0.1/±0.3/±1.0` failed H2. `−0.1` had a slightly better point estimate than `+0.1` (`0.0446` vs `0.0137`), but the subset is diagnostic only and does not establish a sign-convention defect; larger negative scales performed worse. Details: [`STAGE4_A3_AUDIT.md`](STAGE4_A3_AUDIT.md) and [`STAGE4_A3_SIGN_SWEEP.md`](STAGE4_A3_SIGN_SWEEP.md).
- The oracle small-gain diagnostic is `391.8759` against the reference limit `0.5`; the cap oracle itself does **not** satisfy that small-gain restriction and cannot certify a CNN residual. These checks do not change A3's valid negative H2 status.

## Decision and artifacts

- No validation-qualified candidate exists; do not promote or rename any checkpoint as production.
- Do not run PPO: its preregistered condition (supervised candidate passes validation) was not met.
- Do not open control/final or repeat A3 attempts; the completed result is a scientific H2-negative, not a technical failure.
- Preserve the distinct A1/A2/A3 statuses above. Author criteria remain unapproved by the supervisor; no real-equipment readiness is claimed.
- H3 is a separate author-drafted PID gain-scheduler hypothesis. Its local corner screen passes only the narrow `[0.975,1.025]` multiplier box, while `94.5%` of validation proportional-gain targets and `99.2%` of integral-gain targets lie outside it; H3 training is blocked pending a new baseline-only feasible-range study and separate authorization. Protocol: [`PREREGISTRATION_A4_H3.md`](PREREGISTRATION_A4_H3.md), local tag `prereg-A4` points to `8f588ef9850a1a8685864c4617303cd3995ed4cd` and has not been pushed.
- Machine-readable records: `diagnostics/stage4_a3_training_result.json`, `diagnostics/stage4_a3_attempt_ledger.json`, `diagnostics/stage4_a3_smoke.json`, `diagnostics/stage4_a3_audit.json`, and `diagnostics/stage4_a3_sign_sweep.json`. Local per-epoch checkpoint/resume files remain ignored under `checkpoints/`.