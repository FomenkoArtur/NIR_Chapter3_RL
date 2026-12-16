# C1 G1 learner sanity amendment 3

**Дата:** 2026-12-09  
**Статус:** авторский DRAFT, до C1 learner training; подтверждение научного руководителя ожидается.  
**Parents:** `docs/PREREGISTRATION_C1.md`, `docs/PREREGISTRATION_C1_AMENDMENT_1.md`, `docs/PREREGISTRATION_C1_AMENDMENT_2.md`.  
**Назначение:** зафиксировать train-only screening, exact PID-interface parity и fail-closed G1 sanity thresholds до любого supervised update.

## Исходное состояние и неизменные результаты

- C1 G0 baseline-only qualification завершилась `PASS`: 200 profile clusters, `IAE_fixed/profile-tuned=1.35025`, one-sided profile-cluster LCB95 `1.32814`, matched-PID divergence `0/200`. Это доказывает registered baseline gap в синтетическом C1, но ничего не говорит о CNN.
- G0 attempt остаётся `COMPLETED / consumed`; `controller_rl.pt` и B3–B5 результаты неизменны. Independent C1 profiles `154,000,000–154,000,299`, Level 1/2 и `N=300` не открываются на sanity.
- Допустимое изменение до learner-run: только source/runner/test исправления для воспроизводимости и интерфейсного parity. Любое изменение family, gates, teacher objective, budget, architecture, split или seed требует отдельного amendment до его расходования.

## Baseline-only hard-profile selection

- Screen выполняется только на первых 40 train profiles `152,000,000–152,000,039`, фиксированных G0 robust-PID gains и per-profile CMA-ES matched PID (`500` objective evaluations, population `10`, два fit/profile: исходный и S5 switch-target).
- Initial per-profile tuning-noise: `161,000,000–161,000,199` (40×5 scenarios); matched switch-target tuning-noise: `161,000,200–161,000,399` (40×5). Screen evaluation noise: `161,000,400–161,001,199` (40×5 scenarios×4 paired repeats); optimizer seeds `165,002,000–165,002,079` (one 500-evaluation fit for each initial/switch profile).
- For the G1 baseline screen, fixed PID gains do not change at S5. The matched profile-tuned PID uses gains tuned for the initial profile, then switches to the separately tuned target-profile gains at tick 100 without resetting its PID error history. The target profile is not exposed to the CNN.
- Hard profile qualification — profile-only `mean IAE_fixed / mean IAE_profile-tuned >=1.15` over S1/S2/S3/S5, no matched profile-tuned divergence, and positive denominator. Select the first eight qualifying profiles by ascending profile seed. If fewer than eight qualify, G1 family/DAgger gates are `UNDEFINED` and learner training stops; do not lower the threshold or search additional profile seeds post hoc.
- Profile selection uses baseline results only, before reading any CNN output. The 200-profile G0 result remains an aggregate baseline qualification and is not reused as a CNN evaluation set.

## Interface, teacher, and learner

- Teacher is the profile-tuned incremental PID from the registered C1 CMA-ES objective, with separately tuned initial and S5 target gains. At tick 100 it receives the privileged gain schedule; the CNN only sees the measured history and learns from the resulting action labels. Teacher and CNN both receive measured output, reference/error, and actual applied input; the CNN receives no plant parameters or class IDs at inference.
- Before any fit, a deterministic parity regression compares the incremental PID controller with the direct `du=kp*(e_t-e_{t-1})+ki*e_t+kd*(e_t-2e_{t-1}+e_{t-2})` calculation and actuator-limited rollout. Command and IAE discrepancy must be `<=1e-6`; otherwise stop and fix interface only.
- C1 CNN remains the frozen 64-tick cross-channel network with zero-initialized action head and `u_request=u_applied+DU_MAX*tanh(head)`. Training-only auxiliary heads predict normalized parameters and class; they do not feed inference action. Loss weights are fixed: normalized action MSE `1.0`, masked parameter MSE `0.10`, class cross-entropy `0.10`.
- Sanity uses BC only, followed by three DAgger relabel rounds on learner trajectories. No PPO is added. Batch size `128`; cumulative sanity budget is `2,000` updates on one-profile overfit, `8,000` additional updates on the eight-profile family, and `1,000` updates per DAgger round (`13,000` total, below the parent `14,000` per-run cap). The model is continued between stages from initialization seed `165,003,000`; this sanity run counts as run 1 of the maximum three C1 training runs, leaving at most two main runs with seeds `165,003,001–165,003,002`. No checkpoint selection uses independent/test data.

## G1 sanity metrics and strict stop rules

- Before any learner fit, run baseline-only paired checks on the reserved overfit/family/DAgger evaluation-noise blocks. If a planned gap denominator is non-positive or its matched PID diverges, mark that gate `UNDEFINED`/`FAIL` and stop before CNN training. These baseline-only prechecks do not inspect learner outputs or change profile selection.
- **Overfit:** one baseline-qualified train profile; evaluate on four fresh paired sensor-noise repeats. Gap closure is `(mean IAE_fixed - mean IAE_CNN)/(mean IAE_fixed - mean IAE_profile-tuned)`; require `>=0.90`, no divergence, and positive baseline denominator.
- **Family:** exactly the eight baseline-qualified train profiles; require aggregate ratio-of-means closure `>=0.70`, no divergence on any registered S1–S5 scenario, and per-profile results saved. If the G1 family screen has fewer than eight eligible profiles, report `UNDEFINED` before fitting.
- **DAgger:** evaluate the post-DAgger policy on fresh train-only sensor noise; retention is `(mean IAE_fixed - mean IAE_DAgger)/(mean IAE_fixed - mean IAE_family_BC)`. Require denominator `>0`, retention `>=0.90`, and no divergence. This C1 retention reference is the family BC learner (C1 has no privileged policy), not a privileged-state policy.
- First defined `FAIL` or `UNDEFINED` stops the sanity chain. A failure is not repaired by changing the profile envelope or gates. No validation selection, main 14,000-update runs, independent test, Level 1/2, or N=300 is part of this amendment.

## Disjoint training-only noise allocation and provenance

- Existing train profile seeds are limited to the first 40 listed above for sanity; broader main-training pool remains the parent block `152,000,000–152,004,999`.
- Train-only episode blocks: overfit teacher demonstrations `161,002,000–161,002,019`, overfit evaluation `161,002,020–161,002,039`; family demonstrations `161,001,200–161,001,359`, family evaluation `161,003,000–161,003,159`; DAgger rollouts `161,004,000–161,004,479`, DAgger evaluation `161,005,000–161,005,159`; exact-interface parity noise `161,006,000–161,006,004`. Validation initial-PID tuning uses `162,000,000–162,000,499`, validation switch-target tuning `162,000,500–162,000,999`, validation evaluation `162,001,000–162,002,999`, optimizer seeds `165,004,000–165,004,199`, and profile-bootstrap seeds `170,000,000–170,000,999`; C1 G0 consumed the separate bootstrap block `166,000,000–166,000,999`. Independent-test PID tuning uses optimizer seeds `165,005,000–165,005,599`; its profiles/noise remain sealed. These blocks do not overlap G0 tuning/evaluation (`167/168` million) or the independent-test evaluation block.
- Before interface parity or any optimizer update, create a revision-specific SHA-256 manifest covering C1 plant, rollout, policy, training/evaluator code, tests, this amendment, parent protocols, and current G0 evidence; verify train/evaluation disjointness and frozen profile fingerprints. Checkpoints and per-update summaries are atomic and carry run seed, input hashes, elapsed time, memory, and update count.
- Results of this amendment are train-only sanity evidence. Even a PASS does not qualify G1 on validation and does not authorize opening independent-test profiles. Supervisor approval remains pending.