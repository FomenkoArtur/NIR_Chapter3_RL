# C1 G1 learner safety-loss amendment 4

**Дата:** 2026-12-09  
**Статус:** авторский DRAFT, зафиксирован после baseline-only screen, до любого CNN optimizer update; согласование научного руководителя ожидается.  
**Supersedes:** только training-loss paragraph of `PREREGISTRATION_C1_AMENDMENT_3.md`; G0/G1/G2 thresholds, plant family, seeds, architecture, optimizer/update budget and stop rules are unchanged.

## Baseline-only motivation

The G1 baseline-only train screen ran before any CNN output. On the first eight preselected hard profiles, the fixed PID had S4 `FA=0`; the switch-aware profile-tuned PID examples were `0.0370–0.1526`, above the registered absolute S4 target `0.02`. This is evidence that plain action imitation could copy noisy expert actions in an otherwise quiet scenario. It is not a CNN result and does not change profile selection or the G0 ratio gate.

## Pre-registered S4 action loss

- Add `quiet_mask[t,i] = 1` only when the registered scenario is S4 and the measured normalized error satisfies `|e[t,i]|<=0.03`; all other samples have mask zero.
- Let the policy action be normalized `r_i∈[-1,1]`, `delta_i=DU_MAX*r_i`, and `u_next_i=u_applied_i+delta_i`. Add
  `L_FA = mean( quiet_mask * ReLU(|u_next|-0.10)^2 / 0.10^2 )`.
- The fixed multitask loss is `L = 1.0*L_action + 0.10*L_parameter + 0.10*L_class + 1.0*L_FA`. No other reward/loss coefficient is tuned on validation or CNN results. All other stages and update counts remain those in Amendment 3.
- `L_FA` is a training regularizer, not a replacement for observed S4 `FA`; report measured `FA` and apply the unchanged `FA<=0.02` profile gate at the registered G2 stage. G1 closure thresholds remain `0.90/0.70/0.90`.

## Provenance and stop rule

- The G1 train-profile screen and PID parity outputs remain baseline-only evidence and are not rewritten. Freeze this amendment, updated C1 source/tests and both outputs under a new create-only G1 revision-2 SHA-256 manifest before any learner update; keep the revision-1 manifest/registry as history.
- If this regularizer causes the registered G1 overfit/family/DAgger gates to fail, stop the chain. Do not remove the FA penalty, alter its weight, change the G1 thresholds, or open validation/independent-test to repair it without a new pre-run amendment.