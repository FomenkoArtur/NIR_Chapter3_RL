# B4 Amendment 4 — exact baseline laws and qualification run manifest

**Date:** 2026-12-09
**Status:** Author DRAFT, recorded before expert tuning or baseline qualification; supervisor confirmation is pending.
**Parent:** B4.0 and Amendments 1–3.
**Scope:** Freeze class-expert equations, nominal/robust/RLS baseline procedures, and the one-use baseline qualification manifest. No B4 baseline or learner outcome was inspected when preparing this amendment.

## Incremental expert laws

All experts use normalized error `e=measured−setpoint`, `Ts=1`, request-only incremental output, and no internal command clipping/slew. The environment alone applies `|u|<=1` and `|du|<=0.25`. Expert deadband is zero; the same measurement/noise and actuator path is used for every comparator.

- **A/B SIMC PI:** let `tau=T`, `lambda=max(0.20*tau,theta)`, `Kc=clip(tau/(K*(lambda+theta)),0.01,12)`, `Ti=min(tau,4*(lambda+theta))`, `kp=Kc`, `ki=Kc/max(Ti,1e-8)`, `kd=0`.
- **C SIMC PID:** let `tau=T1+T2`, `lambda=max(0.20*tau,theta)`, `Kc=clip(tau/(K*(lambda+theta)),0.01,12)`, `Ti=min(tau,4*(lambda+theta))`, `Td=T1*T2/max(T1+T2,1e-8)`, `kp=Kc`, `ki=Kc/max(Ti,1e-8)`, `kd=Kc*Td`.
- **D damped PID:** choose target poles `wn_c=1.5*wn` and `zeta_c=max(0.70,zeta)`; `kp=clip((wn_c^2-wn^2)/(K*wn^2),0.01,12)`, `kd=clip((2*zeta_c*wn_c-2*zeta*wn)/(K*wn^2),0,12)`, `ki=clip(0.02*kp*wn,0,12)`. D is synthetic as recorded in Amendment 3.
- In all cases the unsaturated request increment is `du=kp*(e_t−e_(t−1))+ki*e_t+kd*(e_t−2e_(t−1)+e_(t−2))`; a PI expert sets `kd=0`. Only error history is controller state; there is no hidden integral state or anti-windup memory.

For all B4 FA reports, a channel/tick is an eligible quiet exposure when that channel has no injected disturbance and the reference has not changed in the previous 10 ticks. The false-action numerator is the number of eligible exposure ticks with `|e_true|<=0.02` and `|u_applied|>0.10`; the denominator is all eligible quiet-exposure ticks. This excludes legitimate setpoint tracking from a false alarm while preserving noisy steady-state actuation as a false-action event. `FA<=0.02` is the B4 profile-gate threshold; it does not change any earlier project gate.

## Baseline controllers

1. **Fixed nominal PID:** compute the class laws once on the frozen nominal physical channel map `B,C,D,B,C,D,A,A`, using geometric midpoints for positive intervals, arithmetic midpoints for `theta/zeta/T2:T1`, then freeze the eight channel gains for every sampled profile.
2. **Retuned class expert:** apply the registered class formula to each profile's current class/parameters; this is the model-informed performance reference.
3. **Unified robust PID:** one shared `(kp,ki,kd)` triplet for all eight channels, tuned only on 24 design profiles and S1–S5 with seed `80,000,001`; CMA-ES in log-gain space, bounds `[0.01,12]` per gain, initial `[0.6,0.05,0.05]`, initial sigma `0.5`, population `10`, `maxiter=100` (at most 1,000 objective evaluations), objective equal mean episode IAE plus `1e6` for divergence. Freeze gains before qualification.
4. **RLS-PID:** start from the fixed nominal gains; forgetting factor `0.99`, gain-scale bounds `[0.5,2.0]`, initial covariance `100`, adaptation deadband `0.02`, minimum excitation `0.02`. Per channel, estimate `e[t]=a*e[t−1]+b*u[t−1]`; reference `(a,b)` uses nominal class parameters with `T_eff=T` for A/B, `T_eff=T1+T2` for C, and `T_eff=1/max(2*zeta*wn,1e-8)` for D, `a=exp(-1/T_eff)`, `b=-K*(1-a)`. Scale all three base gains by the clipped absolute nominal/estimated `b` ratio only when `b` has the nominal sign and magnitude at least 10% of nominal. RLS tuning is not performed on qualification/final outcomes.

## Qualification-only seeds and metrics

- The mixed-family qualification uses 60 independent profiles from the one-use block. Each profile runs S1–S5 once, with paired profile/scenario sensor noise across all controllers; profile, disturbance, and sensor streams use distinct deterministic sub-seeds. The family statistic is the ratio of mean `IAE_fixed_PID / IAE_retuned_expert`; bootstrap profiles as clusters with 10,000 resamples. Require its one-sided 95% lower bound `>=1.5` and zero expert divergence.
- The cross-tuning matrix uses 40 independent profile clusters for each target class, each containing two target-class channels, across the five registered scenarios. The same 40 target profiles/noise are evaluated by each of the four class-tuned controllers. Every off-diagonal cell requires a one-sided 95% profile-cluster-bootstrap lower bound of `mean(IAE_controller_i_on_class_j)/mean(IAE_expert_j) >=1.5`. Diagonal cells are parity/quality references, not cross-tuning gates.
- The qualification block allocation is disjoint: mixed-profile parameter seeds `81,000,000..81,000,059`; cross-profile parameter seeds `81,100,000..81,100,159`; mixed sensor seeds `81,200,000..81,200,299`; cross sensor seeds `81,300,000..81,300,799`; disturbance/noise streams are deterministically spawned from those profile/scenario seeds. No seed is reused in another split.
- Report fixed, retuned expert, robust PID, and RLS-PID metrics side by side. The two latter comparators do not alter the family qualification criterion. Also report paired baseline results with and without the B-channel pair; this is diagnostic only and cannot rescue a failed B cross-tuning gate.
- If any B off-diagonal cross-tuning cell fails, mark B `EXCLUDED_BY_REGISTERED_BASELINE_RULE`, publish the full matrix and with/without-B baseline summaries, and stop the registered four-class learner gate. No B range is retuned from these outcomes. A reduced A/C/D learner study requires a separate preregistration amendment.

The source ranges, baseline laws, profile generator, tuning provenance, and this amendment's SHA-256 must be committed/pushed/tagged before the qualification run. Control/final, learner training, Level-1/2, and `N=300` remain closed until the existing ordered sanity and candidate-freeze rules permit them.