# B4 Amendment 7 — post-hoc fallback after three class cross-tuning failures

**Date:** 2026-12-09
**Status:** Post-hoc author DRAFT, recorded after the three baseline-only design screens; supervisor confirmation is pending. This amendment is published before any fallback robust-PID tuning or one-use qualification.
**Parent:** B4.0, Amendments 1–6; design outcomes `H4_B4_STRUCTURAL_DESIGN_RESULTS.md`.
**Reason:** All three predeclared structural family iterations failed the 12-cell off-diagonal cross-tuning gate (`7/12`, `7/12`, `6/12`). The failed class-specific premise is not retained as a qualification condition.

This is explicitly a **post-hoc change of the scientific claim**, triggered by baseline-only outcomes before any CNN or learner result. The original B4 cross-tuning qualification and all three new design matrices remain unchanged and visible. The new bounded fallback question is whether a single nominal fixed PID and a single CMA-ES family-robust PID each remain at least 1.5 times worse in mean IAE than profile-retuned class experts on the specified synthetic family. Cross-tuning remains descriptive; this amendment does not claim each class requires a distinct PID. Class B remains a synthetic delay-dominant extension; class D remains synthetic unless a reproducible ODE oscillatory response is demonstrated. No physical calibration, real-equipment readiness, or supervisor approval is implied.

## 1. Frozen family and controllers

The family is the iteration-3 structural design from Amendment 6, without further range changes: A has `theta/T=0.01..0.04` subject to `0.5<=theta<=2`, B has `theta/T=3..6` subject to `2<=theta<=6` and `T=1..4`, C has `T2/T1=8..10` and `theta/T1=0.01..0.08` subject to `0.25<=theta<=1.5`, and D has `zeta=0.15..0.25`, `wn=0.2..0.8`, `K=0.5..2`. Each profile contains two channels of each class; Level 0 remains independent-channel only. Actuator limits remain `|u|<=1` and `|du|<=0.25`; sample interval is one tick; scenarios, setpoint excitation, and nonzero sensor-noise model remain as recorded in B4.0/Amendment 6.

Controllers are frozen as follows:

1. **Fixed PID:** existing B4 `frozen_nominal_params()` incremental PID gains, unchanged across profiles.
2. **Unified robust PID:** one common `(kp,ki,kd)` triplet applied to all eight channels, selected by CMA-ES on development data only. Log-gain bounds are `[log(0.01), log(12)]`, initial gains `(0.6,0.05,0.05)`, population 10, optimizer seed `88,950,001`, maximum 1,000 candidate evaluations. The objective is mean total IAE over 24 iteration-3 design profiles × S1–S5 plus `1e6` times the divergence fraction. Reused iteration-3 **profile** seeds are 6 profiles from each target-class block `88,600,000 + 100*j`; tuning uses a new paired sensor-seed start `88,900,000`.
3. **Retuned expert:** profile- and class-specific registered incremental PID rule, recomputed from that profile's class parameters; this is a model-informed reference, not a deployment controller.

The tuning result is frozen before qualification and records gains, optimizer/evaluation provenance, source hashes, profile fingerprints, actual evaluation count, and output SHA-256. No qualification profile or qualification sensor seed is used for robust-PID tuning.

## 2. One-use baseline qualification

The qualification has two independent, baseline-only components. Every profile is a statistical cluster; the five scenarios/noise realizations are paired repeats within that profile. For every comparison, use the ratio of mean profile-level total IAE, with a one-sided 95% profile-cluster bootstrap lower confidence bound using 10,000 resamples. Do not use the mean of per-profile ratios.

### General family gates

Use 60 fresh profiles, seeds `89,000,000..89,000,059`, with paired sensor-seed start `89,010,000` across S1–S5. Compare each fixed controller with the same profile-retuned expert. The fallback baseline qualification passes only if:

- lower one-sided 95% bound of `mean(IAE_fixed_PID)/mean(IAE_retuned_expert) >= 1.5`;
- lower one-sided 95% bound of `mean(IAE_unified_robust_PID)/mean(IAE_retuned_expert) >= 1.5`;
- zero non-finite output or divergence from the retuned expert across all qualification profiles.

Report point estimates, lower bounds, mean IAE, per-profile outcomes, and divergence counts for fixed PID, unified robust PID, and retuned expert. A fixed/robust PID divergence is reported separately and is not hidden; it does not substitute for either ratio gate.

### Descriptive cross-tuning matrix

Use 40 fresh profiles per target class (160 total), with profile starts `89,100,000 + 100*j` and paired sensor-seed starts `89,200,000 + 10,000*j`, where `j=0..3` follows class order. Recompute the same 4×4 class-specialist matrix with iteration-3 representative class-expert gains, paired against target-class retuned experts. Report ratio-of-means, one-sided 95% cluster-bootstrap lower bound, source/expert divergences, and the A/C/D submatrix. These cells are **descriptive only** and cannot change the path-2 family decision.

Bootstrap seed `89,240,001` is reserved for the fixed/retuned family ratio; seeds `89,240,002` for robust/retuned and `89,240,011..89,240,026` for cross cells in target-major/source-minor order. All qualification seed blocks are one-use; no redraw, replacement profile, or second qualification is permitted after a defined result.

## 3. Decision and stop rules

- A baseline fallback `PASS` requires both general lower-bound ratios `>=1.5` and zero expert divergence. The report still says cross-tuning is `FAIL` under its original three design runs and `DESCRIPTIVE_ONLY` in this qualification.
- Any defined failure is the final path-2 result for this family. Do not widen ranges, retune experts, reopen qualification seeds, or start a learner in this amendment.
- Whether the baseline path-2 gate passes or fails, stop after publishing the result. CNN sanity/training, Level 1/2 transfer, control/final, `N=300`, and production weights remain outside scope and require a new explicit decision/protocol.
- The three B4 structural design outputs and the prior B4 cross-tuning qualification remain separate historical records. This post-hoc amendment must not be described as a preregistered test of the failed class-specific hypothesis.
- The claim remains limited to the defined synthetic Level-0 family. Full ODE, CUDA GPU, real data, real equipment, and industrial readiness are not evaluated here.

## 4. Frozen implementation and publication

The exact path-2 tuner, qualification evaluator, generators, and tests are committed with this amendment. Record SHA-256 values for this document and every source below; publish this commit and unique immutable tag `prereg-B4-path2-20261209` before robust-PID tuning or opening qualification seeds. Any code, profile, metric, or seed change requires a new amendment/tag before those runs.

| File | SHA-256 |
|---|---|
| `h4_b4_structural_fallback.py` | `E46EC644690E8FF1F0E6691FF9D432494C3E2A5AC93853657BDB1A90E35254AE` |
| `h4_b4_structural_design.py` | `257842971DA30E5190CF91E95EE416B544D2021CFABB2F5D4AFE818EB286A700` |
| `tools/tune_b4_structural_robust_pid.py` | `C2A339504EB1C60CAEFAAD3DC133DC6FE7AD5F3B315A555EFF9E916B6B12E41A` |
| `tools/qualify_b4_structural_fallback.py` | `2BB9FEEA0230D807F3B3A648DC53998AD775D435FCC241E65F062204C1E8C602` |
| `ensemble/acceptance/test_h4_b4_structural_fallback.py` | `F40F9A3B9888DE89924CDD5DD46DE8D0E879AD3BA160044572E4FCE87B21C018` |
| `plant_reduced_b4.py` | `E257BCD8A2598EBEBACB5F3791FCEAC337FDE00F5D7954600CA59DFE370828DB` |
| `h4_b4_rollouts.py` | `426D32974B595B287A0EACA16E89574BFC100D4DC5BC57C7E4D65A76CE064447` |
| `h4_b4_experts.py` | `ECA0B62945D84B68515719FB08B67ABB1FD832799CE4290411CFDC776FF42AE8` |