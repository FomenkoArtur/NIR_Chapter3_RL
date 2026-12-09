# B4 Amendment 6 — structural class redesign after baseline cross-tuning failure

**Date:** 2026-12-09
**Status:** Author DRAFT, recorded after the original B4 cross-tuning failure and before the new design rollouts; supervisor confirmation is pending.
**Parent:** B4.0 and Amendments 1–5; published baseline failure `b4-baseline-qualification-fail` (`23c978b`).
**Purpose:** Baseline-only redesign of the synthetic Level-0 family. No CNN, learner, control/final, Level-1/2 transfer, or `N=300` result has been inspected for this amendment.

This amendment explicitly records the original family cross-tuning failure as historical and unchanged. The diagnosis found four failing directed cells (`D→A`, `B→C`, `B→D`, `C→D`); after removing synthetic class B, `D→A` and `C→D` still fail. The old qualification ranges were materially different from B4's initial priors: class A covered `theta/T` as high as about 52, while class C's `T2/T1` reached only about 1.93. Consequently, the earlier result does not test the structurally separated class definitions below. The per-profile correlations in the diagnosis are descriptive and are not treated as causal evidence.

## 1. Scope and preserved history

- The old B4 baseline cross-tuning outcome remains `FAIL`; it is not overwritten, relabeled, or pooled with the new design results.
- Class B is a **synthetic delay-dominant extension**, not an ODE-identified class. The ODE fit's `T=120` boundary result is a window-limited slow/quasi-integrating diagnostic, not an accepted finite parameter estimate.
- Class D is also a synthetic extension unless a reproducible oscillatory response is demonstrated in the full ODE. Class A/C source fits and all ranges remain model-to-model estimates/design assumptions, not physical calibration; the dimensionless structural limits below are author-selected synthetic design bounds.
- Design outcomes use only the declared design seed blocks and baseline controllers. The CNN is not used to select, tune, or exclude a range.

## 2. Structural class definitions and fixed iteration sequence

All three candidate iterations are frozen before the first design rollout. The next iteration is used only if the previous one fails the off-diagonal cross-tuning screen. Stop at the first iteration that passes all 12 off-diagonal cells; do not cherry-pick or revisit a prior range. Each object contains two channels per class, with class assignment deterministically permuted from its profile seed. The Level-0 channels are independent and use the registered actuator, reference, noise, and S1–S5 implementation. Class-specific experts continue to use the B4 incremental class rules; class B uses SIMC/IMC PI with its low-gain delay-dominant parameters, class C the registered second-order PID rule, and class D the registered damped PID rule.

| Class | Frozen structural condition in every iteration | Iteration 1 | Iteration 2 | Iteration 3 |
|---|---|---|---|---|
| A — lag-dominant first order | `theta/T <= 0.10`; `T=8..40`, `K=0.5..3` | `theta/T=0.01..0.10` | `0.01..0.06` | `0.01..0.04` |
| B — delay-dominant first order, synthetic | `theta/T >= 1.5`; `theta=2..6`, `T=1..4`, `K=0.5..2`; sample only feasible combinations | ratio `1.5..6` | `2..6` | `3..6` |
| C — two aperiodic lags | `T2/T1=4..10`; `theta/T1 <= 0.20`; `T1=2..12`, `K=0.5..2` | ratio `4..10`, delay ratio `0.02..0.20` | ratio `6..10`, delay ratio `0.01..0.12` | ratio `8..10`, delay ratio `0.01..0.08` |
| D — damped oscillatory, synthetic if ODE response is not oscillatory | `zeta <= 0.40`; `wn=0.2..0.8`, `K=0.5..2` | `zeta=0.15..0.40` | `0.15..0.32` | `0.15..0.25` |

For A, sampling is conditional on `0.5<=theta<=2` and its stated ratio band; for B, `T` and `theta` are sampled only where `theta/T` meets the iteration lower bound and `2<=theta<=6`; for C, sampling is conditional on the implementation bounds `0.25<=theta<=1.5` and its stated ratio band. These are preregistered conditional distributions, not post-result exclusions. A and B have disjoint `theta/T` supports; C's pole-separation ratio is at least four; D is distinguished by low damping. All sampled profiles are validated against the reduced-model parameter bounds before rollout. If the registered constraints cannot be represented by the model implementation, stop before evaluating that iteration and publish a software correction/amendment first.

## 3. Design-only qualification metric and decision rule

For each target class, use 40 independent mixed eight-channel profiles (two channels/class) and paired S1–S5 noise/scenario streams across all four class-specialist controllers and the target's matched class-rule expert. The directed cell `i→j` is the ratio of mean target-channel IAE from the class-`i` controller on target class `j` to mean target-channel IAE from the retuned class-`j` expert. Compute a one-sided 95% profile-cluster bootstrap lower bound with 10,000 resamples. Diagonal cells are descriptive matched references, not cross-tuning gates.

- `PASS` for the structural cross-tuning gate requires all 12 off-diagonal lower bounds `>=1.5` and zero expert divergence.
- `FAIL` is any defined off-diagonal lower bound `<1.5`, any non-finite result, or any expert divergence. Do not repair a failed class by looking at learner outcomes.
- A design iteration is exploratory only. Even if it passes, it is not the final qualification; it permits exactly one independent baseline qualification on the fresh seed block in Section 4.
- If iterations 1–3 all fail, the pairwise class claim is abandoned. Only then may a separate, explicitly **post-hoc** Amendment 7 be prepared for the fallback claim: the cross-tuning matrix becomes descriptive; the one-use qualification requires the existing fixed-PID/retuned-expert lower 95% ratio-of-means bound `>=1.5`, zero retuned-expert divergence, and a single CMA-ES family-robust PID / retuned-expert lower bound `>=1.5`. Robust-PID tuning uses design data only and at most 1,000 objective evaluations. Amendment 7 and its hash/tag must be published before the qualification block is opened. No new qualification block is permitted if this fallback fails.

## 4. Disjoint seeds and one-use qualification

Each design iteration has exactly 40 profile clusters per target class, five scenarios, and separate parameter/profile, sensor, and bootstrap RNG roles. Profile, sensor, and bootstrap seed blocks are disjoint across roles and iterations.

| Design iteration | Profile seed starts (target class `j`: start + `100*j`) | Sensor seed starts (target class `j`: start + `10,000*j`) | Bootstrap seed start |
|---|---:|---:|---:|
| 1 | `88,000,000` | `88,100,000` | `88,200,000` |
| 2 | `88,300,000` | `88,400,000` | `88,500,000` |
| 3 | `88,600,000` | `88,700,000` | `88,800,000` |

Profile draws are `0..39` within each target-class start; sensor draws are the 40 profiles × five scenarios in profile-major/scenario-minor order; bootstrap uses cell indices `0..15` in target-major/source-minor order. No design seed is a qualification, train, validation, control, final, or SPC seed.

The one-use fresh qualification block is reserved and must not be used by design work:

- Overall fixed-PID family qualification: 60 profiles `89,000,000..89,000,059`; five paired scenario sensor seeds `89,010,000..89,010,299`.
- Cross-tuning: 40 profiles per target class beginning `89,100,000 + 100*j`; paired sensor seeds begin `89,200,000 + 10,000*j`; each target's 40 profiles are reused across source controllers only.
- Bootstrap seeds: `89,240,001` for the family ratio and `89,240,011..89,240,026` for cross cells in target-major/source-minor order.
- The qualification is opened once only after the selected family, expert rules, fixed PID source, evaluator, code, and protocol are frozen and published. A defined qualification failure ends this family line; it does not authorize another range iteration or reuse of seeds.

Every profile stores class assignment, parameters, profile fingerprint, seed, scenario, sensor seed, code/config/protocol hashes, and outcome. Reports show all 16 cells, mark the 12 diagonal entries as references, and show the A/C/D six-cell off-diagonal submatrix separately. The three design iterations and every failed result are retained.

## 5. Stop rules and exclusions

- Before any design iteration, publish this amendment, the generator/evaluator/tests, their source hashes, and a unique immutable `prereg-B4-structural-20261209` tag. Record this amendment's SHA-256. Qualification also requires a published pre-run tag/hash; fallback qualification additionally requires Amendment 7.
- Run only one predeclared design iteration at a time; stop when the 12-cell gate passes or after iteration 3. Do not change class ranges, experts, scenarios, actuator limits, or threshold `1.5` after seeing a design result.
- Do not run CNN parity/sanity/training, Level 1, Level 2 transfer, control/final, `N=300`, or production-checkpoint changes in this amendment.
- All results are baseline-only and synthetic. DRAFT status remains until supervisor confirmation; no physical-equipment, CUDA, or industrial-readiness claim follows from these tests.

## 6. Pre-run source hashes

These source hashes identify the implementation frozen for the design-only iterations. Any change requires a new amendment and tag before another scientific run.

| File | SHA-256 |
|---|---|
| `h4_b4_structural_design.py` | `257842971DA30E5190CF91E95EE416B544D2021CFABB2F5D4AFE818EB286A700` |
| `tools/design_b4_cross_tuning.py` | `221518BDC104095FEE4054C24B06322454C75ADF9F558812FFFD8628EA5AC1B2` |
| `ensemble/acceptance/test_h4_b4_structural_design.py` | `C6F729F7BA5B7324C1C7259E64FEB591E0D527DD7DE00BBA88E17F37E8135350` |
| `plant_reduced_b4.py` | `E257BCD8A2598EBEBACB5F3791FCEAC337FDE00F5D7954600CA59DFE370828DB` |
| `h4_b4_experts.py` | `ECA0B62945D84B68515719FB08B67ABB1FD832799CE4290411CFDC776FF42AE8` |
| `h4_b4_rollouts.py` | `426D32974B595B287A0EACA16E89574BFC100D4DC5BC57C7E4D65A76CE064447` |