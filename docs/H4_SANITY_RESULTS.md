# H4 B1 learning-sanity results and family qualification

## Current protocol status

- The results in the historical section below were generated under an earlier FOPDT family/reference definition. They are retained as diagnostics, not reused as outcomes for the expanded family and not evidence that the new closure gates are defined.
- The active author-DRAFT protocol is [`PREREGISTRATION_B1_SANITY_AMENDMENT_20261207B.md`](PREREGISTRATION_B1_SANITY_AMENDMENT_20261207B.md), SHA-256 `4275f73ccddce1cdce13f0e6f4c607a101e2c6e369c76d99ab463909d5daa8d5`. B2 only changes the same-level execution order after an undefined overfit; it does not change the v1 criteria or thresholds.
- The level-0 family qualified again on fresh B2 seeds, but the B2 single-profile gate is a defined FAIL. The strict ladder stopped before family/DAgger and before level 1/2. No main H4 budget, control/final access, or `N=300` certification has occurred.

## B3 reduced-model study (separate from B1/B2)

B3 preserves the full ODE as Level 2 and uses a reduced model derived from its synthetic step responses. The incremental PI expert has no hidden integral accumulator; the environment applies the same magnitude and slew limits to both expert and policy requests. Deterministic parity tests cover both command requests and applied outputs under saturation.

The initial B3 range at seed `64,700,000` failed the registered ratio lower-bound criterion (`1.4922`); its single registered 2× expansion at seed `64,800,000` passed (`1.6353`, no expert divergence). A later seed block `64,900,000` was an exploratory requalification diagnostic: fixed/expert mean IAE `92.5107/58.2694`, point ratio `1.5876`, one-sided lower 95% bound `1.4136`, expert divergence `0/60`. These results remain separate; `64,900,000` is design-only. After the source-relative family and Amendment 2 were frozen and tag `prereg-B3` was pushed, the one-use baseline qualification on fresh seed `65,000,000` **PASSED**: fixed/expert mean IAE `135.7394/56.4708`, ratio `2.4037`, one-sided lower 95% bound `1.8889`, divergence `0/60` for both. The machine-readable result is [`../diagnostics/h4_b3_reduced_family_qualification_B3_20261207_run1.json`](../diagnostics/h4_b3_reduced_family_qualification_B3_20261207_run1.json); details are in [`H4_B3_FAMILY_QUALIFICATION_RESULT.md`](H4_B3_FAMILY_QUALIFICATION_RESULT.md). This qualifies only the synthetic baseline family. The subsequent level-0 learner sanity stopped at a defined privileged-overfit **FAIL**; family and DAgger were **NOT RUN** under the frozen stop rule. No main budget, Level-2 transfer, control/final, or `N=300` was run. Supervisor confirmation is pending.

### B3 level-0 sanity — amendment and result

- Protocol amendment: [`PREREGISTRATION_B3_AMENDMENT_3_SANITY.md`](PREREGISTRATION_B3_AMENDMENT_3_SANITY.md), authored `2026-12-08`, supervisor confirmation pending; SHA-256 `9AF562B4EA042BD35BE814B55DE500081EC034A594F7646DA8F0641EF1E4A56F`. It froze the unchanged thresholds (`0.90/0.70/0.90`), one-run budgets (`160/100/10` epochs/rounds), exact stop rule, source hashes and disjoint seed streams before parity and learner fitting. The family protocol tag `prereg-B3` resolves to `6880c56c4fd0c4874f4beac01e323cd3f052a2a4`; the pre-run source base was `7da85f1b9fbd02b6e84b3e6d946006699fe68193`. Qualification input SHA-256 remains `B3BB3226DE73BFBC4875153037760222A47DD37449FF0CD06A039BFA799EA76C`.
- **Publication timing:** Amendment 3 and the first learner run are being published after the run. The amendment SHA-256 above was recorded locally before parity/learner execution, but its first public Git publication is post-run; it is not represented as a publicly timestamped pre-run registration.
- Delay-floor sensitivity is documented separately in [`H4_B3_FAMILY_DESIGN_SCREEN.md`](H4_B3_FAMILY_DESIGN_SCREEN.md): at synthetic floors `0/0.25/0.5` ticks, design-only IAE ratios were `2.014/2.229/2.536` and new reserve-crossing fractions were `42.80%/48.05%/69.35%`. Thus the chosen `0.25` floor is consequential to the 30–50% design target; it remains explicitly synthetic. `rho=0.99` is diagnostic only, never an acceptance gate.
- Exact expert-parity and setpoint-excitation regressions: **PASS before learner fitting**, as recorded before the run. The deterministic PI interface matched requests and IAE within `1e-6`, applied commands within `1e-12` with amplitude/slew limits active. Recheck after the run: **3 passed in 1.56 s** for exact parity and excitation regressions.
- The single-profile privileged overfit used one `S1` training profile with setpoint excitation, 160 epochs, training profile/disturbance/sensor seeds `66,000,000 / 66,000,101 / 66,000,201`, and model seed `66,000,010`. Evaluation reused only that profile/disturbance by design and used 20 disjoint sensor seeds `66,710,000–66,710,019`; all root seeds are outside the qualification/train/validation/final blocks. The thresholded closure is defined but **FAIL**:

| Metric | Level-0 privileged overfit |
|---|---:|
| `IAE_zero` | `287.0370` |
| `IAE_fixed_PI` | `197.2524` |
| `IAE_expert` | `149.6297` |
| `IAE_policy` | `1174.1192` |
| Closure numerator `IAE_zero − IAE_policy` | `−887.0822` |
| Closure denominator `IAE_zero − IAE_expert` | `+137.4073` |
| Closure / gate (`≥0.90`) | `−6.4559` / **FAIL** |
| Policy divergence | `0/20` |

The policy's IAE was worse than both zero action and the expert, despite no divergence. The result is a defined failure of this preregistered overfit run, not a failure of family transfer or DAgger, which were not reached. Amendment 3 itself authorized no retry; the later A4 author-DRAFT explicitly authorized one bounded retry, reported below.

### Attempt-1 procedure diagnosis (non-confirmatory)

The separate [`H4_B3_OVERFIT_DIAGNOSIS.md`](H4_B3_OVERFIT_DIAGNOSIS.md) and [`diagnostic JSON`](../diagnostics/h4_b3_overfit_diagnostic_20261208_replay.json) compare ridge and BC-only CNN fit on the same one-profile expert data. Ridge reached held-out noise-trajectory `R²=0.97998`, while the 160-update CNN reached `R²=0.74848`; its deterministic IAE was `1249.87` versus expert `149.63`, and one stochastic sample per evaluation seed yielded `1799.61`. The replay confirms attempt 1 had no PPO phase and used deterministic scoring. It reuses attempt-1 sensor seeds, is diagnostic only, and does not change the recorded `closure=−6.4559` FAIL or the unchanged family/gates.

### A4: single attempt-2 retry — defined FAIL

The author-DRAFT [`PREREGISTRATION_B3_AMENDMENT_4_OVERFIT.md`](PREREGISTRATION_B3_AMENDMENT_4_OVERFIT.md) (SHA-256 `8C3667407875D40FDEB4C2233DD3FBB3B1D7DE10DDFF4342CA28990CFA584F5E`) was published before the retry under tag `prereg-B3-A4-overfit`, commit `dbf0fae06432db3cff081f5a8f6da2015210b42a`. It preserved the one-profile level-0 task and `0.90` closure gate, disabled PPO, trained against environment-applied incremental actions, and froze train/validation/evaluation sensor-seed blocks. The selected checkpoint was the validation minimum at update `470`; training stopped after `570` updates and ten stale validation checks.

| Metric | A4 attempt 2 |
|---|---:|
| `IAE_zero` (20 paired evaluation seeds) | `287.0370` |
| `IAE_expert` | `149.6702` |
| `IAE_policy` (deterministic mean) | `377.5099` |
| Closure numerator `IAE_zero − IAE_policy` | `−90.4729` |
| Closure denominator `IAE_zero − IAE_expert` | `+137.3668` |
| Closure / gate (`≥0.90`) | `−0.6586` / **FAIL** |
| Policy divergence / `FA` | `0/20` / `0` |
| Best validation applied-action MSE | `0.005620` at update `470` |

This is the single authorized retry and the second defined overfit FAIL; the closure numerator is negative, so the policy was worse than zero action as well as the expert. **Stop this B3 learner line; no third attempt.** Family/DAgger, Level 1/2, main training, full-ODE transfer, control/final, and `N=300` remain **NOT RUN / BLOCKED**. The production `controller_rl.pt` SHA-256 remained `DC5992A20417295576046E8B46DAEB4A3261279C508B8403A2BA00628560DFC2`; the attempt-2 `.pt` checkpoint remains local and is not included in Git. Machine-readable result: [`../diagnostics/h4_b3_overfit_attempt2_20261208.json`](../diagnostics/h4_b3_overfit_attempt2_20261208.json), SHA-256 `87624CFD01AEFFDC1BEE073189AC49F7FC3B4285BD31F25D87C6226762E1A580`.

#### Parameter identifiability — privileged-policy validation only

The history-based signature estimates were evaluated on 8 validation profiles (`S1`–`S5`, with the registered repeats), 1,112 correlated transitions, using separate profile/disturbance/sensor seeds `66,800,000 / 66,801,000 / 66,802,000`. They are descriptive and have no independent-transition confidence intervals.

| Target | Pooled R² | Pooled RMSE | Channel-wise R² (`x1`…`x8`) |
|---|---:|---:|---|
| `K` | `0.012` | `9.761` | `−0.657, −1.497, −0.920, −2.243, −0.075, −3.066, −0.448, −0.041` |
| `T1` | `0.365` | `3.622` | `undefined, −2.562, −1.045, undefined, −0.320, −1.592, −0.885, −0.923` |
| `T2` | `0.971` | `8.515` | `undefined, −1.476, −1.024, undefined, −0.593, −0.732, −1.755, −0.813` |
| `theta` | `0.242` | `2.385` | `−370.210, −5.407, −112.076, −47.438, −1.192, −3055.120, −68.783, −0.175` |

For `T1/T2`, channel-wise R² is undefined on `x1/x4` because validation targets have no variation there (the `T2` target is at the identification boundary); pooled R² therefore must not be interpreted as successful per-channel recovery. The finite-sample result suggests weak history-based recovery in this diagnostic, especially for `theta`, but does not prove structural non-identifiability.

| Subsequent gate / model role | Status |
|---|---|
| Privileged family (`8` validation profiles, threshold `≥0.70`) | **NOT RUN** — stopped after defined overfit FAIL |
| Adapted/DAgger policy (`10` rounds, retention `≥0.90`) | **NOT RUN** — no adapted policy exists; adapted-policy parameter recovery is unavailable |
| Level 1/2, main training, full-ODE transfer, control/final, `N=300` | **NOT RUN / BLOCKED** |

Machine-readable run and full provenance: [`../diagnostics/h4_b3_learning_sanity_20261208_level_0.json`](../diagnostics/h4_b3_learning_sanity_20261208_level_0.json), SHA-256 `848754C36BFDEABF65B5D728E5617FFC38C46B1729D82F5BCAD152C29F1E8004`. Production weights were not changed; `controller_rl.pt` SHA-256 remains `DC5992A20417295576046E8B46DAEB4A3261279C508B8403A2BA00628560DFC2`.

## V1 baseline and sanity results (historical before B2 rerun)

### Level-0 family qualification

`diagnostics/h4_family_qualification_b1_sanity_20261207_level_0.json` contains the complete 120-profile table (`40` independent profiles per `S1/S2/S3`, each evaluated on 4 paired sensor seeds). No network was loaded or evaluated.

| Metric | Result |
|---|---:|
| Fixed nominal PI mean IAE | `45.5842` |
| Profile-specific SIMC PI mean IAE | `21.0374` |
| Ratio of means, fixed PI / expert | `2.1668` |
| Absolute gap, fixed PI − expert | `24.5468` |
| Clustered two-sided 95% CI, absolute gap | `[19.6074, 29.8557]` |
| One-sided 95% lower bound, absolute gap | `20.2637` |
| Clustered two-sided 95% CI, ratio | `[1.9306, 2.4221]` |
| One-sided 95% lower bound, ratio | `1.9637` |
| Fixed PI divergent profiles | `0/120` |
| Expert divergent profiles | `0/120` |
| Qualification | **PASS** |

Both pre-registered conditions pass using baseline data only. This qualifies the level-0 family and permits the separately budgeted level-0 learning sanity; it does not establish that the CNN passes any gate.

### Level-0 parameter recovery

`diagnostics/h4_parameter_identifiability_b1_sanity_20261207_level_0.json` uses 240 independent validation profiles, a `±0.12` multichannel PRBS held 4 ticks, measured 32-tick `(N,u)` windows, sensor noise/quantization, and a fixed ridge `alpha=10` with profile-level 75/25 split.

| Parameter target | Mean held-out R² across channels | Channel R² range | Interpretation |
|---|---:|---:|---|
| `K` | `−1.4447` | `[−2.1809, −0.9908]` | Not recovered by this linear ridge/window diagnostic |
| `tau` | `−1.4005` | `[−1.8435, −0.8366]` | Not recovered by this linear ridge/window diagnostic |
| `theta` | `−1.2255` | `[−1.6038, −0.8830]` | Not recovered by this linear ridge/window diagnostic |

All 24 channel/parameter R² values are below zero. This finite-sample linear result is not proof of structural non-identifiability and is not the reason the sanity ladder stopped; channel-wise RMSE/MAE are in the JSON report.

### Level-0 learning sanity on the newly qualified family

The single-profile privileged overfit was run only after the level-0 baseline qualification passed. It used the same training physical profile/disturbance with 20 sensor-noise seeds not used in training (`65_410_000`–`65_410_019`). Full per-seed numerator/denominator values and the collector provenance are in [`diagnostics/h4_learning_sanity_b1_20261207/level_0.json`](../diagnostics/h4_learning_sanity_b1_20261207/level_0.json).

| Metric | Mean IAE / result |
|---|---:|
| No action (`IAE_zero`) | `36.5055` |
| Fixed nominal PI | `61.9975` |
| Profile SIMC expert | `36.9594` |
| Privileged CNN | `159.2845` |
| `IAE_network / IAE_expert` (reference only) | `4.3098` |
| Closure numerator `IAE_zero − IAE_network` | `−122.7790` |
| Closure denominator `IAE_zero − IAE_expert` | `−0.4538` |
| Single-profile closure | **UNDEFINED** (non-positive denominator) |
| Policy divergence | `0/20` noise-seed episodes |
| Family/DAgger sanity | **NOT RUN** (sequential stop) |

The family-wide fixed-PI/expert qualification passed, but this selected overfit profile had no positive `zero action − expert` reference gap. Therefore the unchanged `0.90` overfit threshold was `UNDEFINED` in V1. This was not a formal gate failure, and it is superseded by the B2 same-level-completion amendment below.

## B2 level-0 rerun under fresh seeds

Amendment SHA-256: `4275f73ccddce1cdce13f0e6f4c607a101e2c6e369c76d99ab463909d5daa8d5`. Full source hashes are in [`PREREGISTRATION_B1_SANITY_AMENDMENT_20261207B.md`](PREREGISTRATION_B1_SANITY_AMENDMENT_20261207B.md). Results: qualification [`diagnostics/h4_family_qualification_b1_sanity_20261207b_level_0.json`](../diagnostics/h4_family_qualification_b1_sanity_20261207b_level_0.json), parameter recovery [`diagnostics/h4_parameter_identifiability_b1_sanity_20261207b_level_0.json`](../diagnostics/h4_parameter_identifiability_b1_sanity_20261207b_level_0.json), and sanity [`diagnostics/h4_learning_sanity_b1_20261207b/level_0.json`](../diagnostics/h4_learning_sanity_b1_20261207b/level_0.json).

### Baseline-only family qualification

No CNN was loaded for this qualification. The family contains 120 independent profile clusters (`40` per `S1/S2/S3`) and 4 paired noise seeds per profile.

| Metric | B2 result |
|---|---:|
| Fixed nominal PI mean IAE | `48.1483` |
| Profile SIMC expert mean IAE | `20.4133` |
| Ratio of means, fixed PI / expert | `2.3587` |
| Absolute gap, fixed PI − expert | `27.7350` |
| One-sided 95% lower bound, absolute gap | `23.2844` |
| One-sided 95% lower bound, ratio | `2.1410` |
| Fixed PI divergent profiles | `0/120` |
| Qualification | **PASS** |

The JSON `per_profile` array is the complete profile table with each profile’s fixed/expert IAE, paired gap/ratio CIs, and divergence flags. This qualifies the family only; it is not a network result.

### Parameter recovery and overfit gate

| Target | Mean held-out R² | Channel range | Status of this linear estimator |
|---|---:|---:|---|
| `K` | `−1.2733` | `[−1.5803, −1.0401]` | Not recovered |
| `tau` | `−1.1592` | `[−1.9545, −0.4933]` | Not recovered |
| `theta` | `−1.4128` | `[−1.9745, −0.9128]` | Not recovered |

The finite-sample ridge result does not prove structural non-identifiability. On the repeated overfit profile/noise block, the exact closure components were:

| Metric | Result |
|---|---:|
| `IAE_zero` | `67.8021` |
| `IAE_fixed_PI` | `79.6921` |
| `IAE_expert` | `46.3565` |
| `IAE_network` | `97.2386` |
| Reference-only `IAE_network / IAE_expert` | `2.0981` |
| Closure numerator `IAE_zero − IAE_network` | `−29.4366` |
| Closure denominator `IAE_zero − IAE_expert` | `21.4456` |
| Closure | `−1.3726` |
| Overfit gate | **FAIL** (defined, below `0.90`) |
| Policy divergence | `0/20` |

This is a valid negative result for the registered level-0 overfit check on its selected training profile, not an undefined family-reference result. Under B2’s explicit stop rule, family and DAgger network gates are `NOT_RUN`; levels 1 and 2 were not launched. Do not select another profile or rerun training without a new baseline-only amendment and fresh seeds.

### Follow-up exact-interface diagnosis (same level; no training)

The subsequent diagnostic stopped at the first requested gate. On the same level-0 profile/disturbance seeds, but with sensor noise disabled to isolate action semantics, the linear SIMC PI head matched the expert on the unconstrained path and in a separate deterministic unsaturated rollout, but diverged at tick `13` after the expert's previous command had been slew-limited and its integral frozen by anti-windup. The complete numerical analysis and reproducible test are in [`H4_B2_OVERFIT_DIAGNOSIS.md`](H4_B2_OVERFIT_DIAGNOSIS.md). This is an interface/representation mismatch for the constrained branch, not a confirmed generic sign/scale bug; changing the frozen expert would invalidate the family qualification, so it was not changed. The historical B2 closure result above remains untouched; ridge/CNN/DAgger and later levels were not run.

## Historical sanity results (superseded family/reference rule)

- **Date:** 2026-12-07
- **Protocol at the time:** earlier [`PREREGISTRATION_B1_SANITY_AMENDMENT.md`](PREREGISTRATION_B1_SANITY_AMENDMENT.md), author DRAFT; this does not implement the stricter 2026-12-07 family qualification.
- **Scope:** small sanity updates only, CPU. No main H4 training budget, production checkpoint update, control/final access, or `N=300` certification.

### Historical frozen setup

- Expert registry: `tuned/h4_expert_registry.json`, content SHA-256 `0af51d98808de3e21f3de361dc24d786d84bac7ba8bd91c0e5ba6ed8a8111c63`.
- Level-0 expert: fixed SIMC PI; level-1 expert: SIMC PI with the registered DC coupling decoupler; level-2 registry entries include frozen product-PID imitation labels and an exact-profile MPC reference.
- Thresholds were fixed before the first sanity: one-profile closure `≥0.90`, family closure `≥0.70` over eight paired validation profiles, DAgger retention `≥0.90`; undefined reference gaps fail the corresponding gate. No divergence occurred in the reported runs.
- Each run uses synthetic FOPDT profiles and the preregistered disturbance/mismatch simulation. Results do not validate real manufacturing equipment.

### Historical results

| Level / check | Zero-action IAE | Expert IAE | CNN IAE | Result |
|---|---:|---:|---:|---|
| 0, one-profile privileged overfit | `24.0020` | `21.9700` | `20.8550` | PASS, closure `1.5487` (`≥0.90`), divergence `0` |
| 0, 8-profile validation family | `10.5039` | `17.7061` | `63.2259` | FAIL / closure undefined: expert is worse than zero action, so the positive reference gap required by the formula does not exist; divergence `0` |
| 0, DAgger validation | `10.5039` | privileged `63.2259` | adapted `28.2407` | Retention undefined because privileged policy is worse than zero action; divergence `0` |
| 1, one-profile privileged overfit | `24.3327` | `27.3159` | `29.9643` | STOP: reference gap is negative, closure undefined; divergence `0` |
| 1, family / DAgger; 2, all checks | — | — | — | Not run under the predeclared rule: level-1 overfit/reference gate failed. |

At level 0, adaptation reduced IAE relative to the privileged CNN but did not make it better than zero action. Held-out latent-signature prediction on 1,112 validation transitions was weak: mean `R² = −1.0437`, mean RMSE `0.3730`. By block, mean `R²` was `−0.3199` for gain, `−0.4137` for time constant, `−1.2049` for delay, `−1.8016` for actuator lag, undefined for constant coupling row-sum, and `−1.4787` for sensor signature. These are diagnostic metrics for the normalized latent targets, not proof of fundamental physical-parameter non-identifiability.

The one-profile level-0 overfit gate proves only that the privileged supervised path can improve the selected episode beyond the chosen SIMC expert. It does not override the failed family gate. At level 1, the gate is not interpretable as a network-quality comparison because the SIMC expert itself loses to zero action. Review of the action transform found the intended inverse pair (`atanh` of the bounded `du` target and `tanh` in the policy command); the recorded IAE results do not establish an action-sign/scale bug. They instead expose an inadequate expert/reference for these profiles and a weak family-policy result; no physical instability/divergence was observed.

### Historical stop decision

- No level passed all three gates; there is no level eligible for the preregistered main training budget.
- Level 2 was not evaluated because level-1's single-profile gate failed. This is a declared stop, not an unreported level-2 result.
- Do not start main training, Colab T4 smoke for that budget, or control/final/N=300 evaluation from these results. A future attempt needs a separately reviewed expert/reference amendment and fresh, disjoint sanity profiles/seeds; do not retune the current frozen expert and reuse these outcomes as confirmatory evidence.

## Reproducible records

- Level 0 machine-readable record: [`../diagnostics/h4_learning_sanity/level_0.json`](../diagnostics/h4_learning_sanity/level_0.json).
- Level 1 machine-readable record: [`../diagnostics/h4_learning_sanity/level_1.json`](../diagnostics/h4_learning_sanity/level_1.json).
- Level-1 continuation summary (level 0 is recorded in its own file): [`../diagnostics/h4_learning_sanity/summary.json`](../diagnostics/h4_learning_sanity/summary.json).
- These level-0/1 results are not rerun or relabeled. The new amendment now requires family qualification and a complete PASS of all three gates at each preceding level before the next level can start.

## B4 heterogeneous-family baseline qualification (separate study)

B4 is a new DRAFT hypothesis and does not revise B3 attempt-1/attempt-2. The design-only full-ODE source fit produced candidate ranges for A/C with material boundary/fit-quality limitations, while B was retained as an explicit synthetic delay-dominant class and D as a synthetic oscillator because the full ODE did **not** meet the oscillation signature in `0/40` vibration-channel fits. The source-fit diagnostic is [`../diagnostics/h4_b4_source_ranges_design_20261209.json`](../diagnostics/h4_b4_source_ranges_design_20261209.json); candidate-range decision is recorded in [`PREREGISTRATION_B4_AMENDMENT_3.md`](PREREGISTRATION_B4_AMENDMENT_3.md).

The one-use baseline-only qualification produced a defined **FAIL** before any learner sanity:

| Check | Result | Status |
|---|---:|---|
| Fixed / retuned mean IAE ratio, one-sided profile-clustered LCB95 | `2.0790` / `1.9582` | PASS for aggregate gap component |
| Retuned-expert divergence | `0/60` profiles | PASS |
| Off-diagonal class cross-tuning | `4/12` cells below lower-bound `1.5` | FAIL |
| B class disposition | `EXCLUDED_BY_REGISTERED_BASELINE_RULE` | STOP four-class learner gate |
| A/C/D diagnostic cross matrix | `2/6` off-diagonal cells below `1.5` | FAIL; no automatic reduced-class run |

Failing source→target cells are `D→A` (`LCB95=1.302`), `B→C` (`1.002`), `B→D` (`0.456`), and `C→D` (`1.064`). No cross cell was undefined and no matched expert diverged. The fixed-versus-retuned gap without B remains `LCB95=1.742`, but does not replace the class cross-tuning gate. Full table, all comparators, per-profile records and provenance: [`H4_B4_BASELINE_QUALIFICATION_RESULT.md`](H4_B4_BASELINE_QUALIFICATION_RESULT.md) and [`../diagnostics/h4_b4_family_qualification_B4_20261209_run1.json`](../diagnostics/h4_b4_family_qualification_B4_20261209_run1.json).

B4 privileged overfit/family/DAgger, learner training, Level 1, Level 2 transfer, control/final and `N=300` are **NOT RUN / STOPPED** under the defined baseline failure. No production checkpoint was changed. A reduced A/C/D study requires a new preregistration before any run; the current protocol does not authorize it.