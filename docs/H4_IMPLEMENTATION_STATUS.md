# H4 B1 — implementation status and literature notes

**Protocol:** [`PREREGISTRATION_B1.md`](PREREGISTRATION_B1.md), author DRAFT; supervisor confirmation is pending.

**Current sanity rule:** B2 author-DRAFT [`PREREGISTRATION_B1_SANITY_AMENDMENT_20261207B.md`](PREREGISTRATION_B1_SANITY_AMENDMENT_20261207B.md), SHA-256 `4275f73ccddce1cdce13f0e6f4c607a101e2c6e369c76d99ab463909d5daa8d5`, supersedes only same-level diagnostic completion order; all thresholds and family rules remain in [`PREREGISTRATION_B1_SANITY_AMENDMENT_20261207.md`](PREREGISTRATION_B1_SANITY_AMENDMENT_20261207.md). Supervisor confirmation remains pending.

**Status:** implementation is partial. The B2 level-0 family qualification passed, but its fresh overfit gate was a defined FAIL (`closure=−1.373`); B2 stopped level 0 before family/DAgger. The separate B3 reduced-model family qualified, but its two permitted level-0 overfit attempts both failed; the B3 learner line is now closed. Levels 1/2, main training, and confirmatory evaluation remain blocked/not run.

## B3 reduced-model study — separate, level-0 sanity stopped

B3 is a new author-DRAFT study motivated by the negative H2/H3/H4 results. The detailed full ODE remains Level 2 and is not replaced; the robustness claim, if later evaluated, is limited to the reduced model derived from synthetic full-ODE step responses. The B3 incremental SIMC PI law requests `u_prev + du`; actuator amplitude and slew limits are applied only in the environment. The exact policy/expert parity regression covers saturation and slew.

The original reduced-family qualification (`64,700,000`) failed its one-sided lower-bound rule (`1.4922 < 1.5`); the single registered 2× range revision (`64,800,000`) passed (`lower95=1.6353`, no expert divergence). The exploratory block (`64,900,000`) did **not** meet the unchanged lower-bound criterion (`ratio=1.5876`, `lower95=1.4136`, divergence `0/60`) and is now design-only; its outcome is not pooled or relabeled. Two baseline-only analytic screens selected a source-relative candidate envelope (`K×3`, `theta×3`, `T1/T2×1`); the joint `K+theta` variation newly crosses the provisional `rho=0.99` reserve in `46.4%` of profiles (Wilson 95% interval `[44.2%,48.6%]`). The provisional screen also finds pre-existing baseline violations in all sampled profiles, including nominal `x3 rho=7.0108`, because the unsaturated local matrix omits actuator limits; it is not an official gate or a nonlinear stability proof.

The one-use fresh baseline qualification on seed `65,000,000` **PASSED** after tag `prereg-B3` was pushed: mean IAE fixed PI `135.7394`, expert `56.4708`, ratio of means `2.4037`, one-sided profile-clustered lower 95% bound `1.8889`, divergence `0/60` for both. The machine-readable result is [`h4_b3_reduced_family_qualification_B3_20261207_run1.json`](../diagnostics/h4_b3_reduced_family_qualification_B3_20261207_run1.json). This qualifies only the synthetic baseline family.

The design-only delay-floor sensitivity (`0/0.25/0.5` ticks) gives IAE ratios `2.014/2.229/2.536` and new `K+theta` reserve-crossing fractions `42.80%/48.05%/69.35%`. The `0.25` floor is synthetic and consequential; `rho=0.99` remains diagnostic only. Details and provenance are in [`H4_B3_FAMILY_DESIGN_SCREEN.md`](H4_B3_FAMILY_DESIGN_SCREEN.md).

Before sanity, author-DRAFT Amendment 3 froze the unchanged `0.90/0.70/0.90` gates, `160/100/10` one-run budgets, strict stop rule, seeds, and source hashes (SHA-256 `9AF562B4EA042BD35BE814B55DE500081EC034A594F7646DA8F0641EF1E4A56F`; supervisor confirmation pending). Exact incremental-PI parity and excitation regressions passed before fitting. Attempt 1 was a defined **FAIL**: closure `−6.4559` (`IAE_zero=287.0370`, `IAE_expert=149.6297`, `IAE_policy=1174.1192`, numerator `−887.0822`, denominator `+137.4073`), with no divergence in 20 held-out sensor seeds. Its procedure diagnosis confirmed no PPO phase; ridge held-out noise-trajectory `R²=0.97998` versus CNN `R²=0.74848`.

After the diagnostic, author-DRAFT A4 was published before the sole retry (`prereg-B3-A4-overfit`, commit `dbf0fae06432db3cff081f5a8f6da2015210b42a`, SHA-256 `8C3667407875D40FDEB4C2233DD3FBB3B1D7DE10DDFF4342CA28990CFA584F5E`; supervisor confirmation pending). Attempt 2 used BC-only, applied-action targets, fresh train/validation/evaluation noise seeds, and deterministic scoring. It also **FAILED**: closure `−0.6586` (`IAE_zero=287.0370`, `IAE_expert=149.6702`, `IAE_policy=377.5099`, numerator `−90.4729`, denominator `+137.3668`), with divergence `0/20`; best validation MSE was `0.005620` at update `470`. This exhausts the two-attempt budget. Family/DAgger, Level 1/2, main budget, transfer, control/final, and `N=300` were not run/opened; production weights are untouched. Full details and provenance are in [`H4_SANITY_RESULTS.md`](H4_SANITY_RESULTS.md) and [`H4_B3_OVERFIT_DIAGNOSIS.md`](H4_B3_OVERFIT_DIAGNOSIS.md).

Current decision: level-0 B3 learner sanity **STOPPED after two overfit FAILs**; no third attempt is authorized. Family/DAgger, Level 1/2, main budget, Level-2 transfer, control/final, and `N=300` remain blocked/not run; production weights are untouched. See [`H4_SANITY_RESULTS.md`](H4_SANITY_RESULTS.md), [`PREREGISTRATION_B3_AMENDMENT_3_SANITY.md`](PREREGISTRATION_B3_AMENDMENT_3_SANITY.md), [`PREREGISTRATION_B3_AMENDMENT_4_OVERFIT.md`](PREREGISTRATION_B3_AMENDMENT_4_OVERFIT.md), [`H4_B3_FAMILY_DESIGN_SCREEN.md`](H4_B3_FAMILY_DESIGN_SCREEN.md), [`H4_B3_FAMILY_QUALIFICATION_RESULT.md`](H4_B3_FAMILY_QUALIFICATION_RESULT.md), [`H4_B3_BASELINE_REQUALIFICATION.md`](H4_B3_BASELINE_REQUALIFICATION.md), and [`PREREGISTRATION_B3.md`](PREREGISTRATION_B3.md). No real-equipment readiness is claimed.

Software verification after attempt-2 runner integration: targeted overfit-diagnostic suite `6 passed`; full `pytest` `479 passed, 1 xfailed`. GUI source was not changed in this step; the previous offscreen `check_gui.py` result was 11 tabs. `pip check` and final diff checks are reported separately after documentation updates. These checks do not convert either learner gate into PASS.

## Literature context

The referenced methods motivate an experiment design; they do not establish robustness for this manufacturing-process simulator.

- Kumar et al., [“RMA: Rapid Motor Adaptation for Legged Robots”](https://arxiv.org/abs/2107.04034), proposes a base policy conditioned on an estimated environment/extrinsics vector and a history-based adaptation module. The evidence is for simulated and physical legged robots, not a CNC/thermal process.
- Kumar et al., [“Adapting Rapid Motor Adaptation for Bipedal Robots”](https://arxiv.org/abs/2205.15299), adds policy fine-tuning to tolerate an imperfect adaptation estimate. This supports separating privileged-policy learning, adaptation, and policy fine-tuning as a hypothesis, not copying a guarantee.
- OpenAI et al., [“Solving Rubik’s Cube with a Robot Hand”](https://arxiv.org/abs/1910.07113), studies automatic domain randomization with increasing environment difficulty and memory-augmented policies. Its sim-to-real results are specific to dexterous manipulation.
- Tagliabue et al., [“Demonstration-Efficient Guided Policy Search via Imitation of Robust Tube MPC”](https://arxiv.org/abs/2109.09910), combines expert robust tube MPC, imitation, and distribution-shift augmentation for quadrotor tracking. It is an expert-design precedent, not a ready-made industrial-process controller.
- Wong and Kolter, [“Towards Stable and Efficient Training of Verifiably Robust Neural Networks”](https://arxiv.org/abs/1906.06316), develops CROWN-IBP certification for bounded neural-network perturbations/classification. It does not certify the closed-loop hybrid ODE system in this repository; no such certificate is claimed here.

## Implemented preparation

- `plant_fopdt.py` and `h4_baselines.py` provide level-0 independent FOPDT and level-1 coupled FOPDT objects, unified PID tuning, RLS-PID, and a model-ensemble robust MPC. `tools/benchmark_h4_baselines.py` compares these baselines on development/validation profiles.
- `tools/benchmark_h4_ode_baselines.py` adds a paired level-2 full-ODE baseline comparison: shaft PID, development CMA-ES unified PID, RLS-PID, matched PID, nominal-model MPC, and matched-model MPC. It uses separate randomized development/validation profile seeds and paired rollout noise. The matched controllers are explicitly model-informed references, not deployment baselines.
- `h4_policy.py` contains a cross-channel temporal CNN, a 48-value privileged system-signature target, a `du` policy head with zero initialization, and measurement/command-history inference. It does not take plant internal states or product identity at inference.
- `h4_training.py` contains three optimization updates: privileged imitation+PPO, encoder-only DAgger/adaptation, and PPO with the encoder frozen. `h4_curriculum.py` implements the B1 three-success ADR expansion condition and level guards.
- `h4_rollouts.py` now collects deterministic batched rollouts for levels 0/1/2, supplies expert labels and privileged system signatures, includes the preregistered delay/actuator/sensor mismatch on level 2, enforces command and slew limits, and blocks final/control split names.
- `h4_orchestration.py` implements the fixed B1 budgets, separate expert demonstration reuse, aggregated DAgger labels, the three optimization phases, validation-only ADR, per-update atomic JSON/checkpoints, optimizer/RNG/replay-buffer resume, runtime/memory telemetry, and a clean-source/commit guard. A real run also requires frozen expert-registry and validation-set SHA-256 hashes; it has no final/control data loader.
- `h4_experts.py` and `tools/build_h4_expert_registry.py` create a versioned v2 registry with both the fixed-base SIMC PI and profile-specific SIMC PI; the previous v1 registry remains an immutable historical artifact.
- `h4_sanity.py` and `tools/run_h4_sanity.py` enforce B2: baseline-only family qualification; unchanged overfit/family/DAgger thresholds `0.90/0.70/0.90`; an undefined overfit allows the other same-level diagnostics to run, while a defined overfit FAIL stops the pipeline. Any non-PASS gate blocks the next level, and the runner requires hash-matched qualification/result artifacts.
- FOPDT training rollouts add step-reference excitation to S1–S3 while leaving S4 quiet. `tools/identify_fopdt_parameters.py` reports per-channel held-out recovery of `K`, `tau`, and `theta` from a 32-tick measured `(N,u)` history under a separate PRBS probe; it does not load a CNN.
- `tools/certify_statistical.py` computes exact Clopper–Pearson bounds and collapses repeated outcomes at profile-cluster level. `tools/worst_case_search.py` searches the declared development-only FOPDT levels and can evaluate a frozen H4 state-dict checkpoint; it is not a statistical certificate.

## Remaining blockers — do not treat as completed

- **B2 family qualification passed** on fresh baseline-only seeds: fixed PI/expert mean IAE `48.148/20.413`, ratio lower one-sided 95% bound `2.141`, absolute-gap lower bound `23.284`, fixed PI divergence `0/120`. Registry v2 is `tuned/h4_expert_registry_b1_sanity_20261207.json` (SHA-256 `9b0a2f65ce3ab9d84047b01b7795e097767881cc5936e7c600163b2d67dece5d`).
- The separate B2 level-0 ridge diagnostic did not recover `K/tau/theta` from this 32-tick window: mean held-out R² `−1.27/−1.16/−1.41` respectively, all 24 channel-target R² below zero. This finite-sample linear diagnostic is not a proof of fundamental non-identifiability.
- The B2 overfit closure is **defined but FAIL** (`−1.373` vs threshold `0.90`); family/DAgger are `NOT_RUN` under the preregistered stop-on-overfit-failure rule. Levels 1/2 remain unrun.
- The old level-0 overfit (`closure=1.5487`) and old family/level-1 results are historical diagnostics on the prior setup. They must not be interpreted as results on the newly qualified family; see the historical section in [`H4_SANITY_RESULTS.md`](H4_SANITY_RESULTS.md).
- Under the historical family/reference rule, no reported level passed all three gates. The old latent-signature diagnostic (`R²=-1.0437`, RMSE `0.3730`) is historical and is not proof of fundamental parameter non-identifiability.
- No preregistered H4 training run, candidate selection, `N=300` profile certification, or final/control generation/evaluation has been performed. Existing `controller_rl.pt` and all prior controller weights remain untouched.
- The level-2 baseline script is a small validation diagnostic. It does not implement a scenario-robust full-ODE MPC, full mismatch ladder on the ODE path, or a certified closed-loop robustness proof. Robust MPC currently exists for FOPDT levels 0–1 only.
- Real equipment data, CUDA hardware, and industrial readiness remain unverified. The current plant parameters and all H4 profile families are synthetic.

## Safe smoke commands

These commands exercise code only; they are not training, acceptance, or final evaluation. Use fresh output filenames.

```powershell
python -m pytest -q ensemble\acceptance\test_h4_policy.py ensemble\acceptance\test_h4_rollouts.py ensemble\acceptance\test_h4_orchestration.py ensemble\acceptance\test_h4_baselines.py
python -m tools.benchmark_h4_ode_baselines --development-profiles 1 --validation-profiles 1 --replicates 1 --cma-iterations 1 --cma-population 4 --pid-candidates 8 --mpc-horizon 4 --mpc-moves 2 --scenarios S4 --output diagnostics\h4_ode_smoke_fresh.json
python -m tools.certify_statistical --profiles 300 --failures 0
```

The certificate command above is a formula smoke only; it is not a result from 300 evaluated profiles.

## Verification performed in this workspace

- Full project test suite after the 2026-12-07 sanity changes: `430 passed, 1 xfailed`; this includes H4 fractional-delay, qualification, identifiability-wrapper, fail-closed ladder and both Torch/Qt import-order tests. The level-0 network sanity is a separate scientific diagnostic and is not part of this software test count.
- In the current Windows Python 3.15 / PySide6 6.12.1 venv, a clean `import PySide6.QtWidgets` and the `final-negative-result` baseline reproduce the DLL load failure. The x64 VC++ runtime is present (`14.51.36247.00`); the exact missing dependency/root cause remains unknown. `gui/__init__.py` is a project-entry-point bootstrap workaround, not a proven root-cause repair.
- Current project entry points pass `check_gui.py` (11 GUI components), and subprocess regression checks pass with both Torch→GUI→Qt and GUI→Qt→Torch import order. A bare direct Qt import before the project bootstrap remains unsupported in this environment.
- Offscreen `check_gui.py` passed with 11 tabs/components. `pip check` found no broken requirements; tracked/staged `git diff --check` reported no whitespace errors (only Git LF/CRLF notices).
- Level-2 paired S4 smoke: 1 validation profile, 1 paired seed, 6 baseline controllers; completed and saved to [`../diagnostics/h4_ode_mpc_smoke_validation_new.json`](../diagnostics/h4_ode_mpc_smoke_validation_new.json). Measured raw-K exited once for each controller, including the zero-command MPC smoke; this is one noisy diagnostic episode, not an acceptance estimate.
- Clopper–Pearson formula smoke with `n=300, k=0` returned one-sided 95% upper bound `0.0099361`. No 300-profile controller evaluation was run.

## B4 — baseline qualification stopped before learner sanity

B4 is a new DRAFT hypothesis with a heterogeneous A/B/C/D reduced family and a history-only CNN; B3 overfit attempts 1 and 2 remain separate historical FAIL results. The B4 full-ODE source-response fit is design-only. It found B-channel `T=120` at the fitter ceiling in all 40 rows, so B is explicitly retained as a synthetic delay-dominant prior under Amendment 3; D is also synthetic because its registered oscillation signature was absent in `0/40` vibration-channel fits.

The one-use baseline qualification on `prereg-B4-20261209-family-qualification` **FAILED** overall. The fixed/retuned IAE ratio had one-sided profile-clustered lower 95% bound `1.9582` and matched-expert divergence was `0/60`, but the frozen class cross-tuning gate failed `4/12` off-diagonal cells: `D→A`, `B→C`, `B→D`, and `C→D`. B is marked `EXCLUDED_BY_REGISTERED_BASELINE_RULE`; the diagnostic A/C/D submatrix still fails `D→A` and `C→D`, so exclusion does not qualify a reduced learner study. Machine-readable result: [`../diagnostics/h4_b4_family_qualification_B4_20261209_run1.json`](../diagnostics/h4_b4_family_qualification_B4_20261209_run1.json); full table: [`H4_B4_BASELINE_QUALIFICATION_RESULT.md`](H4_B4_BASELINE_QUALIFICATION_RESULT.md).

Per the fail-closed B4 protocol, privileged overfit/family/DAgger, learner training, Level 1, Level 2 transfer, control/final, and `N=300` are **NOT RUN / STOPPED**. Any reduced-class learner study needs a new preregistration. The B4 author protocol remains DRAFT pending supervisor confirmation; no production checkpoint was modified, CUDA/real equipment was not tested, and no industrial readiness is claimed.

## B4 structural baseline-only redesign — post-hoc Path 2

The original qualification ranges were audited against the B4 starting priors. The consumed profiles covered A `theta/T` up to `52.71` with `T` down to `0.2646`, while C `T2/T1` reached only `1.928`; these were not the proposed lag-dominant A / separated two-lag C ranges. The full historical matrix, expert gains, exact profile-fingerprint reconstruction, and failed-cell parameter correlations are in [`H4_B4_CROSS_TUNING_DIAGNOSIS.md`](H4_B4_CROSS_TUNING_DIAGNOSIS.md) and its machine-readable revalidated artifact.

The registered Amendment 6 design-only structural screens completed all three fixed iterations: `7/12`, `7/12`, and `6/12` off-diagonal cells passed; expert divergence was `0` in every cell. The A/C/D submatrix still failed: iteration 3 lower bounds include A→C `0.905`, D→C `0.880`, C→D `1.199`, and D→A `1.448`, each below `1.5`. Therefore the class-specific cross-tuning claim is abandoned for this family; the original failure and all three design matrices remain separate, not pooled. See [`H4_B4_STRUCTURAL_DESIGN_RESULTS.md`](H4_B4_STRUCTURAL_DESIGN_RESULTS.md) and `diagnostics/h4_b4_structural_design_summary_20261209.json`.

Amendment 7 is an explicitly post-hoc author DRAFT, SHA-256 `5F2D8D278F58631D3672A0D7774F6E6DD7F5A1C636EB62AC765F423D6618C3E4`; it changes the remaining baseline question to fixed PID and one unified CMA-ES robust PID versus profile-retuned experts, with the cross-tuning matrix descriptive only. Its immutable tag `prereg-B4-path2-20261209` must be published before the 1,000-evaluation development-only CMA-ES run and the one-use fresh baseline qualification. Those runs are not part of this software/source audit; no qualification seed, learner, Level 1/2, control/final, or `N=300` evaluation is opened here.