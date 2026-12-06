# H4 B1 — implementation status and literature notes

**Protocol:** [`PREREGISTRATION_B1.md`](PREREGISTRATION_B1.md), author DRAFT; supervisor confirmation is pending.

**Status:** implementation is partial and no H4 training or confirmatory evaluation has been run. This note does not amend the preregistered criteria, seed blocks, budget, or holdout rules.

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
- `tools/certify_statistical.py` computes exact Clopper–Pearson bounds and collapses repeated outcomes at profile-cluster level. `tools/worst_case_search.py` searches the declared development-only FOPDT levels and can evaluate a frozen H4 state-dict checkpoint; it is not a statistical certificate.

## Remaining blockers — do not treat as completed

- The expert-selection pipeline (PID-only/MPC-only development objective followed by a frozen, hashed per-profile expert registry) and the preregistered full `controller × family/profile` validation evaluator are not integrated. A production run cannot start until these are supplied and the corresponding expert/validation provenance is frozen.
- The required scientific sanities (one-profile expert overfit with gap closure ≥0.9, a 5–10-profile family, and DAgger-vs-privileged comparison) have not been run. A four-update CPU orchestration smoke with an artificial zero-action fixture only checks phase wiring, checkpoint/resume and the validation callback; it is not evidence that H4 learns or controls the plant.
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

- H4 targeted CPU tests: `37 passed`, including a four-update infrastructure-only orchestration smoke with an artificial zero-action fixture. This does not satisfy the unrun expert-overfit/family/DAgger learning sanities.
- Full CPU test suite after the current code: `396 passed, 4 failed, 1 xfailed`; all four failures are PySide6 `QtCore`/`QtWidgets` DLL-load errors in the configured Python 3.15 SDK, not H4 assertions.
- `check_gui.py` fails at the same PySide6 DLL import; the previously reported GUI smoke used another environment and was not repeated successfully in the configured SDK.
- `pip check` found no broken requirements; staged and unstaged `git diff --check` reported no whitespace errors (only Git LF/CRLF notices).
- Level-2 paired S4 smoke: 1 validation profile, 1 paired seed, 6 baseline controllers; completed and saved to [`../diagnostics/h4_ode_mpc_smoke_validation_new.json`](../diagnostics/h4_ode_mpc_smoke_validation_new.json). Measured raw-K exited once for each controller, including the zero-command MPC smoke; this is one noisy diagnostic episode, not an acceptance estimate.
- Clopper–Pearson formula smoke with `n=300, k=0` returned one-sided 95% upper bound `0.0099361`. No 300-profile controller evaluation was run.