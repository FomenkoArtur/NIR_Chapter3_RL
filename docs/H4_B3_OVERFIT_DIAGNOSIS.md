# B3 level-0 overfit attempt-1 diagnosis

## Scope and status

This is a non-confirmatory, level-0 diagnostic of the already recorded B3 overfit attempt 1. It reuses that attempt's single training profile, disturbance, training sensor seed, and 20 evaluation sensor seeds; it does not select a candidate or replace the registered attempt-1 outcome. Family/DAgger, Level 1/2, main training, control/final, and `N=300` were not accessed.

Attempt 1 remains a defined **FAIL**: `IAE_policy=1174.1192`, `IAE_expert=149.6297`, closure `−6.4559`, and divergence `0/20`. The acceptance evaluator uses the deterministic actor mean. Code-path inspection confirms that the attempt's learner called `privileged_imitation_update` only; no PPO update was run. Therefore PPO drift is not a cause of attempt 1. No attempt-1 checkpoint, PPO KL trace, or saved policy standard deviation exists.

## Diagnostic reproduction

The BC-only diagnostic regenerated the exact training profile and disturbance seeds (`66,000,000` and `66,000,101`) and the training sensor seed `66,000,201`; it also matched the recorded profile IDs. It performed the registered 160 privileged-imitation updates (`LR=0.002`, imitation weight `1.0`, latent weight `0.1`) with PPO disabled, and wrote no checkpoint. Because attempt 1 did not save its weights and initialized the model before setting its training seed, this deterministic reinitialization is a reproduction of data and configuration, **not an exact replay of attempt 1**.

Training had 139 correlated transitions from one trajectory. The held-out trajectory diagnostic reused attempt-1's 20 evaluation sensor seeds (`66,710,000–66,710,019`), for 2,780 correlated transitions on the same fixed profile and disturbance. These seeds are not fresh confirmatory data and must not be used to select attempt 2.

## Expert action identifiability and CNN fit

The target is the expert's requested incremental command `du = du_max × expert_raw`, evaluated on new noise trajectories of the same single profile. The ridge alpha was fixed at `1e-4`; no model selection on the held-out rows was performed.

| Model / split | Global `R²` | `RMSE` in `du` | `MAE` in `du` |
|---|---:|---:|---:|
| Ridge, training trajectory | `0.99999999999` | `7.99e−7` | `2.64e−7` |
| Ridge, held-out noise trajectories | `0.97998` | `0.03400` | `0.01647` |
| CNN, training trajectory after 160 updates | `0.96527` | `0.17845` | `0.09434` |
| CNN, held-out noise trajectories after 160 updates | `0.74848` | `0.48202` | `0.18938` |

Ridge held-out per-channel `R²` (`x1`…`x8`) is `−0.383, 0.818, 0.982, 0.755, 0.704, 0.991, 0.838, 0.577`; thus the pooled `0.980` does not mean every output is well predicted. CNN held-out per-channel `R²` is `0.155, 0.652, 0.744, 0.416, 0.785, 0.782, 0.600, 0.530`.

The CNN's held-out imitation MSE fell from `0.9243` at initialization to `0.2323` at epoch 160, but it was still improving at the final measured point and training loss oscillated (`0.0299` mean over the last 20 epochs; final-20 relative change `−0.2108`). The 160-update run therefore does not demonstrate convergence. The ridge result shows that the expert action is largely recoverable from the measured window on this fixed profile, but its weak `x1` per-channel score and the single-profile design limit the claim; it is not evidence of family-level identifiability.

The expert request exceeded the environment's per-tick slew limit in `21.58%` of training labels and `21.29%` of held-out labels. The actuator-only network output itself is not tanh-bounded; the environment clips the applied increment. This is a material label/actuator distinction to address in A4, not proof that the action is physically unattainable.

## Closed-loop and stochastic scoring

On the same 20 attempt-1 evaluation sensor seeds, the newly trained diagnostic CNN had zero divergence but much worse IAE than the expert. One stochastic sample per seed was also evaluated only to quantify inference-noise sensitivity.

| Controller / inference | Mean IAE | Mean static error | `FA` | Divergence |
|---|---:|---:|---:|---:|
| Incremental PI expert | `149.63` | `0.1943` | `0` | `0/20` |
| Diagnostic CNN, deterministic mean | `1249.87` | `1.6484` | `0` | `0/20` |
| Same CNN, one stochastic sample | `1799.61` | `2.2016` | `0` | `0/20` |

The diagnostic stochastic policy had `log_std=−1` and `std=0.3679` per output; this is the fresh BC-only model's unchanged initialization, not an attempt-1 measurement. Stochastic sampling increased diagnostic IAE by about `44%` relative to the deterministic mean, but it cannot explain the registered attempt-1 failure because that evaluation was deterministic. The dramatic closed-loop loss relative to the open-loop ridge/CNN scores is consistent with both remaining action-prediction error and compounding state-distribution shift; this diagnostic does not isolate their individual causal contributions.

## Conclusion and next-step boundary

The wiring/parity check passed, and PPO is ruled out as the cause of the attempt-1 result. The evidence instead points to a supervised-fit/procedure problem: CNN imitation remains materially below a simple linear estimator on held-out noise trajectories, training has no demonstrated plateau, and the deterministic policy performs poorly in closed loop. The original attempt-1 `FAIL` remains unchanged; no family or DAgger inference is made.

Attempt 2 requires a separately hash-bound A4 amendment **published before the run**. A4 may improve the supervised-only fit, define feasible post-slew labels, use fresh train/validation/evaluation noise seeds on the same single level-0 profile, and select a checkpoint using only its predeclared validation set. It must keep the original family and `0.90` overfit threshold, score deterministically, and run no PPO; no attempt-2 training is authorized by this diagnostic itself. Attempt 1 plus the one permitted retry are the complete two-attempt budget; a second defined FAIL closes this learner line.

## Provenance

- Diagnostic runner: [`../tools/diagnose_h4_b3_overfit.py`](../tools/diagnose_h4_b3_overfit.py), SHA-256 `9CC7FF6F4DB1372C5D25431DB4B8A785B1D88F75F47088256A4ECEB08CD59673`.
- Machine-readable output: [`../diagnostics/h4_b3_overfit_diagnostic_20261208_replay.json`](../diagnostics/h4_b3_overfit_diagnostic_20261208_replay.json), SHA-256 `B4540964406A5AA76CC896BE832C95982F29C060E3B98AA4B40C576E19AC26B9`.
- Frozen attempt-1 result: [`../diagnostics/h4_b3_learning_sanity_20261208_level_0.json`](../diagnostics/h4_b3_learning_sanity_20261208_level_0.json), SHA-256 `848754C36BFDEABF65B5D728E5617FFC38C46B1729D82F5BCAD152C29F1E8004`.
- Production `controller_rl.pt` SHA-256 is unchanged: `DC5992A20417295576046E8B46DAEB4A3261279C508B8403A2BA00628560DFC2`.
- This diagnostic is CPU-only. CUDA and real equipment were not tested.