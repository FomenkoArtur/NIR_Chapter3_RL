# B3 Amendment 4 — one level-0 overfit retry

**Date:** 2026-12-08
**Status: authored DRAFT; supervisor confirmation pending**
**Scope:** One, and only one, retry of the B3 level-0 single-profile privileged overfit gate after the defined failure of attempt 1. This amendment does not alter the reduced-model family, expert, scenario, scientific thresholds, or the downstream fail-closed ladder. It does not claim supervisor approval.

## Why this amendment is needed

The exact incremental-PI interface parity passed, including amplitude and slew limits. Attempt 1 remains a defined failure (`closure = −6.4559`, `IAE_policy = 1174.1192`, `IAE_expert = 149.6297`, zero divergences); its deterministic evaluation used the actor mean. Code inspection and the frozen attempt record show that this was **BC-only**: PPO was not run, and there is no attempt-1 checkpoint, PPO KL trace, or saved policy standard deviation. PPO drift and stochastic evaluation therefore do not explain attempt 1.

The non-confirmatory level-0 diagnostic found held-out noise-trajectory ridge `R²=0.97998` versus CNN `R²=0.74848`, while the reconstructed 160-update CNN was still improving and its deterministic closed-loop IAE was `1249.87` against expert `149.63`. It also found that `21.58%` of train expert requests exceeded the environment slew limit. These data motivate a better supervised fit and labels in the actuator's applied-action domain; they do not change attempt 1 or establish family-level performance.

Attempt 1 and this one retry are the complete **two-attempt total**. The attempt-1 failure is immutable. A started attempt 2 consumes the retry slot even if it ends in a technical failure; no third run, family/DAgger, Level 1/2, main training, control/final, or `N=300` is authorized by this amendment.

## Frozen scientific criteria and scope

- Keep the B3 source-relative level-0 family, identification, PI expert, `S1` scenario, single profile and its disturbance/reference unchanged. This is still a one-profile overfit test, not family generalization.
- Preserve the registered gate: on the held-out evaluation seed block, defined gap closure `(IAE_zero − IAE_policy) / (IAE_zero − IAE_expert) >= 0.90` **and** zero policy divergences. Report the numerator, denominator, each mean IAE, and all per-episode outcomes. If the denominator is nonpositive or nonfinite, status is `UNDEFINED`, not `PASS`.
- Score the deterministic actor mean. `PPO: disabled`; no PPO updates or stochastic-action metrics are part of attempt 2.
- The retry may select its best checkpoint only by the predeclared validation applied-action MSE. The held-out overfit gate is evaluated once after selection and is not used for checkpoint selection.

## Procedure change, fixed budget, and seed blocks

1. Reconstruct the frozen one-profile expert trajectories using the same profile seed `66,000,000`, disturbance/reference seed `66,000,101`, and `S1` definition as attempt 1. These two seeds are intentionally fixed to preserve the same overfit task.
2. Use 16 fresh training sensor-noise seeds `66,730,000–66,730,015` and 8 disjoint validation sensor-noise seeds `66,740,000–66,740,007`. The original attempt-1 evaluation seeds `66,710,000–66,710,019` are historical diagnostic data and are not reused for attempt-2 training, validation, or gate evaluation.
3. Use 20 fresh held-out attempt-2 evaluation sensor-noise seeds `66,750,000–66,750,019` for the one overfit-gate evaluation. Model initialization seed is `66,760,000`. All blocks are distinct and lie within the previously reserved B3 sanity interval `[66,000,000, 67,000,000)`; no qualification/train/validation/final block is used.
4. For each expert request, convert the raw request to the **increment actually applied by the existing environment** before forming the supervised target. For previous applied command `u_prev`, expert request `u_req = u_prev + du_max * expert_raw`, and existing limits, compute `u_bounded = clip(u_req, −1, 1)`, `u_applied = u_prev + clip(u_bounded − u_prev, −ACTION_SLEW, ACTION_SLEW)`, then target `(u_applied − u_prev)/du_max`. This is algebraically the same clip/slew path in `B3ReducedRolloutEnvironment.step`; plant, action execution, `|u|`, `|du|`, and expert behavior do not change.
5. Train the existing privileged CNN with supervised imitation only; keep the existing latent auxiliary-loss weight `0.1`. Use Adam learning rate `5e-4`, at most `1,000` full-batch updates, validation every `10` updates, and early stop after `10` consecutive validation checks without improvement of at least `1e-6`. Select the lowest-validation-MSE checkpoint only. Save the validation-best checkpoint atomically and write the machine-readable attempt record atomically; the fixed output path refuses overwrite, so a started retry cannot silently become another attempt.
6. On the 20 untouched evaluation sensor seeds, compare zero action, the same expert, and the selected deterministic policy on paired data. Compute the unchanged closure gate above. Any defined gate failure is final for this learner line; an undefined or technical result also blocks another run.

The target-space correction and training budget are procedure changes and are explicitly declared here before attempt 2. They are not a change to the acceptance threshold. The retry runner verifies that its own source hashes match this amendment, that `HEAD` is exactly the published `prereg-B3-A4-overfit` tag, and that attempt 1 and the one-use baseline qualification match their frozen evidence. It refuses to overwrite the attempt record, checkpoint, or production `controller_rl.pt`.

## Publication chronology

Amendment 3 and B3 overfit attempt 1 were published **after** their execution; the pre-run SHA-256 values had been recorded locally. This timing limitation is disclosed rather than backdated. Amendment 3 remains byte-for-byte unchanged (SHA-256 `9AF562B4EA042BD35BE814B55DE500081EC034A594F7646DA8F0641EF1E4A56F`); attempt-1 evidence remains unchanged (SHA-256 `848754C36BFDEABF65B5D728E5617FFC38C46B1729D82F5BCAD152C29F1E8004`). The baseline publication before this amendment is commit `7e4fe3ae494227a474e1ee0b9fd9672f92320523`.

This amendment and its source manifest must be committed and pushed under tag `prereg-B3-A4-overfit` **before** attempt 2. The tag is author-DRAFT evidence, not supervisor approval. No code or protocol source in the manifest may change after tagging; a necessary change requires a new dated amendment and consumes no hidden extra attempt.

## Hash-bound source and evidence manifest

The following exact files are the frozen retry implementation, tests, diagnostics and algorithm dependencies. SHA-256 values are recorded before the retry; the runner checks these manifest entries at launch.

- `tools/run_h4_b3_overfit_attempt2.py` SHA-256: `DD43EF9C69F1C9AC57ACA2EE8176F71773614D6B8D1565A0B2EC716BF20FF795`
- `tools/diagnose_h4_b3_overfit.py` SHA-256: `9CC7FF6F4DB1372C5D25431DB4B8A785B1D88F75F47088256A4ECEB08CD59673`
- `ensemble/acceptance/test_h4_b3_overfit_diagnostics.py` SHA-256: `19E5AA85F135F46A6A0CD0B5CE5311E900B6D0B1A7EC1229462D461AA067558E`
- `diagnostics/h4_b3_overfit_diagnostic_20261208_replay.json` SHA-256: `B4540964406A5AA76CC896BE832C95982F29C060E3B98AA4B40C576E19AC26B9`
- `diagnostics/h4_b3_learning_sanity_20261208_level_0.json` SHA-256: `848754C36BFDEABF65B5D728E5617FFC38C46B1729D82F5BCAD152C29F1E8004`
- `diagnostics/h4_b3_reduced_model_identification_20261207_run4.json` SHA-256: `708CFDFA8AD9A838A9973DB200C972DBDAECFA7CD9A81EBA954D9D069EF8C00B`
- `diagnostics/h4_b3_reduced_family_qualification_B3_20261207_run1.json` SHA-256: `B3BB3226DE73BFBC4875153037760222A47DD37449FF0CD06A039BFA799EA76C`
- `docs/PREREGISTRATION_B3_AMENDMENT_3_SANITY.md` SHA-256: `9AF562B4EA042BD35BE814B55DE500081EC034A594F7646DA8F0641EF1E4A56F`
- `h4_b3_experts.py` SHA-256: `E1EFA226E82A03E63BC7DD4AA1F0C4032404FD77BB6F423A50090F34E18A98EA`
- `h4_b3_rollouts.py` SHA-256: `4C1A6B10A9BB0E7D852249E7299B74EC19E81D3493D83D9AC5DE573BAF081883`
- `h4_rollouts.py` SHA-256: `74CCAA0F7069AC0A060A48C8B8CC218648678EB374EC5B5FA8499F036AF49859`
- `h4_training.py` SHA-256: `0A9570A72B110F8D95152F1C244BA09153B8437F1B6DBDE7D8B645FE71CA7CC3`
- `h4_policy.py` SHA-256: `4FD89980463C32FDE0902350B50A72F28EE1E3D206006F1A17D746F1785D93C9`
- `h4_sanity.py` SHA-256: `5B036D41F1BBF63F016C2FACA12D0458C82BB0A839E58C7101E4FA7704011DEF`
- `plant_reduced.py` SHA-256: `AFB1C1DC7599DE2C1A13F9D7E1C3C51E591AF80255D94ED4604296A54D724C3F`
- `tools/qualify_b3_reduced_family.py` SHA-256: `F19CE6E241EB724339CE6F01FE013089E4EB4D99B0D7BF144D3AF1B173A88071`

## Explicit stop boundary

This author-DRAFT authorizes only the one level-0 overfit attempt 2 after publication. It does not authorize family or DAgger, Level 1/2, main H4 training, full-ODE transfer, control/final access, `N=300`, production-weight replacement, or real-equipment trials. A PASS only permits a later, separate decision on the next sanity gate; it does not automatically start it. A FAIL, UNDEFINED result, or technical failure ends the current B3 learner line without a third attempt.