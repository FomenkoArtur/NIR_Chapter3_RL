# B3 reduced-model baseline requalification diagnostic

**Date:** 2026-12-07
**Study:** B3, separate from H4/B2; author DRAFT, supervisor confirmation pending.
**Status:** Exploratory baseline diagnostic **FAIL** under the unchanged family rule; learner sanity is **NOT RUN** because this block was not the frozen preregistered seed block and did not meet the threshold.
**Boundaries:** No policy was loaded or evaluated. No training, control/final access, `N=300` certification, main budget, production-checkpoint update, or Level-2 transfer was performed.

## Why B3 is separate

B3 is a new reduced-model study prompted by the negative H2/H3/H4 outcomes and the stateful anti-windup mismatch on the full-ODE/H4 path. Those historical outcomes remain unchanged. `plant_equations.py` remains the detailed Level-2 digital twin; the reduced model is a declared approximation derived from its synthetic step responses, not a replacement claim about real equipment. The fitted `theta` is an effective command-to-output response-delay proxy, not a separately measured sensor delay.

## Baseline-only result

The requested baseline comparison was run with the new incremental PI expert on level 0, using the 2× fit-derived family range, 20 independently sampled profiles per S1/S2/S3, and four paired sensor-noise replicates per profile. No neural network outcomes were inspected.

| Quantity | Result |
|---|---:|
| Profile clusters | `60` (`20` per scenario) |
| Paired noise replicates per profile | `4` (`240` episodes per controller) |
| Fixed base PI mean IAE | `92.5107` |
| Profile-tuned incremental PI expert mean IAE | `58.2694` |
| Ratio of means, fixed/expert | `1.5876` |
| Profile-clustered 95% ratio interval | `[1.3845, 1.8210]` |
| One-sided 95% lower bound for ratio | `1.4136` (required `≥ 1.5`) |
| Fixed/expert absolute-gap 95% interval | `[23.7482, 44.9059]` |
| Fixed PI divergent profiles | `0/60` |
| Incremental expert divergent profiles | `0/60` |
| CNN loaded / evaluated | `No / No` |
| Qualification on this block | **FAIL**: the lower-bound rule is not met |

The point estimate exceeds 1.5, but the preregistered criterion is the one-sided lower confidence bound, not the point estimate. Therefore this sample does not qualify the family. For an unqualified family, the learning-sanitation closure gates are **UNDEFINED**, not a network FAIL.

## Seed provenance and interpretation

The profile-seed base was `64,900,000`. Per-scenario profile seeds were derived as `64,910,000`–`64,910,002`; paired sensor seeds were `64,920,000`–`64,920,203` according to scenario and replicate. Bootstrap used `10,000` profile-cluster resamples, stratified by scenario, with the four paired sensor replicates averaged within each profile. The stored per-profile parameters, IAE values, divergence flags, and hashes are in [`diagnostics/h4_b3_reduced_family_qualification_requal_64900000_20261207.json`](../diagnostics/h4_b3_reduced_family_qualification_requal_64900000_20261207.json).

This seed block was not listed in B3 Amendment 1, so it is an exploratory requalification diagnostic, not a frozen confirmatory result. The preregistered Amendment-1 block (`64,800,000`) remains recorded separately as PASS; the original `64,700,000` block remains FAIL. These different blocks are not pooled and one is not substituted for another. The exploratory failure is a reason to stop rather than select a favorable block: no further range/seed search or learner fitting is authorized by this task.

### Hashes

| Artifact | SHA-256 |
|---|---|
| Identification report | `708cfdfa8ad9a838a9973db200c972dbdaecfa7cd9a81eba954d9d069ef8c00b` |
| Reduced-family qualification report | `a93c114d83b67c507501f4316dc38b08e4975ab8d857947ea49cde327c65771a` |
| Qualification implementation | `edfaea1cd00bf91b222689c18198a6895ecd16e916030ea88894ff2c653a0bb3` |
| Incremental PI expert implementation (`h4_experts.py`) | `91059b65021420bf4314f8752f1e961f6ff12112a61defba75fca59c5e6fc0ec` |
| B3 expert factory | `e1efa226e82a03e63bc7dd4aa1f0c4032404fd77bb6f423a50090f34e18a98ea` |
| B3 rollout environment | `13825a2f488e7a046b45716fcd860add6e1c236e99f6f843a2554818a4f502ff` |
| Reduced plant implementation | `afb1c1dc7599de2c1a13f9d7e1c3c51e591af80255d94ed4604296a54d724c3f` |

## Stop decision

- The B3 incremental expert has no separate integral accumulator, deadband, command clip, or slew limiter; it requests `u_prev + du`. Saturation and slew are applied by the rollout environment. Unit regressions cover its incremental action and actuator limiting.
- The fresh exploratory baseline block does not satisfy the registered lower-bound qualification. Do not start the overfit, family-policy, or DAgger learning sanity on the basis of this block. Do not proceed to levels 1/2.
- `prereg-B3` was not tagged: the B3 family/setup is not frozen for a learning run. A tag and pre-training freeze remain required before any future B3 learning sanity.
- The existing B2 overfit `FAIL` remains historical. This B3 diagnostic is not a CNN failure and does not change A1/A2/A3/H1/H2/H3 outcomes.

## Software verification

Focused H4/B3 regressions passed (`55 passed`); the full suite passed (`462 passed, 1 xfailed`). Offscreen `check_gui.py` passed with 11 tabs, `pip check` reported no broken requirements, and `git diff --check` passed. These are software/integration checks, not B3 learner or controller acceptance.

## Subsequent B3 family-design instruction

The later user instruction reassigns this `64,900,000` exploratory block to **design-only** use and permits a bounded baseline-only range-design exercise. This document remains the immutable historical result for the old pooled family; its `FAIL` is not overwritten or pooled with the source-relative design screens. The fresh qualification remains pending until the Amendment-2 source-relative family is frozen and published under `prereg-B3`.

Reproduce the baseline-only diagnostic with a new output path (the CLI refuses to overwrite reports):

```powershell
python -m tools.qualify_b3_reduced_family --seed 64900000 --output diagnostics\h4_b3_reduced_family_qualification_requal_64900000_reproduction.json
```