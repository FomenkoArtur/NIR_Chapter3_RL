# B3 Amendment 2 — source-relative reduced-family freeze

**Version:** B3 amendment 2, author DRAFT

**Date:** 2026-12-07

**Status:** Recorded before the fresh B3 family qualification; supervisor confirmation is pending. No supervisor approval or industrial-readiness claim is implied.

**Purpose:** Freeze a source-relative family after baseline-only design analysis. This does not revise the `1.5` qualification rule and does not authorize policy training, Level 1/2 learning, control/final access, or `N=300` certification.

## 1. Historical blocks and design budget

The exploratory root seed `64,900,000` is now assigned to **design only**, as requested. Its earlier exploratory lower confidence bound (`1.4136`) remains in its historical report; it is not pooled into or reused as a qualification outcome. The initial `64,700,000` block and the previous 2× revision at `64,800,000` remain separately reported historical baseline blocks.

The 2,000-profile analytic pole screens use design seed `64,900,000` and no nonlinear process rollouts. Two candidate range screens have been recorded in [`H4_B3_FAMILY_DESIGN_SCREEN.md`](H4_B3_FAMILY_DESIGN_SCREEN.md). At most three range-design iterations are allowed in total; two have been used for the analytic reserve-fraction design, leaving at most one design-only iteration if the fresh qualification fails. Any further change must be recorded in a new dated amendment before use of another qualification block.

## 2. Frozen candidate family

Use `range_mode="source_relative"`. Cycle through the full-ODE identified product/operating-regime source rows; independently draw the per-channel positive parameters log-uniformly around the identified value for that source row:

- `K`: source value divided/multiplied by `3`.
- `T1/T2`: source fit unchanged (`1×`); no extra time-constant expansion.
- `theta`: positive source fit divided/multiplied by `3`, capped at the reduced-model bound of `12` ticks.
- If source `theta` is exactly zero at the `0.25`-tick fit-grid boundary, use `[0, 0.75]` ticks. This is a declared synthetic resolution-floor stress, not a measured delay. `theta` remains an effective response-delay proxy, not a sensor-delay measurement.
- Preserve the existing level-0 independent-channel family, control-polarity values and actuator/noise configuration. Do not introduce level-1 coupling or additional dynamics in this qualification.

The selected factors produce a design-only new reserve-crossing fraction of `46.4%` (`95% Wilson interval [44.2%, 48.6%]`) for the joint `K+theta` change, under the explicitly provisional `rho=0.99` indicator. That indicator is not an official gate: the screen also records pre-existing unsaturated linear reserve violations, including base `x3 rho=7.0108`. The pole result is not a nonlinear stability verdict and does not change any registered family qualification rule.

## 3. Baseline-only qualification rule

Run once on the frozen candidate family with 20 profiles per scenario for `S1`, `S2`, and `S3`, four paired sensor-noise replicates per profile, and the same fixed-base incremental PI versus profile-tuned incremental-PI expert:

- Statistic: ratio of mean `IAE_fixed_PI / IAE_expert` (not mean of per-profile ratios).
- Uncertainty: average paired noise seeds within each profile, then bootstrap profile clusters stratified by scenario; report the one-sided 95% lower confidence bound.
- PASS iff the lower bound is at least `1.5` and the profile-tuned expert has zero divergent profiles. The numeric qualification threshold is unchanged; the implementation must apply exactly these two registered PASS conditions.
- The absolute IAE-gap confidence interval is descriptive only and does not add a separate qualification condition.
- If the family is not qualified, learner closure gates remain `UNDEFINED`; do not fit or inspect a policy. Any remaining design iteration uses only the design block, a new hash-bound amendment, and a fresh unused qualification block.

Earlier qualification records are never pooled. The fresh qualification must write `diagnostics/h4_b3_reduced_family_qualification_B3_20261207_run1.json` and preserve per-profile provenance, profile hashes, means, bootstrap interval, and divergence counts.

## 4. Frozen seed manifest

Root blocks are reserved as follows and must not overlap:

| Role | Root seed block | Use |
|---|---:|---|
| Design | `64,900,000` | Already used for design only; not qualification. |
| Qualification attempt 1 | `65,000,000` | One-use fresh baseline qualification. |
| Training | `65,100,000–65,199,999` | Reserved and closed in this task. |
| Validation | `65,200,000–65,299,999` | Reserved and closed in this task. |
| Final | `65,300,000–65,399,999` | Sealed; not accessed. |
| Qualification retry, only if a new design amendment is approved | `65,400,000` | Unused reserve; cannot be used to revise attempt 1. |

For qualification root `65,000,000`, the existing evaluator derives profile sampling roots as `65,010,000 + scenario_index`, paired sensor-noise seeds as `65,020,000 + scenario_index*100 + replicate`, and bootstrap seed `65,090,001`. Do not change these derivations after the first qualification. A repository search found no prior use of the reserved qualification/train/validation/final root values.

## 5. Provenance and authorization boundary

- Identification source: `diagnostics/h4_b3_reduced_model_identification_20261207_run4.json`, SHA-256 `708cfdfa8ad9a838a9973db200c972dbdaecfa7cd9a81eba954d9d069ef8c00b`.
- Candidate range screen: [`H4_B3_FAMILY_DESIGN_SCREEN.md`](H4_B3_FAMILY_DESIGN_SCREEN.md); both machine-readable iterations and the reproducibility rerun are linked there.
- Frozen implementation base commit: `f2fbc23645684c30e8d1c724bf593e8e4f75dfee`.
- Frozen source SHA-256 values:
  - `plant_reduced.py`: `AFB1C1DC7599DE2C1A13F9D7E1C3C51E591AF80255D94ED4604296A54D724C3F`
  - `h4_experts.py`: `91059B65021420BF4314F8752F1E961F6FF12112A61DEFBA75FCA59C5E6FC0EC`
  - `h4_b3_rollouts.py`: `9D11869CD1C01E16DC3FC2C1795045640BE0427A98C3FF2C470A6E774323300B`
  - `tools/qualify_b3_reduced_family.py`: `1CDD0BB9DB46EB6AC77C73FE9CABB3495F9B0B977204D226E8AC0323CA68783C`
  - `tools/analyze_b3_fixed_pi_stability.py`: `6118B3FFB4FA16955798DE98899D9361CC14D3ED8691427F1A16502B8093FB6C`
  - `ensemble/acceptance/test_h4_b3_reduced_family.py`: `57E0F103C28F3B8253D2D879F257EECED0F1C5DF23BC1F5A8018B26B0BB2C1C6`
- `prereg-B3` must point to the frozen amendment commit and be pushed before the qualification seed is consumed. The tag target and full commit hash must be recorded with the qualification result.
- After baseline qualification, report its result and stop before neural sanity/training. A separate user/supervisor decision is required to start level-0 overfit/family/DAgger sanity. Level 1/2, main training, control/final, `N=300`, and production weights remain untouched.
- Full `plant_equations.py` remains the detailed Level-2 transfer model; B3 robustness evidence, if later obtained, is limited to this declared synthetic reduced family. Real-equipment readiness is not claimed.
