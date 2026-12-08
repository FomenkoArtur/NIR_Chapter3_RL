# B3 Amendment 3 — level-0 sanity protocol

**Date:** 2026-12-08  
**Status:** Authored before the exact-parity and learner sanity runs; supervisor confirmation is pending. This is not supervisor approval.  
**Scope:** This amendment fixes the missing, finite sanity budget and makes the already specified gates executable. It does not change the scientific hypothesis, family, qualification result, thresholds, or main-training protocol. It also corrects the sanity runner to apply the already specified step-reference excitation to level-0/1 training rollouts as well as their validation counterparts; it does not add a new excitation mechanism or alter the B3 family.

## Frozen basis and provenance

- Published baseline family protocol: tag `prereg-B3` resolves to commit `6880c56c4fd0c4874f4beac01e323cd3f052a2a4`.
- Current pre-run source base: commit `7da85f1b9fbd02b6e84b3e6d946006699fe68193`.
- Parent B3 protocol SHA-256: `43A2156AEA0D42F2B7E97AE0DCF94ED5E6A0A933CC5CA4099BA164DBF6015D8B`.
- One-use baseline qualification JSON SHA-256: `B3BB3226DE73BFBC4875153037760222A47DD37449FF0CD06A039BFA799EA76C`.
- Design-only delay-floor sensitivity JSON SHA-256: `491A04B38A0575CE7FB3FDCA00520573673B329A2C631FABB163E97A05B4D196`.
- Frozen implementation SHA-256: `h4_b3_sanity.py` `F8FF9B7E59C8844D7108215039D1F02CC51024DED5C822AE27D1453ABFB757C0`; corrected `h4_sanity.py` `5B036D41F1BBF63F016C2FACA12D0458C82BB0A839E58C7101E4FA7704011DEF`; `h4_b3_experts.py` `E1EFA226E82A03E63BC7DD4AA1F0C4032404FD77BB6F423A50090F34E18A98EA`; `h4_b3_rollouts.py` `4C1A6B10A9BB0E7D852249E7299B74EC19E81D3493D83D9AC5DE573BAF081883`; `h4_policy.py` `4FD89980463C32FDE0902350B50A72F28EE1E3D206006F1A17D746F1785D93C9`; `plant_reduced.py` `AFB1C1DC7599DE2C1A13F9D7E1C3C51E591AF80255D94ED4604296A54D724C3F`; `tools/qualify_b3_reduced_family.py` `F19CE6E241EB724339CE6F01FE013089E4EB4D99B0D7BF144D3AF1B173A88071`; delay-floor analyzer `tools/analyze_b3_delay_floor_sensitivity.py` `57D371EE265DA052EA7C015EBDE9AB098D6279A6132225C9B64BA01CDC4368CC`; exact-parity test `ensemble/acceptance/test_h4_b3_reduced_family.py` `045B97C1FFAA773D0519BFE9CD7DD8B48A05D1E52D4707B0F40228D3E24FAB2B`; excitation regression `ensemble/acceptance/test_h4_experts_sanity.py` `DB66C7094F9359D232C852701C4D89534FF6B4ED5CCBDE35BA7CE4C5117A7326`.
- The amendment file's own SHA-256 must be recorded in the pre-run sanity report before the first parity or learner run. The report must also record the exact invocation and final source hashes. No source or criterion edits are allowed after that record without a new dated amendment.

## Qualification and sensitivity remain unchanged

The one-use qualification remains the baseline-only result on root seed `65,000,000`: ratio of mean `IAE_fixed_PI / IAE_expert = 2.4037`, one-sided profile-clustered lower 95% bound `1.8889`, and zero fixed-PI/expert divergences. The design-only synthetic delay-floor sensitivity is reported separately: floors `0 / 0.25 / 0.5` ticks gave descriptive IAE ratios `2.014 / 2.229 / 2.536` and new `K+theta` reserve-crossing fractions `42.80% / 48.05% / 69.35%`, respectively. The `0.25`-tick floor is synthetic; the `rho=0.99` reserve screen is diagnostic only and is not an acceptance criterion. Neither sensitivity data nor the qualification seed may be reused as learner evaluation data.

## Ordered gates and fixed one-run budget

Run only reduced-model level 0 and stop at the first `FAIL` or `UNDEFINED`; do not retry or tune against the result.

1. **Exact PI parity, before learner fitting:** run `test_b3_linear_policy_matches_incremental_expert_through_saturation_and_slew` in `ensemble/acceptance/test_h4_b3_reduced_family.py`. The manually initialized linear bypass must match every raw expert request within absolute `1e-6`, produce IAE difference at most `1e-6`, and match applied commands within `1e-12` with amplitude and slew limits active. On failure, stop and diagnose only the interface; no learner fit or sanity gate may start.
2. **Single-profile privileged overfit:** one profile, scenario `S1`, exactly `160` epochs, no more than one run. Step-reference excitation is enabled during training and evaluation, with the same profile/disturbance/reference and 20 distinct, pre-reserved sensor-noise evaluation seeds. PASS requires defined gap closure `>=0.90` and zero policy divergences. The registered runner's closure numerator and denominator must both be reported.
3. **Privileged family:** run only after overfit PASS; exactly 8 validation profiles spanning the registered `S1`–`S5` scenarios, exactly `100` epochs, no more than one run. Step-reference excitation is enabled in both training and validation collection (S4 remains unexcited by the environment rule). PASS requires defined closure `>=0.70` and zero policy divergences. Report privileged-policy results and channel-wise parameter-identification metrics separately.
4. **DAgger/adaptation:** run only after family PASS; exactly `10` adaptation rounds, no more than one run. Step-reference excitation is enabled on the registered training profiles. Compare the adapted policy with the privileged policy on the same validation profiles and seeds. PASS requires defined retained improvement `>=0.90` and zero divergences. Report adapted-policy results and per-channel `K`, `T1`, `T2`, and `theta` identification metrics separately.

The `run_level_sanity` implementation is the sole orchestrator and must stop before family on overfit `FAIL/UNDEFINED`, and before DAgger on family `FAIL/UNDEFINED`. An `UNDEFINED` result is not a pass and blocks the next stage. No additional tuning, training, or retries are authorized by this amendment.

## Seed manifest and prohibited data

All sanity randomness uses the reserved root block `[66,000,000, 67,000,000)`, disjoint from design (`64,900,000`), one-use qualification (`65,000,000`), registered train (`65,100,000–65,199,999`), validation (`65,200,000–65,299,999`), and sealed final (`65,300,000–65,399,999`). The B3 runner's current level-0 substreams are:

- Overfit train: profile `66,000,000`, disturbance `66,000,101`, training sensor `66,000,201`; model initialization `66,000,010`. Its 20 paired evaluation sensor seeds are `66,710,000–66,710,019`; profile and disturbance remain fixed by design for this single-profile overfit test.
- Family train: profile/disturbance/sensor `66,300,000 / 66,301,000 / 66,302,000`; model initialization `66,000,020`.
- Family validation: profile/disturbance `66,400,000 / 66,401,000`; four paired sensor seeds `66,402,000–66,402,003`. Controller/evaluation seed offsets are fixed by the runner (`+30`, `+40`, `+50`, `+60`, each with replicates `0–3`).
- DAgger: ten round roots `66,500,000–66,500,009`, with the registered profile set held fixed and per-round disturbance/sensor streams offset by `+1,000 / +2,000`. Adapted-policy evaluation uses the same family validation profiles and the same four validation sensor seeds as the privileged comparison.
- Parameter identification diagnostics use the reserved validation profile/disturbance/sensor streams rooted at `66,800,000 / 66,801,000 / 66,802,000`; if DAgger fails, its additional diagnostic uses profile `66,400,000`, disturbance `66,601,000`, and sensor `66,602,000`.

These seed assignments are fixed for pairing and reproducibility. They do not consume or expose control/final. Existing B2 and earlier B3 sanity records remain historical and are not pooled with this run.

## Stop boundary

This amendment authorizes only the parity regression and the ordered, one-run level-0 sanity sequence. It does **not** authorize the main H4 training budget, Level 1/2, full-ODE transfer, control/final access, `N=300` certification, production-weight changes, or claims about real equipment. The main budget remains blocked unless all three sanity gates PASS and a separate decision authorizes it. All statuses, numerator/denominator values, seeds, profile IDs, parameter-identification metrics, source/protocol hashes, and telemetry must be written to `docs/H4_SANITY_RESULTS.md` and a new machine-readable diagnostic without overwriting historical files.
