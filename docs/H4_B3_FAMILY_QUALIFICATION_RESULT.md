# B3 reduced-family baseline qualification

**Date:** 2026-12-07

**Status:** baseline family **PASS**; author-DRAFT protocol, supervisor confirmation pending. This is not a learner result or a real-equipment claim.

## Frozen protocol and scope

The source-relative B3 family and baseline-only rule were frozen before evaluation in [`PREREGISTRATION_B3_AMENDMENT_2.md`](PREREGISTRATION_B3_AMENDMENT_2.md), commit `6880c56c4fd0c4874f4beac01e323cd3f052a2a4`, annotated tag object `5be7c53af8578787a8209d087dafafbb61684042`, tag [`prereg-B3`](https://github.com/FomenkoArtur/NIR_Chapter3_RL/tree/prereg-B3). The remote tag was verified before consuming qualification seed `65,000,000`.

This qualification used the declared source-relative family: `K×3`, no additional expansion of identified `T1/T2`, and `theta×3`; exact zero-boundary `theta` fits use the declared synthetic `0.25`-tick resolution floor. It contains 20 independent profiles for each of `S1/S2/S3` and four paired noise replicates per profile. Earlier blocks `64,700,000`, `64,800,000`, and exploratory `64,900,000` remain separate and were not pooled.

The registered statistic is the ratio of mean `IAE_fixed_PI / IAE_expert`, with profiles as bootstrap clusters and paired noise seeds averaged inside profile. PASS requires a one-sided 95% lower confidence bound of at least `1.5` and zero expert-divergent profiles. The absolute gap CI is descriptive only. No neural policy was loaded or evaluated.

## Results

| Measure | Result |
|---|---:|
| Independent profiles | `60` (`20 × 3 scenarios`) |
| Paired noise replicates per profile | `4` |
| Fixed base PI mean IAE | `135.7394` |
| Profile-tuned incremental-PI expert mean IAE | `56.4708` |
| Ratio of means, fixed PI / expert | `2.4037` |
| Profile-clustered two-sided 95% CI for ratio | `[1.8124, 3.1318]` |
| One-sided 95% lower confidence bound | `1.8889` |
| Descriptive 95% CI for absolute IAE gap | `[49.1250, 112.8832]` |
| Fixed PI divergent profiles | `0/60` |
| Expert divergent profiles | `0/60` |
| Baseline family qualification | **PASS** |

The fixed PI is materially worse on this declared synthetic family, and the expert meets the registered non-divergence requirement. This PASS qualifies only the baseline family for the next protocol decision; it does **not** show that a CNN learns, adapts, or regulates the family.

## Delay-floor sensitivity (design-only; qualification unchanged)

Because zero-boundary delay fits use a synthetic `0.25`-tick floor, a separate paired design-only sensitivity was run at floors `0`, `0.25`, and `0.5` ticks. It uses design seed `64,900,001`, 20 profiles per scenario, four paired noise replicates, and 2,000 analytic profiles per floor. It does not reuse the one-use qualification seed, inspect learner outcomes, or replace the qualification result above.

| Synthetic zero-fit `theta` floor | Design ratio of mean IAE (fixed PI / expert) | One-sided profile-bootstrap lower 95% bound | New `K+theta` reserve-crossing profiles | Wilson 95% interval |
|---:|---:|---:|---:|---:|
| `0.00` ticks | `2.0140` | `1.6544` | `856/2000` (`42.80%`) | `[40.65%, 44.98%]` |
| `0.25` ticks | `2.2295` | `1.8345` | `961/2000` (`48.05%`) | `[45.87%, 50.24%]` |
| `0.50` ticks | `2.5361` | `2.1169` | `1387/2000` (`69.35%`) | `[67.29%, 71.33%]` |

The baseline ratio remains above the family-design ratio threshold in all three design variants, with no fixed-PI or expert divergence in these 60-profile sensitivity samples. The reserve-crossing fraction is sensitive to the synthetic floor: the `0.25`-tick result is near the upper edge of the intended `30–50%` design range, while `0.5` ticks moves well above it. This supports describing the floor as a consequential modeling assumption, not as an identified physical delay. The exact qualification remains the one-use `65,000,000` result above (`2.4037`, lower bound `1.8889`); none of these sensitivity calculations requalifies or changes it. `rho=0.99` remains a design diagnostic only, never an acceptance gate.

## Reproducibility and boundaries

- Machine-readable episode table: [`../diagnostics/h4_b3_reduced_family_qualification_B3_20261207_run1.json`](../diagnostics/h4_b3_reduced_family_qualification_B3_20261207_run1.json), SHA-256 `B3BB3226DE73BFBC4875153037760222A47DD37449FF0CD06A039BFA799EA76C`.
- Machine-readable design sensitivity: [`../diagnostics/h4_b3_delay_floor_sensitivity_design_20261208.json`](../diagnostics/h4_b3_delay_floor_sensitivity_design_20261208.json); seed and source hashes are embedded in the JSON.
- Qualification seed `65,000,000` is consumed and must not be reused. Train, validation, and final blocks remain reserved and untouched.
- No overfit/family/DAgger neural sanity, training, Level 1/2 transfer, control/final evaluation, `N=300` certification, or production-weight update was performed.
- The full ODE remains Level 2 descriptive transfer only. This evidence concerns the declared reduced synthetic family, not a factory population.
- Author-DRAFT and supervisor confirmation pending; CUDA hardware and real equipment have not been tested.