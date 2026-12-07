# B3 amendment 1 — baseline-only family revision

**Date:** 2026-12-07  
**Status:** Authored before any B3 policy fitting; confirmation by the research supervisor is pending.  
**Scope:** Baseline-only revision of the synthetic reduced-model family; no CNN outcomes were loaded or inspected.

## Reason for amendment

The first B3 baseline-only qualification used the identified fit ranges expanded by `1.5×`, 20 profiles per scenario, four paired sensor-noise seeds, and the unchanged qualification rule. It produced fixed/expert mean IAE ratio `1.6590`, but the one-sided 95% profile-clustered lower bound was `1.4922`, just below the registered `1.5`; both fixed and expert divergence counts were `0`. The network was not loaded and no policy outcome was evaluated. Under `PREREGISTRATION_B3.md`, this family is not qualified, and closure gates are `UNDEFINED` until a baseline-only revision is qualified.

## Single revised family definition

- Keep the qualification rule unchanged: one-sided 95% profile-clustered lower bound for `mean(IAE_fixed_PI)/mean(IAE_expert) >= 1.5`, with zero divergent expert profiles.
- Derive positive `K`, `T1`, and `T2` bounds from per-channel extrema in the frozen full-ODE identification report `diagnostics/h4_b3_reduced_model_identification_20261207_run4.json`; use lower bound `observed_min/2` and upper bound `observed_max*2`.
- Derive `theta` from the observed fitted delay range, padding both ends by two identification-grid steps (`0.5` tick total per side) and clipping to the registered identification search interval `[0,12]` ticks. This is an effective response-delay proxy, not a measured physical sensor delay.
- Preserve source-product/operating-regime cycling, Level 0 independent channels, bounded nonzero sensor noise, S1–S3 limited disturbances, sample size (20 independent profiles per scenario), four paired noise replicates, and stratified profile bootstrap (`10,000` resamples).
- Use fresh baseline-only profile seed block `64,800,000`, disturbance block derived by `+10,000`, and sensor block derived by `+20,000`; none overlaps the prior family-qualification block beginning `64,700,000`.
- This is the one permitted family revision. If its qualification fails, stop B3 learning sanity as `UNDEFINED`; do not widen/reselect the family again using network or outcome data.

## Freeze and boundaries

The expanded ranges and each sampled profile hash must be stored in the qualification JSON. Before any B3 learning sanity, freeze this amendment, the identification report, reduced model, incremental expert, evaluator and split/seed manifest in a pre-training commit tagged `prereg-B3`. Do not run the main training budget, open control/final, perform `N=300` certification, or update production weights. Full-ODE Level 2 remains descriptive transfer only and is permitted only after the reduced-model sanity sequence passes.
