# C1 H13 run 13 — technical failure record

**Status:** `NOT EVALUATED / TECHNICAL FAILURE`; no H13 train-only controller metric exists. The single registered H13 run budget is exhausted and will not be retried under Amendment 66.

## Observed failure

- The family-BC stage completed `8,000` updates and its checkpoint/dataset were saved.
- DAgger round 1 stopped before any rollout or learner update. `tools/run_c1_h13.py` passed a 3-D noise array `(profiles, scenarios, repeats)` to `collect_dagger_sequences`, whose `build_rollout_batch` interface requires a per-repeat 2-D `(profiles, scenarios)` array. The frozen traceback is `ValueError: noise_seeds must have shape (profiles, scenarios_per_profile)`.
- The registry marks the round-1 DAgger rollout block `203,001,000–203,001,159` consumed/reserved before this shape check; do not reuse it. No DAgger dataset, balanced sampler draw, DAgger optimizer update, H13 paired evaluation metric, validation, or independent-test metric was produced.
- Family-BC demo block `203,000,000–203,000,159` was consumed. Remaining H13 DAgger rounds, sampler, optimizer and train-evaluation blocks were not used; the single H13 run attempt remains spent.

## Interpretation and boundaries

This is a technical pipeline failure, not a scientific H13 PASS/FAIL. The supervised gain-estimation hypothesis is therefore `NOT EVALUATED`; the family-BC checkpoint is not a qualified candidate. H13 history is preserved, H14 must use its own DRAFT and fresh disjoint seed blocks. Validation/independent-test remain sealed; production `controller_rl.pt` is unchanged.