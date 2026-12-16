# C1 H12 run-12 train-only evaluation recovery amendment 65

**Date:** 2026-12-12  
**Status:** author DRAFT, before any H12 train-only metric; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_64_H12_ADAPTIVE_LATENT_DAGGER.md`

## H12 run-12 technical state

- H12 completed its registered `8,000` family-BC + `3×1,000` adapter-DAgger updates and saved the candidate checkpoint.
- The first paired train-only evaluation stopped before loading the first comparator because the runner referenced `Freeze.RUN2_CHECKPOINT`, which is not exported by the H12 freeze module.
- No train-only profile/noise metric was produced; H12 evaluation seed block `199,002,000–199,002,159` remains reserved. The learner run is complete; validation and independent-test remain sealed.

## Same-candidate evaluation-only continuation

- Bind explicit G1/H5/H6/H7/H8/H9/H10/H11 comparator paths and create a separate evaluation-only source/seed manifest over the training freeze, candidate, comparators and corrected evaluator.
- Do not train, update, reinitialize or replace the H12 candidate. Use the same still-reserved train-only evaluation block exactly once with unchanged H12 gates.
- The evaluation block is one-use; if a profile metric is saved and another technical failure follows, stop. Do not retry evaluation or open validation/independent-test under this amendment.