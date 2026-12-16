# C1 H6 evaluation-only recovery amendment 28

**Date:** 2026-12-10  
**Status:** author DRAFT, before the next evaluation metric; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_19_H6_FAMILY_BC_DAGGER.md` and Amendments 20–27.

## H6 training outcome retained

- The single H6 run 6 completed family BC (`8,000` updates) and three DAgger rounds (`3,000` updates). Its final candidate checkpoint is preserved.
- The first paired train-only evaluation stopped before reading a profile or calculating an IAE because the runner referenced missing `Freeze.G0_RESULT`. The registry marked its evaluation block `181,002,000–181,002,159` consumed before the failure; there are no per-profile rows and no H6 gate result. Retire that block and do not reuse it.
- Validation and independent-test blocks remain sealed. No retraining, checkpoint selection or model weight change is authorized by this amendment.

## One evaluation-only continuation

- Add a small evaluation entry point with an explicit G0 robust-PID artifact path; load the already frozen H6 DAgger candidate, H6 family-BC snapshot, run-2 BC and H5 DAgger comparators without training.
- Use fresh paired train-only evaluation noise `184,000,000–184,000,159` (8 profiles × 5 scenarios × 4 repeats) and profile-cluster bootstrap seeds `184,001,000–184,010,999`. These blocks are disjoint from all earlier C1/H5/H6 seeds, validation and independent-test.
- Preserve the H6 train gates unchanged: overfit closure `>=0.90`, family ratio-of-means closure `>=0.70`, no divergence, maximum S4 FA `<=0.02`, and one-sided profile-cluster LCB95 of paired IAE improvement vs run-2 BC `>0`.
- Create-only evaluation manifest/registry and read-only verification are required before the first metric. Save each profile row atomically; one evaluation pass only, no tuning/repeat. If H6 is `FAIL`/`UNDEFINED`, keep validation/test sealed. A train-only `PASS` allows a separate validation candidate-freeze step; it does not itself authorize holdout access.