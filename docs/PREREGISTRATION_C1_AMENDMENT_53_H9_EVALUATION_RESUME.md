# C1 H9 run-9 train-only evaluation recovery amendment 53

**Date:** 2026-12-11  
**Status:** author DRAFT, before any H9 train-only evaluation metric; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_52_H9_CLASS_CONDITIONED_DAGGER.md`

## H9 run-9 state

- H9 completed all registered learner updates (`8,000` family BC + `3,000` DAgger) and saved the candidate checkpoint. The first train-only evaluation stopped before loading a baseline because the runner referenced `Freeze.RUN2_CHECKPOINT` instead of the frozen `G1_RUN2_CHECKPOINT` attribute.
- No train-only evaluation profile/noise metric, paired gate, validation metric or independent-test metric was produced. H9 run count remains one; candidate/checkpoints and all training blocks are preserved.
- H9 paired evaluation block `193,002,000–193,002,159` and bootstrap block `193,004,000–193,013,999` remain unconsumed; H9 learner budget is exhausted.

## Evaluation-only continuation

- Correct the frozen comparator path and create a separate evaluation-only manifest binding the H9 training manifest, candidate hash, comparators, evaluator and fresh evaluation block.
- Do not train, update, reinitialize, or alter the H9 candidate. Evaluate the already frozen candidate once on the registered eight train profiles with paired noise and unchanged H9 gates.
- Validation and independent-test remain sealed regardless of the train-only result. A further technical failure ends H9 with `NOT EVALUATED / TECHNICAL FAILURE`; there is no second evaluation block or learner run.