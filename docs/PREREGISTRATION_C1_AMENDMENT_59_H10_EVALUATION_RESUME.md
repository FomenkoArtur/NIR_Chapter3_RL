# C1 H10 run-10 paired evaluation recovery amendment 59

**Date:** 2026-12-12  
**Status:** author DRAFT, before any H10 paired metric; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_58_H10_CLASS_PARAMETER_CONDITIONED.md`

## H10 run-10 state

- H10 completed the registered `8,000` family-BC + `3×1,000` DAgger updates and saved its candidate checkpoint.
- The first train-only evaluation stopped before loading the first comparator because the runner requested `Freeze.RUN2_CHECKPOINT`; the frozen H10 registry exposes `G1_RUN2_CHECKPOINT`.
- No train-only profile/noise metric, paired gate, validation or independent-test result was produced. The H10 evaluation block `195,002,000–195,002,159` remains reserved; the learner run/update budget is complete.

## Same-candidate evaluation continuation

- Freeze a separate evaluation-only source manifest over the training manifest/registry, technical-stop result, H10 candidate/checkpoint hash, comparator checkpoints, profile registry, corrected evaluator and unchanged gate code.
- Do not train, update, reinitialize or replace the candidate. Correct only the comparator path and run the already registered paired train-only evaluation once on the fresh H10 evaluation block.
- The evaluation attempt is one-use; if a profile metric is written and a technical failure follows, stop. Do not open validation or independent-test unless all unchanged train-only H10 gates PASS and the candidate is frozen.