# C1 H10 evaluation family-BC checkpoint binding amendment 60

**Date:** 2026-12-12  
**Status:** author DRAFT, before any H10 train-only metric; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_59_H10_EVALUATION_RESUME.md`

## H10 evaluation technical state

- Evaluation freeze revision 2 verified; the first evaluator invocation loaded the registered profile/baseline context but stopped while constructing the H10 family-BC comparator because it requested `Freeze.FAMILY_BC_CHECKPOINT` instead of the existing `Freeze.FAMILY_BC` path.
- No train-only profile row or metric was produced; evaluation seed status remains `reserved`. The H10 candidate, one-run training budget, comparators and acceptance gates are unchanged.

## Revision-3 same-block evaluation continuation

- Bind the family-BC comparator to its frozen checkpoint path and create a revision-3 evaluation manifest/registry including revision 2 and this technical failure.
- Reconcile the zero-metric attempt count to zero while preserving its technical record; use the same H10 candidate and reserved evaluation block exactly once.
- No training/checkpoint changes. If another technical failure happens after any evaluation row/metric is saved, stop; no further evaluation block or holdout is authorized.