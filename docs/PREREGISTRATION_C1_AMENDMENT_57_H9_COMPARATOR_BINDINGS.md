# C1 H9 evaluation comparator-binding correction amendment 57

**Date:** 2026-12-12  
**Status:** author DRAFT, before any H9 train-only metric; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_56_H9_G0_EVALUATION_BINDING.md`

## Record

- H9 evaluation revision 4 is verified and remains in `evaluation_attempt_count=0`, `evaluation_seed_status=reserved` state. No H9 profile row or metric has been generated.
- A source audit found the evaluator requests frozen comparator paths not exported by the evaluation-freeze module; the problem is pre-evaluation binding, not a controller result.

## Revision-5 evaluation freeze

- Export/hash-bind G0 gains, the fixed-PID run-2 checkpoint, H5/H6/H7/H8 comparator checkpoints, and H9 family-BC checkpoint in addition to the H9 candidate.
- Preserve revision-4 manifest/registry, prior zero-metric failures, candidate SHA and the single reserved evaluation block. Revision 5 uses the same eight train profiles and seeds; no training, threshold, objective, or comparator role changes.
- Verify the full frozen input set before evaluating. Any further technical failure before the first profile leaves the seed block unused; after any evaluation row/metric is saved, stop without retry.