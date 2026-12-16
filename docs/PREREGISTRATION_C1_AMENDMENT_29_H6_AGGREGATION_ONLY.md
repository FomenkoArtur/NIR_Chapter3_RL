# C1 H6 evaluation aggregation-only amendment 29

**Date:** 2026-12-10  
**Status:** author DRAFT, before summary calculation; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_28_H6_EVALUATION_RECOVERY.md`

## H6 evaluation record

- The H6 candidate was evaluated once on all eight registered train profiles and fresh paired evaluation-noise block `184,000,000–184,000,159`; all eight per-profile JSON rows were atomically saved and the registry marks the block `consumed`.
- The evaluation entry point then raised `NameError` in the final aggregate step because `H6.h6_gate_status` was not imported. The registered paired-improvement bootstrap was computed in memory immediately before the error, but its aggregate result was not persisted; no aggregate PASS/FAIL was written. No profile was rerun, and validation/independent-test remain sealed.
- After the one-use evaluation freeze, `ensemble/acceptance/test_c1_h6_eval_recovery.py` received a CLI-help regression assertion for the new aggregation script. The post-run source audit must report this test-only hash difference; the evaluator/model/plant/training inputs are required to match exactly.

## Allowed repair

- Add a separate aggregation-only tool that validates the frozen evaluation manifest/registry, all eight profile-row SHA/source bindings and exact seed arrays, then reconstructs ratio-of-means closures, the profile-cluster bootstrap and unchanged H6 gates.
- The paired bootstrap uses registered seed `184,001,000`; because that deterministic bootstrap was already computed once from the same saved rows before the error, reconstruction must reproduce that exact draw and must not allocate a new bootstrap seed or claim an independent resample. The tool must not call the plant, controller, random rollout, optimizer, or load any validation/independent-test data.
- Record the aggregation tool hash and result as post-evaluation evidence. If any row/hash/seed is missing or inconsistent, report `NOT EVALUATED / TECHNICAL FAILURE` and keep holdout sealed; do not repeat the consumed block.