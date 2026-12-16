# C1 H5 DAgger recovery amendment 13

**Date:** 2026-12-09  
**Status:** author DRAFT, before recovery training; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_12_H5_DAGGER.md`  
**Purpose:** complete the one H5 DAgger pipeline after a technical failure during its final optimizer stage, without repeating collected rollouts.

## H5 run-3 technical state

- DAgger rollout datasets for rounds 1–3 are atomically saved and finite (`3,840` windows each); rounds 1–2 completed their 1,000 updates and checkpoints.
- The run-3 failure occurred before a round-3 update summary/checkpoint and before paired H5 evaluation. The failure record is `NOT EVALUATED / TECHNICAL FAILURE`, error string `tuple index out of range`; no H5 gate result exists.
- A read-only audit verified aggregate batch forward/loss, backward/gradient clipping without optimizer step, finite dataset arrays, and 100 memory-telemetry probes. These tests did not update weights or read validation/test.
- The exact failure origin is not proven. The telemetry helper is now best-effort so an OS memory-query exception cannot abort training; recovery logging records full traceback.

## One permitted continuation

- Continue from the saved round-2 checkpoint `h5_dagger_2_latest.pt`, aggregate the three already saved DAgger datasets, and execute only the third round’s registered `1,000` updates with fresh training RNG seed `178,000,003` in a new recovery directory. Do not recollect or replay rollout noise `175,000,000–175,000,479`; those blocks are consumed and their dataset hashes are frozen.
- The paired train-only evaluation block `176,000,000–176,000,159` remains reserved because no evaluation metric was calculated. Compare the recovered DAgger policy with run-2 BC on paired common seeds; use the unchanged H5 gates and bootstrap seed `177,000,000`.
- Before recovery update, create and verify a recovery-specific SHA-256 manifest/registry covering H5 run-3 failure state, round datasets/checkpoints, run-2 checkpoint, current source/tests, Amendment 13, and seed ledger. Run count is exactly one recovery; if it fails technically or scientifically, stop without another retry.
- Validation, independent-test, control/final, Level 1/2, `N=300`, and production weights remain untouched. Only a frozen train-only H5 PASS may proceed to the parent validation protocol.