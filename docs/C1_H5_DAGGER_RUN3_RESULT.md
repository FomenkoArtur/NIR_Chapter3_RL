# C1 H5 DAgger run 3 — technical status

**Status:** `NOT EVALUATED / TECHNICAL FAILURE` during the third DAgger round. This is not a scientific H5 PASS or FAIL.

## What completed

- Run 2 BC checkpoint was loaded; DAgger rollout datasets were atomically saved for rounds 1–3, each with 3,840 finite history windows.
- DAgger rounds 1 and 2 each completed their 1,000 updates and checkpoints.
- Round 3 reached `train_updates`, but failed with `tuple index out of range` before any round-3 update summary/checkpoint. The run registry reports `completed_dagger_rounds=2`, `active_round=3`; no paired H5 evaluation was started.
- The round-3 training dataset SHA-256 is `11eaac8457f3accf70739829510ffcc772e0e1cdf2842e9cad36893ef9bc1c25`; the saved round-2 checkpoint SHA-256 is `d3bd5b653eb96b3d12fafb580f61e6c768bc98e1b545bc490906da071b1560f2`.

## Read-only diagnosis

`diagnostics/c1_h5_dagger_failure_readonly_audit.json` records that the round-3 batch forward/loss, backward/gradient clipping without optimizer step, and 100 memory-telemetry probes pass. The exact runtime origin remains unknown because the failed runner stored only the exception text, not a traceback. No extra optimizer step was taken during this audit.

## Holdout and recovery status

- H5 paired train-only evaluation seeds `176,000,000–176,000,159` remain unconsumed; validation/independent-test, control/final, and `N=300` remain unopened.
- No H5 gate result or candidate was produced. Production weights are unchanged.
- Amendment 13 DRAFT proposes one technical continuation: load the saved round-2 checkpoint and saved DAgger datasets, perform only the missing round-3 1,000-update stage using a fresh recovery RNG seed, and evaluate once on the still-reserved paired train-only block. Recovery is not frozen or launched yet.
