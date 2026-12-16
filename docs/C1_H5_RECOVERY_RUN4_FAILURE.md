# C1 H5 recovery run 4 — technical preflight failure

**Status:** `NOT EVALUATED / TECHNICAL FAILURE`, not a scientific H5 FAIL.  
**Recovery run:** 4, seed `178,000,003`; post-run status `run_count=1`.

## What happened

- The pre-run data check compared the decoded round-3 sequence dataset SHA-256 with the compressed NPZ file SHA-256. The values have different definitions, so the check raised `ValueError: saved round-3 DAgger labels differ from the frozen recovery input`.
- The recovery seed was marked consumed before this check. No optimizer update, recovery checkpoint, paired evaluation row, H5 gate result, validation metric, or independent-test metric was produced.
- The original three DAgger datasets, round-2 checkpoint, H5 run-3 failure, and read-only audit remain preserved; no files were overwritten.

## Recovery status

Amendment 17 corrects the distinction between NPZ file hash and decoded dataset-content hash. Recovery run 5 uses fresh seed `178,000,004`, verifies the round-3 NPZ against both the frozen file hash and H5 registry content hash before consuming the seed, then resumes only the missing 1,000-update DAgger round. The paired train-only evaluation block remains reserved; validation and independent-test blocks remain sealed.

Machine-readable evidence: `diagnostics/c1_h5_dagger_recovery_result.json` and `diagnostics/c1_h5_dagger_recovery_registry_revision2.json`.