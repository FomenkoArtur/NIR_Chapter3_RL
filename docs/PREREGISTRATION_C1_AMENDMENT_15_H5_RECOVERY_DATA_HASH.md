# C1 H5 recovery amendment 15 — saved DAgger data hash correction

**Date:** 2026-12-10  
**Status:** author DRAFT, before recovery training; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_14_H5_RECOVERY_PREFLIGHT.md`

## H6 technical stop

- Recovery attempt H6 stopped before any optimizer update because the runner compared the manifest’s `round3_dataset_sha256` (compressed NPZ file hash) with the in-memory sequence-dataset hash. These are distinct hashes by definition; the manifest/input file itself is unchanged.
- H6 registry marks recovery seed `178,000,003` consumed before the preflight comparison. No recovery checkpoint, paired evaluation row, validation result, or independent-test metric exists. The seed is closed and will not be reused.
- Read the existing DAgger NPZ files and round-2 checkpoint as train-only diagnostics. Verify both the NPZ file hashes against the H5 manifest/registry and the decoded sequence hash against the registry’s `dagger_round_3_dataset_hash`; do not regenerate or relabel rollout data.

## One fresh continuation

- Create a new recovery manifest/registry revision over Amendment 15, source/tests, H6 failure record, H5 revision-1 artifacts and saved DAgger datasets/checkpoints. The single allowed fresh continuation uses recovery seed `178,000,004` and a new output directory.
- Continue only round 3 from the saved round-2 checkpoint, using the three saved DAgger datasets; do not replay any rollout block. Train the registered 1,000 updates, with atomic checkpoint/update records and full traceback on technical failure.
- H5 paired evaluation seeds `176,000,000–176,000,159` remain reserved because no evaluation row was produced; use them once only after the recovery update completes. Validation/independent-test remain sealed until a frozen train-only PASS.
- If this continuation has another technical failure or the defined H5 gates fail, stop the C1 H5 learner line; no further recovery run is permitted by this amendment.