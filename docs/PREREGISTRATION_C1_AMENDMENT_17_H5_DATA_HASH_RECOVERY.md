# C1 H5 recovery amendment 17 — file/content hash correction

**Date:** 2026-12-10  
**Status:** author DRAFT, before recovery run 5; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_16_H5_HASH_PREFLIGHT.md`

## H6 run-4 technical record

- H6 recovery run 4 stopped in preflight because it compared the decoded sequence-dataset SHA-256 with the compressed NPZ file SHA-256. These hashes are intentionally different; no optimizer update, checkpoint, H5 evaluation row, validation result, or independent-test metric was produced.
- Recovery seed `178,000,003` was marked consumed before the mismatch check and is permanently closed without metrics. H5 DAgger rounds 1–3 datasets and round-2 checkpoint remain immutable inputs.
- The H5 evaluation block `176,000,000–176,000,159` remains reserved because no paired evaluation was called.

## Recovery run 5

- Correctly verify three independent values: (1) NPZ file SHA against the frozen manifest file entry and prior H5 registry `dagger_round_3_dataset_sha256`; (2) decoded dataset-content SHA against prior registry `dagger_round_3_dataset_hash`; (3) combined training-dataset SHA for provenance. Complete this read-only preflight before consuming any recovery seed.
- The only remaining recovery uses fresh seed `178,000,004`, starts from the saved round-2 checkpoint, uses the already saved DAgger round-1/2/3 datasets, and performs only the missing 1,000-update round. No rollout seeds are regenerated.
- Create-only recovery manifest/registry revision 3 hashes Amendment 17, corrected source/tests, H6 run-4 failure record, old manifests/registries, all saved DAgger datasets/checkpoints, and run-2 provenance. Recovery evaluation uses the still-reserved paired train-only block only after the update completes.
- If this preflight or recovery run fails again, stop H5 without a further retry. Validation and independent-test blocks remain sealed.