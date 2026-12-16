# C1 H6 resume screen-path correction amendment 22

**Date:** 2026-12-10  
**Status:** author DRAFT, before the first DAgger optimizer update; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_21_H6_SCREEN_PATH.md`

## H6 revision-2 technical stop

- H6 revision-2 resume invocation stopped before any DAgger optimizer update because `freeze_c1_h6_resume` did not expose the frozen G1 profile-screen path required by the runner.
- The registry remains the same H6 run (`run_count=1`); family BC is complete, DAgger-round-1 data is saved, and all DAgger optimizer seeds `182,000,001–182,000,003` remain reserved. No validation/test metrics were read.

## Narrow correction

- Export the frozen G1 screen path from the resume-freeze module, verify it is an input to the H6 revision-3 manifest, and keep the selected profile IDs/fingerprints unchanged.
- Create-only H6 revision 3 preserves revision-2 manifest/registry and the same run-6 checkpoint/data state. It does not allocate another run, reset the `run_count`, retrain family BC, or recollect the consumed DAgger round-1 rollout block.
- After revision-3 read-only verify, resume directly from the saved family-BC checkpoint and the existing DAgger-round-1 dataset; only then consume the already reserved DAgger update seed `182,000,001`.