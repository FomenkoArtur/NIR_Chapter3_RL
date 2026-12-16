# C1 H6 resume-screen binding amendment 21

**Date:** 2026-12-10  
**Status:** author DRAFT, before the first DAgger optimizer update; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_20_H6_DAGGER_RESUME.md`

## Record

- H6 revision-2 continuation stopped before any DAgger optimizer update because the resume-freeze module did not export the frozen G1 profile-screen path referenced by the runner.
- H6 registry remains `RUNNING / run_count=1`: family BC checkpoint/dataset and DAgger round-1 dataset are saved; all DAgger update seeds `182,000,001–182,000,003` remain reserved; no train-only evaluation or holdout was read.

## Narrow correction

- Add the explicit `G1_SCREEN` source path to the H6 resume module and include it in revision-3 source hashes. No profile selection, seed, metric, training objective, budget, or gate changes.
- Preserve revision-2 manifest/registry as history. Revision-3 registry continues the same H6 run from the family-BC checkpoint, with the DAgger round-1 dataset reused and update seed `182,000,001` still unused.
- If this technical continuation fails before DAgger training, keep its seeds reserved; if an optimizer update starts, use the existing checkpoint/resume policy and do not start a second H6 run.