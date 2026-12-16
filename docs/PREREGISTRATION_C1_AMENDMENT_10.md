# C1 G1 overfit retry amendment 10

**Date:** 2026-12-09  
**Status:** author DRAFT, before any synthetic checkpoint smoke or learner run 2; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_7.md` and `docs/PREREGISTRATION_C1_AMENDMENT_8.md`  
**Purpose:** repair checkpoint fsync, preserve the failed run-1 record, and allow exactly one train-only overfit retry.

## Run 1 technical record

- Run 1 (`seed=165,003,000`) executed 100 of the registered 2,000 overfit updates on the selected first hard train profile, using teacher demonstration noise `161,002,000–161,002,019`.
- The latest atomic per-update telemetry reports update 100 train loss `0.2789543` (action `0.1822107`, parameter `0.1041711`, class `0.0401167`, S4 quiet-action `0.0823148`), dataset SHA-256 `11a54d86379572087266da85b8d9aa0fd46543d91320c37f945cf68a7e6fbe4c`, and run manifest hash `e0bc4893f1588e2d2d8f599273b44f247095d2a593ad17b97be70ddc85f8668d`.
- At update 100, checkpoint serialization completed to a temporary file but `os.fsync()` was called through a read-only handle and raised `OSError: [Errno 9] Bad file descriptor`. The temporary file was removed by exception handling; no checkpoint or closed-loop learner metric was produced. This is `NOT EVALUATED / TECHNICAL FAILURE`, not a scientific overfit FAIL.
- Run-1 telemetry and registry evidence are preserved; run-1 initialization seed and overfit demonstration seeds are retired and are not reused. The baseline precheck and its paired fixed/matched metrics passed and remain unchanged.

## One permitted recovery: run 2

- Fix `_atomic_checkpoint()` to fsync a writable handle before atomic replacement; add regression tests for checkpoint write/resume.
- Create a new G1 revision-8 manifest/registry that includes the run-1 update journal and technical-failure record. Before any learner optimizer update, execute a two-update synthetic-tensor checkpoint/resume smoke; this is infrastructure-only, consumes no C1 profile/noise/optimizer seed, and is not one of the scientific training runs.
- Run 2 is the sole technical overfit retry, with initialization seed `165,003,001` and fresh overfit teacher-demonstration noise `161,006,100–161,006,119`. Keep the selected profile, profile-specific matched-PID gains, action/auxiliary/FA loss, `2,000` overfit updates, evaluation criteria and stop rule unchanged.
- For paired overfit evaluation, use the already preregistered train-only noise block `173,000,000–173,000,019` with the stored fixed/profile-tuned baseline rows; it is not training noise, validation, or independent test. Those baseline values are not retuned or overwritten.
- If run 2 has a technical interruption, stop the sanity learner line without a third overfit attempt. If the overfit gate is defined and fails, stop before family/DAgger; if it passes, continue the already registered family and DAgger stages. Validation, independent-test, Level 1/2, `N=300`, and production weights remain untouched.

This amendment changes no scientific threshold, family range, comparator, gate, or primary metric. It is an author DRAFT and does not claim CNN success.