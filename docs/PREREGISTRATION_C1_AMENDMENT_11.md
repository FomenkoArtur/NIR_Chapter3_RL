# C1 G1 run-2 technical continuation amendment 11

**Date:** 2026-12-09  
**Status:** author DRAFT, before run 2; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_10.md`  
**Purpose:** reserve the sole technical overfit retry after run-1 checkpoint I/O failure; scientific criteria are unchanged.

## Immutable history

- Run 1 used G1 manifest revision 8 and initialization seed `165,003,000`. It completed 100/2,000 overfit updates and failed atomically at checkpoint fsync; no checkpoint, closed-loop IAE, or gate result exists. Preserve its 100 per-update JSON records and `c1_g1_sanity_run1_technical_failure.json` exactly.
- Revision-8 registry records the same G1 chain, run-1 learner activity, baseline screen/parity PASS, no validation/test access, and no independent-test opening. The registry omits a duplicated `baseline_precheck_status` field; the frozen `c1_g1_baseline_precheck_revision7.json` records PASS for overfit/family/DAgger, and is verified directly. Do not rewrite revision 8 or Amendment 10.

## Sole recovery run 2

- Fix `_atomic_checkpoint()` to open the saved temporary checkpoint read/write before `fsync`; perform only a two-update synthetic-tensor write/resume smoke (not C1 profiles) before the registered learner run.
- Create-only G1 revision-9 manifest/registry must hash revision 8, Amendment 11, run-1 failure/evidence, all 100 update records, current source/tests, baseline screen/parity/precheck and all splits. Preserve `attempt_id=C1-G1-sanity-20261209`, `attempt_count=1` for the same G1 chain; record `training_runs_started=1`, `run2=reserved`, `learner_update_started=false`.
- Run 2 uses initialization seed `165,003,001` and fresh overfit teacher demonstrations `161,006,100–161,006,119`. Do not reuse run-1 optimizer/model checkpoints or demo noise. It follows the same fixed 2,000-update overfit budget and `closure>=0.90` gate; family `>=0.70`, three DAgger rounds/retention `>=0.90`, and all previous stop rules remain unchanged.
- The precheck’s paired baseline values on its existing train-only evaluation seeds are retained for run-2 paired comparison; those values are baseline-only and are not used as training labels. Validation, independent-test, Level 1/2, `N=300`, and production weights remain untouched.
- If run 2 fails technically, stop this learner sanity line; no third overfit retry. If the overfit gate is a defined FAIL, stop before family/DAgger.