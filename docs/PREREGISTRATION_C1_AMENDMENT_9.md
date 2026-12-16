# C1 G1 precheck mapping-fix continuation amendment 9

**Date:** 2026-12-09  
**Status:** author DRAFT, before revision-7 baseline-precheck reads; supervisor approval pending.  
**Parent:** `docs/PREREGISTRATION_C1_AMENDMENT_8.md`  
**Purpose:** record the second precheck orchestration correction and retire its conservatively marked seed block.

## Attempt status

- The revision-6 G1 `--sanity` invocation stopped in `_baseline_precheck` while preparing the overfit group. The code again treated a batch parameter mapping as a list, raising `KeyError` before `C1Evaluation.evaluate_paired` ran.
- Revision-6 registry state is `RUNNING / attempt_count=1`, `stage=baseline_precheck_started`, `sanity_evaluation_seed_status=consumed`; however, `c1_g1_baseline_precheck.json` and all overfit/family/DAgger outputs are absent. No baseline-precheck metric, CNN prediction/update, validation result or independent-test outcome was computed.
- Close revision-6 evaluation blocks `172,000,000–172,002,159` as `CONSUMED_NO_METRIC`; do not reopen or replay them. The same G1 attempt, profile screen, fit records and PID parity are preserved.

## Revision-7 recovery and fresh blocks

- The runner is corrected to accept per-profile parameter mappings, and the precheck now writes an atomic `active_group` journal before marking a block consumed or invoking the evaluator. An active group without a completed row becomes `NOT EVALUATED / TECHNICAL FAILURE`; the same group seed is never replayed.
- Revision 7 uses fresh train-only precheck noise: overfit `173,000,000–173,000,019`, family `173,001,000–173,001,159`, DAgger `173,002,000–173,002,159`. Revision-5/6 seed ranges are historical and closed; no profile fit is repeated.
- Create-only revision-7 manifest/registry preserves `attempt_id=C1-G1-sanity-20261209`, `attempt_count=1`, G0/G1 screen PASS, revision-4 PID parity PASS, and learner update `false`. New revision-7 evaluation blocks remain `reserved` until the corrected baseline precheck starts.
- No gates, metrics, PID targets, loss coefficients, profiles, optimizer budgets or stop rules change. Validation and independent-test blocks remain sealed.