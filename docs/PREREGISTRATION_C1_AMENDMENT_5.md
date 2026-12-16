# C1 G1 precheck runner recovery amendment 5

**Дата:** 2026-12-09  
**Статус:** авторский DRAFT, до any learner update; подтверждение научного руководителя ожидается.  
**Цель:** recover the same G1 attempt after a pre-evaluation runner defect; no scientific gates or model results change.

## История и расход seeds

- The first `--sanity` call stopped at baseline-precheck setup because the runner treated the profile-parameter mapping as a list when taking the overfit row. No traceback artifact was retained, so the exact exception text is not asserted. No `C1Evaluation.evaluate_paired` call occurred, no baseline-precheck row or CNN metric was computed, and no model checkpoint/update was produced.
- The revision-2 G1 registry set `sanity_evaluation_seed_status=consumed` immediately before building the malformed precheck-group dictionary. The overfit/family/DAgger evaluation seed arrays were not generated or read; the registry marker is deliberately treated as a conservative allocation close, not evidence that metrics were observed.
- The revision-2 parity result is retained as historical PASS on its original source. Because training/auxiliary-head code changed after that run, revision 3 will repeat the same deterministic PID-interface check on fresh parity seeds `171,003,000–171,003,004` before any baseline precheck or learner update; old parity seeds `161,006,000–161,006,004` are closed.
- To avoid reusing any allocation marked consumed, the old ranges are permanently closed without metrics: overfit evaluation `161,002,020–161,002,039`, family evaluation `161,003,000–161,003,159`, and DAgger evaluation `161,005,000–161,005,159`. The original train profiles, fitted PID gains, profile screen, parity evidence, G0 result, gates and budgets remain unchanged.

## New unused sanity-evaluation blocks

- Fresh overfit evaluation noise: `171,000,000–171,000,019`.
- Fresh family evaluation noise: `171,001,000–171,001,159`.
- Fresh DAgger evaluation noise: `171,002,000–171,002,159`.
- The new blocks are disjoint from all existing train, validation, SPC, G0, and independent-test blocks. No learner evaluation has used these seeds.
- The fixed C1 sanity runner is unchanged scientifically: it uses the Amendment 3 S1–S5 profiles, switch-aware matched-PID teacher, G0 fixed PID baseline, and unchanged parity/overfit/family/DAgger gates.

## Same-attempt continuation and freeze

- Keep `attempt_id=C1-G1-sanity-20261209`, `attempt_count=1`, G1 baseline screen `39/40 PASS`, selected profile IDs `0–7`, historical parity `PASS`, and G0 `PASS`. The old revision-2 manifest/registry remain immutable history.
- Create a new revision-3 create-only manifest/registry that includes Amendment 5, current C1 source/tests, old G1 manifest/registry, screen/parity outputs, and the 40 profile-fit records. New registry state must be `RUNNING / learner_seed_status=reserved / sanity_evaluation_seed_status=reserved / learner_update_started=false`; fresh parity status is `NOT_RUN` until revision-3 verification.
- Verify the registry, hashes, disjointness and absence of precheck/profile learner outputs before resuming the same attempt. Do not retrain screen PID experts or reread old G1 evaluation allocations.
- Only after this read-only preflight may baseline-only prechecks run on the new 171M blocks; any later learner update still follows Amendment 3/4 stop rules. Independent validation/test remain sealed.