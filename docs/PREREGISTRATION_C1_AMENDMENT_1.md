# C1 operational amendment 1 — baseline qualification execution

**Date:** 2026-12-09  
**Status:** author DRAFT, supervisor confirmation pending.  
**Parent:** `docs/PREREGISTRATION_C1.md`  
**Purpose:** make the one-use baseline G0 comparison executable and cost-auditable. This amendment does not change the C1 family ranges, G0/G1/G2 thresholds, training budget, or independent-test rules.

## Evidence and scope

- The C1 implementation and its 500-evaluation optimizer path were smoke-tested only. The runtime sample used four C1 design profiles; no baseline quality ratio, CI, qualification, validation, CNN result, or test result was computed.
- The B5-C retry remains `NOT EVALUATED / TECHNICAL FAILURE`. Its execution order confirms that the first 500-evaluation robust fit and 40 per-profile individual fits completed before the first held-out robust-PID mean IAE was recorded; it does not identify which later stage exhausted the 3600-second timeout. B5-C seeds are closed and are not reused.
- Initial runtime-only files and their source hashes are in `diagnostics/c1_cma_runtime_1worker_20261209.json` and `diagnostics/c1_cma_runtime_4workers_20261209.json`; they precede the actual-slew correction. Current-code reprofile files are `diagnostics/c1_cma_runtime_1worker_revision2_20261209.json` and `diagnostics/c1_cma_runtime_4workers_revision2_20261209.json`. All are timing evidence only.
- The first end-to-end dry-run passed before the actual-slew correction (`c1_g0_dry_run.json`, historical). Revision 2 passed on another design-only sub-block (`c1_g0_dry_run_revision2.json`, SHA-256 `b16f91cef354bdc7af58e147292b5263f69a1238a830d501e17fa82dc5f06921`) but did not contain exact source hashes. Revision 3 passed with current-code source hashes and fresh design-only sub-block (`c1_g0_dry_run_revision3.json`, SHA-256 `3032333c7c4c110c14509010ea9ee21f7d8c1c9cdb2d7a30bb93a88122fbc898`). None calculated G0 qualification metrics.

## Frozen G0 execution details

- **Objective:** mean true IAE over active scenarios S1, S2, S3, and S5, plus `1,000,000 × divergence fraction`; S4 is excluded from that objective and remains a separate false-action diagnostic. The same objective, gain bounds `[0.01, 12]`, horizon 160, and actuator limits apply to both PID fit types.
- **Optimizer:** CMA-ES population 10, exactly 500 objective evaluations per fit, one fit/restart for the G0 primary comparison. The class-rule formulas are initialization only; they are not the profile-tuned comparator. Candidate comparisons use common random numbers within the optimizer.
- **Fixed robust PID:** fit one per-channel gain matrix on the first 40 profiles of the design block, using design-noise seeds. Freeze its gains before G0 evaluation.
- **Profile-tuned PID:** fit gains separately for each of the 200 G0 profiles on one tuning-noise seed per scenario. The model parameters of that profile are available to this comparator by definition; evaluation noise remains disjoint.
- **Primary statistic:** ratio of mean `IAE_fixed / IAE_profile-tuned`, with one-sided 95% profile-cluster bootstrap lower bound `>= 1.15`, zero divergence in the matched profile-tuned PID, and the parent-protocol profile-independence rule. This is a baseline-need gate, not evidence for CNN.
- **RLS-PID secondary row:** use per-channel ARX reference coefficients `(a,b)=(0.8,-0.1)`, forgetting factor `0.995`, initial covariance `100`, gain scale bounds `[0.5,2]`, excitation thresholds `|e|>=0.03`, `|u|>=0.02`. This comparator does not affect G0.

## Disjoint seed allocations

- The C1 runtime smoke has already used design profile seeds `150,000,000–150,000,003`, design sensor-noise seeds `160,000,000–160,000,019`, and optimizer seeds `165,000,000–165,000,004`. Reuse is permitted only within the registered design/runtime block.
- The final pre-qualification end-to-end dry-run revision 3 uses only fresh design-only allocations: profiles `150,000,006–150,000,007`, tuning-noise `160,000,040–160,000,049`, evaluation-noise `160,000,050–160,000,059`, and optimizer seeds `165,000,008–165,000,010`. It is infrastructure-only and cannot enter G0 statistics; revisions 1/2 remain preserved history.
- Fixed-PID design fit uses the first 40 profiles from the design allocation and its matching design sensor-noise block; robust optimizer seed `165,000,100` is reserved for that fit.
- G0 profile IDs remain `151,000,000–151,000,199`.
- G0 individual tuning noise is `167,000,000–167,000,999` (200 profiles × 5 scenarios); one-use G0 evaluation noise is `168,000,000–168,003,999` (200 profiles × 5 scenarios × 4 paired repeats).
- G0 optimizer seeds are `165,001,000–165,001,200`; bootstrap seeds remain within the parent block `166,000,000–166,000,999`.
- Independent test-profile matched-PID tuning uses `169,000,000–169,001,499` (300 × 5 scenarios); independent evaluation remains in the parent block `163,000,000–163,029,999`. No test profile or evaluation outcome may be opened before a frozen validation-qualified CNN exists.
- Train, validation, SPC calibration, and their parent allocations remain unchanged. An automatic profile-fingerprint and seed-disjointness check must pass before reservation.

## Stop and provenance rules

- Before consuming G0, freeze the exact evaluator, plant, controller, tests, this amendment, parent protocol, both dry-run artifacts (including the current revision-2 pass), and seed registry in a create-only SHA-256 manifest; verify a read-only preflight and reserved seed state.
- Atomically write robust gains, each completed individual fit, evaluation rows, and per-stage elapsed-time/CPU telemetry. Mark the G0 block `consumed` immediately before the first held-out profile evaluation begins, so a crash cannot cause an evaluated seed to be repeated. Aggregate G0 statistics are emitted only after the full profile block and all paired evaluation repeats are complete. A technical interruption after evaluation starts yields `NOT EVALUATED` until the same frozen attempt resumes from its atomic records; a fresh qualification attempt or seed reuse is prohibited.
- If G0 is `FAIL` or `UNDEFINED`, stop before CNN training. If `PASS`, proceed only through the parent C1 train/validation gates; the independent test remains sealed until one candidate is frozen.
- This amendment is an author DRAFT, not supervisor approval. It does not claim C1 family qualification or a positive CNN result.