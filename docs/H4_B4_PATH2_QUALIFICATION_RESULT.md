# B4 Path-2 one-use baseline qualification result

**Result:** `FAIL`. This is the post-hoc author-DRAFT baseline-only fallback; supervisor confirmation is pending.

The protocol hash and operational source hashes in the qualification JSON match the frozen Amendment 7 run and current evaluator code. **Provenance erratum:** the Amendment 7 table's `test_h4_b4_structural_fallback.py` hash (`F40F9A3B…`) does not match the test file in the published tag: current worktree SHA-256 is `F8845169C05B67EBC532BB8B5988AD3B539802DB83D379E6817DA4B3BB622D70` (the reconstructed LF Git blob digest is `5A74D7DCFFD6F7FC37754758331EF3EC5C4D5CC129745682C5B96349C0EB220B`). The test file is not an experiment input; the recorded operational source hashes for plant, rollout, experts, structural design and fallback evaluator do match. The amendment remains immutable; this test-hash mismatch is recorded rather than retroactively repaired.

Protocol SHA-256: `5f2d8d278f58631d3672a0d7774f6e6dd7f5a1c636eb62ac765f423d6618c3e4`
Robust tuning artifact SHA-256: `0328b91522ff4bc75e62a024f34121aa154342bba0ed3a7875e55caabd1e28dd`

## Unified robust PID tuning

CMA-ES evaluations: **1000 / 1,000**. Frozen gains: `{'kp': 0.16889494854263565, 'ki': 0.05339453555089951, 'kd': 0.10809141587418927}`.
Development mean total IAE: `113.6028`; divergence: `0`.

## Fresh family qualification (60 profile clusters)

| Controller / expert ratio | Mean IAE | Ratio of means | One-sided 95% LCB | Divergence | Gate |
|---|---:|---:|---:|---:|---|
| Fixed PID / retuned expert | 228.9892 / 139.1942 | 1.6451 | 1.5338 | 0 / 0 | PASS |
| Unified robust PID / retuned expert | 113.6028 / 139.1942 | 0.8161 | 0.7763 | 0 / 0 | FAIL |

The family fallback requires both lower bounds `>=1.5` and zero expert divergence. The fixed-PID gap passes, but the robust PID ratio is below 1: the single unified robust PID has lower mean IAE than the retuned class experts on this fresh synthetic family. Therefore the registered fallback gate is **FAIL**, and the need for a CNN is not established by this study.

## Descriptive cross-tuning matrix

Cells report `ratio of means / lower one-sided 95% profile-cluster-bootstrap bound (DESCRIPTIVE_ONLY)`. They do not determine the Path-2 gate.

| Target ↓ / source → | A | B | C | D |
|---|---:|---:|---:|---:|
| A_lag | 1.009 / 0.990 | 1.685 / 1.637 | 1.804 / 1.703 | 1.535 / 1.470 |
| B_delay | 5.719 / 5.322 | 1.171 / 1.138 | 4.483 / 4.078 | 4.245 / 3.848 |
| C_two_lag | 0.995 / 0.954 | 1.145 / 1.116 | 1.003 / 0.995 | 0.911 / 0.896 |
| D_oscillatory | 2.610 / 2.402 | 0.463 / 0.362 | 1.264 / 1.206 | 1.047 / 1.005 |

## Stop decision

- The one-use fallback qualification seed block is consumed; no repeat or profile replacement is allowed.
- The old cross-tuning FAIL and all three structural design iterations remain unchanged. The post-hoc claim is limited to fixed/robust PID baseline behavior; it does not assert that every class requires its own PID.
- No CNN sanity/training, Level 1/2 transfer, control/final, `N=300`, or production-weight change was performed.
- Results are limited to the specified synthetic Level-0 family; physical equipment, CUDA GPU, and supervisor approval remain unverified.
