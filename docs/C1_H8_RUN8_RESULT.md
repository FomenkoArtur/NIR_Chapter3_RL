# C1 H8 run 8 — scenario-aware DAgger result

**Status:** defined train-only **FAIL** under the unchanged H6 gates. H8 run 8 completed its registered family-BC+DAgger budget (`8,000 + 3×1,000` updates), then evaluated once on the eight screen-qualified training profiles with fresh paired evaluation noise. Validation and independent-test blocks were not opened.

| Metric | H8 result | Gate | Status |
|---|---:|---:|---|
| Overfit closure (profile 0) | `−3.7608` | `>=0.90` | FAIL |
| Family ratio-of-means closure | `−5.7604` | `>=0.70` | FAIL |
| Family median profile closure | `−5.2886` | — | diagnostic |
| H8 candidate mean IAE | `666.2352` | — | diagnostic |
| Fixed-PID mean IAE | `289.2206` | — | comparator |
| Matched-PID mean IAE | `223.7714` | — | comparator |
| Paired IAE improvement LCB95 vs run-2 BC | `−32.7146` | `>0` | FAIL |
| Divergence | `0/8` | zero | PASS |
| Maximum S4 false-action rate | `0.0596` | `<=0.02` | FAIL |

The scenario-aware sampler removed H7’s empty all-channel-quiet precondition, but this did not yield an accepted controller. H8 is a defined negative train-only result, not a validation or transfer result. The H8 one-run budget is exhausted; no validation, independent-test, `N>=300`, or real-equipment evaluation was performed.

Machine-readable per-profile metrics: [`../diagnostics/c1_h8_scenario_aware_run8/resumed_result_revision6.json`](../diagnostics/c1_h8_scenario_aware_run8/resumed_result_revision6.json). H8 architecture/protocol and historical failures remain separate from H7 in [`C1_IMPLEMENTATION_STATUS.md`](C1_IMPLEMENTATION_STATUS.md).