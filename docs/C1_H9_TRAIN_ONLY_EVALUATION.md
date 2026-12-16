# C1 H9 run 9 — class-conditioned policy result

**Status:** defined train-only **FAIL** under unchanged H9 gates. The one registered H9 learner run completed `8,000` family-BC plus `3×1,000` scenario-aware DAgger updates; one paired train-only evaluation then used the registered fresh noise block. Validation and independent-test blocks remain sealed.

| Metric | H9 result | Registered gate | Status |
|---|---:|---:|---|
| Overfit closure | `−3.4596` | `>=0.90` | FAIL |
| Family ratio-of-means closure | `−4.3953` | `>=0.70` | FAIL |
| Paired IAE-improvement LCB95 vs run-2 BC | `+49.9311` | `>0` | PASS |
| Maximum S4 false-action rate | `0.0672` | `<=0.02` | FAIL |
| Divergence | `0/8` | zero | PASS |

Mean H9 candidate IAE was `579.3134`, compared with fixed PID `289.3746` and matched PID `223.4092`. The positive secondary paired-improvement result does not override the failed closure and S4 false-action gates. The H9 budget is exhausted; no validation/independent-test, `N>=300` certificate, CUDA-GPU, or real-equipment evaluation was performed.

Per-profile rows: [`../diagnostics/c1_h9_evaluation_result_revision5.json`](../diagnostics/c1_h9_evaluation_result_revision5.json). Provenance and source audit: [`C1_H9_EVAL_RESULT_AUDIT.md`](C1_H9_EVAL_RESULT_AUDIT.md).