# C1 H10 run 10 — class/parameter-conditioned policy result

**Status:** defined train-only **FAIL** under unchanged H9 gates. H10 completed its registered family-BC+DAgger budget (`8,000 + 3×1,000` updates) and one paired evaluation on the fresh train-only block. Validation and independent-test blocks remain sealed.

| Metric | H10 result | Gate | Status |
|---|---:|---:|---|
| Overfit closure | `−4.9879` | `>=0.90` | FAIL |
| Family ratio-of-means closure | `−5.9829` | `>=0.70` | FAIL |
| Paired IAE-improvement LCB95 vs run-2 BC | `−65.5765` | `>0` | FAIL |
| Maximum S4 false-action rate | `0.0591` | `<=0.02` | FAIL |
| Divergence | `0/8` | zero | PASS |

Mean H10 candidate IAE was `682.7362`, versus fixed PID `289.4838` and matched PID `223.7549`. The class/parameter-conditioned action path did not meet any control-quality gate except zero divergence. This is a defined negative train-only result for this single H10 architecture/run, not a result on validation or unseen profiles.

Per-profile rows: [`../diagnostics/c1_h10_evaluation_result_revision2.json`](../diagnostics/c1_h10_evaluation_result_revision2.json). Candidate/source/seed verification: [`C1_H10_EVAL_RESULT_AUDIT.md`](C1_H10_EVAL_RESULT_AUDIT.md).