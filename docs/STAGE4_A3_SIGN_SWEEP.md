# A3 residual sign diagnostic

Status: validation-only diagnostic; A3 attempt `9200003`/epoch `20`.
Subset: 16 profiles × 4 S1–S4 scenarios × 2 fixed seeds; 6 scales, same paired episodes; control/final unopened.

| Signed residual scale | Median gap closure S1–S3 | H2 point gate |
|---:|---:|:---:|
| -1.0 | -0.5093957088802991 | False |
| -0.3 | -0.20430178953949923 | False |
| -0.1 | 0.04462264316704393 | False |
| 0.1 | 0.013716506146824247 | False |
| 0.3 | -0.0006484853436843724 | False |
| 1.0 | -0.39898708370063235 | False |

Все signed-scale значения выше рассчитаны на одинаковом paired subset и остаются диагностическими, не confirmatory H2. Положительные значения ниже — прежние полные 40-seed validation estimates.

| Positive residual scale | Full-validation median closure | H2 point gate |
|---:|---:|:---:|
| 0.1 | -0.02517220400778642 | False |
| 0.3 | -0.17390081798141133 | False |
| 1.0 | -0.934823218627699 | False |

Diagnostic paired subset only: -0.1 has a slightly better point estimate than +0.1 on these two seeds, but every scale fails H2 and the difference is not confirmatory. Larger negative scales are worse. These results do not establish a sign bug or justify checkpoint selection.
