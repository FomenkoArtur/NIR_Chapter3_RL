# A1 imitation-start result (train/validation only)

Protocol: `docs/PREREGISTRATION_A1.md`, SHA-256 `8508f33ac988ba2b3c27eb344f08691b8f782b5e399bcd3a91695e165da65e7d`.
A1 commit: `59833ce817569940e693ff3933b7884da0bdf266`; seed `9100004`; device `cpu`.
Control/final outcomes were not evaluated; production weights were not changed.

## Validity of earlier runs

An implementation audit found that the external CNN evaluator applied a different residual scale from PPO. Metrics/checkpoint selections produced before the scale was aligned (`r = RESIDUAL_MAX · tanh(actor)`, followed by `u = sat(u_PID + alpha · r)`) are therefore invalid for quantitative comparison or checkpoint selection and are retained only as historical diagnostics. A1 is the only training run in this record using the corrected, aligned scale; it did not pass validation H2. No earlier result is used to claim success, and no control/final outcome was opened.

## Outcome

A1 did not produce a validation-qualified candidate. All four checkpoints passed the configured local stability gate, but H2 remained negative on S1 and S3; no checkpoint is selected or promoted.

| Update | PPO return | Validation median gap | Train median gap | Stability |
|---:|---:|---:|---:|---|
| 5 | -26.962 | -0.1534 | -0.1762 | True |
| 10 | -17.739 | -0.1120 | -0.2257 | True |
| 15 | -27.778 | -0.1051 | 0.0267 | True |
| 20 | -17.552 | -0.1418 | -0.0201 | True |

![A1 train/validation curves](../diagnostics/stage4_a1_training_h2_curves.png)

## Validation family metrics

| Update | Scenario | Gap closure | Lower one-sided 95% cluster bootstrap | Eligible profiles |
|---:|---|---:|---:|---:|
| 5 | S1 | -0.1534 | -0.7820 | 8 profiles |
| 5 | S2 | -0.0107 | -0.0806 | 8 profiles |
| 5 | S3 | -0.7519 | -1.5488 | 7 profiles |
| 10 | S1 | -0.1120 | -0.5831 | 8 profiles |
| 10 | S2 | 0.0454 | -0.0199 | 8 profiles |
| 10 | S3 | -0.5178 | -1.1237 | 7 profiles |
| 15 | S1 | -0.1051 | -0.5847 | 8 profiles |
| 15 | S2 | 0.1079 | 0.0473 | 8 profiles |
| 15 | S3 | -0.4707 | -1.0654 | 7 profiles |
| 20 | S1 | -0.1418 | -0.6056 | 8 profiles |
| 20 | S2 | 0.0852 | 0.0257 | 8 profiles |
| 20 | S3 | -0.5330 | -1.1698 | 7 profiles |

## Ограничения

- Train audit — один парный seed на профиль/сценарий; он диагностический и не использовался для выбора checkpoint.
- Validation H2 использует только заранее зафиксированные validation-extrapolation профили и девять парных seed.
- H1 на control не проверялся; final/control остаются закрытыми. Успешная локальная stability-проверка не заменяет H2.
- Отрицательный результат сохраняется; обучение сверх этого единственного A1-запуска не выполнялось.
