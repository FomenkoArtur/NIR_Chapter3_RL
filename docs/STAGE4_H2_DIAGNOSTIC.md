# Stage 4: диагностика H2 на train/validation

Отчёт собран 2026-12-05; commit `2402c127541ccc0fe392289e300a00b1df562995`.
Только train и validation-extrapolation. Control/final CNN-оценки не запускались и не открывались.
Статус preregistration авторский; подтверждение научного руководителя ожидается.

## Условия и интерпретация

Residual caps: амплитуда `0.1`, alpha `0.25`, локальный gain `0.25` (эффективный предел `0.0625`); max command correction `0.025`.
Command-difference oracle подаёт `u_retuned − u_fixed` и проецирует его на эти caps. Это конкретный counterfactual, не глобальное доказательство невозможности для любой residual-политики.
Нулевой residual тривиально совпадает с fixed PID; такой H1/stability результат не свидетельствует о полезности H2.

## Oracle capacity

| Split | Scenario | Fixed IAE | Retuned IAE | Bounded oracle IAE | Gap closure | Eligible profiles |
|---|---:|---:|---:|---:|---:|---:|
| train | S1 | 22.0408 | 13.8746 | 21.8443 | 0.0241 | 7/8 eligible profiles |
| train | S2 | 38.5279 | 19.9771 | 36.2431 | 0.1232 | 8/8 eligible profiles |
| train | S3 | 25.5122 | 16.6800 | 24.0281 | 0.1680 | 7/8 eligible profiles |
| train | **median eligible** | — | — | — | **0.1232** | 8 profiles |
| validation | S1 | 38.2514 | 18.1926 | 32.0346 | 0.3099 | 8/8 eligible profiles |
| validation | S2 | 82.9542 | 12.3620 | 57.8657 | 0.3554 | 8/8 eligible profiles |
| validation | S3 | 33.6472 | 14.9578 | 26.3671 | 0.3895 | 7/8 eligible profiles |
| validation | **median eligible** | — | — | — | **0.3554** | 8 profiles |

## Динамика PPO и validation gap

См. JSON-поля `training_curves` и `validation_curves`; `training_return` — фактический PPO return, а train gap curve пересчитана на фиксированных профилях train (один парный seed на профиль/сценарий).
Validation gap взят только из заранее сохранённых extrapolation-метрик; control-поля отброшены.

Для `channel_cnn` PPO return trace не сохранён: график reward отсутствует и вывод о росте награды не делается. Train gap при этом пересчитан для каждого доступного CNN checkpoint.

![Диагностические кривые](../diagnostics/stage4_h2_training_curves.png)

| Architecture | Seed | First return | Last return | Change | Updates |
|---|---:|---:|---:|---:|---:|
| shared_mlp | 9100001 | -18.017 | -33.308 | -15.292 | 20 |
| shared_mlp | 9100002 | -17.670 | -22.813 | -5.144 | 20 |
| light_residual_cnn | 9100001 | -17.603 | -30.098 | -12.495 | 20 |
| light_residual_cnn | 9100002 | -17.995 | -23.388 | -5.394 | 20 |

| Architecture | Seed | Update | Median train gap S1–S3 | Median |r| | P95 |r| | Local gain attenuation | Amplitude saturation |
|---|---:|---:|---:|---:|---:|---:|---:|
| channel_cnn | 9100001 | 10 | -0.1782 | 0.00135 | 0.00207 | 0.000 | 0.000 |
| channel_cnn | 9100001 | 15 | -0.2544 | 0.00194 | 0.00236 | 0.000 | 0.000 |
| channel_cnn | 9100001 | 20 | -0.3229 | 0.00333 | 0.00367 | 0.000 | 0.000 |
| channel_cnn | 9100001 | 5 | -0.2166 | 0.00158 | 0.00179 | 0.000 | 0.000 |
| channel_cnn | 9100002 | 10 | -0.1100 | 0.00021 | 0.00096 | 0.000 | 0.000 |
| channel_cnn | 9100002 | 15 | -0.1655 | 0.00128 | 0.00198 | 0.000 | 0.000 |
| channel_cnn | 9100002 | 20 | -0.5110 | 0.00145 | 0.00245 | 0.000 | 0.000 |
| channel_cnn | 9100002 | 5 | -0.0510 | 0.00050 | 0.00105 | 0.000 | 0.000 |
| channel_cnn | 9100003 | 5 | -0.3189 | 0.00230 | 0.00285 | 0.000 | 0.000 |
| shared_mlp | 9100001 | 5 | -0.2331 | 0.00225 | 0.00331 | 0.000 | 0.000 |
| shared_mlp | 9100001 | 10 | -0.2154 | 0.00258 | 0.00433 | 0.000 | 0.000 |
| shared_mlp | 9100001 | 15 | -0.3688 | 0.00289 | 0.00412 | 0.000 | 0.000 |
| shared_mlp | 9100001 | 20 | -0.3585 | 0.00383 | 0.00650 | 0.000 | 0.000 |
| shared_mlp | 9100002 | 5 | -0.2101 | 0.00049 | 0.00165 | 0.000 | 0.000 |
| shared_mlp | 9100002 | 10 | -0.1729 | 0.00090 | 0.00265 | 0.000 | 0.000 |
| shared_mlp | 9100002 | 15 | -0.2311 | 0.00147 | 0.00281 | 0.000 | 0.000 |
| shared_mlp | 9100002 | 20 | -0.2532 | 0.00240 | 0.00412 | 0.000 | 0.000 |
| light_residual_cnn | 9100001 | 5 | -0.1571 | 0.00059 | 0.00160 | 0.000 | 0.000 |
| light_residual_cnn | 9100001 | 10 | -0.1821 | 0.00120 | 0.00317 | 0.000 | 0.000 |
| light_residual_cnn | 9100001 | 15 | -0.3619 | 0.00206 | 0.00394 | 0.000 | 0.000 |
| light_residual_cnn | 9100001 | 20 | -0.2805 | 0.00302 | 0.00433 | 0.000 | 0.000 |
| light_residual_cnn | 9100002 | 5 | -0.2702 | 0.00178 | 0.00266 | 0.000 | 0.000 |
| light_residual_cnn | 9100002 | 10 | -0.2198 | 0.00157 | 0.00257 | 0.000 | 0.000 |
| light_residual_cnn | 9100002 | 15 | -0.2943 | 0.00209 | 0.00400 | 0.000 | 0.000 |
| light_residual_cnn | 9100002 | 20 | -0.6465 | 0.00147 | 0.00398 | 0.000 | 0.000 |

## Budget and stopping rule

Недозавершённый `channel_cnn` run seed `9100003` с 5 updates засчитан как использованная 3-я попытка. Новых обучений этот анализ не выполнял.
Если bounded command-difference oracle проходит H2, следующий возможный шаг — только после фиксации протокольной поправки A1 (причина, метод imitation-start, дата и commit hash). Если он не проходит, фиксируется провал этого oracle при caps; универсальная недостижимость не заявляется.
Final/control остаются закрытыми до отдельного подтверждения и замороженного кандидата, прошедшего validation.

## Последующее решение A1

После выравнивания residual action scale с PPO был разрешён один авторский A1 imitation-start run; он не изменил caps и не открыл control/final. A1 stability прошёл, но H2 validation остался отрицательным на всех четырёх checkpoint points, поэтому кандидата нет; train-only gap curve и family bootstrap приведены в [`STAGE4_A1_RESULT.md`](STAGE4_A1_RESULT.md). Результат A1 не является H1 или confirmatory H2 acceptance.
