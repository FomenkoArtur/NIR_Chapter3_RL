# Поправка A3: надёжное supervised-обучение residual-CNN

**Статус:** зафиксировано автором до запуска; подтверждение научного руководителя ожидается. Не является согласованием руководителя или разрешением на реальные испытания.

**Дата фиксации:** 2026-12-06
**CODE_COMMIT:** 66c28daf435fd6fba5812e7a84665298b9d75a5f
**A3_RUNNER_SHA256:** 8e660333bb0aa0f93c9223bf119649073b6cb3109c23f384ecd61056360764db
**A2_VALIDATION_SCREEN_SHA256:** 4cf8f92351c0507ef049a10f8e305ee9b01cf3666e1328dcc7d0be55c335a0c4
**Тег:** `prereg-A3`, должен быть опубликован до smoke или обучения.

## Причина и разделение результатов

- A1 — валидный запуск с согласованным residual scale; H2 не выполнен на validation.
- A2 — две технические ошибки исполнения; ни один A2 validation summary не был записан и H2 в A2 не оценён. A2 не трактуется как статистический отрицательный результат.
- Итог до A3: H2 не доказан, оценка не завершена.
- A3 добавляет только надёжность запуска, сохранение/возобновление и обязательное журналирование. Авторское подтверждение руководителя ожидается.

## Неизменные научные условия

- Splits, сценарии, замороженный validation screen (`16` профилей × `S1–S4` × `40` парных seeds), критерии H1/H2, `q_min=0.30`, bootstrap, локальная стабильность, ограничения и правила выбора остаются ровно такими, как зафиксировано в `docs/PREREGISTRATION_A2.md` и `docs/PREREGISTRATION_A2_PATCH1.md`.
- H2 оценивается исключительно на validation; H2 требует все прежние условия: по каждому `S1/S2/S3` нижняя односторонняя 95% bootstrap-граница gap closure `>0`, медиана трёх семейств `>=0.30`, не менее 8 PID-only eligible profile clusters в каждом семействе, rho-margin и CNN small-gain `<=0.5`.
- Кап остаётся `4×`: residual max `0.40`, local gain `1.00`, `alpha=0.25`; он проходит frozen output-rho allowance (максимальное `Δrho=5.2367e-7` против `0.005`). Oracle small-gain diagnostic `391.8759` не считается PASS и не заменяет CNN small-gain gate; см. `docs/STAGE4_ORACLE_CAP_SWEEP.md`.
- До 20 эпох supervised regression по A2 train-only target `PID_retuned − PID_shaft_fixed`, по 8 train profiles и S1–S4. Полный H2+stability summary вычисляется после каждой эпохи; по прежнему selection rule сохраняются только квалифицированные epochs, а выбирается epoch с максимальной validation-медианой gap closure (при равенстве — более ранний). Если ни один epoch не проходит, candidate отсутствует.
- A3 ограничен supervised стадией: PPO fine-tuning не запускается. Если supervised candidate проходит H2 и stability, он замораживается по validation; любой PPO после этого потребует отдельной поправки к протоколу и должен улучшать validation до единственного открытия control/final.
- Control/final открываются ровно один раз только для замороженного candidate, который прошёл validation и stability. Перед их запуском создаётся необратимый marker; даже сбой после открытия не разрешает повтор.
- Не более двух A3 технических attempts: seeds `9200003`, `9200004`. Resume по checkpoint продолжает ту же попытку и не расходует новый seed. Вторая попытка допускается только после technical failure первой; после двух технических failures итог — `H2 не оценён`, без дальнейших запусков.
- Production `controller_rl.pt` не меняется. Никаких финальных/control данных до появления validation-qualified candidate.

## Надёжность и аудит выполнения

- После каждой обучающей эпохи checkpoint пишется атомарно через temp-file + `fsync` + `replace`; он включает actor/critic, optimizer, RNG states, seed, epoch, dataset/config/protocol/screen hashes и историю. Resume запрещён при несовпадении любого provenance hash.
- После каждой эпохи атомарно сохраняется полная validation summary; failure record включает полный traceback, local time, elapsed time, текущую/пиковую память, Python/PyTorch/NumPy, платформу, устройство и CUDA/GPU сведения.
- Двух-epoch smoke запускает тот же data-to-validation путь на сокращённом train-наборе и одном заранее зафиксированном seed каждого validation cluster; результаты маркируются `smoke_only` и никогда не участвуют в H2 selection или лимите двух научных попыток. Smoke обязан проверить checkpoint/resume.
- При наличии CUDA перед обучением выполняется детерминированное сравнение inference CPU/CUDA на одинаковых параметрах/входе; если CUDA недоступна, фиксируется `not available`, и CUDA runtime не объявляется проверенным.
- Runtime manifest создаётся до обучения; per-update telemetry фиксируется вместе с atomic checkpoint и validation summary.

## Исполнение и закрытие

Сначала зафиксировать и запушить amendment вместе с A3 runner/tests и тегом `prereg-A3`; затем выполнить preflight и двух-update smoke. Только после успешного smoke разрешён первый A3 attempt. При отсутствии validation-qualified candidate control/final не вскрывать. Сохранять отрицательные и технически неполные исходы раздельно: `H2_NOT_PASSED` против `TECHNICAL_FAILURE / H2_NOT_EVALUATED`.

PowerShell из корня проекта после публикации preregistration:

```powershell
$commit = git rev-parse prereg-A3
.\.venv-test\Scripts\python.exe -m tools.train_stage4_residual_a3 --expected-commit $commit --preflight
.\.venv-test\Scripts\python.exe -m tools.train_stage4_residual_a3 --expected-commit $commit --smoke
.\.venv-test\Scripts\python.exe -m tools.train_stage4_residual_a3 --expected-commit $commit --attempt 1
```

После технического прерывания той же попытки продолжать только её: добавить `--resume`. Attempt 2 разрешён только после зафиксированного технического сбоя attempt 1 без resume-checkpoint; код сам отвергает остальные варианты.