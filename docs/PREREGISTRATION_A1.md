# Preregistration amendment A1 — PID-difference imitation start

## Статус и основание

**Зафиксировано автором до A1-обучения; подтверждение научного руководителя ожидается.** Это DRAFT-приложение к `docs/PREREGISTRATION.md`, а не заявление о согласовании кафедрой. Дата фиксации: **2026-12-05**. Перед единственным A1-запуском этот файл и runner должны быть закреплены отдельным commit; commit hash и SHA-256 этого приложения заносятся в отчёт A1.

A1 разрешает ровно один дополнительный запуск `channel_cnn` вне исходного бюджета трёх запусков архитектуры. Прерванный seed `9100003` остаётся засчитанным как использованный третий запуск исходной серии; A1 не переименовывает его и не стирает. Новых A1-попыток без новой поправки не будет.

Диагностика, проведённая после выравнивания внешнего CNN action scaling с PPO (`r = RESIDUAL_MAX · tanh(actor)` и `u = sat(u_PID + alpha · r)`), дала bounded command-difference oracle median closure `0.1232` на train и `0.3554` на validation-extrapolation. По validation S1/S2/S3 точечные closure равны `0.3099/0.3554/0.3895`; на train `0.0241/0.1232/0.1680`. Это показывает capacity для validation H2, но не закрывает train-transfer uncertainty и не доказывает глобальную достаточность residual. Текущие CNN train-аудиты отрицательны; PPO reward trace предыдущего `channel_cnn` не был сохранён.

На train-аудите доступных `channel_cnn` checkpoints residual `p95(|r|)` не превышал `0.0037` при cap `0.10`; наблюдаемая amplitude saturation и local-gain attenuation были нулевыми. Эти малые команды вместе с отрицательным train gap поддерживают диагностику «обученная поправка почти не действует», но сами по себе не доказывают, что архитектура или любой иной residual законченным образом не способны выполнить H2.

## Изменение протокола

- Добавляется supervised warm start перед PPO: по доступным **train profiles** собираются измерительные окна fixed PID и целевые остатки `(u_PID_retuned − u_PID_shaft) / alpha`, после ограничения `±RESIDUAL_MAX`.
- Train-only dataset: зарегистрированные 8 train-профилей, сценарии S1–S4, 3 заранее выделенных шума на профиль/сценарий; PID-retune выполняется только на соответствующем train-профиле с `128` кандидатами и фиксированным отдельным seed-блоком.
- Supervised optimizer: только actor, `20` эпох, batch `1024`, Adam learning rate `1e-3`, loss `mean(((r_pred − r_target)/0.02)^2)`, gradient clip `1.0`. Эти параметры фиксированы до A1 результатов.
- Затем один `channel_cnn` PPO run: seed `9100004`, `20` update, `64` среды, `139` решений на эпизод; тот же PPO budget и reward, что в базовом варианте. Общий PPO budget — `177,920` environment transitions; supervised examples и отдельные PID tuning evaluations отчётируются отдельно.
- Checkpoint evaluation — после update `5/10/15/20` только на `validation_extrapolation_*`, S1–S4, девять парных seed из уже зафиксированного validation block. Обучение и target construction не читают validation/control/final.
- Для H2 валидируется PID-only eligibility: профиль участвует в сценарном gap closure только если средняя IAE fixed PID превосходит retuned PID не менее чем на `10%` fixed IAE. Gap closure — отношение средних по eligible profile clusters; uncertainty — двухуровневый bootstrap по профилям и seed (`5,000` replicates). Validation H2 point gate требует нижнюю одностороннюю 95%-ю границу `>0` отдельно для S1/S2/S3 и медиану point closure `≥0.30`.
- Frozen-time stability проверяется на тех же заранее заданных operating points и с теми же residual limits; она не заменяет нелинейный acceptance.

## Запрещённые данные и исходы

- **Не читать, не открывать, не выбирать и не оценивать CNN по control или final.** В validation selection используются только профили с именем `validation_extrapolation_*`; embedded control rows из baseline screen игнорируются.
- Не менять официальный raw-`K` gate, `G ± DELTA`, static/Ts/OS/FA пороги, small-gain limits или production `controller_rl.pt`.
- H1 non-inferiority на независимом control этим A1 не проверяется. Даже validation H2 + local stability PASS означает только право запросить отдельное разрешение на H1/control; это не confirmatory acceptance и не promotion.
- Если A1 не достигает H2 или stability criteria на validation-extrapolation, публикуется отрицательный результат и работа останавливается; final не открывается.
- Независимо от исхода, готовность к реальному оборудованию не заявляется. Протокол остаётся авторским до ответа научного руководителя.

## Исполняемый вариант

Runner: `tools/train_stage4_residual_a1.py`. До запуска требуются A1 commit hash и SHA-256 этого протокола; аргумент `--protocol-sha256` обязателен. Candidate сохраняется отдельно в `checkpoints/stage4_residual_a1/`; production веса не заменяются.