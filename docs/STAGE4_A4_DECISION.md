# Решение по H3 после A4 feasibility — 2026-12-06

## Краткий итог

**H3-обучение не запускалось и остаётся NO-GO для проверенных target-векторов и смесей.** После 50-point corner screen дополнительно проверены profile-specific retuned PID targets и выпуклые смеси. Ни одна протестированная конфигурация не прошла nonlinear safety envelope; поэтому corner-экстремальность объясняет часть IAE-отказов, но не FA-отказы. Это вывод о перечисленных профилях/gains/rate schedule, а не доказательство невозможности любого H3 planner. Менять bounds, rate limit или пороги постфактум нельзя; для другой гипотезы нужна отдельная preregistration.

## Что проверено

- **A3 oracle identifiability:** на held-out validation причинное окно `(N,u)` дало `R²=-0.216`; добавление fixed PID state не помогло (`R²=-0.270`), а состояния обоих PID подняли `R²` до `0.341` (парный `ΔR²=0.557`, 95% profile-bootstrap CI `[0.488,0.631]`). Это поддерживает state-dependence конкретной oracle-цели, но не доказывает фундаментальную неидентифицируемость.
- **Validation H3 feasibility:** ideal H3 mapping закрывает IAE gap на S1/S2/S3 на `1.005/0.989/0.956` (привилегированный oracle). RLS-PID закрывает `0.449/0.395/0.435`, с положительными lower 95% bounds для каждого семейства; это выше proposed `q_min=0.30` на этой validation-сборке. Абсолютный S4 FA RLS `0.608` всё ещё далёк от справочной цели `0.02`.
- **Development transfer:** на hard profiles RLS IAE gap closure только `0.096/0.024/0.030` для S1/S2/S3; следовательно, RLS не устраняет stress-transfer задачу на development.
- **Development safety corners:** проверены 12 профилей, четыре сценария и шесть парных seed; corner-grid содержит all-low/all-high и one-at-a-time low/high для `m0/m1/mi` по каждому каналу. Divergence не обнаружена, но `0/50` точек прошло combined gate: worst profile/scenario IAE/fixed до `2.667`, а даже минимальный worst-case `ΔFA` равен `+0.1472` при допуске `+0.01`. Relative frozen-time rho прошёл `2205/2400` точек, `195` не прошли; `rho` остаётся диагностикой, а не сертификатом.
- **Реальные target vectors и convex blends:** на тех же 12 development-профилях, S1–S4 и шести paired seeds точные H3 targets имели worst IAE/fixed `1.299` (0 IAE failures), но worst `ΔFA=+0.2417` и 5/48 FA failures; target-rate-limited schedule дал IAE `1.512` (1 fail) и 10/48 FA failures. Все проверенные blends также имели 0 divergence, но не прошли объединённые gates; FA fail count для blends — 7–14/48, в зависимости от варианта. Это подтверждает safety NO-GO для tested targets, а не универсальную невозможность класса.
- **Реализуемость gains:** при замороженных `EMA β=0.20` и `|Δlog(m)|≤0.0025` за 140 тактов достигнутые множители составили примерно `0.705–1.393` для P и `0.705–1.169` для I, тогда как некоторые development targets существенно шире. Увеличивать скорость или менять диапазон только для прохождения safety screen нельзя без новой preregistration и инженерного обоснования.

Полные артефакты: [`STAGE4_A4_ORACLE_IDENTIFIABILITY.md`](STAGE4_A4_ORACLE_IDENTIFIABILITY.md), [`STAGE4_A4_NONLINEAR_VALIDATION.md`](STAGE4_A4_NONLINEAR_VALIDATION.md), [`STAGE4_A4_DEV_GAIN_TARGETS.md`](STAGE4_A4_DEV_GAIN_TARGETS.md), [`STAGE4_A4_DEV_CORNER_SCREEN.md`](STAGE4_A4_DEV_CORNER_SCREEN.md), [`STAGE4_A4_REAL_GAIN_TARGET_SAFETY.md`](STAGE4_A4_REAL_GAIN_TARGET_SAFETY.md), [`PREREGISTRATION_A4_AMENDMENT.md`](PREREGISTRATION_A4_AMENDMENT.md).

## Процесс и ограничения

- Авторский amendment остаётся **DRAFT**; научный руководитель не подтверждал его. Изначальный тег `prereg-A4` не изменялся; новый тег `prereg-A4-amendment` указывает на protocol commit `68374bd23da377f7e62def1156d2eacd605a35b7`.
- Код/диагностики зафиксированы в commit `6bdafa8`; опубликованные `main` и amendment tag проверены на GitHub. Production `controller_rl.pt` не менялся.
- H3 run не предпринимался; PPO не запускался. `control/final` не загружались и не оценивались.
- Дополнительный target-vector diagnostic — только development: без обучения/checkpoint load, без control/final и без изменения production weights; отчёт имеет code/data hashes.
- Все данные синтетические и относятся к цифровой модели; физическая калибровка и готовность к реальному оборудованию не заявляются. CUDA runtime на GPU не проверялся.
- Прохождение software tests не означает controller acceptance; абсолютные критерии `FA/static/Ts/OS`, raw-`K` gate и исходы A1/A2/A3 не пересматривались.

## Следующее решение

До любой новой H3 работы нужны review научного руководителя и заранее зафиксированный безопасный gain/rate envelope, который проходит нелинейные development gates. Если безопасная область не найдена без изменения исходных критериев, H3 остаётся закрытой отрицательным feasibility-результатом; control/final не вскрываются.