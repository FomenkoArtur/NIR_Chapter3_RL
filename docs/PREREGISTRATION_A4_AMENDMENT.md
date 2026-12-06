# Поправка A4 к prereg-A4: H3 gain-scheduler safety envelope — DRAFT

**Статус:** предложено автором; подтверждение научного руководителя ожидается. Не является согласованным протоколом или разрешением на H3-обучение.

**Дата:** 2026-12-06

**Исходная preregistration:** [`PREREGISTRATION_A4_H3.md`](PREREGISTRATION_A4_H3.md), неизменённый исходный тег `prereg-A4` (`8f588ef`). Поправка публикуется отдельным тегом `prereg-A4-amendment`; исходный тег не переписывается.

**CODE_COMMIT:** `6bdafa8` — validation-only identifiability, nonlinear PID/RLS comparisons, development gain targets and corner screen. Checkpoints и holdout-данные не включены.

**Последний пакет тестов до amendment:** `346 passed, 1 xfailed`; это software verification, не controller acceptance.

## Причина поправки

- Замороженный active-branch критерий `rho_H3 <= rho_fixed_PID + 0.005` конфликтует с поведением насыщаемого нелинейного PID: даже согласованные PID часто имеют `rho >= 1`, хотя на выбранных нелинейных траекториях не расходятся. Первоначальный диапазон `[0.975, 1.025]` покрывал только `5.5%` P и `0.8%` I validation retune targets.
- A3 oracle pipeline и его знак/масштаб проверены отдельно; H2 A3 остаётся валидным отрицательным результатом. H3 — отдельная гипотеза в пространстве PID-параметров.
- Причина изменения зафиксирована до любого H3 outcome; CNN не обучалась, control/final не вскрывались.

## Изменённое предложение критерия

1. **Относительная локальная rho-диагностика:** на той же development-модели и frozen tick `40/70/85/100` сравнивать

   `rho_output_H3 <= max(rho_output_fixed_PID, rho_output_matched_PID) + 0.005`.

   Значение `rho` публиковать как диагностику, а не сертификат безопасности; оно не заменяет нелинейные проверки, не скрывает внутренние моды и одинаково показывается для fixed/matched PID, RLS-PID и H3 corners.

2. **Диапазоны target-множителей:** только по 12 зарегистрированным `development` профилям; на каждом профиле retune PID использовал 128 кандидатов и фиксированный отдельный seed. Для каждого канала
   `mP_low = min(kp_retuned / kp_shaft) / 1.10`,
   `mP_high = max(kp_retuned / kp_shaft) * 1.10`, и аналогично для `ki`.
   Множители `m0/m1` используют P-диапазон и одинаковую метку от одного `kp`; `kd` остаётся fixed в H3-актере, а matched PID хранит свой `kd` отдельно как performance/rho reference. Целевые отношения и bounds: [`STAGE4_A4_DEV_GAIN_TARGETS.md`](STAGE4_A4_DEV_GAIN_TARGETS.md), [`diagnostics/stage4_a4_dev_gain_targets.json`](../diagnostics/stage4_a4_dev_gain_targets.json).

3. **Основное safety-условие — нелинейное:** на заранее определённой 50-точечной axis/diagonal corner сетке development bounds, с общими парными seed, требовать одновременно отсутствие divergence, profile/scenario `IAE_H3 / IAE_fixed_PID <= 1.5` и `FA_H3 - FA_fixed_PID <= 0.01`. Для повторяемости параметры gains сглаживаются EMA `beta=0.20`, изменение ограничивается `|Δlog(m)| <= 0.0025` за такт; исходная команда/anti-windup/actuator limits сохраняются. Этот limited screen не является полным перебором `2^24`; состав сетки и фактически достигнутые множители обязательны в отчёте.

4. Абсолютные gates `FA/static/Ts/OS`, raw-`K` официальный gate, H1/H2 margins/splits и все прочие preregistration criteria **не меняются**. Report-only EWMA остаётся shadow. Результаты и raw/true `K`, alarm/recovery сохраняются отдельно. Никакой gate не может быть смягчён для получения PASS.

## Результаты feasibility, на которых основан статус

- Validation-only: ideal H3 mapping с точным знанием профиля даёт IAE gap closure `1.005/0.989/0.956` по S1/S2/S3; это привилегированная верхняя оценка. RLS-PID даёт `0.449 [0.380, 0.514]`, `0.395 [0.344, 0.438]`, `0.435 [0.345, 0.515]`; нижние 95% profile-bootstrap границы выше `q_min=0.30`. Но в validation S4 FA RLS равна `0.608` против `0.706` у fixed PID, что не достигает абсолютного reference `0.02`.
- На development hard profiles RLS IAE gap closure по ratio of means только `0.096/0.024/0.030` для S1/S2/S3; значит, он не закрывает stress-transfer задачу так, как на validation. Matched PID остаётся oracle/performance reference.
- Development corner screen: `0/50` сеточных точек проходит объединённые nonlinear safety limits; divergence `0/50`, но худший profile/scenario IAE ratio `2.667`, а минимальный среди worst-case FA differences — `+0.1472`. Относительный rho прошёл `2205/2400` точек, `195` не прошли; поэтому rho оставлен диагностикой. При замороженном log-slew заданные target-диапазоны не достигаются за эпизод: фактически реализованные множители около `0.705–1.393` для P и `0.705–1.169` для I.
- Полные отчёты: [`STAGE4_A4_NONLINEAR_VALIDATION.md`](STAGE4_A4_NONLINEAR_VALIDATION.md) и [`STAGE4_A4_DEV_CORNER_SCREEN.md`](STAGE4_A4_DEV_CORNER_SCREEN.md). Выводы относятся к синтетическим цифровым профилям, не к реальному станку.

## Решение до возможного обучения

**H3 training: NO-GO по текущей amendment.** Идеальный validation scheduler показывает потенциал, а RLS недостаточно на development stress-профилях, но зарегистрированный nonlinear corner safety gate провален `0/50`; следовательно, нет заранее подтверждённой области gain-mножителей, на которой можно безопасно обосновать H3 run. Не начинать supervised/PPO, не выбирать кандидата и не открывать control/final. Для продолжения потребуется отдельное пересмотренное feasibility-исследование/поправка с руководителем; bounds, rate limit или safety gates нельзя менять только ради PASS.

Если будущая версия протокола пройдёт feasibility и получит отдельное разрешение пользователя/руководителя, бюджет — максимум **один** H3 training attempt; validation-only selection; control/final — один раз только для единственного frozen-кандидата, прошедшего критерии. Иначе закрыть H3 без обучения и сохранить отрицательный safety-feasibility результат.

**Holdout discipline:** все текущие вычисления использовали только `development` и ранее разрешённые `validation` данные. `control/final` не загружались, CNN outcome не оценивался, production weights не менялись.
