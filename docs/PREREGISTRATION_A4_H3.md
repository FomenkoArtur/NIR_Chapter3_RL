# Поправка A4/H3: CNN-планировщик коэффициентов PID — DRAFT

**Статус:** проект, зафиксированный автором; подтверждение научного руководителя ожидается. Это не заявление о согласовании и не разрешение на обучение, вскрытие holdout-наборов или реальные испытания.

**Дата подготовки:** 2026-12-06

**CODE_COMMIT:** `c8d9092d2bdbac090b011cf7d5a0bc59b6c06c74` (A3 audit tools, test suite and frozen-corner results).

**Тег:** `prereg-A4` должен ссылаться на отдельный protocol commit до любого будущего обучения.

**Базовые PID gains:** `tuned/pid_ode.json`, SHA-256 `088086b5dc65d4fe8005965ea792fb26047b2f5972af0dde14ce86a588e36601`.

## Причина и разделение результатов

- A1 остаётся валидным отрицательным результатом H2 для аддитивной поправки; A2 — технически не завершён, H2 не оценён; A3 — валидный отрицательный результат H2 для supervised additive residual. Эти исходы не пересматриваются новой гипотезой.
- Аудит A3 подтвердил parity fixed-PID evaluator (`max relative metric error=1.69e-12`), воспроизвёл A3 scale-1 H2 (`−0.934823`, абсолютное расхождение `3.15e-9`) и воспроизвёл capped oracle closure `0.8863` на validation. Ошибка знака/масштаба в этих проверках не найдена.
- Oracle малым усилением не удовлетворяет: `391.8759` при справочном пределе `0.5`. Его высокий gap closure — привилегированная диагностическая верхняя оценка, а не безопасный controller и не гарантия CNN.
- H3 — отдельная исследовательская гипотеза о планировании PID gains, а не продолжение H2 и не изменение исхода H2.

## H3: вопрос и предлагаемая структура

Вопрос: может ли причинная CNN по измерительному окну `N(t−31:t)` и предыдущей приложенной команде `u(t−1)` без доступа к скрытому состоянию выбрать небольшие gain-множители fixed PID с вала, сохраняя non-inferiority на control и улучшая H2 на стрессовых цифровых профилях?

- ПИД остаётся единственным формирователем команды и сохраняет существующие насыщение, slew limit и anti-windup.
- Для канала `i` задаётся `z_i=clip((|e_i|−0.12)/(0.25−0.12),0,1)`, `s_i=z_i²(3−2z_i)` и `kp_i(e)=kp_shaft_i * [m0_i + (m1_i−m0_i)*s_i]`; `e_i` — та же нормированная ошибка, которую использует PID. `ki_i=ki_shaft_i*mI_i`; `kd_i=kd_shaft_i` фиксирован.
- Актор выдаёт по каждому каналу три log-gain множителя `m0/m1/mI`; `log(m)` ограничивается `log([0.975,1.025])`, а нулевой выход головы даёт ровно `m=1.0` и точный fixed-PID старт. Ни одно legacy `.pt` не используется.
- Выходы ограничиваются заранее установленным диапазоном, сглаживаются EMA в log-space (`β=0.20`) и ограничиваются по скорости изменения `|Δlog(m)|≤0.0025` за такт. Эти параметры — авторское предложение DRAFT; до разрешения на обучение их нужно либо сохранить, либо заменить в новой preregistration.
- `m0`/`m1` получают supervised labels `log(kp_retuned/kp_shaft)`; `mI` — `log(ki_retuned/ki_shaft)`. Так как retuned PID имеет один пропорциональный gain, метка для `m0` и `m1` одинакова. Метки формируются только из PID-only design данных; команды во время выполнения сеть не выдаёт.

## Замороженная локальная проверка диапазона

Проверены все бинарные endpoint combinations `kp0` и `ki` для каждого из 8 каналов: `2^16=65,536` уникальных локальных матриц на frozen point. Endpoint `kp1` не создаёт нового zero-error Jacobian: гладкая интерполяция имеет нулевой наклон при `e=0`; это не проверяет nonlinear high-error response. Проверены 5 цифровых изделий (`plant_equations.PRODUCTS`) и такты `40,70,85,100`, всего `1,310,720` комбинаций.

- Для диапазона `[0.975, 1.025]` максимальный output-radius increase — `0.0040557`, что удовлетворяет заранее заданному относительному правилу `rho_H3≤rho_fixed_PID+0.005` во всех frozen points. Внутренние моды классифицированы с проектной `STABILITY_TOL`; известные marginal modes не были переименованы в unstable.
- Для `[0.95, 1.05]` найден counterexample: на валу, tick 40, output `rho` увеличился на `0.0080283`, выше allowance `0.005`. Для `[0.5,3.0]` counterexample найден за 128 углов: shaft/tick 40, `rho` увеличился на `0.2272165`.
- Полный результат: `diagnostics/stage4_a4_gain_corner_screen_full_0p975_1p025.json`; широкие диапазоны также сохранены, включая counterexample `[0.5,3.0]` в `diagnostics/stage4_a4_gain_corner_screen_0p5_3p0.json`. Повторить full enumeration: `python -m tools.audit_h3_gain_corners --low 0.975 --high 1.025 --output diagnostics/stage4_a4_gain_corner_screen_full_0p975_1p025.json --markdown docs/STAGE4_A4_GAIN_CORNER_SCREEN_full_0p975_1p025.md`.

### Предварительный blocker: диапазон почти не покрывает PID retune targets

На зафиксированном validation PID-only screen (`16` профилей, CNN не загружалась) `121/128` пропорциональных target ratios (`94.5%`) и `127/128` интегральных ratios (`99.2%`) выходят за `[0.975,1.025]`. Диапазоны целей: `kp 0.0408–4.4908`, `ki 0.00857–2.8543`; средняя абсолютная ошибка log-target после clipping составляет `0.891` для P и `1.193` для I. `kp0` и `kp1` имеют одинаковую target label, поскольку matched PID выдаёт один коэффициент `kp`. Профильная таблица и hash входного baseline screen: `diagnostics/stage4_a4_gain_target_coverage.json`; повторить: `python -m tools.audit_h3_gain_target_coverage`.

**Решение на сейчас: H3 training BLOCKED.** Стабильный по локальному rho диапазон, проверенный выше, слишком узок относительно доступных перенастроенных gain labels. Не начинать supervised/PPO runs и не объявлять этот диапазон достаточным для задачи масштабирования. Для продолжения нужна новая baseline-only feasibility-разработка: например, per-channel безопасная область gain multipliers или другой явный параметрический класс; затем заново полностью проверить диапазон по тому же rho-rule и отдельно сообщить clipping/coverage. Любое изменение bounds, mapping или критериев фиксируется новой версией протокола до H3 training; нельзя просто расширить диапазон после просмотра CNN результата.

## Неизменные критерии, сравнения и splits

- H1/H2 margins, статистика, PID-only eligibility и splits остаются дословно такими, как в `PREREGISTRATION.md`: IAE ratio UCB `≤1.05`; FA difference UCB `≤+0.01`; хвостовая static difference UCB `≤+0.005`; H2 family-wise lower bound `>0` по S1–S3 и median closure `≥q_min=0.30`; H1 оценивается первой.
- Сравнивать fixed shaft PID, retuned PID, shaft-model MPC, matched MPC, замороженный RLS-PID и H3 gain-scheduled PID на одинаковых profile/scenario/noise/seed. Retuned PID/MPC — performance references, а не требование их превзойти.
- Train/validation/control/final profile registry и независимые seed blocks не менять задним числом; ранее просмотренные stress profiles остаются development. Final — только новые удержанные механизмы/экземпляры из основной preregistration.
- Сохранять raw measured `K`, true `K`, report-only EWMA, alarms и времена восстановления. Raw-`K` остаётся официальным gate; EWMA не переводится в обязательный gate без отдельного согласования.
- Абсолютные gates `static/Ts/OS/FA` сохраняются неизменными и публикуются отдельно. Локальный rho screen не является доказательством нелинейной/переключаемой устойчивости.

## Будущий бюджет и стоп-правила — НЕ РАЗРЕШЕНИЕ НА ЗАПУСК

- После снятия feasibility blocker и только после отдельного пользовательского разрешения: максимум два supervised attempts с фиксированными seeds `9_300_001`, `9_300_002`; по 20 эпох; одинаковая модель/бюджет; checkpoint selection только на validation. PPO этим DRAFT не разрешён.
- На validation до H1/H2 подтверждения публиковать gain target coverage, train/validation regression error, validation closed-loop H1/H2, `rho` и clipping/saturation statistics. При отсутствии validation-qualified checkpoint — stop, H2 not passed, control/final закрыты.
- Control/final outcomes открываются ровно один раз только для единственного замороженного validation-qualified кандидата и после отдельного разрешения пользователя. Если такого кандидата нет, наборы не открывать.
- Перед любым обучением требуется новая зафиксированная версия протокола, где feasibility blocker снят, указаны hashes, конфиг, seeds, диапазоны и руководительское согласование либо честный статус «подтверждение ожидается». Текущий тег `prereg-A4` (если будет создан) фиксирует только этот DRAFT и сам по себе не разрешает training.

## Ограничения

Модель синтетическая и не калибрована по паспортным/измерительным данным. A3/A4 проверки выполнены на CPU; CUDA runtime на физическом GPU не проверялся. Готовность к реальному оборудованию не заявляется; roadmap R0–R4 остаётся только планом безопасного перехода.