# C1 — единый адаптивный регулятор для упрощённого семейства объектов

**Дата:** 2026-12-09  
**Статус:** авторский DRAFT, зафиксирован до экспериментов C1; подтверждение научного руководителя ожидается.  
**Базовый source commit:** `ca32771aac5b287c945b8fc8b3b685226b797160`.  
**Связь с прежними линиями:** новая проверяемая гипотеза после отрицательных/неоценённых B3–B5 результатов. Исторические результаты не переопределяются; `controller_rl.pt` не используется как инициализация.

## 1. Гипотеза и область утверждения

Проверяется утверждение: **одна замороженная при применении CNN-policy, используя только измеряемую историю, адаптируется к широкому заранее заданному семейству устойчивых цифровых объектов лучше единого фиксированного per-channel PID там, где он теряет качество, и возвращает контролируемый процесс после изменения объекта.**

Проверка относится только к синтетической reduced-модели C1. Это не калибровка `plant_equations.py`, не доказательство для реального завода и не замена Level-2 полному ОДУ. Упрощение намеренное: четыре устойчивых динамических класса, конечная измерительная задержка, ограниченный привод, малый ненулевой шум и смена профиля; интеграторы и неустойчивые открытые объекты не входят в C1.

Гипотезы идут последовательно:

- **G0 — семейство требует настройки:** нижняя односторонняя 95%-я profile-cluster bootstrap граница отношения средних `IAE_fixed / IAE_profile-tuned >= 1.15`; matched PID не расходится. Если нет, CNN-line не запускается: при зарегистрированном семействе не доказана потребность в адаптации.
- **G1 — адаптация полезна:** на profiles, отобранных только baseline-правилом `IAE_fixed / IAE_profile-tuned >= 1.15`, нижняя 95%-я кластерная граница gap closure `(mean(IAE_fixed)-mean(IAE_CNN))/(mean(IAE_fixed)-mean(IAE_profile-tuned))` больше нуля, а медиана closure не ниже `0.30`.
- **G2 — регулируемость семейства:** на независимом тесте доля профилей, прошедших заранее определённый профильный gate, имеет одностороннюю точную 95%-ю Clopper–Pearson верхнюю границу не выше `5%` при `N=300`.

Результат `FAIL`, `UNDEFINED` или отсутствие кандидата допустимы и публикуются без изменения порогов. Положительный итог заранее не предполагается.

## 2. C1 Level-0 семейство

Восемь независимых каналов. Каждый profile содержит ровно два канала каждого класса `A–D`; назначение классов каналам случайно и заново перемешивается на каждом profile, чтобы фиксированный per-channel PID не мог кодировать класс только номером выхода. Level 0 — независимые каналы; слабая межканальная связь `|row-sum(offdiag)| <= 0.3` разрешается только как отдельный последующий Level-1 перенос после полного Level-0 PASS.

Все модели устойчивы по конструкции. Параметры выбираются до запусков; `K` — лог-равномерно, остальные интервалы — равномерно, если явно не указано иное. Условные ограничения в таблице входят непосредственно в sampler, а не проверяются постфактум:

| Класс | Структура и зарегистрированные диапазоны | Источник статуса |
|---|---|---|
| A | положительный gain `K=0.5..3`; один лаг `T=8..40` тактов; `theta=0.5..2` с условием `theta/T<=0.10` | synthetic prior, не оценка оборудования |
| B | положительный gain `K=0.5..2`; один лаг `T=1..4`; измерительное dead-time `theta=2..12` тактов, условно отбираемое с `theta/T>=1.5` | явно synthetic delay-dominant extension |
| C | `K=0.5..2`; два устойчивых лага `T1=2..12`, `T2/T1=4..10`; `theta/T1=0..0.20` | synthetic prior |
| D | `K=0.5..2`; underdamped second-order `wn=0.2..0.8 rad/tick`, `zeta=0.05..0.40`; `theta=0..2` | synthetic prior |

B не объявляется выведенным из полного ОДУ. Измерительная задержка хранится без clipping; модель обязана поддержать `theta` не менее 128 тактов технически, хотя C1 prior ограничен 12. На всех профилях одинаковы зарегистрированные actuator limits `|u|<=1`, `|du|<=0.20/tick`, actuator lag `0..2 ticks`, sensor noise `white N(0,0.01^2) + AR(1)` с `phi=0.7` и innovation std `0.01`, и quantization step `0.002` нормированных единиц. Noise realizations не переиспользуются между tuning и evaluation.

Управляющий знак задаётся известной физической конвенцией и не рандомизируется. Это намеренное ограничение: C1 проверяет adaptation к динамике, а не угадывание перепутанной полярности.

## 3. Сценарии, наблюдения, baseline-регуляторы

Горизонт каждого эпизода — 160 тактов. Для S1–S3 и S5 reference равен `0` до такта 20, `+0.5` на `[20,55)`, `−0.25` на `[55,90)`, затем `+0.25`; S4 сохраняет reference `0` весь эпизод. S5 переключает plant profile в такте 100, непрерывно сохраняя физическое состояние. Возмущения: S1 load step `+0.25` от такта 40; S2 impulse `+0.50` на такте 40 длительностью один такт; S3 ramp `0→+0.30` на `[40,60)`, далее hold; S4 — тихий контроль без технологического возмущения; S5 — смена profile в такте 100 без дополнительного возмущения. Все величины заданы в нормированных канальных единицах. S4 false-action считается только на тактах 40–159 и только при `|e|<=0.03`; референс постоянен, поэтому это действительно тихое окно.

CNN получает только окно длиной 64 такта `(измеренный выход, setpoint/error, фактически применённая команда)` и не получает `K/T/theta/zeta`, class ID, название изделия или privileged state. Одна замороженная policy выдаёт `du`; actuator saturation и slew применяются средой. CNN может иметь вспомогательные parameter/class heads только во время обучения; они не доступны policy на inference.

В таблицах обязательно сравниваются:

1. `fixed PID`: одна настраиваемая per-channel gain-матрица, оптимизированная только на design profiles;
2. `RLS-PID`: ограниченная online-идентификация/масштабирование на тех же входах и actuator limits;
3. `profile-tuned PID`: matched-model reference, отдельно настроенный для каждого profile на выделенных tuning-noise seeds и оцениваемый на независимых noise seeds;
4. одна CNN-policy без перенастройки.

CMA-ES fitness, ограничения gains, restart count и objective budget для fixed и profile-tuned PID фиксируются в коде/manifest до baseline qualification. Используются общие случайные числа внутри сравнения optimizer candidates, но tuning noise не пересекается с evaluation noise. Matched PID — comparator, не утверждение об абсолютном глобальном оптимуме.

## 4. Обучение и выбор кандидата

Один cross-channel 1D CNN с 64-tick history, zero-initialized action head и output `du`. Политика в применении не использует привилегированные параметры. Учитель — зарегистрированный profile-tuned PID; обучение: supervised imitation, затем 3 заранее ограниченные DAgger relabel rounds на собственных траекториях ученика. PPO не запускается в C1 первой версии: ранее он не нужен для проверки идентифицируемости и не должен скрывать BC/DAgger failure.

Максимум три запуска с разными заранее зафиксированными initialization seeds, одинаковыми train profiles, batch size `128` и бюджетом на каждый run: `8,000` supervised optimizer updates, затем `3` DAgger rounds по `2,000` updates (итого `14,000` updates/run). Checkpoint для каждого run выбирается только по заранее определённой validation objective; одинаковые optimizer/update limits применяются ко всем runs. Training/validation curves, action saturation, class accuracy и per-channel parameter `R2/RMSE` сохраняются. Любые изменения архитектуры, loss или budget после просмотра validation требуют отдельного нового hash-bound amendment; independent test не используется для настройки.

## 5. Splits и seeds

Profile seeds непересекаются и не повторяют B3–B5 allocations. На каждом profile/scenario предусмотрены четыре независимых noise repeats; общие noise seeds применяются парно ко всем контроллерам, но optimizer-specific tuning noise отделён от evaluation noise:

- design/baseline tuning: `150,000,000–150,000,199`;
- baseline-only qualification: `151,000,000–151,000,199`;
- training profiles: `152,000,000–152,004,999`;
- validation profiles: `153,000,000–153,000,099`;
- independent profile test: `154,000,000–154,000,299` (`N=300`);
- SPC calibration profiles: `155,000,000–155,004,999`.

Отдельные blocks: design sensor noise `160,000,000–160,009,999`; train noise `161,000,000–161,099,999`; validation noise `162,000,000–162,009,999`; independent evaluation noise `163,000,000–163,029,999`; calibration noise `164,000,000–164,009,999`; optimizer `165,000,000–165,009,999`; bootstrap `166,000,000–166,000,999`. До baseline qualification автоматический disjointness/fingerprint test должен подтвердить непересечение profile IDs и seeds. Qualification/test blocks не читаются до соответствующего разрешённого этапа.

## 6. Метрики и профильный gate

На каждом profile/scenario/noise pair сохраняются divergence, true/measured error, IAE, tail bias последних 20 тактов, `Ts` (10 consecutive ticks within `|e|<=0.03`), overshoot, actuator/slew saturation, false-action fraction и время возврата после смены профиля. В S4 `FA` — доля quiet ticks × channels, где одновременно `|e|<=0.03` и `|u|>0.10`, усреднённая по четырём noise repeats; profile gate требует `FA<=0.02`. Primary IAE на profile — среднее по S1–S3 и S5 и четырём парным noise repeats; S4 в quality ratio не входит. Расхождение с simulator oracle, если есть, не заменяет измеряемый output.

Для `K` C1 фиксирует `K(t)=mean_i |e_i(t)|` в нормированных канальных единицах. Raw `K` сохраняется без фильтрации как диагностический ряд. Двусторонний EWMA — отдельный C1 SPC monitor: `lambda` выбирается только на design split; `mu_K(t), sigma_K(t)` и limit `L` калибруются только на отдельном calibration S4-блоке с целевой calibration false-signal частотой 3% по верхней односторонней Wilson-границе; затем замораживаются. На independent S4 верхняя Wilson-граница episode false-signal rate должна быть `<=5%`. Возврат после S1–S5 — EWMA внутри control limits 10 последовательных ticks; время восстановления и доля возвратов сообщаются по profile. Этот C1 monitor не меняет и не заменяет официальный raw-`K` gate физического ОДУ.

Бинарный independent-test profile PASS требует одновременно: (а) нет divergence ни в одном зарегистрированном scenario/repeat; (б) `IAE_CNN/IAE_profile-tuned <=1.5` по определённому выше primary IAE; (в) `FA<=0.02` в S4; (г) для disturbance/profile-switch, вызвавшего EWMA-сигнал, сигнал возникает не позднее 10 ticks после события, затем EWMA остаётся внутри limits 10 последовательных ticks не позднее 25 ticks после сигнала. Если профиль не достигает зарегистрированного signal-trigger условия (true mean `K`-error > `0.10` не менее 5 ticks), recovery отмечается `NOT APPLICABLE`, но компонентные ошибки и IAE gates остаются обязательными. Итоговый сертификат публикует число failed profiles `k`, точную одностороннюю 95% Clopper–Pearson UCB и все компонентные причины провала. Независимые единицы — profiles, не повторы шума.

G1 closure считается как отношение разности средних на заранее baseline-qualified hard profiles; denominator должен быть положителен по baseline-only screen. CI — paired hierarchical bootstrap: сначала profile clusters, затем seeds внутри profile. Если denominator не определён/мал, G1 получает `UNDEFINED`, а не искусственное большое отношение.

## 7. Fail-closed порядок и публикация

1. Реализовать/проверить среду и interface parity; до изменения протокола не запускать learner.
2. Baseline-only design и one-use qualification. При G0 FAIL/UNDEFINED остановиться до training; диапазоны не перенастраивать по learner outcome.
3. Только после G0 PASS выполнять зарегистрированную train/validation sanity, строго последовательно. Overfit/family/DAgger пороги предварительно сохраняются в implementation amendment до запуска; первый определённый FAIL останавливает цепочку.
4. Independent test `N=300` разрешён только после единственного frozen validation-qualified candidate, с отдельным протокол/tag/hash и одноразовым seed block.
5. Любые технические ошибки документировать отдельно от научных FAIL. Допускаются исправления software defects; для повторного научного запуска требуются новый DRAFT, свежие seeds и явно указанный бюджет.

Существующие B3/B4/B5 data, checkpoints, diagnostics и результаты не переписываются и не используются как C1 test evidence. CUDA на физическом GPU и реальное оборудование считаются `NOT TESTED`, пока нет фактической проверки.
