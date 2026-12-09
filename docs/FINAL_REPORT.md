# Итоговый отчёт НИР: перенос регулирования на цифровом двойнике

**Дата:** 09.12.2026

**Статус протокола:** авторская preregistration/amendments; подтверждение научного руководителя ожидается.

**Итог:** программный прототип и отдельные исследования B1–B4 выполнены до зарегистрированных стоп-условий; польза CNN-регулятора не доказана. B4 Path-2 baseline gate завершился `FAIL`; B5-C attempts 1/2 закончились технически: во второй attempt зарегистрирована одна held-out mean IAE, но aggregate ratio/LCB и научный gate не получены. B5-C остаётся `NOT EVALUATED / TECHNICAL FAILURE`; CNN sanity не запускалась, готовность к реальному оборудованию не заявляется.

## Цель и тезис

Проверялась гипотеза, что один CNN-контроллер или ограниченная CNN-поправка помогает PID, настроенному на базовый вал, при смене цифрового изделия — прежде всего там, где базовый PID заметно уступает PID с перенастроенными коэффициентами. Тезис не сводился к «CNN лучше PID»: matched PID/MPC считаются информированными ориентирами, а практическая ценность сети должна подтверждаться неинфериорностью на контрольных профилях и переносом на сложные профили. Все профили синтетические.

## Что построено

- Сосредоточенная пакетная модель четырёх процессов — точение, фрезерование, нагрев в печи и закалка — с 17 внутренними состояниями, 8 выходами и меняющимися технологическим заданием и допусками (`plant_equations.py`, `plant_batch.py`). Это физически мотивированный цифровой прототип, не полный и не калиброванный двойник конкретного завода.
- CNN/RL, PID, MPC, RLS-PID и исследовательский PID+CNN интерфейс; сценарии, выбор и переключение цифровой номенклатуры; динамический `K` с временными весами МАИ и `CI/CR`; GUI с АФХ/Найквистом, Боде, обобщённым MIMO Найквистом, классическим дискретным Михайловым и руководством по чтению графиков.
- SPC/EWMA shadow-протокол, модальные/Розенброк-анализы, сохранение измеренного и истинного `K`, защитный API, OOD fallback, логирование и offline replay; roadmap R0–R4 приведён в [`REAL_EQUIPMENT_ROADMAP.md`](REAL_EQUIPMENT_ROADMAP.md).
- Для H4 B1 добавлены FOPDT expert levels 0/1, frozen PID/exact-model MPC registry для уровня 2, paired sanity evaluator и fail-closed sanity runner. Исторический V1 overfit был `UNDEFINED` (`closure=1.5487` с недостижимым reference gap); B2 повторил level-0 на fresh seeds: baseline-family qualification PASS (`fixed/expert IAE=48.148/20.413`, ratio lower 95% bound `2.141`), затем overfit closure дал определённый `FAIL=-1.3726` (numerator `−29.4366`, denominator `21.4456`). Family/DAgger B2 не запускались после определённого overfit failure; уровни 1/2 и основной H4 budget заблокированы. См. [`H4_SANITY_RESULTS.md`](H4_SANITY_RESULTS.md).
- Для отдельной H4 B4 гипотезы добавлены разнородные устойчивые A/B/C/D reduced plants, source-response fitter и инкрементные class experts с baseline-only qualification. B/D явно маркированы как синтетические расширения; full ODE остаётся transfer-only для B4.

## Результаты экспериментов

| Гипотеза/этап | Статус и доказательство |
|---|---|
| H1: неинфериорность residual-CNN на control | Не подтверждена: validation-qualified CNN-кандидата нет, независимые control outcomes не открывались. |
| H2: residual-CNN закрывает разрыв с PID с вала | Не доказана. A1 — валидный отрицательный результат; A2 — две технически прерванные попытки, H2 **не оценён**; A3 — валидный отрицательный validation результат: median closure `−0.9348`, 95% CI `[−1.2669, −0.6532]`. См. [`STAGE4_A3_RESULT.md`](STAGE4_A3_RESULT.md). |
| H3: gain-scheduled PID/CNN | Не обучалась. Нелинейные safety gates не пройдены на проверенных development targets/смеси; H3 — NO-GO для этих заранее определённых вариантов, не доказательство невозможности любого планировщика. |
| SPC для `K` | EWMA report-only, пока не согласована. Raw measured-`K` gate и границы не менялись; шумовые raw-выходы сообщаются отдельно. |
| Контроллерная приёмка | Ни один CNN checkpoint не квалифицирован; production `controller_rl.pt` не заменён. Software PASS не равен controller PASS. |
| H4 B1 learning sanity | Авторские amendments V1/B2, supervisor confirmation pending. V1 historical: overfit `UNDEFINED` (`closure=1.5487` with non-positive denominator), family/DAgger references undefined. B2 fresh level-0 family qualification PASS; one-profile overfit is defined but FAIL (`closure=−1.3726`, numerator `−29.4366`, denominator `21.4456`). B2 family/DAgger `NOT_RUN` under stop-on-overfit-failure; levels 1/2 not run, no candidate, no main budget. |
| B3 reduced-model study | Separate author-DRAFT after negative full-ODE results; full ODE remains Level 2. Fresh baseline qualification on tagged seed `65,000,000` **PASS** (`IAE_fixed=135.7394`, `IAE_expert=56.4708`, ratio `2.4037`, lower one-sided 95% bound `1.8889`, no divergence). Design-only delay-floor sensitivity at `0/0.25/0.5` ticks gives ratios `2.014/2.229/2.536` and reserve-crossing fractions `42.80%/48.05%/69.35%`; `0.25` is synthetic, and `rho=0.99` remains diagnostic only. Exact PI parity **PASS**. Attempt 1 was a defined **FAIL** (`closure=−6.4559`); the separately hash-bound A4 retry, published before attempt 2, was also a defined **FAIL** (`closure=−0.6586`, `IAE_zero=287.0370`, `IAE_expert=149.6702`, `IAE_policy=377.5099`, no divergence). The two-attempt learner budget is exhausted. Family/DAgger, Level 1/2, main training, control/final, and `N=300` remain **NOT RUN/BLOCKED**; production weights are unchanged. See [`H4_B3_FAMILY_DESIGN_SCREEN.md`](H4_B3_FAMILY_DESIGN_SCREEN.md), [`H4_B3_FAMILY_QUALIFICATION_RESULT.md`](H4_B3_FAMILY_QUALIFICATION_RESULT.md), [`PREREGISTRATION_B3_AMENDMENT_3_SANITY.md`](PREREGISTRATION_B3_AMENDMENT_3_SANITY.md), [`PREREGISTRATION_B3_AMENDMENT_4_OVERFIT.md`](PREREGISTRATION_B3_AMENDMENT_4_OVERFIT.md), and [`H4_SANITY_RESULTS.md`](H4_SANITY_RESULTS.md). |
| B4 heterogeneous-family baseline screens | Original qualification aggregate fixed/retuned IAE LCB95 `1.9582` passed but class cross-tuning **FAIL** (`4/12` cells). Three preregistered structural design iterations passed `7/12`, `7/12`, `6/12`; A/C/D still failed. Post-hoc Path 2 one-use qualification: fixed PID/expert ratio `1.6451` (LCB95 `1.5338`, PASS), unified robust PID/expert ratio `0.8161` (LCB95 `0.7763`, FAIL), expert divergence `0/60`. The composite fallback fails because the robust-PID degradation gate does not pass; its observed mean IAE was lower than the retuned-expert mean. B4 learner sanity/training, Level 1/2, control/final, and `N=300` remain **NOT RUN / STOPPED**. See [`H4_B4_BASELINE_QUALIFICATION_RESULT.md`](H4_B4_BASELINE_QUALIFICATION_RESULT.md), [`H4_B4_STRUCTURAL_DESIGN_RESULTS.md`](H4_B4_STRUCTURAL_DESIGN_RESULTS.md), and [`H4_B4_PATH2_QUALIFICATION_RESULT.md`](H4_B4_PATH2_QUALIFICATION_RESULT.md). |
| B5-C robust-vs-individual baseline qualification | **NOT EVALUATED / TECHNICAL FAILURE:** attempt 1 stopped at profile-fingerprint preflight (`NameError: d`) before metrics. The sole retry (attempt 2) passed preflight and design smoke but timed out after first held-out `robust_pid` mean IAE `118.7217454575` on 40 profiles; aggregate ratio, bootstrap LCB95 and scientific gate were not produced. Attempt-2 block is consumed; a third attempt is not authorized. See [`H4_B5_QUALIFICATION_ATTEMPT_1.md`](H4_B5_QUALIFICATION_ATTEMPT_1.md), [`H4_B5_QUALIFICATION_ATTEMPT_2_REVISION2.md`](H4_B5_QUALIFICATION_ATTEMPT_2_REVISION2.md) and the [failure record](../diagnostics/b5_baseline_gap_qualification_attempt2_revision2_technical_failure_20261209.json). |

### RLS-PID и CNN: доступные сопоставимые результаты

| Набор / семейство | RLS-PID closure IAE gap | CNN residual closure IAE gap | Вывод |
|---|---:|---:|---|
| Validation S1 | `0.449` (95% CI `[0.380, 0.514]`) | A3 `−0.9348` | RLS выше `q_min=0.30`; A3-кандидат хуже fixed PID. |
| Validation S2 | `0.395` (`[0.344, 0.438]`) | A3 `+0.0209` | RLS выше `q_min`; CNN lower bound не прошёл H2. |
| Validation S3 | `0.435` (`[0.345, 0.515]`) | A3 `−1.4524` | RLS выше `q_min`; A3-кандидат хуже fixed PID. |
| Ранее просмотренные жёсткие development S1/S2/S3 | `0.096 / 0.024 / 0.030` | Для A3-кандидата сопоставимый H2-прогон не проводился | RLS не закрывает challenge-разрыв; CNN-оценки на этих профилях нет, поэтому утверждать преимущество или проигрыш CNN нельзя. |

Это результаты разных заранее описанных диагностических этапов, а не новый confirmatory head-to-head эксперимент. RLS validation не является production acceptance: его абсолютный S4 FA остаётся значительно выше справочного лимита `0.02`. Полная таблица baseline-профилей и ограничения: [`STAGE4_A4_NONLINEAR_VALIDATION.md`](STAGE4_A4_NONLINEAR_VALIDATION.md) и [`HARD_PRODUCT_BENCHMARK.md`](HARD_PRODUCT_BENCHMARK.md).

### H3: реальные target-векторы и выпуклые смеси

Новый diagnostic прогнал 12 ранее просмотренных синтетических development-профилей × S1–S4 × 6 парных seed (48 profile/scenario ячеек). Точки gate — `IAE ≤ 1.5× fixed PID`, `ΔFA ≤ 0.01`, отсутствие divergence; критерии не менялись.

| Вариант | Худший IAE/fixed | Ячейки с IAE fail | Худший `ΔFA` | Ячейки с FA fail | Divergence |
|---|---:|---:|---:|---:|---:|
| Точный matched retuned PID | `1.319` | `0/48` | `+0.1833` | `7/48` | `0/48` |
| Точный H3 target gains | `1.299` | `0/48` | `+0.2417` | `5/48` | `0/48` |
| Target gains с ограничением скорости | `1.512` | `1/48` | `+0.3000` | `10/48` | `0/48` |
| H3-смесь `0.25` | `1.671` | `1/48` | `+0.3111` | `14/48` | `0/48` |
| Full-PID-смесь `0.25` | `2.154` | `1/48` | `+0.3111` | `14/48` | `0/48` |
| H3-смесь `0.50` | `1.672` | `1/48` | `+0.2278` | `8/48` | `0/48` |
| Full-PID-смесь `0.50` | `1.581` | `1/48` | `+0.3194` | `10/48` | `0/48` |
| H3-смесь `0.75` | `1.382` | `0/48` | `+0.2972` | `9/48` | `0/48` |
| Full-PID-смесь `0.75` | `1.216` | `0/48` | `+0.1472` | `7/48` | `0/48` |

Ни одна конфигурация не прошла объединённые gates. В исходной проверке 50 box-corners IAE нарушили 2 точки, FA — 50, расходимостей не было. Следовательно, экстремальность углов объясняет часть IAE-отказов, но **не** объясняет FA-проблему: реальные profile-specific targets и convex blends также нарушили FA gate. Вывод ограничен проверенными gains, профилями и rate schedule; он не доказывает невозможность иного безопасного закона планирования. Полные таблицы, поseedовые строки и hashes: [`STAGE4_A4_REAL_GAIN_TARGET_SAFETY.md`](STAGE4_A4_REAL_GAIN_TARGET_SAFETY.md), [`diagnostics/stage4_a4_real_gain_target_safety.json`](../diagnostics/stage4_a4_real_gain_target_safety.json).

## Структурные результаты и ограничения

- Матрица Розенброка имеет численный ранг `23/25` при указанной нормировке/tolerance в исследованных точках; `rho < 0.999` не достигнут рассмотренными LQI/PID/MPC sweeps. Это не универсальное доказательство невозможности любого регулятора и не следует смешивать с конечногоризонтным нелинейным поведением.
- Reduced LQI и анализ активной замороженной ветви имеют ограничения; численный радиус сам по себе не доказывает глобальную устойчивость переключаемого нелинейного объекта.
- Модельные параметры и what-if профили не калиброваны по паспорту или реальным измерениям. Выводы относятся только к реализованному синтетическому двойнику.
- CUDA runtime на физическом GPU не проверялся. Имеющаяся software-проверка выполнялась на CPU; она не подтверждает GPU-эквивалентность.
- Научный руководитель не подтверждал авторские протоколы и margins. Официальные пороги S1–S4 и raw-`K` не менялись; EWMA не переводилась в официальный gate.
- `control/final` не открывались. Выполнены только малые author-DRAFT learning sanity runs; основной H4 budget/PPO не запускались; production-веса не менялись.

## Итог и воспроизведение

На текущих данных разумно заключить: RLS-PID уже закрывает часть validation-разрыва без нейросети, но на ранее выбранных жёстких development-профилях его перенос ограничен; residual-CNN не дала положительного H2 на validation; проверенные H3 gain targets не удовлетворили авторским nonlinear safety gates. B3 baseline-семейство квалифицировано, но две BC-only level-0 overfit попытки не воспроизвели SIMC эксперта. В B4 три baseline-only structural iterations не прошли class cross-tuning; после post-hoc Path-2 fixed PID прошёл свой ratio gate, но единый CMA-ES robust PID не оказался хуже класса экспертов в требуемой мере (ratio `0.8161`, LCB95 `0.7763`). B5-C attempt 1 остановилась до метрик; attempt 2 timed out после одной held-out средней IAE `118.7217`, но полный baseline-gap gate не вычислен, поэтому итог — `NOT EVALUATED / TECHNICAL FAILURE`, а не научный `PASS`/`FAIL`. Оба block израсходованы, третьей попытки нет. Это не подтверждает необходимость CNN на B4 synthetic Level-0 семействе; B5-C не подтверждает и не опровергает baseline-разрыв. Learner, control/final, Level-2 transfer и `N=300` не запускались. Новое исследование требует отдельного решения и свежего заранее зафиксированного протокола.

После B5-C attempt 2 software suite: `570 passed, 1 xfailed`; целевые B5-модули: `39 passed`; offscreen `check_gui.py` подтвердил 11 вкладок, сценарии и смену номенклатуры; `pip check` сообщил `No broken requirements found`; JSON parsing и `git diff --check` прошли. Эти software результаты не меняют научный B5-C `NOT EVALUATED / TECHNICAL FAILURE` и не отменяют B4 Path-2 baseline FAIL. В Windows Python 3.15 / PySide6 6.12.1 чистый `import PySide6.QtWidgets` и baseline `final-negative-result` ранее воспроизводили DLL error при установленном x64 VC++ runtime `14.51.36247.00`; project entry points проходят через bootstrap в `gui/__init__.py`. CUDA GPU не проверялась.

PowerShell-команды и точные ограничения проверки приведены в [`README.md`](../README.md). Итоговая трассировка требований: [`REQUIREMENTS_TRACEABILITY.md`](REQUIREMENTS_TRACEABILITY.md).