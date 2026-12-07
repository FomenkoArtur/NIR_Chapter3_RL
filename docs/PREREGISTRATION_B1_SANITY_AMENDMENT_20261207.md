# Preregistration B1 — sanity amendment, 2026-12-07

**Status:** зафиксировано автором до новой baseline-qualification и новых sanity-оценок; подтверждение научного руководителя ожидается. Это DRAFT, не утверждённый кафедрой протокол.

**Purpose:** уточнить определённость H4 sanity-гейтов после того, как предыдущие level-0/1 запуски на старом семействе дали нулевые или отрицательные baseline-разрывы. Старые запуски сохраняются как исторические диагностические результаты; они не являются повторной оценкой по этой поправке и не открывают обучение.

## 1. Фиксируемое семейство и baseline-only qualification

- Для FOPDT levels 0/1 используются `K/K0 ∈ [0.3, 3.0]`, `tau/tau0 ∈ [0.5, 2.0]`, `theta/theta0 ∈ [0.5, 3.0]`, `theta0 = 1` sample; `theta` continuous и fractional-delay effect реализован линейной интерполяцией соседних команд. Level-1 coupling остаётся в объявленном диапазоне генератора. Seeds qualification, identifiability и sanity — независимые блоки.
- Семейство квалифицируется только по двум baseline-регуляторам, без загрузки или оценки CNN: один фиксированный SIMC PI по номинальному FOPDT `K0=1`, `tau0=8`, `theta0=1`, actuator lag `0.5` (один gain-вектор для всех профилей, без level-1 decoupler) и профильный SIMC PI (level 1 применяет зарегистрированный DC decoupler).
- Qualification включает 40 независимых profile clusters на каждое из `S1/S2/S3` и 4 парных sensor-noise seeds на профиль. Для каждого профиля сначала усредняются повторные IAE; uncertainty считается profile-cluster bootstrap, стратифицированным по сценарию, 10 000 resamples. Основная baseline-qualification метрика — отношение средних `mean(IAE_fixed_PI) / mean(IAE_expert)`, не среднее отношений.
- Family qualification **PASS** только когда одновременно нижняя односторонняя 95% bootstrap-граница абсолютного разрыва `IAE_fixed_PI − IAE_expert` строго выше нуля и нижняя односторонняя 95% граница отношения не ниже `1.5`. Иначе H4 closure gates для этой семьи **не определены для оценки сети**; сеть не запускается. Семейство допускается перестраивать только по baseline-регуляторам и до нового network outcome, с новой датированной/hash-bound поправкой и новыми evaluation seeds.
- Отчёт сохраняет на каждом профиле `IAE_fixed_PI`, `IAE_expert`, paired gap/ratio CIs и fixed/expert divergence flags/fractions. Любая divergence fixed PI публикуется, а не удаляется из IAE сводки.

## 2. Sanity metrics, excitation и правила статуса

- Численные пороги из B1 не изменяются: single-profile closure `≥0.90`, family closure `≥0.70`, DAgger retention `≥0.90`. При отсутствии положительного знаменателя соответствующий гейт получает `UNDEFINED`, не `FAIL` и не `PASS`.
- Single-profile closure сохраняет зарегистрированную формулу относительно нулевого действия: `(IAE_zero − IAE_network) / (IAE_zero − IAE_expert)`. Overfit оценивается на том же train profile и disturbance, но на 20 новых sensor-noise seeds, отсутствовавших в train rollout. Отчёт отдельно сохраняет числитель, знаменатель и per-seed значения.
- После baseline qualification семейный closure измеряет именно задачу перенастройки: `(IAE_fixed_base_PI − IAE_network) / (IAE_fixed_base_PI − IAE_expert)`, отношение средних по парным строкам; `IAE_network / IAE_expert ≤ 1.1` показывается как справочная метрика, а не gate. Per-profile таблица содержит fixed PI, expert и network IAE, paired fixed-minus-expert CI, divergence fraction и network/expert ratio.
- DAgger retention использует фиксированный base PI как reference на FOPDT levels 0/1 и сохраняет формулу как отношение улучшений относительно privileged policy. Если reference gap неположителен, retention — `UNDEFINED`. На уровне 2 используется заранее зарегистрированный reference; порог не меняется.
- В train rollout для FOPDT levels 0/1 добавлены step-reference transitions: `+0.12` с 12-го по 23-й такт, `−0.12` с 24-го по 35-й, затем номинальный reference. S4 остаётся тихим и не получает reference step. Это даёт динамическое возбуждение без изменения `S1–S4` и измерительных границ.
- Отдельная identifiability-диагностика использует новые validation profiles и независимый многоканальный PRBS probe `±0.12`, hold `4` ticks, фактически приложенные `u` и измерительную историю длиной `32` такта. Фиксированная ridge regression (`alpha=10`, train/test разделение по profile 75/25) сообщает по каждому каналу `K`, `tau`, `theta`: held-out `R²`, RMSE и MAE. Это описательная finite-sample проверка; порога PASS для identifiability не вводится.
- Строгая лестница: (1) baseline-only qualification level 0; (2) только при qualification PASS — level-0 overfit/family/DAgger; (3) все три gate level 0 должны быть определены и PASS, прежде чем запускать level-1 qualification и sanity; (4) level 2 разрешён только после всех трёх определённых PASS-гейтов level 1. Любой `FAIL`/`UNDEFINED`/отсутствующий артефакт блокирует следующую ступень. Старые результаты не удовлетворяют новой цепочке.
- Основной H4 budget, production checkpoint, control/final и `N=300` остаются закрыты; эта поправка разрешает только baseline qualification, параметрическую identifiability диагностику и последовательные learning sanity согласно правилу выше.

## 3. Независимые seeds и аудит окружения

- Qualification profile seeds: `64_300_000` для level 0, `64_400_000` для level 1; sensor-noise block — profile seed `+20_000...+20_003`. Identifiability profile seeds: `64_500_000` и `64_600_000`. Sanity base seeds: `64_700_000`, `64_800_000`, `64_900_000` для levels 0/1/2 соответственно. Overfit noise seeds производятся отдельным stream из sanity seed; train noise не переиспользуется.
- Базовый expert registry v2 создан до новых baseline-evaluation: `tuned/h4_expert_registry_b1_sanity_20261207.json`, registry SHA-256 `9b0a2f65ce3ab9d84047b01b7795e097767881cc5936e7c600163b2d67dece5d`.
- GUI diagnosis в текущем Windows venv: Python `3.15`, PySide6 `6.12.1`; Windows x64 VC++ runtime registry/file version `14.51.36247.00` найден. Чистый `import PySide6.QtWidgets` и baseline `final-negative-result` всё ещё воспроизводят DLL load failure. Project entry points (`run_gui.py`, `check_gui.py`) после `import gui` проходят; причина исходного Qt loader failure не доказана и должна оставаться помеченной как environment/import-order issue, не как отсутствующий VC++ runtime.

## 4. SHA-256 фиксация до новых научных прогонов

Хеши ниже связывают новый registry, генератор, evaluator, тренировочный rollout path и проверки с этой DRAFT-поправкой. Если любой из этих файлов изменится до завершения qualification/sanity, соответствующий результат требует новой поправки и новых seeds.

| Файл | SHA-256 |
|---|---|
| `plant_fopdt.py` | `7ff7d725b60e72c5fa419cfbfa0e4ecf70a78341379d4dec15b3a30fbe0b21a2` |
| `plant_equations.py` | `78c1b5a0635fac97551151c503e12725913075de90a2a8336d647cffb171b1fc` |
| `plant_batch.py` | `fc4f1f11fed0ebe38b79c2e692a17bfcf32645bd45cb551aa6fc823fd2fb0fe9` |
| `ode_regulators.py` | `67d55b170562ddeacff63b7fc70db662a585b12a177d16121be65e7f68c1c662` |
| `h4_experts.py` | `1dba85c78895e1b21d575f775437bd9d71300c8153c5c0e0d944d6717ea819d8` |
| `h4_family_qualification.py` | `870ee65a0549c6758064fdb733ac00659990b6776a8a45645a5f8f8cf2a0b65a` |
| `h4_sanity.py` | `20c362534dcdbc71da263d6ba3b3798f93e6c6e30eaf1e5f86134674cfde2b18` |
| `h4_rollouts.py` | `9d0430fc3297edd2ed6e969140969acc09a99c819aab74cb6dd98cb0c07f350d` |
| `h4_policy.py` | `253cbdde0596cee63758166824256d7936c5d64a1cf99ae8f657dc00c1322087` |
| `h4_training.py` | `9a9b37cb7fff110af488d472760d67a13397cfb1076131f1212d62266bf0b853` |
| `h4_curriculum.py` | `c7da7cc37cd33240fdd40dc3c753cd5fc9ef58ab7d0f8eda9754aafebcb4e289` |
| `h4_orchestration.py` | `1f7512ddb479cbea8032483f69f481b713512cf7d430ab6a67c524a6b6b03eaf` |
| `tools/build_h4_expert_registry.py` | `1be6090765b34bdf2dba9af59a08eba04438f8c1c7856bd2042d0fd68c627446` |
| `tools/qualify_h4_family.py` | `1184b5c9bf61ef59d985afd5f26441a386a2915886d695dda8c6b6e64fe0974a` |
| `tools/identify_fopdt_parameters.py` | `54cf3c05bef9fbfd279ea991acddb28eb6ac452b290feb28612b73692531d678` |
| `tools/run_h4_sanity.py` | `c39c743d5acee004c866bb58af00fd5db0e5f0bec921916fa26988315fa78121` |
| `tools/worst_case_search.py` | `ef13b50f4b6477455bdafefa9e27d0467ce4e683216380d2fd6570278d4190f4` |
| `tuned/pid_ode_profiles.json` | `605b85315033af83cdc46fc6122cd2b415e10957a7ced46b04f9f9df1ad2b9f0` |
| `tuned/pid_ode.json` | `088086b5dc65d4fe8005965ea792fb26047b2f5972af0dde14ce86a588e36601` |
| `tuned/h4_expert_registry_b1_sanity_20261207.json` | `18f518cdad017c887272546b0683f0b14f7fa2e1b31017147ecbe6785638f1c6` |
| `ensemble/acceptance/test_h4_fopdt.py` | `e12502a91f35b7c7b368d467bf95ce0e030e43083dba3d3225b4485cb820e27` |
| `ensemble/acceptance/test_h4_rollouts.py` | `31a57a73609883fb2504f657d633829d204571d5eb960748b5be75b2d562f690` |
| `ensemble/acceptance/test_h4_experts_sanity.py` | `f8f58e19fa2c3db1bd5696254449fdacddaa9b0f5cf84b203b95bb0d0e896454` |
| `ensemble/acceptance/test_h4_family_qualification.py` | `bba9c0cb99d9a91d8df81e3c6f86f4376f4c8e5eabbb48057781d8b07b58b408` |
| `ensemble/acceptance/test_qt_dll_bootstrap.py` | `4f3558201f1a3be46dcff453053a6159fae53993f2178b828e684e9b805b9844` |
| `gui/__init__.py` | `fc7e0328b21079b09cd9a316a56d49754625cf82c54086bb35d861647943b2b8` |
| `run_gui.py` | `9708242772ba93f912c16c004f6151094cdc18ec2eb70e9e5412a3cd5b255b57` |
| `check_gui.py` | `93f20875372e288d1ddd2552dea489e5f954710f0aa3f0a81911f2da7d9059f3` |
| `docs/PREREGISTRATION_B1.md` | `64db22000d5d7d797af6a8dc9285077aa7346f12aca3989a2ab31652ab4d3e80` |

No additional H4 network outcome or training update is part of this amendment.