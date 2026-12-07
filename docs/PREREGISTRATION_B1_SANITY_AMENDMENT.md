# Preregistration B1 — поправка до learning sanity

- **Дата фиксации:** 2026-12-07
- **Статус:** зафиксировано автором до sanity-запусков; подтверждение научного руководителя ожидается. Это не заявление о согласовании.
- **Базовый preregistration tag:** `prereg-B1` → `069f6f85cd5b14d51ce3978f69d376d125897036`.
- **Исходный HEAD подготовки:** `f93655862fbd3e178412687c6da50e81e6309304`.
- **Фиксация исходников:** исходные hashes ниже заморожены до соответствующего sanity-запуска; изменение любого файла до запуска требует новой поправки и новых hashes.

## Границы и цель

Поправка добавляет только три дешёвые научные sanity-проверки для H4 B1. Она не меняет основную гипотезу, семейство B1, основные train/validation/final/control правила, main-training budget, H1/H2 criteria, официальный raw-`K` gate или holdout policy. Ни основной H4 бюджет, ни `control/final`, ни сертификация `N=300` этой поправкой не разрешаются.

Sanity лестница идёт последовательно по уровням объекта `0 → 1 → 2`. Проверки и демонстрации используют только train profiles; оценки семейства и DAgger используют отдельные validation profile/noise seed. Провал overfit означает проблему pipeline и останавливает всю лестницу. Провал семейного/DAgger gate делает уровень непригодным для основного бюджета, но не запрещает диагностически проверить следующий уровень.

## Замороженные эксперты

- **Уровень 0:** поканальный SIMC PI для FOPDT. Для коэффициента объекта `K`, постоянной времени `tau`, суммарной задержки `L = theta + actuator_tau`: `tau_c = max(0.20 tau, L)`, `Kp = tau / (K (tau_c + L))`, `Ti = min(tau, 4 (tau_c + L))`, `Ki = Kp / Ti`. Коэффициенты не подбираются оптимизатором; команда ограничена `|u| ≤ 1` и шагом `|du| ≤ 0.25`.
- **Уровень 1:** те же заранее фиксированные SIMC PI gains плюс статический DC decoupler `solve(coupling, measured_error)`; иных параметров по evaluation не настраивается.
- **Уровень 2:** frozen per-product PID gains из текущих `tuned/pid_ode_profiles.json` / `tuned/pid_ode.json` — экспертные метки для имитации. Дополнительный comparator — `ode_regulators.MPC` с параметрами соответствующего продукта/профиля; MPC является model-informed reference и не подменяет deployment expert.
- Все контроллеры используют только измеряемые выходные ошибки; hidden states и параметры не передаются в их action API. Привилегированная signature применяется только как supervision target в соответствующей фазе обучения.
- Registry содержит provenance, SHA-256 исходных файлов и hash содержимого. Замороженный файл: `tuned/h4_expert_registry.json`; `registry_sha256 = 0af51d98808de3e21f3de361dc24d786d84bac7ba8bd91c0e5ba6ed8a8111c63`, файл SHA-256 `e63e22094181660b1aecb9881b87253250909e72222aec36ada07d64d42a0d0a`.

## Проверки и пороги

1. **Оверфит одного изделия, уровень:** привилегированная CNN обучается на одной train-профильной траектории эксперта и оценивается на тех же заранее заданных profile/disturbance/sensor seeds. Gap closure определяется как `(IAE_zero − IAE_policy) / (IAE_zero − IAE_expert)`. Проход: closure `≥ 0.90`, определённый положительный reference gap и ноль divergence. Если проверка не проходит, немедленно остановиться и искать ошибку конвейера; следующие sanity и уровни не запускать.
2. **Семейство:** фиксированные 8 train-профилей уровня, распределённые по S1–S4, используются для privileged imitation. Отдельные 8 validation-профилей и другие disturbance/sensor seeds используются для парного сравнения CNN, нулевой команды и того же frozen expert. Проход: среднее по профилям gap closure `≥ 0.70`, положительный определённый reference gap и ноль divergence.
3. **DAgger:** adaptation учится по траекториям собственной политики на train split; оценка — на тех же заранее сформированных validation-профилях/seed, что и privileged policy. Retention считается `(IAE_zero − IAE_DAgger) / (IAE_zero − IAE_privileged)`. Проход: `≥ 0.90`, положительный определённый privileged improvement и ноль divergence. Если не пройдено, отчёт включает held-out `R²`/RMSE по каждому нормированному signature-блоку (gain, time constants, delay, actuator lag, coupling, sensor) как диагностическую оценку восстанавливаемости; это не сертификат физической идентифицируемости.

Если знаменатель closure `≤ 1e-10`, gate считается неопределённым и не проходит; порог или baseline после наблюдения результата не меняются. Записать per-profile IAE, static, `Ts`, `FA`, divergence, raw/true `K`-выходы, размеры residual/команд, split и seed provenance.

Фиксированный sanity budget: один профиль — 160 supervised updates; семейство — 100 supervised updates на 8 профилях; DAgger — до 10 adaptation rounds. Эти обновления являются только малыми sanity-экспериментами, не preregistered main training runs. Уменьшать или расширять бюджет после просмотра метрик нельзя.

## Стоп-правила и последующие работы

- Выполнять sanity для level 0, затем level 1, затем level 2. Основной бюджет разрешён только на уровнях, прошедших все три gates.
- При DAgger retention ниже `0.90` зафиксировать `R²`/RMSE по signature-блокам; основной бюджет на этом уровне не запускать.
- Даже если все уровни проходят, основной H4 budget остаётся закрытым до короткого Colab T4 smoke (2 updates), парного CPU/GPU parity на одних seeds, записи фактической аппаратуры/версий и отдельного решения пользователя. Этот документ не подтверждает доступность Colab/GPU.
- `control/final`, production-веса `controller_rl.pt` и `N=300` не читать, не изменять и не запускать. Никаких кандидатов в production не продвигать.

## Source hashes по этапам sanity

Основная таблица ниже фиксирует файлы, прочитанные до первого (level-0) sanity-запуска; для каждого уровня использовались именно эти hashes. После level-0 результата изменены только sequencing guard и его unit test; их новые hashes записаны в отдельном continuation clarification ниже, до level-1/2 запуска. Эти процедурные хеши не ретроактивно меняют provenance level 0. Регистр hex незначим.

| Файл | SHA-256 |
|---|---|
| `h4_experts.py` | `174fbbe076d2119d7742ce54543feff889c81afa594e22352dd25a568fe68110` |
| `h4_sanity.py` | `7d0bfd6c51ef1577e584ed10c6ed95301a778c69a4a7cf09055ad0129cea2998` |
| `h4_rollouts.py` | `151009d20878fe6391b5bac63114fd5d635bab2ab4ce3edd57b32f414381d193` |
| `h4_policy.py` | `253cbdde0596cee63758166824256d7936c5d64a1cf99ae8f657dc00c1322087` |
| `h4_training.py` | `9a9b37cb7fff110af488d472760d67a13397cfb1076131f1212d62266bf0b853` |
| `h4_orchestration.py` | `1f7512ddb479cbea8032483f69f481b713512cf7d430ab6a67c524a6b6b03eaf` |
| `h4_curriculum.py` | `c7da7cc37cd33240fdd40dc3c753cd5fc9ef58ab7d0f8eda9754aafebcb4e289` |
| `plant_fopdt.py` | `7bb384a4ac0acf9b34c157dcef81f4e7fed36429a946364c837826423fd0d0b9` |
| `plant_equations.py` | `78c1b5a0635fac97551151c503e12725913075de90a2a8336d647cffb171b1fc` |
| `plant_batch.py` | `fc4f1f11fed0ebe38b79c2e692a17bfcf32645bd45cb551aa6fc823fd2fb0fe9` |
| `ode_regulators.py` | `67d55b170562ddeacff63b7fc70db662a585b12a177d16121be65e7f68c1c662` |
| `ode_scenarios.py` | `c330c5449972a1ef21ca517370022e356e88ae32658de1b04fc1e4123b1ba610` |
| `config.py` | `98d1d34975861eea22168612d2135e3d03b72d9569e5ac2e0911389e611b434c` |
| `gui/ahp_weights.py` | `f2192a6028b36b71e607776bb31d1bb463b8017a007fae83f91554629114edfe` |
| `tuned/pid_ode_profiles.json` | `605b85315033af83cdc46fc6122cd2b415e10957a7ced46b04f9f9df1ad2b9f0` |
| `tuned/pid_ode.json` | `088086b5dc65d4fe8005965ea792fb26047b2f5972af0dde14ce86a588e36601` |
| `tools/build_h4_expert_registry.py` | `650b49b18fa7fb7fe29c4525b0d9c702743dea9f4aa660ea9f392bfcbf9032c1` |
| `tools/run_h4_sanity.py` | `16a28d240030fdddde34af09c003241f6934c804b91f645f7f4e9dc3402a6d9fe` |
| `ensemble/acceptance/test_h4_experts_sanity.py` | `28d7bf5af38fd58af0758136625b7a03fb5e30421cb309b0b84f784abdb198a6` |
| `ensemble/acceptance/test_qt_dll_bootstrap.py` | `4f3558201f1a3be46dcff453053a6159fae53993f2178b828e684e9b805b9844` |

Последовательный sanity runner: `python -m tools.run_h4_sanity --registry tuned/h4_expert_registry.json --expected-registry-sha256 0af51d98808de3e21f3de361dc24d786d84bac7ba8bd91c0e5ba6ed8a8111c63 --device cpu --output-dir diagnostics/h4_learning_sanity`. До первого вызова этого runner научные sanity не запускались.

## Level-0 procedural clarification before level 1/2

**Дата:** 2026-12-07, после завершения level-0 sanity и до level-1/2. Авторская DRAFT; подтверждение руководителя ожидается. Это исправляет только преждевременную остановку последовательного runner, а не переопределяет критерии или скрывает level-0 результат.

Level 0: overfit PASS (`1.5487`); family closure неопределён (`zero IAE=10.504`, expert IAE `17.706`, policy IAE `63.226`, 0 divergence); DAgger retention неопределён. Поскольку запрос требует выполнить лестницу 0→1→2, исправленное правило: только провал overfit останавливает все более высокие уровни. Family/DAgger failure остаётся NO-GO для main budget данного уровня, но разрешено завершить sanity на следующих уровнях. Level 0 не повторять; его сохранённый результат не изменяется.

| Изменённый файл для продолжения | SHA-256 до level-1/2 |
|---|---|
| `tools/run_h4_sanity.py` | `b8a8ff2a8a1c5ebeb34bbbbdb55be5f13b06e5aba728549929e03fe3c1cd2957` |
| `ensemble/acceptance/test_h4_experts_sanity.py` | `acf5327755d6670b7fedcafa14224daa5b3a077d1233ef3ccbc309a47a4fed79` |

Продолжение: `python -m tools.run_h4_sanity --registry tuned/h4_expert_registry.json --expected-registry-sha256 0af51d98808de3e21f3de361dc24d786d84bac7ba8bd91c0e5ba6ed8a8111c63 --device cpu --start-level 1 --output-dir diagnostics/h4_learning_sanity`. Перезапуск level 0 запрещён.