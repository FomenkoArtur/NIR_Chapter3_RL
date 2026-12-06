# H4: baseline benchmark по лестнице объектов

**Статус:** методическая/программная подготовка; авторский DRAFT, подтверждение научного руководителя ожидается. Это не результат обучения CNN и не confirmatory evaluation.

## Дизайн

`tools/benchmark_h4_baselines.py` создаёт общий development design для настройки, а затем независимо генерирует validation-профили и парные rollout seeds. В каждом episode один и тот же профиль, сценарий, шум и ограничения исполнительного механизма используются для шести baseline-регуляторов:

- PID с номинального FOPDT-профиля без перенастройки;
- единый PID, настроенный CMA-ES по development-ансамблю;
- PID, перенастроенный на известный validation-профиль по отдельному tuning seed (верхний matched reference);
- RLS-PID, начинающий с номинального PID;
- единый робастный MPC на зафиксированном development-ансамбле;
- matched MPC с моделью текущего профиля.

| Baseline | Роль в сравнении | Доступ к модели |
|---|---|---|
| PID с вала (`pid_nominal_fixed`) | Фиксированная deployment-точка отсчёта; выявляет необходимость адаптации | Только номинальная настройка вала |
| Единый PID, CMA-ES (`pid_unified_cmaes`) | Проверяет, достаточно ли одной настройки на ансамбль без нейросети | Тюнинг только по development-ансамблю |
| Перенастроенный PID (`pid_retuned_matched`) | Верхний reference для известного профиля, не deployment-кандидат | Знает текущий профиль; отдельный tuning seed |
| RLS-PID (`rls_pid`) | Онлайн-адаптивный небесный comparator | Только измерения/команды; ограниченная оценка усиления |
| Единый robust MPC (`mpc_robust_ensemble`) | Проверяет model-based robust control на фиксированном ансамбле | Замороженная development-модель/ансамбль |
| Matched MPC (`mpc_matched`) | Model-informed performance reference для конкретного профиля | Знает текущий профиль |

`H4` — седьмой сравниваемый контроллер после появления frozen candidate; он не входит в перечень шести baseline-регуляторов. Та же шестёрка используется на уровнях 0, 1 и 2; только fixed PID именуется `pid_nominal_fixed` на FOPDT и `pid_shaft_fixed` на полном ОДУ.

Уровень 0 использует независимые FOPDT-каналы; уровень 1 добавляет ограниченную перекрёстную связь. Возмущения S1–S3 стандартизованы в координатах выхода FOPDT и не являются заявлениями о производственном процессе. S4 — тихая проверка ложной активности. Для каждого ряда сохраняются профильный SHA-256, seed, IAE, хвостовая ошибка, Ts, OS, FA, насыщение, `max|du|`, measured/true динамический `K`, raw-gate excursion flags и divergence.

Калибровка моделей, PID/MPC и регуляторов использует development данные; validation seed другой и одинаков для парных controllers. Сводка небольшого прогона предназначена для smoke и отладки сравнения, а не для статистической сертификации. Следующий preregistered этап обязан использовать кластеризацию по независимым профилям; отдельные seed на одном профиле не считаются независимыми объектами.

## Уровень 2: полный физический ОДУ

`tools/benchmark_h4_ode_baselines.py` запускает парную baseline-оценку непосредственно через `plant_equations.py` и `plant_batch.py`. На уровне 2 сравниваются те же шесть ролей: fixed PID с вала (`pid_shaft_fixed`), единый PID после development-only CMA-ES (`pid_unified_cmaes`), единый MPC по замороженному development-ансамблю (`mpc_robust_ensemble`), RLS-PID (`rls_pid`), matched PID (`pid_retuned_matched`) и matched MPC (`mpc_matched_model`). Веса CNN не загружаются. Для каждого validation-профиля и сценария все контроллеры получают одинаковый шумовой seed; development и validation profiles генерируются разными seed и сохраняются в JSON вместе с SHA-256 параметров и gain-векторами matched PID.

Единый ODE-MPC заранее строит MPC-кандидат для каждого профиля development-ансамбля и выбирает среди предложенных команд ту, у которой минимален худший одношаговый прогноз ошибки выхода; все модельные наблюдатели затем обновляются фактически применённой общей командой. Это конечный набор сценарных кандидатов, а не глобально оптимальный min-max MPC и не сертификат робастности. Единые пределы для ODE-регуляторов составляют `|u| ≤ 1` и `|du| ≤ 0.25`; метрики отчёта сохраняют оба максимума. Сравнения matched PID/MPC являются информированными верхними baseline: они знают модель текущего validation-профиля и не являются deployment-кандидатами. Этот runner — development/validation диагностика уровня 2, а не H4 training, финальная оценка или статистический сертификат.

Короткий CPU smoke без построения MPC (для полного сравнения убрать `--skip-mpc`):

```powershell
python -m tools.benchmark_h4_ode_baselines --development-profiles 1 --validation-profiles 1 --replicates 1 --cma-iterations 1 --cma-population 4 --pid-candidates 4 --scenarios S4 --skip-mpc --output diagnostics\h4_ode_baseline_smoke.json
```

Полный ODE smoke с обоими MPC на тихом сценарии:

```powershell
python -m tools.benchmark_h4_ode_baselines --development-profiles 1 --validation-profiles 1 --replicates 1 --cma-iterations 1 --cma-population 4 --pid-candidates 8 --mpc-horizon 4 --mpc-moves 2 --scenarios S4 --output diagnostics\h4_ode_mpc_smoke.json
```

## Воспроизведение

Короткий CPU smoke (сохранить JSON в новый путь):

```powershell
python -m tools.benchmark_h4_baselines --level 0 --development-profiles 1 --validation-profiles 1 --horizon 24 --cma-iterations 1 --cma-population 4 --mpc-horizon 3 --mpc-iterations 3 --output diagnostics\h4_baseline_smoke.json
```

Development benchmark уровней 0–2 можно запускать с увеличенным числом независимых профилей и оптимизационным бюджетом; output path должен быть новым, чтобы не перезаписывать сохранённые результаты. Оба runner не принимают `final` split и не открывают holdout. Переход на уровень 2 не означает обучения автономной CNN и не разрешает открывать control/final наборы.

Все численные пороги из существующей приёмки остаются неизменными. Raw `K` остаётся официальным gate; данная диагностика дополнительно сохраняет истинный `K`, но не калибрует EWMA и не меняет SPC-протокол. Production и checkpoint веса не загружаются и не модифицируются.
