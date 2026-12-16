# B5-C: аудит вычислительной стоимости

**Дата:** 2026-12-09.  
**Статус:** технический аудит, не baseline qualification и не научная оценка.

## Что точно произошло в attempt 2

В `tools/qualify_b5_baseline_gap.py`, `_run_budget_sensitivity()`, порядок для каждого бюджета такой:

1. `_fit_robust(design_profiles, budget)`;
2. `_fit_individual(qualification_profiles, budget)` — цикл по всем 40 профилям и tuning-noise;
3. для каждого restart сначала `_evaluate_controller("robust_pid", ...)`, затем `_evaluate_controller("individual_pid", ...)`.

Первый budget — sensitivity `500` objective evaluations, один restart. Логика runner означает, что до появления первой held-out метрики `robust_pid mean IAE=118.7217454575` были завершены и robust fit на design set, и все 40 individual fits с бюджетом 500; затем полностью вернулась оценка robust PID. Таким образом, утверждение «индивидуальная настройка CMA-ES ещё не началась» не соответствует порядку исполнения. Не получены individual-PID evaluation, ratio-of-means/cluster-bootstrap LCB и научный gate.

Общая отметка timeout `3600 s` не содержит stage-level timers. Нельзя определить, сколько времени заняли robust fit, individual fits и следующая individual evaluation, и нельзя приписать остановку только одному участку. Seed block attempt 2 остаётся `consumed`; повтор qualification запрещён. Единственное IAE не включается в сравнительный или научный вывод.

## Design-only runtime profile

Profiler `tools/profile_b5_cmaes.py` выполнил по одному 500-evaluation per-profile fit на детерминированном номинальном profile каждого класса, 5 зарегистрированных сценариев, горизонт 140; использованы отдельные optimizer/noise seeds. Qualification profiles и held-out оценки не загружались. Машина: Windows 11, Python 3.15.2, 8 логических CPU, CPU-only run.

| Класс | 1 worker, секунды | Параллельно 4 workers, секунды на job |
|---|---:|---:|
| A lag | 8.196 | 10.571 |
| B delay | 10.233 | 10.665 |
| C two-lag | 10.033 | 10.810 |
| D oscillatory | 10.081 | 10.538 |
| Все четыре jobs: wall time | 38.545 | 12.991 |

На этом коротком smoke четыре worker ускорили wall time примерно в `2.97×`, а не в `4×`. Номинальные линейные оценки только для individual fits с budget 500: 24 профиля — около `231 s` последовательно или `78 s` четырьмя workers; 40 профилей — около `385 s` или `130 s`. Это экстраполяция с четырёх фиксированных номинальных профилей, не runtime measurement полного qualification.

Primary/sensitivity B5 budgets составляют `500 + 3×1000 + 2000 = 5,500` objective evaluations на profile. Линейное масштабирование smoke показывает для individual-fit части около `42–71 min` на 24–40 профилях последовательно или `14–24 min` четырьмя workers. Эти оценки не включают robust optimizer, evaluations controllers, несколько evaluation repeats, bootstrap, файловые операции и возможное замедление на сложных профилях. Их нельзя использовать как подтверждённое время полной квалификации.

Machine-readable результаты: [`sequential profile`](../diagnostics/b5_cmaes_runtime_profile_seq_20261209.json), [`4-worker profile`](../diagnostics/b5_cmaes_runtime_profile_parallel_20261209.json). Оба запуска являются только compute profiling; metric values и найденные gains не использовались для выбора объекта или контроллера.

## Вывод и требования к будущему техническому запуску

- Гипотеза, что individual tuning — единственная причина таймаута, не доказана. Код показывает, что individual fits уже выполнялись; точное узкое место неизвестно без таймеров по каждому stage.
- Следующая разрешённая новая линия — отдельный C1 author-DRAFT с упрощённой синтетической моделью (`docs/PREREGISTRATION_C1.md`), а не третья попытка B5-C. Нынешний B5 block и порог не переиспользуются.
- Любой будущий baseline/qualification runner должен atomically сохранять завершённый fit и per-profile evaluation, иметь stage-level elapsed-time/CPU/memory telemetry и resume из проверенного checkpoint. Profile-level parallelism следует ограничить доступными cores; полный бюджет и число profiles нельзя менять по частичным результатам.
- Изменение размера профиля с 40 до 20–24 снижает вычисления, но само по себе не сохраняет статистическую мощность; его нельзя принимать без заранее проведённого power/precision анализа на design data и отдельного amendment.
