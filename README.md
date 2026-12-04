# NIR Chapter 3 — ODE/CNN control prototype

Прототип моделирует технологические процессы пакетной ОДУ-моделью и сравнивает свёрточный RL-регулятор с PID/MPC. Это вычислительный прототип, а не откалиброванная модель реального оборудования; текущий checkpoint не проходит приёмочные gates (подробности: [`docs/DEFENSE_READINESS.md`](docs/DEFENSE_READINESS.md)).

## Установка

Из корня проекта в PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`hw.py` автоматически выбирает CUDA/XPU или CPU. По умолчанию используется `auto`; можно явно задать `$env:NIR_DEVICE = 'cpu'` или `$env:NIR_DEVICE = 'cuda'`. Для CUDA установите подходящую сборку PyTorch для своей системы до установки зависимостей.

## Запуск GUI

```powershell
python run_gui.py
```

`controller_rl.pt` хранится через Git LFS и загружается при клонировании с установленным Git LFS. Если checkpoint недоступен, приложение можно запустить для моделирования и сравнения доступных регуляторов без RL.

Вкладка «Моделирование» позволяет выбрать изделие, сценарий, а также включить смену на другое изделие внутри эпизода и задать такт перехода. Физические состояния сохраняются; номинальное задание для нового изделия пересчитывается от состояния перехода, PID/MPC переключаются на профиль нового изделия, а CNN/RL продолжает тот же checkpoint и историю наблюдений.

## Как читать графики

- `K(t)` — динамический суперкритерий МАИ; зелёная полоса `[0,47; 0,53]` — неизменный допуск. Приёмка `tools/validate_k.py` разделяет истинный `K` процесса и измеренный `K`; noisy S4 считает эпизод нарушением при хотя бы одном raw-выходе за полосу и требует верхнюю одностороннюю 95%-ю Wilson-границу не выше 5%. Текущие raw измерения этот gate не проходят из-за гауссового шума датчика; см. фактические доли и CI в `docs/DEFENSE_READINESS.md`.
- `uᵢ(t)` и `Nᵢ(t)` показывают только CNN/RL. `K(t)` и физический `x(t)` сравнивают PID, MPC и CNN/RL; разомкнутый ОУ показывается отдельно как справочный результат.
- На физическом графике сравнивайте измеренный `x(t)` с заданием `x*(t)` и коридором `x*(t) ± h(t)`. Выход за коридор — нарушение допуска; смотрите, возвращается ли показатель в полосу без большого перерегулирования и постоянного остатка.
- Вертикальная фиолетовая линия отмечает смену изделия; надпись показывает старое и новое изделие. Это модель непрерывной переналадки, а не холодный рестарт или эксперимент на реальном оборудовании.
- В таблице проверяйте `Ts`, `IAE`, долю активности/выходов и отдельно проценты снижения IAE CNN/RL относительно PID и MPC. Для формальной оценки используйте `tools.validate_graphs`, а не только визуальное впечатление.
- Веса МАИ в таблице параметров приведены для `t=0`, начала закалки, конца нагрева/чистового точения и чистового фрезерования; рядом показаны `CR` исходных матриц Саати. Вкладка `Обобщённый Найквист det(I+L)` строит MIMO-обход; отдельная вкладка `Михайлов` строит характеристический годограф полной локальной замкнутой дискретной модели после билинейного преобразования. Все частотные статусы относятся к локальной frozen-time линеаризации и не гарантируют глобальную устойчивость нелинейного объекта.

Чтобы продемонстрировать перенос одного и того же RL-регулятора при смене изделия, загрузите checkpoint, включите «Смена изделия в этом прогоне», выберите другое изделие и установите такт перехода. Текущий production checkpoint не проходит formal acceptance; это будет видно по метрикам и остаётся ограничением результата.

## Проверки и приёмка S1–S4

```powershell
$env:NIR_DEVICE = 'cpu' # замените на 'auto' на машине с GPU
python -m pip check
python -m pytest -q
python check_gui.py
python tools\validate_k.py --noise-seeds 1000 --switch-seeds 100 --seed 62000 --noise-scale 1.0 --weights controller_rl.pt --output diagnostics\k_acceptance.json
python tools\validate_graphs.py --no-png --keys shaft,flange,housing,axis,new --scen S1,S2,S3,S4 --weights controller_rl.pt
# Команда ниже требует локально созданный candidate-файл; он не хранится в Git.
python tools\validate_graphs.py --no-png --keys shaft,flange,housing,axis,new --scen S1,S2,S3,S4 --weights controller_rl_step4_cv_candidate.pt
python tools\evaluate_scalability.py --weights controller_rl.pt --seeds 20261206,20261207,20261208 --candidates 384 --no-frequency --output diagnostics\scalability_production_final.json
python tools\evaluate_scalability.py --weights controller_rl_step4_cv_candidate.pt --seeds 20261206,20261207,20261208 --candidates 384 --no-frequency --output diagnostics\scalability_step4_cv_candidate_verified.json
```

`tools.validate_k.py` и `tools.validate_graphs.py` возвращают exit code `1` при gate FAIL; текущие production и validation-selected candidate ожидаемо FAIL, и их результаты не следует заменять непрошедшими весами. Тесты кода проверяют реализацию, но не доказывают качество регулятора, калибровку цифровой модели или выполнение CUDA на GPU.
Повторная проверка `controller_rl_step4_cv_candidate.pt` от 04.12.2026 подтвердила FAIL S1–S4 и локальной устойчивости; подробные числа и raw-K шумовой reference приведены в [`docs/SCALABILITY_EXPERIMENT.md`](docs/SCALABILITY_EXPERIMENT.md). Raw-K event gate даёт 751/1000 выходов даже у безрегуляторного reference, поэтому его результат остаётся отдельной официальной диагностикой и не будет подменён EWMA; текущий авторский протокол допускает только заранее ограниченное train/validation исследование после Packages 1–2.
Результаты SPC/modal/LQI: [`docs/STAGE1_2_SPC_MODAL_REPORT.md`](docs/STAGE1_2_SPC_MODAL_REPORT.md) и [`docs/STAGE3_FEASIBILITY_REPORT.md`](docs/STAGE3_FEASIBILITY_REPORT.md); LQI feasibility завершилась FAIL, EWMA остаётся report-only. Новая preregistration Stage 4 зафиксирована автором до обучения, подтверждение научного руководителя ожидается; её tag — `prereg-final`. Текущая работа проходит подготовительные Packages 1–2 и затем ограниченное train/validation исследование; независимые control/final outcome данные остаются закрыты до отдельного подтверждения автора.
Команду `validate_graphs.py` для `controller_rl_step4_cv_candidate.pt` выполняйте, только если отдельный candidate-файл создан локально; этот файл игнорируется Git и не является production checkpoint.

Подготовка residual-CNN и ранее просмотренный development benchmark: [`docs/STAGE4_HYBRID_BENCHMARK.md`](docs/STAGE4_HYBRID_BENCHMARK.md); авторские критерии и splits: [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md); план: [`docs/STAGE4_TRAINING_PLAN.md`](docs/STAGE4_TRAINING_PLAN.md). Benchmark включает небесный RLS-adaptive PID и двухуровневый paired bootstrap по профилям/seed. Подтверждение научного руководителя ожидается и не заявляется. Финальные control/final outcome данные закрыты до отдельного подтверждения автора; исторический hybrid JSON — только development-диагностика, не статистический вывод.