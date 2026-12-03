# Аудит состояния проекта NIR_RL_Open

> **Архивная запись от 18.11.2026.** Факты и выводы ниже относятся к прежнему состоянию; текущий статус и проверенные команды находятся в `docs/DEFENSE_READINESS.md`.

Дата: 2026-11-18. Ветка `master`, все изменения **не закоммичены**.
Аудит выполнен подпроцессом-аудитором: файлы проекта не изменялись (создан только этот файл),
`rl_trainer.py` и тяжёлые симуляции (`tools/validate_graphs.py`) не запускались.

`git status --short` на момент аудита:

```
 M config_rl.py
 M fastsim.py
 M gui/afc_bode.py
 M gui/main_window.py
 M gui/nomenclature.py
 M gui/simulation.py
 M mpc_control.py
 M pid_control.py
 M plant.py
 M plant_equations.py
 M requirements.txt
 M rl_core.py
 D obsolete architecture-search script
?? docs/GRAPH_MEMO.md
?? plant_layer.py
?? tools/
```

## Сводная таблица

| # | Требование | Статус | Доказательство (команда → вывод) |
|---|---|---|---|
| 1 | Поддерживаемый RL использует фиксированную ODE-CNN архитектуру | ✅ | Архитектура задаётся в `config_rl_ode.py`; актуальный протокол и команды — `docs/DEFENSE_READINESS.md` |
| 2 | `optuna` удалён из `requirements.txt`; импортов нет | ✅ (⚠️ .venv) | `grep -i optuna requirements.txt` → пусто, `EXIT=1`; `git diff requirements.txt` → строка `-optuna>=3.6.1`. `grep -rn "import optuna\|from optuna" --include=*.py .` → пусто, `EXIT=1`. ⚠️ в `.venv` пакет ещё установлен (`optuna 5.0.0`) — код от него не зависит |
| 3 | Нет маркеров `RL-CONFIG` / `RL-CORE` | ✅ | `grep -rn "RL-CONFIG\|RL-CORE" . --exclude-dir=.venv --exclude-dir=.git --exclude-dir=__pycache__` → пусто, `EXIT=1` |
| 4 | `RL['DR']` / `RL['OOD']` — физические величины (MASS/STIFFNESS/WEAR_RATE/HEAT_TRANSFER), не `a`/`c` | ✅ | `grep -n "'DR'\|'OOD'\|MASS\|STIFFNESS\|WEAR_RATE\|HEAT_TRANSFER" config_rl.py` (см. §4 — точные диапазоны) |
| 5 | `pytest ensemble/acceptance -q` | ⚠️ | `1 failed, 74 passed in 3.95s`; упал `test_wp7.py::test_strict_zero_on_unexcited_channels` — ожидаемо (см. §5) |
| 6 | `check_gui.py` в offscreen: 9 вкладок, импорты PID/MPC | ✅ | `QT_QPA_PLATFORM=offscreen .venv/bin/python check_gui.py` → `Найдено вкладок: 9`, все `OK`, `Импорт PIDController: OK`, `Импорт MPCController: OK` (см. §6) |
| 7 | Публичные имена `rl_core.py` не переименованы | ✅ | `grep -n "^class \|^def " rl_core.py` → `class PPO` (913), `class RLEnv` (371), `class RLPolicy` (769), `class ActorCritic` (686) |
| 8 | В `plant_equations.py` только векторизация, без смены физики | ✅ | `git diff --stat plant_equations.py` → `20 insertions(+), 2 deletions(-)`; в диффе только `ndim`/`moveaxis`/`ValueError` (см. §8) |
| 9 | `docs/GRAPH_MEMO.md` есть, `docs/WORK_REPORT.md` нет или черновик | ✅ | `wc -l docs/GRAPH_MEMO.md` → `140`; на момент проверки `ls docs/WORK_REPORT.md` → `Нет такого файла или каталога`, `EXIT=2`, позже файл появился параллельно (187 строк, сам объявлен «Черновик»); файл не трогался (см. §9) |
| 10 | Smoke-импорты и батчевый прогон конечен | ✅ | `imports ok`; `finite True` (см. §10) |

## Детали

### §1. Статус обучения

Архитектура и конфигурация активного PPO-контура фиксированы в `config_rl_ode.py`; отдельный поиск архитектур не поддерживается. Команды установки, обучения и проверки перечислены в `Start.txt` и `docs/DEFENSE_READINESS.md`. Отчёт о защите является единственным актуальным источником результатов и ограничений; этот аудит сохранён как историческая запись и не должен использоваться для запуска текущего кода.

### §2. optuna

```
$ grep -in optuna requirements.txt
(пусто)                       EXIT=1
$ git diff requirements.txt
-optuna>=3.6.1
$ grep -rn "import optuna\|from optuna" . --include=*.py --exclude-dir=.venv --exclude-dir=.git
(пусто)                       EXIT=1
$ .venv/bin/python -c "import optuna; print(optuna.__version__)"
installed 5.0.0
```

В историческом снимке 18.11.2026 слово «Optuna» отмечено в старых текстах и тогдашнем `Start.txt`; это не описывает текущие инструкции. Сейчас `Start.txt` ссылается только на `README.md`, а список активных зависимостей задаёт `requirements.txt`.

### §4. Физическая рандомизация `config_rl.py`

```python
67:    'DR': {                                     # domain randomization: диапазоны (равномерно)
68:        'MASS': (0.80, 1.25),                   # масса узла, множитель к номиналу
69:        'STIFFNESS': (0.75, 1.30),              # жёсткость технологической системы
70:        'WEAR_RATE': (0.50, 2.00),              # скорость износа инструмента
71:        'HEAT_TRANSFER': (0.70, 1.40),          # интенсивность теплоотдачи
72:        'DELAY': (1, 3), 'NOISE': (0.5, 5.0), 'CROSS': 0.05,
75:        'DEAD': (0.0, 0.05), 'SAT_LO': (0.7, 1.0), 'SAT_HI': (0.7, 1.0)
79:    'NOMINAL': { 'MASS': 1.0, 'STIFFNESS': 1.0, 'WEAR_RATE': 1.0, 'HEAT_TRANSFER': 1.0, ... }
96:    'OOD': [
97:        {'name': 'mass x0.6',        'MASS': 0.60},
98:        {'name': 'mass x1.6',        'MASS': 1.60},
99:        {'name': 'stiff x0.55',      'STIFFNESS': 0.55},
100:       {'name': 'stiff x1.6',       'STIFFNESS': 1.60},
101:       {'name': 'wear x3',          'WEAR_RATE': 3.0},
102:       {'name': 'heat x0.5',        'HEAT_TRANSFER': 0.5},
103:       {'name': 'delay=4', 'DELAY': 4}, {'name': 'noise x8', 'NOISE': 8.0},
105:       {'name': 'cross 0.12', 'CROSS': 0.12},
106:       {'name': 'dead 0.1, sat 0.5', 'DEAD': 0.10, 'SAT_LO': 0.5}
107:   ]
```

Коэффициентов `a`/`c` в блоках `DR`/`OOD` нет; в `NOMINAL` остались `'A': A_CUR, 'C_FRAC': C_RAW_FACTOR` — это номинальные значения модели, а не рандомизация.

### §5. Приёмочные тесты

```
$ .venv/bin/python -m pytest ensemble/acceptance -q
1 failed, 74 passed in 3.95s
FAILED ensemble/acceptance/test_wp7.py::test_strict_zero_on_unexcited_channels
```

Причина падения (одна строка): тест требует, чтобы при возмущении только по `x6` и без шума какие-то каналы остались **строго** в уставке, но реальный объект имеет ненулевой отклик по всем каналам — минимальное по каналам `max|N-G|` = **0.0717** (по каналам, ×1e-3: `[217.3, 192.8, 191.0, 465.0, 308.8, 499.8, 378.2, 71.7]`), поэтому список «тихих» каналов пуст: `AssertionError: в выборке нет каналов с нулевым отклонением`, `assert []`.

Сам reproducer (одноразовый скрипт в шелле, файлы не менялись) печатает `min over channels of max|N-G| = 0.07168252239612088`. `ensemble/` не изменялся — как и требовалось.

### §6. GUI (offscreen)

```
$ QT_QPA_PLATFORM=offscreen .venv/bin/python check_gui.py
Найдено вкладок: 9
  - Моделирование
  - Контрольные карты Шухарта
  - Обучение регулятора
  - Таблица 1 (эксперимент)
  - Параметры модели
  - АФХ
  - Боде
  - Михайлов
  - Подбор ПИД
Вкладка 'Моделирование': OK
... (все 8 проверяемых вкладок: OK)
Вкладка 'Подбор архитектуры' (должна отсутствовать): OK (удалена)
ComboBox номенклатуры найден! Элементы: ['Вал', 'Фланец', 'Корпус']
Импорт PIDController: OK
Импорт MPCController: OK
```

Побочный вывод Qt: `qt.multimedia.ffmpeg: Using Qt multimedia with FFmpeg version 9.0.1` и сообщение pipewire про dummy-устройство — не ошибки.

### §7. Публичный API `rl_core.py`

```
$ grep -n "^class \|^def " rl_core.py
 40: def _sign_t            ...      686: class ActorCritic(nn.Module)
371: class RLEnv             ...      769: class RLPolicy
913: class PPO               ...      784: class PIDBaseline
```

Все четыре требуемых публичных имени на месте: `PPO` (913), `RLEnv` (371), `RLPolicy` (769), `ActorCritic` (686).

### §8. `plant_equations.py`

```
$ git diff --stat plant_equations.py
 plant_equations.py | 22 ++++++++++++++++++++--
 1 file changed, 20 insertions(+), 2 deletions(-)
```

Дифф (полностью, 35 строк) затрагивает только метод `PlantODESystem.derivs`/аналогичный участок:

* было: `x = np.asarray(x, dtype=float).reshape(self.N_STATES)`, то же для `u`;
* стало: поддержка батча — `if x.ndim == 1: ... reshape(...)`, проверка `x.shape[-1] == self.N_STATES` с `ValueError`, `u = np.moveaxis(u, -1, 0)`, `x = np.moveaxis(x, -1, 0)`;
* добавлены только комментарии, поясняющие индексацию батча.

Уравнений, констант, матриц `c`/`b`, параметров `p` дифф не касается. Требование выполнено: изменения = векторизация.

### §9. Документы

```
$ ls docs/
GRAPH_MEMO.md  sections  work.md
$ wc -l docs/GRAPH_MEMO.md
140 docs/GRAPH_MEMO.md
$ ls docs/WORK_REPORT.md
Нет такого файла или каталога     EXIT=2
```

`docs/GRAPH_MEMO.md` — 140 строк, «Меморандум приёмки: графы и метрики», версия 2026-11-16, критерии по S1–S4 × 3 номенклатуры.

`docs/WORK_REPORT.md` на момент проверки отсутствовал. Во время аудита (06:49) файл появился, созданный параллельной сессией: 187 строк, начинается словами «Черновик. Числовые результаты приёмки … подставляются из финальных прогонов … до подстановки документ не является приёмочным протоколом». Аудитор файл не создавал и не изменял — это состояние чужой работы, считать его черновиком.

### §10. Smoke

```
$ .venv/bin/python -c "import fastsim, rl_control, rl_core, pid_control, mpc_control; print('imports ok')"
imports ok

$ .venv/bin/python -c "from fastsim import run_episodes_batch, BatchNullPolicy, episode_noise; \
  from scenarios import get_disturbance_profile; from config import T_START; import numpy as np; \
  p=get_disturbance_profile('S2',T_START,1.0); \
  r=run_episodes_batch([p,p],BatchNullPolicy(),np.stack([episode_noise(1),episode_noise(2)]),[T_START]*2); \
  print('finite', bool(np.isfinite(r.N).all()))"
Загружено: .../controller_rl.pt
finite True
```

Батчевый прогон 2 эпизодов считается и даёт конечные значения по всем каналам.

## Итог: найденные проблемы

Все пункты — не блокирующие для приёмки кода; ни один файл проекта не изменялся.

1. ⚠️ **`ensemble/acceptance/test_wp7.py::test_strict_zero_on_unexcited_channels` падает** (1 из 75). Причина ожидаемая: тест требует строго нулевого отклонения на «невозмущённых» каналах, а физический объект даёт ненулевой отклик везде (min `max|N-G|` = 0.0717). `ensemble/` по условию не трогаем — решение за лидом (переформулировать критерий или признать тест неприменимым).
2. ⚠️ **`optuna 5.0.0` всё ещё установлен в `.venv`**, хотя удалён из `requirements.txt` и не импортируется. На работу не влияет; на чистой машине не появится.
3. Архивные заметки этого файла не являются инструкцией запуска; актуальные команды размещены в `Start.txt` и `docs/DEFENSE_READINESS.md`.
4. ℹ️ Состояние git и список файлов в этой записи относятся к архивному запуску и не описывают текущее рабочее дерево.
5. ℹ️ `docs/WORK_REPORT.md` появился в процессе аудита (параллельная сессия), 187 строк, по собственному тексту — **черновик** с плейсхолдерами вместо чисел приёмки. Аудитор его не создавал и не изменял; до подстановки финальных прогонов он не является приёмочным протоколом. *Уточнение (после аудита): файл финализирован ведущим — 434 строки, плейсхолдеры заменены фактическими прогонами, статус `OVERALL: FAIL` с разбором причин.*

Проверки, перечисленные в этом историческом отчёте, относятся к более раннему состоянию; текущие результаты отражены в `docs/DEFENSE_READINESS.md`.
