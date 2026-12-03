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

## Проверки и приёмка S1–S4

```powershell
python -m pytest -q
python check_rl.py --weights controller_rl.pt
python -m tools.validate_graphs --no-png --keys shaft --scen S1,S2,S3,S4 --weights controller_rl.pt
```

`check_rl.py` печатает поканальные результаты; `tools.validate_graphs` выполняет формальные сценарные и локальные частотные gates. Код завершения `1`/строка `FAIL` означает, что загруженный регулятор не прошёл критерии. Не интерпретируйте прохождение unit-тестов как прохождение приёмки RL.