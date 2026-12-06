# NIR Chapter 3 — ODE/CNN control prototype

Прототип моделирует технологические процессы пакетной ОДУ-моделью и сравнивает свёрточный RL-регулятор с PID/MPC. Это вычислительный прототип, а не откалиброванная модель реального оборудования; текущий checkpoint не проходит приёмочные gates (подробности: [`docs/DEFENSE_READINESS.md`](docs/DEFENSE_READINESS.md)).

Итоговые выводы по H1/H2/H3, отчётным статусам A1/A2/A3, ограничениям и результатам RLS-PID находятся в [`docs/FINAL_REPORT.md`](docs/FINAL_REPORT.md); одностраничная записка руководителю — [`docs/SUPERVISOR_BRIEF.md`](docs/SUPERVISOR_BRIEF.md). Полная сверка требований: [`docs/REQUIREMENTS_TRACEABILITY.md`](docs/REQUIREMENTS_TRACEABILITY.md).

## Установка

Из корня проекта в PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`hw.py` автоматически выбирает CUDA/XPU или CPU. По умолчанию используется `auto`; можно явно задать `$env:NIR_DEVICE = 'cpu'` или `$env:NIR_DEVICE = 'cuda'`. Для CUDA установите подходящую сборку PyTorch для своей системы до установки зависимостей.

Для точного воспроизведения текущего Windows/CPU тестового окружения (Python 3.13.5, PyTorch 2.15.0+cpu) используйте `python -m pip install -r requirements-lock-cpu.txt`. Этот lock CPU-only и не является CUDA-совместимым; CUDA wheel нужно выбирать отдельно, CUDA runtime в проекте не проверялся.

## Запуск GUI

```powershell
python run_gui.py
```

`controller_rl.pt` хранится через Git LFS и загружается при клонировании с установленным Git LFS. Если checkpoint недоступен, приложение можно запустить для моделирования и сравнения доступных регуляторов без RL.

Вкладка «Моделирование» позволяет выбрать изделие, сценарий, а также включить смену на другое изделие внутри эпизода и задать такт перехода. Физические состояния сохраняются; номинальное задание для нового изделия пересчитывается от состояния перехода, PID/MPC переключаются на профиль нового изделия, а CNN/RL продолжает тот же checkpoint и историю наблюдений.

## Как читать графики

- `K(t)` — динамический суперкритерий МАИ; зелёная полоса `[0,47; 0,53]` — неизменный допуск. Приёмка `tools/validate_k.py` разделяет истинный `K` процесса и измеренный `K`; noisy S4 считает эпизод нарушением при хотя бы одном raw-выходе за полосу и требует верхнюю одностороннюю 95%-ю Wilson-границу не выше 5%. Текущие raw измерения этот gate не проходят из-за гауссового шума датчика; см. фактические доли и CI в `docs/DEFENSE_READINESS.md`.
- `uᵢ(t)` и `Nᵢ(t)` показывают только CNN/RL. `K(t)` и физический `x(t)` сравнивают четыре режима: PID с вала без перенастройки, PID для выбранного изделия, MPC для выбранного изделия и CNN/RL; разомкнутый ОУ показывается отдельно как справочный результат.
- На физическом графике сравнивайте измеренный `x(t)` с заданием `x*(t)` и коридором `x*(t) ± h(t)`. Выход за коридор — нарушение допуска; смотрите, возвращается ли показатель в полосу без большого перерегулирования и постоянного остатка.
- Вертикальная фиолетовая линия отмечает смену изделия; надпись показывает старое и новое изделие. Это модель непрерывной переналадки, а не холодный рестарт или эксперимент на реальном оборудовании.
- В таблице проверяйте `Ts`, `IAE`, долю активности/выходов и отдельно проценты снижения IAE CNN/RL относительно matched PID и MPC. Диагностическое закрытие разрыва `fixed PID → retuned PID` для одного прогона не является acceptance. Для формальной оценки используйте `tools.validate_graphs`, а не только визуальное впечатление.
- Веса МАИ в таблице параметров приведены для `t=0`, начала закалки, конца нагрева/чистового точения и чистового фрезерования; рядом показаны `CR` исходных матриц Саати. Вкладка `Обобщённый Найквист det(I+L)` строит MIMO-обход; отдельная вкладка `Михайлов` строит характеристический годограф полной локальной замкнутой дискретной модели после билинейного преобразования. Все частотные статусы относятся к локальной frozen-time линеаризации и не гарантируют глобальную устойчивость нелинейного объекта.

Чтобы продемонстрировать перенос одного и того же RL-регулятора при смене изделия, загрузите checkpoint, включите «Смена изделия в этом прогоне», выберите другое изделие и установите такт перехода. Текущий production checkpoint не проходит formal acceptance; это будет видно по метрикам и остаётся ограничением результата.

Сценарий `S5` моделирует рост теплопотерь печи и помечен в GUI как **report-only**. Он не входит в официальный S1–S4 gate. Подробный визуальный чек-лист находится во вкладке «Как читать графики» и в [`docs/GRAPH_READING_GUIDE.md`](docs/GRAPH_READING_GUIDE.md).

## Проверки и приёмка S1–S4

```powershell
$env:NIR_DEVICE = 'cpu' # замените на 'auto' на машине с GPU
python -m pip check
python -m pytest -q
python check_gui.py
python tools\validate_graphs.py --no-png --keys shaft --scen S1,S2,S3,S4 --weights controller_rl.pt
python tools\diagnose_stage4_h2.py --summary-existing
python tools\evaluate_stage4_a1_train.py --render-existing
```

`tools.validate_k.py` и `tools.validate_graphs.py` возвращают exit code `1` при gate FAIL; production и исторические standalone candidates имеют задокументированные FAIL. A1 и A3 дали валидные отрицательные H2 результаты; A2 закончился техническими ошибками, поэтому H2 в A2 не оценён. Candidate не продвинут в production. Не заменяйте production weights до отдельного разрешения и полной приёмки. Тесты кода не доказывают качество регулятора, калибровку цифровой модели или выполнение CUDA на GPU.
Повторная проверка `controller_rl_step4_cv_candidate.pt` от 04.12.2026 подтвердила FAIL S1–S4 и локальной устойчивости; подробные числа и raw-K шумовой reference приведены в [`docs/SCALABILITY_EXPERIMENT.md`](docs/SCALABILITY_EXPERIMENT.md). Raw-K event gate даёт 751/1000 выходов даже у безрегуляторного reference, поэтому его результат остаётся отдельной официальной диагностикой и не будет подменён EWMA.
Результаты SPC/modal/LQI: [`docs/STAGE1_2_SPC_MODAL_REPORT.md`](docs/STAGE1_2_SPC_MODAL_REPORT.md) и [`docs/STAGE3_FEASIBILITY_REPORT.md`](docs/STAGE3_FEASIBILITY_REPORT.md); LQI feasibility завершилась FAIL, EWMA остаётся report-only. Stage 4 preregistration автора закреплена tag `prereg-final`; подтверждение научного руководителя ожидается.
Команду `validate_graphs.py` для `controller_rl_step4_cv_candidate.pt` выполняйте, только если отдельный candidate-файл создан локально; этот файл игнорируется Git и не является production checkpoint.

Последний A1 run (`seed=9100004`, 20 PPO updates после supervised PID-difference warm start) завершился без validation-qualified candidate: stability gate пройден, H2 validation — FAIL на всех updates. Train audit median gap closure по updates `5/10/15/20` равен `−0.176/−0.226/+0.027/−0.020`. Полные результаты: [`docs/STAGE4_A1_RESULT.md`](docs/STAGE4_A1_RESULT.md), [`docs/STAGE4_TRAINING_PLAN.md`](docs/STAGE4_TRAINING_PLAN.md) и [`docs/DEFENSE_READINESS.md`](docs/DEFENSE_READINESS.md). Independent control/final CNN outcomes не открывались; production `controller_rl.pt` не изменялся.

A2 oracle sizing выбрал `4×` residual cap по output-rho gate; это ограниченный command-matching oracle, не гарантия CNN. Таблица также показывает, что его small-gain diagnostic `391.8759` выше справочного лимита `0.5`; cap не является small-gain сертификатом. Смотрите [`docs/STAGE4_ORACLE_CAP_SWEEP.md`](docs/STAGE4_ORACLE_CAP_SWEEP.md) и [`docs/STAGE4_A2_RESULT.md`](docs/STAGE4_A2_RESULT.md).

A3 авторский протокол закреплён до запуска тегом `prereg-A3` (согласие руководителя ожидается). Двух-update smoke и один supervised run на 20 эпох завершены; validation H2 **не пройден** (median gap closure `−0.9348`, 95% CI `[−1.2669, −0.6532]`). Stability/small-gain прошли локальный gate, но validation candidate не выбран; PPO не запускался, production weights не менялись, control/final не вскрывались. A2 остаётся «H2 не оценён», что не следует смешивать с валидным отрицательным результатом A1/A3. Подробности и JSON records: [`docs/STAGE4_A3_RESULT.md`](docs/STAGE4_A3_RESULT.md); A3 попытку не повторять.

A3 pipeline audit подтвердил evaluator parity и повторил scale-1 H2 без технического расхождения; offline regression слаба, а знаковый subset на двух seed/profile диагностический и не доказывает ошибку знака. Повторить только этот subset можно командой `python -m tools.audit_stage4_a3 --device cpu --sign-sweep --sign-replicates 2`; подробности: [`docs/STAGE4_A3_AUDIT.md`](docs/STAGE4_A3_AUDIT.md).

H3 gain-scheduler оформлен как авторский DRAFT `prereg-A4`; amendment `prereg-A4-amendment` опубликована до feasibility-диагностики, согласие руководителя ожидается. На development проверены 12 профилей × S1–S4 × 6 paired seeds: exact targets провалили ΔFA в 5/48 ячеек; rate-limited schedule — IAE в 1/48 и ΔFA в 10/48; divergence не было. Все 50 axis-corners также провалили FA, поэтому H3 training — **NO-GO для проверенных targets/профилей/ограничений**, а не доказательство невозможности любого planner. Проверка не обучала сеть, не загружала checkpoint и не открывала control/final. Подробности: [`docs/STAGE4_A4_DECISION.md`](docs/STAGE4_A4_DECISION.md), [`docs/STAGE4_A4_REAL_GAIN_TARGET_SAFETY.md`](docs/STAGE4_A4_REAL_GAIN_TARGET_SAFETY.md), `diagnostics/stage4_a4_real_gain_target_safety.json`.

Новая H4-гипотеза автономной CNN оформлена отдельно в [`docs/PREREGISTRATION_B1.md`](docs/PREREGISTRATION_B1.md), статус — авторский DRAFT. Подготовлены FOPDT/полный-ODE baselines, cross-channel CNN, rollout collector и трёхфазная оркестрация с ADR, агрегированным DAgger, атомарными checkpoint/validation summaries и resume. До H4 обучения ещё нужны замороженный экспертный registry, полный validation evaluator и научные sanities (одно изделие, семейство, DAgger-vs-privileged); эти компоненты пока не запущены. Поэтому H4 **не обучалась** на preregistered бюджете, статистический `N=300` сертификат не выполнялся, final/control не генерировались и не открывались. Ограничения реализации и проверок: [`docs/H4_IMPLEMENTATION_STATUS.md`](docs/H4_IMPLEMENTATION_STATUS.md).

Повторить безопасную H3 development-диагностику (работает только по зафиксированному development registry и отказывается при наличии holdout marker):

```powershell
python -m tools.audit_h3_real_gain_targets
```

Оффлайн replay записанных normalized `N[8]` измерений: `python tools\replay_log.py --input .\logs\recorded.csv --output .\logs\replay.csv`. Входной CSV должен существовать, а output path — быть новым; этот скрипт не подключается к оборудованию. См. [`docs/REAL_EQUIPMENT_ROADMAP.md`](docs/REAL_EQUIPMENT_ROADMAP.md); готовность к реальному оборудованию не заявляется.

Сверка технических требований записки с кодом, статусом и проверяемыми доказательствами: [`docs/REQUIREMENTS_TRACEABILITY.md`](docs/REQUIREMENTS_TRACEABILITY.md).