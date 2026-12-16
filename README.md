# NIR Chapter 3 — ODE/CNN control prototype

Прототип моделирует технологические процессы пакетной ОДУ-моделью и сравнивает свёрточный RL-регулятор с PID/MPC. Это вычислительный прототип, а не откалиброванная модель реального оборудования; текущий checkpoint не проходит приёмочные gates (подробности: [`docs/DEFENSE_READINESS.md`](docs/DEFENSE_READINESS.md)).

Итоговые выводы по H1/H2/H3 и B1–B4 находятся в [`docs/FINAL_REPORT.md`](docs/FINAL_REPORT.md); одностраничная записка руководителю — [`docs/SUPERVISOR_BRIEF.md`](docs/SUPERVISOR_BRIEF.md). B4 прошла baseline-only structural design и post-hoc Path-2 qualification, но обе завершились `FAIL`; CNN sanity и обучение не запускались: [`docs/H4_B4_PATH2_QUALIFICATION_RESULT.md`](docs/H4_B4_PATH2_QUALIFICATION_RESULT.md). Полная сверка требований: [`docs/REQUIREMENTS_TRACEABILITY.md`](docs/REQUIREMENTS_TRACEABILITY.md).

B5-C attempt 1 остановилась до метрик из-за fingerprint preflight. Единственная разрешённая новая attempt 2 завершилась timeout после частичной held-out метрики `robust_pid mean IAE=118.7217`; aggregate ratio/LCB и scientific gate не получены (`NOT EVALUATED / TECHNICAL FAILURE`). Оба seed block израсходованы, третьей попытки нет. Подробности: [`docs/H4_B5_QUALIFICATION_ATTEMPT_1.md`](docs/H4_B5_QUALIFICATION_ATTEMPT_1.md), [`docs/H4_B5_QUALIFICATION_ATTEMPT_2_REVISION2.md`](docs/H4_B5_QUALIFICATION_ATTEMPT_2_REVISION2.md).

C1 G0 baseline qualification прошла (`ratio=1.35025`, LCB95 `1.32814`), но G1 run-2, H5, H6, H8, H9, H10, H11 и H12 learner gates завершились defined train-only `FAIL`; H7 остановилась до controller evaluation из-за отсутствия all-channel-quiet DAgger windows (`NOT EVALUATED / TRAINING PRECONDITION UNDEFINED`). H8/H9/H10/H11/H12 closures `−3.7608/−3.4596/−4.9879/−1.0798/−1.3500`; S4 FA maxima `0.0596/0.0672/0.0591/0.0706/0.0381`. H5/H6/H7/H8/H9/H10/H11/H12 budgets исчерпаны. Validation и independent-test не открывались, принятого CNN кандидата нет. H13/H14/H16 — `NOT EVALUATED / TECHNICAL FAILURE`; H15 — defined `FAIL` (`closure=−0.3567/−0.6341`, paired LCB95 `+300.6831`, S4 FA max `0.1043`); H17 — author DRAFT, not run. Подробности: [`docs/C1_H13_TECHNICAL_FAILURE.md`](docs/C1_H13_TECHNICAL_FAILURE.md), [`docs/C1_H14_TECHNICAL_FAILURE.md`](docs/C1_H14_TECHNICAL_FAILURE.md), [`docs/C1_H15_RUN15_RESULT.md`](docs/C1_H15_RUN15_RESULT.md), [`docs/C1_H15_EVAL_RESULT_AUDIT.md`](docs/C1_H15_EVAL_RESULT_AUDIT.md), [`docs/C1_H16_TECHNICAL_FAILURE.md`](docs/C1_H16_TECHNICAL_FAILURE.md), [`docs/PREREGISTRATION_C1_AMENDMENT_71_H17_H16_TECHNICAL_REPLICATION.md`](docs/PREREGISTRATION_C1_AMENDMENT_71_H17_H16_TECHNICAL_REPLICATION.md), [`docs/C1_IMPLEMENTATION_STATUS.md`](docs/C1_IMPLEMENTATION_STATUS.md), [`docs/FINAL_REPORT.md`](docs/FINAL_REPORT.md) и [`docs/REQUIREMENTS_TRACEABILITY.md`](docs/REQUIREMENTS_TRACEABILITY.md).

## Установка

Из корня проекта в PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`hw.py` автоматически выбирает CUDA/XPU или CPU. По умолчанию используется `auto`; можно явно задать `$env:NIR_DEVICE = 'cpu'` или `$env:NIR_DEVICE = 'cuda'`. Для CUDA установите подходящую сборку PyTorch для своей системы до установки зависимостей.

`requirements-lock-cpu.txt` — CPU-only lock, зафиксированный для прежнего окружения Python 3.13.5 / PyTorch 2.15.0+cpu; он не является CUDA-совместимым. Текущий PyCharm venv в Windows — Python 3.15 с PySide6 6.12.1; CUDA на GPU в этом окружении не проверялась.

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

Новая H4-гипотеза автономной CNN оформлена в [`docs/PREREGISTRATION_B1.md`](docs/PREREGISTRATION_B1.md), авторский DRAFT. По свежим B2 seeds baseline-only qualification level 0 прошла (`fixed/expert IAE=48.148/20.413`, ratio lower 95% bound `2.141`), но single-profile overfit gate имеет определённый FAIL (`closure=−1.373`); family/DAgger не запускались, уровни 1–2 заблокированы. В отдельном B3 исследовании source-relative baseline family квалифицировано (`IAE_fixed/IAE_expert=2.4037`, lower one-sided 95% bound `1.8889`), однако оба level-0 overfit run завершились FAIL: attempt 1 `−6.4559`, единственный A4 retry `−0.6586`. Линия B3 learner закрыта после двух попыток; family/DAgger и уровни 1–2 не запускались. Авторская DRAFT A4 опубликована до retry (`prereg-B3-A4-overfit`), согласование научного руководителя ожидается. Основной H4 budget, `control/final`, `N=300` и production-веса остаются закрыты; актуальные отчёты: [`docs/H4_SANITY_RESULTS.md`](docs/H4_SANITY_RESULTS.md), [`docs/H4_B3_OVERFIT_DIAGNOSIS.md`](docs/H4_B3_OVERFIT_DIAGNOSIS.md) и [`docs/FINAL_REPORT.md`](docs/FINAL_REPORT.md).

**Диагностика Qt в текущем Windows venv:** Python `3.15`, PySide6 `6.12.1`; x64 VC++ runtime установлен, версия registry и `vcruntime140.dll` — `14.51.36247.00`. Тем не менее чистый `import PySide6.QtWidgets` и baseline `final-negative-result` воспроизводят DLL load failure, поэтому первопричина пока неизвестна и её нельзя сводить к отсутствующему VC++ runtime. `gui/__init__.py` — project-entry-point bootstrap workaround (DLL/plugin paths и fallback `__version__`); `check_gui.py` и оба subprocess-порядка Torch/Qt проходят. Для запуска GUI используйте `python run_gui.py`; обход не считать доказанным исправлением чистого импорта.

## H4 baseline qualification и sanity (только development/validation)

Активная процедурная поправка — авторский DRAFT [`docs/PREREGISTRATION_B1_SANITY_AMENDMENT_20261207B.md`](docs/PREREGISTRATION_B1_SANITY_AMENDMENT_20261207B.md); базовые критерии и диапазоны указаны в [`docs/PREREGISTRATION_B1_SANITY_AMENDMENT_20261207.md`](docs/PREREGISTRATION_B1_SANITY_AMENDMENT_20261207.md). Sanity v1 результаты сохраняются как исторические; новые b2 runs требуют свежих seeds.

```powershell
if (-not (Test-Path 'tuned\h4_expert_registry_b1_sanity_20261207.json')) {
    python -m tools.build_h4_expert_registry --output tuned\h4_expert_registry_b1_sanity_20261207.json
}
python -m pytest -q ensemble\acceptance\test_h4_fopdt.py ensemble\acceptance\test_h4_rollouts.py ensemble\acceptance\test_h4_family_qualification.py ensemble\acceptance\test_h4_experts_sanity.py
python -m tools.identify_fopdt_parameters --level 0 --seed 64550000 --output diagnostics\h4_parameter_identifiability_b1_sanity_20261207b_level_0.json
python -m tools.qualify_h4_family --level 0 --seed 64350000 --output diagnostics\h4_family_qualification_b1_sanity_20261207b_level_0.json --expected-registry-sha256 9b0a2f65ce3ab9d84047b01b7795e097767881cc5936e7c600163b2d67dece5d
if ($LASTEXITCODE -eq 0) {
    python -m tools.run_h4_sanity --level 0 --seed 64750000 --output-dir diagnostics\h4_learning_sanity_b1_20261207b --qualification diagnostics\h4_family_qualification_b1_sanity_20261207b_level_0.json --registry tuned\h4_expert_registry_b1_sanity_20261207.json --expected-registry-sha256 9b0a2f65ce3ab9d84047b01b7795e097767881cc5936e7c600163b2d67dece5d
}
if ($LASTEXITCODE -eq 0) {
    python -m tools.identify_fopdt_parameters --level 1 --seed 64650000 --output diagnostics\h4_parameter_identifiability_b1_sanity_20261207b_level_1.json
}
if ($LASTEXITCODE -eq 0) {
    python -m tools.qualify_h4_family --level 1 --seed 64450000 --level0-result diagnostics\h4_learning_sanity_b1_20261207b\level_0.json --output diagnostics\h4_family_qualification_b1_sanity_20261207b_level_1.json --expected-registry-sha256 9b0a2f65ce3ab9d84047b01b7795e097767881cc5936e7c600163b2d67dece5d
}
if ($LASTEXITCODE -eq 0) {
    python -m tools.run_h4_sanity --level 1 --seed 64850000 --output-dir diagnostics\h4_learning_sanity_b1_20261207b --qualification diagnostics\h4_family_qualification_b1_sanity_20261207b_level_1.json --level0-result diagnostics\h4_learning_sanity_b1_20261207b\level_0.json --registry tuned\h4_expert_registry_b1_sanity_20261207.json --expected-registry-sha256 9b0a2f65ce3ab9d84047b01b7795e097767881cc5936e7c600163b2d67dece5d
}
if ($LASTEXITCODE -eq 0) {
    python -m tools.run_h4_sanity --level 2 --seed 64900000 --output-dir diagnostics\h4_learning_sanity_b1_20261207b --level0-result diagnostics\h4_learning_sanity_b1_20261207b\level_0.json --level1-result diagnostics\h4_learning_sanity_b1_20261207b\level_1.json --registry tuned\h4_expert_registry_b1_sanity_20261207.json --expected-registry-sha256 9b0a2f65ce3ab9d84047b01b7795e097767881cc5936e7c600163b2d67dece5d
}
```

Каждый следующий блок выполняется только при exit code `0` предыдущего. Level 1 требует все три PASS-гейта нового level 0 и отдельный PASS qualification; level 2 требует полный PASS level 1. B2 уже выполнен: overfit gate level 0 — defined FAIL, поэтому уровни 1–2 не запускались. Не повторяйте эти команды с теми же seed/output paths; CLI запрещает перезапись диагностических файлов, а новая попытка требует отдельной B3 amendment и свежих seed. Основной H4 budget, production checkpoint, `control/final` и `N=300` этим набором команд не запускаются.

Повторить безопасную H3 development-диагностику (работает только по зафиксированному development registry и отказывается при наличии holdout marker):

```powershell
python -m tools.audit_h3_real_gain_targets
```

## B3: reduced-model study (baseline family qualified; learner not evaluated)

B3 is a separate author-DRAFT research line after negative results on the full ODE. `plant_equations.py` remains the detailed Level-2 model; the reduced model is derived from synthetic full-ODE step responses and does not establish real-equipment performance. The original seed `64,700,000` failed the lower-bound rule, the registered 2× revision at `64,800,000` passed, and the exploratory `64,900,000` block failed (`lower95=1.4136`); these blocks are kept separate. Per the current design amendment, `64,900,000` is **design-only** and must not be reused as a qualification block.

Two design-only analytic screens selected a source-relative candidate family: `K×3`, `theta×3`, and no additional `T1/T2` expansion. The joint `K+theta` change newly crosses the diagnostic local reserve in `46.4%` of sampled profiles (Wilson 95% interval `[44.2%, 48.6%]`); however, all source profiles already have at least one baseline mode outside the provisional `rho=0.99` reserve. That radius is a design diagnostic only, excludes actuator nonlinearities, and is not an acceptance criterion. Zero-boundary `theta` fits use an explicitly synthetic `0.25`-tick resolution floor before 3× expansion. Full results and per-channel ranges: [`docs/H4_B3_FAMILY_DESIGN_SCREEN.md`](docs/H4_B3_FAMILY_DESIGN_SCREEN.md).

The one-use source-relative baseline qualification **passed** on root seed `65,000,000`: ratio of mean `IAE_fixed_PI / IAE_expert` `2.4037`, one-sided profile-clustered lower 95% bound `1.8889`, expert divergence `0/60`. The tag `prereg-B3` and author-DRAFT Amendment 2 were published before the seed was consumed; supervisor confirmation is still pending. This qualifies only the synthetic baseline family, not the CNN. The qualification seed must not be rerun. See [`docs/H4_B3_FAMILY_QUALIFICATION_RESULT.md`](docs/H4_B3_FAMILY_QUALIFICATION_RESULT.md), [`docs/PREREGISTRATION_B3_AMENDMENT_2.md`](docs/PREREGISTRATION_B3_AMENDMENT_2.md), and [`diagnostics/h4_b3_reduced_family_qualification_B3_20261207_run1.json`](diagnostics/h4_b3_reduced_family_qualification_B3_20261207_run1.json).

No learner overfit/family/DAgger sanity, Level 1/2 transfer, main training, control/final, `N=300`, or production-weight update is authorized here. The next step requires a separate decision and a new authorization; the qualification result alone does not permit neural training.

Оффлайн replay записанных normalized `N[8]` измерений: `python tools\replay_log.py --input .\logs\recorded.csv --output .\logs\replay.csv`. Входной CSV должен существовать, а output path — быть новым; этот скрипт не подключается к оборудованию. См. [`docs/REAL_EQUIPMENT_ROADMAP.md`](docs/REAL_EQUIPMENT_ROADMAP.md); готовность к реальному оборудованию не заявляется.

## B4 baseline-only итог

Три amendment-6 design итерации не прошли class cross-tuning (`7/12`, `7/12`, `6/12`). В post-hoc Path-2 qualification фиксированный PID/retuned expert прошёл ratio lower-bound gate (`1.5338`), но единый CMA-ES robust PID gate провалился (`0.7763`); composite result `FAIL`. One-use qualification seeds уже израсходованы: не повторяйте `tools\tune_b4_structural_robust_pid.py` или `tools\qualify_b4_structural_fallback.py` на этих блоках. Итоговые raw profile outcomes и provenance: [`diagnostics/h4_b4_structural_path2_qualification_20261209.json`](diagnostics/h4_b4_structural_path2_qualification_20261209.json) и [`diagnostics/h4_b4_structural_robust_pid_tuning_20261209.json`](diagnostics/h4_b4_structural_robust_pid_tuning_20261209.json). Для проверки уже сохранённого summary используйте тесты `ensemble\acceptance\test_h4_b4_structural_design.py` и `ensemble\acceptance\test_h4_b4_structural_fallback.py`; новую qualification они не запускают.

Сверка технических требований записки с кодом, статусом и проверяемыми доказательствами: [`docs/REQUIREMENTS_TRACEABILITY.md`](docs/REQUIREMENTS_TRACEABILITY.md).