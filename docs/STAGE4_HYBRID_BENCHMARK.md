# Stage 4: подготовка гибридного benchmark без обучения

**Статус:** этот benchmark содержит ранее просмотренные development-данные. Авторский preregistration зафиксирован до обучения; подтверждение научного руководителя ожидается. Ни один старый benchmark-результат не является confirmatory PASS.

## Что проверяет benchmark

Целевая гипотеза — residual-свёрточная сеть без перенастройки помогает фиксированному регулятору с параметрами базового вала управлять существенно изменённым цифровым объектом. На одинаковых профилях, сценариях, шумах и ограничениях сравниваются:

1. `pid_shaft_fixed` — PID с коэффициентами вала без перенастройки;
2. `pid_profile_retuned` — PID, заново настроенный под профиль на отдельном design seed;
3. `mpc_shaft_fixed` — MPC с моделью вала на изменённом объекте;
4. `mpc_profile_retuned` — MPC с моделью проверяемого изделия;
5. `pid_shaft_rls_adaptive` — небесный PID с онлайн RLS-оценкой локального ARX input gain и ограниченным масштабированием gains;
6. `cnn_frozen_standalone` — существующий checkpoint без обучения, только как отдельная описательная справка;
7. `pid_shaft_cnn_residual` — PID вала с ограниченной residual-CNN поправкой.

Если совместимый checkpoint не передан, CNN-строки явно пропускаются; их нельзя выдавать за измеренные результаты. История обучения и provenance весов не выводятся из имени файла. RLS выбран по заранее зафиксированному development-only grid; замороженные параметры приведены ниже.

## Реестр профилей и защита от утечки

Реестр находится в `tools/scalability_profiles.py`, формируется `stage4_profile_registry()` и сохраняет SHA-256 каждого фактического набора параметров.

| Набор | Состав и назначение | Разрешённое использование |
|---|---|---|
| `train` | Свежие seed-профили с независимыми коэффициентами в диапазоне `0,4–1,8`; actual training должен семплировать весь DR диапазон | Только обучение после Packages 1–2 по авторской preregistration; registry — не журнал фактических rollout |
| `validation` | 8 свежих профилей с мягкой экстраполяцией `1,8–2,2` и 64 `validation_control` candidates, каждый на отдельном PID-only screen | Только выбор checkpoint/early stopping на 9 paired seed; не независимый control outcome |
| `development` | Все ранее просмотренные stress/hard-product профили и прежние фиксированные train/validation recipes | Разработка и настройка comparator; не использовать как независимые final результаты |
| `final` | 24 новых детерминированных кластера: 8 на каждый механизм — мёртвое время, сильная связь, высокая actuator authority (`×2–3`) | Locked; финальная оценка один раз после заморозки модели/config и явного разрешения |
| `control` | 5 известных продуктов и 128 свежих nominal-neighbour профилей — кандидаты | Включать `profile × scenario` только после PID-only IAE/static screen на S1/S3; FA и абсолютные gates — отчётные |

Все ранее опубликованные recipes, включая `deadtime_only_final_2`, перенесены в `development`; они не считаются независимым final holdout. Новые профили имеют отдельные deterministic seed и fingerprints. Все stress-профили — синтетические what-if, не калиброванные по паспорту или данным реального станка. Список профилей, параметры, множители, задержка и rationale входят в отчёт.

Seed-блоки разделены: `8_100_000` — SPC calibration, `8_200_000` — EWMA lambda design, `30_000_000` — matched PID/MPC tuning, `10_500_000` — PID-only profile screen, и отдельный `evaluation` block для парного сравнения. Evaluation seed нельзя использовать для подбора PID, `lambda`, порога или CNN checkpoint. Пороговая сетка и процедура фиксируются до оценки. При недостаточном числе calibration-эпизодов команда должна завершиться ошибкой, а не молча подменять доверительный уровень.

Плановый объём — 40 paired seed на профиль/сценарий и не менее 8 независимых profile clusters на механизм; 30 seed — только ориентир для описательной оценки. Парой считается совпадающий `replicate × seed × profile fingerprint`. Per-profile paired Student-t intervals остаются описательными; confirmatory CI используют двухуровневый bootstrap: сначала profile clusters, затем seeds внутри профиля. Авторский H1 использует IAE ratio margin `1,05`, FA difference `+0,01` и хвостовую static difference `+0,005`; подтверждение руководителя ожидается. Точность CI проверяется до обучения на baseline-only данных.

На stress/final-наборе gap closure считается как отношение средних IAE по profile clusters и paired seeds. Нижняя односторонняя 95% граница должна быть выше нуля отдельно в S1–S3; pooled median семейных оценок должна быть не ниже авторского `q_min=0,30`. PID-only eligibility: retuned PID улучшает fixed PID минимум на 10% IAE и lower CI парного преимущества выше нуля; это вычисляется до просмотра CNN. Руководителю сообщается, что авторская фиксация ожидает подтверждения.

## Гибрид и ограничения исполнительного механизма

Гибрид вычисляет `u = PID_shaft + correction_CNN`, затем передаёт запрос через PID anti-windup и общий actuator wrapper. CNN поправка ограничена амплитудой `0.10`, масштабируется `alpha=0.25` и ограничивается локальной нормой якобиана в объявленных координатах; эти численные ограничения являются консервативной конфигурацией диагностического кандидата, а не доказательством устойчивости. Общие для всех методов пределы: `|u|≤1`, `|Δu|≤1`; профильная задержка привода применяется одинаково к запрошенным командам.

Регрессия требует побитового совпадения гибрида с тем же PID при `r_CNN=0`. Отдельные тесты проверяют детерминизм, амплитудный/slew limits, задержку и отсутствие пересечения профилей между split. Исполнение safety envelope не заменяет нелинейную приёмку и не является формальным доказательством замкнутой устойчивости.

## Метрики и SPC

Для каждого `profile × scenario × controller × seed` сохраняются истинная нормированная IAE, `static`, `Ts`, `OS`, `FA`, `max|u|`, максимум ошибки истинного и измеренного `K`, raw-выходы `K` из `G±DELTA`, EWMA-сигнал/восстановление и неизменённый абсолютный gate. `K` использует динамические веса МАИ.

- Raw-`K` остаётся отдельной официальной диагностикой и не заменяется сглаженным показателем.
- EWMA — **report-only shadow statistic**. `lambda` выбирается только на S1–S3 design-эпизодах при заранее фиксированном provisional limit; предел `L` калибруется на отдельном тихом S4-наборе с односторонней Wilson UCB95 не выше 5%.
- Эти откалиброванные shadow-пороги нельзя называть утверждённым SPC-критерием: правило, λ/L, обработка меняющейся дисперсии `K` и восстановление должны быть согласованы до использования как acceptance gate.
- `FA`, `static`, `Ts`, `OS` и управление неактивными каналами остаются отдельными проверками; отсутствие EWMA-сигнала не отменяет их.

Агрегаты используют эпизод как статистическую единицу и включают Wilson UCB95 для частоты raw-выходов и EWMA-сигналов. Для вопроса «возвращается ли fixed PID в статистически управляемое состояние?» смотрите S1–S3 recovery fraction/delay и S4 false-signal rate, а не только усреднённую IAE. Сравнение IAE показывает качество интегральной ошибки, но не устанавливает SPC-восстановление.

## Имеющийся диагностический прогон

В `diagnostics/stage4_hybrid_benchmark.json` записан архивный прогон с пятью общими evaluation-повторами на profile/scenario и замороженным `controller_rl.pt` (SHA-256 `dc5992a20417295576046e8b46daeb4a3261279c508b8403a2ba00628560dfc2`). Его `n=5` меньше минимального planned inference `n=30`, поэтому значения только описательные. Поскольку профили/результаты уже просмотрены, все они относятся к `development`, даже если старый отчёт называл часть из них final. Provenance standalone checkpoint не подтверждён; он не является residual initialization.

Средняя истинная IAE по S1–S3 в этом запуске:

| Ранее просмотренный development-профиль | PID вала | PID retuned | MPC вала | MPC matched | CNN отдельно | PID + CNN residual |
|---|---:|---:|---:|---:|---:|---:|
| `authority_x2p5_delay_3` | 405.14 | 243.65 | 131.24 | 78.42 | 898.73 | 433.83 |
| `coupling_x4_slow_delay_2` | 73.28 | 38.79 | 23.27 | 21.42 | 84.04 | 71.57 |
| `combined_authority_coupling_delay_3` | 270.93 | 121.31 | 104.70 | 61.62 | 550.26 | 251.10 |
| `deadtime_only_final_2` | 101.21 | 59.63 | 24.41 | 24.41 | 113.53 | 116.15 |

В этом архивном development-прогоне на трёх из четырёх профилей гибрид хуже fixed PID по средней IAE; на четвёртом немного лучше fixed PID, но уступает matched MPC и retuned PID. Эти данные не являются финальной оценкой и не могут использоваться для подбора по новым holdout-профилям.

Контрольные S1–S3 профили показывают небольшое ухудшение гибрида по средней IAE относительно fixed PID в имеющихся пяти повторах: `+6.9%` на валу, `+10.0%` на фланце, `+3.9%` на корпусе, `+2.9%` на оси и `+7.3%` на новой номенклатуре. На контрольном S4 `FA` гибрида относительно fixed PID меняется на `+0.008`, `+0.003`, `−0.006`, `+0.013`, `+0.049` соответственно; с пятью повторами это только описательная статистика, а не доказательство отсутствия деградации. Следовательно, обязательное условие «не ухудшать знакомые режимы» пока не пройдено/не обосновано.

Эти старые числа относятся к подключению standalone-весов, не обученных как residual; это проверка проводки и ограничителя, а не оценка обученного гибрида. CNN residual-обучение разрешено текущим авторским заданием только после Packages 1–2 и только по train/validation; confirmatory оценка независимых control/final наборов остаётся закрытой до отдельного подтверждения автора. RLS comparator и ранее просмотренные профили остаются development.

Raw-`K` excursions и официальные абсолютные gates также остаются отдельными результатами: в S4 у frozen CNN `FA` близко к `1` на большинстве контрольных изделий, а у гибрида SPC recovery и gate pass fraction не образуют устойчивого PASS. EWMA остаётся report-only, официальный raw-`K` gate не менялся. Полные метрики `static`, `Ts`, `OS`, `FA`, `K`, recovery, episode rows и Wilson intervals находятся в JSON/CSV; `n=5` недостаточно для окончательного статистического заключения.

В реализации benchmark используется общий `hybrid_controller.PIDCNNResidual` и небесный `RLSAdaptivePID`: RLS подгоняет поканальную модель `e[t]=a·e[t−1]+b·u[t−1]`, ограничивает масштаб `kp/ki/kd` в `[0.5; 2]`, при малой ошибке/недостаточном возбуждении не адаптируется и получает фактически приложенную команду после delay/slew wrapper. Его начальная ARX reference идентифицируется отдельным PRBS на frozen tick-40 модели вала; comparator заморожен после development-only grid. CNN residual сохраняет amplitude/Jacobian limits и PID anti-windup; ограничения не являются доказательством устойчивости.

## PID-only screening и RLS freeze до обучения (05.12.2026)

- Сохранённый compact-результат `diagnostics/stage4_pid_only_screen_summary.json` охватывает 24 final-кандидата и 133 control-кандидата (5 продуктов + 128 свежих nominal-neighbour профилей), по 40 парных seed на профиль/сценарий. Episode rows исключены из compact-файла, но прогон воспроизводим по сохранённым seed/fingerprints и `tools/screen_stage4_baselines.py`. Никакой CNN/checkpoint не загружался: `cnn_weights_loaded=false`, `cnn_outcomes_evaluated=false`.
- PID-only control screen использует только per-profile-scenario IAE fixed/retuned ratio и хвостовую static разность на S1/S3; FA и абсолютные gates сохранены в отчёте, но не отбирают control. Получено `55/133` eligible control clusters; eligible cases: S1 `26`, S3 `32` (часть профилей общая). Иерархический bootstrap fixed/retuned IAE ratio: `0.90665`, 95% CI `[0.88805,0.92464]`, half-width `0.01861` при preregistered target `≤0.03`. Это proxy точности для baseline-различия, не мощность для неизвестного CNN-эффекта.
- PID-only H2 gap screen по mismatch final: eligible profile-сценариев `S1=24`, `S2=24`, `S3=24`; в каждом механизме есть 8 из 8 eligible профилей. Это baseline eligibility, не CNN gap-closure result.
- Development-only RLS grid: выбран `forgetting_factor=0.99`, `adaptation_deadband=0.12`, `excitation_min=0.02`, gain scale `[0.5,2.0]`, covariance `100`. На development-парах геометрическое mean IAE ratio RLS/fixed PID `0.9707`, S4 FA difference `−0.0074`, S1–S3 static difference `+0.00051`. Grid потратил `540,432` RLS transitions против `533,760` transitions трёх CNN запусков; это не подтверждает превосходство или controller PASS.
- RLS grid/score, profile hashes, seeds и ограничения сохранены в `diagnostics/stage4_rls_development_tuning_final.json`. CNN training ещё не запускался, H1/H2 CNN outcome не открыт, подтверждение руководителя ожидается.

## Held-out model-mismatch baseline comparison (05.12.2026)

Исполнено `diagnostics/stage4_model_mismatch_baselines.json` (paired seed block `40_000_000`, 40 repeats/profile/scenario) и profile-cluster summary `diagnostics/stage4_model_mismatch_summary.json`. В сравнении участвовали `pid_shaft_fixed`, `pid_profile_retuned`, `mpc_shaft_fixed`, `mpc_profile_matched` и development-frozen RLS; итог охватывает 24 final и 55 PID-screened control профилей. CNN и hybrid не загружались.

| Final model-mismatch scenario | Fixed shaft PID IAE | Retuned PID IAE | Shaft MPC IAE | Matched MPC IAE | RLS PID IAE |
|---|---:|---:|---:|---:|---:|
| S1 | 77.71 | 20.37 | 23.42 | 24.61 | 61.33 |
| S2 | 132.79 | 29.83 | 28.32 | 27.92 | 114.06 |
| S3 | 78.01 | 22.83 | 12.95 | 13.52 | 66.33 |
| S4 (quiet) | 59.29 | 9.39 | 0.269 | 0.206 | 44.60 |

Это baseline-only результат: fixed shaft PID заметно теряет IAE на held-out mismatch, matched PID/MPC используют точную модель, а RLS улучшает fixed PID, но не догоняет performance references на S1–S3. На final S4 fixed PID `FA=0.866`, retuned PID `0.490`, RLS `0.791`; S4 OS нестабилен к делению на почти нулевой начальный peak, поэтому не интерпретируется. Эти цифры не являются доказательством пользы residual-CNN, acceptance PASS или готовности реального оборудования.

`tools/checkpoint_provenance.py` формирует `diagnostics/checkpoint_provenance.json`: SHA-256 и размер всех `.pt` в проекте вычисляются без `torch.load`/pickle-десериализации. Для исторических весов training config, run id и seeds записаны как неизвестные; ни один такой файл не служит residual initialization.

## Запуск без обучения

Из корня проекта в PowerShell; этот smoke использует только development, не открывает final и не обучает сеть:

```powershell
& '.\.venv-test\Scripts\python.exe' '-m' 'pytest' '-q' 'ensemble\acceptance\test_stage4_hybrid_benchmark.py'
& '.\.venv-test\Scripts\python.exe' '-m' 'tools.checkpoint_provenance'
& '.\.venv-test\Scripts\python.exe' '-m' 'tools.stage4_hybrid_benchmark' '--splits' 'development' '--scenarios' 'S4' '--replicates' '2' '--calibration-episodes' '100' '--pid-candidates' '2' '--output-json' 'diagnostics/stage4_dev_smoke.json' '--output-csv' 'diagnostics/stage4_dev_smoke.csv'
```

Smoke-команда занимает меньше ресурсов, но служит только проверкой исполнения: малая выборка не годится для научного вывода; CNN-строки пропускаются без checkpoint. Train/validation и development используются в соответствующих разрешённых целях; независимый `control` CNN outcome и `final` holdout нельзя оценивать до отдельного подтверждения автора. CLI специально не открывает final: для него требуется замороженный residual actor, проверяемый provenance и отдельное разрешение через Python API.

Авторская preregistration и предлагаемые руководителю критерии: [`PREREGISTRATION.md`](PREREGISTRATION.md); подтверждение руководителя ожидается. После Packages 1–2 допускается только предусмотренное обучение train/validation; независимые `control` outcome и `final` остаются закрыты до отдельного подтверждения автора. Подробная последовательность: [`STAGE4_TRAINING_PLAN.md`](STAGE4_TRAINING_PLAN.md).

## Пределы выводов

Результат отвечает только на вопрос о заданном цифровом двойнике и объявленных синтетических профилях. Он не подтверждает реальную масштабируемость станков. Модельная задержка здесь дискретная и применяется снаружи PID/MPC; MPC не получает знания о profile delay в своей модели, что является намеренным mismatched comparator. Сравнение должно поэтому описывать этот факт и не называть его сравнением с оптимально настроенным delay-aware MPC.
