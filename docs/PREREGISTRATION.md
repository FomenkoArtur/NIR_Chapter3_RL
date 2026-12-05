# Stage 4 preregistration — AUTHOR-FROZEN BEFORE TRAINING

> A1 amendment and outcome are documented separately in [`PREREGISTRATION_A1.md`](PREREGISTRATION_A1.md) and [`STAGE4_A1_RESULT.md`](STAGE4_A1_RESULT.md). They are author-authored, supervisor approval is pending, and A1 validation selection did not open the independent control/final sets or alter the H1-then-H2 confirmatory rule below.

**Статус:** зафиксировано автором до обучения; подтверждение научного руководителя ожидается. Это авторский preregistration, не заявление об одобрении руководителем или кафедрой. **Дата фиксации:** 2026-12-05. Содержательные изменения после начала обучения запрещены, кроме исправления ошибки реализации с полным журналом; изменение гипотезы/критерия требует новой версии до доступа к затрагиваемому результату.

- Научный руководитель: подтверждение ожидается.
- Дата и формулировка согласования: ожидаются; добавить отдельным коммитом после встречи.
- Ссылка на авторскую фиксацию: tag `prereg-final` указывает на protocol commit.
- `q_min = 0.30` (авторское значение до обучения; не согласовано руководителем).

## Вопрос и гипотезы

Исследуется residual-CNN как ограниченная поправка к PID, настроенному на базовый вал, при существенной смене цифрового объекта. Перенастроенный PID и MPC, которым известна модель профиля, являются performance references, а не обязательными целями для превосходства.

- **H1 — контроль, не навреди:** на независимом control set, профиль-сценарии которого заранее отобраны только по PID-эталонам, upper one-sided 95% кластерные парные границы для IAE ratio `hybrid / fixed PID` ≤ `1.05` и хвостовой static difference `static_hybrid − static_fixed` ≤ `+0.005` в шкале `N` проверяются на выбранных S1/S3 control cases; FA difference `FA_hybrid − FA_fixed` ≤ `+0.01` проверяется на всех сценариях выбранных профилей. H1 проходит только при noninferiority по каждому применимому показателю; выходы абсолютных gates остаются справочными.
- **H2 — стрессовый перенос:** на каждом из семейств S1, S2 и S3 нижняя односторонняя 95% граница gap closure выше нуля; pooled median трёх семейных оценок gap closure не ниже `q_min = 0.30`.
- Возврат в статистически управляемое состояние оценивается отдельно по SPC-метрикам: время восстановления EWMA-сигнала и доля эпизодов, восстановившихся в контроль. IAE не подменяет эту цель.
- Проверка строго последовательная: сначала H1 на `control`, затем H2 на `final`; не запускать H2 как подтверждающее испытание, если H1 не достигло согласованного результата.
- Исход по каждому H1-margin: **неинфериорен**, если верхняя граница ДИ не превышает margin; **инфериорен**, если нижняя граница выше margin; иначе **неопределённо**. H1 выполнено только при неинфериорности по всем трём метрикам.

## Разбиение профилей

Профили фиксируются по механизму, fingerprint и отдельному seed-блоку. Все параметры ниже относятся к синтетическому цифровому двойнику, а не к калиброванным характеристикам завода.

- **Train:** доменная рандомизация коэффициентов объекта в диапазоне множителей `0.4–1.8`; сценарии S1–S4 и T1–T12, используемые для итоговой проверки, не должны утекать в train-фингерпринты финальных экземпляров.
- **Validation:** 8 профилей с мягкой экстраполяцией `1.8–2.2` и 64 независимых `validation_control` nominal-neighbour кандидата с отдельными seed. Validation-control subset выбирается только по PID-only IAE/static screen и используется для архитектуры/checkpoint selection; это не финальный control outcome. Validation checkpoint selection использует 9 парных seed на `profile × scenario` (seed block `50_000_000`) и point estimates как selection metrics; статистические H1/H2 выводы по ним не заявляются.
- **Development:** все уже просмотренные жёсткие профили и ранее опубликованные benchmark-сценарии. В частности, существующие `hard_product_profiles`, прежние `deadtime`-профили и результаты старых стресс-бенчмарков не являются независимым финальным тестом.
- **Final holdout:** новые экземпляры и новые seed, удержанные по механизмам actuator dead time `1–3` такта, сильной перекрёстной связи и приводных множителей `2–3`. Все final-профили дополнительно включают actuator lag `0.5–1.5` такта, sensor bias `±0.02` допуска, AR(1) noise `rho=0.55–0.80` и quantization step `0.02` допуска; эти mismatch не входят в train/validation. Предусмотреть не менее 8 PID-gap-eligible профилей на каждый механизм; profiles/fingerprints фиксируются до обучения. Matched retuned PID/MPC разрешено настроить на точной модели профиля как baseline-only performance oracle на отдельном preregistered design-seed block; эти коэффициенты и design seeds замораживаются до обучения. Fixed PID, RLS, `alpha`, reward и checkpoint не настраиваются по final-профилям или evaluation seed. CNN/hybrid final outcomes открываются один раз после заморозки модели и конфигурации.
- **Control:** штатные изделия и дополнительные профили, где fixed PID с вала заранее признан близким к profile-retuned PID по качеству. Eligible `profile × scenario` case требует, чтобы на независимом PID-only screening upper one-sided 95% paired CI для `IAE_fixed / IAE_retuned` не превышал `1.05`, а для `static_fixed − static_retuned` — `+0.005`; S2 не является условием control screen, поскольку это стресс-семейство H2. FA не используется для отбора control-профилей: разность `FA_hybrid − FA_fixed` остаётся обязательной H1-метрикой и оценивается на выбранных профилях. Абсолютные gates `static/Ts/OS/FA` сохраняются неизменными справочными целями и не являются условием отбора control; их pass/fail публикуется отдельно. Все screening значения вычисляются только по PID данным до просмотра CNN. Требуется не менее 8 уникальных eligible profile clusters в объединении control cases S1/S3; если их меньше, расширить заранее заданный PID-only candidate pool, не меняя margins.

Профиль — независимый кластер; несколько шумовых seed на одном профиле не считаются несколькими независимыми профилями. План: не менее 8 PID-gap-eligible профилей на механизм в final и не менее 8 уникальных PID-only eligible profile clusters для control; 40 парных seed на профиль/сценарий. Если расчёт точности на baseline требует большего объёма, число профилей/seed увеличивается до обучения. Seed-блоки train, validation, development, baseline-oracle design, PID-only screening, SPC calibration, SPC design и final CNN evaluation независимы.

Замороженные профили: train `8_000_000`, validation extrapolation `8_050_000`, validation control `8_060_000`, control candidate generator `8_150_000`, final plant parameters `8_400_000`, final mismatch factors `8_410_000`. Validation PID-only screen и matching evaluation seed — `50_000_000`, validation matched-PID tuning seed — `35_000_000`. SPC calibration/design seeds — `8_100_000`/`8_200_000`; final/control PID-only screening seeds начинаются с `10_500_000`, matched PID/MPC tuning seeds — с `30_000_000`, RLS development seeds и PRBS reference — `9_700_000` и `8_250_000`. Baseline comparison и будущий paired CNN control/final outcome намеренно разделяют seed block `40_000_000` для честного paired сравнения; этот блок независим от training/validation/tuning/screening, но CNN-результаты остаются закрыты до freeze/authorization.

## Сравниваемые регуляторы

1. Фиксированный PID с коэффициентами вала — основной нижний baseline.
2. Перенастроенный PID и matched MPC — performance references. Gain tuning разрешён на development, а также на каждой synthetic final plant только как baseline-only oracle с отдельным frozen design seed; это не открывает CNN outcomes и не использует evaluation seeds. На final ни один baseline tuning job не может видеть CNN score.
3. Адаптивный небесный comparator: PID с онлайн RLS-оценкой локальных ARX-коэффициентов `e[t] = a·e[t−1] + b·u[t−1]` и ограниченным масштабированием `kp/ki/kd`. Reference-модель — frozen tick-40 модель вала с детерминированным PRBS; RLS использует фактически приложенную после delay/slew команду. Параметры выбираются только по зафиксированному development grid ниже, comparator не использует нейросеть и окончательно замораживается до training/final.
4. CNN residual hybrid: новая политика с нулевой выходной головой, никогда не инициализируемая legacy standalone `.pt`; действие `u = sat/slew(u_PID_shaft + alpha * r_CNN)`. Действуют одинаковые actuator amplitude/slew limits, PID anti-windup и фиксированные residual safety bounds.

Одинаковые profile, сценарий, возмущение, измерительный шум и seed используются для каждого контроллера в паре. Legacy checkpoint provenance неизвестен; такие веса не являются инициализацией residual-CNN.

### RLS-PID: development-only freeze

- Grid: `forgetting_factor ∈ {0.98, 0.99, 0.995}`, `adaptation_deadband ∈ {0.08, 0.12, 0.16}`, `excitation_min ∈ {0.01, 0.02, 0.05}`; всего 27 конфигураций. `scale_bounds=[0.5,2.0]`, `initial_covariance=100`, PRBS reference seed `8_250_000` фиксированы.
- Только четыре ранее просмотренных development-профиля: `authority_x2p5_delay_3`, `coupling_x4_slow_delay_2`, `combined_authority_coupling_delay_3`, `deadtime_only_final_2`; на каждом S1–S4 используются 9 парных seed из блока `9_700_000` с одним fixed PID и одинаковым измерительным шумом.
- Выбор: минимизировать `mean(log(IAE_RLS / IAE_fixed_PID))` на S1–S3 плюс `mean(FA_RLS − FA_fixed_PID)` на S4; tie-break — меньшее FA-различие, затем порядок grid. Это development-only способ заморозить comparator, не acceptance criterion.
- Бюджет: `27 × 4 профиля × 4 сценария × 9 seed × 139 решений = 540,432` RLS environment transitions; fixed PID парные прогоны — только comparator data. Это сопоставимо с тремя CNN-run budget `533,760` transitions. Никакие final/control profile или CNN result не участвуют.

## Критерии и статистика — авторская фиксация, подтверждение руководителя ожидается

### Контрольная неинфериорность

- По IAE на S1–S3: отношение гибрид/PID с вала; неинфериорность — если верхняя граница одностороннего парного 95% ДИ отношения не выше `1.05`; инфериорность — если нижняя граница выше `1.05`; иначе результат неопределённый.
- По FA на S1–S4 и хвостовой статической ошибке на S1–S3: верхняя граница одностороннего парного 95% ДИ разности `hybrid − PID_shaft` не выше соответственно `+0.01` и `+0.005` в шкале `N`; исход определяется тем же трёхзначным правилом для каждого scenario.
- Для IAE интервалы считать на логарифмах парных отношений и затем экспоненцировать границы. Использовать двухуровневый парный bootstrap: сначала ресэмплировать профили-кластеры, затем seed внутри выбранного профиля. Для контроля точности целевая полуширина 95% CI отношения IAE — не более `0.03` при плановом `n=40` на профиль; если точность не достигнута, увеличить независимые профили/пары или признать вывод неопределённым, а не менять margin после результатов.
- Абсолютный ориентир `FA ≤ 0.02` публиковать отдельно; он не заменяет сравнительный критерий.

### Gap closure на стрессовых семействах

Baseline eligibility для H2 определяется только PID-эталонами development до обучения: профиль-сценарий включается, если `IAE_fixed_PID − IAE_retuned_PID ≥ 0.10 × IAE_fixed_PID` и нижняя 95% кластерная парная граница разности IAE выше нуля. Этот screening не использует CNN. Для каждого eligible профиля-сценария и сценария S1–S3:

`gap = (IAE_fixed_PID_shaft − IAE_hybrid) / (IAE_fixed_PID_shaft − IAE_retuned_PID)`.

Gap в каждом семействе агрегировать как отношение средних IAE, а не как среднее нестабильных отношений по эпизодам; доверительные интервалы — парный двухуровневый bootstrap: сначала profile clusters, затем seeds внутри кластера. Нижняя односторонняя 95% граница должна быть `> 0` отдельно в S1, S2 и S3; общая медиана трёх семейных point estimates должна быть `≥ 0.30`.

### Устойчивость локальной модели

На замороженных тактах `40, 70, 85, 100` и на одинаковом профиле сравнивать гибрид с PID с вала: `rho_hybrid ≤ rho_PID + 0.005`. Значение `rho < 0.999` сохраняется только как справочный абсолютный показатель, не является новым условием PASS. Для residual поправки вычислять frozen-time small-gain product `||M_PID||_∞ · ||ΔC_CNN||_∞`; допустимый предел — `≤ 0.5`, то есть двукратный запас относительно достаточного small-gain предела `1.0`. Если базовый контур не удовлетворяет предпосылкам этого критерия, результат отмечается как «не сертифицирован», не переопределяя его радиус.

### SPC для `K`

Предлагаемый протокол EWMA калибрует частоту сигналов около 3% на отдельном calibration block с временными `mu_K(t), sigma_K(t)`, lambda выбирает только на design seeds, а восстановление оценивает на независимых evaluation seeds. EWMA остаётся report-only до согласия научного руководителя. Raw `K`, истинный `K`, исходный официальный raw-`K` gate и шумовые выходы публикуются отдельно; полоса и текущие официальные пороги не меняются этой preregistration.

## Заморозка, отчётность и стоп-условия

**Архитектуры:** сравнить заранее заданные три варианта с одинаковым residual API и нулевой выходной головой: (1) текущая per-channel CNN, (2) parameter-shared MLP по окну `8×32`, (3) лёгкая CNN с residual block. Выбирать только по validation.

**Бюджет:** не более 3 независимых запусков на вариант, с заранее закреплёнными seed `9_100_001`, `9_100_002`, `9_100_003`; каждый run — ровно 20 PPO update iterations, 64 среды и 139 решений на эпизод (всего `177,920` environment transitions на запуск), с неизменными PPO epochs/minibatch settings для всех архитектур и устройств. Checkpoint оценивается только на validation после каждого 5-го update; веса, optimizer, seed и конфигурация сохраняются отдельно. Финальный выбор — по validation gap closure при соблюдении point-estimate control non-inferiority; если ограничение не выполнено ни одним кандидатом, выбрать по заранее заданному лексикографическому правилу минимального превышения H1 margins, затем gap closure, и явно пометить validation failure. Validation — selection only; confirmatory CI остаётся для закрытых control/final evaluation.

До начала обучения отдельным commit фиксируются статус согласования, margins/`q_min`, profile registry и fingerprints, SPC-правило, параметры RLS, safety bounds, архитектуры, run budget, seed-блоки и версии зависимостей. Протоколный commit не включает weights/checkpoints.

Документ фиксирует авторский preregistration до обучения; это не является согласованием научного руководителя. После отдельного protocol commit, тестов и фиксации clean commit hash разрешается только train/validation обучение и PID-only baseline screen с независимыми design/evaluation seed; selection использует только validation, включая validation-control subset. H1 на независимом control и CNN/hybrid outcomes на final остаются закрыты до отдельного подтверждения автора после заморозки checkpoint/config. Финальные CNN результаты открываются один раз; после открытия никакая настройка не допускается.

Decision rule: H1 не пройден или неопределён — гибрид отвергается/остаётся неопределённым и H2 confirmatory не запускается; H1 пройден, H2 не пройден — полезный перенос в двойнике не доказан; оба пройдены — перенос только в объявленном цифровом двойнике подтверждён, готовность реального оборудования не проверена. Software tests, benchmark smoke tests и quality acceptance — разные результаты; production `controller_rl.pt` автоматически не заменяется.
