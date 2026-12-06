# Preregistration B1 — автономная адаптивная CNN по семейству цифровых объектов

**Версия:** B1.0
**Статус:** DRAFT; зафиксировано автором до обучения, подтверждение научного руководителя ожидается. Не является согласованием, разрешением на реальные испытания или заявлением о готовности к оборудованию.
**Дата:** 2026-12-06
**Исходный код до preregistration:** `2b29b1a01d6fcc3bc66f9c2f78c341d2fb980172` (`final-negative-result`).
**Тег:** `prereg-B1` должен указывать на commit этого документа; код обучения и любые training runs появятся только после этой фиксации.
**Контрольные/final результаты:** закрыты; не генерировать, не читать и не оценивать до заморозки модели, конфигурации и кода.

## 1. Отдельная гипотеза и предмет вывода

B1 — новая гипотеза H4, не продолжение и не пересмотр A1/A2/A3/H1/H2/H3. Проверяется **одна автономная policy**, которая получает только измерительную историю и фактически приложенные команды и регулирует семейство цифровых объектов без подстановки PID/MPC в контур. На inference нет доступа к скрытым параметрам изделия, внутренним состояниям симулятора или идентификатору профиля. Уровни 0 → 1 → 2 образуют лестницу от объяснимого FOPDT-объекта к полному существующему цифровому двойнику.

Исследовательское утверждение ограничивается заранее заданным синтетическим семейством и симулятором. Результаты не являются доказательством промышленной робастности или переносимости на реальный завод.

### Гипотезы

- **H4a — единый контроллер:** после curriculum-обучения одна и та же policy без переключения весов по изделию регулирует все три уровня заданного семейства.
- **H4b — полезность при необходимости перенастройки:** для профилей, отобранных только по PID-baselines как требующие перенастройки (`IAE_PID_shaft / IAE_PID_retuned ≥ 1.5`), единая policy статистически улучшает IAE относительно PID с вала.
- **H4c — ограничение качества:** единая policy не хуже profile-matched PID и profile-matched MPC в заранее установленном сравнительном запасе; эти два регулятора являются model-informed performance references, а не обязательными целями превосходства.
- **H4d — восстановление управления:** после возмущений EWMA-сигнал по `K` возвращается в контрольные пределы и остаётся внутри них; ложные S4 сигналы отдельно ограничиваются на независимой оценке.

Все гипотезы и margins — предложения автора до обучения. Руководительское подтверждение ожидается. Отрицательный или неопределённый исход допустим и публикуется без подмены порогов.

## 2. Уровни и распределение семейства

Каждый профиль — независимый параметрический объект; повторные noise seeds внутри профиля являются парными повторениями, а не новыми независимыми изделиями.

### Уровень 0: независимые FOPDT-каналы

Восемь нормированных каналов моделируются независимо; объектная динамика на канал — дискретизация звена первого порядка с транспортным запаздыванием. Интегрирование команды относится к действию policy (`u[t] = clip(u[t−1] + du[t])`), а не подменяет FOPDT-динамику объекта.

- Номинальные параметры: `K0=1`, `tau0=8` тактов; `K_i/K0` и `tau_i/tau0` — независимые лог-равномерные величины на целевом диапазоне `[0.4, 1.8]`.
- Транспортная задержка `theta_i` — целое значение `0..3` такта; actuator lag — `[0, 1.5]` такта.
- Обязательные возмущения: zero-input/quiet, ступень, тренд и однотактовый импульс; амплитуды нормируются в долях фиксированного допуска и фиксируются в registry до генерации обучающих выборок.

### Уровень 1: FOPDT с межканальными связями

Те же FOPDT-каналы и распределения уровня 0 плюс матрица взаимодействия выходов. Вне диагонали разрешены и положительные, и отрицательные коэффициенты; `max_i sum_{j≠i}|M_ij| ≤ 0.10` в обучающем диапазоне. Validation включает верхнюю границу `0.10`; финальная целевая семья — заранее заданный диапазон до `0.20`. Матрицы генерируются с фиксированным алгоритмом, а их fingerprint входит в registry.

### Уровень 2: существующий пакетный физически мотивированный двойник

Используется текущая `plant_equations.py`/`plant_batch.py` модель всех четырёх процессов. Параметры базируются на `plant_equations.PRODUCTS` и существующих пределах `DR_RANGE`/`AUTH`; механизмы реализации mismatch, не представленные этой физической моделью, добавляются только как обёртка объекта и не меняют исходные ОДУ.

- Общая randomized disturbance family включает actuator dead time `0..3` такта, приводной lag `0..1.5` такта, sensor bias `±0.02` допуска, AR(1) noise с `rho ∈ [0.55, 0.80]` и quantization step `0.02` допуска.
- Обучение получает узкий curriculum-envelope; целевой диапазон и точная формула расширения ADR указаны ниже. Параметры уровня 2 не объявляются калиброванными по реальному станку.

### Splits и seed-блоки

- `train`: отдельные parameter draws и seed block `61_000_000`; ADR начинается с `K/K0,tau/tau0 ∈ [0.95,1.05]`, `theta≤1`, actuator lag `≤0.5`, coupling row-sum `≤0.05`, sensor-noise multiplier `[0.5,1.0]`. Постепенно допускается расширение только до полного train-envelope `K/K0,tau/tau0 ∈ [0.4,1.8]`, `theta≤3`, actuator lag `≤1.5`, coupling row-sum `≤0.10`, sensor-noise multiplier `[0.5,1.5]`.
- `validation`: новые parameter draws/seed block `62_000_000`; содержит внутренние точки и заранее выделенную мягкую экстраполяцию тех же механизмов. Используется для ADR progression, выбора одного из трёх run seeds и единственного checkpoint; не используется для настройки после заморозки.
- `development`: ранее просмотренные профили, baseline tuning и worst-case search; seed block `63_000_000`. Они не являются независимым финальным доказательством.
- `expert-design`: PID/MPC/CMA-ES и RLS tuning — только development, отдельный block `64_000_000`; экспертные коэффициенты и objective замораживаются до обучения policy.
- `SPC calibration/design/evaluation`: independent S4 calibration block `65_000_000` with 1,000 episodes per level; S1–S3 design block `65_100_000` with 96 episodes per scenario and level; S4 evaluation block `65_200_000` with 1,000 episodes per level. EWMA `lambda` выбирается только design S1–S3; `L` калибруется только на S4 calibration. Final/evaluation seeds никогда не выбирают параметры EWMA.
- `final`: параметрические профили создаются только после checkpoint freeze, генератор использует master seed `66_000_000`, evaluation noise seeds — `67_000_000`. Никакие final fingerprints или CNN outcomes не используются для ADR, tuning, worst-case search, архитектуры, остановки или выбора checkpoint.
- Все генераторы используют отдельные streams для параметров, процессного возмущения и сенсорного шума. Сохраняются seed, profile fingerprint, код/config hashes и версии библиотек.

## 3. Операционное определение задачи перенастройки

Профиль считается требующим перенастройки только по PID-only baseline screening, выполненному до CNN training на отдельном design seed block:

`mean(IAE_PID_shaft) / mean(IAE_PID_retuned) ≥ 1.5`.

Средние вычисляются на парных profile/scenario/noise случаях S1–S3; для включения в challenge population нижняя односторонняя 95% paired confidence bound отношения должна также быть не ниже `1.5`. Скрининг не использует действия, score или результат CNN. Если screening не находит достаточного числа профилей, family sampler расширяется только в пределах заранее объявленного распределения; порог `1.5` не меняется.

## 4. Сравниваемые регуляторы

Все контроллеры используют одинаковые measurement/noise/disturbance seeds, `|u|≤1`, общий предел `|du|` и одинаковое окно наблюдения. Любое различие в доступе к модели явно маркируется.

1. PID с коэффициентами базового вала — fixed, не перенастраивается на профиль.
2. Единый PID, коэффициенты которого один раз выбираются CMA-ES на ансамбле development-объектов и затем неизменны для всего семейства.
3. Единый робастный MPC с одной замороженной uncertainty/model set и параметрами, выбранными только на development-ансамбле.
4. RLS-PID — online безнейросетевой адаптивный baseline; алгоритм, забывание, excitation/deadband и пределы изменения gains замораживаются на development.
5. Profile-retuned PID и matched MPC с точной моделью профиля — model-informed верхние performance references; настройка только на baseline design data и без доступа к CNN evaluation outcome.
6. Одна автономная H4 CNN policy — единственный изучаемый контроллер; отдельная policy на изделие запрещена.

Для unified PID/MPC одинаковы objective, horizon/limits и development evaluation budget между seed. Для matched PID/MPC tuning бюджет и seed фиксируются в baseline registry до обучения. CMA-ES selection минимизирует заранее заданный риск-нейтральный ensemble score по development profiles; worst-case search не меняет эти коэффициенты.

## 5. H4 policy и наблюдаемые данные

Deployment policy получает только последние 32 отсчёта измеренного `N[8]` и приложенного `u[8]`. Привилегированные параметры используются только как training labels/condition в фазе A. Скрытые состояния `plant_equations`, истинный `K` и ID объекта не подаются в actor/adaptation module при применении.

Единая модель состоит из:

- общего многоканального temporal 1D-CNN encoder по склеенной истории `(N,u)`, который объединяет информацию каналов, а не обрабатывает их независимо;
- environment-factor encoder `mu(p)` для привилегированных параметров и латентного `z`;
- adaptation module `phi(history(N,u)) → z_hat`, обучаемого на on-policy history;
- policy head `pi(N_t,u_{t−1},z_hat) → du_t`, с действием `u_t = clip(u_{t−1}+du_t,−1,1)` и текущими пределами `du`.

Auxiliary identification loss предсказывает нормированные `log(K_i)`, `log(tau_i)`, `theta_i`, coupling, actuator lag и sensor parameters. Это диагностическая/обучающая цель; deployment не получает ground truth параметров. Последняя action-head инициализируется нулём только для начальной безопасной команды; policy не является PID residual и не добавляется поверх PID/MPC.

## 6. Обучение и ADR — заранее заданные бюджеты

Единственная заявленная архитектура — общий CNN/RMA-style controller из раздела 5; architecture search не проводится. Максимум **три независимых end-to-end run** с seeds `68_000_001`, `68_000_002`, `68_000_003`; прерванный технически run считается использованным, автоматические дополнительные попытки запрещены. На каждом уровне один и тот же budget: фаза A — 50 BC epochs и 100 PPO updates; фаза B — 10 DAgger aggregation rounds по on-policy trajectories, по 64 параллельных эпизода на round; фаза C — 50 PPO updates при frozen `phi`. PPO: 64 среды, горизонт 139 решений, фиксированные minibatch/optimizer settings в конфиге B1. Бюджет rollout — максимум `1,423,360` transitions на run/уровень, не считая BC batches; сохранять actual transitions и время.

Обучение идёт curriculum последовательно: level 0 → level 1 → level 2. Между уровнями сохраняются отдельные checkpoints и validation summaries; результаты предшествующего уровня не заменяются последующим.

ADR расширяет только train-диапазон на заранее фиксированный шаг 10% полного диапазона после трёх последовательных validation checks, где одновременно: не менее 95% trajectory episodes конечны и без divergence, а median IAE policy / profile-retuned reference `≤1.10`. При непрохождении условие удерживает текущий envelope; уменьшать его после просмотра результатов или менять validation episodes нельзя. Расширение заканчивается только при достижении полного train-envelope. Final никогда не участвует в ADR.

Фаза A: privileged `z` + имитация замороженного expert family и PPO. Expert для конкретного development profile выбирается только по заранее определённому PID-only/MPC-only design objective; выбранные action labels фиксируются до обучения. Фаза B: собрать histories на траекториях самой policy, обучить `phi` предсказывать соответствующий privileged latent/parameters и выполнять DAgger aggregation на новых посещённых состояниях. Фаза C: заморозить `phi` и fine-tune policy через PPO с `z_hat`. Сохранять loss, validation, latent/regression errors, action saturation и полную provenance после каждой фазы/update.

## 7. Статистические критерии и исходы

Все margins ниже — авторские предложения B1 DRAFT. Они не меняют официальные текущие пороги проекта и не заменяют итоговую таблицу `static/Ts/OS/FA`.

### Неинфериорность к model-informed references

- На profile-retuned PID и matched MPC отдельно: верхняя односторонняя 95% paired CI для `IAE_H4 / IAE_reference ≤ 1.05`.
- Для `FA` верхняя односторонняя 95% CI разности `FA_H4 − FA_reference ≤ +0.01`; для хвостовой абсолютной ошибки верхняя граница `static_H4 − static_reference ≤ +0.005` в шкале `N`.
- Парные intervals учитывают профиль как кластер: bootstrap сначала по независимым profile clusters, затем по paired seeds. Результат по каждому reference/scenario получает один из исходов: проходит margin / нарушает margin / неопределён.

### Превосходство над PID с вала в challenge population

- Только на PID-only eligible profiles (`retuned ratio ≥1.5`): для каждого уровня и семейства S1–S3 верхняя односторонняя 95% clustered paired CI отношения `IAE_H4 / IAE_PID_shaft` должна быть `<1.0`.
- Показывать относительное снижение IAE, `static`, `Ts`, `OS`, `FA`, насыщение и управление для всех baselines; не требовать превосходства над matched/retuned oracles.
- Критерии применяются отдельно к каждому уровню. Смешанный pooled PASS не скрывает fail отдельного уровня.

### SPC и восстановление `K`

- Сохранять raw measured `K`, noiseless true `K`, временные веса МАИ, стандартизованный остаток, EWMA statistic, сигнал, onset и время устойчивого восстановления.
- Применять report-only двухсторонний variance-standardized EWMA с `lambda ∈ {0.05,0.10,0.20,0.30}`. `mu_K(t)` и `sigma_K(t)` оцениваются только на отдельном S4 calibration set; `sigma_floor=1e−6`. Lambda выбирается только design S1–S3 по минимальной средней задержке при provisional `L=3.0`; окончательный `L` калибруется только на S4 calibration по Wilson UCB95 target `≤3%`. На независимой evaluation цели false-signal rate Wilson UCB95 `≤5%`.
- Определение восстановления: после первого post-onset EWMA-сигнала statistic возвращается внутрь `±L` на 9 последовательных тактов и остаётся внутри до конца эпизода; дополнительно публиковать recovery fraction/time и парные разности относительно обеих model-informed references. S4 ложные сигналы оцениваются отдельно.
- Существующий raw-`K` gate, `G±DELTA`, официальный `static/Ts/OS/FA` и статус EWMA report-only не изменяются этой гипотезой. EWMA результат не выдаётся за согласованный официальный acceptance gate.

### Статистическая сертификация частоты провала

- На **каждом уровне отдельно** после freeze оценить не менее `N=300` независимых PID-only eligible parameter vectors из объявленного conditional family distribution. Для каждого профиля выполнить одинаковый набор S1–S4 и 5 common paired evaluation seeds; любое divergence/non-finite output или нарушение composite H4 criteria засчитывается как один профильный failure. Отчёт также показывает число отсеянных при PID-only screening draws и screening probability.
- Для каждой final candidate parameter vector PID-only eligibility оценивается на 20 отдельный paired screening seeds, не совпадающих с training, expert-design или CNN evaluation seeds; генерация продолжается до `N=300` eligible vectors, максимум 3,000 draws на уровень. Если лимит достигнут раньше, число найденных eligible objects и невозможность получить запланированный `N` сообщаются; критерии не меняются. Из пяти evaluation seeds первый заранее назначен primary для profile-level Clopper–Pearson event; четыре оставшихся используются в paired metric intervals, не увеличивая `N`.
- Один profile-level primary failure фиксируется, если на primary paired seed для любого из S1–S4 есть divergence/non-finite output; на любом S1–S4 `IAE_H4` превышает `1.05×` хотя бы один из двух references (PID-retuned или matched MPC); static difference на S1–S3 превышает `+0.005`; FA difference на S1–S4 превышает `+0.01`; на PID-only retune-eligible profile H4 не даёт меньшую IAE, чем PID с вала, хотя бы в одном S1–S3; на S4 произошёл EWMA false signal; либо после disturbance EWMA-сигнала на S1–S3 регулятор не вернулся внутрь `±L` на 9 последовательных тактов с последующим удержанием до конца эпизода. Отсутствие S1–S3 сигнала само по себе не считается fail, если measured/true `K` остаются в заданной рабочей полосе. Это composite event задаётся до результатов и считается максимум один раз на independent profile.
- Для числа failed profile clusters `k` из `N` вычислять одностороннюю точную Clopper–Pearson 95% верхнюю bound `epsilon_U = BetaQuantile(0.95; k+1, N−k)` (при `k=N` bound равен 1). Для `k=0`: `epsilon_U=1−0.05^(1/N)`; при `N=300` это приблизительно `0.00994` (около 1%). Публиковать `N`, `k`, bound и профильные failures; seeds не увеличивают `N`.
- Сертификат относится только к profile distribution, conditional PID-only screening, параметрам симулятора и уровню, который реально тестировался. Для совместного утверждения сразу по трём уровням использовать заранее заявленную Bonferroni-коррекцию `alpha=0.05/3`; иначе приводить per-level 95% bounds и не объявлять их единым 95% joint certificate.

H4 считается подтверждённой в двойнике только при выполнении всех заранее объявленных noninferiority margins, challenge-superiority условий, SPC objectives, `k=0` в profile-level certification sample и статистического отчёта на каждом заявленном уровне. При `k>0` точно вычислить Clopper–Pearson bound, но не заявлять B1 population-robustness PASS; любой fail или неопределённый interval остаётся явно таким. Никакая постфактум-коррекция thresholds не допускается.

## 8. Worst-case search, остановка и holdout

- `tools/worst_case_search.py` использует CMA-ES для максимизации заранее выбранной S1–S3 IAE на development-only ограниченном parameter domain. Лимит — 1,000 objective evaluations на уровень и frozen checkpoint; seed `69_000_001`. Поиск нужен для поиска counterexample и никогда не считается статистической сертификацией, не видит final и не изменяет training distribution/acceptance criteria.
- `tools/certify_statistical.py` должен независимо считать точную Clopper–Pearson bound, validate `0≤k≤N`, обрабатывать `k=0` и `k=N`, и проверяться на известных биномиальных примерах.
- Если ни один run не даёт validation candidate, удовлетворяющего заранее заданным промежуточным требованиям, остановиться: final не создавать/не открывать, результат — H4 не подтверждена или не оценена с указанием причины.
- Единственный candidate выбирается только по validation; до final freeze записать source commit, tag, архитектуру/config hash, checkpoint SHA-256, seed, ADR envelope и test command. Final выполняется ровно один раз после freeze; после открытия запрещены изменения модели/порогов и повторный отбор.
- Не перезаписывать, не удалять и не переименовывать `controller_rl.pt` или существующие candidate weights. H4 checkpoints хранятся отдельно, в Git не добавляются.

## 9. Программные проверки и отчётность

До полного training выполнять unit tests, минимальные component smoke и end-to-end smoke с фиксированными seeds; после smoke — CPU/CUDA parity только если CUDA реально доступна. Отсутствие CUDA фиксировать как «не проверялась», не имитировать GPU result. Для каждого уровня публиковать `controller × family/profile` таблицу: shaft PID, unified CMA-ES PID, robust MPC, RLS-PID, retuned PID, matched MPC и H4; primary/secondary metrics, SPC recovery, divergence, saturation, sample sizes, intervals, hashes и ограничения.

Полный `pytest`, `check_gui.py`, `pip check` и `git diff --check` проверяют программный статус отдельно от controller PASS. На реальное оборудование переходить нельзя по результатам одной синтетической симуляции.

## 10. Научные ориентиры, не доказательство для технологического процесса

- Ashish Kumar et al., “RMA: Rapid Motor Adaptation for Legged Robots”, RSS 2021, arXiv:2107.04034, https://arxiv.org/abs/2107.04034. Используется как архитектурный ориентир для privileged base policy и history-based adaptation; результаты опубликованы для legged robots, не для данного технологического двойника.
- OpenAI et al., Ilge Akkaya et al., “Solving Rubik’s Cube with a Robot Hand”, arXiv:1910.07113, https://arxiv.org/abs/1910.07113. Источник идеи ADR и memory-augmented policies; это не подтверждение промышленной применимости или статистической приёмки данного проекта.

Оригинальные статьи следует проверить перед цитированием в итоговом тексте НИР. B1 фиксирует проверяемый эксперимент, а не обещает положительный результат.
