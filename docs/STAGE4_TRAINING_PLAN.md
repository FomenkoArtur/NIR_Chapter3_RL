# Stage 4: план обучения residual-CNN для согласования

Авторская preregistration с зафиксированными до обучения критериями находится в [`PREREGISTRATION.md`](PREREGISTRATION.md). Подтверждение научного руководителя ожидается; этот файл и preregistration не утверждают его согласия.

**Статус: авторский preregistration исполнен только на train/validation; подтверждение руководителя ожидается.** Independent control/final CNN outcomes remain locked until separate author authorization; historical standalone CNN weights were not used.

## Цель и гипотеза

Проверить, может ли одна CNN-поправка без перенастройки помочь фиксированному PID, настроенному на базовый вал, при существенном изменении цифрового объекта. Цель не требует превзойти PID/MPC, которым известна модель нового изделия. На контрольных режимах, где базовый PID справляется, гибрид не должен практически значимо ухудшать результат; на стрессовых режимах ожидается заранее согласованная доля закрытия разрыва с перенастроенным PID.

## Принцип инициализации и действия

- Создать новую `ChannelNet` с новой детерминированной инициализацией, не загружая ни один из существующих standalone `.pt`.
- Обнулить `actor.fc2.weight`, `actor.fc2.bias` и параллельную выходную связь `actor.lin.weight`. В начальном состоянии для любого входа `r_CNN=0`, поэтому `u_hybrid(t)=u_PID_shaft(t)`; это должно быть побитово подтверждено regression-тестом до обучения.
- После прохождения Packages 1–2 обучать policy как residual-контроллер: наблюдение — то же окно восьми доступных каналов; действие — ограниченное `r_CNN`; среда сначала вычисляет PID с базовыми коэффициентами, затем применяет `u = sat_and_slew(u_PID + alpha*r_CNN)`. PID anti-windup и общий actuator/slew limiter остаются включёнными во время каждого rollout.
- Сохранить фиксированные safety-ограничения на амплитуду остатка, локальную производную residual-policy, `|u|` и `|Δu|`. Они ограничивают действие, но не заявляются как доказательство устойчивости.
- Награда включает качество регулирования и статическую ошибку, сильный штраф за ложные срабатывания на тихих каналах/эпизодах, а также штрафы за величину residual и его скачки. Точные веса/пределы фиксируются до запуска и записываются в config snapshot; менять их по финальному набору запрещено.

## Фактический результат Package 3 (05.12.2026)

- Запущены все три preregistered архитектуры на CPU, свежих инициализациях, без загрузки standalone `.pt`; ни один run не превысил 20 PPO updates, 64 env, 139 steps/episode (`177,920` environment transitions/run). Завершено по два fixed-budget run на вариант; третий `channel_cnn` seed остановился на update 5 и отмечен как incomplete, не eligible.
- Из 25 validation checkpoints выбран `channel_cnn`, seed `9_100_002`, update 10 (`checkpoints/stage4_residual_v1/channel_cnn_seed9100002_update10.pt`, SHA-256 `a4d7a4e5e8e415335bd0afe22eebaf6ddf026263a96c58cafbf0f8a23f46af71`). Validation PID control point estimates: IAE ratio `1.02817`, static difference `−0.000079`, FA difference `+0.00224`; validation H1 point margins pass. Frozen-time relative stability margin passes (`max Δrho=0.0001143 ≤0.005`), and small-gain product `0.00150 ≤0.5`; absolute `rho<0.999` remains reference-only and is not met in all modes.
- Median validation gap closure is `−0.00173` (not positive; well below `q_min=0.30`), so validation does not support H2 benefit. These are selection-only point estimates on validation, not confirmatory H1/H2 or a controller acceptance PASS.
- **Stop point:** selected weights/config are frozen in local ignored checkpoints and the aggregate report; no independent control/final CNN outcomes, post-training `check_rl.py` acceptance, checkpoint promotion, or real-equipment claim were made. Await explicit authorization before opening the independent control/final outcomes.

## Разбиение данных и baseline

1. **Train:** будущая DR-выборка в диапазоне коэффициентов `0,4–1,8`; в реестре сохранены 8 воспроизводимых support-профилей, но фактические rollout обязаны семплировать полный диапазон. Ранее просмотренные recipes не считаются свежими обучающими данными.
2. **Validation:** 8 профилей с мягкой экстраполяцией `1,8–2,2` и 64 независимых nominal `validation_control` кандидата, отбираемых только на PID; 9 paired seed на `profile × scenario` из отдельного validation-блока используются только для checkpoint selection.
3. **Development:** все ранее просмотренные stress/hard-product профили и прежние recipes. Здесь разрешено разрабатывать RLS comparator, скрининг control и конфигурацию; эти профили исключены из confirmatory final.
4. **Final:** 24 новых профиля — по 8 на механизм actuator dead time `1–3` такта, сильной перекрёстной связи и actuator authority `×2–3`. Каждый также получает lag `0.5–1.5` такта, sensor bias `±0.02` допуска, AR(1) noise `rho=0.55–0.80` и quantization step `0.02` допуска. До обучения допускается baseline-only tuning matched PID/MPC на отдельных design seeds; этот profile oracle замораживается до training. CNN/hybrid outcomes остаются locked и открываются один раз после заморозки модели/config; final не используется для настройки fixed PID, RLS, `alpha`, reward, margins или эпохи.
5. **Control:** 5 имеющихся изделий и 128 детерминированных номинальных соседей — кандидаты. PID-only screen выбирает подходящие `profile × scenario` случаи только по IAE ratio и хвостовой статике на S1/S3; FA и абсолютные gates сообщаются, но не используются для определения «PID справляется». После фильтра должно остаться не менее 8 уникальных profile clusters и достигаться CI precision target до CNN.

Все сравнения парные: одному profile/scenario/replicate соответствуют одинаковые возмущение, измерительный шум и evaluation seed для fixed PID, RLS-adaptive PID, гибрида, matched/retuned PID и MPC. Matched PID/MPC заранее настраиваются только на отдельном baseline-design seed block (`30_000_000`); EWMA design использует отдельный блок `8_200_000`. Независимая единица вывода — profile cluster, а не шумовой seed. Для стрессовой цели гибрид сравнивается с fixed shaft PID; matched PID/MPC остаются performance references, не обязательными победителями гибрида.

## Заморозка RLS-PID comparator

RLS параметры выбираются только на четырёх ранее просмотренных development-профилях: `authority_x2p5_delay_3`, `coupling_x4_slow_delay_2`, `combined_authority_coupling_delay_3`, `deadtime_only_final_2`. Grid: `forgetting_factor={0.98,0.99,0.995}`, `adaptation_deadband={0.08,0.12,0.16}`, `excitation_min={0.01,0.02,0.05}`; fixed `scale_bounds=[0.5,2.0]`, covariance `100`, PRBS reference seed `8_250_000`. Каждый из 27 вариантов проходит 9 paired seeds по S1–S4 на тех же входах, что fixed PID.

Development selection score: среднее `log(IAE_RLS / IAE_fixed_PID)` на S1–S3 плюс средняя `FA_RLS − FA_fixed_PID` на S4; tie-break — меньшее FA-различие, затем стабильный порядок grid. Это не acceptance gate. Объём составляет `540,432` RLS transitions, сопоставимо с `533,760` transitions трёх CNN запусков одного варианта. Выбранные параметры сохраняются до любого CNN training и не перенастраиваются по validation/final/control.

## Предлагаемая оценка и решения руководителя

План — 40 paired seed на сочетание профиля и сценария и не менее 8 независимых profile clusters на механизм после PID-only gap screen. Cluster bootstrap ресэмплирует сначала профили, затем seed внутри профиля. Авторские margins (`IAE ratio ≤1.05`, `FA difference ≤+0.01`, хвостовая static difference `≤+0.005`) и `q_min=0.30` зафиксированы в [`PREREGISTRATION.md`](PREREGISTRATION.md); подтверждение руководителя ожидается.

Для stress-пар считать
`gap = (IAE_fixed_shaft_PID − IAE_hybrid) / (IAE_fixed_shaft_PID − IAE_retuned_PID)`.
Считать aggregate gap как отношение средних IAE, а не как среднее нестабильных отношений по эпизодам; публиковать одностороннюю 95%-ю cluster-bootstrap CI. Критерий baseline eligibility: разрыв не меньше 10% fixed PID IAE и lower CI парного преимущества retuned PID выше нуля; вычислять только на PID до CNN. Авторская цель — lower bound выше нуля в каждом S1–S3 и медиана трёх семейных gap estimates не ниже `0.30`.

Нужно заранее утвердить:

- подтвердить авторские non-inferiority margins, `q_min=0.30` и правило confidence interval;
- PID-only критерий отбора control-профилей и baseline-gap eligible final profiles, максимум 3 запуска на каждую из 3 архитектур, по 20 PPO updates на run и frozen profile registry;
- окончательный реестр профилей и fingerprints train/validation/final/control;
- SPC-правило `K`. Пока оно не утверждено, EWMA — только report-only; raw-`K` и существующий официальный gate остаются без изменений;
- episode count, seed blocks, полный config и safety bounds.

Поскольку подтверждение руководителя ожидается, относительный результат будет назван оценкой по авторскому preregistration, а не согласованным кафедральным PASS. Absolute gates и официальный raw-`K` gate сохраняются отдельными результатами без изменений.

## Provenance и воспроизводимость

Перед запуском фиксируются отдельным commit hash: код обучения, baseline PID hash, profile registry hash, config hash, seed blocks, версии Python/PyTorch/NumPy, устройство и полный список training/validation fingerprints. Для каждого checkpoint сохраняются epoch/update, train и validation metrics, критерий выбора и SHA-256; provenance sidecar записывается вместе с итоговым весом. Финальный checkpoint должен быть порождён именно residual-training run и иметь подтверждаемый журнал.

`tools/checkpoint_provenance.py` инвентаризирует имеющиеся `.pt` без десериализации. У этих legacy-файлов конфигурация и seeds неизвестны; ни один из них не является стартовым весом будущей residual policy. Текущие config-файлы не заменяют отсутствующий snapshot обучения.

## Последовательность до закрытого финального теста

1. Авторски зафиксировать протокол до результата отдельным commit/tag; подтверждение руководителя ожидать, не приписывать.
2. Закрыть Package 1: baseline-equivalence, bootstrap precision, profile count и development-only RLS freeze.
3. Закрыть Package 2: held-out model mismatch implementation/tests; final profiles остаются закрытыми.
4. Сравнить 3 архитектуры: максимум 3 runs/variant, ровно 20 PPO updates/run × 64 среды × 139 решений = 177,920 environment transitions/run, одинаковые PPO epochs/minibatch settings, validation selection only, полный provenance.
5. Заморозить один validation-selected checkpoint/config/hash и подготовить отчёт только по train/validation.
6. ОСТАНОВИТЬСЯ. Не открывать CNN/hybrid outcome на независимых `control` или `final` наборах и не запускать confirmatory evaluation до отдельного подтверждения автора. PID-only baseline screen не является открытием CNN outcome.

**Текущий стоп:** Package 3 train/validation завершён, preregistration зафиксирована автором, согласование руководителя ожидается. Независимые control/final CNN outcomes закрыты до отдельного подтверждения автора.

## A1 amendment и результат (05.12.2026)

После H2 capacity-диагностики был зафиксирован авторский DRAFT `PREREGISTRATION_A1.md` (SHA-256 `8508f33ac988ba2b3c27eb344f08691b8f782b5e399bcd3a91695e165da65e7d`; commit `59833ce817569940e693ff3933b7884da0bdf266`). В нём разрешён один дополнительный `channel_cnn` run с imitation-start, потому что command-difference oracle проходил `q_min` на validation-extrapolation, но не на train; подтверждение руководителя ожидается.

- A1: seed `9100004`, 20 PPO updates, 64 env, 177,920 transitions; train-only PID-difference distillation на восьми train profiles и S1–S4, 3 шума/profile-scenario, 20 supervised epochs. `12.37%` targets упёрлись в cap residual `0.10`.
- Stability gate пройден во всех четырёх checkpoint points, однако H2 validation не прошёл ни на одном: median gap closure updates 5/10/15/20 = `−0.153/−0.112/−0.105/−0.142`. S1/S3 closure отрицателен на каждом update; validation cluster-bootstrap нижние границы по S1/S3 также ниже нуля.
- PPO return за 20 updates изменился `−26.96→−17.55`, но H2 от этого не прошёл. Post-hoc train-only audit median S1–S3 = `−0.176/−0.226/+0.027/−0.020` по тем же updates (один audit seed/profile-scenario, diagnostics only).
- A1 не дал validation-qualified candidate. H1/control не открывался, final не открывался, production `controller_rl.pt` не менялся. Все четыре checkpoint остаются локальными ignored `.pt`; ни один не выбирается/не продвигается.
- Полные таблицы и кривые: [`STAGE4_A1_RESULT.md`](STAGE4_A1_RESULT.md), `diagnostics/stage4_a1_train_validation.json`, `diagnostics/stage4_a1_train_audit.json`. Следующий шаг — не дополнительное обучение, а Package 4 safety API/roadmap; confirmatory control/final остаются locked.

## A3 amendment и supervised validation outcome (06.12.2026)

- `PREREGISTRATION_A3.md` зафиксирована автором до запуска тегом `prereg-A3`; согласие научного руководителя не заявлено. A3 меняет инфраструктурную надёжность и выполняет supervised stage перед PPO; критерии и validation screen не менялись.
- Двух-epoch smoke завершился и подтвердил атомарное сохранение/resume после первого epoch, второй epoch и validation summary. CUDA отсутствовала; CPU/CUDA equivalence осталась непроверенной.
- Один A3 supervised attempt (`seed=9200003`, 20 epochs) завершился валидным H2-negative: median gap closure `−0.9348` (family-stratified 95% CI `[−1.2669, −0.6532]`). Stability gate прошёл (`max Δrho=0.004515`, small-gain product `0.055996`), но H2 failed; candidate не выбран, PPO не запускался.
- A3 не открывал control/final и не менял `controller_rl.pt`. A2 остаётся technical failure / H2 not evaluated; A1 и A3 — валидные отрицательные H2 исходы. Итоговый разбор: [`STAGE4_A3_RESULT.md`](STAGE4_A3_RESULT.md); машинные записи сохранены под `diagnostics/stage4_a3_*.json`.
- Исследовательский вывод ограничен синтетическим цифровым двойником. Не объявлять benefit residual-CNN, physical-equipment readiness или CUDA validation; новые training attempts не запускать без отдельной preregistration.