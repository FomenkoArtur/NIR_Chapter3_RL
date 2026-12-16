# Статус готовности проекта к защите НИР

**Дата актуального статуса:** 12.12.2026

**Итог:** программные требования и GUI проверены, но принятого CNN-регулятора нет. C1 H6/H8/H9/H10/H11/H12 завершились defined train-only FAIL; C1 H7 остановилась до controller gates из-за отсутствующего balanced-DAgger quiet stratum. H5–H12 learner budgets исчерпаны; H13/H14/H16 — `NOT EVALUATED / TECHNICAL FAILURE`, H15 — defined FAIL, H17 — author DRAFT/NOT RUN. Validation/independent-test не открывались, production `controller_rl.pt` не менялся, real-equipment readiness и CUDA GPU не проверялись. Software: `671 passed, 1 xfailed`, offscreen GUI 11 вкладок, `pip check` и diff checks прошли; это software PASS, не controller PASS. См. [`FINAL_REPORT.md`](FINAL_REPORT.md), [`C1_H8_RUN8_RESULT.md`](C1_H8_RUN8_RESULT.md), [`C1_H8_RUN8_PROVENANCE.md`](C1_H8_RUN8_PROVENANCE.md), [`C1_H9_TRAIN_ONLY_EVALUATION.md`](C1_H9_TRAIN_ONLY_EVALUATION.md), [`C1_H9_EVAL_RESULT_AUDIT.md`](C1_H9_EVAL_RESULT_AUDIT.md), [`C1_H10_TRAIN_ONLY_EVALUATION.md`](C1_H10_TRAIN_ONLY_EVALUATION.md), [`C1_H10_EVAL_RESULT_AUDIT.md`](C1_H10_EVAL_RESULT_AUDIT.md), [`C1_H11_TRAIN_ONLY_EVALUATION.md`](C1_H11_TRAIN_ONLY_EVALUATION.md), [`C1_H11_EVAL_RESULT_AUDIT.md`](C1_H11_EVAL_RESULT_AUDIT.md), [`C1_H12_TRAIN_ONLY_EVALUATION.md`](C1_H12_TRAIN_ONLY_EVALUATION.md), [`C1_H12_EVAL_RESULT_AUDIT.md`](C1_H12_EVAL_RESULT_AUDIT.md), [`C1_H13_TECHNICAL_FAILURE.md`](C1_H13_TECHNICAL_FAILURE.md), [`C1_H14_TECHNICAL_FAILURE.md`](C1_H14_TECHNICAL_FAILURE.md), [`C1_H15_RUN15_RESULT.md`](C1_H15_RUN15_RESULT.md), [`C1_H16_TECHNICAL_FAILURE.md`](C1_H16_TECHNICAL_FAILURE.md), [`PREREGISTRATION_C1_AMENDMENT_71_H17_H16_TECHNICAL_REPLICATION.md`](PREREGISTRATION_C1_AMENDMENT_71_H17_H16_TECHNICAL_REPLICATION.md), [`C1_H7_ROUND1_BALANCED_DATA_DIAGNOSIS.md`](C1_H7_ROUND1_BALANCED_DATA_DIAGNOSIS.md), [`REQUIREMENTS_TRACEABILITY.md`](REQUIREMENTS_TRACEABILITY.md) и [`SUPERVISOR_BRIEF.md`](SUPERVISOR_BRIEF.md).

## Сводка H1–H12 на 12.12.2026

- **Доказательная граница:** результаты относятся к зарегистрированным синтетическим семействам/профилям цифрового двойника. Реальные паспортные/измерительные данные, CUDA GPU и оборудование не проверялись; готовность к заводу не заявляется.
- **C1 H5/H6/H8/H9/H10/H11/H12:** defined train-only FAIL. **C1 H7:** `NOT EVALUATED / TRAINING PRECONDITION UNDEFINED` (0/3,840 DAgger окон имели все 8 quiet-mask каналов). **C1 H9:** `closure=−3.4596/−4.3953`, paired LCB95 `+49.9311`, S4 FA max `0.0672`. **C1 H10:** `closure=−4.9879/−5.9829`, paired LCB95 `−65.5765`, S4 FA max `0.0591`. **C1 H11:** `closure=−1.0798/−1.3638`, paired LCB95 `+262.2771`, S4 FA max `0.0706`. **C1 H12:** `closure=−0.3947/−1.3500`, paired LCB95 `+258.0287`, S4 FA max `0.0381`. Ни один результат не подтверждает положительную адаптивность CNN; вторичные улучшения не преодолели closure/FA gates.
- **Validation/independent-test:** закрыты; no accepted candidate; независимый `N>=300` сертификат не запускался. Никакие acceptance thresholds и production weights не менялись.

## Актуальное состояние после A3, B3 и B4 baseline screens (09.12.2026)

- B4 historical cross-tuning audit reconstructs qualification profile fingerprints exactly and finds that the consumed family ranges differed materially from the initial priors (A `theta/T` up to `52.71`, C `T2/T1` up to `1.928`). Amendment 6's three design-only structural iterations passed `7/12`, `7/12`, `6/12` off-diagonal cells; A/C/D still failed. The post-hoc Amendment 7 Path-2 one-use qualification had fixed PID/expert ratio LCB95 `1.5338` (**PASS**), unified robust PID/expert ratio LCB95 `0.7763` (**FAIL**), and zero expert divergence; composite baseline result is **FAIL**. Its seed block is consumed. Full outcomes: [`H4_B4_CROSS_TUNING_DIAGNOSIS.md`](H4_B4_CROSS_TUNING_DIAGNOSIS.md), [`H4_B4_STRUCTURAL_DESIGN_RESULTS.md`](H4_B4_STRUCTURAL_DESIGN_RESULTS.md), [`H4_B4_PATH2_QUALIFICATION_RESULT.md`](H4_B4_PATH2_QUALIFICATION_RESULT.md).
- B4 CNN sanity/training, Level 1/2, control/final and `N=300` remain **NOT RUN / STOPPED**. No finding establishes a CNN advantage or necessity on this synthetic family; protocol status remains author DRAFT pending supervisor confirmation.
- B5-C attempt 1 stopped at fingerprint preflight before metrics; its block remains separate historical consumed evidence. Attempt 2 revision 2 was frozen/tagged before qualification; design-only run5 passed. The qualification runner timed out at 3600 s after the registry atomically recorded one held-out metric (`robust_pid`, mean IAE `118.7217454575`, 40 profiles, evaluation seeds `97,200,000–97,200,799`). No complete robust/individual ratio, profile-cluster LCB95, A/B/C/D breakdown or aggregate JSON was produced; the scientific gate is **NOT EVALUATED**, and the attempt/block are **TECHNICAL_FAILURE / consumed**. No third attempt is permitted. Details and raw ledger: [`H4_B5_QUALIFICATION_ATTEMPT_1.md`](H4_B5_QUALIFICATION_ATTEMPT_1.md), [`H4_B5_QUALIFICATION_ATTEMPT_2_REVISION2.md`](H4_B5_QUALIFICATION_ATTEMPT_2_REVISION2.md), `diagnostics/b5_attempt2_seed_registry_revision2_20261209.json`.

- A3 авторский протокол закреплён до smoke/обучения тегом `prereg-A3`; согласие научного руководителя не заявляется. Два-update smoke проверил сохранение/resume и прошёл; полная attempt 1 (seed `9200003`) завершила 20/20 supervised epochs за `17401.4 s` на CPU (Python `3.13.5`, PyTorch `2.15.0+cpu`, NumPy `2.5.4`, peak RSS `2.79 GB`). CUDA недоступна.
- A3 H2 — **валидный отрицательный результат**: median gap closure `−0.9348` (family-stratified 95% CI `[−1.2669, −0.6532]`); family point estimates S1 `−0.9348`, S2 `+0.0209`, S3 `−1.4524`, а все односторонние lower bounds не выше нуля. Stability/small-gain passed локальную проверку, но это не заменяет H2.
- H2 status разделён: A1 — валидный отрицательный; A2 — две технические ошибки и H2 **не оценён**; A3 — валидно оценён и не пройден. Итоговая польза residual-CNN не доказана. Production `controller_rl.pt` не менялся, control/final не вскрывались.
- A3 pipeline audit: fixed-PID evaluator parity `1.69e-12`; A3 scale-1 H2 воспроизведён с абсолютным различием `3.15e-9`; oracle closure `0.8863` попал в ранее зафиксированный family-bootstrap CI `[0.7885,0.9587]` (point estimate прежнего отчёта `0.8365`). Ранее проведённая offline residual regression дала `R²=-0.0398`, RMSE `0.1080`; train closure по S1/S2/S3 `−0.152/−0.332/−1.451`. Новый профильный ridge-анализ с причинными `(N,u)` окнами дал held-out validation `R²=-0.216`; состояние fixed PID не помогло (`−0.270`), а состояния обоих PID дали `R²=+0.341` (парный ΔR² `+0.557`, 95% profile-bootstrap CI `[+0.488,+0.631]`). Последнее состояние retuned PID воспроизводилось на fixed-PID измерительной траектории и является диагностическим/привилегированным признаком, не обычным входом будущего регулятора; это свидетельство о конкретной oracle-цели, не доказательство фундаментальной неидентифицируемости. Signed-scale subset (`2` seeds/profile) не подтверждает знак ошибки: `−0.1` немного лучше `+0.1` по point estimate, но все scales fail H2; крупные отрицательные scales хуже. Подробно: [`STAGE4_A3_AUDIT.md`](STAGE4_A3_AUDIT.md), [`STAGE4_A3_SIGN_SWEEP.md`](STAGE4_A3_SIGN_SWEEP.md), [`STAGE4_A4_ORACLE_IDENTIFIABILITY.md`](STAGE4_A4_ORACLE_IDENTIFIABILITY.md).
- Cap sweep: `4×` проходит output-rho allowance (max `Δrho=5.2367e-7 ≤ 0.005`), но oracle small-gain diagnostic `391.8759` не проходит reference limit `0.5`; это не CNN-сертификат. Полная таблица: [`STAGE4_ORACLE_CAP_SWEEP.md`](STAGE4_ORACLE_CAP_SWEEP.md).
- H3 исходный авторский DRAFT закреплён тегом `prereg-A4`; amendment опубликована до feasibility-диагностики под `prereg-A4-amendment`, согласие руководителя ожидается. Исходный bounds screen покрывал только небольшую долю matched PID gain targets. Validation-only benchmark: oracle H3 mapping закрывает IAE-разрыв `0.956–1.005` по S1–S3, а RLS-PID — `0.395–0.449` с нижними 95% границами `0.345–0.380`; RLS на development stress-профилях закрывает лишь `0.024–0.096`. Development safety: 50 box corners — IAE fail `2/50`, FA fail `50/50`, divergence `0`; точные profile-specific H3 targets — IAE fail `0/48`, FA fail `5/48`, divergence `0`; rate-limited targets — IAE fail `1/48`, FA fail `10/48`, divergence `0`; ни одна конфигурация не прошла gates во всех 48 ячейках. Углы были излишне экстремальны для части IAE-критерия, но не объясняют FA-отказы на реальных target gains. Поэтому H3 training — **NO-GO для проверенных вариантов**, не доказанная невозможность всего класса; controller acceptance не объявляется. RLS S4 absolute FA `0.608` выше справочного `0.02`. Полная таблица: [`STAGE4_A4_REAL_GAIN_TARGET_SAFETY.md`](STAGE4_A4_REAL_GAIN_TARGET_SAFETY.md); решение: [`STAGE4_A4_DECISION.md`](STAGE4_A4_DECISION.md).
- Полный отчёт и артефакты A3: [`STAGE4_A3_RESULT.md`](STAGE4_A3_RESULT.md), `diagnostics/stage4_a3_training_result.json`, `diagnostics/stage4_a3_attempt_ledger.json`, `diagnostics/stage4_a3_smoke.json`. Исторические причины A2 и отсутствие телеметрии: [`STAGE4_A2_RESULT.md`](STAGE4_A2_RESULT.md).
- Физическая модель остаётся синтетическим цифровым прототипом без калибровки по паспорту/измерениям; реальная готовность не заявляется. Raw-K gate и EWMA shadow статус не менялись.
- B3 source-relative level-0 baseline family qualified (`IAE_fixed/expert` ratio `2.4037`, lower one-sided 95% bound `1.8889`, divergence `0/60`). Attempt 1 was BC-only and failed deterministically (`closure=−6.4559`); PPO was not part of that run. After the A4 DRAFT was published/tagged, the only retry used applied-action targets and fresh sensor seeds but also failed (`closure=−0.6586`, `divergence=0/20`). Two attempts are exhausted; family/DAgger, Level 1/2, main training, transfer, control/final and `N=300` were not run/opened. Details: [`H4_SANITY_RESULTS.md`](H4_SANITY_RESULTS.md), [`H4_B3_OVERFIT_DIAGNOSIS.md`](H4_B3_OVERFIT_DIAGNOSIS.md), [`PREREGISTRATION_B3_AMENDMENT_4_OVERFIT.md`](PREREGISTRATION_B3_AMENDMENT_4_OVERFIT.md).

## Предыдущая сводка после A2 execution attempts (05.12.2026)

- Последняя проверка ПО на CPU: `pytest` — `318 passed, 1 xfailed`; offscreen `check_gui.py` — 11 вкладок, включая отдельный классический Mikhailov, сценарий S5/report-only и таблица PID/MPC/RL; `pip check` — чисто. На физическом GPU CUDA не проверялась.
- Исправлена несогласованность масштаба внешнего residual evaluator: он теперь использует `RESIDUAL_MAX · tanh(actor)` перед `alpha`, как PPO rollout. Предыдущий H2 отчёт с `DU_MAX` масштабом заменён диагностикой с сохранёнными code/checkpoint SHA-256.
- Bounded command-difference oracle дал eligible median gap closure `0.1232` на train и `0.3554` на validation-extrapolation. Это конкретная проверка `u_retuned − u_fixed` с residual caps, а не глобальная оценка достижимости.
- Зафиксирован авторский DRAFT A1 amendment SHA-256 `8508f33ac988ba2b3c27eb344f08691b8f782b5e399bcd3a91695e165da65e7d`; руководитель не подтверждал критерии.
- Выполнен один A1 run `channel_cnn`, seed `9100004`, 20 PPO updates, 64 env, после PID-difference supervised warm start. Локальный stability gate прошёл на четырёх checkpoint points, но validation H2 провален на всех updates; ни один checkpoint не выбран. Train median closure по updates 5/10/15/20: `−0.176/−0.226/+0.027/−0.020`; PPO reward trace повысился `−26.96→−17.55`, но H2 от этого не прошёл.
- A1 target clipping составил `12.37%`. Validation family closure на update 20: S1 `−0.142`, S2 `+0.085`, S3 `−0.533`; lower one-sided 95% cluster-bootstrap границы S1/S2/S3 все отрицательны. Это отрицательный результат, не PASS.
- Control/final CNN outcomes не читались и не открывались; `controller_rl.pt` не менялся. A1 checkpoints остаются локальными/игнорируемыми и не являются production весами.
- Отчёты: [`STAGE4_H2_DIAGNOSTIC.md`](STAGE4_H2_DIAGNOSTIC.md), [`STAGE4_A1_RESULT.md`](STAGE4_A1_RESULT.md), `diagnostics/stage4_a1_train_validation.json`, `diagnostics/stage4_a1_train_audit.json`.
- Oracle-only cap sweep, без обучения и без доступа к control/final, выбрал `4×` по `rho_output_hybrid ≤ rho_output_PID + 0.005`; bounded command-matching oracle дал validation median closure `0.8365` (95% family-stratified CI `[0.7885, 0.9587]`). Это не глобальная оценка достижимости и не доказательство, что CNN его выучит; сам residual-controller small-gain проверяется на кандидате отдельно.
- A2/A2.1 израсходовали оба preregistered seeds: `9200001` завершил imitation и упал до PPO из-за evaluator input schema; `9200002` завершил imitation и 5 PPO updates, затем stability helper упал на ActorCritic wrapper. H2 summary/checkpoint не сохранились; A2 технически не завершён, H2 для A2 не установлен, candidate отсутствует. Оба отказа и бюджет зафиксированы в `docs/STAGE4_A2_RESULT.md` и двух diagnostics JSON.
- Stability helper после этих попыток исправлен и покрыт regression; это software fix, не новая модельная попытка. Frozen A2 protocol теперь stale относительно post-run source commit, и trainer блокирует дальнейшее обучение без нового датированного протокола и отдельного разрешения.
- `controller_api.py`, `tools/replay_log.py` и R0–R4 roadmap реализованы как offline/research interface; ни готовность к real equipment, ни safety certification не заявляются. EWMA fallback остаётся opt-in/report-only.
- Требования из записки и уточнений автора сведены в [`REQUIREMENTS_TRACEABILITY.md`](REQUIREMENTS_TRACEABILITY.md), включая отрицательные, частичные и не проверенные результаты.

## Историческая Stage 4 baseline-only подготовка до CNN (05.12.2026)

- Software verification on CPU: `pytest` — `283 passed, 1 xfailed`; `check_gui.py` проверил 10 вкладок; `pip check` и `git diff --check` прошли. CUDA на физическом GPU не проверялась.

- Авторская preregistration опубликована под tag `prereg-final`; подтверждение научного руководителя ожидается. Это не заявление о его согласовании. CNN train/validation выполнен, однако ни независимый control/final CNN outcome не открывался, ни `controller_rl.pt` не изменялся.
- PID-only screening охватил 24 final baseline-профиля и 133 control-кандидата, каждый с 40 парными seed и 128 PID tuning candidates. Использованы только фиксированный и matched/retuned PID; ни checkpoint, ни CNN результат не загружались.
- После добавления actuator delay/lag и сенсорного bias/AR(1)/quantization final PID-only gap screen дал eligible profile-сценарии `S1=24`, `S2=24`, `S3=24`; в каждом механизме все `8/8` профилей имеют положительный baseline-разрыв. Это baseline eligibility, не CNN gap closure.
- Control PID-only screen использует только IAE/static на S1/S3; FA и абсолютные gates остаются результатами отчёта, не фильтром отбора. Eligible control: `55/133` уникальных профилей; eligible profile-сценарии `S1=26`, `S3=32`. Profile-cluster/seed bootstrap fixed/retuned IAE ratio: `0.90665`, 95% CI `[0.88805,0.92464]`, half-width `0.01861` при цели `≤0.03`; это baseline precision proxy, не power guarantee для CNN эффекта.
- Development-only RLS-PID grid использовал 27 параметризаций и `540,432` RLS environment transitions (`1.0125×` бюджета трёх CNN запусков). Замороженный comparator: forgetting factor `0.99`, error deadband `0.12`, excitation threshold `0.02`, gain scale `[0.5,2.0]`, covariance `100`. На development-эпизодах geometric mean IAE ratio RLS/fixed PID `0.9707`, S4 FA difference `−0.0074`, S1–S3 static difference `+0.00051`; это выбор comparator, не acceptance.
- Package 3: завершены по два 20-update run на каждой residual-архитектуре; третий `channel_cnn` seed остановился на update 5 и отмечен как incomplete. Из 25 validation checkpoints выбран `channel_cnn`, seed `9_100_002`, update 10, SHA-256 `a4d7a4e5e8e415335bd0afe22eebaf6ddf026263a96c58cafbf0f8a23f46af71`.
- Выбранный validation checkpoint проходит point margins на validation-only control subset (`IAE ratio=1.02817`, static delta `−0.000079`, FA delta `+0.00224`) и frozen-time relative stability (`max Δrho=0.0001143`; small-gain product `0.00150`). Median validation gap closure `−0.00173`, поэтому H2 польза не подтверждена даже на validation; абсолютное `rho<0.999` остаётся справочным и не проходит все моды.
- Training/selection report: `diagnostics/stage4_train_validation_aggregate.json`; local candidate artifacts находятся в ignored `checkpoints/stage4_residual_v1/` и не включаются в Git. Production `controller_rl.pt` остался неизменным. Stop condition соблюдён: control/final CNN outcomes не запускались.
- Paired model-mismatch baselines (24 final + 55 control profile clusters, seed block `40_000_000`) сравнили fixed/retuned PID, shaft/matched MPC и RLS без CNN. На final S1–S3 средние IAE fixed PID `77.71/132.79/78.01`, retuned PID `20.37/29.83/22.83`, matched MPC `24.61/27.92/13.52`, RLS `61.33/114.06/66.33`. RLS/fixed IAE ratios `0.789/0.859/0.850`; matched-MPC/fixed `0.317/0.210/0.173`. На S4 fixed PID FA `0.866`; абсолютные FA-gates не пройдены. S4 OS у MPC не интерпретируется при почти нулевом начальном peak.
- Compact PID-only summary: `diagnostics/stage4_pid_only_screen_summary.json`; paired mismatch output/summary: `diagnostics/stage4_model_mismatch_baselines.json` / `diagnostics/stage4_model_mismatch_summary.json`; RLS development freeze: `diagnostics/stage4_rls_development_tuning_final.json`. Raw episode rows compacted, full baseline runs reproducible from profile hashes, seeds and code. Все mismatch профили синтетические и не калиброваны по оборудованию; CUDA на физическом GPU не проверялась.

## Нелинейная бисекция LQI и предложение относительной оценки (04.12.2026)

- Для базового вала повторён парный S1/S4 experiment (5 независимых noise seeds) с точным-state oracle, noisy/noiseless output observer, scheduled/single/per-tick gains и разными penalty для `x3/x6`. Подробный результат, команды и trace `u/du`: [`docs/LQI_FAILURE_BISECTION.md`](LQI_FAILURE_BISECTION.md), [`diagnostics/lqi_failure_bisection.json`](../diagnostics/lqi_failure_bisection.json), CSV: [`diagnostics/lqi_failure_bisection.csv`](../diagnostics/lqi_failure_bisection.csv).
- Причина высокой S1 static в текущем reduced LQI не сводится к шуму/оценивателю или saturation: oracle без шума даёт `static=0.276`, matched PID — `0.0213`; S1 trace показывает `x3` tail bias `−0.828` допуска, а интегратор `x3` исключён и мягкий penalty `10` недостаточен. Повышение penalty до `100` снижает static до `0.111`, но вызывает `FA=0.861` и достигает `|u|/|du|=1`.
- Шум наблюдателя объясняет основную часть ложных команд: `FA=0` у noiseless observer/oracle против `0.645` у noisy observer на S1 и `0.579` на S4. При стандартном penalty насыщение редко (`0%` у oracle/noiseless observer; около `1.0%` у noisy LQI), значит anti-windup не является первичной причиной наблюдаемого S1 static.
- Один gain оказался лучше knot schedule по S1 (`static/IAE=0.203/40.23` против `0.295/53.72`), а gain на каждый такт не улучшил результат. На этой задаче предварительная база гибрида — PID, не LQI; это только выбор baseline для будущей проверки, не доказательство успешного `PID + CNN residual`.
- Проект относительной приёмки описан в `docs/LQI_FAILURE_BISECTION.md`: paired frozen PID/MPC как comparator для переноса, separately reported matched/retuned PID/MPC как performance reference, независимые seeds, одинаковые actuator limits и заранее утверждаемые non-inferiority margins. Новые пороги не назначались; Stage 4 и CNN-обучение остаются остановленными.
- Software regression для координат scheduled state-space и CLI добавлена в `ensemble/acceptance/test_lqi_failure_bisection.py`; эта новая проверка проверяет только корректность кода, не приёмку регулятора.

## Стресс-профили для проверки масштабирования (04.12.2026)

- Добавлен парный benchmark трёх предобъявленных синтетических профилей с задержками привода 2–3 такта, сильными связями и изменёнными полномочиями/инерциями. Для fixed PID, retuned PID и MPC одинаково применены `|u|≤1`, `|Δu|≤1` и задержка; параметры retuned PID искались только на отдельном design seed, затем проверялись на пяти общих evaluation seeds.
- В среднем S1–S3 fixed PID уступил retuned PID по истинной нормированной IAE: `58.256 vs 16.442` (3.543×), `30.006 vs 13.822` (2.171×), `61.355 vs 15.496` (3.960×) для трёх профилей соответственно. Отдельные сценарные метрики неравномерны, gates не пройдены систематически; benchmark доказывает наличие challenge-разрыва по IAE, но не прохождение статистического контроля и не преимущество CNN.
- Подробные сценарные таблицы, ограничения и команда повтора: [`docs/HARD_PRODUCT_BENCHMARK.md`](HARD_PRODUCT_BENCHMARK.md); артефакты: `diagnostics/hard_product_benchmark.json/.csv`. Профили являются цифровыми what-if и не откалиброваны по реальным станкам.
- Поканальная S1-таблица уточнена в `docs/LQI_FAILURE_BISECTION.md`: PID x3 bias `+0.0061`, tail MAE `0.0128`; поэтому численный дефицит ранга Rosenbrock не трактуется как доказательство недостижимости x3. Large x3 residual относится к выбранному reduced LQI, отключившему интегратор этого выхода.
- После этих изменений полный CPU-набор: `235 passed, 1 xfailed`; целевые LQI/stress-profile regressions: `15 passed`; `git diff --check` чистый (остались только уведомления Git о переводе LF в CRLF).

## SPC и модальный анализ, этапы 1–3 (04.12.2026)

- Исходный Stage 1 run: `lambda=0.30`, `L=3.5315`, calibration Wilson UCB95 `4.926%`; независимый S4 reference `none` дал EWMA `4.4%`, UCB95 `5.595%`, raw-K exits `75.8%`. Он не выполнил 5%-ю верхнюю границу предложенного EWMA-протокола.
- Свежая report-only SPC-калибровка с calibration UCB95 target `3%` использовала отдельный `seed_base=2026120400`: `lambda=0.30`, `L=3.7520`, calibration UCB95 `2.985%`. На независимом S4 `none` дал EWMA alarms `2.6%`, UCB95 `3.564%` (ниже предложенной evaluation цели 5%); PID — `37.2%`, UCB95 `39.745%`; MPC — `2.6%`, UCB95 `3.564%`. Raw-K exits остаются `78.3%/89.7%/78.3%` соответственно, поэтому официальный raw-K gate не пройден и не изменён. EWMA всё ещё требует согласования руководителя.
- Stage 2 выполнен PBH-анализом для 5 изделий × 4 frozen ticks. Все 20 точек классифицированы как стабилизируемые и детектируемые при rank tolerance `1e-8`; нет uncontrollable/unobservable мод и blocking uncontrollable output-visible мод для структурной цели `<0.999`. Минимальные PBH singular ratios: control `1.931e-6`, observation `2.716e-6` — выше rank tolerance, но требуют внимания к обусловленности и затратам управления/оценивания.
- Исправленная feasibility-first оценка использует общую шкалу выходной проекции, PBH-проверку повторных мод и не считает скрытые дефектные unit-моды bounded-neutral. Из 20 frozen-time точек выходная асимптотическая стабильность LQI-кандидатов получена в 10, строгий `rho_out<0.999` и modal `|u|,|du|≤1` — в 4; ограничения приводов эти 4 не сокращают. Но PBH-стабилизируемость интегрально расширенной пары не подтверждена ни в одной точке (0/20), поэтому это exploratory кандидаты, а не сертифицированный бесконечногоризонтный LQI. Активный PID не проходит общий gate в 20/20 (output-radius fail 18/20); MPC — 20/20 (output-radius fail 20/20). Stage 3 остаётся **FAIL**, Stage 4/CNN и обучение не начинались.
- Отдельная матрица Розенброка `R(1)=[[A-I,B],[C,0]]` имеет численный ранг `23/25` при relative SVD tolerance `1e-8` во всех 20 изделие/такт случаях; три generic complex `z`-проверки дают полный ранг `25/25` во всех случаях, то есть найден двухранговый z=1 rank drop при этом допуске. При `1e-9` профиль такой же, а при `1e-10`/`1e-7` он меняется в части случаев, что отражает плохую обусловленность и не является доказательством точного ранга. Два наименьших сингулярных значения лежат в диапазонах `7.28e-12–2.82e-10` и `9.75e-11–1.66e-8`. Максимальный набор выходов, проходящий z=1 servo-rank screen, одинаков: `{x1,x2,x4,x5,x7,x8}`; это кандидаты для интегрального действия, а не доказательство неизбежной статики каналов `x3/x6`.
- Важно: PBH единичных мод исходного объекта проходит по управляемости и наблюдаемости в `20/20` точках; точные `lambda=1` — две моды `X_turning/X_milling`, обе контролируемые и выходно-видимые. Поэтому объяснение LQI-провала «две неуправляемые единичные моды» не подтверждено; полный 8-выходный интегратор блокирует Rosenbrock-дефицит на нулевой частоте. Все `80/80` мод с `|lambda|>=0.999` в текущем экране классифицированы controllable/observable; максимум модального множителя за 100 тактов `1.0076678`, не являющийся абсолютным дрейфом выходов.
- Результаты, включая точные по-модальные пики, причины отказа PID/MPC и полный null-space: [`docs/STAGE3_FEASIBILITY_REPORT.md`](STAGE3_FEASIBILITY_REPORT.md), [`diagnostics/stage3_feasibility.json`](../diagnostics/stage3_feasibility.json), [`diagnostics/rosenbrock_static_feasibility.json`](../diagnostics/rosenbrock_static_feasibility.json). PBH-минимумы исходных near-unit мод: control `1.499e-4`, observation `6.520e-6`; конечногоризонтная minimum-energy оценка `max|u|=0.1043–57.1244` остаётся диагностикой и не трактуется как доказательство невозможности ограниченной последовательности. Свежие SPC артефакты: [`diagnostics/spc_stage3_fresh_eval.json`](../diagnostics/spc_stage3_fresh_eval.json), [`diagnostics/spc_stage3_fresh_eval.npz`](../diagnostics/spc_stage3_fresh_eval.npz).
- Проверка software для этого обновления: CPU `pytest` — `202 passed, 1 xfailed`; offscreen `check_gui.py` и `pip check` для этого этапа повторно не запускались.

## Stage 3 follow-up: six-output servo/LQI (04.12.2026)

- Выполнен отдельный замороженный анализ пяти изделий × тактов `40, 70, 85, 100` (20 случаев): статическая least-squares задача для S1–S3 с ограничением `|u|≤1`, обусловленность шестиканальной Rosenbrock-матрицы, reduced LQI с интеграторами только на `{x1,x2,x4,x5,x7,x8}` и локальные PID/MPC/CNN-полюса при отключённых интеграторах/аккумуляторах `x3/x6`. Порог `rho<0.999`, ограничения приводов, production-веса и checkpoint не менялись; обучение CNN не запускалось.
- Шестиканальная Rosenbrock-матрица имеет полный строчный ранг в `20/20` случаях, но число обусловленности велико: `4.04e5–5.32e7`. Это математический rank-screen, не численно робастная гарантия.
- Для persistent S1 ограниченная задача по всем восьми выходам оставляет евклидову норму нормированного остатка `50.95–6956.29`; остаток `x3=-95.24…-50.95`, `x6=0`. Для набора из шести интегрируемых выходов ограниченная норма остатка `8.92e-10–8902.76`; неконстрейнтный пик команды, требуемый лучшим least-squares решением, `|u|=15.28–74.03` (лимит `1`). Эти результаты показывают сильную ограниченность конкретной frozen-time модели на S1, но особенно большие остатки/состояния выходят за область доверия локальной линеаризации. `bounded_input_state_equilibrium_exists` означает только существование state-balance решения с допустимым `u`, а не нулевую ошибку выхода.
- Для S3 constrained eight-output residual равен `2.51e-10–1.51e-8`, требуемый пик `|u|≈0.5000`; S2 — одиночный импульс, поэтому DC-статическая постановка к нему неприменима, и инструмент отдельно сохраняет импульсный отклик замороженной модели.
- Reduced LQI: augmented pair проходит DARE stabilizability screen в `20/20`; output-asymptotic radius `<1` в `20/20`, но лучшие `rho=0.999891–0.999896` не проходят неизменный запас `<0.999` ни в одном случае. Поэтому ограничения `|u|`/`|du|` не являются текущей причиной gate-отказа: более ранний радиусный gate не пройден; это не доказывает, что сами усилия непременно превышают лимиты. `x3/x6` учтены только мягким квадратичным штрафом вокруг нуля, не жёсткими коридорными ограничениями.
- После отключения интегральных/накопительных мод `x3/x6` output radius остаётся: PID `1.000002–1.007302`, MPC `1.000006–1.000076`, CNN `1.071126–1.089817`; ни один из этих трёх не получает `rho<1` в `20/20`. Следовательно, само отключение двух накопителей не объясняет и не устраняет их спектральные провалы.
- Подробные результаты и ограничения: [`docs/STAGE3_FEASIBILITY_REPORT.md`](STAGE3_FEASIBILITY_REPORT.md), [`diagnostics/servo_subspace_feasibility.json`](../diagnostics/servo_subspace_feasibility.json). Это frozen-time counterfactual, не нелинейная S1–S4 приемка и не изменение production-регуляторов.

## Stage 3 критерии A/B: свежая единая сверка (04.12.2026)

- Для пяти изделий и четырёх тактов повторно сопоставлены reduced LQI, PID и MPC; новые определения `r_c` и `gamma_100` рассчитаны в одних frozen-time точках. Подробные варианты для согласования, формулы, пределы интерпретации и числа: [`docs/STAGE3_CRITERIA_OPTIONS.md`](STAGE3_CRITERIA_OPTIONS.md), все 20 случаев: [`diagnostics/stage3_criteria_comparison.json`](../diagnostics/stage3_criteria_comparison.json).
- Актуальный reduced LQI имеет `rho<1` в `20/20`, но `rho<0.999` в `0/20`; PID и MPC не проходят даже `rho<1` (`0/20`). У LQI `r_c=1.97e-6–6.96e-5`, `gamma_100=0.679–1.814`; у PID `gamma_100=1.142–4.888`, у MPC `1.559–2.390`. EWMA/raw-K и нелинейные S1–S4 критерии этой сверкой не менялись.
- `rho<0.999` не объявляется математически невозможным для всех линейных регуляторов: показано лишь, что его не достиг выбранный reduced-LQI sweep и имеющиеся PID/MPC на этих 20 точках. Вариант B — только предложение; пороги robust margin и `gamma_100` не назначены. Stage 4 и CNN-обучение остаются остановленными до согласования.

## Повторная проверка CNN-кандидата (04.12.2026)

- Свежий запуск `tools/validate_graphs.py --no-png --keys=shaft --scen=S1,S2,S3,S4 --weights=controller_rl_step4_cv_candidate.pt` выполнен на seed `11`, CPU. Кандидат не прошёл ни один из S1–S4: S1 `static=0.0548`, `Ts=100`, `OS=2.857`, `FA=0.050`; S2 `0.0293`, `75`, `0.466`, `0.350`; S3 `0.0160`, `57`, `0.062`, `0.400`; S4 `max|u|=0.154` при лимите `0.02`.
- Локальный frequency gate также FAIL: активный выходной радиус `rho_out=1.0620–1.0676` на проверенных тактах при требовании `<0.999`; point-ветвь даёт `rho_out=1.000006–1.000049` и не имеет требуемого запаса.
- Независимый raw-`K` отчёт `diagnostics/k_acceptance_step4_candidate.json` показывает, что на базовом валу даже reference `none` с безшумным истинным `K=0.5` на всех тактах получает хотя бы один выход измеренного `K` за полосу в `751/1000` S4-эпизодах (Wilson UCB95 `77.28%`). Это несовместимо с текущим raw-measurement gate `UCB95 ≤ 5%` без изменения измерительной постановки; сам лимит не менялся. Этот reference не доказывает невозможность любого контроллера, но устанавливает шумовой блокер, который нужно разрешить до затратного обучения.
- Новый checkpoint не обучался и не продвигался: предыдущий validation-selected кандидат уже проваливает сценарные и frequency gates, а зафиксированный raw-`K` gate не проходит даже reference. `controller_rl.pt` и acceptance thresholds не изменялись. Для продолжения нужно согласовать либо характеристики/модель измерительного шума, либо отдельный причинный фильтр для acceptance при сохранении raw `K` в отчёте; ни один вариант не включён автоматически.

## Что реализовано

- `plant_equations.py` задает 17 состояний физически мотивированной модели точения, фрезерования, нагрева в печи и закалки в масле. `schedule()` формирует меняющееся во времени задание; `nominal_program()` и `band()` задают траекторию `x*(t)` и допуск `h(t)`.
- GUI отображает все пять цифровых профилей из `plant_equations.PRODUCTS`; тесты сравнивают их параметры и номинальные отклики. «Вал Ø40, сталь 40Х (новая)» находится внутри диапазонов domain randomization и не является строгим OOD-профилем.
- `plant_batch.py` использует общую пакетную модель для NumPy и PyTorch; наблюдения нормируются относительно номинального центра, поэтому постоянная ошибка процесса не исчезает из-за адаптивного центра.
- Поддерживаемые GUI и тренер используют пакетный API `plant_equations.py`/`plant_batch.py` через `rl_core_ode.py`; исходники снятых с поддержки `plant_layer.py` и `fastsim.py` находятся только в `archive/legacy/`.
- RL-актор получает 8 выходных каналов и окно их истории, использует общие временные сверточные веса, residual connection и для новой архитектуры — собственную предыдущую команду канала. Внутренние 17 состояний объекта не подаются в актор.
- В GUI есть выбор номенклатуры и смена изделия внутри одного эпизода без сброса 17 состояний ОДУ; PID/MPC перенастраиваются по новому профилю, RL сохраняет тот же checkpoint и историю. Метрики и экспериментальная таблица сравнивают PID/MPC/RL на общих возмущениях и seed.
- `K(t)` рассчитывается с динамическими весами МАИ, привязанными к началу закалки, окончанию нагрева и двум переключениям черновой/чистовой обработки. GUI показывает веса в контрольных тактах и `CI/CR` исходных матриц фаз.
- Частотный анализ включает производные актора по полному окну и предыдущей команде, точную deadzone-точку и активную ветвь; проверяются такты 40, 70, 85 и 100. Обобщённый Найквист `det(I+L)` остаётся отдельной MIMO-вкладкой; дополнительно реализован классический дискретный Михайлов для характеристического полинома замкнутой системы (`freq_analysis.discrete_mikhailov_from_poles`, `gui/afc_bode.py`, `check_gui.py`). Все статусы локальные frozen-time, не глобальная нелинейная гарантия.

## Ограничения, которые нужно раскрыть на защите

- Уравнения являются сосредоточенной физически мотивированной моделью, а не полной верифицированной моделью реального цеха. Параметры станков, инструмента, заготовок, печи и масла в проекте выбраны расчетно; подтверждения калибровки по паспортам оборудования или измерениям в проекте нет.
- В частности, экспериментально не калиброваны зависимости силы резания/износа/вибрации, тепловые сопротивления и теплоёмкости, аппроксимация теплоотдачи при закалке, характеристики приводов и переходы технологического расписания. Их значения и функциональные формы следует трактовать как допущения цифрового прототипа, а не как паспортные константы.
- Различимость номенклатур подтверждена только для цифровых параметров и модельных откликов. Она не доказывает различия реальных деталей; для такого вывода нужны паспортные, измеренные и калибровочные данные.
- Поэтому допустимо утверждать, что построен и проверен вычислительный прототип на выбранных уравнениях. Недопустимо без дополнительных данных утверждать точное предсказание поведения конкретного производственного оборудования.
- Линеаризация частотного анализа — frozen-time, локальная и для выбранного такта/ветви; выходно-наблюдаемые моды отделяются от внутренних по проекции правых собственных векторов на выход. Gate требует выходной `stable` с запасом 0.001 и запрещает внутренние `unstable`-моды. Это локальная модальная классификация, не минимальная реализация и не доказательство глобальной устойчивости нелинейного контура при насыщениях и domain randomization.
- CUDA не проверена на настоящем GPU в этой среде. Автоматический выбор устройства проверен на CPU fallback; GPU-путь покрывается условными тестами, но требует отдельного прогона на CUDA-машине.

## Текущая приемка RL (03.12.2026)

Свежий запуск `tools.validate_graphs --no-png --keys shaft --scen S1,S2,S3,S4 --weights controller_rl.pt` завершился кодом 1 (`OVERALL: FAIL`):

| Сценарий | Статическая ошибка | `Ts` | Перерегулирование `OS` | `FA` | `max|u|` | Результат |
|---|---:|---:|---:|---:|---:|---|
| S1 | 0.0292 (лимит 0.01) | 63 (лимит 20) | 1.000 (лимит 0.10) | 1.000 (лимит 0.02) | 0.370 | FAIL |
| S2 | 0.0385 (лимит 0.01) | 100 (лимит 20) | 1.000 (лимит 0.15) | 1.000 (лимит 0.02) | 0.226 | FAIL |
| S3 | 0.0554 (лимит 0.01) | 100 (лимит 20) | 0.486 (лимит 0.15) | 1.000 (лимит 0.02) | 0.216 | FAIL |
| S4 | 0.0072 | 0 | 0.264 | 1.000 | 0.213 (лимит 0.02) | FAIL |

Frozen-time анализ на `shaft` дал выходные point/active радиусы: `t=40: 1.086745/1.086745`, `t=70: 1.033867/1.073872`, `t=85: 1.026494/1.073768`, `t=100: 1.026494/1.073769`; все превышают предел `0.999`. Активная внутренняя мода `rho_int=1.0` отмечается отдельно как marginal. Ни production checkpoint, ни кандидаты не продвигались.

Повторная `tools/validate_k.py --noise-seeds 20` проверила S4 без технологического возмущения, но с шумом датчиков: K-gate `[0.47, 0.53]` проходит на пяти изделиях для `none/PID/MPC` (`K=0.5` в детерминированном прогоне), а CNN/RL выходит из полосы на каждом изделии. Измеренная доля шумных S4 выходов у RL составила `12.643–16.571%`; у остальных регуляторов — `0.821–3.393%` в этой выборке. Данные не дают права называть RL принятым.

Предыдущая полная проверка кода: CPU suite — `155 passed, 1 xfailed`; offscreen `check_gui.py` — exit 0, 9 вкладок и проверка контролов смены изделия; `pip check` — без ошибок. Реальный `controller_rl.pt` также выполнен на S4 с непрерывной сменой `shaft → flange` в такте 70 одновременно с PID/MPC: конечность всех массивов подтверждена, максимальные `|u|` RL/PID/MPC составили `0.181/1.000/0.000`. Эти проверки подтверждают программную интеграцию, но не прохождение RL-gates.

Отдельный экспериментальный `controller_rl_u_prev_100.pt` production-файл не заменял. Он проходит только S4 (`max|u|=0.012`), но проваливает S1 (`static=0.0834`, `Ts=100`), S2 (`static=0.0365`, `OS=0.552`) и S3 (`static=0.0669`, `Ts=100`). По пяти изделиям S4 проходит, но частотный gate остаётся `FAIL` на контрольных тактах; для `shaft` активный радиус меняется от `1.030267` на `t=40` до `1.002841` на `t=100`.

**Условие снятия блокировки:** получить checkpoint, который проходит все заданные gates S1–S4 и критерий устойчивости, затем повторить независимую проверку на нескольких зернах, изделиях и сценариях T1–T12. До этого RL-результаты следует показывать как неуспешный эксперимент, а не как достигнутую приемку.

## Переносимость на стресс-профиль (03.12.2026)

Профили `weak_fast_actuators`, `strong_slow_actuators`, `coupled_slow_process` и `joint_high_variation` были объявлены заранее в `tools/scalability_profiles.py`. PID-only screening на design-seeds `20261203–20261205` и 3000 candidate gains выбрал `strong_slow_actuators`: управляющие полномочия `kx/kf/kv/kh/kag` и временные постоянные `Tth/Tf/TR/Tv/Tpl/Tag` увеличены в 2.5 раза. На design-наборе IAE базового PID `16.6306`, retuned PID `8.1313` (отношение `2.045`), медианный относительный сдвиг gains `0.746`. CNN при выборе профиля не загружалась. Полный официальный gate-rate retuned PID — `0/9`, поэтому профиль доказывает необходимость перенастройки, но не доказывает достижимость всего набора требований PID.

Независимая оценка на seed `20261206–20261208` (S1–S4, общие реализации шума) дала следующие средние истинные нормированные IAE по S1–S3:

| Профиль | PID базовый | PID retuned | CNN/RL zero-shot | Полный gate |
|---|---:|---:|---:|---|
| Базовый | 8.3920 | 6.9100 | 12.0204 | все FAIL |
| OOD: жёсткость | 8.3504 | 5.8829 | 12.0837 | все FAIL |
| OOD: совместный сдвиг | 9.2632 | 5.7243 | 12.7586 | все FAIL |
| Стресс: полномочия и инерции ×2.5 | 17.1001 | 5.6903 | 27.3606 | все FAIL |

На stress-профиле CNN/RL ухудшился и относительно базового, и относительно ретюнингованного PID: `S1–S3 Ts=100`, `FA=1.0`, максимум `static=0.101`; S4 `FA=1.0`, `max|u|≈0.945`. Все 32 frozen-time output-pole проверки (4 профиля × 4 такта × 2 ветви) не приняты; для stress-профиля максимум `rho_out≈1.1479`. Текущий `controller_rl.pt` не демонстрирует переносимость; производственные веса не менялись.

Подробные результаты: `docs/SCALABILITY_EXPERIMENT.md`, design report `diagnostics/scalability_profile_design.json`, evaluation report `diagnostics/scalability_results.json`. Итог: цель данного issue не достигнута; нужен новый обучающий протокол на расширенном семействе параметров и отдельная проверка кандидата. Stress-профили остаются синтетическими, не калиброваны по реальному станку и не могут представляться как реальные изделия.

## Расширенное transfer-обучение и отдельный CNN-кандидат (03.12.2026)

- `plant_equations.randomize()` поддерживает диапазоны множителей для конкретных параметров. В активном `config_rl_ode.py` authority ranges расширены до `0.4–1.8`, time constants — до `0.5–1.7`; стресс-профиль ×2.5 остаётся за каждым из этих 11 маргинальных диапазонов.
- Точные S1–S4 acceptance rollout теперь случайно выбирают одно из четырёх обучающих изделий и получают DR-параметры, вместо фиксированного базового вала. `rl_trainer._acceptance_report()` дополнительно проверяет фиксированный in-envelope `transfer_validation`-профиль. Сами официальные gates не менялись.
- Добавлен отдельный `tools/distill_pid_family.py`: для 24 случайных профилей он подбирает PID-экспертов и дистиллирует их в ту же CNN; использовано 36 696 переходов, включая восемь независимых тихих S4-прогонов на профиль. Кандидат сохранён как `controller_rl_pid_distill_candidate.pt`, production `controller_rl.pt` не изменялся.
- На независимых seed `20261206–20261208` стресс-IAE candidate равна `7.3493` против `17.1001` у базового PID, `5.6903` у retuned PID и `27.3606` у прежнего production CNN. Но S1–S4 gates остаются `FAIL`: у candidate S1 `static=0.0222`, `Ts=28.7`, `OS=1.66`, `FA=0.406`; S4 `FA=0.544`, `max|u|=0.384`.
- Все 32 локальные frequency-проверки кандидата провалены; на stress-профиле худший active `rho_out≈1.0347`, point-ветвь marginal/unstable. 20 PPO-итераций ухудшили best validation `J` с `49.99` до `56.11`, оставили `25` acceptance-нарушений; кандидат PPO также не продвигается.
- Deadzone sensitivity (`0.01`, `0.015`, `0.03`) не дала одновременно S1–S4 PASS: при `0.03` стресс-S4 проходит, но disturbed gates не проходят. Эти overrides — только диагностика, конфигурацию проекта и acceptance-пороги ими не меняли.

Итог по текущей задаче: масштабирование теперь проверяется на stress-profile, где коэффициенты PID действительно приходится значительно менять, и обучающая выборка покрывает вариации изделий/параметров. Однако доказать, что CNN после смены номенклатуры возвращает стресс-объект в официально статистически управляемое состояние, пока не удалось. Новый кандидат остаётся экспериментальным артефактом.

## Обновление teacher deadband и tuning (03.12.2026)

- `teacher.py`: применяются длинный gate с подтверждением знака, поканальный fast-trend gate, короткая ветвь release при смене знака команды и поканальный unwind. `M_AVG=3`; deadzone и ограничение `0 <= ki <= 0.3*kp0` сохранены. NumPy/Torch-поведение и FIR-ветви покрыты тестами.
- Активный `tuned/teacher_ode.json` теперь является только constrained baseline; его прежнее `cost_best` удалено как устаревшее. Автоматический tuning пишет отдельный `tuned/teacher_ode_candidate.json` и не подменяет этот baseline или `controller_rl.pt`.
- `tune_teacher.py` оптимизирует официальные S1–S3 `static/Ts/OS/FA`, шумный S4 и выходно-наблюдаемый активный радиус с запасом 0.001; поиск идёт по четырём обучающим профилям. Финальный отчёт независимо проверяет S1–S4 на пяти изделиях и трёх seed. Frequency gate проверяет normal, recovery/unwind и opposite-error MIMO-ветви; поканальный SISO screen — только диагностика, exact hold-ветвь deadzone показывается отдельно.
- Актуальный односидовый прогон constrained teacher при текущем `error-window=32` прошёл только S4 (`max|u|=0.0005`); S1: `static=0.1050`, `Ts=100`, `OS=0.3765`; S2: `static=0.0049`, `Ts=40`, `OS=0.7116`; S3: `static=0.1017`, `Ts=100`, `OS=0.4308`. Для S1–S3 `FA=0`, но переходные/статические gates не пройдены. Худший активный радиус по изделиям `0.99991933` — marginal; hold-ветвь для `new` при `t=40` отдельно показывает `rho_out=1.00007639` (unstable).
- Диагностика того же baseline на `shaft`, seed `11`, показала компромисс окна: при error window 8 — S4 `max|u|=0.0318`, `FA` по S1–S3 `0.10–0.35`; при 16 — S4 `0.0353`, `FA=0.18–0.42`; при 32 — S4 проходит, но S1–S3 не проходят по переходным/статическим gates. Сравнение PID/MPC и все числа одного seed приведены в разделе «Контрольные регуляторы» ниже; это диагностика, не статистическая приемка.
- Штатный поиск `256` кандидатов + `3×128` уточнений (`seed=20261203`) записал только отдельный candidate. Его активный полный MIMO радиус `0.999814` всё ещё выше лимита `0.999`; S1–S4 на 5 изделиях/3 seed в целом `FAIL`. Hold-ветвь `rho_out=1.000076` остаётся отдельной диагностикой. Ни candidate, ни production-веса не приняты; PPO не переобучался, поскольку teacher не прошёл предварительные gates.
- Повторный поиск тем же бюджетом записал `tuned/teacher_ode_teacher_attempt_20261203_full.json`, не заменяя `tuned/teacher_ode.json`. Все S1–S4 на 5 изделиях × 3 seed остались FAIL; S1/shaft/seed 11: `static=0.03566`, `Ts=100`, `OS=0.0510`. MIMO-ветви normal/recovery/opposite имеют `rho_out=0.999725/0.999725/0.999922` при пределе `0.999`; deadzone-hold отдельно `rho_out=1.000076`.
- Дополнительные диагностические sweeps проверили поканальную полярность, быстрый тренд, recovery и S3 pulse/hold schedules. Некоторые комбинации улучшают одну метрику, но не проходят одновременно статику, `Ts`, `OS`, S4 и устойчивость; пороги не менялись.
- Последний полный CPU suite: `155 passed, 1 xfailed`; offscreen `check_gui.py` — exit 0, все 9 вкладок/контроллеров проверены; `pip check` — без ошибок. Эти проверки подтверждают код и GUI, но не снимают FAIL учителя.
- Актуальное сравнение Teacher/PID/MPC/RL на `shaft`, seed `11`, сценариях S1–S4 и общих gates. Teacher/PID/MPC запущены `tools/sweep_teacher_acceptance.py --scales 1 --compare-baselines`; RL запущен `tools.validate_graphs` с тем же изделием и сценарием. Это диагностический единосидовый прогон, не статистическая приёмка:

| Регулятор | Сценарий | `static` | `Ts` | `OS` | `FA` / `max|u|` | Gate |
|---|---|---:|---:|---:|---:|---|
| Teacher | S1 | 0.1050 | 100 | 0.3765 | 0.0000 | FAIL |
| Teacher | S2 | 0.0049 | 40 | 0.7116 | 0.0000 | FAIL |
| Teacher | S3 | 0.1017 | 100 | 0.4308 | 0.0000 | FAIL |
| Teacher | S4 | — | — | — | `max|u|=0.0005` | PASS |
| PID | S1 | 0.0183 | 37 | 0.6195 | 0.0000 | FAIL |
| PID | S2 | 0.0027 | 35 | 0.8077 | 0.0667 | FAIL |
| PID | S3 | 0.0198 | 72 | 0.1538 | 0.0667 | FAIL |
| PID | S4 | — | — | — | `max|u|=0.2230` | FAIL |
| MPC | S1 | 0.1342 | 100 | 0.0000 | 0.0000 | FAIL |
| MPC | S2 | 0.0025 | 15 | 0.7407 | 0.0000 | FAIL |
| MPC | S3 | 0.0050 | 25 | 0.3316 | 0.0000 | FAIL |
| MPC | S4 | — | — | — | `max|u|=0.0000` | PASS |
| CNN/RL | S1 | 0.0292 | 63 | 1.0000 | 1.0000 | FAIL |
| CNN/RL | S2 | 0.0385 | 100 | 1.0000 | 1.0000 | FAIL |
| CNN/RL | S3 | 0.0554 | 100 | 0.5890 | 1.0000 | FAIL |
| CNN/RL | S4 | — | — | — | `max|u|=0.2130` | FAIL |

Это диагностическое сравнение одного seed; оно не доказывает статистическую приемку. Ни один контроллер не проходит полный набор gates, и изменение весов/штрафов само по себе этого не исправило. У CNN/RL дополнительно провалена тихая S4; production-checkpoint и официальные лимиты не изменялись.

## Повторная попытка настройки teacher (03.12.2026)

- Для устранения установленных режимов x8 и x1 добавлены явная направленность x8, поканальные fast-trend gates, короткая ветвь release при смене знака ошибки и поканальный unwind. Тренер, NumPy-tuner и MIMO-FIR используют одинаковую политику; новые ветви покрыты тестами NumPy/Torch.
- Шумовой S4 выявил, что быстрый gate на всех каналах создаёт ложные команды; конфигурация ограничивает раннюю ветвь каналами x1/x4/x6/x8. При этом S1 ещё не достигает временного/переходного gate; для `shaft` в одном диагностическом sweep с сохранённым S4 были `Ts=43`, `OS=0.194`, что всё ещё выше лимитов `20` и `0.10`.
- Полный поиск `tune_teacher.py` (`256` кандидатов, `3×128` уточнений, seed `20261203`) записал только `tuned/teacher_ode_teacher_attempt_20261203_full.json`. Кандидат не принят: сценарный набор S1–S4 провалился на пяти изделиях и трёх seed; в частности S1/shaft/seed 11 имеет `static=0.03566`, `Ts=100`, `OS=0.0510`.
- Частотные ветви кандидата также FAIL при требуемом `rho_out < 0.999`: normal `0.999725`, recovery/unwind `0.999725`, opposite-error `0.999922`; точная deadzone-hold ветвь отдельно остаётся unstable (`rho_out=1.000076`). Поканальный SISO screen — только диагностический, не подменяет MIMO acceptance.
- `tuned/teacher_ode.json`, production `controller_rl.pt` и прочие checkpoint-файлы не заменялись. Свежий JSON — отдельный диагностический артефакт, его нельзя использовать как принятые веса/коэффициенты.
- **Итог:** требование «teacher проходит приёмку» не выполнено. Численные пороги и ветви стабильности не ослаблялись; без PASS по S1–S4 и MIMO нельзя запускать PPO distillation как будто учитель уже принят.

- Финальная проверка на CPU: `pytest -q` — `141 passed, 1 xfailed`; единственный `xfail` — ожидаемая проверка непрошедшего production checkpoint. Offscreen `check_gui.py` завершился с кодом 0, проверил 9 компонентов; `pip check` — `No broken requirements found`.

## Историческая диагностика контрольных регуляторов и deadzone (02.12.2026)

Однократный воспроизводимый прогон на изделии `shaft`, seed `11`, сопоставил учителя, настроенный PID и MPC с теми же физическими S1–S4 и функцией `gate()` из `tools/validate_graphs.py`. Это диагностическое сравнение на одном seed, а не статистическая приемка.

| Регулятор | Сценарий | static | `Ts` | `OS` | `FA` / `max|u|` | Gate |
|---|---|---:|---:|---:|---:|---|
| Teacher, deadzone 0.015 | S1 | 0.0247 | 100 | 0.4782 | FA 0.0000 | FAIL |
| Teacher, deadzone 0.015 | S2 | 0.0212 | 52 | 0.7705 | FA 0.0000 | FAIL |
| Teacher, deadzone 0.015 | S3 | 0.0462 | 100 | 0.5590 | FA 0.0000 | FAIL |
| Teacher, deadzone 0.015 | S4 | — | — | — | max|u| 0.0060 | PASS |
| PID | S1 | 0.0183 | 37 | 0.5489 | FA 0.0000 | FAIL |
| PID | S2 | 0.0027 | 35 | 0.8023 | FA 0.0667 | FAIL |
| PID | S3 | 0.0198 | 72 | 0.2308 | FA 0.0667 | FAIL |
| PID | S4 | — | — | — | max|u| 0.2230 | FAIL |
| MPC | S1 | 0.1342 | 100 | 0.0000 | FA 0.0000 | FAIL |
| MPC | S2 | 0.0025 | 15 | 0.7295 | FA 0.0000 | FAIL |
| MPC | S3 | 0.0050 | 25 | 0.4908 | FA 0.0000 | FAIL |
| MPC | S4 | — | — | — | max|u| 0.0000 | PASS |

Проверка teacher с тем же seed и `DEADZONE_DU=0` дала S1 `static=0.0288`, `FA=0.9833`; S2 `static=0.0363`, `FA=0.9667`; S3 `static=0.0436`, `FA=0.9833`; S4 `max|u|=0.3080`. Следовательно, нулевая deadzone не устраняет провал и разрушает подавление ложных срабатываний. У CNN checkpoint `controller_rl_u_prev_100.pt` нулевая deadzone также ухудшила S1 до `static=0.1525`, дала `FA=1.0` и `S4 max|u|=0.0927`; при штатной deadzone 0.015 S4 проходил, но S1–S3 всё равно не проходили.

Sweep усиления teacher с deadzone 0.015 также не нашёл общего решения: при scale 2 S1 прошёл только статический лимит (`0.0083`), но `Ts=100`, `OS=0.6211`, S2/S3/FA и частотный радиус (`rho_out=1.108377`) провалились. Локальная матрица достижимости имеет ранг 8 на тактах 40/70/100, поэтому эти наблюдения не указывают на полностью недоступный привод; они подтверждают, что простое изменение общей deadzone или масштаба усиления не даёт принятого регулятора.

**Решение:** `DEADZONE_DU=0.015` и официальные пороги оставлены без изменения. Ни teacher, PID, MPC, ни имеющиеся CNN checkpoint не являются принятым эталоном по полному набору gates; новые веса не обучались и production checkpoint не заменялся.

Проверка point-ветви для `controller_rl_u_prev_100.pt`, `shaft`, `t=40` подтвердила структурную причину: `max|FIR_point|=0`, `max|du/du_prev|=0`, поэтому команда в окрестности `feature=0` удерживается deadzone. Из 24 выходно-наблюдаемых полюсов 10 равны 1, ещё два равны `1.00002741` и `1.00004928`; внутренние скрытые моды устойчивы (`rho_int=0.51346366`). Матрица самого объекта имеет те же два полюса больше 1 на этом такте. Следовательно, точечная ветвь не может получить стабильный output-gate при текущем контроллере и модели; считать эти выходные моды внутренними и выкидывать из gate было бы некорректно. CLI и GUI теперь явно называют deadzone-hold причину, при этом marginal/unstable остаётся FAIL.

Добавлена регрессия `test_deadzone_hold_branch_keeps_output_observable_unit_command_mode`: она подтверждает единичный выходно-наблюдаемый полюс hold-режима и отказ приёмки. Тест статуса GUI проверяет объяснение deadzone; он не ослабляет численный критерий.

## Повторная полная приемка на пяти изделиях (02.12.2026)

Production `controller_rl.pt`: `tools/validate_graphs.py --no-png --keys shaft,flange,housing,axis,new --scen S1,S2,S3,S4` завершился кодом 1 (`OVERALL: FAIL`), 20/20 строк FAIL. S1: `static=0.0543` на всех изделиях, `Ts=100`, `OS=0.315–0.324`, `FA=0.5`; S2: `static=0.0093–0.0242`, `Ts=20–78`, `OS=0.570–0.590`, `FA=0.317`; S3: `static=0.0249–0.0576`, `Ts=79–100`, `OS=0.885–0.915`, `FA=0.5`; S4 `max|u|=0.028` на всех изделиях.

Отдельный `controller_rl_u_prev_100.pt`: S4 PASS на 5/5 (`max|u|=0.012`), но все 15 строк S1–S3 FAIL. Диапазоны по изделиям: S1 `static=0.0821–0.0860`, `Ts=100`; S2 `static=0.0364–0.0365`, `Ts=17–47`, `OS=0.551–0.599`; S3 `static=0.0342–0.0832`, `Ts=86–100`, `OS=0.345–0.489`. На всех пяти изделиях его point- и active-frequency gates тоже FAIL: point `rho_out=1.000006–1.000076`, active `rho_out=1.001471–1.030267`. Ни production, ни этот кандидат не продвинут.

## Проверки кода, выполненные 02.12.2026

- Полный CPU suite (финальный повтор после правок): `134 passed, 1 xfailed` за `37.39 s`. Единственный `xfail` — исполняемый тест полной приемки production checkpoint; это ожидаемое документированное FAIL, не пропуск проверки.
- Точечные регрессии deadzone hold-mode, production acceptance и GUI verdict: `2 passed, 1 xfailed`.
- Offscreen `check_gui.py`: exit 0, все 9 вкладок/компонентов успешно проверены.
- `pip check`: `No broken requirements found`.
- `tools/validate_k.py --noise-seeds 20`: безшумный gate прошёл все 20 сочетаний изделий/режимов с `K=0.5`; шумная доля выходов S4 `1.071–3.893%` (статистика этой выборки, не гарантия).
- Автовыбор устройства здесь — CPU; CUDA недоступна, поэтому CUDA runtime не подтверждён.

## Проверки, выполненные 28.11.2026

- `python -m pytest -q`: **133 passed**.
- `check_gui.py` в offscreen-режиме: exit 0; проверены 9 вкладок, пять изделий, печные сценарии, Nyquist zoom, список и переключение частотных тактов, а также статусы всех трёх частотных вкладок.
- `python -m pip check`: **No broken requirements found**.
- `tools/validate_k.py` с 20 шумовыми повторами: без шума `K=0.5` на всех 140 тактах для всех пяти изделий в режимах `none/PID/MPC/CNN-RL`; gate `[0.47, 0.53]` пройден. В шумных прогонах измеренная доля выходов составила 1.071–3.893%, p99 абсолютной ошибки `K` — до 0.043097; это статистика конкретной выборки, не гарантия для неограниченного гауссового шума.
- `tools\validate_graphs.py --no-png --keys shaft --scen S1,S2,S3,S4 --weights controller_rl.pt`: **OVERALL: FAIL**; результаты указаны выше. Ошибка не обходилась изменением порогов, production checkpoint не заменялся.
- `tools\validate_graphs.py --no-png --keys shaft,flange,housing,axis,new --scen S4 --weights controller_rl_u_prev_100.pt`: S4 прошёл на всех пяти изделиях, но частотный gate провален на всех изделиях и фазовых тактах.
- Настройки PID для четырёх небазовых изделий настроены один раз и сохранены в `tuned/pid_ode_profiles.json`; повторное чтение и независимость профилей покрыты тестом.

## Инвентаризация архива и checkpoint-файлов (02.12.2026)

| Набор | Размер / состав | Статус |
|---|---|---|
| `NIR.zip` | 51,343,645 байт; 340 записей, включая 41 `.pt` и 140 `.pyc` в `__pycache__` | Проверено по архивному перечню; артефактов старого поиска архитектуры не найдено. Архив не изменялся. |
| Checkpoints в корне | 40 файлов `controller_rl*.pt`, суммарно 50,076,870 байт | Пользовательские обучающие артефакты сохранены, массовая очистка не выполнялась. |
| `controller_rl.pt` | Production checkpoint | S1–S4 и частотные gates: FAIL; подробные результаты в разделах выше. |
| `controller_rl_u_prev_100.pt` | Отдельный экспериментальный checkpoint | S4 проходит, S1–S3 и frozen-time частотные gates — FAIL. |
| Остальные checkpoints | Иные кандидаты/снимки обучения | Для каждого нет подтверждённой полной таблицы S1–S4 + частотных результатов в доступном актуальном протоколе; считаются неоценёнными, не приписывать им PASS. |

Итоговый технический отчёт — этот файл. Исторические `AUDIT.md`, `WORK_REPORT.md` и `GRAPH_MEMO.md` перемещены в `docs/archive/`; короткие redirect-страницы сохранены на прежних путях для обратных ссылок. `docs/work.md` оставлен как вход `split_docs.py`. Перед удалением checkpoint-файлов или перестройкой ZIP нужен отдельный выбор сохраняемых экспериментальных результатов.

## Предыдущие проверки, выполненные 27.11.2026

- `python -m pytest -q`: **112 passed**.
- `check_gui.py` в offscreen-режиме: успешно; найдено 9 вкладок, сценарии T1–T12 и номенклатура доступны.
- `tools/feasibility_bounds.py`: завершился успешно; на тактах 40, 70 и 100 локальная матрица отклика имеет полный ранг 8 для проверенных изделий; на такте 0 ранг 7, поскольку часть процессов/приводов еще не активна.
- `python -m pip check`: ошибок зависимостей нет.
- `tune_pid.py --help` и короткий изолированный запуск с 8 кандидатами: успешно; итоговый JSON записан во временный файл, затем удален. Существующий `tuned/pid_ode.json` не перезаписывался.
- Runtime: PyTorch `2.15.0+cpu`, `torch.cuda.is_available() == False`; `NIR_DEVICE=auto` выбрал `cpu`.
- Формальная приемка `controller_rl.pt`: **FAIL**, результаты приведены выше.

## Повторяемая проверка в PowerShell

Из корня проекта в активированном окружении:

```powershell
$env:NIR_DEVICE = 'auto'
.\.venv-test\Scripts\python.exe -m pip check
.\.venv-test\Scripts\python.exe -m pytest -q
$env:QT_QPA_PLATFORM = 'offscreen'
.\.venv-test\Scripts\python.exe check_gui.py
.\.venv-test\Scripts\python.exe tools\validate_k.py --noise-seeds 20
.\.venv-test\Scripts\python.exe tools\feasibility_bounds.py
.\.venv-test\Scripts\python.exe tools\validate_graphs.py --no-png --keys shaft --scen S1,S2,S3,S4 --weights controller_rl.pt
.\.venv-test\Scripts\python.exe run_gui.py
```

Команда приемки RL возвращает ненулевой код при текущем checkpoint — это ожидаемый результат и не должно обходиться ослаблением порогов. На CUDA-машине перед запуском задайте `$env:NIR_DEVICE = 'auto'` либо явно `cuda`; сначала подтвердите `torch.cuda.is_available()`.

## Актуальный пятистратегийный baseline (03.12.2026)

После предыдущих отчётов выполнен новый парный запуск: 8 цифровых профилей (5 изделий и 3 OOD/stress), S1–S4, 3 общих seed и 5 регуляторов — 480 прогонов, 96 шумовых групп. В каждой группе совпадение шумовых реализаций проверено хешами. Добавлены фиксированный Teacher и MPC с точной моделью профиля; PID retune имеет 384 кандидата на профиль.

| Профиль | Teacher IAE | PID base IAE | PID retuned IAE | MPC IAE | CNN/RL IAE | Полный gate |
|---|---:|---:|---:|---:|---:|---|
| Базовый вал | 12.0183 | 8.3920 | 6.9100 | 9.3752 | 12.0204 | все FAIL |
| Фланец | 11.4087 | 8.5379 | 5.8995 | 9.5980 | 12.1019 | все FAIL |
| Корпус | 11.1696 | 8.4277 | 6.0062 | 9.0826 | 11.8090 | все FAIL |
| Ось | 11.7661 | 8.3956 | 5.7051 | 9.1601 | 11.8602 | все FAIL |
| Новая номенклатура | 12.1767 | 8.8414 | 6.3088 | 9.3349 | 12.1774 | все FAIL |
| OOD: жёсткость | 11.8352 | 8.3504 | 8.9213 | 9.3671 | 12.0837 | все FAIL |
| OOD: совместный сдвиг | 13.4617 | 9.2632 | 5.9622 | 8.9762 | 14.7381 | все FAIL |
| Stress ×2.5 | 11.5694 | 17.1001 | 6.6954 | 8.0794 | 27.3606 | все FAIL |

IAE — среднее истинное нормированное отклонение по S1–S3, S4 в неё не включён. На stress-профиле базовый PID существенно ухудшается относительно retuned PID, но CNN/RL zero-shot хуже даже базового PID: заявленная цель масштабирования не достигнута. Ни один полный S1–S4 gate не стал PASS; это не доказывает недостижимость порогов, а фиксирует отсутствие принятого регулятора в данном наборе. Имеющаяся модель по-прежнему не откалибрована: список реальных паспортных/измерительных источников пуст, и выводы относятся только к цифровому прототипу.

Фактическая среда: Python `3.13.5`, NumPy `2.5.4`, PyTorch `2.15.0+cpu`, CPU; CUDA недоступна. SHA-256 production `controller_rl.pt`: `dc5992a20417295576046e8b46daeb4a3261279c508b8403a2ba00628560dfc2`. Отчёт запуска с seed, SHA-256 шума/checkpoint, средой и всеми метриками: `diagnostics/scalability_baselines.json`. В этой конкретной проверке использовался `--no-frequency`, поэтому таблица не является частотной приёмкой. Production `controller_rl.pt` и acceptance-пороги не менялись.

## Классический критерий Михайлова

Добавлена отдельная вкладка «Михайлов»; существующая вкладка `det(I+L)` остаётся честно обозначенным обобщённым Найквистом. Для полной локальной замкнутой матрицы с FIR-историей и предыдущей командой вычисляется дискретный спектр, затем применяется билинейное отображение `s=(z−1)/(z+1)`, которое переводит устойчивую единичную окружность `z` в левую полуплоскость. Из преобразованных полюсов строится вещественный характеристический полином; GUI показывает годограф активной ветви и точной рабочей точки deadzone, фазовый ход, число LHP/RHP и boundary roots. CLI `tools/validate_graphs.py` сообщает те же два численных результата.

Проверены искусственные системы с известными полюсами `z=0.5`, `z=1`, `z=1.2` и `z=−1`: устойчивая, граничная и неустойчивая классификации совпадают с полюсами; фазовый прирост совпадает с формулой для систем без граничных полюсов; случай `z=−1` корректно сообщается как граница отображения на бесконечности. `pytest` и offscreen `check_gui.py` проходят. Для production checkpoint CLI (`shaft`, `S4`) завершился ожидаемым `OVERALL: FAIL`: при `t=85/100` active-ветвь имеет `rho_full≈1.07377` и статус `unstable`; point-ветвь тоже неустойчива, а несколько полюсов на единичной окружности означают, что фазовый критерий в этой точке не определён (кривая проходит через ноль). Приёмочные пороги не менялись.

Это критерий полной замороженной линейной модели выбранного operating point. Он не доказывает глобальную устойчивость нелинейного объекта, не описывает переключение deadzone/насыщения и не отменяет отдельную выходную классификацию: внутренние нейтральные моды выводятся отдельно.

## Статистический K-gate и переходы номенклатуры (03.12.2026)

До полного запуска зафиксировано: S4-событие — хотя бы один **raw измеренный** `K(t)` вне неизменной полосы `[0.47, 0.53]` за 140 тактов; gate — верхняя односторонняя 95%-я Wilson-граница доли эпизодов `≤5%`. Raw-порог и событие сохранены по решению пользователя; сглаживание не вводилось. Дополнительно отдельно считаются `K_true` процесса (из `Y_TRUE`) и измеренный `K` (с шумом датчика). Выполнено по 1000 независимых S4 seed для каждого из пяти изделий и четырёх режимов; шумовая реализация парная для `none/PID/MPC/CNN-RL` внутри изделия.

| Изделие | Raw K exits: none | PID | MPC | CNN/RL | Истинный K exits CNN/RL | Безшумный CNN K range |
|---|---:|---:|---:|---:|---:|---|
| Вал | 76.8% (UCB 78.9%) | 89.0% (90.5%) | 76.8% (78.9%) | 99.9% (100.0%) | 94.6% (95.7%) | 0.4577–0.5362 |
| Фланец | 75.1% (77.3%) | 85.7% (87.4%) | 75.1% (77.3%) | 100.0% (100.0%) | 92.9% (94.1%) | 0.4469–0.5411 |
| Корпус | 75.7% (77.9%) | 88.1% (89.7%) | 75.8% (78.0%) | 99.9% (100.0%) | 89.7% (91.2%) | 0.4583–0.5273 |
| Ось | 76.6% (78.7%) | 88.1% (89.7%) | 76.6% (78.7%) | 100.0% (100.0%) | 92.8% (94.0%) | 0.4566–0.5322 |
| Новая | 76.5% (78.6%) | 88.5% (90.1%) | 76.5% (78.6%) | 100.0% (100.0%) | 95.0% (96.0%) | 0.4567–0.5346 |

UCB — верхняя односторонняя 95%-я Wilson-граница. Ни один raw-measured `K` gate не прошёл, включая отсутствие регулятора и MPC; шумовой датчик сам вызывает одиночные выходы в большинстве 140-тактовых эпизодов. Для `none` и MPC при этом истинный `K` в S4 ни разу не выходил из полосы (UCB 0.27%), поэтому сырые измеренные выбросы нельзя трактовать как доказательство неустойчивости физического процесса. Безшумный production CNN также не прошёл истинный K-gate на всех пяти изделиях. Полный JSON содержит абсолютные seed, sample counts, raw/true метрики и интервалы: `diagnostics/k_acceptance.json`.

Для непрерывной смены моделировался `shaft → flange/housing/axis/new` на такте 70 при S1 и S3, по 100 парных seed и тому же шуму для PID, MPC и frozen CNN/RL. Восстановление определено заранее как все восемь **истинных** выходов в `±DELTA` минимум 9 последовательных тактов с сохранением в полосе до конца эпизода; дополнительно проверены true/raw `K` после смены и насыщение команд. CNN/RL восстановился в `0/100` эпизодов для всех восьми пар target/scenario; ни один переход CNN не прошёл совместный 5%-й Wilson-gate. Для PID/MPC результат также не универсален: PID восстановил `0–1/100` в S1 и `48–59/100` в S3 в зависимости от целевого изделия; MPC восстановил `100/100` на `shaft→flange/S3`, но `0/100` на всех S1-переходах. Это расчётный цифровой результат, не подтверждение производственного поведения.

Запуск с исходным строгим raw gate:

```powershell
$env:NIR_DEVICE = 'cpu'
.\.venv-test\Scripts\python.exe tools\validate_k.py --noise-seeds 1000 --switch-seeds 100 --seed 62000 --noise-scale 1.0 --weights controller_rl.pt --output diagnostics\k_acceptance.json
```

Команда корректно завершилась `overall=FAIL` (exit code 1) и создала отчёт; это результат модели/постановки, а не ошибка выполнения. Критерий и диапазон не смягчались. Raw K gate при текущей амплитуде датчикового шума отвергает и reference-регуляторы, поэтому для инженерного принятия этого статистического требования потребуется отдельное согласованное решение о фильтрации/измерительном тракте; текущий отчёт намеренно не скрывает это ограничение.

## Validation-selected zero-shot candidate и итог Step 4

Отдельный frozen candidate `controller_rl_step4_cv_candidate.pt` обучен на 24 профилях (seed `83000`) и выбран по независимой validation-выборке из 8 профилей (seed `283000`): selected epoch `25/33`, validation loss `0.56505`. Метаданные checkpoint фиксируют раздельные SHA-256 train/validation наборов; тестовые T1–T12, OOD и stress профили не использовались для обучения/выбора. Оценка выполнена на трёх новых seed (`20261206–20261208`) для S1–S4 и T1–T12, пяти стратегий и восьми профилей: 384 парных групп.

Zero-shot CNN снизил IAE относительно базового PID на stress-профиле (`7.7763` против `17.1001`), но хуже retuned PID (`6.6954`) и провалил все официальные S1–S4 gates. На номенклатуре средняя истинная IAE составила `6.3114` (вал), `6.3885` (фланец), `6.2693` (корпус), `5.9777` (ось), `6.2535` (новая); ни одно число не заменяет сценарные gates. T1–T12 выведены отдельно как описательные прогоны, без выдуманных порогов. PPO fine-tune из кандидата ухудшил IAE до `12.3743` на base и `10.7334` на stress, gates также FAIL. Непринятые веса не продвигаются.

Отчёт повторной оценки: `diagnostics/scalability_step4_cv_candidate_verified.json`; PPO fine-tune: `diagnostics/scalability_step4_cv_ppo_candidate_full.json`. Checkpoint hash кандидата `0e0e0abc68d346edfc8cf21918cf1733e713a805c0ae743af32a7bd521c5cc40`; production `controller_rl.pt` остаётся отдельным и не изменён. Итог этапа: качественная цель zero-shot масштабирования **не достигнута**, поэтому Step 4 — диагностический FAIL, не приёмка.

## Итоговая проверка этапа и остаточные ограничения

- Последний полный CPU suite: `190 passed, 1 xfailed`; `check_gui.py` завершился успешно и подтвердил 10 вкладок, включая отдельный Михайлов и generalized Nyquist. `pip check` сообщил `No broken requirements found`; `git diff --check` прошёл, остались только предупреждения Git о нормализации LF/CRLF.
- Повторная `validate_graphs.py` на пяти изделиях и S1–S4 дала `20/20 FAIL` как для production, так и для CV-кандидата. У production S1 на базовом валу: `static=0.0292`, `Ts=63`, `OS=1.000`, `FA=1.000`; S4 `max|u|=0.213`. У CV-кандидата S1: `static=0.0548`, `Ts=100`, `OS=2.857`, `FA=0.050`; S4 `max|u|=0.154`. Частотный output/full-state gate также FAIL на проверенных изделиях и тактах.
- Последняя full-scale raw-K проверка production записана в `diagnostics/k_acceptance.json`; для CV-кандидата — `diagnostics/k_acceptance_step4_cv_candidate.json`. CV-кандидат сохраняет безшумный reference `K` в полосе на всех изделиях; истинный noisy `K` выходил в `1.6–2.7%` эпизодов, но raw измеренный `K` — в `85.5–87.9%`, так что заранее установленный raw gate с UCB95≤5% не пройден. После смены CV-кандидат восстановился в `0–24/100` эпизодов для восьми S1/S3 target-переходов; production — `0/100` во всех восьми.
- Production T1–T12 сравнение сохранено в `diagnostics/scalability_production_final.json`; candidate — в `diagnostics/scalability_step4_cv_candidate_verified.json`. Оба JSON включают парность шумовых hash, конфигурацию, seeds и версии. Дополнительная `tools/feasibility_bounds.py` показала полный ранг выходной карты на тактах 40/70/100 и минимальное сингулярное число `0.07024–0.2228`; это доказывает локальную мгновенную управляемость выходов в этих точках, но не динамическую выполнимость совокупных временных и шумовых gates.
- В этой среде Python `3.13.5`, PyTorch `2.15.0+cpu`; CUDA устройств/исполнения нет, поэтому реальный CUDA smoke — **not run**. Паспортные/измерительные данные оборудования не предоставлены; модель остаётся некалиброванным расчётным цифровым прототипом. Inspection service PyCharm завершился timeout, но полный pytest, GUI smoke и команды приёмки были выполнены напрямую.

Production weights не изменялись. Полная инженерная цель — принятый zero-shot CNN, статистически допустимый raw-K и восстановление после смены — всё ещё FAIL; программная интеграция и воспроизводимый протокол реализованы, но проект нельзя представлять как успешно принятый регулятор или верифицированный реальный digital twin.