# Поправка A2: имитационный residual-старт и PPO

**Статус:** зафиксировано автором до запуска; подтверждение научного руководителя ожидается. Не является согласованием кафедры или разрешением на реальные испытания.

**Дата фиксации:** 2026-12-05
CODE_COMMIT: 813a4887438a4d886670d576a696baac98baa2d2
VALIDATION_SCREEN_CODE_COMMIT: 28b239678fff72b6609749ec3f6a10efae0ebf17
VALIDATION_SCREEN_SHA256: 4cf8f92351c0507ef049a10f8e305ee9b01cf3666e1328dcc7d0be55c335a0c4
VALIDATION_SCREEN_SEED: 61400000
PID_RETUNE_SEED: 38400000
**Oracle-cap report SHA-256:** 9e6f8ecc6cfe3e2f438c200d6c75aac2b6dc6905c388690dea24a9fddaad481b
**Cap-sweep summary:** `docs/STAGE4_ORACLE_CAP_SWEEP.md`
**Prerequisite result:** the largest output-rho-qualified cap is `4×` (`residual amplitude=0.40`, pre-alpha; `local gain=1.00`, `alpha=0.25`). At that cap the validation command-matching oracle has median S1–S3 gap closure `0.8365` (family-stratified 95% CI `[0.7885, 0.9587]`); this is a bounded counterfactual, not a global attainability proof.

## Причина поправки

В A1 evaluator применял residual в масштабе, отличном от PPO. Более ранние результаты и checkpoint selection до исправления масштаба не используются как количественное доказательство; A1 — единственный ранее записанный run с согласованным масштабом, и он не прошёл validation H2. Повторный sizing oracle показал запас выше `q_min` при заранее определённом output-rho условии, поэтому разрешён ровно один новый протокольный вариант. Результаты A1 сохраняются без переписывания.

## Неизменные гипотезы и gates

- Сначала H1 на контрольных профилях: верхняя граница парного 95% ДИ отношения `IAE_hybrid / IAE_PID_shaft ≤ 1.05`, парной разности `FA_hybrid − FA_PID_shaft ≤ 0.01` и хвостовой статики `static_hybrid − static_PID_shaft ≤ 0.005`. Исход каждого сравнения: неинфериорен / инфериорен / неопределённо.
- Только после H1 проверяется H2 на новых validation-профилях: по каждому S1/S2/S3 нижняя односторонняя 95% bootstrap-граница gap closure строго выше нуля; медиана трёх семейных gap closure не ниже `q_min=0.30`.
- Gap closure — отношение средних IAE, `(mean(IAE_fixed_PID) − mean(IAE_hybrid)) / (mean(IAE_fixed_PID) − mean(IAE_retuned_PID))`; знаменатель и eligibility определяются только PID-эталонами. Профиль входит в семейный расчёт только если retuned PID улучшает fixed PID минимум на 10% IAE.
- Парный bootstrap повторно выбирает профили-кластеры, затем парные seed внутри профиля; 5 000 реплик. Требуется минимум 8 PID-only eligible profile clusters в каждом семействе S1–S3. При меньшем числе итог H2 — неопределённый/не пройден, а не PASS.
- Абсолютные gates `static/Ts/OS/FA`, физическая полоса и официальный raw-`K` gate не меняются; публикуются отдельно. EWMA остаётся shadow/report-only, пока нет внешнего согласования.
- Контрольные и финальные CNN outcomes не используются для настройки. Они открываются ровно один раз после выбора замороженного кандидата, прошедшего validation H2 и локальный stability gate; при отсутствии такого кандидата не открываются.

## A2 fixed budget и data discipline

- Архитектура — только channel CNN residual; A2 не меняет и не дообучает `controller_rl.pt`. Используется новая zero-output-head инициализация, без checkpoint warm start.
- До PPO: 20 эпох supervised imitation по ограниченной разнице команд `PID_retuned − PID_shaft_fixed`, рассчитанной только на 8 train-профилях и S1–S4, по окну наблюдений; 6 шумовых повторов на профиль/сценарий; retuned PID использует 128 заранее заданных кандидатов на train-профиль.
- Затем максимум два фиксированных запуска с seeds `9200001`, `9200002`; каждый — 20 PPO updates, validation каждые 5 updates, CPU/GPU автоматически выбирается текущим runtime. Используется одинаковый config/budget; остановка каждого запуска после update 20.
- Residual caps фиксированы по oracle-only sweep: `RESIDUAL_MAX=0.40`, `LOCAL_GAIN_LIMIT=1.00`, `alpha=0.25`, то есть абсолютная поправка к команде ограничена `0.10`. Jacobian limiter применяется одинаковым общим helper в imitation, PPO rollout, policy evaluation и benchmark.
- Checkpoint выбирается только среди update 5/10/15/20 по новой validation H2 и stability; если H2 не достигнут к update 20 ни в одном из двух запусков — отрицательный исход, остановка без control/final. Поздняя настройка/дополнительные попытки запрещены этой поправкой.
- Validation — 16 детерминированных синтетических профилей с параметрической экстраполяцией `1.8–2.2`, каждый с 40 парными seed на S1–S4. Эти значения не являются данными оборудования. Frozen PID-only screen хранит 128-candidate matched-PID gains; CNN weights не загружались. Screen seeds `61400000`, retune seed base `38400000`; предыдущие pilot screens на иных seed не используются.
- Модельный stability gate сравнивает output-visible frozen-time `rho_hybrid ≤ rho_PID + 0.005` на продуктах и тактах `40/70/85/100`; внутренние моды публикуются отдельно, и любая скрытая неустойчивая мода блокирует PASS. Реальный CNN также обязан иметь малый gain product `≤0.5`; stateful PID-difference oracle small-gain не переносится на CNN.
- Сохраняются protocol/code/screen hashes, seeds, profile fingerprints, residual caps, imitation loss, validation-метрики и SHA-256 каждого checkpoint. Ошибки, пропуски и отрицательные исходы не удаляются.

## Решение и пределы интерпретации

- H1 не пройден: гибрид отвергается по контролю.
- H1 пройден, H2 не пройден: полезность residual-CNN для этой цифровой модели не доказана.
- H1 и H2 пройдены: перенос в этом синтетическом цифровом двойнике подтверждён только в пределах заданных профилей; реальное оборудование остаётся не проверенным.
- Доказательство одной команды-оракула не утверждает глобальную недостижимость или оптимальность. Пересмотр caps, `q_min`, margin, seed или screening после просмотра A2 outcomes запрещён без новой датированной поправки.
- Финальные профили остаются закрытыми, если validation-кандидата нет. Ни software PASS, ни успешная симуляция не означают готовность к реальному заводу; CUDA hardware проверяется отдельно.

Файл фиксируется отдельным commit, помеченным тегом `prereg-A2`, до обучения. Runner откажется начинать обучение без этого тега, совпадающего code commit и точного hash замороженного PID-only screen.