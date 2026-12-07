# Краткая справка научному руководителю

**НИР: масштабирование регулятора при смене цифровой номенклатуры**

**Состояние на 07.12.2026 — авторский отчёт; согласование руководителя ожидается.**

## Цель

Проверить, может ли один регулятор сохранять качество при переносе между изделиями цифрового технологического участка. Практическая гипотеза: CNN-поправка к PID с базовыми коэффициентами помогает на изделиях, где базовый PID уступает перенастроенному PID, и не вредит на контрольных режимах. Успех не определялся как «CNN обязательно лучше всех PID/MPC»; отрицательный результат допустим.

## Что создано и проверено

- Пакетный синтетический двойник точения, фрезерования, печи и закалки: 17 состояний, 8 выходов, временное задание; GUI, PID/MPC/RLS baselines, динамический `K` с МАИ и локальные частотные вкладки.
- На жёстких синтетических профилях fixed PID уступил retuned PID по средней S1–S3 IAE в `2.17–3.96×`; это создаёт challenge, но не означает, что процесс проходит статистический контроль.
- Validation RLS-PID закрыл `0.395–0.449` IAE-разрыва по S1–S3, выше предложенного `q_min=0.30`; на жёстких development-профилях closure лишь `0.024–0.096`. CNN A3 на validation дала семейные closure `−0.9348 / +0.0209 / −1.4524`; H2 валидно не пройден.
- Для H3 проверены реальные profile-specific retuned gains и convex blends на 12 development-профилях, S1–S4 и шести парных seeds. Ни один tested-вариант не прошёл IAE/FA/divergence в совокупности: divergence `0`, но точные H3 targets провалили FA в `5/48` ячеек; rate-limited schedule — IAE в `1/48`, FA в `10/48`. Все 50 исходных углов также провалили FA, поэтому результат не объясняется только экстремальностью corners.
- **H4 B2 sanity:** baseline-only family qualification level 0 прошла на fresh seeds (`fixed/expert IAE=48.148/20.413`, ratio lower 95% bound `2.141`, divergence `0/120`). Privileged single-profile overfit на 20 новых sensor seeds дал closure `−1.373` (`numerator=−29.437`, `denominator=21.446`), defined `FAIL`; family/DAgger не запускались по stop rule. Level 1/2, main training, control/final и `N=300` закрыты.
- **Отдельная B3 reduced-family baseline qualification:** прошла после публикации author-DRAFT тега `prereg-B3`; на 60 профилях фиксированный PI/expert IAE `135.739/56.471`, отношение `2.404`, lower one-sided 95% bound `1.889`, divergence `0/60`. Это подтверждает лишь выбранное синтетическое семейство; CNN не оценивалась, learner sanity/training не запускались.

## Статусы и ограничения

- **A1:** валидный отрицательный H2. **A2:** технические ошибки, H2 не оценён. **A3:** валидный отрицательный H2. **H3:** обучение не запускалось; NO-GO для проверенных development target-вариантов, не доказательство невозможности любого planner.
- `controller_rl.pt` не менялся; candidate для independent confirmation отсутствует; control/final не вскрывались.
- Модель и профили синтетические, не откалиброваны по производственным данным. CUDA GPU не проверялась. Готовность к реальному оборудованию не заявляется. SPC/EWMA остаётся draft/shadow, raw gate не менялся.
- Подробности и таблицы: [`FINAL_REPORT.md`](FINAL_REPORT.md), [`H4_SANITY_RESULTS.md`](H4_SANITY_RESULTS.md), [`PREREGISTRATION_B1_SANITY_AMENDMENT_20261207B.md`](PREREGISTRATION_B1_SANITY_AMENDMENT_20261207B.md), [`STAGE4_A4_REAL_GAIN_TARGET_SAFETY.md`](STAGE4_A4_REAL_GAIN_TARGET_SAFETY.md), [`REQUIREMENTS_TRACEABILITY.md`](REQUIREMENTS_TRACEABILITY.md), roadmap [`REAL_EQUIPMENT_ROADMAP.md`](REAL_EQUIPMENT_ROADMAP.md).

**Вывод для обсуждения:** в наблюдаемом validation-домене часть gap уже закрывает RLS-PID, а в жёстких синтетических условиях и RLS, и CNN требуют другого класса компенсации (например, задержки/межканальных связей). Результат — честно ограниченное исследование на цифровом двойнике, а не рекомендация к промышленному внедрению.