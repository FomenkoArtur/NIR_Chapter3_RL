# Краткая справка научному руководителю

**НИР: масштабирование регулятора при смене цифровой номенклатуры**

**Состояние на 09.12.2026 — авторский отчёт; согласование руководителя ожидается.**

## Цель

Проверить, может ли один регулятор сохранять качество при переносе между изделиями цифрового технологического участка. Практическая гипотеза: CNN-поправка к PID с базовыми коэффициентами помогает на изделиях, где базовый PID уступает перенастроенному PID, и не вредит на контрольных режимах. Успех не определялся как «CNN обязательно лучше всех PID/MPC»; отрицательный результат допустим.

## Что создано и проверено

- Пакетный синтетический двойник точения, фрезерования, печи и закалки: 17 состояний, 8 выходов, временное задание; GUI, PID/MPC/RLS baselines, динамический `K` с МАИ и локальные частотные вкладки.
- На жёстких синтетических профилях fixed PID уступил retuned PID по средней S1–S3 IAE в `2.17–3.96×`; это создаёт challenge, но не означает, что процесс проходит статистический контроль.
- Validation RLS-PID закрыл `0.395–0.449` IAE-разрыва по S1–S3, выше предложенного `q_min=0.30`; на жёстких development-профилях closure лишь `0.024–0.096`. CNN A3 на validation дала семейные closure `−0.9348 / +0.0209 / −1.4524`; H2 валидно не пройден.
- Для H3 проверены реальные profile-specific retuned gains и convex blends на 12 development-профилях, S1–S4 и шести парных seeds. Ни один tested-вариант не прошёл IAE/FA/divergence в совокупности: divergence `0`, но точные H3 targets провалили FA в `5/48` ячеек; rate-limited schedule — IAE в `1/48`, FA в `10/48`. Все 50 исходных углов также провалили FA, поэтому результат не объясняется только экстремальностью corners.
- **H4 B2 sanity:** baseline-only family qualification level 0 прошла на fresh seeds (`fixed/expert IAE=48.148/20.413`, ratio lower 95% bound `2.141`, divergence `0/120`). Privileged single-profile overfit на 20 новых sensor seeds дал closure `−1.373` (`numerator=−29.437`, `denominator=21.446`), defined `FAIL`; family/DAgger не запускались по stop rule. Level 1/2, main training, control/final и `N=300` закрыты.
- **Отдельная B3 reduced-family qualification:** baseline-only qualification прошла после публикации тега `prereg-B3` (`IAE_fixed/expert=135.739/56.471`, ratio `2.404`, lower one-sided 95% bound `1.889`, divergence `0/60`), но это подтверждает только выбранное синтетическое семейство.
- **B3 learner sanity:** attempt 1 — defined FAIL (`closure=−6.4559`; детерминированная BC-only оценка, PPO не запускался). До единственного retry опубликована авторская DRAFT A4 (`prereg-B3-A4-overfit`, supervisor approval pending): applied-action imitation, PPO disabled, fresh seed blocks. Attempt 2 также defined FAIL (`closure=−0.6586`; `IAE_zero/expert/policy=287.037/149.670/377.510`, divergence `0/20`); лучший validation checkpoint — update `470`. Обученный learner не воспроизвёл эксперта, несмотря на правильную проводку.
- **Новая B4 heterogeneous-family гипотеза:** исходный qualification ranges не совпали с предварительными priors (историческая A `theta/T` доходила до `52.71`, C `T2/T1` — лишь до `1.928`). Три заранее заданные baseline-only структурные design итерации прошли `7/12`, `7/12`, `6/12` cross cells; class-specific gate остановлен. В явном post-hoc Path 2 fixed PID/retuned expert LCB95 `1.5338` PASS, но единый CMA-ES robust PID/retuned expert LCB95 `0.7763` FAIL; composite baseline result FAIL. В свежей qualification выборке robust PID имел ниже наблюдаемый mean IAE, чем retuned experts. CNN sanity и обучение не запускались.

## Статусы и ограничения

- **A1:** валидный отрицательный H2. **A2:** технические ошибки, H2 не оценён. **A3:** валидный отрицательный H2. **H3:** обучение не запускалось; NO-GO для проверенных development target-вариантов. **B3:** две определённые overfit FAIL, лимит попыток исчерпан. **B4:** structural cross-tuning FAIL и post-hoc Path-2 baseline FAIL; learner gate не пройден.
- `controller_rl.pt` не менялся; candidate для independent confirmation отсутствует; control/final не вскрывались.
- Модель и профили синтетические, не откалиброваны по производственным данным. CUDA GPU не проверялась. Готовность к реальному оборудованию не заявляется. SPC/EWMA остаётся draft/shadow, raw gate не менялся.
- Подробности и таблицы: [`FINAL_REPORT.md`](FINAL_REPORT.md), [`H4_SANITY_RESULTS.md`](H4_SANITY_RESULTS.md), [`H4_B3_OVERFIT_DIAGNOSIS.md`](H4_B3_OVERFIT_DIAGNOSIS.md), [`H4_B4_BASELINE_QUALIFICATION_RESULT.md`](H4_B4_BASELINE_QUALIFICATION_RESULT.md), [`H4_B4_CROSS_TUNING_DIAGNOSIS.md`](H4_B4_CROSS_TUNING_DIAGNOSIS.md), [`H4_B4_STRUCTURAL_DESIGN_RESULTS.md`](H4_B4_STRUCTURAL_DESIGN_RESULTS.md), [`H4_B4_PATH2_QUALIFICATION_RESULT.md`](H4_B4_PATH2_QUALIFICATION_RESULT.md), [`PREREGISTRATION_B3_AMENDMENT_4_OVERFIT.md`](PREREGISTRATION_B3_AMENDMENT_4_OVERFIT.md), [`REQUIREMENTS_TRACEABILITY.md`](REQUIREMENTS_TRACEABILITY.md), roadmap [`REAL_EQUIPMENT_ROADMAP.md`](REAL_EQUIPMENT_ROADMAP.md).

**Вывод для обсуждения:** в наблюдаемом validation-домене часть gap уже закрывает RLS-PID; B3 baseline family действительно создала задачу перенастройки, но две level-0 learner-попытки не воспроизвели эксперта. В B4 три structural design screens не квалифицировали cross-tuning; post-hoc fallback также завершился FAIL, потому что unified robust PID не уступил retuned experts в требуемой мере. Для этой синтетической семьи необходимость CNN не подтверждена. Результаты не являются рекомендацией к промышленному внедрению.