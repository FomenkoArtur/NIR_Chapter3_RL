# B5-C attempt 2 — техническая поправка 2

**Дата:** 2026-12-09  
**Статус:** авторский DRAFT, зафиксирован до qualification; подтверждение научного руководителя ожидается.  
**Родительский протокол:** `docs/PREREGISTRATION_B5_ATTEMPT_2.md`  
**Назначение:** зафиксировать проверенный retry preflight после обнаружения test-isolation ошибки; научная гипотеза и критерии не меняются.

## История

- B5-C attempt 1 завершилась `NOT EVALUATED / TECHNICAL FAILURE` до CMA-ES и любых held-out метрик. Её qualification block навсегда закрыт и не используется повторно.
- Attempt 2 получила новый allocation: qualification profiles `97,000,000–97,000,039`, tuning noise `97,100,000–97,100,199`, held-out evaluation noise `97,200,000–97,200,799`, individual optimizer seeds `97,300,000–97,300,399` и bootstrap `97,400,001–97,400,064`. Первый preflight только создал reservation; qualification optimisation и held-out оценки не запускались.
- Непубликованная revision 1 и design-only run4 зафиксировали полный smoke. Последующий тестовый аудит показал, что для надёжной регрессии нужно непосредственно вызывать `configure_b5_module()` и проверять, что она не меняет базовый `FROZEN_INPUT_PATHS`. Revision 2 добавляет такой изолированный regression test и отдельный design-only smoke run5; revision-1 manifest/registry/run4 остаются историческими и включены в provenance.

## Неизменные научные условия

- Основной gate, objective, CMA-ES primary/sensitivity budgets, comparators, разрезы A/B/C/D, 40 независимых profile clusters и правила интерпретации остаются неизменными. Основной gate — нижняя односторонняя 95%-я profile-cluster bootstrap граница `IAE_robust / IAE_individual >= 1.15`.
- Общий robust PID настраивается только на design-блоке. Индивидуальный PID перенастраивается отдельно для каждого нового qualification-профиля только на tuning-noise seeds; оценка проводится на независимых held-out evaluation-noise seeds. Qualification seeds не пересекаются с attempt 1.
- Attempt 2 — единственная разрешённая новая qualification. Её исходы — `PASS`, `FAIL`, `UNDEFINED` либо `NOT EVALUATED / TECHNICAL FAILURE`, если ошибка произошла до первого held-out показателя. При техническом сбое квалификационная линия останавливается без третьей попытки.
- CNN/learner, Level 1/2, `control/final`, `N=300` и production weights остаются закрытыми.

## Расходование блока и техническая проверка

Qualification block имеет состояние `reserved` до вычисления и атомарной записи первой метрики на held-out evaluation noise; только тогда он становится `consumed`. Проверка fingerprint, SHA-256/tag, дизайн-профили, CMA-ES smoke, отчётность и сериализация не читают held-out оценки и не расходуют qualification block. После consumption повторное использование запрещено.

Run4 использовал design-only optimizer seeds `96,210,000–96,210,003`; run5 использует отдельные design-only optimizer seeds `96,220,000–96,220,003`. Оба smoke используют лишь три design profiles из `96,000,000–96,000,002` и design sensor seeds из `96,100,000–96,100,059`; они не оценивают qualification controller gate. Run4 включён в revision-2 registry как ранее проверенное design-only evidence, с проверкой SHA-256 JSON и отчёта. Run5 должен повторить полный путь после regression fix и создать новый manifest/registry.

## Freeze и остановка

До qualification должны пройти regression и полный design-only dry-run; после этого публикуются данный amendment, evaluator, tests, reserved registry и SHA-256 manifest отдельным commit/tag. Read-only preflight подтверждает tagged source hashes, disjoint seed/profile fingerprints, успешный dry-run и состояние `reserved / NOT_STARTED`, не читая held-out evaluation metrics. Только после этого разрешена одна qualification attempt 2.

Научный gate и budgets не меняются. Технический smoke не даёт научного `PASS` или `FAIL`; при провале B5-C остаётся `NOT EVALUATED / TECHNICAL FAILURE`, блоки не переиспользуются, и работа останавливается.