# B5-C attempt 2 — техническая поправка 1

**Дата:** 2026-12-09  
**Статус:** авторский DRAFT, зафиксирован до qualification; подтверждение научного руководителя ожидается.  
**Родительский протокол:** `docs/PREREGISTRATION_B5_ATTEMPT_2.md`  
**Назначение:** только исправление preflight/test-isolation и повторная проверка инфраструктуры; научная гипотеза и критерии не меняются.

## История и причина поправки

- B5-C attempt 1 завершилась `NOT EVALUATED / TECHNICAL FAILURE` до CMA-ES и любых held-out метрик. Её qualification block навсегда исключён.
- Первоначальный attempt-2 registry был создан в состоянии `reserved`; сквозной design-only dry-run run3 завершился `PASS`, но полный набор тестов выявил утечку состояния: `configure_b5_module()` оставляла изменённым глобальный список frozen inputs базового evaluator. Это не ошибка научного evaluator и не результат qualification; CMA-ES по qualification-профилям, held-out метрики, bootstrap и baseline gate не запускались.
- Первоначальные attempt-2 manifest, registry и dry-run артефакты сохранены как история. Исправленная revision 1 использует отдельные manifest/registry/tag, не перезаписывает историю и проверяет inputs без постоянного изменения базовой конфигурации.

## Неизменные научные условия

- Основной gate остаётся нижней односторонней 95%-й profile-cluster bootstrap границей отношения средних `IAE_robust / IAE_individual >= 1.15`; бюджеты CMA-ES, comparators, разрезы A/B/C/D и правила интерпретации остаются без изменений.
- Единый robust PID настраивается только на design-блоке. Индивидуальный PID настраивается отдельно для каждого нового qualification-профиля только на tuning-noise seeds; оценка выполняется на независимых held-out evaluation-noise seeds с общими случайными числами внутри оптимизации.
- Attempt 2 — единственная разрешённая новая qualification. Её научные исходы — `PASS`, `FAIL` или `UNDEFINED`; если технический сбой происходит до первой held-out метрики, результат — `NOT EVALUATED / TECHNICAL FAILURE`, после чего работа останавливается.
- CNN/learner, Level 1/2, `control/final`, `N=300` и production weights остаются закрытыми.

## Уточнение расходования seed-блока

Qualification allocation attempt 2 остаётся новым относительно attempt 1: профили `97,000,000–97,000,039`, tuning noise `97,100,000–97,100,199`, held-out evaluation noise `97,200,000–97,200,799`, optimizer seeds `97,300,000–97,300,399`, bootstrap `97,400,001–97,400,064`. Предыдущая revision только резервировала этот блок; ни одного held-out evaluation значения не вычисляли. Новый revision registry supersedes старую reservation записью и не меняет ни один seed qualification allocation.

Seed-блок считается `consumed` только после вычисления и атомарной записи первой метрики на held-out evaluation noise. До этого момента профильные, hash/tag, manifest, CMA-ES design-only dry-run и сериализационные проверки не расходуют qualification block. Registry хранит `reserved`/`consumed`; переход к `consumed` атомарен и блокирует повторное использование.

Для дополнительного dry-run run4 выделен отдельный design-only optimizer sub-block `96,210,000–96,210,003`. Ранее использованный dry-run optimizer sub-block `96,200,000–96,200,003` сохранён как история и повторно не используется. Оба dry-run используют только разрешённые design profiles/sensor seeds; они не читают qualification profiles или held-out evaluation noise и не являются научной оценкой.

## Публикация и стоп-правило

До qualification должны быть завершены run4 и полный набор тестов, затем опубликованы этот DRAFT, evaluator, tests, registry и SHA-256 manifest отдельным commit/tag. Read-only preflight обязан подтвердить точный tag commit, все hashes, disjointness seed/profiles и `reserved / NOT_STARTED`, не читая held-out метрики. После публикации допускается ровно одна qualification attempt 2. При любом её техническом сбое дальнейших qualification-повторов не будет.

Attempt 1 остаётся израсходованной и недействительной для научного вывода; её seeds не используются. Revision 1 не меняет threshold, objective, optimizer budget, comparators, profile count или научные правила B5-C.