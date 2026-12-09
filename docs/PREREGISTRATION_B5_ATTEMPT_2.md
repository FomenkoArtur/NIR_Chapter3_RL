# B5-C — поправка на единственную попытку 2

**Дата:** 2026-12-09  
**Статус:** авторский DRAFT, зафиксирован до новой qualification; подтверждение научного руководителя ожидается.  
**Freeze:** `prereg-B5-C-A2-20261209`; точный commit, SHA-256 manifest и remote refs фиксируются в pre-run registry/result.  
**Родительский протокол:** `docs/PREREGISTRATION_B5.md`, путь C. Его научные критерии не меняются.

## Причина поправки и история

B5-C attempt 1 завершилась `NOT EVALUATED / TECHNICAL FAILURE`: fingerprint preflight вызвал `NameError` до CMA-ES, held-out evaluation и расчёта любых метрик. Никаких baseline-результатов не наблюдалось. Попытка 1 и все её профили/seed ranges остаются навсегда исключёнными; новый протокол не восстанавливает и не повторяет их.

Поправка устраняет техническую неопределённость исполнения: отдельные profile/noise/optimizer/bootstrap блоки, preflight-дизайн smoke на development seeds, автоматический registry состояния seed и одноразовый запуск только после tagged freeze. Это единственный разрешённый технический retry после attempt 1. Если attempt 2 тоже завершится технически, линия останавливается; третья попытка запрещена.

## Неизменные научные условия

- Сравниваются единый channel-wise robust PID и individual per-profile CMA-ES PID на прежнем B4 Level-0 synthetic family, итерация 3.
- Основной gate: one-sided 95% profile-cluster bootstrap lower confidence bound отношения средних `IAE_robust / IAE_individual >= 1.15`. Порог `1.15` остаётся авторским предложением; согласование руководителя не заявляется.
- Бюджеты, число профилей, сценарии, tuning/evaluation разделение, общие случайные числа внутри tuning, bootstrap, разрезы A/B/C/D, comparators и зарегистрированные правила `PASS/FAIL/UNDEFINED` без изменений относительно родительского B5-протокола.
- `PASS` подтверждает только baseline gap и не разрешает CNN sanity/training, Level 1/2, `control/final`, `N=300` или изменение production weights. После `PASS` остановиться перед learner-этапом и запросить отдельное решение. `FAIL` закрывает линию по варианту A. `UNDEFINED` остаётся неопределённым исходом без автоматического повторения.

## Seed registry и расходование блока

Новые profile, tuning-noise, held-out evaluation-noise, optimizer и bootstrap ranges не пересекаются друг с другом или с блоками B5-C attempt 1. Profile fingerprints design/qualification автоматически сравниваются при qualification preflight; seed ranges проверяются против исторического B5-C ledger. Старые profile fingerprints попытки 1 не были сохранены, поэтому непереиспользование её профилей обеспечивается отдельным profile-seed range; прежние профили не регенерируются и не подаются в новый прогон.

| Блок | Зарегистрированный диапазон | Назначение |
|---|---:|---|
| Design profiles | `96,000,000–96,000,039` | Только design tuning и smoke; не qualification |
| Design sensor noise | `96,100,000–96,100,199` | Design objective/evaluation и dry-run |
| Dry-run optimizer | `96,200,000–96,200,003` | Только infrastructure dry-run; не используется live qualification |
| Robust optimizer | `96,300,000–96,300,004` | B5-C qualification budgets/restarts |
| Qualification profiles | `97,000,000–97,000,039` | 40 независимых profile clusters |
| Individual tuning noise | `97,100,000–97,100,199` | Per-profile CMA-ES tuning |
| Held-out evaluation noise | `97,200,000–97,200,799` | Независимая оценка; не использовать для выбора gains |
| Individual optimizer | `97,300,000–97,300,399` | Per-profile optimizer seeds |
| Bootstrap | `97,400,001–97,400,064` | Registered profile-cluster bootstrap |

Seed ledger автоматически проверяется на внутренние пересечения и пересечения с предыдущим B5-C design/qualification ledger. Проверка profile fingerprints проводится между всеми новыми design и qualification профилями до CMA-ES.

Qualification block имеет атомарное состояние `reserved` или `consumed`. Он становится `consumed` только после вычисления первой метрики на `held_out_evaluation_noise` и её атомарной фиксации в registry. Резервирование, проверки manifest/tag, генерация профилей, design-only dry-run и tuning до первой held-out metric не меняют это состояние. Если attempt 2 технически падает раньше held-out evaluation, registry оставляет block `reserved`, но сама единственная разрешённая попытка закрывается как технически неуспешная; повтор всё равно запрещён. После первой held-out metric block остаётся `consumed` независимо от последующего сбоя.

Registry updates сериализуются эксклюзивным lock-файлом и выполняются через временный файл, `fsync` и атомарный replace. Create-only pre-run registry не может быть молча перезаписан.

## Обязательный dry-run до freeze

До qualification выполнить полный инфраструктурный smoke только на трёх профилях из design block и отдельном dry-run optimizer sub-block, с 20 objective evaluations на кандидата. Проверить profile schema/fingerprints, CMA-ES, метрики всех зарегистрированных baseline controllers на design sensor seeds, JSON и Markdown output, SHA-256 manifest и registry update. Dry-run обязан сохранить `qualification_block_status=reserved` и явно указать, что held-out metrics не вычислялись. Результат dry-run не считается scientific estimate и не используется для изменения протокола или научных порогов.

Тесты должны покрыть fresh seed disjointness, design/qualification fingerprint rejection, reserved→consumed transition только после held-out metric, атомарность/неперезапись registry, технический сбой до метрики без потребления блока, и create-only результаты.

## Pre-run freeze и исполнение

После успешного dry-run сформировать SHA-256 manifest для amendments, evaluator, registry helper, тестов, зависимостей/сравнительных модулей, seed registry и dry-run evidence. Создать commit, отправить его в `origin`, поставить уникальный tag `prereg-B5-C-A2-20261209`, проверить tag/manifest и clean tracked diff. Только после этого разрешён ровно один qualification запуск.

Если qualification проходит технически, опубликовать полный JSON, seed registry, отчёт и метрики без переоценки на тех же блоках. Научные статусы публиковать буквально: `PASS`, `FAIL`, `UNDEFINED` либо `NOT EVALUATED / TECHNICAL FAILURE`. При любой технической ошибке attempt 2 остановиться, сохранить traceback/ресурсы и не запускать новый qualification. CNN/learner, Level 1/2, `control/final`, `N=300`, CUDA GPU и production weights вне объёма этой поправки.
