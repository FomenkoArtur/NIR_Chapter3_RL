# B5-C — технический исход одноразовой baseline qualification

**Дата:** 2026-12-09
**Статус:** `NOT EVALUATED / TECHNICAL FAILURE`. Научный gate не получил оценки: ни `PASS`, ни `FAIL` по разрыву robust/individual PID не заявляется.
**Протокол:** авторский DRAFT, согласование научного руководителя ожидается. Замороженный код до запуска опубликован коммитом `4cb9b07aecd2095e8eb54e9536383b483eb22a81` и тегом `prereg-B5`.

## Запуск и причина остановки

Запущена единственная зарегистрированная команда:

```powershell
python tools\qualify_b5_baseline_gap.py --verify-freeze
```

Проверка frozen manifest/tag завершилась успешно. Create-only lock `diagnostics/b5_baseline_gap_qualification_20261209.lock` создан в `2026-12-09T17:04:48+0300` со статусом `ATTEMPT_STARTED`; в самом lock прямо указано, что любая ошибка расходует одну попытку. Программа создала design и qualification профили, затем остановилась на preflight-проверке их fingerprints:

```text
NameError: name 'd' is not defined
```

Ошибка находилась в выражении сравнения design/qualification профилей: вместо `design_profiles` использовалась неопределённая переменная `d`. Остановка произошла до построения expert registry и до любого вызова CMA-ES. Held-out оценка, baseline comparators, bootstrap и вычисление gate не выполнялись. Ожидаемый machine-readable результат qualification не создан.

## Учёт попытки и seed-блоков

| Блок | Зарегистрированный диапазон | Что произошло |
|---|---:|---|
| Design profiles | `94,000,000–94,000,039` | Профили сгенерированы для preflight; tuning не начался |
| Design sensor noise | `94,100,000–94,100,199` | Не использован |
| Robust optimizer | `94,200,000–94,200,004` | CMA-ES не запускался |
| Qualification profiles | `95,000,000–95,000,039` | Профили сгенерированы; метрики не считались |
| Individual tuning noise | `95,100,000–95,100,199` | Не использован |
| Held-out evaluation noise | `95,200,000–95,200,799` | Не использован |
| Individual optimizer | `95,300,000–95,300,399` | CMA-ES не запускался |
| Bootstrap | `95,400,001–95,400,064` | Не использован |

Хотя большинство substreams не были фактически прочитаны, весь B5-C one-use attempt и зарезервированный qualification block считаются израсходованными по опубликованному lock-правилу. Повторять прогон на этих seeds запрещено. Прежние design-only ratios `1.6816` и малобюджетные `1.0424` не заменяют эту независимую оценку и не являются qualification.

## Исправление и ограничения

После технического сбоя preflight вынесен в `_assert_disjoint_profiles(design_profiles, qualification_profiles)` и покрыт тестами на непересечение и дубликат профиля. Четыре B5-specific test modules после исправления: `26 passed`. Исправление появилось после запуска и не меняет неизменяемый тег/manifest `prereg-B5`; оно не создаёт права повторно использовать прежний block.

Для любой новой qualification необходимы отдельная DRAFT amendment, fresh non-overlapping seed block, новый freeze/manifest/tag до запуска и отдельное разрешение пользователя/руководителя. В текущем задании новые family iterations, CNN sanity/training, Level 1/2, `control/final`, `N=300` не выполнялись. `controller_rl.pt` и production-веса не изменялись; CUDA и реальное оборудование не проверялись.