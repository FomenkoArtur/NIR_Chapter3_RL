# B5-C qualification attempt 2 — revision 2

**Дата:** 2026-12-09
**Статус:** `NOT EVALUATED / TECHNICAL FAILURE`; научный baseline-gap gate не получил итоговой оценки.

## Pre-run freeze

Поправка была опубликована до запуска в commit `52a8184e2ef376c3ab42cd841f9e88e501a0915e`, tag `prereg-B5-C-A2-20261209-r2`. Read-only preflight прошёл: HEAD и tag совпали; protocol SHA-256 `7f7e7a7c97170c19623ff96f1ea924be8a325067ed8a7b5b83231ffa91330844`; manifest SHA-256 `1de362614fe5361f23ca8a9f611c56cb7f7580613eeddd632a8454329f060606`; seed registry был `reserved / NOT_STARTED`, held-out метрик до старта не было.

Design-only сквозной smoke run5 завершился `PASS` на трёх design profiles; использованы отдельные optimizer seeds `96,220,000–96,220,003`. Qualification профили и held-out noise этим smoke не оценивались.

## Фактический результат

Runner был принудительно остановлен execution environment по таймауту `3600 s`. Registry атомарно сохранил первую held-out метрику до остановки:

| Поле | Записанное значение |
|---|---:|
| Контроллер | `robust_pid` |
| Mean IAE | `118.72174545753168` |
| Профили | `40` |
| Held-out evaluation-noise seeds | `97,200,000–97,200,799` |
| Время записи | `2026-12-09 18:39:56 +0300` |

Затем итоговый evaluator не завершился: aggregate result JSON и штатный failure record не появились. Нет полного сопоставимого `IAE_robust / IAE_individual`, profile-cluster bootstrap LCB95 или разрезов по A/B/C/D. Поэтому `1.15` gate **не оценён**. Частичная средняя IAE — наблюдение из одного этапа, не научный `PASS`/`FAIL` и не вывод о преимуществе какого-либо PID.

## Расходование и остановка

Согласно заранее зафиксированному правилу первая held-out evaluation metric делает block `consumed`; registry и lock обновлены на `TECHNICAL_FAILURE`, повторное использование запрещено. Это единственная разрешённая новая qualification после B5-C attempt 1; третьей попытки не будет. Для аудита сохранены `diagnostics/b5_attempt2_seed_registry_revision2_20261209.json`, `diagnostics/b5_baseline_gap_qualification_attempt2_revision2_20261209.lock` и machine-readable record `diagnostics/b5_baseline_gap_qualification_attempt2_revision2_technical_failure_20261209.json`.

Попытка 1 остаётся отдельной исторической `NOT EVALUATED / TECHNICAL FAILURE` до CMA-ES/метрик и с собственным израсходованным block. Попытка 2 также не даёт baseline-gate исхода; её block расходуется именно по первой held-out метрике. CNN/learner, Level 1/2, `control/final`, `N=300` и production-веса не затронуты. Новые qualification blocks не резервировать без отдельного решения научного руководителя.

## Software verification после фиксации исхода

На проектном CPU venv выполнено: B5 targeted tests `39 passed`; полный `pytest` — `570 passed, 1 xfailed`; offscreen `check_gui.py` подтвердил 11 вкладок; `pip check` — без broken requirements; registry, lock и failure JSON синтаксически валидны; `git diff --check` чистый. Это подтверждает software integrity, но не baseline-gap gate.