# B5-C attempt 2 — сквозной design-only dry-run

**Статус:** `PASS` только для инфраструктурного smoke; это не baseline qualification и не научный gate.
**Дата:** 2026-12-09.

Проверена цепочка: генерация и валидация профилей → CMA-ES на 3 design-профилях (20 оценок на кандидата) → метрики шести baseline-контроллеров → JSON и этот отчёт → SHA-256 фиксация артефактов → атомарное обновление seed registry.

## Результаты dry-run

| Controller | Mean IAE | FA | Static | Diverged profiles |
|---|---:|---:|---:|---:|
| `robust_pid` | 131.063 | 0.405999 | 0.0882119 | 0 |
| `individual_pid` | 126.882 | 0.434939 | 0.0859906 | 0 |
| `fixed_pid` | 171.849 | 0.361454 | 0.155948 | 0 |
| `simc_expert` | 138.435 | 0.486456 | 0.10585 | 0 |
| `rls_pid` | 182.203 | 0.238026 | 0.189946 | 0 |
| `class_specialists` | 148.698 | 0.385207 | 0.109742 | 0 |

Профили: `3`; profile IDs сохранены в `diagnostics/b5_attempt2_dry_run_run5_20261209.json`. CMA-ES dry-run seeds принадлежат отдельному design-only блоку и не совпадают с qualification optimizer seeds.
Qualification block: `reserved`; held-out evaluation метрики не вычислялись.

## Ограничения

Результаты по трём design-профилям не используются для выбора семейства, порога или baseline и не являются оценкой qualification gate. После публикации immutable pre-run freeze разрешается одна qualification попытка 2; любой её технический сбой завершает линию без повтора.
