# A2.1 — software continuation after validation-handoff failure

**Статус:** зафиксировано автором до продолжения обучения; согласование с научным руководителем ожидается. Не является разрешением на реальные испытания.

**Дата:** 2026-12-05
CODE_COMMIT: 2dd788cefca5dbdc7a2c19f12c3ce179b4dd3cf2
VALIDATION_SCREEN_CODE_COMMIT: 28b239678fff72b6609749ec3f6a10efae0ebf17
VALIDATION_SCREEN_SHA256: 4cf8f92351c0507ef049a10f8e305ee9b01cf3666e1328dcc7d0be55c335a0c4
FAILED_ATTEMPT_RECORD_SHA256: b3856779c82c7dfca005735e0e98a7d0695ca02c194ff0bca3014cf8ddd25dc4
ORIGINAL_A2_PROTOCOL_COMMIT: 642ec133393c776fe7bb18c3a47d2d1335a8639f

## Причина и учёт бюджета

Первый A2 запуск на seed `9200001` завершил 20 эпох imitation по train-only данным, затем упал до первого PPO update из-за того, что validation evaluator получил device-reduced episode вместо полного numpy episode. Первичный runner записал `KeyError: quiet`; failure record находится в `diagnostics/stage4_a2_run1_preflight_failure.json`. Никаких validation CNN metrics, checkpoint, control/final результатов или изменений `controller_rl.pt` этот запуск не создал.

Этот run **считается использованным** из максимального preregistered бюджета двух запусков. Seed `9200001` не повторять. A2.1 разрешает ровно один оставшийся run на seed `9200002`; вместе с использованной попыткой суммарно не более двух. На новом run используются новый train-noise seed block `63100000` и те же заранее фиксированные train profiles, retuned PID rule и training budget. Ошибка исправлена передачей исходного numpy validation episode в `evaluate_validation()`, который сам выполняет slicing/device transfer.

## Неизменные scientific criteria и implementation

- H1/H2, `q_min=0.30`, eligibility gap `≥10%`, минимум 8 eligible profile clusters в каждом S1–S3, парный two-level bootstrap 5 000 draws, fixed output-rho margin и residual small-gain gate остаются строго такими, как в `docs/PREREGISTRATION_A2.md`; в A2.1 они не пересматриваются.
- Замороженный PID-only validation screen, 16 profile fingerprints, 40 paired seeds и его hash остаются без изменений. Screen-generation источники после `VALIDATION_SCREEN_CODE_COMMIT` не менялись; проверяется ancestry и чистота source diff.
- Оставшийся run: channel CNN residual, zero output head, imitation 20 epochs (`LR=1e-3`, batch 4096) затем максимум 20 PPO updates; validation после updates 5/10/15/20. Checkpoint выбирается только по validation H2 и stability. Нет H2 до update 20 — отрицательный исход.
- Residual caps остаются `RESIDUAL_MAX=0.40`, `LOCAL_GAIN_LIMIT=1.00`, `alpha=0.25`; validation runtime и benchmark применяют один и тот же локальный Jacobian limiter.
- Control/final остаются закрытыми без замороженного кандидата, прошедшего H2 и local stability. При успехе — ровно одно paired opening; при неуспехе — не открывать.
- Production weights не меняются. Тег `prereg-A2` должен указывать на этот amendment commit до возобновления.

## Решение

Это только исправление исполнения заранее утверждённого author-authored draft и учёт потраченной попытки; это не новая подборка критериев и не разрешение на неограниченные повторы. Все outputs, включая отрицательные, сохраняются. Результат A2.1 остаётся синтетическим исследованием цифрового двойника; физическое оборудование, CUDA GPU и готовность завода этим не подтверждаются.