# C1 G0 — техническая поправка 2 (pre-evaluation continuation)

**Дата:** 2026-12-09  
**Статус:** авторский DRAFT, зафиксирован до held-out evaluation; согласование научного руководителя ожидается.  
**Parent:** `docs/PREREGISTRATION_C1.md` и `docs/PREREGISTRATION_C1_AMENDMENT_1.md`.  
**Назначение:** исправить только post-fit orchestration NameError и продолжить уже начатый G0 run без пересчёта/изменения научной части.

## Техническое событие и точный статус

- Pre-run manifest revision 1: SHA-256 `bc096071678828059c33bd3e276fe943bbcd342f176c60b3e6e3f390ab1b38b5`. Seed registry v1 сохраняется неизменным как история.
- Runner завершил robust PID fit на design-panel: 500 objective evaluations, optimizer seed `165,000,100`, elapsed `718.280 s`; gains записаны атомарно в `diagnostics/c1_g0_robust_pid_fit.json`.
- Все 200 individual profile fits завершены и атомарно сохранены в `diagnostics/c1_g0_individual_fits/profile_0000.json` … `profile_0199.json`. Каждый record подтверждён как 500 objective evaluations; optimizer seeds `165,001,000–165,001,199`, tuning-noise `167,000,000–167,000,999`.
- После возврата всех 200 fits runner упал с `NameError: PROFILE_COUNT` при обновлении registry. Held-out evaluation не началась: evaluation directory пуста, `evaluation_metrics_computed=false`, `evaluation_profile_rows_saved=0`, seed block `reserved`. Следовательно, baseline ratio, confidence interval и scientific G0 gate отсутствуют.
- Revision-4 dry-run (`c1_g0_dry_run_revision4.json`, SHA-256 `6b8044db0d03a5f472c827d37c9cc0deaf6de800f27afb28e1e0094dad026dca`) retained as history. После окончательной recovery-проводки revision-5 dry-run прошёл: JSON `diagnostics/c1_g0_dry_run_revision5.json`, SHA-256 `03667797b804fa79fb5fe99249706a015c57035c277b8660e3fb7bd7af55f712`, два профиля, 20 optimizer evaluations/fit. Seeds revision 5: profile `150,000,010–150,000,011`, tuning noise `160,000,090–160,000,099`, dry-run evaluation noise `160,000,100–160,000,109`, optimizer `165,000,017–165,000,019`. Source hashes совпадают с текущими plant/controller/runner/tests; G0 evaluation block не читался.
- Профили и tuning noise уже использованы в рамках этого G0 run и не пересэмпливаются. Это не новая qualification attempt; это продолжение того же `attempt_count=1` до первого held-out evaluation.

## Ограниченное исправление

- Исправить только ссылку на несуществующее имя константы в post-fit registry update, используя frozen C1 G0 profile count `200`; scientific objective, optimizer budget, gains, profile fingerprints, S1–S5, gates и all seed allocations остаются без изменений.
- Сохранённые robust/individual fits повторно использовать только после автоматической сверки profile/switch fingerprints, optimizer seeds, per-profile tuning-noise seeds и `objective_evaluations=500`. Несовпадение любого record останавливает запуск до held-out data.
- Evaluation block `168,000,000–168,003,999` остаётся нечитанным. При продолжении evaluation registry atomically переводится в `consumed` непосредственно перед первым profile evaluation; каждую profile row записывать атомарно. Crash recovery повторно использует только уже записанные rows и продолжает отсутствующие profiles с теми же seed.
- Создать отдельные create-only manifest/registry revision 2; revision-1 manifest, registry, robust fit и 200 individual fit records включить в frozen provenance. Revision-1 registry не переписывать.
- Если resumed attempt завершится технически после начала evaluation, она остаётся тем же единственным G0 run; ratio/LCB публиковать только при полном наборе 200 paired profile clusters и четырёх repeats. Не запускать CNN training до полного G0 PASS.

## Неизменные научные условия

- Основной gate остаётся ratio-of-means `IAE_fixed / IAE_profile-tuned` с односторонней 95% profile-cluster bootstrap LCB `>=1.15` и нулём divergence у profile-tuned PID.
- Ни один C1 evaluation outcome или CNN result не наблюдался на момент этой поправки. G0 остаётся baseline-need gate, не свидетельством о качестве сети.
- C1 по-прежнему авторский DRAFT; готовность к реальному оборудованию не заявляется. Control/final, learner training и `N=300` закрыты до соответствующих последующих gates.