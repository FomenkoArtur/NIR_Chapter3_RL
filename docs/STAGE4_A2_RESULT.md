# Итог A2: нет validation-qualified кандидата

## Итоговый статус

**CNN-поправка к PID не доказала H2 на validation.** Замороженного прошедшего кандидата нет; control/final не открывались, `controller_rl.pt` не менялся. Однако сам A2 не завершился по полному fixed budget из-за двух software orchestration defects. Поэтому это не валидное статистическое опровержение достижимости H2 и не PASS/FAIL по рассчитанному update-20 CI: корректный результат A2 — **технически неполный, полезность не доказана**. По заранее заданному правилу работы отсутствие прошедшего H2 кандидата запрещает открывать control/final.

## Выполнение и учёт бюджета

| Attempt | Seed | Imitation | PPO | Итог |
|---|---:|---|---|---|
| Первый A2 run | `9200001` | 20 эпох, train-only | 0 updates | Упал в validation перед PPO: caller передал уже device-converted episode, из которого отсутствовал `quiet`. Run потрачен; повтор seed запрещён. |
| A2.1 remaining run | `9200002` | 20 эпох, train-only | 5 updates | Validation rollout на update 5 выполнился, затем stability helper получил `ActorCritic` wrapper вместо actor. Метрики и checkpoint не сохранились; run потрачен. |

Подробные записи: `diagnostics/stage4_a2_run1_preflight_failure.json` и `diagnostics/stage4_a2_run2_validation_stability_failure.json`. Итоговый seed budget `2/2`; повторное обучение не выполнялось и не разрешено этим preregistration. Ошибки исправлены в последующем коде, но это не меняет A2 результат и не даёт права запустить ещё один run без новой датированной preregistration и отдельного разрешения.

## Что можно и нельзя заключить

- A1 — единственный ранее завершённый run с согласованным residual scale; он не прошёл validation H2. Более ранние результаты до исправления масштаба CNN evaluator/PPO остаются только историческими и невалидны для количественной оценки.
- Ограниченный command-matching oracle достиг validation median gap closure `0.8365` при выбранном `4×` cap и output-rho margin. Это показывает запас именно для данного PID-difference counterfactual, не гарантирует, что CNN его аппроксимирует.
- В A2.1 не сохранена validation H2 сводка; нельзя утверждать, что H2 на update 5 прошёл либо провалился. Нельзя объявить оракул глобальным потолком или о неосуществимости residual-CNN.
- Доказательство полезности CNN в цифровом двойнике отсутствует. По правилу исходов проекта результат остаётся «польза не доказана», а не «CNN доказанно не способен».
- Замороженные control/final seed/profile sets не были открыты ни в одном A2 запуске. Ни одного A2 веса не создано/не выбрано/не продвинуто; production weights остались нетронутыми.

## Уже реализовано вне A2

- Модели объекта, SPC shadow, modal/Rosenbrock feasibility, matched/mismatched scalability benchmark, bounded controller API/replay, GUI и traceability — их статусы и доказательства перечислены в `docs/REQUIREMENTS_TRACEABILITY.md`.
- Oracle-cap curve и решение выбора предела: `docs/STAGE4_ORACLE_CAP_SWEEP.md` и `diagnostics/stage4_oracle_cap_sweep.json`.
- Авторская preregistration остаётся без заявления о согласовании руководителя. Физические параметры двойника не калиброваны по реальному станку; CUDA hardware и реальное оборудование не проверялись.

## Итоговые ограничения

H1/H2 margins, `q_min`, SPC raw gate и физические границы не менялись. Отсутствие кандидата означает, что A2.1 не даёт основания для одноразового открытия final/control. Любое дальнейшее CNN обучение требует новой согласованной или явно авторски зафиксированной поправки, нового runtime/source commit и отдельного решения пользователя; реальные испытания этим проектом не разрешены.