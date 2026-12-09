# B5 — сводка для научного руководителя

- **Дата:** 2026-12-09
- **Статус:** авторский аналитический материал; согласование руководителя ожидается. Вариант C выбран автором для одной baseline-only qualification по отдельному DRAFT-протоколу; это не является одобрением руководителя и не разрешает CNN training, Level 1/2, control/final или `N=300`.

## Решение по текущему тезису

На зарегистрированной B4 Path-2 synthetic Level-0 семье фиксированный номинальный PID действительно отстал от перенастроенного PID: точечное отношение средних IAE `1.6451`, нижняя односторонняя 95% profile-cluster bootstrap граница `1.5338`; divergence `0/60`. Однако unified robust PID показал отношение `0.8161`, LCB95 `0.7763`. Следовательно, он не отстаёт от эксперта в требуемой степени; fallback qualification **FAIL**. Это делает текущую постановку слабой для тезиса о необходимости CNN. CNN не оценивалась.

Unified robust PID использует **один общий scalar triplet** на каждый из восьми каналов (`kp=0.1688949485`, `ki=0.0533945356`, `kd=0.1080914159`), а не индивидуальные gains по каналам. Fixed nominal PID, напротив, имеет поканальный вектор gains. Это важная граница интерпретации при обсуждении реального контроллера.

В qualification средние IAE составили `113.6028` у robust PID и `139.1942` у эксперта (точечное отношение `0.8161`). Нижняя односторонняя граница `0.7763` сама по себе не является двухсторонним тестом превосходства. Подтверждённый вывод ограничен тем, что требуемый baseline-разрыв `>=1.5` отсутствует; статистическую значимость превосходства robust PID по этому интервалу не заявляем.

## Проверка SIMC-эксперта как верхней границы

На тех же 24 B4 design-профилях проведена отдельная настройка индивидуальных поканальных PID через CMA-ES по S1–S5. При rollout-бюджете, сопоставимом с общим поиском, mean IAE составила `113.2273` у общего scalar robust PID и `67.3312` у индивидуальных PID; отношение `1.6816`, 95% profile-cluster CI `[1.6275, 1.7359]`, расходимости `0/24` у обоих. Низкий лимит `40` objective evaluations на профиль дал ratio `1.0424` с CI `[0.9820, 1.1012]`; это отдельная under-budget sensitivity, не главный результат.

Это design-only вывод: профили использовались при выборе общего PID, поэтому CI не является независимой qualification. Он указывает, что SIMC-эксперт Path-2 не следует автоматически считать эмпирической верхней границей; старый одноразовый Path-2 FAIL остаётся неизменным. Полный протокол и ограничения: `docs/H4_B5_INDIVIDUAL_PID_AUDIT.md`.

## Что говорит уже выполненная design-only чувствительность

Результаты исходной sensitivity-проверки были пересчитаны после расширения history buffer. Актуальная таблица находится в `docs/H4_B4_PATH2_DESIGN_SENSITIVITY_DELAY128.md`; все результаты остаются in-sample/selection-biased диагностикой на тех же 24 design-профилях, не qualification:

| Масштабируемая ось | Множитель | Fixed PID / expert | Unified robust PID / expert | Статус |
|---|---:|---:|---:|---|
| `K` | ×1.5 | 2.804 | 0.851 | design-only |
| `K` | ×3 | 4.594 | 1.930 | design-only |
| `K` | ×6 | 6.753 | 5.100 | design-only |
| `K` | ×10 | 8.273 | 7.425 | design-only |
| `theta` | ×1.5 | 1.954 | 0.696 | design-only |
| `theta` | ×3 | 1.549 | 0.572 | design-only |
| `theta` | ×6 | 1.360 | 0.552 | design-only; 128-tick history |
| `theta` | ×10 | 1.336 | 0.608 | design-only; 128-tick history |
| characteristic time `T` | ×1.5 | 2.216 | 0.940 | design-only |
| characteristic time `T` | ×3 | 1.885 | 1.075 | design-only |
| characteristic time `T` | ×6 | 1.527 | 1.187 | design-only |
| characteristic time `T` | ×10 | 1.311 | 1.133 | design-only |

Базовое распределение profile-level robust/expert ratios на тех же design profiles: общий ratio-of-means `0.826`, медиана `0.870`, Q05–Q95 `0.554–1.122`, профили `>1.5`: `0%`, divergences `0`. По классам ratio-of-means: A `1.552`, B `1.296`, C `1.019`, D `0.356`; для B/C/D robust controller в design выборке близок/лучше эксперта. Все числа selection-biased; не доказывают, что экстремальная физическая номенклатура потребует иного baseline.

## Физическая обоснованность больших диапазонов

`plant_equations.PRODUCTS` не задаёт массу/полную геометрию отдельными параметрами; диаметры доступны лишь в некоторых названиях. Справочный proxy расчёт `tau~L²/alpha` при `L=D`, `alpha=1e-5 m²/s` даёт для Ø32/Ø80/Ø60/Ø40 около `102.4/640/360/160 s`, относительные ratios `1/6.25/3.516/1.563`; `theta~L/v` при одинаковой скорости даёт `1/2.5/1.875/1.25`. Для корпуса размер не известен. Это оценки по допущениям, не измеренные физические параметры; подробные ограничения и вариант `L=D/2` находятся в `docs/H4_B5_PHYSICAL_DATA_AUDIT.md`.

Для нового синтетического/scaling-law семейства такая справочная оценка может быть представлена руководителю без паспортных данных, если proxy-допущения и ограниченная область вывода записаны заранее. Для claims о реальном оборудовании требуются полные геометрические/материальные данные и измерения. Предельные delays `×6/×10` теперь симулируются в модели с 128-тактовой историей без clipping; это исправляет программное ограничение, но не является свидетельством физически существующих задержек.

## История B3/B4 и seed-блоки

Исторические значения сохранены по отдельности. Строки ниже дают роли и корни блоков; детали генерации/парных substreams указаны в cited amendments. Неиспользованные reserved blocks не названы израсходованными.

| Линия и роль | Seed block / roots | Фактический статус |
|---|---|---|
| B3 ранние baseline/design | `64,700,000`; `64,800,000`; exploratory `64,900,000` | initial qualification FAIL; расширение PASS; exploratory/design-only, не объединять |
| B3 one-use baseline qualification | root `65,000,000` (derived profile roots `65,010,000+scenario`, sensor `65,020,000+scenario×100+rep`, bootstrap `65,090,001`) | PASS; ratio `2.4037`, LCB95 `1.8889`; израсходован |
| B3 registered train/validation/final roots | `65,100,000–65,199,999`; `65,200,000–65,299,999`; `65,300,000–65,399,999` | зарезервированы/закрыты по Amendment 2; не использовать как уже проведённые learner/final runs |
| B3 level-0 overfit attempt 1 | profile `66,000,000`, disturbance `66,000,101`, training sensor `66,000,201`, init `66,000,010`; evaluation sensor `66,710,000–66,710,019` | consumed; FAIL, closure `−6.4559` |
| B3 attempt 2 | same fixed task profile/disturbance `66,000,000/66,000,101`; training sensors `66,730,000–66,730,015`; validation `66,740,000–66,740,007`; evaluation `66,750,000–66,750,019`; init `66,760,000` | consumed; FAIL, closure `−0.6586`; no third attempt |
| B3 family/DAgger sanity roots | family train `66,300,000/66,301,000/66,302,000`; validation `66,400,000/66,401,000`, sensors `66,402,000–66,402,003`; DAgger `66,500,000–66,500,009` | NOT RUN after overfit failure; do not treat as consumed |
| B4 original baseline qualification | family profiles `81,000,000–81,000,059`; cross profiles `81,100,000+100j`, sensor roots `81,200,000` and `81,300,000`; bootstrap `81,400,001` | consumed; fixed/expert aggregate PASS, 4/12 cross-tuning cells FAIL |
| B4 structural designs | profiles/sensor/bootstrap roots: iter 1 `88,000,000/88,100,000/88,200,000`; iter 2 `88,300,000/88,400,000/88,500,000`; iter 3 `88,600,000/88,700,000/88,800,000` | all three consumed; cross gates `7/12`, `7/12`, `6/12` |
| B4 robust PID design tuning | reused 24 iteration-3 profiles from `88,600,000+100j`; sensor start `88,900,000`; optimizer seed `88,950,001` | consumed for tuning/design; common gains selected here |
| B4 Path-2 one-use qualification | family `89,000,000–89,000,059`; sensor `89,010,000–89,010,299`; cross profile roots `89,100,000+100j`, sensors `89,200,000+10,000j`; bootstrap `89,240,001`, `89,240,002`, `89,240,011–89,240,026` | consumed once; robust fallback FAIL; no redraw/requalification |
| B4 final | registered sealed final block | NOT OPENED; N=300 NOT RUN |
| B5-C attempt 1 | design profiles `94,000,000–94,000,039`; qualification profiles `95,000,000–95,000,039`; evaluation noise `95,200,000–95,200,799` | stopped at fingerprint preflight before CMA-ES/metric evaluation; block consumed under original lock rule; no result estimate |
| B5-C attempt 2 | qualification profiles `97,000,000–97,000,039`; tuning noise `97,100,000–97,100,199`; held-out evaluation noise `97,200,000–97,200,799`; optimizer `97,300,000–97,300,399` | consumed after first held-out metric; runner timed out at 3600 s; robust PID mean IAE `118.7217` recorded, aggregate ratio/LCB not produced; gate NOT EVALUATED |

This ledger covers B3/B4 allocations documented in frozen amendments and both B5-C attempt records; the original documents remain authoritative. Attempt 1 and attempt 2 blocks are distinct and never pooled. Existing historical B1/B2 records are linked in `docs/H4_SANITY_RESULTS.md` and are not pooled with B3/B4/B5.

## Decision and stopped qualification status

1. **C selected as author-DRAFT:** on 40 fresh Level-0 profiles compare one fixed channel-wise robust PID with PID retuned separately per object. Require one-sided 95% profile-cluster bootstrap LCB for `IAE_robust/IAE_individual >= 1.15`; the value remains a proposal pending supervisor approval.
2. **A is the registered fallback:** if the lower bound is below `1.15`, stop this CNN line and package the negative boundary result; no new family iterations or qualification are allowed without supervisor agreement.
3. **B is stress-only:** `×6/×10` ranges remain synthetic stress outside known nomenclature and cannot support the primary B5 claim.
4. The CNN claim is `CNN closes >= X%` of the robust-to-individual PID IAE gap. `X` is deliberately unset until the supervisor decides it; even a baseline-gap PASS does not authorize training.

The DRAFT specifies equal simulation budgets: 3 CMA-ES restarts × 1,000 evaluations for the primary comparison, with 500/2,000-evaluation sensitivity, common random numbers during optimization, separate tuning/evaluation noise, and 40 independent profile clusters. Individual per-profile retuning uses that profile's known model parameters and tuning-noise seeds; quality is measured on separate held-out noise seeds. The planned teacher registry per qualification profile was not completed, and no aggregate robust/individual comparison was written before timeout. SIMC remains a reference baseline, not the imitation teacher. Fixed PID, SIMC, RLS-PID and frozen class specialists are secondary rows. The full seed/budget ledger and stop rules are in `docs/PREREGISTRATION_B5.md` and `docs/PREREGISTRATION_B5_ATTEMPT_2_AMENDMENT_2.md`.

Full protocol and stop rules: `docs/PREREGISTRATION_B5.md` and `docs/PREREGISTRATION_B5_ATTEMPT_2_AMENDMENT_2.md`. Path C was selected by the author for a baseline-only qualification; no supervisor approval is claimed. The single permitted retry has now ended in a technical timeout after one partial held-out metric; no further qualification is authorized.

## Исходы B5-C qualification attempts

Attempt 1 остановилась до CMA-ES и любых оценок из-за `NameError` в profile-fingerprint preflight; её отдельный block закрыт. После технической поправки attempt 2 прошла read-only freeze verification и design-only smoke, но runner был принудительно остановлен execution environment по таймауту 3600 секунд. Registry атомарно сохранил первую held-out метрику: `robust_pid`, mean IAE `118.7217454575` на 40 профилях. Aggregate `IAE_robust/IAE_individual`, profile-cluster bootstrap LCB95 и разрезы A/B/C/D не получены. Поэтому научный gate `1.15` остаётся `NOT EVALUATED / TECHNICAL FAILURE`; partial mean не означает `PASS` или `FAIL`.

Попытка 2 и её qualification block считаются израсходованными по первой записанной held-out метрике; третья попытка запрещена текущим бюджетом. Не резервировать новые qualification seeds без отдельного решения руководителя. Полный timeout ledger и partial record: `docs/H4_B5_QUALIFICATION_ATTEMPT_2_REVISION2.md` и `diagnostics/b5_baseline_gap_qualification_attempt2_revision2_technical_failure_20261209.json`. Ни CNN/learner, ни `control/final`, ни `N=300` не запускались.

## Integrity, current limits, and requested decision

- Path-2 qualification and the B3/B4 amendments are immutable history. One historical amendment/source hash inconsistency is already disclosed in the B4 report; no old file was rewritten to conceal it.
- `tools/create_hash_manifest.py` plus `ensemble/acceptance/test_b5_hash_manifest.py` provide a create-only SHA-256 manifest procedure. Attempt-2 revision-2 hashes and consumed state are recorded in the machine-readable registry and failure record; neither attempt block may be reused.
- Requested supervisor decisions: confirm the interpretation and termination after two technical qualification failures; approve/replace the `1.15` proposal and set `X`/H1/H2 margins only if a new research line is explicitly authorized. Current B5-C supplies no baseline-gap LCB and no scientific outcome; further qualification needs a new protocol and fresh seeds.
- No CNN sanity/training, Level 1/2, control/final, or `N=300` has been run or authorized. CUDA GPU and real equipment remain unverified.
