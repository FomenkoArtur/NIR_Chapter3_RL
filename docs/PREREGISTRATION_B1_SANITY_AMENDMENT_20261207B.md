# Preregistration B1 — same-level diagnostic completion amendment, 2026-12-07

**Status:** зафиксировано автором до повторного level-0 baseline qualification и sanity; подтверждение научного руководителя ожидается. Это DRAFT, не утверждённый кафедрой.

**Supersedes:** только порядок выполнения гейтов внутри одного уровня из [`PREREGISTRATION_B1_SANITY_AMENDMENT_20261207.md`](PREREGISTRATION_B1_SANITY_AMENDMENT_20261207.md), SHA-256 `255c01c38a3947bdb48e8499b67b394517a2995f1342cfc02c66d38e969b168c`. Семейство, контрольные критерии, численные пороги, формулы, splits, экспертные параметры и правила отбора не меняются.

## Причина и изменение процедуры

В первом level-0 sanity после baseline qualification PASS single-profile closure оказался `UNDEFINED`: `IAE_zero − IAE_expert` неположителен. Ранний возврат из evaluator оставил family и DAgger diagnostics этого же уровня `NOT_RUN`, хотя это разные гейты и их результаты нужны для разбора семьи. Это не отрицательный результат этих двух гейтов.

- Для каждой квалифицированной семьи сначала оцениваются все гейты текущего уровня, если single-profile gate `UNDEFINED`: overfit, family и DAgger. Если overfit имеет определённый `FAIL`, он по-прежнему останавливает pipeline как зарегистрированный sanity/pipeline failure. `UNDEFINED` не конвертируется ни в PASS, ни в FAIL.
- Следующий уровень запускается только если все три гейта текущего уровня определены и PASS и есть hash-matched family qualification. Любой `FAIL`, `UNDEFINED` или `NOT_RUN` блокирует следующий уровень. Поэтому level 1/2 не разрешены текущим результатом level 0.
- Пороги остаются без изменений: overfit `≥0.90`, family `≥0.70`, DAgger retention `≥0.90`; family qualification остаётся `lower95(gap)>0` и `lower95(ratio mean)≥1.5`; справочное `IAE_network/IAE_expert≤1.1` не становится gate.
- Результаты первого overfit under amendment v1 — исторические и не выбирают checkpoint. Для повторного level-0 run используются новые seed; ни прежние network outputs, ни control/final не используются для настройки.

## Свежие seed и закрытые данные

- Новое level-0 baseline qualification: profile seed `64_350_000`, 40 profile clusters на сценарий, 4 sensor seeds/profile, fresh diagnostics output с суффиксом `b2`.
- Новая level-0 sanity: base seed `64_750_000`, 20 новых overfit sensor seeds; level-0 family validation получает независимый profile/disturbance/noise stream.
- Level-0 parameter-identifiability diagnostic использует seed `64_550_000`; level 1 идентифицируемость/qualification/sanity разрешены только после трёх определённых PASS-гейтов level 0 и получают независимые seed `64_650_000`, `64_450_000`, `64_850_000` соответственно.
- Main H4 budget, production checkpoint, control/final и `N=300` остаются закрыты; ни один holdout не загружается.

## Hash binding

Все остальные исходные файлы и registry из amendment v1 остаются неизменными. Изменённые и критичные файлы для данного procedural amendment:

| Файл | SHA-256 |
|---|---|
| `h4_sanity.py` | `b24b82ec527c42d5c089a51ab1e4b0e1ecbafac1c87e749a090756eeeaab5ba8` |
| `h4_family_qualification.py` | `870ee65a0549c6758064fdb733ac00659990b6776a8a45645a5f8f8cf2a0b65a` |
| `tools/qualify_h4_family.py` | `1184b5c9bf61ef59d985afd5f26441a386a2915886d695dda8c6b6e64fe0974a` |
| `tools/run_h4_sanity.py` | `c39c743d5acee004c866bb58af00fd5db0e5f0bec921916fa26988315fa78121` |
| `tools/identify_fopdt_parameters.py` | `54cf3c05bef9fbfd279ea991acddb28eb6ac452b290feb28612b73692531d678` |
| `h4_rollouts.py` | `9d0430fc3297edd2ed6e969140969acc09a99c819aab74cb6dd98cb0c07f350d` |
| `h4_experts.py` | `1dba85c78895e1b21d575f775437bd9d71300c8153c5c0e0d944d6717ea819d8` |
| `ensemble/acceptance/test_h4_experts_sanity.py` | `75750e271de5d7bcf15704ab360b91ccc715220b2e260b14f534a2531babd47a` |
| `ensemble/acceptance/test_h4_family_qualification.py` | `bba9c0cb99d9a91d8df81e3c6f86f4376f4c8e5eabbb48057781d8b07b58b408` |
| `tuned/h4_expert_registry_b1_sanity_20261207.json` | `9b0a2f65ce3ab9d84047b01b7795e097767881cc5936e7c600163b2d67dece5d` |

No additional amendment is implied; if any listed source changes after hashes are filled, do not run the affected stage until a fresh amendment and seed block are recorded.