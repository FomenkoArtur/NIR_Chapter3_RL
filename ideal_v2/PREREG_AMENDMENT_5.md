# Поправка 5: внешний адаптер отчёта и возобновление Части 7б-2

Дата: 2026-12-20

## Причина поправки

Первый подтверждённый проход дошёл до сборки финального отчёта после обработки всех условий, но завершился исключением. Агрегатор сохраняет `p1_without_sign` внутри `summaries`, тогда как рендерер читает это поле на верхнем уровне результата. Пороговые определения P1, P2 и P3, выбор систем, конфигурация оценки и содержимое запечатанного набора не меняются.

Фрагмент трассировки первого сбоя:

```text
Traceback (most recent call last):
  File "ideal_v2/run_final_eval2.py", line 1041, in <module>
    main()
  File "ideal_v2/run_final_eval2.py", line 1037, in main
    _run_final(resume=args.resume)
  File "ideal_v2/run_final_eval2.py", line 936, in _run_final
    report = _render_report(results, config, switch_details)
  File "ideal_v2/run_final_eval2.py", line 581, in _render_report
    for row in result["p1_without_sign"]:
KeyError: 'p1_without_sign'
```

Фактическая структура `summaries`, возвращаемая `_aggregate()`:

```text
summaries = {
    "success": ...,
    "supplementary": ...,
    "p1_without_sign": ...,
}
```

Проверены все обращения `_render_report()` и `_fmt_ci()`, а не только первая ошибка. В `result` рендерер ожидает `summaries`, `identity` (поля `branch`, `commit`, `source_tree_sha256`, `config_sha256`, а также нужные SHA-256 в `artifacts`), `lock_state`, `test_archive_load_count`, `physical_clusters_by_kind`, `completed_conditions`, `total_conditions` и `elapsed_seconds`. В `summaries.success` фактически присутствуют `p1`, `p2`, `p3`, `noise_curve` и `system_verdicts`; `summaries.supplementary` содержит `actuator_conditions`, `cold_start`, `control_effort`, `plant_switch` и `reserve`. Все прочие ключи строк и вложенных сводок, используемые рендерером, соответствуют производителям этих структур; единственное несоответствие ключевого пути — `p1_without_sign`, находящийся в `summaries`, но запрошенный рендерером как корневое поле `result`.

## Разрешённое исправление

- `ideal_v2/run_final_eval2.py`, `ideal_v2/final_eval2.py` и остальные Python-файлы в хэшируемых деревьях `ideal/` и `ideal_v2/` не изменялись.
- Внешний файл `tools_post/resume_final2.py` импортирует штатный модуль без изменения, оборачивает `_render_report` и передаёт рендереру неглубокую копию результата, в которой `result["p1_without_sign"]` ссылается на `result["summaries"]["p1_without_sign"]`. `_aggregate()` и исходный рендерер остаются неизменными.
- Первый запуск внешнего файла напрямую завершился до импорта evaluator-а: Python добавил `tools_post/`, но не корень репозитория в `sys.path`. Архив, lock и кэши не читались и не менялись. Внешний runner дополнен явной вставкой корня проекта в `sys.path`; это не меняет ни оценщик, ни входную конфигурацию, ни identity lock.
- Внешний тест `tools_post/test_resume_final2.py` формирует seed-фиксированные синтетические исходы, вызывает `_aggregate()`, проверяет воспроизведение исходного `KeyError` и успешную полную отрисовку через адаптер. Тест не использует архив, кэши или частичный JSON `v2_test2`.
- Перед возобновлением синтетическая проверка пройдена: 2 теста успешно завершились.

## Идентичность и сохранность результатов

SHA-256 проверенных файлов на дату поправки:

| Файл/идентификатор | SHA-256 |
|---|---|
| `ideal_v2/run_final_eval2.py` | `b5af314abdcc748511500a0e8a0addf47674184259af3e0f8f379ceeed8b3e21` |
| `ideal_v2/final_eval2.py` | `8b86225ab4a7ffa8842b87af4ed188ad39d8e7dec6305fee0695c151e68cbf3f` |
| `ideal_v2/final2_config.json` | `c7856ade5215a122d2d0af60211fb640595ca23487b1fb72b406cbbd6aa135d4` |
| `ideal_v2/PREREG_AMENDMENT_4.md` | `d26515ed39e84a943d80b2d91cf4498f6f7141e9b6039919badd8ce9fa10ff1e` |
| `source_tree_sha256` из lock и текущего дерева | `c5ffed099fc39bc57d34a299424ef412600d4592ceadd4496fa81603743ba01d` |

На момент подготовки поправки `source_tree_sha256` совпадает с `v2_test2.lock`; совпадают также конфигурационный hash, branch и commit в identity lock. В хэшируемое дерево входят все `*.py` в `ideal/` и `ideal_v2/`, кроме файлов внутри `__pycache__`; `tools_post/` туда не входит. Значения из файлов результатов и массивов условий не открывались вручную до возобновления; ранее проверялись только имена ключей, размеры массивов и метаданные lock.

## Правило возобновления

Разрешено ровно одно штатное возобновление существующего `in_progress` lock через `tools_post/resume_final2.py`, который перед запуском требует полного совпадения identity с lock и дополнительно проверяет хэши оценщика и конфигурации. Запуск передаёт исходные аргументы `--final --resume`; содержимое теста читается только штатным `load_v2_test2_once` после проверки lock. При любом несовпадении хэшей возобновление прекращается. Повторный новый запуск или изменение порогов запрещены.

Поправка и внешний пост-обработчик зафиксированы тегом `part7b2-report-adapter`; исправление bootstrap-пути фиксируется отдельным дочерним tagged commit `part7b2-report-adapter-fix1` до успешного resume. Чтобы не менять commit, записанный в identity lock, оба commit созданы от отдельной цепочки без перемещения активной ветки; это не меняет ни один хэш оценки или конфигурации.