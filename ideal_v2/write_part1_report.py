"""Формирует отчет Части 1 только из сохранённых JSON-результатов."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
REPORT = ROOT / "reports" / "part_1.md"


def _read(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def _percent(metric):
    if metric is None:
        return "н/д"
    value = 100.0 * metric["stabilized_fraction"]
    low, high = (100.0 * x for x in metric["stabilized_ci95"])
    return f"{value:.1f}% [{low:.1f}; {high:.1f}]"


def _ratio(metric):
    if metric is None or metric["estimate"] is None:
        n = 0 if metric is None else metric.get("n_common_stabilized", 0)
        return f"не оценено (общих: {n})"
    low, high = metric["ci95"]
    return (f"{metric['estimate']:.2f} [{low:.2f}; {high:.2f}] "
            f"(n={metric['n_common_stabilized']})")


def _value_ci(row, value_key, interval_key, *, digits=2):
    value = row[value_key]
    low, high = row[interval_key]
    return f"{value:.{digits}f} [{low:.{digits}f}; {high:.{digits}f}]"


def _fraction_ci(row, value_key, interval_key, *, digits=2):
    value = 100.0 * row[value_key]
    low, high = (100.0 * x for x in row[interval_key])
    return f"{value:.{digits}f}% [{low:.{digits}f}; {high:.{digits}f}]"


def generate_report() -> Path:
    main = _read("part_1.json")
    constraints = _read("part_1_constraints.json")
    variants = _read("part_1_cnn_variants.json")
    data = _read("v2_data_generation.json")
    smoke = _read("part_1_smoke_recheck.json")
    old = main["old_val_reproduction"]
    old_summary = old["summaries"]

    rows = {
        "Общий PID": main["v2_val"]["controllers"]["fixed_pid"],
        "PID-A": main["v2_val"]["controllers"]["pid_a"],
        "PID-B": main["v2_val"]["controllers"]["pid_b"],
        "Индивидуальный PID": main["v2_val"]["controllers"]["retuned_pid"],
        "CNN, step8_final runtime": main["v2_val"]["controllers"]["cnn"],
        "CNN, step5c baseline": variants["cnn_alternatives"]["step5c_selected"]["summary"],
        "CNN, step8_report fallback": variants["cnn_alternatives"]["step8_report_fallback"]["summary"],
    }
    lines = [
        "# Часть 1. Протокол, новые данные и исходные эталоны",
        "",
        "## Простыми словами",
        "Подготовленные новые split для обучения и двух проверочных частей сверены с seed; запечатанный тест не загружался и не оценивался. "
        "Для всех регуляторов использована одна и та же предыстория, а итоговые доли и IAE сопровождаются кластерными доверительными интервалами. "
        "Индивидуально перенастроенный PID стабилизировал почти все проверочные эпизоды, но runtime-CNN, которую фактически выбирает `step8_final.py`, сработала заметно хуже. "
        "Сохранённая baseline-CNN показала существенно лучший результат, однако её IAE всё ещё выше индивидуального PID. "
        "Проверка старого validation показала, что сохранённое число около 91% относится к baseline checkpoint, а не к runtime noisy checkpoint. "
        "Поэтому старый и новый пути загрузки показаны отдельно, без подмены checkpoint. "
        "Пороговые критерии на запечатанном тесте не проверялись; к следующей части самостоятельно не перехожу.",
        "",
        "Все доли и IAE-интервалы ниже: 95% percentile cluster bootstrap по объектам, 10 000 повторов, seed `20261215`; три профиля одного объекта ресемплируются вместе. "
        "Время исполнения и точные размеры выборок — описательные величины, доверительные интервалы для них не рассчитаны.",
        "",
        "## Проверенные split и протокол",
        "",
        "| Split | Объекты | Seed | Типы (unstable / oscillatory / sign) |",
        "|---|---:|---:|---:|",
    ]
    for split in ("v2_train", "v2_val", "v2_valb", "v2_test"):
        info = data["splits"][split]
        counts = info["kind_counts"]
        lines.append(
            f"| `{split}` | {info['objects']} | {info['seed']} | "
            f"{counts['unstable']} / {counts['oscillatory']} / {counts['sign']} |")
    verify = main["split_verification"]
    lines.extend([
        "",
        f"Train/val/valb побайтно совпали с `sample_family` и зарегистрированными seed; `v2_test` payload не читался. "
        f"Для проверки seal прочитаны только manifest, SHA-256 sidecar и размер файла ({verify['v2_test_file_size_bytes']} байт); seal совпал с manifest.",
        "",
        "Зафиксированные определения старого обучения, общего старта, пробного входа, шума, ограничителей и CNN приведены в [`part_1_notes.md`](part_1_notes.md). "
        "Общий старт подтвердился одинаковыми сигнатурами растений для всех регуляторов и профилей. Для индивидуального PID применён CMA-ES: 10 кандидатов × 18 итераций; seeds `412005`/`412006` для val/valb. "
        "Для PID-A/PID-B заранее выбран `all_train`; фактические группы `sign` в train: 196 с `K>0`, 204 с `K<0`, без искусственного выравнивания.",
        "",
        "## Результаты на `v2_val`",
        "",
        "| Регулятор | Все 3 профиля | Unstable | Oscillatory | Sign |",
        "|---|---:|---:|---:|---:|",
    ])
    for label, summary in rows.items():
        metrics = summary["stabilization"]
        lines.append(
            f"| {label} | {_percent(metrics)} | "
            f"{_percent(metrics['by_kind']['unstable'])} | "
            f"{_percent(metrics['by_kind']['oscillatory'])} | "
            f"{_percent(metrics['by_kind']['sign'])} |")

    lines.extend([
        "",
        "### IAE: CNN / индивидуальный PID на общих стабилизированных объектах",
        "",
        "Значение — отношение медиан IAE (как в старом `step8_report.py`), 95% cluster bootstrap CI; `n` — число общих стабилизированных объектов. Порог P2 для финальной оценки — `≤1.30`, верхняя граница CI `≤1.50`.",
        "",
        "| CNN-вариант | Профиль | Unstable | Oscillatory | Sign |",
        "|---|---|---:|---:|---:|",
    ])
    cnn_sources = {
        "step8_final runtime": main["v2_val"]["controllers"]["cnn"],
        "step5c baseline": variants["cnn_alternatives"]["step5c_selected"]["summary"],
        "step8_report fallback": variants["cnn_alternatives"]["step8_report_fallback"]["summary"],
    }
    for label, summary in cnn_sources.items():
        for profile in ("setpoint_step", "input_disturbance", "linear_trend"):
            values = summary["iae_ratio_to_comparator"][profile]
            lines.append(
                f"| {label} | {profile} | {_ratio(values['unstable'])} | "
                f"{_ratio(values['oscillatory'])} | {_ratio(values['sign'])} |")

    lines.extend([
        "",
        "### Старый `ideal/data/val.npz`: воспроизведение",
        "",
        "| Регулятор / checkpoint | Доля стабилизации, 3 профиля (95% CI) |",
        "|---|---:|",
    ])
    for label, key in (
            ("Общий PID", "fixed_pid"),
            ("Индивидуальный PID, сохранённый CMA reference", "retuned_pid"),
            ("CNN, `step8_final` runtime noisy", "cnn_step8_final"),
            ("CNN, `step8_report` fallback", "cnn_step8_report_fallback"),
            ("CNN, `step5c` selected baseline", "cnn_step5c_selected")):
        lines.append(f"| {label} | {_percent(old_summary[key]['stabilization'])} |")
    lines.extend([
        "",
        f"Сохранённая метрика `step5c_selection.json`: {100*old['saved_validation_cnn_fraction_from_step5c_selection']:.1f}% (исторический CI не сохранён). "
        f"Повтор `adapt_encoder.npz` дал {100*old['observed_cnn_fraction']:.2f}% (см. bootstrap CI в таблице; разница с историческим значением — "
        f"{old['cnn_fraction_difference_percentage_points']:+.2f} п.п., CI для разницы не рассчитывался). "
        f"Runtime `step8_final` дал {100*old['observed_step8_final_cnn_fraction']:.2f}%; "
        f"поздний fallback `adapt_encoder_mixed.npz` — {100*old['observed_step8_report_fallback_cnn_fraction']:.2f}%.",
        "",
        "В текущем репозитории эти три веса различны: `adapt_encoder.npz` — SHA-256 `96C7F1D2…4614981E`; `adapt_encoder_mixed.npz` — `711F1AE4…41809009`; `adapt_encoder_noisy.npz` — `E533EBEE…07994498`. `step8_final._load_selected_encoder` следует `step6b_selection.json` (`noise_augmented`, `gain_scale=2.0`), а сохранённое 91.2% относится к `step5c_selection.json` (`adapt_encoder.npz`); `step8_report.py` использует `step6c` fallback. Это объясняет крупное несоответствие без изменения исходных файлов.",
        "",
        "Для исторических общего и индивидуального PID отдельные ожидаемые aggregate значения именно на `ideal/data/val.npz` в доступных результатах не найдены; их интервалы здесь рассчитаны заново. Поэтому прямое воспроизведение для этих двух исторических чисел не заявляется.",
        "",
        "## Холодный старт и ограничение привода на `v2_val`",
        "",
        "Холодные пики до включения (общие для регуляторов, так как предыстория идентична): p95 и максимум `|y|` с 95% bootstrap CI.",
        "",
        "| Тип | p95 `|y|` | Максимум `|y|` |",
        "|---|---:|---:|",
    ])
    cold = main["v2_val"]["controllers"]["cnn"]["cold_start_peak_abs_y"]
    for kind in ("unstable", "oscillatory", "sign"):
        row = cold[kind]
        lines.append(
            f"| {kind} | {_value_ci(row, 'p95', 'p95_ci95')} | "
            f"{_value_ci(row, 'maximum', 'maximum_ci95')} |")

    lines.extend([
        "",
        "Ограниченные прогоны выполнены для current runtime-CNN и индивидуального PID; проценты — доля стабилизации, cluster bootstrap CI.",
        "",
        "| Ограничение | Регулятор | Все профили | Unstable | Oscillatory | Sign |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for condition, condition_row in constraints["conditions"].items():
        for controller in ("retuned_pid", "cnn"):
            summary = condition_row[controller]["stabilization"]
            label = "Индивидуальный PID" if controller == "retuned_pid" else "CNN runtime"
            lines.append(
                f"| {condition} | {label} | {_percent(summary)} | "
                f"{_percent(summary['by_kind']['unstable'])} | "
                f"{_percent(summary['by_kind']['oscillatory'])} | "
                f"{_percent(summary['by_kind']['sign'])} |")

    lines.extend([
        "",
        "| Ограничение | Регулятор | p95 `|u|` | максимум `|u|` | p95 `|Δu|` | максимум `|Δu|` | Ограниченных по `u` тактов | Ограниченных по скорости тактов |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for condition, condition_row in constraints["conditions"].items():
        for controller in ("retuned_pid", "cnn"):
            additional = condition_row[controller]["additional"]
            label = "Индивидуальный PID" if controller == "retuned_pid" else "CNN runtime"
            lines.append(
                f"| {condition} | {label} | "
                f"{_value_ci(additional, 'max_abs_u_p95', 'max_abs_u_p95_ci95')} | "
                f"{_value_ci(additional, 'max_abs_u_maximum', 'max_abs_u_maximum_ci95')} | "
                f"{_value_ci(additional, 'max_abs_delta_u_p95', 'max_abs_delta_u_p95_ci95')} | "
                f"{_value_ci(additional, 'max_abs_delta_u_maximum', 'max_abs_delta_u_maximum_ci95')} | "
                f"{_fraction_ci(additional, 'saturated_tick_fraction', 'saturated_tick_fraction_ci95')} | "
                f"{_fraction_ci(additional, 'rate_limited_tick_fraction', 'rate_limited_tick_fraction_ci95')} |")

    lines.extend([
        "",
        "Для насыщения и скорости, кроме долей стабилизации выше, полный набор p95/max и CI сохранён в `results/part_1_constraints.json`. Профильное переключение объекта в этой части не измерялось; шумовые критерии P3 также отложены до Части 5. Ни один критерий P1/P2/P3 не объявляется выполненным по validation вместо запечатанного test.",
        "",
        "## Критерии и честный итог",
        "",
        "| Критерий | Статус в Части 1 | Обоснование |",
        "|---|---|---|",
        "| P1 | Не выполнен на validation для обеих baseline-CNN; runtime-CNN значительно хуже | Все три порога предназначены для финального `v2_test`; текущие validation-доли см. выше. На `v2_test` не проверялся. |",
        "| P2 | Не выполнен на validation там, где отношение вычислимо | Для baseline-CNN все вычислимые профильно-типовые отношения превышают 1.30, а верх CI — 1.50; runtime-CNN не имеет общих стабилизированных `sign` объектов. Финальный test не проверялся. |",
        "| P3 | Не проверен | Шум 0.5/1/2% на новых split не запускался в Части 1; финальный test закрыт. |",
        "",
        "### Что не удалось или вызывает сомнение",
        "",
        "- Крупное различие между текущим runtime-загрузчиком `step8_final.py` и checkpoint, от которого получено сохранённое 91.2%; их нельзя сводить к одному результату.",
        "- Даже baseline-CNN на `v2_val` не достигает заданного P1, а IAE существенно хуже oracle PID; отрицательный результат не скрывается.",
        "- `step9_baselines_ci._select_train_groups` жёстко предполагает 200/200 знаковых объектов. Новые seed дали 196/204, поэтому использован собственный список фактических train-строк и исходный `_fit_group_pid` без изменения optimizer.",
        "- Для старого `val` сохранённый aggregate есть только у step5c CNN; historical intervals отсутствуют. Для старых PID это прямое численное воспроизведение по прежнему отчёту не удалось подтвердить.",
        "- Noise robustness и смена объекта в середине эпизода здесь не проверялись.",
        "",
        "### Что предлагаю делать дальше",
        "",
        "После проверки человеком перейти к Части 2 только как к диагностике: сначала сопоставить причинность `step8_final`/`step8_report` checkpoint-выбора, затем оценить teacher ceiling, freeze и параметрическую чувствительность на `v2_val`/`v2_valb`. Ничего из этого не разрешает открывать `v2_test` или менять preregistration.",
        "",
        "## Артефакты и воспроизведение",
        "",
        "Добавлены только файлы в `ideal_v2/`; исходные `ideal/`, корень проекта, контроллеры и GUI не менялись. `ideal_v2/data/v2_train.npz`, `v2_val.npz`, `v2_valb.npz` и `v2_test.npz` уже существовали и были проверены; новые PID-reference/gain архивы созданы в этой же папке. Полный список файлов, включая воспроизводимые промежуточные checkpoints:",
        "",
        "- Код: `__init__.py`, `baselines.py`, `evalkit.py`, `final_eval.py`, `prepare_data.py`, `run_part1.py`, `run_constraints.py`, `run_cnn_variants.py`, `write_part1_report.py`.",
        "- Тесты: `tests/__init__.py`, `tests/test_protocol.py`.",
        "- Отчёты и протокол: `PREREG.md`, `reports/part_1.md`, `reports/part_1_notes.md`.",
        "- Данные/reference: `data/v2_train.npz`, `data/v2_val.npz`, `data/v2_valb.npz`, `data/v2_test.npz`, `data/v2_test.sha256`, `data/v2_train_pid_baselines.npz`, `data/v2_val_baseline_gains.npz`, `data/v2_val_pid_reference.npz`, `data/v2_valb_pid_reference.npz`.",
        "- JSON-результаты: `results/part_1.json`, `results/part_1_constraints.json`, `results/part_1_cnn_variants.json`, `results/v2_data_generation.json`, `results/part_1_smoke.json`, `results/part_1_smoke_recheck.json`, `results/part_1_group_preflight.json`, `results/part_1_progress.json`, `results/part_1_constraints_progress.json`, `results/part_1_cnn_variants_progress.json`.",
        "- Архивы эпизодов: `results/part_1_old_val_fixed_pid.npz`, `results/part_1_old_val_retuned_pid.npz`, `results/part_1_old_val_cnn_step5c_selected.npz`, `results/part_1_old_val_cnn_step8_final.npz`, `results/part_1_old_val_cnn_step8_report_fallback.npz`, `results/part_1_v2_val_fixed_pid.npz`, `results/part_1_v2_val_pid_a.npz`, `results/part_1_v2_val_pid_b.npz`, `results/part_1_v2_val_retuned_pid.npz`, `results/part_1_v2_val_cnn.npz`, `results/part_1_v2_val_step5c_selected.npz`, `results/part_1_v2_val_step8_report_fallback.npz`.",
        "",
        "```powershell",
        "& '.venv\\Scripts\\python.exe' '-m' 'unittest' 'ideal_v2.tests.test_protocol'",
        "& '.venv\\Scripts\\python.exe' '-m' 'ideal_v2.run_part1' '--smoke'",
        "& '.venv\\Scripts\\python.exe' '-m' 'ideal_v2.run_part1'",
        "& '.venv\\Scripts\\python.exe' '-m' 'ideal_v2.run_cnn_variants'",
        "& '.venv\\Scripts\\python.exe' '-m' 'ideal_v2.run_constraints'",
        "& '.venv\\Scripts\\python.exe' '-m' 'ideal_v2.write_part1_report'",
        "```",
        "",
        f"Полный основной прогон занял {main['elapsed_seconds']:.1f} с; ограниченные прогоны — {constraints['elapsed_seconds']:.1f} с; сравнение CNN-checkpoint — {variants['elapsed_seconds']:.1f} с. Это измеренное wall-clock время, CI не рассчитывался.",
        "",
    ])
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Отчёт записан: {REPORT}")
    return REPORT


if __name__ == "__main__":
    generate_report()