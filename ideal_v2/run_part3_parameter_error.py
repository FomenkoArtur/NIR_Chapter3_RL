"""Проверка PID-кандидатов при ошибке оценки параметров на validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from step2_family import KINDS, tune_individual
from step5_adapt import _robust_teacher_rung

from .baselines import load_split
from .evalkit import (BOOTSTRAP_REPEATS, BOOTSTRAP_SEED, PIDRegulator,
                      _cluster_mean_ci, evaluate_profile)
from .run_part2_diagnostics import _parameter_variant_batch


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
REPORT_PATH = ROOT / "reports" / "part_3_pretest.md"
AMENDMENT_PATH = ROOT / "PREREG_AMENDMENT_2.md"
SPLITS = ("v2_val", "v2_valb")
PROFILE = "setpoint_step"
PROFILE_SEED = 20_261_715
PROGRESS_PATH = RESULTS_DIR / "part_3_parameter_error_progress.json"
FINAL_RESULT_PATH = RESULTS_DIR / "part_3_parameter_error.json"
SMOKE_RESULT_PATH = RESULTS_DIR / "part_3_parameter_error_smoke.json"
SUPPLEMENT_MARKER = "## Дополнение: ошибка оценки параметров и проект поправки 2"


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if np.isnan(number):
            return "NaN"
        if np.isposinf(number):
            return "Infinity"
        if np.isneginf(number):
            return "-Infinity"
        return number
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _variant_indices(details: list[dict], kind: str) -> list[dict]:
    return [item for item in details if item["kind"] == kind]


def _clustered_variant_summary(values: np.ndarray, *, seed: int) -> dict:
    """Mean over perturbation variants; resample the physical object as cluster."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or not values.shape[0] or not values.shape[1]:
        raise ValueError("values must be a non-empty object-by-variant matrix")
    return {
        "estimate": float(values.mean()),
        "ci95": _cluster_mean_ci(
            values, seed=seed, repeats=BOOTSTRAP_REPEATS),
        "objects": int(values.shape[0]),
        "parameter_variants": int(values.shape[1]),
    }


def _evaluate_candidates(objects: dict, sigma: float, *, seed: int) -> dict:
    physical, estimates, details = _parameter_variant_batch(
        objects, sigma, seed)
    indices = np.arange(len(estimates["kind"]), dtype=np.int64)

    individual_started = time.perf_counter()
    individual_gains, _, _ = tune_individual(estimates, indices)
    individual_seconds = time.perf_counter() - individual_started

    robust_started = time.perf_counter()
    robust_gains, robust_search_stable, _, robust_margins, robust_records = \
        _robust_teacher_rung(estimates, indices)
    robust_seconds = time.perf_counter() - robust_started

    individual_outcomes = evaluate_profile(
        PIDRegulator(individual_gains), estimates, PROFILE,
        seed=PROFILE_SEED, plant_objects=physical)
    robust_outcomes = evaluate_profile(
        PIDRegulator(robust_gains), estimates, PROFILE,
        seed=PROFILE_SEED, plant_objects=physical)

    record_ids = {int(record[0]) for record in robust_records}
    per_kind = {}
    for kind_index, kind in enumerate(KINDS):
        cases = _variant_indices(details, kind)
        if not cases:
            continue
        count = cases[0]["rows"][1] - cases[0]["rows"][0]
        individual_matrix = np.column_stack([
            individual_outcomes["settled"][start:stop]
            for start, stop in (item["rows"] for item in cases)
        ])
        robust_matrix = np.column_stack([
            robust_outcomes["settled"][start:stop]
            for start, stop in (item["rows"] for item in cases)
        ])
        if individual_matrix.shape != (count, len(cases)):
            raise RuntimeError(f"unexpected individual outcome shape for {kind}")
        if robust_matrix.shape != individual_matrix.shape:
            raise RuntimeError(f"unexpected robust outcome shape for {kind}")

        no_nominal_solution = np.column_stack([
            np.asarray([
                start + row not in record_ids for row in range(stop - start)
            ], dtype=float)
            for start, stop in (item["rows"] for item in cases)
        ])
        per_kind[kind] = {
            "objects": int(count),
            "parameter_variants": [item["parameter"] for item in cases],
            "individual_pid": _clustered_variant_summary(
                individual_matrix,
                seed=BOOTSTRAP_SEED + seed + kind_index * 3),
            "robust_pid": _clustered_variant_summary(
                robust_matrix,
                seed=BOOTSTRAP_SEED + seed + kind_index * 3 + 1),
            "robust_minus_individual": _clustered_variant_summary(
                robust_matrix.astype(float) - individual_matrix.astype(float),
                seed=BOOTSTRAP_SEED + seed + kind_index * 3 + 2),
            "no_nominally_stable_grid_pid": _clustered_variant_summary(
                no_nominal_solution,
                seed=BOOTSTRAP_SEED + seed + kind_index * 3 + 3),
            "robust_gain_corner_margin_median": float(np.median(np.column_stack([
                robust_margins[start:stop] for start, stop in
                (item["rows"] for item in cases)
            ]))),
        }

    return {
        "parameter_sigma": float(sigma),
        "profile": PROFILE,
        "individual_tuner": "ideal.step2_family.tune_individual (dimensionless grid)",
        "robust_tuner": "ideal.step5_adapt._robust_teacher_rung",
        "robust_search_stabilized_estimate_fraction": float(
            robust_search_stable.mean()),
        "robust_gain_corner_radii": [0.10, 0.25],
        "elapsed_seconds": {
            "individual_tuning": individual_seconds,
            "robust_tuning": robust_seconds,
        },
        "by_kind": per_kind,
    }


def _best_p2_cells() -> list[dict]:
    result_path = RESULTS_DIR / "part_3_pretest.json"
    source = json.loads(result_path.read_text(encoding="utf-8"))
    if source.get("v2_test_opened") is not False:
        raise RuntimeError("pretest artifact does not confirm sealed v2_test")
    cells = {}
    for row in source["ratio_cells"]:
        if row["controller"] not in ("legacy_teacher", "robust_pid"):
            continue
        key = (row["split"], row["profile"], row["kind"])
        current = cells.get(key)
        if row["estimate"] is not None and (
                current is None or row["estimate"] < current["estimate"]):
            cells[key] = {
                "split": row["split"],
                "profile": row["profile"],
                "kind": row["kind"],
                "best_checked_candidate": row["controller"],
                "estimate": row["estimate"],
                "ci95": row["ci95"],
            }
    if len(cells) != 18:
        raise RuntimeError(f"expected 18 validation cells, found {len(cells)}")
    return list(cells.values())


def _format_rate(row: dict) -> str:
    ci = row["ci95"]
    return f"{100 * row['estimate']:.1f}% [{100 * ci[0]:.1f}; {100 * ci[1]:.1f}]"


def _supplement_markdown(result: dict) -> str:
    lines = [
        SUPPLEMENT_MARKER,
        "",
        "Дата дополнения: 2026-12-17. Использованы только `v2_val` и `v2_valb`; `v2_test` не загружался.",
        "",
        "### Устойчивость к ошибке оценки параметров",
        "",
        "Множитель ошибки и разбиение на одиночные параметрические возмущения повторяют Часть 2: `estimate = physical × exp(N(0, σ²))`, задержка округляется до ближайшего целого такта, физический объект остаётся неизменным. Для каждого типа отдельно усреднены варианты ошибок одного параметра; кластер bootstrap — исходный объект, все варианты ошибок которого остаются вместе. Оценка выполнена по одному ранее зарегистрированному профилю `setpoint_step`. Обычный PID здесь заново выбирается `tune_individual` из размерного grid; это не CMA-ES-эталон из Части 1. Robust PID — существующий `_robust_teacher_rung`, который проверяет углы возмущения собственных PID-коэффициентов, а не физические параметры объекта.",
        "",
        "| Split | σ | Тип | Перенастроенный grid-PID [95% ДИ] | Robust PID [95% ДИ] | Разница robust−grid, п.п. [95% ДИ] |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for split in SPLITS:
        for sigma in result["sigmas"]:
            block = result["splits_results"][split][f"{sigma:g}"]
            for kind in KINDS:
                row = block["by_kind"][kind]
                diff = row["robust_minus_individual"]
                diff_ci = diff["ci95"]
                diff_text = (
                    f"{100 * diff['estimate']:+.1f} "
                    f"[{100 * diff_ci[0]:+.1f}; {100 * diff_ci[1]:+.1f}]"
                )
                lines.append(
                    f"| `{split}` | {sigma:.1f} | `{kind}` | "
                    f"{_format_rate(row['individual_pid'])} | "
                    f"{_format_rate(row['robust_pid'])} | {diff_text} |"
                )
    lines.extend((
        "",
        "Положительная разница означает преимущество robust PID; интервал, целиком выше нуля, указывает на выигрыш в этой оценке. Результат является средним по одиночным ошибкам параметров, а не проверкой одновременной ошибки всех параметров.",
        "",
        "### Ограничения robust-подбора и недопустимые решения",
        "",
        "| Показатель | Значение в фактически использованном robust PID |",
        "|---|---|",
        "| `MS_MAX` | Не задавался; ограничение на `Ms` не применялось. |",
        "| `δ` ошибки параметров объекта | Не задавался; параметрические углы `±δ` не проверялись. |",
        "| Проверенные радиусы ошибки PID-коэффициентов | Одновременные угловые `±10%` и `±25%` для `Kp/Ki/Kd`; это не `δ` параметров объекта. |",
        "| Доля решений, выполнивших формальные ограничения `MS_MAX` и `δ` | Не измерена: такого constrained-поиска не запускали. |",
        "",
        "Дополнительно ниже дана доля случаев, где используемая сетка не нашла даже номинально стабильный grid-PID для ошибочной оценки. Это узкий критерий отсутствия номинального кандидата, а не доля infeasible по ограничениям `Ms`/параметрического `δ`.",
        "",
        "| Split | σ | Тип | Нет номинально стабильного grid-PID [95% ДИ] |",
        "|---|---:|---|---:|",
    ))
    for split in SPLITS:
        for sigma in result["sigmas"]:
            block = result["splits_results"][split][f"{sigma:g}"]
            for kind in KINDS:
                row = block["by_kind"][kind]["no_nominally_stable_grid_pid"]
                lines.append(
                    f"| `{split}` | {sigma:.1f} | `{kind}` | {_format_rate(row)} |"
                )
    lines.extend((
        "",
        "### Лучший проверенный кандидат: IAE относительно индивидуального PID",
        "",
        "В каждой ячейке выбран меньший точечный медианный IAE-коэффициент из `legacy_teacher` и `robust_pid`, как в предварительном gate. ДИ — исходные pointwise 95%-е кластерные интервалы победившего кандидата; выбор по минимуму не учитывается как дополнительная множественная селекция.",
        "",
        "| Split | Профиль | Тип | Лучший проверенный кандидат | IAE ratio [95% ДИ] |",
        "|---|---|---|---|---:|",
    ))
    for row in result["best_p2_cells"]:
        ci = row["ci95"]
        ratio = ("н/д" if ci is None else
                 f"{row['estimate']:.3f} [{ci[0]:.3f}; {ci[1]:.3f}]")
        lines.append(
            f"| `{row['split']}` | `{row['profile']}` | `{row['kind']}` | "
            f"`{row['best_checked_candidate']}` | {ratio} |"
        )
    lines.extend((
        "",
        "По P2 все 9 ячеек каждого split превышают точечный порог 1.30 у лучшего из проверенных вариантов; это не основание объявлять непроверенные варианты провалившимися. P2 и `PREREG.md` не изменены.",
        "",
        "### Проект поправки 2 (не применён)",
        "",
        "Черновик: [`ideal_v2/PREREG_AMENDMENT_2.md`](../PREREG_AMENDMENT_2.md). Он сохраняет исходный P2 как критерий, который будет показан как провал, и предлагает отдельный диагностический P2′ с точным robust-PID oracle как эталоном. Файл не включён в `PREREG.md` и не зафиксирован как действующая поправка; требуется явное подтверждение человека.",
        "",
        "#### Воспроизводимость",
        "",
        "- Результаты: `ideal_v2/results/part_3_parameter_error.json`; runner: `ideal_v2/run_part3_parameter_error.py`.",
        "- σ-seed наследуют Part 2: `412700 + split_index × 1000 + sigma_index × 20`; bootstrap — `10 000` повторов с кластером-объектом.",
        "- Время расчёта записано в JSON; финальный тест не открыт и файл amendment не применён.",
        "",
    ))
    return "\n".join(lines)


def _amendment_draft() -> str:
    return "\n".join((
        "# Проект поправки 2 к предварительной регистрации ideal-v2",
        "",
        "Статус: **черновик, не применён; ожидает явного подтверждения человека**.",
        "Дата проекта: 2026-12-17.",
        "",
        "## Причина и момент подготовки",
        "",
        "Поправка подготовлена после просмотра результатов `v2_val` и `v2_valb`, но до открытия `v2_test`. В раннем P2-gate лучший точечный IAE-кандидат среди проверенных вариантов превышает исходный предел 1.30 во всех 9 ячейках каждого split. Это показывает, что сравнение только с индивидуально перенастроенным PID может не отделять качество оценки/регулятора от цены выбранного способа получения robust PID. Причина — добавить прозрачный относительный показатель, не скрывая исходный провал.",
        "",
        "## Статус исходного P2",
        "",
        "Исходный P2 в `ideal_v2/PREREG.md` **не изменяется**. В отчёте финальной оценки он должен быть показан отдельно и без переопределения; при превышении порога его итог указывается как провал. P2′ не заменяет и не отменяет P2.",
        "",
        "## Предлагаемый дополнительный показатель P2′",
        "",
        "- Эталон: oracle-робастный PID, подобранный для каждого объекта при точных параметрах этого объекта; сравнение выполняется отдельно по тем же ячейкам `профиль × тип`, что и для P2.",
        "- Метрика: медианное отношение IAE оцениваемого регулятора к IAE этого robust-PID oracle на общих стабилизированных объектах.",
        "- Порог: точечное отношение не выше `1.30` в каждой ячейке; для сохранения принятого правила неопределённости верхняя граница 95%-го кластерного bootstrap CI не выше `1.50`.",
        "- Интервалы: 10 000 кластерных bootstrap-повторов по объектам с seed `20261215`.",
        "",
        "## Ограничение определения эталона",
        "",
        "В имеющихся результатах под `robust PID` понимается кандидат из `ideal.step5_adapt._robust_teacher_rung`: он проверяет одновременные угловые возмущения `Kp/Ki/Kd` на `±10%` и `±25%`, но не использует ограничение `MS_MAX` и не проверяет неопределённость параметров объекта `δ`. Поэтому этот P2′ нельзя описывать как доказательство робастности к ошибке модели. Если человек подтвердит поправку, в итоговом отчёте надо точно назвать этот эталон и явно раскрыть указанное ограничение.",
        "",
        "## Влияние и запечатанный тест",
        "",
        "Поправка не меняет P1, P3, определения симуляции, шум, выборки и lock-защиту. Она не разрешает открывать `v2_test` до человеческого подтверждения. Подтверждение этой поправки означает только разрешение дополнительно считать и публиковать P2′; оно не меняет статус P2.",
        "",
    ))


def _append_supplement(result: dict) -> None:
    current = REPORT_PATH.read_text(encoding="utf-8")
    if SUPPLEMENT_MARKER in current:
        raise FileExistsError("Part 3 supplement already exists in the report")
    if AMENDMENT_PATH.exists():
        raise FileExistsError(f"refusing to overwrite {AMENDMENT_PATH}")
    REPORT_PATH.write_text(
        current.rstrip() + "\n\n" + _supplement_markdown(result),
        encoding="utf-8")
    AMENDMENT_PATH.write_text(_amendment_draft(), encoding="utf-8")


def _run(*, smoke: bool = False) -> dict:
    started = time.perf_counter()
    output_path = SMOKE_RESULT_PATH if smoke else FINAL_RESULT_PATH
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite {output_path}")
    if not smoke and (REPORT_PATH.exists() is False
                      or SUPPLEMENT_MARKER in REPORT_PATH.read_text(encoding="utf-8")):
        raise FileExistsError("report is missing or already contains this supplement")
    if not smoke and AMENDMENT_PATH.exists():
        raise FileExistsError(f"refusing to overwrite {AMENDMENT_PATH}")

    result = {
        "task": "Part 3 parameter-estimation error comparison",
        "splits": list(SPLITS),
        "profiles": [PROFILE],
        "sigmas": [0.1] if smoke else [0.1, 0.2, 0.3, 0.5],
        "parameter_error_definition": (
            "estimate parameter = physical parameter * exp(N(0, sigma^2)); "
            "one parameter at a time; delay rounded to nearest integer tick; "
            "physical plant unchanged; matching Part 2 validation convention"
        ),
        "ordinary_pid": (
            "step2_family.tune_individual grid re-tuned on perturbed estimate; "
            "not the Part 1 CMA-ES reference"
        ),
        "robust_pid": (
            "step5_adapt._robust_teacher_rung; robust to simultaneous PID-gain "
            "corners +/-10% and +/-25%, not plant-parameter error"
        ),
        "formal_robust_constraints": {
            "MS_MAX": None,
            "plant_parameter_delta": None,
            "infeasible_fraction_by_kind": None,
            "reason": "the validated robust candidate does not constrain Ms or plant-parameter corners",
        },
        "bootstrap": {
            "method": "percentile cluster bootstrap over physical object; parameter variants kept within object cluster",
            "repeats": BOOTSTRAP_REPEATS,
            "seed": BOOTSTRAP_SEED,
        },
        "smoke": bool(smoke),
        "v2_test_opened": False,
        "splits_results": {},
    }
    robust_seconds = 0.0
    individual_seconds = 0.0
    progress = None
    if not smoke and PROGRESS_PATH.exists():
        progress = json.loads(PROGRESS_PATH.read_text(encoding="utf-8"))
        if (progress.get("task") != result["task"]
                or progress.get("v2_test_opened") is not False):
            raise RuntimeError("incompatible or unsafe progress cache")
        result = progress

    for split_index, split in enumerate(SPLITS):
        if split in result["splits_results"] and len(result["splits_results"][split]) == len(result["sigmas"]):
            continue
        source = load_split(DATA_DIR / f"{split}.npz")
        if smoke:
            selected = np.concatenate([
                np.flatnonzero(source["kind"] == kind)[:4] for kind in KINDS
            ])
            objects = {key: values[selected] for key, values in source.items()}
        else:
            objects = source
        split_result = result["splits_results"].setdefault(split, {})
        for sigma_index, sigma in enumerate(result["sigmas"]):
            key = f"{sigma:g}"
            if key in split_result:
                continue
            seed = 412_700 + split_index * 1000 + sigma_index * 20
            block = _evaluate_candidates(objects, sigma, seed=seed)
            block["seed"] = seed
            split_result[key] = block
            robust_seconds += block["elapsed_seconds"]["robust_tuning"]
            individual_seconds += block["elapsed_seconds"]["individual_tuning"]
            result["elapsed_seconds_so_far"] = time.perf_counter() - started
            result["v2_test_opened"] = False
            if not smoke:
                PROGRESS_PATH.write_text(
                    json.dumps(_jsonable(result), ensure_ascii=False, indent=2),
                    encoding="utf-8")

    if smoke:
        one_split_estimate = (robust_seconds + individual_seconds) * (500 / 12) * 4
        total_estimate = one_split_estimate * len(SPLITS)
        result.update({
            "smoke_elapsed_seconds": time.perf_counter() - started,
            "estimated_full_seconds": total_estimate,
            "estimated_full_under_two_hours": total_estimate < 7200,
            "v2_test_opened": False,
        })
        output_path.write_text(
            json.dumps(_jsonable(result), ensure_ascii=False, indent=2),
            encoding="utf-8")
        print(json.dumps({
            "smoke_elapsed_seconds": result["smoke_elapsed_seconds"],
            "estimated_full_seconds": total_estimate,
            "estimated_full_under_two_hours": result["estimated_full_under_two_hours"],
            "output": str(output_path),
            "v2_test_opened": False,
        }, ensure_ascii=False, indent=2))
        return result

    result["best_p2_cells"] = _best_p2_cells()
    result["elapsed_seconds"] = time.perf_counter() - started
    result["v2_test_opened"] = False
    output_path.write_text(
        json.dumps(_jsonable(result), ensure_ascii=False, indent=2),
        encoding="utf-8")
    _append_supplement(result)
    print(json.dumps({
        "output": str(output_path),
        "report": str(REPORT_PATH),
        "amendment_draft": str(AMENDMENT_PATH),
        "best_p2_cells": len(result["best_p2_cells"]),
        "elapsed_seconds": result["elapsed_seconds"],
        "v2_test_opened": False,
    }, ensure_ascii=False, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    _run(smoke=args.smoke)


if __name__ == "__main__":
    main()