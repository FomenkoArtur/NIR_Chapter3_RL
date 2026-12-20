"""Evaluate the deterministic uncertainty-aware PID fallback on validation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from step2_family import KINDS

from .baselines import load_individual_reference, load_split
from .hybrid_v2 import (GAIN_SCALES, gain_magnitude_limits,
                        select_robust_gains)
from .run_part3b import SCENARIOS
from . import run_part4b as part4b


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
PART4B_LABELS = RESULTS_DIR / "part_4a_cma_labels.npz"
PROTOCOL_PATH = ROOT / "reports" / "part_6b_protocol.md"
REPORT_PATH = ROOT / "reports" / "part_6b.md"
RESULT_PATH = RESULTS_DIR / "part_6b.json"
SMOKE_PATH = RESULTS_DIR / "part_6b_smoke.json"
PROGRESS_PATH = RESULTS_DIR / "part_6b_progress.json"
CACHE_DIR = RESULTS_DIR / "part6b_v2"
NOISES = (0.0, 0.005, 0.01, 0.02)
BOOTSTRAP_SEED = 20_261_217
CONTROLLERS = ("cnn_knn_unscaled", "robust_hybrid", "individual_pid")


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(_jsonable(payload), ensure_ascii=False,
                                    indent=2), encoding="utf-8")
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _condition_cache_path(split: str, noise_index: int, profile: str) -> Path:
    return CACHE_DIR / f"{split}_n{noise_index}_{profile}.npz"


def _condition_seed(split_index: int, noise_index: int,
                    profile_index: int) -> int:
    return part4b._condition_seed(split_index, noise_index, profile_index)


def _load_label_table(train: dict) -> tuple[np.ndarray, dict]:
    if not PART4B_LABELS.exists():
        raise FileNotFoundError(f"CMA-ES train labels missing: {PART4B_LABELS}")
    with np.load(PART4B_LABELS, allow_pickle=False) as archive:
        labels = archive["gains"].astype(float, copy=True)
        rows = archive["source_rows"].copy()
    expected = np.arange(len(train["kind"]), dtype=rows.dtype)
    if labels.shape != (len(train["kind"]), 3) or not np.array_equal(rows, expected):
        raise RuntimeError("CMA-ES gains are not aligned with v2_train")
    if not np.isfinite(labels).all():
        raise ValueError("CMA-ES gains contain non-finite values")
    return labels, gain_magnitude_limits(train, labels)


def _load_cached_estimates(split: str, noise_index: int,
                           profile: str) -> dict:
    path = part4b._estimate_cache_path(split, noise_index, profile)
    if not path.exists():
        raise FileNotFoundError(f"Part 4b parameter cache missing: {path}")
    estimates = part4b._load_estimates(path)
    required = ("cnn_params", "uncertainty")
    if any(name not in estimates for name in required):
        raise RuntimeError(f"incomplete Part 4b estimates: {path}")
    return estimates


def _controller_gains(train: dict, labels: np.ndarray, objects: dict,
                      estimates: dict, limits: dict) -> tuple[np.ndarray, dict]:
    count = len(objects["kind"])
    if estimates["cnn_params"].shape != (count, len(part4b.PARAM_NAMES)):
        raise ValueError("CNN parameter estimates do not match split size")
    if estimates["uncertainty"].shape != (count,):
        raise ValueError("NLS uncertainty does not match split size")
    query = part4b._estimate_to_object(objects, estimates["cnn_params"])
    query, projection_counts = part4b._project_query_to_train(train, query)
    gains = part4b._knn_predict(train, labels, query, k=1)
    filtered = select_robust_gains(
        query, gains, estimates["uncertainty"], limits=limits)
    return gains, {**filtered, "query": query,
                   "projection_counts": projection_counts}


def _load_condition_cache(path: Path) -> tuple[dict, dict]:
    with np.load(path, allow_pickle=False) as archive:
        data = {name: archive[name].copy() for name in archive.files}
    outcomes = {}
    for controller in CONTROLLERS:
        outcomes[controller] = {
            field: data[f"{controller}__{field}"]
            for field in ("settled", "iae", "peak_y", "cold_peak",
                          "max_abs_u", "max_delta_u")
        }
    diagnostics = {
        name: data[name] for name in
        ("selected_scale", "robust_feasible", "max_ms", "corner_count",
         "uncertainty_radius", "uncertainty")
    }
    return outcomes, diagnostics


def _save_condition_cache(path: Path, outcomes: dict,
                          diagnostics: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {}
    for controller, values in outcomes.items():
        for field, array in values.items():
            payload[f"{controller}__{field}"] = np.asarray(array)
    payload.update({name: np.asarray(value) for name, value in diagnostics.items()})
    np.savez_compressed(path, **payload)


def _run_condition(train: dict, labels: np.ndarray, limits: dict,
                   split: str, split_index: int, noise_index: int,
                   profile: str, profile_index: int,
                   *, rows: np.ndarray | None = None,
                   force: bool = False) -> tuple[dict, dict]:
    path = _condition_cache_path(split, noise_index, profile)
    if path.exists() and not force and rows is None:
        return _load_condition_cache(path)

    full_objects = load_split(DATA_DIR / f"{split}.npz")
    selected_rows = (np.arange(len(full_objects["kind"]), dtype=np.int64)
                     if rows is None else np.asarray(rows, dtype=np.int64))
    objects = {name: values[selected_rows].copy()
               for name, values in full_objects.items()}
    estimates = _load_cached_estimates(split, noise_index, profile)
    estimates = {name: values[selected_rows].copy()
                 if isinstance(values, np.ndarray)
                 and values.ndim > 0 and len(values) == len(full_objects["kind"])
                 else values for name, values in estimates.items()}

    gains, filtered = _controller_gains(train, labels, objects, estimates, limits)
    individual, _ = load_individual_reference(
        DATA_DIR / f"{split}_pid_reference.npz")
    individual = individual[selected_rows]
    seed = _condition_seed(split_index, noise_index, profile_index)
    evaluated = part4b._evaluate_many(
        objects,
        {"cnn_knn_unscaled": gains,
         "robust_hybrid": filtered["gains"],
         "individual_pid": individual},
        profile=profile, noise=NOISES[noise_index], seed=seed)
    diagnostics = {
        "selected_scale": filtered["selected_scale"],
        "robust_feasible": filtered["robust_feasible"],
        "max_ms": filtered["max_ms"],
        "corner_count": filtered["corner_count"],
        "uncertainty_radius": filtered["uncertainty_radius"],
        "uncertainty": estimates["uncertainty"],
    }
    if rows is None:
        _save_condition_cache(path, evaluated, diagnostics)
    return evaluated, diagnostics


def _condition_summary(split: str, noise_index: int, profile: str,
                       objects: dict, diagnostics: dict) -> list[dict]:
    rows_out = []
    for kind in KINDS:
        rows = np.flatnonzero(objects["kind"] == kind)
        if not rows.size:
            continue
        scales = diagnostics["selected_scale"][rows]
        feasibility = diagnostics["robust_feasible"][rows]
        max_ms = diagnostics["max_ms"][rows]
        uncertainty = diagnostics["uncertainty"][rows]
        rows_out.append({
            "split": split, "noise_std": NOISES[noise_index],
            "profile": profile, "kind": kind, "objects": int(len(rows)),
            "robust_feasible_fraction": float(feasibility.mean()),
            "scale_mean": float(scales.mean()),
            "scale_median": float(np.median(scales)),
            "scale_counts": {str(scale): int(np.count_nonzero(scales == scale))
                             for scale in GAIN_SCALES},
            "max_ms_median": float(np.median(max_ms)),
            "max_ms_p95": float(np.quantile(max_ms, 0.95)),
            "uncertainty_median": float(np.median(uncertainty)),
            "uncertainty_infinite_fraction": float((~np.isfinite(uncertainty)).mean()),
        })
    return rows_out


def _fmt_ci(value, ci, *, percent=False) -> str:
    if value is None or ci is None:
        return "н/д"
    multiplier = 100.0 if percent else 1.0
    suffix = "%" if percent else ""
    return (f"{float(value) * multiplier:.1f}{suffix} "
            f"[{float(ci[0]) * multiplier:.1f}{suffix}; "
            f"{float(ci[1]) * multiplier:.1f}{suffix}]")


def _build_report(result: dict) -> str:
    summaries = result["summaries"]
    lines = [
        "# Отчёт запасной гибридной ветки B",
        "",
        "## Простыми словами",
        "",
        "После провала прямой CNN-регуляции проверена согласованная запасная схема: CNN оценивает параметры объекта по истории, а коэффициенты PID выбираются детерминированной таблицей, а не напрямую сетью. Для снижения риска расчёт коэффициентов ограничен train-диапазонами и проходит конечную проверку устойчивости и максимума чувствительности на возмущённых параметрах. Чем больше оценённая неопределённость, тем шире проверяемый диапазон модели. Результаты сопоставлены с тем же CNN→KNN без safety-filter и с индивидуально настроенным PID на двух validation-выборках. Это проверка только на синтетических объектах; тестовая выборка не открывалась. Отрицательный результат не скрывается, а конечные проверки не называются доказательством робастности.",
        "",
        "## Протокол и входы",
        "",
        f"- Правила до запуска: `ideal_v2/reports/part_6b_protocol.md`; CMA-ES train метки: `{PART4B_LABELS.relative_to(ROOT.parent)}`.",
        f"- Seed evaluation из Части 4б; bootstrap — `{BOOTSTRAP_SEED}`, 10 000 кластерных повторов.",
        f"- `v2_test_opened=false`; prereg-файлы не изменены: `{result['prereg_unchanged']}`.",
        f"- Полный прогон занял {result['elapsed_seconds']:.1f} с; входные hashes приведены в JSON.",
        "- Uncertainty — локальная NLS covariance, а не neural ensemble uncertainty; finite corner screen и частотная сетка не являются формальным сертификатом.",
        "",
        "## P1: стабилизация без шума",
        "",
        "Доли агрегированы по трём профилям; критерий P1 неизменен: ≥97% суммарно и ≥95% в каждом типе.",
        "",
        "| Split | Метод | Тип | Доля [95% ДИ] | Порог | Точечный критерий | Нижняя граница ДИ проходит |",
        "|---|---|---|---:|---:|---|---|",
    ]
    for row in summaries["p1"]:
        if row["strategy"] not in ("cnn_knn_unscaled", "robust_hybrid", "individual_pid"):
            continue
        target = float(row["threshold"])
        lines.append(
            f"| `{row['split']}` | `{row['strategy']}` | `{row['kind']}` | "
            f"{_fmt_ci(row['stabilized_fraction'], row['ci95'], percent=True)} | "
            f"{target:.0%} | {'да' if row['pass_point'] else 'нет'} | "
            f"{'да' if row['ci95'][0] >= target else 'нет'} |")

    lines.extend((
        "", "## P3: шум измерений", "",
        "Пороговые уровни остаются 95%, 90% и 85% при σy=0.5%, 1% и 2% соответственно.",
        "",
        "| Split | Метод | σy | Доля [95% ДИ] | Порог | Точечный критерий | Нижняя граница ДИ проходит |",
        "|---|---|---:|---:|---:|---|---|",
    ))
    for row in summaries["p3"]:
        if row["strategy"] not in ("cnn_knn_unscaled", "robust_hybrid", "individual_pid"):
            continue
        target = float(row["threshold"])
        lines.append(
            f"| `{row['split']}` | `{row['strategy']}` | {row['noise_std']:.2%} | "
            f"{_fmt_ci(row['stabilized_fraction'], row['ci95'], percent=True)} | "
            f"{target:.0%} | {'да' if row['pass_point'] else 'нет'} | "
            f"{'да' if row['ci95'][0] >= target else 'нет'} |")

    lines.extend((
        "", "## P2: отношение IAE к индивидуальному PID", "",
        "Медиана считается на общих стабилизированных эпизодах; P2 требует ≤1.30 и верхнюю границу 95% ДИ ≤1.50.",
        "",
        "| Split | Метод | Профиль | Тип | N общих settled | Медиана [95% ДИ] | P2 |",
        "|---|---|---|---|---:|---:|---|",
    ))
    for row in summaries["p2"]:
        if (row["strategy"] not in ("cnn_knn_unscaled", "robust_hybrid")
                or row["noise_std"] != 0.0):
            continue
        estimate = row["estimate"]
        ci = row["ci95"]
        passed = (estimate is not None and ci is not None
                  and estimate <= 1.30 and ci[1] <= 1.50)
        ratio_text = ("н/д" if estimate is None or ci is None else
                      f"{estimate:.3f} [{ci[0]:.3f}; {ci[1]:.3f}]")
        lines.append(
            f"| `{row['split']}` | `{row['strategy']}` | `{row['profile']}` | "
            f"`{row['kind']}` | {row['n_common_stabilized']} | "
            f"{ratio_text} | {'да' if passed else 'нет'} |")

    lines.extend((
        "", "## Работа safety-filter", "",
        "Доля `feasible` означает прохождение всех проверенных возмущённых объектов и Ms; при отсутствии допустимого масштаба применялся fallback scale 0.5, помеченный как infeasible.",
        "",
        "| Split | Шум | Профиль | Тип | Feasible | Средний scale | Медиана Ms p95 | Медиана uncertainty |",
        "|---|---:|---|---|---:|---:|---:|---:|",
    ))
    for row in result["filter_diagnostics"]:
        lines.append(
            f"| `{row['split']}` | {row['noise_std']:.2%} | `{row['profile']}` | "
            f"`{row['kind']}` | {row['robust_feasible_fraction']:.1%} | "
            f"{row['scale_mean']:.3f} | {row['max_ms_p95']:.3f} | "
            f"{row['uncertainty_median']:.3g} |")

    lines.extend((
        "", "## Вывод и ограничения", "",
        "- Результаты `v2_val` и `v2_valb` не являются финальной оценкой и не открывают право на тест автоматически.",
        "- В таблице отдельно показано, сколько случаев прошло конечную safety-проверку; fallback на 0.5 при infeasible не считается безопасным решением.",
        "- Это фильтр по дискретной сетке углов, а не сертификат для всех параметров; дополнительно uncertainty получена из локального NLS fit, который может быть некалиброван.",
        "- PREREG и amendment 2 не менялись; критерии P1/P2/P3 не переопределялись.",
        "",
        "## Файлы и воспроизведение",
        "",
        "- Код: `ideal_v2/hybrid_v2.py`, `ideal_v2/run_part6b.py`; тесты: `ideal_v2/tests/test_part6b.py`.",
        "- Smoke: `python -m ideal_v2.run_part6b --smoke`; полный прогон: `python -m ideal_v2.run_part6b --full`; пересборка markdown из результата: `python -m ideal_v2.run_part6b --render-report`.",
        "- Результаты и кэши находятся в `ideal_v2/results/`; `v2_test_opened=false`.",
        "",
    ))
    return "\n".join(lines)


def _source_hashes(cnn_details: dict) -> dict:
    checkpoint = Path(cnn_details["checkpoint"])
    if not checkpoint.is_absolute():
        checkpoint = ROOT.parent / "ideal" / "data" / checkpoint.name
    paths = {
        "cnn_checkpoint": checkpoint,
        "cnn_selection": ROOT.parent / "ideal" / "data" / "step5c_selection.json",
        "pid_gain_policy": ROOT.parent / "ideal" / "data" / "rung0_model.npz",
        "cma_labels": PART4B_LABELS,
        "v2_train": DATA_DIR / "v2_train.npz",
        "v2_val": DATA_DIR / "v2_val.npz",
        "v2_valb": DATA_DIR / "v2_valb.npz",
    }
    return {name: {"path": str(path), "sha256": _sha256(path),
                   "size_bytes": path.stat().st_size}
            for name, path in paths.items()}


def _smoke() -> dict:
    started = time.perf_counter()
    train, labels, cnn = part4b._load_cnn_and_labels()
    labels, limits = _load_label_table(train)
    objects = load_split(DATA_DIR / "v2_val.npz")
    rows = np.concatenate([
        np.flatnonzero(objects["kind"] == kind)[:5] for kind in KINDS])
    objects = {name: values[rows].copy() for name, values in objects.items()}
    estimates = _load_cached_estimates("v2_val", NOISES.index(0.01), SCENARIOS[0])
    estimates = {name: values[rows].copy()
                 if isinstance(values, np.ndarray) and values.ndim > 0
                 and len(values) == 500 else values
                 for name, values in estimates.items()}
    gains, filtered = _controller_gains(train, labels, objects, estimates, limits)
    evaluated = part4b._evaluate_many(
        objects,
        {"cnn_knn_unscaled": gains, "robust_hybrid": filtered["gains"]},
        profile=SCENARIOS[0], noise=0.01,
        seed=_condition_seed(0, NOISES.index(0.01), 0))
    elapsed = time.perf_counter() - started
    result = {
        "task": "Part 6b robust hybrid smoke",
        "sample_objects": int(len(rows)),
        "condition": {"split": "v2_val", "noise_std": 0.01,
                      "profile": SCENARIOS[0]},
        "elapsed_seconds": elapsed,
        "estimated_full_filter_seconds": elapsed * 2 * 4 * len(SCENARIOS)
        * (500 / len(rows)),
        "selected_scale_counts": {
            str(scale): int(np.count_nonzero(filtered["selected_scale"] == scale))
            for scale in GAIN_SCALES},
        "robust_feasible_fraction": float(filtered["robust_feasible"].mean()),
        "max_abs_gain": float(np.max(np.abs(filtered["gains"]))),
        "controller_settled": {
            name: float(values["settled"].mean())
            for name, values in evaluated.items()},
        "v2_test_opened": False,
        "prereg_unchanged": True,
    }
    _write_json(SMOKE_PATH, result)
    print(json.dumps(_jsonable(result), ensure_ascii=False, indent=2))
    return result


def _full() -> dict:
    if not PROTOCOL_PATH.exists():
        raise FileNotFoundError("write part_6b_protocol.md before full evaluation")
    started = time.perf_counter()
    prereg_before = {
        name: _sha256(ROOT / name)
        for name in ("PREREG.md", "PREREG_AMENDMENT_2.md")}
    train, labels, cnn = part4b._load_cnn_and_labels()
    labels, limits = _load_label_table(train)
    outcomes_by_key = {}
    diagnostics = []
    total_conditions = 2 * len(NOISES) * len(SCENARIOS)
    completed = 0

    for split_index, split in enumerate(("v2_val", "v2_valb")):
        objects = load_split(DATA_DIR / f"{split}.npz")
        for noise_index, noise in enumerate(NOISES):
            for profile_index, profile in enumerate(SCENARIOS):
                result, condition_diagnostics = _run_condition(
                    train, labels, limits, split, split_index, noise_index,
                    profile, profile_index)
                diagnostics.extend(_condition_summary(
                    split, noise_index, profile, objects, condition_diagnostics))
                for controller, values in result.items():
                    outcomes_by_key[(split, noise_index, profile, controller)] = values
                completed += 1
                _write_json(PROGRESS_PATH, {
                    "completed_conditions": completed,
                    "total_conditions": total_conditions,
                    "last_condition": [split, noise, profile],
                    "v2_test_opened": False,
                })
                print(f"[{completed}/{total_conditions}] {split} σ={noise:g} {profile}")

    summaries = part4b._strategy_summaries(
        {split: load_split(DATA_DIR / f"{split}.npz")
         for split in ("v2_val", "v2_valb")}, outcomes_by_key)
    prereg_after = {
        name: _sha256(ROOT / name)
        for name in ("PREREG.md", "PREREG_AMENDMENT_2.md")}
    result = {
        "task": "Part 6b: uncertainty-aware deterministic PID fallback",
        "protocol": str(PROTOCOL_PATH.relative_to(ROOT.parent)),
        "seeds": {"base": part4b.SEED,
                  "bootstrap": BOOTSTRAP_SEED,
                  "bootstrap_repeats": part4b.BOOTSTRAP_REPEATS_FIXED},
        "noise_levels": list(NOISES),
        "profiles": list(SCENARIOS),
        "controllers": list(CONTROLLERS),
        "filter_diagnostics": diagnostics,
        "summaries": summaries,
        "input_hashes": _source_hashes(cnn["details"]),
        "elapsed_seconds": time.perf_counter() - started,
        "v2_test_opened": False,
        "prereg_unchanged": prereg_before == prereg_after,
        "prereg_sha256_before": prereg_before,
        "prereg_sha256_after": prereg_after,
    }
    _write_json(RESULT_PATH, result)
    REPORT_PATH.write_text(_build_report(result), encoding="utf-8")
    print(json.dumps({
        "elapsed_seconds": result["elapsed_seconds"],
        "report": str(REPORT_PATH),
        "result": str(RESULT_PATH),
        "v2_test_opened": False,
        "prereg_unchanged": result["prereg_unchanged"],
    }, ensure_ascii=False, indent=2))
    return result


def _render_saved_report() -> None:
    result = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
    _, _, cnn = part4b._load_cnn_and_labels()
    result["input_hashes"] = _source_hashes(cnn["details"])
    _write_json(RESULT_PATH, result)
    REPORT_PATH.write_text(_build_report(result), encoding="utf-8")
    print(f"Report regenerated from cached results: {REPORT_PATH}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke", action="store_true")
    group.add_argument("--full", action="store_true")
    group.add_argument("--render-report", action="store_true")
    args = parser.parse_args(argv)
    if args.smoke:
        _smoke()
    elif args.full:
        _full()
    else:
        _render_saved_report()


if __name__ == "__main__":
    main()