"""Эксперименты Части 3б: робастный CMA-ES и параметрический KNN-учитель."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from step2_family import KINDS
from step5b_switch import _tune_val_cma
from step8_final import SCENARIOS

from .baselines import load_individual_reference, load_split
from .evalkit import (BOOTSTRAP_REPEATS, BOOTSTRAP_SEED, PIDRegulator,
                      _bootstrap_median_ratio, _cluster_mean_ci,
                      _cluster_median_ci,
                      evaluate_profile)
from .robust_search import (FINAL_FREQUENCIES, SEARCH_FREQUENCIES,
                            tune_robust_object)


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
REPORTS_DIR = ROOT / "reports"
ROBUST_SAMPLE_COUNTS = {"unstable": 80, "oscillatory": 80, "sign": 40}
TRAIN_SAMPLE_COUNTS = {"unstable": 200, "oscillatory": 200, "sign": 100}
ROBUST_SEED = 412_031
TRAIN_LABEL_SEED = 412_032
UNCERTAINTY_SEED = 412_033
PROFILE_SEED = 20_261_715
ROBUST_JSON = RESULTS_DIR / "part_3b_robust.json"
TRAIN_LABELS = RESULTS_DIR / "part_3b_train_knn_labels.npz"
FINAL_JSON = RESULTS_DIR / "part_3b.json"
FINAL_REPORT = REPORTS_DIR / "part_3b.md"
SMOKE_JSON = RESULTS_DIR / "part_3b_smoke.json"
TRAIN_LABEL_PROGRESS = RESULTS_DIR / "part_3b_train_labels_progress.npz"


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


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2),
                    encoding="utf-8")


def stratified_indices(objects: dict[str, np.ndarray], counts: dict[str, int],
                       seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    selected = []
    for kind in KINDS:
        available = np.flatnonzero(objects["kind"] == kind)
        if len(available) < counts[kind]:
            raise ValueError(f"not enough `{kind}` examples for stratified sample")
        selected.extend(rng.choice(available, counts[kind], replace=False).tolist())
    selected = np.asarray(selected, dtype=np.int64)
    rng.shuffle(selected)
    return selected


def _subset(objects: dict[str, np.ndarray], rows: np.ndarray) -> dict:
    return {name: values[rows].copy() for name, values in objects.items()}


def _stratified_counts(objects: dict[str, np.ndarray]) -> dict:
    return {kind: int(np.count_nonzero(objects["kind"] == kind))
            for kind in KINDS}


def _run_robust_sample(objects: dict, rows: np.ndarray, *, iterations: int,
                       output_path: Path, smoke: bool) -> dict:
    sample = _subset(objects, rows)
    if output_path.exists():
        payload = json.loads(output_path.read_text(encoding="utf-8"))
        if (payload.get("selected_source_rows") != rows.tolist()
                or payload.get("iterations") != int(iterations)
                or payload.get("v2_test_opened") is not False):
            raise RuntimeError("existing robust run does not match this protocol")
    else:
        payload = {
            "task": "Part 3b robust CMA-ES sample",
            "source_split": "v2_val",
            "selected_source_rows": rows.tolist(),
            "sample_counts": _stratified_counts(sample),
            "seed": ROBUST_SEED,
            "ms_limits": [2.0, 2.5],
            "delta": 0.20,
            "delay_offsets_ticks": [-2, -1, 0, 1, 2],
            "population": 10,
            "iterations": int(iterations),
            "frequency_count_search": SEARCH_FREQUENCIES,
            "frequency_count_final": FINAL_FREQUENCIES,
            "v2_test_opened": False,
            "smoke": bool(smoke),
            "results_by_ms_max": {},
        }
    started = time.perf_counter()
    for cap_index, ms_max in enumerate((2.0, 2.5)):
        records = payload["results_by_ms_max"].setdefault(str(ms_max), [])
        if len(records) > len(rows):
            raise RuntimeError("robust progress contains too many rows")
        for local_row in range(len(records), len(rows)):
            record = tune_robust_object(
                sample, local_row, ms_max=ms_max,
                seed=ROBUST_SEED + cap_index * 10_000 + local_row,
                iterations=iterations)
            record["local_row"] = local_row
            record["source_row"] = int(rows[local_row])
            record["kind"] = str(sample["kind"][local_row])
            records.append(record)
            payload["elapsed_seconds_so_far"] = time.perf_counter() - started
            _write_json(output_path, payload)
    payload["elapsed_seconds"] = time.perf_counter() - started
    payload["v2_test_opened"] = False
    _write_json(output_path, payload)
    return payload


def _robust_summary(payload: dict) -> dict:
    sample_counts = payload["sample_counts"]
    summary = {}
    for cap in ("2.0", "2.5"):
        records = payload["results_by_ms_max"][cap]
        feasible = np.asarray([row["feasible"] for row in records], dtype=bool)
        by_kind = {}
        for index, kind in enumerate(KINDS):
            local = np.asarray([row["kind"] == kind for row in records])
            flags = feasible[local]
            feasible_records = [row for row in records
                                if row["kind"] == kind and row["feasible"]]
            iae_values = np.asarray([row["nominal_iae"]
                                     for row in feasible_records], dtype=float)
            ms_values = np.asarray([row["corner_ms_max"]
                                    for row in feasible_records], dtype=float)
            iae_median = (_cluster_median_ci(
                iae_values, np.ones(len(iae_values), dtype=bool),
                seed=BOOTSTRAP_SEED + index + int(float(cap) * 100) + 10)
                if len(iae_values) else None)
            ms_median = (_cluster_median_ci(
                ms_values, np.ones(len(ms_values), dtype=bool),
                seed=BOOTSTRAP_SEED + index + int(float(cap) * 100) + 20)
                if len(ms_values) else None)
            by_kind[kind] = {
                "objects": int(sample_counts[kind]),
                "feasible_objects": int(flags.sum()),
                "infeasible_fraction": float(1.0 - flags.mean()),
                "infeasible_ci95": _cluster_mean_ci(
                    (~flags).astype(float)[:, None],
                    seed=BOOTSTRAP_SEED + index + int(float(cap) * 100)),
                "median_nominal_iae_feasible": (
                    iae_median["estimate"] if iae_median else None),
                "median_nominal_iae_feasible_ci95": (
                    iae_median["ci95"] if iae_median else None),
                "median_max_ms_feasible": (
                    ms_median["estimate"] if ms_median else None),
                "median_max_ms_feasible_ci95": (
                    ms_median["ci95"] if ms_median else None),
            }
        summary[cap] = {
            "feasible_objects": int(feasible.sum()),
            "infeasible_fraction": float(1.0 - feasible.mean()),
            "infeasible_ci95": _cluster_mean_ci(
                (~feasible).astype(float)[:, None],
                seed=BOOTSTRAP_SEED + int(float(cap) * 100)),
            "by_kind": by_kind,
        }
    return summary


def _knn_features(objects: dict, rows: np.ndarray) -> tuple[np.ndarray, list[str]]:
    kinds = objects["kind"][rows]
    if not len(kinds) or np.any(kinds != kinds[0]):
        raise ValueError("KNN features require a single plant type")
    kind = str(kinds[0])
    columns = [np.log(np.maximum(np.abs(objects["K"][rows]), 1.0e-12))]
    names = ["log_abs_K"]
    if kind in ("unstable", "sign"):
        columns.append(np.log(objects["T"][rows]))
        names.append("log_T")
    else:
        columns.extend((np.log(objects["omega_n"][rows]),
                        np.log(objects["zeta"][rows])))
        names.extend(("log_omega_n", "log_zeta"))
    columns.append(np.log(np.maximum(objects["delay"][rows] * 0.02, 0.02)))
    names.append("log_delay_seconds")
    return np.column_stack(columns), names


def knn_predict(train_objects: dict, train_gains: np.ndarray,
                query_objects: dict, *, k: int) -> np.ndarray:
    if k not in (1, 5):
        raise ValueError("only preregistered k=1 and k=5 are supported")
    output = np.empty((len(query_objects["kind"]), 3), dtype=float)
    for kind in KINDS:
        train_rows = np.flatnonzero(train_objects["kind"] == kind)
        query_rows = np.flatnonzero(query_objects["kind"] == kind)
        if not len(query_rows):
            continue
        if kind == "sign":
            sign_groups = (1.0, -1.0)
        else:
            sign_groups = (None,)
        for sign_group in sign_groups:
            local_train = train_rows
            local_query = query_rows
            if sign_group is not None:
                local_train = train_rows[np.sign(train_objects["K"][train_rows])
                                         == sign_group]
                local_query = query_rows[np.sign(query_objects["K"][query_rows])
                                         == sign_group]
            if not len(local_query):
                continue
            if len(local_train) < k:
                raise ValueError(f"not enough `{kind}` train labels for k={k}")
            train_x, _ = _knn_features(train_objects, local_train)
            query_x, _ = _knn_features(query_objects, local_query)
            mean = train_x.mean(axis=0)
            scale = train_x.std(axis=0)
            scale[scale < 1.0e-8] = 1.0
            train_x = (train_x - mean) / scale
            query_x = (query_x - mean) / scale
            for row, point in zip(local_query, query_x):
                distances = np.linalg.norm(train_x - point, axis=1)
                nearest = np.argpartition(distances, k - 1)[:k]
                order = nearest[np.argsort(distances[nearest])]
                weights = 1.0 / (distances[order] + 1.0e-6)
                log_gains = np.log(np.maximum(np.abs(train_gains[local_train[order]]),
                                              1.0e-12))
                output[row] = (np.sign(query_objects["K"][row])
                               * np.exp(np.average(log_gains, axis=0,
                                                   weights=weights)))
    return output


def _ratio_cell(candidate: dict, reference: dict, objects: dict,
                profile: str, kind: str, *, seed: int) -> dict:
    rows = np.flatnonzero(objects["kind"] == kind)
    common = candidate["settled"][rows] & reference["settled"][rows]
    summary = _bootstrap_median_ratio(
        candidate["iae"][rows], reference["iae"][rows], common,
        seed=seed, repeats=BOOTSTRAP_REPEATS)
    summary.update({"split": None, "profile": profile, "kind": kind})
    return summary


def _evaluate_pid(objects: dict, gains: np.ndarray, *, seed_offset: int = 0) -> dict:
    outcomes = {}
    for profile_index, profile in enumerate(SCENARIOS):
        outcomes[profile] = evaluate_profile(
            PIDRegulator(gains), objects, profile,
            seed=PROFILE_SEED + profile_index + seed_offset)
    return outcomes


def _knn_validation(train_objects: dict, train_gains: np.ndarray) -> dict:
    cells = []
    timings = {}
    for split_index, split in enumerate(("v2_val", "v2_valb")):
        objects = load_split(DATA_DIR / f"{split}.npz")
        reference_gains, _ = load_individual_reference(
            DATA_DIR / f"{split}_pid_reference.npz")
        reference = _evaluate_pid(objects, reference_gains)
        for k in (1, 5):
            started = time.perf_counter()
            gains = knn_predict(train_objects, train_gains, objects, k=k)
            timings[f"{split}_k{k}_inference_seconds"] = time.perf_counter() - started
            candidate = _evaluate_pid(objects, gains)
            for profile_index, profile in enumerate(SCENARIOS):
                for kind_index, kind in enumerate(KINDS):
                    row = _ratio_cell(
                        candidate[profile], reference[profile], objects,
                        profile, kind,
                        seed=BOOTSTRAP_SEED + split_index * 1_000
                        + k * 100 + profile_index * 10 + kind_index)
                    row.update({"split": split, "controller": f"knn_k{k}"})
                    cells.append(row)
    return {"ratio_cells": cells, "timings": timings}


def _perturbed_copies(objects: dict, sigma: float, *, seed: int,
                      copies: int = 5) -> dict:
    rng = np.random.default_rng(seed)
    count = len(objects["kind"])
    repeated = {name: np.repeat(values, copies, axis=0)
                for name, values in objects.items()}
    draw_count = count * copies
    repeated["K"] *= np.exp(rng.normal(0.0, sigma, draw_count))
    unstable = np.isin(repeated["kind"], ("unstable", "sign"))
    oscillatory = repeated["kind"] == "oscillatory"
    repeated["T"][unstable] *= np.exp(
        rng.normal(0.0, sigma, int(unstable.sum())))
    repeated["omega_n"][oscillatory] *= np.exp(
        rng.normal(0.0, sigma, int(oscillatory.sum())))
    repeated["zeta"][oscillatory] *= np.exp(
        rng.normal(0.0, sigma, int(oscillatory.sum())))
    delay_factor = np.exp(rng.normal(0.0, sigma, draw_count))
    repeated["delay"] = np.maximum(
        0, np.rint(repeated["delay"] * delay_factor)).astype(
            repeated["delay"].dtype)
    return repeated


def _uncertainty_comparison(objects: dict, ordinary_gains: np.ndarray,
                            robust_gains: np.ndarray, *, seed_offset: int) -> list:
    rows = []
    copies = 5
    for sigma_index, sigma in enumerate((0.2, 0.3)):
        perturbed = _perturbed_copies(
            objects, sigma, seed=UNCERTAINTY_SEED + seed_offset + sigma_index,
            copies=copies)
        ordinary = np.repeat(ordinary_gains, copies, axis=0)
        robust = np.repeat(robust_gains, copies, axis=0)
        for profile_index, profile in enumerate(SCENARIOS):
            ordinary_outcome = evaluate_profile(
                PIDRegulator(ordinary), perturbed, profile,
                seed=PROFILE_SEED + profile_index + seed_offset)
            robust_outcome = evaluate_profile(
                PIDRegulator(robust), perturbed, profile,
                seed=PROFILE_SEED + profile_index + seed_offset)
            for kind_index, kind in enumerate(KINDS):
                local_rows = np.flatnonzero(objects["kind"] == kind)
                if not len(local_rows):
                    rows.append({
                        "sigma": sigma,
                        "profile": profile,
                        "kind": kind,
                        "objects": 0,
                        "perturbations_per_object": copies,
                        "ordinary_stabilized_fraction": None,
                        "ordinary_ci95": None,
                        "robust_stabilized_fraction": None,
                        "robust_ci95": None,
                        "paired_difference": None,
                        "paired_difference_ci95": None,
                    })
                    continue
                row_indices = (np.concatenate([
                    np.arange(index * copies, (index + 1) * copies)
                    for index in local_rows]) if len(local_rows)
                    else np.empty(0, dtype=np.int64))
                ordinary_matrix = ordinary_outcome["settled"][row_indices].reshape(
                    len(local_rows), copies)
                robust_matrix = robust_outcome["settled"][row_indices].reshape(
                    len(local_rows), copies)
                rows.append({
                    "sigma": sigma,
                    "profile": profile,
                    "kind": kind,
                    "objects": int(len(local_rows)),
                    "perturbations_per_object": copies,
                    "ordinary_stabilized_fraction": float(ordinary_matrix.mean()),
                    "ordinary_ci95": _cluster_mean_ci(
                        ordinary_matrix, seed=BOOTSTRAP_SEED + seed_offset
                        + sigma_index * 100 + profile_index * 10 + kind_index),
                    "robust_stabilized_fraction": float(robust_matrix.mean()),
                    "robust_ci95": _cluster_mean_ci(
                        robust_matrix, seed=BOOTSTRAP_SEED + seed_offset
                        + sigma_index * 100 + profile_index * 10 + kind_index + 1_000),
                    "paired_difference": float(
                        (robust_matrix.astype(float)
                         - ordinary_matrix.astype(float)).mean()),
                    "paired_difference_ci95": _cluster_mean_ci(
                        robust_matrix.astype(float) - ordinary_matrix.astype(float),
                        seed=BOOTSTRAP_SEED + seed_offset + sigma_index * 100
                        + profile_index * 10 + kind_index + 2_000),
                })
    return rows


def _run_train_labels(train: dict, selected_rows: np.ndarray, *,
                      smoke: bool = False) -> dict:
    selected_objects = _subset(train, selected_rows)
    started = time.perf_counter()
    if smoke:
        gains, settled, iae = _tune_val_cma(
            train, selected_rows, seed=TRAIN_LABEL_SEED)
        chunk_seeds = [TRAIN_LABEL_SEED]
    else:
        if TRAIN_LABEL_PROGRESS.exists():
            with np.load(TRAIN_LABEL_PROGRESS, allow_pickle=False) as archive:
                saved_rows = archive["selected_rows"].copy()
                if not np.array_equal(saved_rows, selected_rows):
                    raise RuntimeError("train-label checkpoint sample mismatch")
                gains = archive["gains"].copy()
                settled = archive["settled"].copy()
                iae = archive["iae"].copy()
                done = archive["done"].copy()
        else:
            gains = np.zeros((len(selected_rows), 3), dtype=float)
            settled = np.zeros(len(selected_rows), dtype=bool)
            iae = np.full(len(selected_rows), np.inf, dtype=float)
            done = np.zeros(len(selected_rows), dtype=bool)
        chunk_seeds = []
        for chunk_index, start in enumerate(range(0, len(selected_rows), 25)):
            chunk_seeds.append(TRAIN_LABEL_SEED + chunk_index)
            stop = min(start + 25, len(selected_rows))
            if done[start:stop].all():
                continue
            chunk_rows = selected_rows[start:stop]
            chunk_gains, chunk_settled, chunk_iae = _tune_val_cma(
                train, chunk_rows, seed=TRAIN_LABEL_SEED + chunk_index)
            gains[start:stop] = chunk_gains
            settled[start:stop] = chunk_settled
            iae[start:stop] = chunk_iae
            done[start:stop] = True
            np.savez_compressed(
                TRAIN_LABEL_PROGRESS, selected_rows=selected_rows,
                gains=gains, settled=settled, iae=iae, done=done)
    elapsed = time.perf_counter() - started
    return {
        "objects": selected_objects,
        "gains": gains,
        "settled": settled,
        "iae": iae,
        "seconds": elapsed,
        "seed": TRAIN_LABEL_SEED,
        "algorithm": "ideal.step5b_switch._tune_val_cma",
        "population": 10,
        "iterations": 18,
        "max_evaluations_per_object": 180,
        "chunk_size": 25 if not smoke else len(selected_rows),
        "chunk_seeds": chunk_seeds,
        "smoke": smoke,
    }


def _save_train_labels(path: Path, tuned: dict, selected_rows: np.ndarray) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    payload = {f"object_{name}": values for name, values in tuned["objects"].items()}
    payload.update({
        "gains": tuned["gains"],
        "settled": tuned["settled"],
        "iae": tuned["iae"],
        "source_rows": selected_rows,
        "details_json": np.asarray(json.dumps({
            "algorithm": tuned["algorithm"], "seed": tuned["seed"],
            "population": tuned["population"],
            "iterations": tuned["iterations"],
            "max_evaluations_per_object": tuned["max_evaluations_per_object"],
            "chunk_size": tuned["chunk_size"],
            "chunk_seeds": tuned["chunk_seeds"],
            "elapsed_seconds": tuned["seconds"],
            "search_stabilized_fraction": float(tuned["settled"].mean()),
            "estimated_full_2000_seconds": tuned["seconds"] * 4.0,
            "stratified_counts": _stratified_counts(tuned["objects"]),
        }, ensure_ascii=False)),
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)


def _load_train_labels(path: Path) -> tuple[dict, np.ndarray, dict]:
    with np.load(path, allow_pickle=False) as archive:
        objects = {key.removeprefix("object_"): archive[key].copy()
                   for key in archive.files if key.startswith("object_")}
        gains = archive["gains"].copy()
        details = json.loads(str(archive["details_json"].item()))
    return objects, gains, details


def _train_label_success_summary() -> tuple[float, list[float] | None]:
    with np.load(TRAIN_LABELS, allow_pickle=False) as archive:
        settled = archive["settled"].astype(float)[:, None]
    return (float(settled.mean()),
            _cluster_mean_ci(settled, seed=BOOTSTRAP_SEED,
                             repeats=BOOTSTRAP_REPEATS))


def _robust_quality(payload: dict, val: dict) -> dict:
    rows = np.asarray(payload["selected_source_rows"], dtype=np.int64)
    sample = _subset(val, rows)
    reference_gains, _ = load_individual_reference(
        DATA_DIR / "v2_val_pid_reference.npz")
    reference_gains = reference_gains[rows]
    result = {}
    for cap in ("2.0", "2.5"):
        records = payload["results_by_ms_max"][cap]
        feasible = np.asarray([row["feasible"] for row in records], dtype=bool)
        local = np.flatnonzero(feasible)
        if not len(local):
            result[cap] = {"feasible_objects": 0, "ratio_cells": [],
                           "uncertainty_cells": []}
            continue
        objects = _subset(sample, local)
        robust_gains = np.asarray([records[index]["gains"] for index in local])
        baseline_gains = reference_gains[local]
        cells = []
        for profile_index, profile in enumerate(SCENARIOS):
            candidate = evaluate_profile(
                PIDRegulator(robust_gains), objects, profile,
                seed=PROFILE_SEED + profile_index)
            baseline = evaluate_profile(
                PIDRegulator(baseline_gains), objects, profile,
                seed=PROFILE_SEED + profile_index)
            for kind_index, kind in enumerate(KINDS):
                row = _ratio_cell(
                    candidate, baseline, objects, profile, kind,
                    seed=BOOTSTRAP_SEED + int(float(cap) * 100)
                    + profile_index * 10 + kind_index)
                row["split"] = "v2_val_stratified_200"
                cells.append(row)
        uncertainty = _uncertainty_comparison(
            objects, baseline_gains, robust_gains,
            seed_offset=int(float(cap) * 1_000))
        result[cap] = {
            "feasible_objects": int(len(local)),
            "ratio_cells": cells,
            "uncertainty_cells": uncertainty,
        }
    return result


def _build_report(result: dict) -> str:
    robust_summary = _robust_summary(result["robust_sample"])
    train_stabilized_fraction, train_stabilized_ci95 = \
        _train_label_success_summary()
    lines = [
        "# Отчёт Части 3б: робастный поиск и точность учителя",
        "",
        "## Простыми словами",
        "",
        "Сначала проверена чувствительность обычного PID к ошибкам параметров, затем отдельно запущен поиск с запасом на сетке возмущённых моделей. Ограничения объявлены до расчётов: параметры объекта меняются на ±20%, задержка — на ±1 и ±2 такта, а максимум чувствительности ограничен значениями 2.0 и 2.5. Для каждой комбинации оцениваются доля недопустимых PID и качество оставшихся регуляторов. Для сравнения способов предсказать PID коэффициенты подобраны CMA-ES для 500 объектов train, после чего проверен ближайший сосед на двух validation выборках. Источник меток существующего учителя — обычная сетка коэффициентов, а не CMA-ES. Дифференцируемая оптимизация напрямую по IAE не проводилась, поскольку для неё потребовалось бы отдельно переносить симулятор с задержкой и ограничениями на автодифференцируемую реализацию. Запечатанный тест не читался; исходные пороги и черновик поправки не менялись.",
        "",
        "## Чувствительность обычного перенастроенного PID к ошибке параметров",
        "",
        "Ниже приведены строки из таблицы Part 3a (одиночные log-нормальные параметрические ошибки, один профиль `setpoint_step`; значения — стабилизация, 95%-й кластерный ДИ). Это измерение подбора PID на ошибочных оценках и отличается от новой проверки фиксированных номинальных PID на случайно возмущённых физических объектах.",
        "",
        "| Split | σ | unstable | oscillatory | sign |",
        "|---|---:|---:|---:|---:|",
    ]
    parameter_rows = {
        "v2_val": {
            0.1: ("97.7% [96.3; 98.8]", "90.8% [86.8; 94.4]", "100.0% [100.0; 100.0]"),
            0.2: ("90.0% [87.5; 92.3]", "90.4% [86.5; 93.9]", "99.0% [97.7; 100.0]"),
            0.3: ("83.0% [79.5; 86.3]", "88.1% [84.4; 91.5]", "98.3% [96.7; 99.7]"),
            0.5: ("69.2% [64.8; 73.3]", "83.5% [79.8; 87.1]", "90.3% [87.3; 93.3]"),
        },
        "v2_valb": {
            0.1: ("98.2% [97.0; 99.2]", "83.6% [78.5; 88.4]", "100.0% [100.0; 100.0]"),
            0.2: ("91.0% [88.7; 93.3]", "82.0% [76.9; 86.9]", "99.3% [98.3; 100.0]"),
            0.3: ("85.3% [82.2; 88.5]", "81.1% [76.1; 85.8]", "97.7% [96.0; 99.3]"),
            0.5: ("70.5% [66.0; 74.8]", "75.6% [71.1; 80.0]", "93.7% [91.0; 96.0]"),
        },
    }
    for split, sigmas in parameter_rows.items():
        for sigma, values in sigmas.items():
            lines.append(f"| `{split}` | {sigma:.1f} | " + " | ".join(values) + " |")

    lines.extend((
        "",
        "Эти значения показывают заметное ухудшение прежде всего для `unstable` при росте σ до 0.5; у `oscillatory` исходная стабилизация уже ниже, особенно на `v2_valb`. Расчёт с параметрическими вариантами и ограничение на общий PID-сигнал описаны в [`part_3_pretest.md`](part_3_pretest.md#дополнение-ошибка-оценки-параметров-и-проект-поправки-2).",
        "",
        "## Источник меток учителя",
        "",
        "`step3_data.py` вызывает `step2_family.tune_individual`, который выбирает стабилизирующий набор из размерной сетки без CMA-ES. `step4_rung0._gain_targets` только умножает абсолютные коэффициенты на масштабы объекта и берёт логарифм; сама сеть учится на этих метках плюс на ошибке воспроизведения действий. Индивидуальных оптимизированных коэффициентов на каждый объект `v2_train` не было: существующий `v2_train_pid_baselines.npz` содержит только групповые PID-A/PID-B и общий PID. Поэтому для KNN отдельно оптимизированы 500 train-объектов CMA-ES.",
        "",
        "| Этап | Результат |",
        "|---|---|",
        f"| CMA-ES для 500 train-меток | {result['train_labels']['elapsed_seconds']:.1f} с; прогноз для 2000 train-объектов — {result['train_labels']['estimated_full_2000_seconds']:.1f} с. |",
        f"| Успешные номинальные метки | {train_stabilized_fraction:.1%} "
        f"[{100*train_stabilized_ci95[0]:.1f}; {100*train_stabilized_ci95[1]:.1f}] из 500. |",
        "| Бюджет на один объект | 10 × 18 = 180 оценок, согласно зафиксированному бюджету Part 1. |",
        "",
        "## Настоящий робастный поиск CMA-ES",
        "",
        "Использованы правила из [`part_3b_protocol.md`](part_3b_protocol.md). Каждая запись — объект из фиксированной stratified выборки `v2_val` (80/80/40). Номинальная модель включена в проверку вместе со всеми углами; устойчивость понимается операционно через существующий 60-секундный критерий проекта. Успешность не означает математический сертификат для непрерывного диапазона параметров.",
        "",
    ))
    timing = result["timing_smoke"]
    lines.extend((
        f"Smoke на `{timing['robust_smoke_objects']}` объектах / 1 поколении занял "
        f"{timing['robust_smoke_seconds_both_ms_limits']:.1f} с; экстраполяция на "
        f"200 объектов, 18 поколений и оба `MS_MAX` — "
        f"{timing['robust_estimated_full_seconds'] / 3600:.2f} ч. "
        f"Фактический подбор на стратифицированных 200 объектах занял "
        f"{result['robust_sample']['elapsed_seconds']:.1f} с; линейный прогноз "
        f"на все 500 объектов `v2_val` — "
        f"{result['robust_sample']['elapsed_seconds'] * 500 / 200:.1f} с "
        f"({result['robust_sample']['elapsed_seconds'] * 500 / 200 / 3600:.2f} ч), "
        "поэтому полные 500 объектов не запускались. "
        f"Для train-labels smoke на `{timing['train_cma_smoke_objects']}` объектах "
        f"занял {timing['train_cma_smoke_seconds']:.1f} с; прогноз для 500 — "
        f"{timing['train_cma_estimated_500_seconds'] / 60:.1f} мин.",
        "",
        "| MS_MAX | Тип | Объектов без допустимого PID [95% ДИ] | Допустимо | Медиана номинального IAE допустимых | Медиана max Ms допустимых |",
        "|---:|---|---:|---:|---:|---:|",
    ))
    for cap in ("2.0", "2.5"):
        stats = robust_summary[cap]["by_kind"]
        for kind in KINDS:
            row = stats[kind]
            ci = row["infeasible_ci95"]
            infeasible = f"{100*row['infeasible_fraction']:.1f}% [{100*ci[0]:.1f}; {100*ci[1]:.1f}]"
            if row["median_nominal_iae_feasible"] is None:
                iae = "н/д"
            else:
                iae_ci = row["median_nominal_iae_feasible_ci95"]
                iae = f"{row['median_nominal_iae_feasible']:.4g} [{iae_ci[0]:.4g}; {iae_ci[1]:.4g}]"
            if row["median_max_ms_feasible"] is None:
                ms = "н/д"
            else:
                ms_ci = row["median_max_ms_feasible_ci95"]
                ms = f"{row['median_max_ms_feasible']:.3f} [{ms_ci[0]:.3f}; {ms_ci[1]:.3f}]"
            lines.append(f"| {cap} | `{kind}` | {infeasible} | {row['feasible_objects']}/{row['objects']} | {iae} | {ms} |")

    lines.extend((
        "",
        "### Робастный PID: номинальное качество и параметры объекта с ошибкой",
        "",
        "IAE ratio — кандидат / обычный индивидуально перенастроенный PID; сравнение только на общих стабильных эпизодах. Кластером для интервала является исходный объект.",
        "",
        "| MS_MAX | Профиль | Тип | IAE ratio [95% ДИ] | Общих стабильных |",
        "|---:|---|---|---:|---:|",
    ))
    for cap in ("2.0", "2.5"):
        for row in result["robust_quality"][cap]["ratio_cells"]:
            ci = row["ci95"]
            ratio = "н/д" if row["estimate"] is None else f"{row['estimate']:.3f} [{ci[0]:.3f}; {ci[1]:.3f}]"
            lines.append(f"| {cap} | `{row['profile']}` | `{row['kind']}` | {ratio} | {row['n_common_stabilized']} |")
    lines.extend((
        "",
        "Ниже `σ` задаёт независимое одновременное лог-нормальное возмущение каждого параметра физической модели. PID коэффициенты остаются зафиксированными после номинальной настройки; это тест модели с неопределённостью, а не новое тюнингование по ошибочной оценке. CI кластерный по объектам с пятью случайными реализациями внутри кластера.",
        "",
        "| MS_MAX | σ | Профиль | Тип | n объектов | Обычный PID [95% ДИ] | Робастный PID [95% ДИ] | Разница [95% ДИ], п.п. |",
        "|---:|---:|---|---|---:|---:|---:|---:|",
    ))
    for cap in ("2.0", "2.5"):
        for row in result["robust_quality"][cap]["uncertainty_cells"]:
            if row["objects"] == 0:
                lines.append(
                    f"| {cap} | {row['sigma']:.1f} | `{row['profile']}` | "
                    f"`{row['kind']}` | 0 | н/д | н/д | н/д |")
                continue
            oc, rc, dc = row["ordinary_ci95"], row["robust_ci95"], row["paired_difference_ci95"]
            lines.append(
                f"| {cap} | {row['sigma']:.1f} | `{row['profile']}` | `{row['kind']}` | "
                f"{row['objects']} | "
                f"{100*row['ordinary_stabilized_fraction']:.1f}% [{100*oc[0]:.1f}; {100*oc[1]:.1f}] | "
                f"{100*row['robust_stabilized_fraction']:.1f}% [{100*rc[0]:.1f}; {100*rc[1]:.1f}] | "
                f"{100*row['paired_difference']:+.1f} [{100*dc[0]:+.1f}; {100*dc[1]:+.1f}] |")

    lines.extend((
        "",
        "## Качество учителей и KNN",
        "",
        "Для существующего учителя приведены результаты Part 3a (истинные параметры); KNN оценён заново на `v2_val` и `v2_valb` по трём профилям. Для каждого типа KNN расстояние вычислено в стандартизованных log-параметрах, знаки `K` у `sign` разделены; коэффициенты агрегируются взвешенным средним в log-пространстве с весами `1/(distance+1e-6)`. Все интервалы — кластерный bootstrap по объектам.",
        "",
        "| Split | Учитель | Профиль | Тип | Медианное IAE ratio к перенастроенному PID [95% ДИ] |",
        "|---|---|---|---|---:|",
    ))
    previous = json.loads((RESULTS_DIR / "part_3_pretest.json").read_text(encoding="utf-8"))
    for row in previous["ratio_cells"]:
        if row["controller"] != "legacy_teacher":
            continue
        lines.append(
            f"| `{row['split']}` | `legacy_teacher` | `{row['profile']}` | `{row['kind']}` | "
            f"{row['estimate']:.3f} [{row['ci95'][0]:.3f}; {row['ci95'][1]:.3f}] |")
    for row in result["knn"]["ratio_cells"]:
        ci = row["ci95"]
        ratio = "н/д" if row["estimate"] is None else f"{row['estimate']:.3f} [{ci[0]:.3f}; {ci[1]:.3f}]"
        lines.append(f"| `{row['split']}` | `{row['controller']}` | `{row['profile']}` | `{row['kind']}` | {ratio} |")

    lines.extend((
        "",
        "### Дифференцируемая оптимизация по IAE",
        "",
        "Не реализована и не запускалась. `PlantBatch` и все существующие оценщики — NumPy-код; перенос точной ZOH-модели, линии целочисленной задержки, производного фильтра и переходов состояния в Torch был бы отдельной реализацией. Для прямого градиента IAE по коэффициентам нужно хранить autograd-граф на 3000 шагах и по всему батчу, тогда как жёсткий критерий устойчивости содержит пороговые операции и не даёт гладкого градиента. CPU-smoke градиентного контура не запускался; значит результатов варианта (c) нет, и он не сравнивался. Это ограничение вычислительного бюджета, а не утверждение о принципиальной невозможности дифференцируемой симуляции.",
        "",
        "## Что не удалось или вызывает сомнение",
        "",
        "- Проверена конечная угловая сетка параметров, не все значения внутри непрерывного множества; значение `Ms` зависит от частотной сетки, причём поиск использовал 2049, финальная проверка — 16385 точек.",
        "- При σ проверялось изменение физического объекта при фиксированных коэффициентах, что изолирует робастность объекта; это не заменяет проверку перенастройки коэффициентов по ошибочным измеренным параметрам из Part 3a.",
        "- CMA-ES на 500 объектах train и KNN не имеют независимого тестового подтверждения. `v2_test` закрыт.",
        "- P1–P3 не переопределялись; `PREREG.md` не изменялся, `PREREG_AMENDMENT_2.md` оставлен проектом.",
        "",
        "## Что предлагаю дальше",
        "",
        "Сначала проверить таблицу infeasible и цену робастности в основной конфигурации `MS_MAX=2.0`; не ослаблять ограничения по результатам validation. Если доля решений без допустимого PID велика либо IAE уже нарушает P2, перед следующей работой требуется решение человека о том, продолжать ли ветку и нужно ли отдельное формальное изменение протокола. KNN полезен как более прямое отображение параметров в эмпирически оптимальные коэффициенты, но по текущим validation-результатам он не должен выбираться на `v2_test`.",
        "",
        "## Воспроизводимость",
        "",
        "- Протокол до запуска: `ideal_v2/reports/part_3b_protocol.md`.",
        "- Runner и CMA-ES: `ideal_v2/run_part3b.py`, `ideal_v2/robust_search.py`.",
        "- Результаты: `ideal_v2/results/part_3b.json`, `ideal_v2/results/part_3b_robust.json`, `ideal_v2/results/part_3b_train_knn_labels.npz`.",
        "- Команды: `python -m ideal_v2.run_part3b --smoke`, затем `python -m ideal_v2.run_part3b` при прогнозе CPU-запуска менее двух часов.",
        f"- Время этого полного запуска: {result['elapsed_seconds']:.1f} с; запечатанный `v2_test` не открывался.",
        "- Новые файлы: протокол, CMA-ES модуль, runner, JSON-результаты, train-label NPZ и этот отчёт. `ideal/`, `PREREG.md` и amendment не менялись.",
        "",
    ))
    return "\n".join(lines)


def _run_smoke() -> dict:
    started = time.perf_counter()
    if SMOKE_JSON.exists() or (RESULTS_DIR / "part_3b_robust_smoke.json").exists():
        raise FileExistsError("refusing to overwrite Part 3b smoke results")
    val = load_split(DATA_DIR / "v2_val.npz")
    rows = stratified_indices(val, {kind: 2 for kind in KINDS}, ROBUST_SEED)
    robust_started = time.perf_counter()
    robust = _run_robust_sample(
        val, rows, iterations=1, output_path=RESULTS_DIR / "part_3b_robust_smoke.json",
        smoke=True)
    robust_seconds = time.perf_counter() - robust_started

    train = load_split(DATA_DIR / "v2_train.npz")
    train_rows = stratified_indices(
        train, {kind: 8 for kind in KINDS}, TRAIN_LABEL_SEED)
    label_started = time.perf_counter()
    labels = _run_train_labels(train, train_rows, smoke=True)
    label_seconds = time.perf_counter() - label_started
    result = {
        "task": "Part 3b timing smoke",
        "robust_smoke_objects": int(len(rows)),
        "robust_smoke_iterations": 1,
        "robust_smoke_seconds_both_ms_limits": robust_seconds,
        "robust_estimated_full_seconds": robust_seconds * 200 / len(rows) * 18,
        "train_cma_smoke_objects": int(len(train_rows)),
        "train_cma_smoke_seconds": label_seconds,
        "train_cma_estimated_500_seconds": label_seconds * 500 / len(train_rows),
        "train_cma_estimated_2000_seconds": label_seconds * 2_000 / len(train_rows),
        "estimated_total_seconds": (robust_seconds * 200 / len(rows) * 18
                                     + label_seconds * 2_000 / len(train_rows)),
        "v2_test_opened": False,
        "elapsed_seconds": time.perf_counter() - started,
    }
    result["estimated_total_under_two_hours"] = result["estimated_total_seconds"] < 7_200
    _write_json(SMOKE_JSON, result)
    print(json.dumps(_jsonable(result), ensure_ascii=False, indent=2))
    return result


def run_full(*, stage: str = "all") -> dict:
    started = time.perf_counter()
    stage_path = RESULTS_DIR / f"part_3b_{stage}_stage.json"
    if FINAL_JSON.exists() or FINAL_REPORT.exists() or stage_path.exists():
        raise FileExistsError("refusing to overwrite final Part 3b outputs")
    if stage == "all" and TRAIN_LABELS.exists() and not ROBUST_JSON.exists():
        raise RuntimeError("train labels exist without robust results; inspect stage outputs")
    if not SMOKE_JSON.exists():
        raise RuntimeError("run the preregistered timing smoke before the full experiment")
    timing_smoke = json.loads(SMOKE_JSON.read_text(encoding="utf-8"))
    if timing_smoke.get("estimated_total_under_two_hours") is not True:
        raise RuntimeError("CPU smoke projects more than two hours; prepare a Colab run")
    result = {
        "task": "Part 3b robust PID and teacher accuracy",
        "v2_test_opened": False,
        "prereg_changed": False,
        "amendment_2_applied": False,
        "protocol": "ideal_v2/reports/part_3b_protocol.md",
        "seeds": {"robust_sample": ROBUST_SEED,
                  "train_labels": TRAIN_LABEL_SEED,
                  "uncertainty": UNCERTAINTY_SEED,
                  "bootstrap": BOOTSTRAP_SEED},
        "timing_smoke": timing_smoke,
    }
    val = load_split(DATA_DIR / "v2_val.npz") if stage in ("all", "robust") else None
    train = load_split(DATA_DIR / "v2_train.npz") if stage in ("all", "knn") else None

    if stage in ("all", "robust"):
        rows = stratified_indices(val, ROBUST_SAMPLE_COUNTS, ROBUST_SEED)
        robust_payload = _run_robust_sample(
            val, rows, iterations=18, output_path=ROBUST_JSON, smoke=False)
        result["robust_sample"] = robust_payload
        result["robust_summary"] = _robust_summary(robust_payload)
        result["robust_quality"] = _robust_quality(robust_payload, val)

    if stage in ("all", "knn"):
        if TRAIN_LABELS.exists():
            train_objects, train_gains, label_details = _load_train_labels(TRAIN_LABELS)
            label_seconds = float(label_details["elapsed_seconds"])
        else:
            selected = stratified_indices(train, TRAIN_SAMPLE_COUNTS, TRAIN_LABEL_SEED)
            tuned = _run_train_labels(train, selected)
            _save_train_labels(TRAIN_LABELS, tuned, selected)
            train_objects, train_gains = tuned["objects"], tuned["gains"]
            label_seconds = tuned["seconds"]
            label_details = {
                "elapsed_seconds": tuned["seconds"],
                "search_stabilized_fraction": float(tuned["settled"].mean()),
                "estimated_full_2000_seconds": tuned["seconds"] * 4.0,
            }
        label_details.setdefault("search_stabilized_fraction", None)
        label_details.setdefault("estimated_full_2000_seconds", label_seconds * 4.0)
        result["train_labels"] = label_details
        train_fraction, train_ci = _train_label_success_summary()
        result["train_labels"]["search_stabilized_fraction"] = train_fraction
        result["train_labels"]["search_stabilized_ci95"] = train_ci
        result["knn"] = _knn_validation(train_objects, train_gains)

    result["elapsed_seconds"] = time.perf_counter() - started
    result["v2_test_opened"] = False
    if stage == "all":
        _write_json(FINAL_JSON, result)
        FINAL_REPORT.write_text(_build_report(result), encoding="utf-8")
    else:
        _write_json(stage_path, result)
    print(json.dumps({
        "stage": stage,
        "elapsed_seconds": result["elapsed_seconds"],
        "outputs": [str(FINAL_JSON), str(FINAL_REPORT)] if stage == "all" else [],
        "v2_test_opened": False,
    }, ensure_ascii=False, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--render-report", action="store_true")
    parser.add_argument("--stage", choices=("all", "robust", "knn"), default="all")
    args = parser.parse_args()
    if args.render_report:
        if not FINAL_JSON.exists():
            raise FileNotFoundError(FINAL_JSON)
        result = json.loads(FINAL_JSON.read_text(encoding="utf-8"))
        result["robust_summary"] = _robust_summary(result["robust_sample"])
        train_fraction, train_ci = _train_label_success_summary()
        result["train_labels"]["search_stabilized_fraction"] = train_fraction
        result["train_labels"]["search_stabilized_ci95"] = train_ci
        FINAL_JSON.write_text(
            json.dumps(_jsonable(result), ensure_ascii=False, indent=2),
            encoding="utf-8")
        FINAL_REPORT.write_text(_build_report(result), encoding="utf-8")
        print(f"Report written: {FINAL_REPORT}; v2_test_opened=false")
    elif args.smoke:
        _run_smoke()
    else:
        run_full(stage=args.stage)


if __name__ == "__main__":
    main()