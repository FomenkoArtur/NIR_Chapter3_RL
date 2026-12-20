"""Бюджетная диагностика идентификации и пробных сигналов Части 4в."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from step2_family import KINDS
from step5_adapt import PROBE_U, _infer_encoder, _window

from . import evalkit
from .baselines import load_individual_reference, load_split
from .evalkit import DT, PIDRegulator
from .part4c_core import (PARAMETERS_BY_KIND, bootstrap_summary, fisher_crlb,
                          probe_candidates, relative_parameter_error,
                          true_coordinates)
from .run_part3b import SCENARIOS
from .run_part4a import (_cnn_parameter_dict, _fit_nonlinear_least_squares,
                         _simulate_zoh_window, _write_json)
from . import run_part4b as part4b


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
REPORTS_DIR = ROOT / "reports"
PART4B_PATH = RESULTS_DIR / "part_4b.json"
PART3C_PATH = RESULTS_DIR / "part_3c.json"
SMOKE_PATH = RESULTS_DIR / "part_4c_smoke.json"
RESULT_PATH = RESULTS_DIR / "part_4c.json"
PROGRESS_PATH = RESULTS_DIR / "part_4c_progress.json"
PROBE_PROGRESS_PATH = RESULTS_DIR / "part_4c_probe_full_progress.json"
ONLINE_PROGRESS_PATH = RESULTS_DIR / "part_4c_online_progress.json"
REPORT_PATH = REPORTS_DIR / "part_4c.md"
CALIBRATION_SVG = REPORTS_DIR / "part_4c_uncertainty_calibration.svg"

SEED = 41_207_000
BOOTSTRAP_SEED = 20_261_217
BOOTSTRAP_REPEATS = 10_000
NOISE_CURVE = (0.0, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02)
NEW_NOISES = (0.0025, 0.0075, 0.015)
SIGNAL_NOISES = (0.005, 0.01, 0.02)
P3_TARGETS = {0.005: 0.95, 0.01: 0.90, 0.02: 0.85}
ID_TICKS = (300, 1000, 2990)
IDENT_NOISES = (0.0, 0.005)
METHODS = {
    "exact_teacher_knn1": "точный teacher → KNN",
    "cnn_params_knn1": "CNN → KNN",
    "nls_params_knn1": "МНК → KNN",
    "nls_pi_fallback": "гибрид с ПИ-резервом",
    "canonical_cnn": "каноническая CNN",
    "individual_pid": "индивидуальный PID",
    "adaptive": "NLS→KNN онлайн",
    "frozen_cnn_knn": "CNN→KNN замороженный",
}


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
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


def _objects_subset(objects: dict, rows: np.ndarray) -> dict:
    return {name: values[rows].copy() for name, values in objects.items()}


def _load_sigma_star() -> dict:
    payload = json.loads(PART3C_PATH.read_text(encoding="utf-8"))
    result = {}
    for split in ("v2_val", "v2_valb"):
        for kind, by_parameter in payload["parameter_error_budget"][split].items():
            if kind == "overall":
                continue
            for parameter, item in by_parameter.items():
                limit = item.get("sigma_limit", {})
                estimate = limit.get("estimate")
                if estimate is not None:
                    result[(split, kind, parameter)] = {
                        "estimate": float(estimate),
                        "ci95": [float(value) for value in limit.get("ci95", [])],
                        "censoring": limit.get("censoring", "crossing"),
                    }
    return result


def _cluster_mean(values: np.ndarray, objects: dict, *, seed: int,
                  rows: np.ndarray | None = None) -> dict:
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    if rows is None:
        rows = np.arange(len(objects["kind"]), dtype=np.int64)
    groups = part4b._physical_groups(objects, rows)
    local_index = {int(row): index for index, row in enumerate(rows)}
    cluster = np.asarray([
        np.nanmean(values[[local_index[int(row)] for row in group]], axis=0)
        for group in groups
    ])
    rng = np.random.default_rng(seed)
    samples = np.empty(BOOTSTRAP_REPEATS, dtype=float)
    for start in range(0, BOOTSTRAP_REPEATS, 256):
        count = min(256, BOOTSTRAP_REPEATS - start)
        picks = rng.integers(0, len(cluster), size=(count, len(cluster)))
        samples[start:start + count] = cluster[picks].mean(axis=(1, 2))
    ci = np.quantile(samples, [0.025, 0.975])
    return {"estimate": float(cluster.mean()),
            "ci95": [float(ci[0]), float(ci[1])],
            "n_clusters": int(len(cluster))}


def _stratified_overall(flags: np.ndarray, objects: dict, *, seed: int) -> dict:
    weights = {"unstable": 0.4, "oscillatory": 0.4, "sign": 0.2}
    grouped = {}
    point = 0.0
    for kind in KINDS:
        rows = np.flatnonzero(objects["kind"] == kind)
        matrix = np.asarray(flags)[rows]
        cluster = _cluster_mean(matrix, objects, seed=seed, rows=rows)
        point += weights[kind] * cluster["estimate"]
        groups = part4b._physical_groups(objects, rows)
        local_index = {int(row): index for index, row in enumerate(rows)}
        grouped[kind] = np.asarray([
            np.asarray(flags)[[local_index[int(row)] for row in group]].mean()
            for group in groups], dtype=float)
    rng = np.random.default_rng(seed)
    samples = np.zeros(BOOTSTRAP_REPEATS, dtype=float)
    for start in range(0, BOOTSTRAP_REPEATS, 256):
        count = min(256, BOOTSTRAP_REPEATS - start)
        for kind in KINDS:
            values = grouped[kind]
            picks = rng.integers(0, len(values), size=(count, len(values)))
            samples[start:start + count] += weights[kind] * values[picks].mean(axis=1)
    ci = np.quantile(samples, [0.025, 0.975])
    return {"estimate": float(point), "ci95": [float(ci[0]), float(ci[1])],
            "n_clusters": int(sum(len(v) for v in grouped.values()))}


def _summarize_outcomes(objects: dict, outcomes: dict[str, dict], *,
                        split: str, noise: float, seed: int) -> list[dict]:
    result = []
    for method, profiles in outcomes.items():
        flags = np.column_stack([profiles[name]["settled"] for name in SCENARIOS])
        overall = _stratified_overall(flags, objects, seed=seed)
        result.append({"split": split, "noise_std": float(noise), "method": method,
                       "kind": "overall", **overall})
        for kind_index, kind in enumerate(KINDS):
            rows = np.flatnonzero(objects["kind"] == kind)
            rate = _cluster_mean(flags[rows], objects,
                                 seed=seed + kind_index + 1, rows=rows)
            result.append({"split": split, "noise_std": float(noise),
                           "method": method, "kind": kind,
                           **rate})
    return result


def _existing_rates(part4b_result: dict) -> list[dict]:
    rows = part4b_result["summaries"]["aggregates"]
    return [dict(row, method=row["strategy"], estimate=row["stabilized_fraction"])
            for row in rows if row["strategy"] in METHODS]


def _new_noise_conditions(train: dict, labels: np.ndarray, cnn: dict,
                          part4b_result: dict) -> tuple[list[dict], dict]:
    objects_by_split = {
        split: load_split(DATA_DIR / f"{split}.npz")
        for split in ("v2_val", "v2_valb")
    }
    threshold = float(part4b_result["uncertainty_selection"]["selected_threshold"])
    pi = part4b_result["pi_selection"]
    extra_rows = []
    elapsed = 0.0
    for split_index, split in enumerate(("v2_val", "v2_valb")):
        objects = objects_by_split[split]
        individual = load_individual_reference(
            DATA_DIR / f"{split}_pid_reference.npz")[0]
        for noise_index, noise in enumerate(NEW_NOISES, start=4):
            condition_started = time.perf_counter()
            seed = SEED + split_index * 100_000 + noise_index * 1_000
            estimate = part4b._estimate_condition(
                objects, model=cnn["model"], scales=cnn["scales"],
                target_mean=cnn["target_mean"], target_scale=cnn["target_scale"],
                policy=cnn["policy"], profile=SCENARIOS[0], noise=noise,
                seed=seed)
            exact = part4b._knn_predict(train, labels, objects, k=1)
            cnn_query, _ = part4b._project_query_to_train(
                train, part4b._estimate_to_object(objects, estimate["cnn_params"]))
            nls_query, _ = part4b._project_query_to_train(
                train, part4b._estimate_to_object(objects, estimate["nls_params"]))
            cnn_gains = part4b._knn_predict(train, labels, cnn_query, k=1)
            nls_gains = part4b._knn_predict(train, labels, nls_query, k=1)
            hybrid = nls_gains.copy()
            fallback = ((objects["kind"] == "oscillatory")
                        & (estimate["uncertainty"] > threshold))
            hybrid[fallback] = [pi["Kp"], pi["Ki"], 0.0]
            controllers = {
                "individual_pid": individual,
                "canonical_cnn": cnn["regulator"],
                "exact_teacher_knn1": exact,
                "cnn_params_knn1": cnn_gains,
                "nls_params_knn1": nls_gains,
                "nls_pi_fallback": hybrid,
            }
            per_method = {name: {} for name in controllers}
            for profile_index, profile in enumerate(SCENARIOS):
                profile_seed = seed
                outcomes = part4b._evaluate_many(
                    objects, controllers, profile=profile, noise=noise,
                    seed=profile_seed)
                for method, outcome in outcomes.items():
                    per_method[method][profile] = outcome
            extra_rows.extend(_summarize_outcomes(
                objects, per_method, split=split, noise=noise,
                seed=BOOTSTRAP_SEED + split_index * 100_000 + noise_index * 1_000))
            cache_path = RESULTS_DIR / f"part_4c_noise_{split}_n{noise_index}.npz"
            payload = {}
            for method, profile_data in per_method.items():
                for profile, result in profile_data.items():
                    for field in ("settled", "iae", "cold_peak", "max_abs_u"):
                        payload[f"{method}__{profile}__{field}"] = result[field]
            np.savez_compressed(cache_path, **payload)
            elapsed += time.perf_counter() - condition_started
            _write_json(PROGRESS_PATH, {
                "phase": "extra_noise", "completed": len(extra_rows),
                "elapsed_seconds": elapsed, "v2_test_opened": False,
            })
    return extra_rows, {"elapsed_seconds": elapsed,
                        "conditions": len(NEW_NOISES) * 2}


class _HistoryCNN(evalkit.LegacyCNNRegulator):
    def reset(self, context):
        super().reset(context)
        if not hasattr(self, "contexts"):
            self.contexts = {}
        self.contexts[context.kind] = context


def _physical_truth(objects: dict, kind: str, row: int) -> dict:
    return {
        "K": float(objects["K"][row]),
        "T": float(objects["T"][row]),
        "omega_n": float(objects["omega_n"][row]),
        "zeta": float(objects["zeta"][row]),
        "theta": float(objects["delay"][row]) * DT,
    }


def _fit_rows_from_history(objects: dict, contexts: dict, *, tick: int,
                           model: dict) -> dict:
    estimates = {}
    for kind in KINDS:
        rows = np.flatnonzero(objects["kind"] == kind)
        context = contexts[kind]
        windows = _window(context.y_history, context.u_history, tick)
        with torch.no_grad():
            cnn_batch = _infer_encoder(
                model["model"], windows, model["scales"],
                model["target_mean"], model["target_scale"])
        estimates[kind] = {"rows": rows, "cnn": [], "nls": []}
        for local_index, row in enumerate(rows):
            command = context.u_history[local_index, :tick].astype(float)
            measured = context.y_history[local_index, :tick].astype(float)
            cnn_parameters = _cnn_parameter_dict(kind, cnn_batch[local_index])
            fitted = _fit_nonlinear_least_squares(
                kind, command, measured, cnn_batch[local_index], tick)
            estimates[kind]["cnn"].append(cnn_parameters)
            estimates[kind]["nls"].append(fitted["parameters"])
    return estimates


def _metric_rows(objects: dict, estimates: dict, *, split: str,
                 noise: float, tick: int, sigma_star: dict, seed: int) -> list[dict]:
    rows_out = []
    row_seed = 0
    for kind in KINDS:
        source_rows = estimates[kind]["rows"]
        for parameter in PARAMETERS_BY_KIND[kind]:
            truth = np.asarray([_physical_truth(objects, kind, row)[parameter]
                                for row in source_rows], dtype=float)
            for estimator in ("cnn", "nls"):
                pred = np.asarray([item[parameter]
                                    for item in estimates[kind][estimator]], dtype=float)
                errors = np.asarray([
                    relative_parameter_error(kind, parameter, value, target)
                    for value, target in zip(pred, truth)], dtype=float)
                tolerance = sigma_star.get((split, kind, parameter))
                for statistic in ("median", "p90"):
                    summary = bootstrap_summary(
                        errors, objects, statistic=statistic,
                        seed=seed + row_seed, rows=source_rows)
                    row_seed += 1
                    rows_out.append({
                        "split": split, "noise_std": float(noise), "tick": int(tick),
                        "kind": kind, "parameter": parameter,
                        "estimator": estimator, "metric": statistic,
                        **summary,
                        "sigma_star": (None if tolerance is None else
                                       tolerance["estimate"]),
                        "sigma_star_percent": (None if tolerance is None else
                                               float(np.expm1(tolerance["estimate"]) * 100.0)),
                        "sigma_star_censoring": (None if tolerance is None else
                                                 tolerance["censoring"]),
                        "within_tolerance": None if tolerance is None else
                        bootstrap_summary(
                            (errors <= tolerance["estimate"]).astype(float),
                            objects, statistic="fraction", seed=seed + row_seed,
                            rows=source_rows),
                    })
                    row_seed += 1
    return rows_out


def _run_identification(train: dict, cnn: dict, *, splits=("v2_val", "v2_valb"),
                        noises=IDENT_NOISES) -> tuple[list[dict], dict]:
    sigma_star = _load_sigma_star()
    rows_out = []
    timings = []
    completed = 0
    for split_index, split in enumerate(splits):
        objects = load_split(DATA_DIR / f"{split}.npz")
        for noise_index, noise in enumerate(noises):
            cache = RESULTS_DIR / f"part_4c_ident_{split}_n{noise_index}.npz"
            saved_cache = {}
            if cache.exists():
                with np.load(cache, allow_pickle=False) as archive:
                    saved_cache = {name: archive[name].copy() for name in archive.files}
            required_cache_keys = [
                f"{tick}__{kind}__{estimator}"
                for tick in ID_TICKS for kind in KINDS
                for estimator in ("cnn", "nls")]
            if all(name in saved_cache for name in required_cache_keys):
                saved = saved_cache
                for tick in ID_TICKS:
                    estimates = {}
                    for kind in KINDS:
                        row_indices = np.flatnonzero(objects["kind"] == kind)
                        estimates[kind] = {"rows": row_indices}
                        for estimator in ("cnn", "nls"):
                            matrix = saved[f"{tick}__{kind}__{estimator}"]
                            estimates[kind][estimator] = [
                                {parameter: matrix[index, parameter_index]
                                 for parameter_index, parameter in enumerate(
                                     PARAMETERS_BY_KIND[kind])}
                                for index in range(len(row_indices))]
                    rows_out.extend(_metric_rows(
                        objects, estimates, split=split, noise=noise, tick=tick,
                        sigma_star=sigma_star,
                        seed=BOOTSTRAP_SEED + split_index * 100_000
                        + noise_index * 10_000 + tick))
                continue
            regulator = _HistoryCNN(
                cnn["model"], cnn["scales"], cnn["target_mean"],
                cnn["target_scale"], cnn["policy"], gain_scale=1.0,
                derivative_alpha=0.90)
            started = time.perf_counter()
            evalkit.evaluate_profile(
                regulator, objects, "setpoint_step", noise_std=noise,
                seed=SEED + split_index * 100_000 + noise_index * 1_000)
            rollout_time = time.perf_counter() - started
            for tick in ID_TICKS:
                fit_started = time.perf_counter()
                estimates = _fit_rows_from_history(
                    objects, regulator.contexts, tick=tick, model=cnn)
                fit_time = time.perf_counter() - fit_started
                timings.append({"split": split, "noise_std": noise, "tick": tick,
                                "rollout_seconds": rollout_time,
                                "fit_seconds": fit_time,
                                "fit_count": int(len(objects["kind"]))})
                payload = {}
                for kind in KINDS:
                    for estimator in ("cnn", "nls"):
                        payload[f"{tick}__{kind}__{estimator}"] = np.asarray([
                            [item[name] for name in PARAMETERS_BY_KIND[kind]]
                            for item in estimates[kind][estimator]], dtype=float)
                # Save each tick as a resumable checkpoint without removing prior ticks.
                saved_cache.update(payload)
                np.savez_compressed(cache, **saved_cache)
                rows_out.extend(_metric_rows(
                    objects, estimates, split=split, noise=noise, tick=tick,
                    sigma_star=sigma_star,
                    seed=BOOTSTRAP_SEED + split_index * 100_000
                    + noise_index * 10_000 + tick))
                completed += 1
                _write_json(PROGRESS_PATH, {
                    "phase": "identification", "completed": completed,
                    "elapsed_seconds": float(sum(
                        item["fit_seconds"] + item["rollout_seconds"]
                        for item in timings)), "v2_test_opened": False,
                })
    return rows_out, {"timings": timings,
                      "elapsed_seconds": float(sum(
                          item["fit_seconds"] + item["rollout_seconds"]
                          for item in timings))}


def _run_crlb(objects_by_split: dict, part4b_result: dict) -> tuple[list[dict], dict]:
    command = np.zeros(300, dtype=float)
    command[:6] = PROBE_U
    rows_out = []
    started = time.perf_counter()
    for split_index, split in enumerate(("v2_val", "v2_valb")):
        objects = objects_by_split[split]
        cache = RESULTS_DIR / f"part_4c_crlb_{split}.npz"
        if cache.exists():
            with np.load(cache, allow_pickle=False) as archive:
                errors_by_kind = {
                    kind: {parameter: archive[f"{kind}__{parameter}"].copy()
                           for parameter in PARAMETERS_BY_KIND[kind]}
                    for kind in KINDS}
        else:
            errors_by_kind = {kind: {parameter: np.full(
                int(np.count_nonzero(objects["kind"] == kind)), np.inf)
                for parameter in PARAMETERS_BY_KIND[kind]} for kind in KINDS}
            for kind in KINDS:
                rows = np.flatnonzero(objects["kind"] == kind)
                for local_index, row in enumerate(rows):
                    result = fisher_crlb(kind, objects, int(row), command, 0.005)
                    for parameter in PARAMETERS_BY_KIND[kind]:
                        errors_by_kind[kind][parameter][local_index] = \
                            result["standard_error"][parameter]
            np.savez_compressed(cache, **{
                f"{kind}__{parameter}": values
                for kind, fields in errors_by_kind.items()
                for parameter, values in fields.items()})
        for noise_index, noise in enumerate(SIGNAL_NOISES):
            scale = noise / 0.005
            estimates_path = part4b._estimate_cache_path(
                split, (0.005, 0.01, 0.02).index(noise) + 1, SCENARIOS[0])
            estimates = part4b._load_estimates(estimates_path)
            for kind_index, kind in enumerate(KINDS):
                object_rows = np.flatnonzero(objects["kind"] == kind)
                for parameter in PARAMETERS_BY_KIND[kind]:
                    crlb = errors_by_kind[kind][parameter] * scale
                    parameter_index = part4b.PARAM_INDEX[parameter]
                    nls_parameters = estimates["nls_params"][:, parameter_index]
                    nls = np.asarray([
                        relative_parameter_error(
                            kind, parameter, nls_parameters[row],
                            _physical_truth(objects, kind, row)[parameter])
                        for parameter_index, row in enumerate(object_rows)], dtype=float)
                    for name, values in (("CRLB_std", crlb), ("NLS_error", nls)):
                        for statistic in ("median", "p90"):
                            rows_out.append({
                                "split": split, "noise_std": noise, "kind": kind,
                                "parameter": parameter, "measure": name,
                                "metric": statistic,
                                **bootstrap_summary(
                                    values, objects, statistic=statistic,
                                    seed=BOOTSTRAP_SEED + split_index * 100_000
                                    + noise_index * 10_000 + kind_index * 100
                                    + PARAMETERS_BY_KIND[kind].index(parameter)
                                    + (0 if name == "CRLB_std" else 1_000),
                                    rows=object_rows),
                            })
                    ratio_values = nls / (0.67448975 * crlb)
                    ratio_summary = bootstrap_summary(
                        ratio_values, objects, statistic="median",
                        seed=BOOTSTRAP_SEED + split_index * 100_000
                        + noise_index * 10_000 + kind_index * 100
                        + PARAMETERS_BY_KIND[kind].index(parameter) + 2_000,
                        rows=object_rows)
                    rows_out.append({"split": split, "noise_std": noise,
                                     "kind": kind, "parameter": parameter,
                                     "measure": "median_error_to_bound_ratio",
                                     "metric": "ratio",
                                     **ratio_summary})
    return rows_out, {"elapsed_seconds": time.perf_counter() - started}


def _candidate_smoke(objects_by_split: dict, train: dict, cnn: dict) -> dict:
    candidates = probe_candidates()
    smoke_names = {"pulse_a1_l100", "prbs_a1_l100", "stairs_a1_l100"}
    candidates = [candidate for candidate in candidates
                  if candidate["name"] in smoke_names]
    per_split = {}
    total_fits = 0
    fit_seconds = 0.0
    fisher_seconds = 0.0
    for split_index, split in enumerate(("v2_val", "v2_valb")):
        full = objects_by_split[split]
        rows = []
        rng = np.random.default_rng(SEED + split_index)
        for kind in KINDS:
            choices = np.flatnonzero(full["kind"] == kind)
            rows.extend(rng.choice(choices, max(1, int(np.ceil(0.05 * len(choices)))),
                                   replace=False).tolist())
        rows = np.asarray(sorted(rows), dtype=np.int64)
        objects = _objects_subset(full, rows)
        baseline = np.zeros(300, dtype=float)
        baseline[:6] = PROBE_U
        baseline_peaks = {}
        for kind in KINDS:
            local_rows = np.flatnonzero(objects["kind"] == kind)
            baseline_peaks[kind] = np.asarray([
            np.max(np.abs(_simulate_zoh_window(
                kind, *true_coordinates(kind, objects, int(row)),
                baseline, np.zeros(2 if kind == "oscillatory" else 1))))
            for row in local_rows])
        candidate_rows = []
        for candidate in candidates:
            command = candidate["signal"]
            kind_results = {}
            for kind in KINDS:
                local_rows = np.flatnonzero(objects["kind"] == kind)
                truth_errors = {parameter: [] for parameter in PARAMETERS_BY_KIND[kind]}
                peaks = []
                starts = []
                for local_index, object_row in enumerate(local_rows):
                    row = int(object_row)
                    theta, sign = true_coordinates(kind, objects, row)
                    response = _simulate_zoh_window(
                        kind, theta, sign, command,
                        np.zeros(2 if kind == "oscillatory" else 1))
                    peaks.append(float(np.max(np.abs(response))) if len(response) else 0.0)
                    noise = np.random.default_rng(
                        SEED + split_index * 100_000 + row * 100 + 5).normal(
                            0.0, 0.005, len(response))
                    measured = response + noise
                    window = _window(measured[None, :], command[None, :], 300)
                    with torch.no_grad():
                        estimate = _infer_encoder(
                            cnn["model"], window, cnn["scales"],
                            cnn["target_mean"], cnn["target_scale"])[0]
                    started = time.perf_counter()
                    fitted = _fit_nonlinear_least_squares(
                        kind, command, measured, estimate, 300)
                    fit_seconds += time.perf_counter() - started
                    total_fits += 1
                    truth = _physical_truth(objects, kind, row)
                    for parameter in PARAMETERS_BY_KIND[kind]:
                        truth_errors[parameter].append(relative_parameter_error(
                            kind, parameter, fitted["parameters"][parameter],
                            truth[parameter]))
                    starts.append(_cnn_parameter_dict(kind, estimate))
                object_summary = {}
                for parameter in PARAMETERS_BY_KIND[kind]:
                    values = np.asarray(truth_errors[parameter], dtype=float)
                    object_summary[parameter] = {
                        "median_relative_error": float(np.median(values)),
                        "p90_relative_error": float(np.quantile(values, 0.90)),
                    }
                kind_results[kind] = {
                    "parameters": object_summary,
                    "cold_peak_max": float(np.max(peaks)),
                    "cold_peak_median": float(np.median(peaks)),
                    "baseline_cold_peak_median": float(np.median(baseline_peaks[kind])),
                    "within_peak_limit_5": bool(np.max(peaks) <= 5.0),
                    "not_worse_than_control_median": bool(
                        np.median(peaks) <= np.median(baseline_peaks[kind]) + 1e-9),
                    "sample_objects": int(len(local_rows)),
                }
            candidate_rows.append({"name": candidate["name"],
                                   "family": candidate["family"],
                                   "amplitude": candidate["amplitude"],
                                   "duration": candidate["duration"],
                                   "max_abs_u": float(np.max(np.abs(command))),
                                   "by_kind": kind_results})
        # A small independent Fisher timing probe for one plant per kind.
        for candidate in candidates:
            command = candidate["signal"]
            for kind in KINDS:
                object_row = int(np.flatnonzero(objects["kind"] == kind)[0])
                started = time.perf_counter()
                fisher_crlb(kind, objects, object_row, command, 0.005)
                fisher_seconds += time.perf_counter() - started
        per_split[split] = {"sample_rows": rows.tolist(),
                            "candidate_rows": candidate_rows,
                            "candidate_count_evaluated": len(candidates)}
    full_fit_count = len(probe_candidates()) * len(SIGNAL_NOISES) * sum(
        len(objects_by_split[split]["kind"]) for split in ("v2_val", "v2_valb"))
    full_fisher_count = len(probe_candidates()) * sum(
        len(objects_by_split[split]["kind"]) for split in ("v2_val", "v2_valb"))
    fit_per = fit_seconds / max(total_fits, 1)
    fisher_per = fisher_seconds / max(len(candidates) * len(KINDS) * 2, 1)
    estimate_seconds = (fit_per * full_fit_count
                        + fisher_per * full_fisher_count)
    return {
        "candidate_rows_by_split": per_split,
        "smoke_candidate_names": sorted(smoke_names),
        "smoke_fit_count": total_fits,
        "smoke_fit_seconds": fit_seconds,
        "smoke_fisher_seconds": fisher_seconds,
        "mean_fit_seconds": fit_per,
        "mean_fisher_seconds": fisher_per,
        "estimated_full_fit_count": full_fit_count,
        "estimated_full_fisher_count": full_fisher_count,
        "estimated_full_seconds": estimate_seconds,
        "estimated_full_hours": estimate_seconds / 3600.0,
        "full_probe_sweep_allowed": bool(estimate_seconds <= 7200.0),
        "estimation_note": (
            "Extrapolation uses the fixed 5%-per-type sample and three representative "
            "signal families; it excludes classification and closed-loop experiments."),
    }


def _candidate_full_summary(candidate: dict, split: str, objects: dict,
                            saved: dict, sigma_star: dict, seed: int) -> dict:
    noise_rows = []
    for noise_index, noise in enumerate(SIGNAL_NOISES):
        type_rows = {}
        for kind in KINDS:
            object_rows = np.flatnonzero(objects["kind"] == kind)
            parameters = {}
            for parameter in PARAMETERS_BY_KIND[kind]:
                errors = saved[f"err_{noise_index}_{kind}_{parameter}"]
                crlb = saved[f"crlb_{kind}_{parameter}"] * (noise / 0.005)
                tolerance = sigma_star.get((split, kind, parameter))
                param_record = {}
                for measure, values in (("nls_error", errors), ("crlb_se", crlb)):
                    for metric in ("median", "p90"):
                        param_record.setdefault(measure, {})[metric] = bootstrap_summary(
                            values, objects, statistic=metric,
                            seed=seed + noise_index * 1000 + KINDS.index(kind) * 100
                            + PARAMETERS_BY_KIND[kind].index(parameter)
                            + (0 if measure == "nls_error" else 500),
                            rows=object_rows)
                if tolerance is None:
                    param_record["within_tolerance"] = None
                else:
                    param_record["sigma_star"] = tolerance["estimate"]
                    param_record["sigma_star_percent"] = float(
                        np.expm1(tolerance["estimate"]) * 100.0)
                    param_record["within_tolerance"] = bootstrap_summary(
                        (errors <= tolerance["estimate"]).astype(float), objects,
                        statistic="fraction", seed=seed + noise_index * 1000
                        + KINDS.index(kind) * 100
                        + PARAMETERS_BY_KIND[kind].index(parameter) + 900,
                        rows=object_rows)
                parameters[parameter] = param_record
            type_rows[kind] = parameters
        noise_rows.append({"noise_std": noise, "by_kind": type_rows})
    safety = {}
    for kind in KINDS:
        candidate_peak = saved[f"peak_{kind}"]
        baseline_peak = saved[f"baseline_peak_{kind}"]
        safety[kind] = {
            "candidate_max_peak": float(np.max(candidate_peak)),
            "candidate_p95_peak": float(np.quantile(candidate_peak, 0.95)),
            "baseline_max_peak": float(np.max(baseline_peak)),
            "candidate_not_worse_paired": bool(np.all(candidate_peak <= baseline_peak + 1e-9)),
            "candidate_within_limit_5": bool(np.max(candidate_peak) <= 5.0),
        }
    unstable_safe = (safety["unstable"]["candidate_within_limit_5"]
                     and safety["unstable"]["candidate_not_worse_paired"])
    admissible = candidate["max_abs_u"] <= 5.0 and unstable_safe
    primary = {"unstable_K_theta_joint_min_fraction": 0.0,
               "oscillatory_omega_min_fraction": 0.0,
               "worst_primary_crlb_over_tolerance": 0.0,
               "worst_primary_crlb_over_tolerance_ci95": None}
    joint_rates = []
    omega_rates = []
    normalized_crlb = []
    for metric_noise in noise_rows:
        noise = metric_noise["noise_std"]
        unstable = metric_noise["by_kind"]["unstable"]
        k_error = saved[f"err_{SIGNAL_NOISES.index(noise)}_unstable_K"]
        theta_error = saved[f"err_{SIGNAL_NOISES.index(noise)}_unstable_theta"]
        k_limit = sigma_star.get((split, "unstable", "K"), {}).get("estimate", 0.0)
        theta_limit = sigma_star.get((split, "unstable", "theta"), {}).get("estimate", 0.0)
        unstable_rows = np.flatnonzero(objects["kind"] == "unstable")
        joint = ((k_error <= k_limit) & (theta_error <= theta_limit)).astype(float)
        joint_summary = bootstrap_summary(
            joint, objects, statistic="fraction",
            seed=seed + 5000 + SIGNAL_NOISES.index(noise), rows=unstable_rows)
        joint_rate = joint_summary["estimate"]
        omega_record = metric_noise["by_kind"]["oscillatory"]["omega_n"]
        omega_fraction = omega_record.get("within_tolerance")
        omega_rate = 0.0 if omega_fraction is None else omega_fraction["estimate"]
        joint_rates.append(joint_summary)
        if omega_fraction is not None:
            omega_rates.append(omega_fraction)
        k_limit = sigma_star.get((split, "unstable", "K"), {}).get("estimate")
        theta_limit = sigma_star.get((split, "unstable", "theta"), {}).get("estimate")
        omega_limit = sigma_star.get((split, "oscillatory", "omega_n"), {}).get("estimate")
        if all(value is not None and value > 0.0
               for value in (k_limit, theta_limit, omega_limit)):
            noise_scale = noise / 0.005
            unstable_k_ratio = (saved["crlb_unstable_K"] * noise_scale) / k_limit
            unstable_theta_ratio = (saved["crlb_unstable_theta"] * noise_scale) / theta_limit
            unstable_worst = np.maximum(unstable_k_ratio, unstable_theta_ratio)
            oscillatory_ratio = (saved["crlb_oscillatory_omega_n"] * noise_scale) / omega_limit
            selected_rows = np.concatenate((
                np.flatnonzero(objects["kind"] == "unstable"),
                np.flatnonzero(objects["kind"] == "oscillatory")))
            combined = np.full(len(objects["kind"]), np.nan, dtype=float)
            combined[np.flatnonzero(objects["kind"] == "unstable")] = unstable_worst
            combined[np.flatnonzero(objects["kind"] == "oscillatory")] = oscillatory_ratio
            normalized_crlb.append(bootstrap_summary(
                combined, objects, statistic="median",
                seed=seed + 6000 + SIGNAL_NOISES.index(noise), rows=selected_rows))
    primary["unstable_K_theta_joint_min_fraction"] = min(
        (row["estimate"] for row in joint_rates), default=0.0)
    primary["unstable_K_theta_joint_min_fraction_ci95"] = [
        min(row["ci95"][0] for row in joint_rates),
        min(row["ci95"][1] for row in joint_rates)] if joint_rates else None
    primary["oscillatory_omega_min_fraction"] = min(
        (row["estimate"] for row in omega_rates), default=0.0)
    primary["oscillatory_omega_min_fraction_ci95"] = [
        min(row["ci95"][0] for row in omega_rates),
        min(row["ci95"][1] for row in omega_rates)] if omega_rates else None
    primary["worst_primary_crlb_over_tolerance"] = max(
        (row["estimate"] for row in normalized_crlb), default=0.0)
    primary["worst_primary_crlb_over_tolerance_ci95"] = (
        [max(row["ci95"][0] for row in normalized_crlb),
         max(row["ci95"][1] for row in normalized_crlb)]
        if normalized_crlb else None)
    return {"index": int(candidate["index"]), "name": candidate["name"],
            "family": candidate["family"], "amplitude": candidate["amplitude"],
            "duration": candidate["duration"], "max_abs_u": candidate["max_abs_u"],
            "signal_energy": candidate["signal_energy"],
            "admissible": bool(admissible), "safety": safety,
            "primary_score": primary, "noise_rows": noise_rows}


def _run_probe_full(start_index: int, count: int, cnn: dict,
                    *, split_names=("v2_val", "v2_valb"),
                    candidate_indices: list[int] | None = None) -> dict:
    candidates = probe_candidates()
    if start_index < 0 or count < 1 or start_index >= len(candidates):
        raise ValueError("invalid probe index range")
    sigma_star = _load_sigma_star()
    if PROBE_PROGRESS_PATH.exists():
        progress = json.loads(PROBE_PROGRESS_PATH.read_text(encoding="utf-8"))
    else:
        progress = {"completed": {}, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    legacy_elapsed = progress.pop("elapsed_seconds_total", None)
    if legacy_elapsed is not None:
        progress["summary_elapsed_seconds_total"] = float(legacy_elapsed)
        progress["signal_evaluation_elapsed_seconds_total"] = None
        progress["signal_evaluation_elapsed_known"] = False
    if not progress.get("elapsed_normalized", False):
        # The first six candidates were run as one-item then five-item batches;
        # older entries stored cumulative batch time, so recover per-candidate deltas.
        for batch in ([0], list(range(1, 6))):
            previous = 0.0
            for candidate_index in batch:
                entry = progress["completed"].get(str(candidate_index))
                if entry is None:
                    continue
                cumulative = float(entry["elapsed_seconds_this_candidate"])
                elapsed = cumulative if candidate_index == 0 else cumulative - previous
                entry["elapsed_seconds_this_candidate"] = max(elapsed, 0.0)
                previous = cumulative
        progress["elapsed_normalized"] = True
        progress["elapsed_seconds_total"] = float(sum(
            entry["elapsed_seconds_this_candidate"]
            for entry in progress["completed"].values()))
    indices = (candidate_indices if candidate_indices is not None else
               list(range(start_index, min(start_index + count, len(candidates)))))
    for candidate_index in indices:
        candidate_started = time.perf_counter()
        evaluation_started = time.perf_counter()
        did_evaluate_signal = False
        candidate = candidates[candidate_index]
        signal = candidate["signal"]
        candidate_meta = {
            "index": candidate_index, "name": candidate["name"],
            "family": candidate["family"], "amplitude": float(candidate["amplitude"]),
            "duration": int(candidate["duration"]),
            "max_abs_u": float(np.max(np.abs(signal))),
            "signal_energy": float(np.sum(signal * signal)),
        }
        prior = progress["completed"].get(str(candidate_index), {})
        split_results = dict(prior.get("by_split", {}))
        split_index_map = {"v2_val": 0, "v2_valb": 1}
        for split in split_names:
            split_index = split_index_map[split]
            objects = load_split(DATA_DIR / f"{split}.npz")
            cache_path = RESULTS_DIR / f"part_4c_probe_{candidate_index:02d}_{split}.npz"
            expected_keys = [f"peak_{kind}" for kind in KINDS]
            expected_keys += [f"baseline_peak_{kind}" for kind in KINDS]
            expected_keys += [f"crlb_{kind}_{parameter}" for kind in KINDS
                              for parameter in PARAMETERS_BY_KIND[kind]]
            expected_keys += [f"err_{noise_index}_{kind}_{parameter}"
                              for noise_index in range(len(SIGNAL_NOISES))
                              for kind in KINDS for parameter in PARAMETERS_BY_KIND[kind]]
            if cache_path.exists():
                with np.load(cache_path, allow_pickle=False) as archive:
                    saved = {name: archive[name].copy() for name in archive.files}
            else:
                saved = {}
            if not all(name in saved for name in expected_keys):
                did_evaluate_signal = True
                count_objects = len(objects["kind"])
                baseline_signal = np.zeros(300, dtype=float)
                baseline_signal[:6] = PROBE_U
                response_by_kind = {}
                for kind in KINDS:
                    rows = np.flatnonzero(objects["kind"] == kind)
                    response_by_kind[kind] = np.asarray([
                        _simulate_zoh_window(
                            kind, *true_coordinates(kind, objects, int(row)), signal,
                            np.zeros(2 if kind == "oscillatory" else 1))
                        for row in rows])
                    saved[f"peak_{kind}"] = np.max(np.abs(response_by_kind[kind]), axis=1)
                    baseline_response = np.asarray([
                        _simulate_zoh_window(
                            kind, *true_coordinates(kind, objects, int(row)), baseline_signal,
                            np.zeros(2 if kind == "oscillatory" else 1))
                        for row in rows])
                    saved[f"baseline_peak_{kind}"] = np.max(
                        np.abs(baseline_response), axis=1)
                    crlb = {parameter: [] for parameter in PARAMETERS_BY_KIND[kind]}
                    for row in rows:
                        bound = fisher_crlb(kind, objects, int(row), signal, 0.005)
                        for parameter in PARAMETERS_BY_KIND[kind]:
                            crlb[parameter].append(bound["standard_error"][parameter])
                    for parameter, values in crlb.items():
                        saved[f"crlb_{kind}_{parameter}"] = np.asarray(values, dtype=float)
                for noise_index, noise_std in enumerate(SIGNAL_NOISES):
                    rng = np.random.default_rng(
                        SEED + split_index * 100_000 + noise_index * 1_000)
                    noise_matrix = rng.normal(0.0, noise_std, (count_objects, 300))
                    for kind in KINDS:
                        rows = np.flatnonzero(objects["kind"] == kind)
                        measured_batch = response_by_kind[kind] + noise_matrix[rows]
                        command_batch = np.broadcast_to(signal, measured_batch.shape)
                        windows = _window(measured_batch, command_batch, 300)
                        with torch.no_grad():
                            starts = _infer_encoder(
                                cnn["model"], windows, cnn["scales"],
                                cnn["target_mean"], cnn["target_scale"])
                        error_by_parameter = {
                            parameter: np.full(len(rows), np.inf)
                            for parameter in PARAMETERS_BY_KIND[kind]}
                        for local_index, row in enumerate(rows):
                            fitted = _fit_nonlinear_least_squares(
                                kind, signal, measured_batch[local_index],
                                starts[local_index], 300)
                            truth = _physical_truth(objects, kind, int(row))
                            for parameter in PARAMETERS_BY_KIND[kind]:
                                error_by_parameter[parameter][local_index] = \
                                    relative_parameter_error(
                                        kind, parameter,
                                        fitted["parameters"][parameter],
                                        truth[parameter])
                        for parameter, values in error_by_parameter.items():
                            saved[f"err_{noise_index}_{kind}_{parameter}"] = values
                np.savez_compressed(cache_path, **saved)
            split_results[split] = _candidate_full_summary(
                candidate_meta, split, objects, saved, sigma_star,
                BOOTSTRAP_SEED + candidate_index * 1_000_000 + split_index * 100_000)
        progress["completed"][str(candidate_index)] = {
            "candidate": candidate_meta, "by_split": split_results,
            "summary_elapsed_seconds": time.perf_counter() - candidate_started,
        }
        previous = progress["completed"].get(str(candidate_index), {})
        if did_evaluate_signal:
            previous["signal_evaluation_elapsed_seconds"] = (
                time.perf_counter() - evaluation_started)
        progress["completed"][str(candidate_index)] = previous
        progress["summary_elapsed_seconds_total"] = float(sum(
            entry.get("summary_elapsed_seconds", 0.0)
            for entry in progress["completed"].values()))
        known_signal_times = [entry["signal_evaluation_elapsed_seconds"]
                              for entry in progress["completed"].values()
                              if "signal_evaluation_elapsed_seconds" in entry]
        progress["signal_evaluation_elapsed_known"] = (
            len(known_signal_times) == len(progress["completed"]))
        progress["signal_evaluation_elapsed_seconds_total"] = (
            float(sum(known_signal_times)) if progress["signal_evaluation_elapsed_known"]
            else None)
        _write_json(PROBE_PROGRESS_PATH, progress)
        _write_json(PROGRESS_PATH, {
            "phase": "probe_full", "completed_candidates": sorted(
                int(value) for value in progress["completed"]),
            "summary_elapsed_seconds_total": progress["summary_elapsed_seconds_total"],
            "signal_evaluation_elapsed_seconds_total": progress[
                "signal_evaluation_elapsed_seconds_total"],
            "signal_evaluation_elapsed_known": progress[
                "signal_evaluation_elapsed_known"],
            "v2_test_opened": False,
        })
    for entry in progress["completed"].values():
        entry.pop("elapsed_seconds_this_candidate", None)
    result = {"completed_indices": sorted(int(value) for value in progress["completed"]),
              "summary_elapsed_seconds_total": progress.get(
                  "summary_elapsed_seconds_total", 0.0),
              "signal_evaluation_elapsed_seconds_total": progress.get(
                  "signal_evaluation_elapsed_seconds_total"),
              "signal_evaluation_elapsed_known": progress.get(
                  "signal_evaluation_elapsed_known", False),
              "candidate_results": progress["completed"]}
    if len(result["completed_indices"]) == len(candidates):
        result["selection"] = _select_probe_top3(result["candidate_results"])
    return result


def _select_probe_top3(candidate_results: dict) -> dict:
    scored = []
    for candidate_index, entry in candidate_results.items():
        val = entry["by_split"].get("v2_val")
        if val is None:
            continue
        score = val["primary_score"]
        scored.append((
            bool(val["admissible"]),
            score["unstable_K_theta_joint_min_fraction"],
            score["oscillatory_omega_min_fraction"],
            -score["worst_primary_crlb_over_tolerance"],
            -val["signal_energy"], int(candidate_index), val,
        ))
    scored.sort(key=lambda item: item[:5], reverse=True)
    eligible = [item for item in scored if item[0]]
    top = eligible[:3]
    return {
        "rule": "safety, then worst-noise joint unstable K/theta in tolerance, then oscillatory omega_n, then normalized CRLB, then energy; selected only on v2_val",
        "top3_indices": [item[5] for item in top],
        "ranked_v2_val": [{"index": item[5], "name": item[6]["name"],
                           "admissible": item[0],
                           "score": item[6]["primary_score"],
                           "signal_energy": item[6]["signal_energy"]}
                          for item in scored],
        "v2_valb_confirmation": {
            str(item[5]): candidate_results[str(item[5])]["by_split"]["v2_valb"]
            for item in top
            if "v2_valb" in candidate_results[str(item[5])]["by_split"]
        },
        "pending_v2_valb_indices": [
            item[5] for item in top
            if "v2_valb" not in candidate_results[str(item[5])]["by_split"]],
        "n_admissible": len(eligible),
    }


def _simulate_probe_responses(objects: dict, signal: np.ndarray, *,
                              noise_std: float, seed: int) -> np.ndarray:
    responses = np.zeros((len(objects["kind"]), len(signal)), dtype=float)
    for kind in KINDS:
        rows = np.flatnonzero(objects["kind"] == kind)
        for row in rows:
            theta, sign = true_coordinates(kind, objects, int(row))
            responses[row] = _simulate_zoh_window(
                kind, theta, sign, signal,
                np.zeros(2 if kind == "oscillatory" else 1))
    if noise_std:
        responses += np.random.default_rng(seed).normal(
            0.0, noise_std, responses.shape)
    return responses


def _partial_response_features(responses: np.ndarray, tick: int) -> np.ndarray:
    segment = np.asarray(responses[:, :tick], dtype=float)
    count, width = segment.shape
    time_axis = np.arange(width, dtype=float)
    centered_time = time_axis - time_axis.mean()
    denominator = max(float(np.sum(centered_time * centered_time)), 1.0)
    slope = (segment @ centered_time) / denominator
    changes = np.diff(np.sign(segment), axis=1)
    half = max(width // 2, 1)
    rms_first = np.sqrt(np.mean(segment[:, :half] ** 2, axis=1))
    rms_second = np.sqrt(np.mean(segment[:, half:] ** 2, axis=1)) \
        if half < width else rms_first
    features = np.column_stack((
        np.sign(segment[:, -1]),
        np.log(np.mean(segment * segment, axis=1) + 1e-12),
        slope,
        np.count_nonzero(changes, axis=1),
        np.log(rms_first + 1e-12),
        np.log(rms_second + 1e-12),
    ))
    return features.reshape(count, 6)


def _classify_nearest_centroid(train_features: np.ndarray, train_kind: np.ndarray,
                               query_features: np.ndarray) -> np.ndarray:
    center = train_features.mean(axis=0)
    scale = train_features.std(axis=0)
    scale[scale < 1e-8] = 1.0
    normalized_train = (train_features - center) / scale
    normalized_query = (query_features - center) / scale
    centroids = np.asarray([
        normalized_train[train_kind == kind].mean(axis=0) for kind in KINDS])
    distances = np.sum((normalized_query[:, None, :] - centroids[None, :, :]) ** 2,
                       axis=2)
    return np.asarray(KINDS, dtype=object)[np.argmin(distances, axis=1)]


def _classification_metrics(objects: dict, predicted: np.ndarray, *,
                            split: str, noise: float, tick: int, seed: int) -> dict:
    correct = (predicted == objects["kind"]).astype(float)
    overall = bootstrap_summary(correct, objects, statistic="fraction", seed=seed)
    recall = {}
    confusion = {}
    for kind_index, kind in enumerate(KINDS):
        rows = np.flatnonzero(objects["kind"] == kind)
        recall[kind] = bootstrap_summary(
            (predicted[rows] == kind).astype(float), objects, statistic="fraction",
            seed=seed + kind_index + 1, rows=rows)
        confusion[kind] = {
            predicted_kind: int(np.count_nonzero(predicted[rows] == predicted_kind))
            for predicted_kind in KINDS}
    return {"split": split, "noise_std": float(noise), "tick": int(tick),
            "overall_accuracy": overall, "recall_by_kind": recall,
            "confusion_counts": confusion}


def _run_early_classification() -> dict:
    train = load_split(DATA_DIR / "v2_train.npz")
    splits = {name: load_split(DATA_DIR / f"{name}.npz")
              for name in ("v2_val", "v2_valb")}
    signal = np.zeros(300, dtype=float)
    signal[:6] = PROBE_U
    ticks = (20, 40, 60, 100, 150, 200, 300)
    noise_levels = (0.0, 0.01)
    results = []
    started = time.perf_counter()
    for noise_index, noise in enumerate(noise_levels):
        train_y = _simulate_probe_responses(
            train, signal, noise_std=noise,
            seed=SEED + 700_000 + noise_index * 10_000)
        validation_y = {
            split: _simulate_probe_responses(
                objects, signal, noise_std=noise,
                seed=SEED + (1 + split_index) * 100_000 + noise_index * 10_000)
            for split_index, (split, objects) in enumerate(splits.items())
        }
        for tick in ticks:
            train_features = _partial_response_features(train_y, tick)
            for split, objects in splits.items():
                query = _partial_response_features(validation_y[split], tick)
                predicted = _classify_nearest_centroid(
                    train_features, train["kind"], query)
                results.append(_classification_metrics(
                    objects, predicted, split=split, noise=noise, tick=tick,
                    seed=BOOTSTRAP_SEED + noise_index * 100_000 + tick
                    + (0 if split == "v2_val" else 50_000)))
    reliable = {}
    for noise in noise_levels:
        val_rows = [row for row in results if row["split"] == "v2_val"
                    and row["noise_std"] == noise]
        chosen = next((row["tick"] for row in sorted(val_rows, key=lambda x: x["tick"])
                       if row["overall_accuracy"]["estimate"] >= 0.95
                       and all(row["recall_by_kind"][kind]["estimate"] >= 0.90
                               for kind in KINDS)), None)
        valb_row = next((row for row in results if row["split"] == "v2_valb"
                         and row["noise_std"] == noise and row["tick"] == chosen), None)
        reliable[str(noise)] = {
            "selected_tick_from_v2_val": chosen,
            "v2_valb_confirmed": (bool(
                valb_row["overall_accuracy"]["estimate"] >= 0.95
                and all(valb_row["recall_by_kind"][kind]["estimate"] >= 0.90
                        for kind in KINDS)) if valb_row else False),
        }
    return {"metrics": results, "reliable_ticks": reliable,
            "thresholds": {"accuracy": 0.95, "per_kind_recall": 0.90},
            "elapsed_seconds": time.perf_counter() - started,
            "type_specific_probe_run": False,
            "type_specific_probe_reason": (
                "не запускалась: ни для одного уровня шума не подтверждена надёжная классификация"
                if all(value["selected_tick_from_v2_val"] is None
                       or not value["v2_valb_confirmed"]
                       for value in reliable.values())
                else "ожидает отдельного безопасного пакетного расчёта"),
        }


class _OnlineNLSRegulator:
    """CNN→KNN на старте, затем NLS→KNN с пересчётом интегратора."""

    def __init__(self, *, train: dict, labels: np.ndarray, cnn: dict,
                 profile: str, activation_tick: int = 300):
        self.train = train
        self.labels = labels
        self.model = cnn["model"]
        self.scales = cnn["scales"]
        self.target_mean = cnn["target_mean"]
        self.target_scale = cnn["target_scale"]
        self.policy = cnn["policy"]
        self.profile = profile
        self.activation_tick = activation_tick
        self.update_ticks = (600, 1000, 2000)
        self.histories = []

    def reset(self, context):
        if hasattr(self, "kind"):
            self.diagnostic_by_kind[self.kind] = self._current_diagnostics()
        self.context = context
        count = len(context.indices)
        self.kind = context.kind
        self.gains = np.zeros((count, 3), dtype=float)
        self.initialized = np.zeros(count, dtype=bool)
        self.integral = np.zeros(count, dtype=float)
        self.previous_error = context.previous_error.copy()
        self.derivative = context.derivative.copy()
        self.max_bumpless_delta = np.zeros(count, dtype=float)
        self.skipped_switches = np.zeros(count, dtype=np.int32)
        self.parameter_errors = {}
        self.fit_success = {}
        if not hasattr(self, "diagnostic_by_kind"):
            self.diagnostic_by_kind = {}

    def _infer_parameters(self, tick: int) -> np.ndarray:
        windows = _window(self.context.y_history, self.context.u_history, tick)
        with torch.no_grad():
            return _infer_encoder(
                self.model, windows, self.scales, self.target_mean,
                self.target_scale)

    def _gain_query(self, parameter_rows: list[dict]) -> np.ndarray:
        estimates = np.asarray([
            [row.get(name, np.nan) for name in part4b.PARAM_NAMES]
            for row in parameter_rows], dtype=float)
        source = {
            "kind": np.full(len(parameter_rows), self.kind, dtype=object),
            "K": self.context.objects["K"],
            "T": self.context.objects["T"],
            "omega_n": self.context.objects["omega_n"],
            "zeta": self.context.objects["zeta"],
            "delay": self.context.objects["delay"],
        }
        query = part4b._estimate_to_object(source, estimates)
        query, _ = part4b._project_query_to_train(self.train, query)
        return part4b._knn_predict(self.train, self.labels, query, k=1)

    def _record_errors(self, tick: int, parameters: list[dict], success: np.ndarray):
        truth_fields = {
            "K": self.context.objects["K"], "T": self.context.objects["T"],
            "omega_n": self.context.objects["omega_n"],
            "zeta": self.context.objects["zeta"],
            "theta": self.context.objects["delay"] * DT,
        }
        errors = {}
        for parameter in PARAMETERS_BY_KIND[self.kind]:
            errors[parameter] = np.asarray([
                relative_parameter_error(
                    self.kind, parameter, row[parameter], truth_fields[parameter][index])
                for index, row in enumerate(parameters)], dtype=float)
        self.parameter_errors[tick] = errors
        self.fit_success[tick] = np.asarray(success, dtype=bool)

    def _update_parameters(self, tick: int, error: np.ndarray,
                           estimate: np.ndarray | None = None):
        count = len(self.context.indices)
        if estimate is None:
            estimate = self._infer_parameters(tick)
        if tick == self.activation_tick:
            parameter_rows = [
                _cnn_parameter_dict(self.kind, estimate[index])
                for index in range(count)]
            gains = self._gain_query(parameter_rows)
            self._record_errors(tick, parameter_rows, np.ones(count, dtype=bool))
            self.gains[:] = gains
            self.initialized[:] = True
            return

        parameter_rows = []
        success = np.zeros(count, dtype=bool)
        model_disturbance = np.zeros(tick, dtype=float)
        for past_tick in range(tick):
            _, disturbance = evalkit.reference_signals(self.profile, past_tick)
            model_disturbance[past_tick] = disturbance
        for index in range(count):
            command = self.context.u_history[index, :tick].astype(float)
            command = command + model_disturbance
            measured = self.context.y_history[index, :tick].astype(float)
            fitted = _fit_nonlinear_least_squares(
                self.kind, command, measured, estimate[index], tick)
            parameter_rows.append(fitted["parameters"])
            success[index] = bool(fitted["success"])
        self._record_errors(tick, parameter_rows, success)
        fresh_gains = self._gain_query(parameter_rows)
        error = np.asarray(error, dtype=float)
        current_derivative = self.derivative
        clipped_error = np.clip(error, -1.0e4, 1.0e4)
        integral_after = self.integral + clipped_error * DT
        old_output = (self.gains[:, 0] * error + self.gains[:, 1] * integral_after
                      + self.gains[:, 2] * current_derivative)
        valid = np.abs(fresh_gains[:, 1]) > 1e-10
        new_integral_after = integral_after.copy()
        new_integral_after[valid] = (
            old_output[valid] - fresh_gains[valid, 0] * error[valid]
            - fresh_gains[valid, 2] * current_derivative[valid]
        ) / fresh_gains[valid, 1]
        self.integral[valid] = new_integral_after[valid] - clipped_error[valid] * DT
        self.skipped_switches[~valid] += 1
        self.gains[valid] = fresh_gains[valid]
        new_output = (self.gains[:, 0] * error
                      + self.gains[:, 1] * new_integral_after
                      + self.gains[:, 2] * current_derivative)
        self.max_bumpless_delta = np.maximum(
            self.max_bumpless_delta, np.abs(new_output - old_output))

    def step(self, measurement, reference, tick):
        error = np.asarray(reference) - np.asarray(measurement)
        self.derivative = (
            evalkit.DERIVATIVE_ALPHA * self.derivative
            + (1.0 - evalkit.DERIVATIVE_ALPHA)
            * (error - self.previous_error) / DT)
        self.previous_error = error.copy()
        if tick == self.activation_tick:
            self._update_parameters(tick, error)
        elif tick in self.update_ticks:
            self._update_parameters(tick, error)
        self.integral += np.clip(error, -1.0e4, 1.0e4) * DT
        return (self.gains[:, 0] * error + self.gains[:, 1] * self.integral
                + self.gains[:, 2] * self.derivative)

    def _current_diagnostics(self) -> dict:
        return {"parameter_errors": self.parameter_errors,
                "fit_success": self.fit_success,
                "max_bumpless_delta": self.max_bumpless_delta.copy(),
                "skipped_switches": self.skipped_switches.copy()}

    def diagnostics(self) -> dict:
        result = dict(self.diagnostic_by_kind)
        if hasattr(self, "kind"):
            result[self.kind] = self._current_diagnostics()
        return result


def _run_online_condition(objects: dict, train: dict, labels: np.ndarray,
                          cnn: dict, *, split: str, profile: str, noise: float,
                          seed: int, activation_tick: int = 300,
                          static_gains: np.ndarray | None = None) -> tuple[dict, dict]:
    controller = _OnlineNLSRegulator(
        train=train, labels=labels, cnn=cnn, profile=profile,
        activation_tick=activation_tick)
    adaptive = evalkit.evaluate_profile(
        controller, objects, profile, noise_std=noise, seed=seed)
    if static_gains is None:
        static_cache = part4b._estimate_cache_path(
            split, part4b.NOISES.index(noise), profile)
        static_estimates = part4b._load_estimates(static_cache)
        static_query, _ = part4b._project_query_to_train(
            train, part4b._estimate_to_object(objects,
                                              static_estimates["cnn_params"]))
        static_gains = part4b._knn_predict(train, labels, static_query, k=1)
    static = evalkit.evaluate_profile(
        PIDRegulator(static_gains), objects, profile,
        noise_std=noise, seed=seed)
    diagnostics = controller.diagnostics()
    return {"adaptive": adaptive, "frozen_cnn_knn": static}, diagnostics


def _run_online_smoke() -> dict:
    train, labels, cnn = part4b._load_cnn_and_labels()
    split = "v2_val"
    objects = load_split(DATA_DIR / f"{split}.npz")
    rows = []
    rng = np.random.default_rng(SEED + 99)
    for kind in KINDS:
        choices = np.flatnonzero(objects["kind"] == kind)
        rows.extend(rng.choice(choices, max(1, int(np.ceil(0.05 * len(choices)))),
                               replace=False).tolist())
    sample = _objects_subset(objects, np.asarray(sorted(rows), dtype=np.int64))
    seed = part4b._condition_seed(0, 2, 0)
    initial = part4b._estimate_condition(
        sample, model=cnn["model"], scales=cnn["scales"],
        target_mean=cnn["target_mean"], target_scale=cnn["target_scale"],
        policy=cnn["policy"], profile=SCENARIOS[0], noise=0.01, seed=seed)
    query, _ = part4b._project_query_to_train(
        train, part4b._estimate_to_object(sample, initial["cnn_params"]))
    static_gains = part4b._knn_predict(train, labels, query, k=1)
    started = time.perf_counter()
    outcomes, diagnostics = _run_online_condition(
        sample, train, labels, cnn, split=split, profile=SCENARIOS[0],
        noise=0.01, seed=seed, static_gains=static_gains)
    elapsed = time.perf_counter() - started
    fits = sum(len(success) for by_kind in diagnostics.values()
               for tick, success in by_kind["fit_success"].items()
               if tick in (600, 1000, 2000))
    full_fits = 500 * len((600, 1000, 2000)) * 1  # one profile/noise condition
    return {"sample_rows": rows, "noise_std": 0.01, "profile": SCENARIOS[0],
            "fit_count": int(fits), "elapsed_seconds": elapsed,
            "seconds_per_fit": elapsed / max(fits, 1),
            "estimated_one_split_one_profile_all_types_seconds": (
                elapsed * len(objects["kind"]) / len(sample["kind"])),
            "estimated_all_splits_profiles_noise_seconds": (
                elapsed * len(objects["kind"]) / len(sample["kind"]) * 2 * 3 * 4),
            "bumpless_max_delta": float(max(
                np.max(item["max_bumpless_delta"]) for item in diagnostics.values())),
            "skipped_switch_count": int(sum(
                np.sum(item["skipped_switches"]) for item in diagnostics.values())),
            "adaptive_settled_fraction": float(outcomes["adaptive"]["settled"].mean()),
            "frozen_settled_fraction": float(outcomes["frozen_cnn_knn"]["settled"].mean()),
            "full_fit_count_estimate": int(full_fits * 2 * 3 * 4),
            "under_two_hours": bool(
                elapsed * len(objects["kind"]) / len(sample["kind"]) * 2 * 3 * 4
                <= 7200.0)}


def _run_early_start_smoke() -> dict:
    train, labels, cnn = part4b._load_cnn_and_labels()
    split = "v2_val"
    full = load_split(DATA_DIR / f"{split}.npz")
    rows = []
    rng = np.random.default_rng(SEED + 98)
    for kind in KINDS:
        choices = np.flatnonzero(full["kind"] == kind)
        rows.extend(rng.choice(choices, max(1, int(np.ceil(0.05 * len(choices)))),
                               replace=False).tolist())
    sample = _objects_subset(full, np.asarray(sorted(rows), dtype=np.int64))
    data = []
    elapsed = 0.0
    original_tick = evalkit.IDENTIFICATION_TICKS
    try:
        for activation_tick in (100, 200):
            evalkit.IDENTIFICATION_TICKS = activation_tick
            for noise_index, noise in enumerate((0.0, 0.01)):
                seed = SEED + 980_000 + activation_tick * 10 + noise_index
                started = time.perf_counter()
                outcomes, diagnostics = _run_online_condition(
                    sample, train, labels, cnn, split=split,
                    profile=SCENARIOS[0], noise=noise, seed=seed,
                    activation_tick=activation_tick,
                    static_gains=np.zeros((len(sample["kind"]), 3), dtype=float))
                condition_elapsed = time.perf_counter() - started
                elapsed += condition_elapsed
                dynamic = outcomes["adaptive"]
                row = {"activation_tick": activation_tick, "noise_std": noise,
                       "elapsed_seconds": condition_elapsed,
                       "stabilized_fraction": float(dynamic["settled"].mean()),
                       "cold_peak_max": float(np.max(dynamic["cold_peak"])),
                       "cold_peak_unstable_max": float(np.max(
                           dynamic["cold_peak"][sample["kind"] == "unstable"])),
                       "cold_peak_unstable_p95": float(np.quantile(
                           dynamic["cold_peak"][sample["kind"] == "unstable"], 0.95)),
                       "bumpless_max_delta": float(max(
                           np.max(item["max_bumpless_delta"])
                           for item in diagnostics.values())),
                       "skipped_switches": int(sum(
                           np.sum(item["skipped_switches"])
                           for item in diagnostics.values()))}
                data.append(row)
    finally:
        evalkit.IDENTIFICATION_TICKS = original_tick
    return {"split": split, "sample_size": len(sample["kind"]),
            "sample_indices": sorted(rows), "conditions": data,
            "elapsed_seconds": elapsed,
            "note": "dummy zero-gain frozen outcome is ignored; only adaptive start-time and cold-start metrics are reported"}


def _online_condition_path(split: str, noise_index: int, profile_index: int) -> Path:
    return RESULTS_DIR / f"part_4c_online_{split}_n{noise_index}_p{profile_index}.npz"


def _save_online_condition(path: Path, outcomes: dict, diagnostics: dict) -> None:
    payload = {}
    for method, result in outcomes.items():
        for field in ("settled", "iae", "cold_peak", "max_abs_u", "max_delta_u"):
            payload[f"{method}__{field}"] = result[field]
    for kind, details in diagnostics.items():
        payload[f"{kind}__max_bumpless_delta"] = details["max_bumpless_delta"]
        payload[f"{kind}__skipped_switches"] = details["skipped_switches"]
        for tick, success in details["fit_success"].items():
            payload[f"{kind}__success__{tick}"] = success
        for tick, errors in details["parameter_errors"].items():
            for parameter, values in errors.items():
                payload[f"{kind}__error__{tick}__{parameter}"] = values
    np.savez_compressed(path, **payload)


def _load_online_condition(path: Path) -> tuple[dict, dict]:
    with np.load(path, allow_pickle=False) as archive:
        payload = {name: archive[name].copy() for name in archive.files}
    outcomes = {}
    for method in ("adaptive", "frozen_cnn_knn"):
        outcomes[method] = {
            field: payload[f"{method}__{field}"]
            for field in ("settled", "iae", "cold_peak", "max_abs_u", "max_delta_u")}
    diagnostics = {}
    for kind in KINDS:
        by_tick_success = {}
        by_tick_errors = {}
        for tick in (300, 600, 1000, 2000):
            success_key = f"{kind}__success__{tick}"
            if success_key in payload:
                by_tick_success[tick] = payload[success_key]
            error_fields = {
                name.rsplit("__", 1)[-1]: value
                for name, value in payload.items()
                if name.startswith(f"{kind}__error__{tick}__")
            }
            if error_fields:
                by_tick_errors[tick] = error_fields
        diagnostics[kind] = {
            "fit_success": by_tick_success,
            "parameter_errors": by_tick_errors,
            "max_bumpless_delta": payload[f"{kind}__max_bumpless_delta"],
            "skipped_switches": payload[f"{kind}__skipped_switches"],
        }
    return outcomes, diagnostics


def _summarize_online_conditions(objects_by_split: dict, records: dict) -> dict:
    stabilization = []
    iae_ratios = []
    switching = []
    cold_start = []
    parameter_errors = []
    elapsed = 0.0
    for split_index, split in enumerate(("v2_val", "v2_valb")):
        objects = objects_by_split[split]
        for noise_index, noise in enumerate((0.0, 0.005, 0.01, 0.02)):
            outcomes = {method: {} for method in ("adaptive", "frozen_cnn_knn")}
            diagnostics_by_profile = {}
            for profile_index, profile in enumerate(SCENARIOS):
                entry = records[(split, noise_index, profile_index)]
                diagnostics_by_profile[profile] = entry["diagnostics"]
                for method, outcome in entry["outcomes"].items():
                    outcomes[method][profile] = outcome
            condition_seed = BOOTSTRAP_SEED + split_index * 100_000 + noise_index * 1_000
            for method, profiles in outcomes.items():
                flags = np.column_stack([profiles[profile]["settled"]
                                          for profile in SCENARIOS])
                overall = _stratified_overall(flags, objects,
                                              seed=condition_seed + (0 if method == "adaptive" else 100))
                stabilization.append({"split": split, "noise_std": noise,
                                      "method": method, "kind": "overall", **overall})
                for kind_index, kind in enumerate(KINDS):
                    rows = np.flatnonzero(objects["kind"] == kind)
                    summary = bootstrap_summary(
                        flags[rows].mean(axis=1), objects, statistic="fraction",
                        seed=condition_seed + kind_index + 1
                        + (0 if method == "adaptive" else 100), rows=rows)
                    stabilization.append({"split": split, "noise_std": noise,
                                          "method": method, "kind": kind, **summary})
            for profile_index, profile in enumerate(SCENARIOS):
                adaptive = outcomes["adaptive"][profile]
                frozen = outcomes["frozen_cnn_knn"][profile]
                common = adaptive["settled"] & frozen["settled"]
                ratio = part4b._cluster_median_ratio(
                    adaptive["iae"], frozen["iae"], common, objects,
                    seed=condition_seed + profile_index + 500)
                iae_ratios.append({"split": split, "noise_std": noise,
                                   "profile": profile, **ratio})
                for kind_index, kind in enumerate(KINDS):
                    rows = np.flatnonzero(objects["kind"] == kind)
                    values = adaptive["cold_peak"][rows]
                    p95 = bootstrap_summary(
                        values, objects, statistic="p90", rows=rows,
                        seed=condition_seed + kind_index + profile_index + 700)
                    cold_start.append({"split": split, "noise_std": noise,
                                       "profile": profile, "kind": kind,
                                       "cold_peak_p95": p95,
                                       "cold_peak_max": float(np.max(values))})
                adaptive_switches = [diagnostics_by_profile[profile][kind]
                                     for kind in KINDS]
                max_delta = max(float(np.max(item["max_bumpless_delta"]))
                                for item in adaptive_switches)
                skipped = sum(int(np.sum(item["skipped_switches"]))
                              for item in adaptive_switches)
                switching.append({"split": split, "noise_std": noise,
                                  "profile": profile,
                                  "max_bumpless_delta_u": max_delta,
                                  "skipped_switch_count": skipped})
            for kind_index, kind in enumerate(KINDS):
                object_rows = np.flatnonzero(objects["kind"] == kind)
                ticks = (300, 600, 1000, 2000)
                params = PARAMETERS_BY_KIND[kind]
                for tick in ticks:
                    for parameter in params:
                        profile_error_arrays = []
                        success_arrays = []
                        for profile in SCENARIOS:
                            diag = diagnostics_by_profile[profile][kind]
                            if tick not in diag["parameter_errors"]:
                                continue
                            profile_error_arrays.append(
                                diag["parameter_errors"][tick][parameter])
                            if tick in diag["fit_success"]:
                                success_arrays.append(diag["fit_success"][tick])
                        if not profile_error_arrays:
                            continue
                        # Repeated profiles are averaged within object before bootstrap.
                        error_by_object = np.mean(np.column_stack(profile_error_arrays), axis=1)
                        for metric in ("median", "p90"):
                            summary = bootstrap_summary(
                                error_by_object, objects, statistic=metric,
                                rows=object_rows,
                                seed=condition_seed + kind_index * 1000 + tick
                                + params.index(parameter) + (0 if metric == "median" else 100))
                            parameter_errors.append({
                                "split": split, "noise_std": noise, "tick": tick,
                                "kind": kind, "parameter": parameter,
                                "metric": metric, **summary,
                                "success_fraction": (float(np.mean(np.concatenate(success_arrays)))
                                                     if success_arrays else None),
                            })
    threshold_rows = []
    for split in ("v2_val", "v2_valb"):
        for method in ("adaptive", "frozen_cnn_knn"):
            lookup = {(row["noise_std"], row["kind"]): row
                      for row in stabilization if row["split"] == split
                      and row["method"] == method}
            overall = lookup.get((0.0, "overall"))
            kinds = [lookup.get((0.0, kind)) for kind in KINDS]
            p1_point = bool(overall and overall["estimate"] >= 0.97
                            and all(row and row["estimate"] >= 0.95 for row in kinds))
            p1_ci = bool(overall and overall["ci95"][0] >= 0.97
                         and all(row and row["ci95"][0] >= 0.95 for row in kinds))
            threshold_rows.append({"split": split, "method": method,
                                   "criterion": "P1", "noise_std": 0.0,
                                   "point_pass": p1_point, "ci_lower_pass": p1_ci,
                                   "overall": overall,
                                   "by_kind": {kind: lookup.get((0.0, kind))
                                               for kind in KINDS}})
            for noise, target in P3_TARGETS.items():
                row = lookup.get((noise, "overall"))
                threshold_rows.append({
                    "split": split, "method": method, "criterion": "P3",
                    "noise_std": noise, "target": target,
                    "point_pass": bool(row and row["estimate"] >= target),
                    "ci_lower_pass": bool(row and row["ci95"][0] >= target),
                    "overall": row,
                })
    return {"stabilization": stabilization, "iae_ratios": iae_ratios,
            "switching": switching, "cold_start": cold_start,
            "parameter_errors": parameter_errors,
            "p1_p3_thresholds": threshold_rows,
            "elapsed_seconds": elapsed}


def _run_online_full(start_index: int, count: int) -> dict:
    train, labels, cnn = part4b._load_cnn_and_labels()
    objects_by_split = {
        split: load_split(DATA_DIR / f"{split}.npz")
        for split in ("v2_val", "v2_valb")}
    conditions = [(split, noise_index, profile_index)
                  for split in ("v2_val", "v2_valb")
                  for noise_index in range(4)
                  for profile_index in range(len(SCENARIOS))]
    if start_index < 0 or count < 1 or start_index >= len(conditions):
        raise ValueError("invalid online condition range")
    records = {}
    elapsed = 0.0
    for condition_index, (split, noise_index, profile_index) in enumerate(conditions):
        path = _online_condition_path(split, noise_index, profile_index)
        if not path.exists() and start_index <= condition_index < start_index + count:
            objects = objects_by_split[split]
            seed = part4b._condition_seed(
                ("v2_val", "v2_valb").index(split), noise_index, profile_index)
            started = time.perf_counter()
            outcomes, diagnostics = _run_online_condition(
                objects, train, labels, cnn, split=split,
                profile=SCENARIOS[profile_index],
                noise=(0.0, 0.005, 0.01, 0.02)[noise_index], seed=seed)
            condition_seconds = time.perf_counter() - started
            _save_online_condition(path, outcomes, diagnostics)
            elapsed += condition_seconds
            _write_json(ONLINE_PROGRESS_PATH, {
                "last_condition_index": condition_index,
                "completed_conditions": sum(
                    _online_condition_path(s, n, p).exists()
                    for s, n, p in conditions),
                "elapsed_seconds_this_block": elapsed,
                "v2_test_opened": False,
            })
        if path.exists():
            outcomes, diagnostics = _load_online_condition(path)
            records[(split, noise_index, profile_index)] = {
                "outcomes": outcomes, "diagnostics": diagnostics}
    completed = len(records)
    summary = (_summarize_online_conditions(objects_by_split, records)
               if completed == len(conditions) else None)
    return {"completed_conditions": completed, "total_conditions": len(conditions),
            "elapsed_seconds_this_block": elapsed,
            "summary": summary,
            "all_complete": completed == len(conditions)}


def _write_calibration_svg(part4b_result: dict) -> None:
    rows = part4b_result["uncertainty_calibration"]
    points = []
    for row in rows:
        x = row.get("median_standard_error")
        y = row.get("mean_actual_error")
        if x is None or y is None or not np.isfinite(x) or not np.isfinite(y):
            continue
        points.append((float(x), float(y)))
    maximum = max([point for pair in points for point in pair], default=1.0)
    maximum = max(maximum, 1e-6)
    left, top, size = 60.0, 20.0, 360.0
    scale = size / maximum
    circles = []
    for x, y in points:
        cx = left + x * scale
        cy = top + size - y * scale
        circles.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="3" fill="#2878b5"/>')
    diag_end = min(maximum, 1.0)
    diag = f'<line x1="{left}" y1="{top + size}" x2="{left + diag_end * scale:.2f}" y2="{top + size - diag_end * scale:.2f}" stroke="#444" stroke-dasharray="5,4"/>'
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="460" height="440" viewBox="0 0 460 440">'
        '<rect width="100%" height="100%" fill="white"/>'
        '<text x="230" y="16" text-anchor="middle" font-size="13">NLS: предсказанная SE и фактическая ошибка</text>'
        f'<line x1="{left}" y1="{top + size}" x2="{left + size}" y2="{top + size}" stroke="black"/>'
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + size}" stroke="black"/>'
        f'{diag}{"".join(circles)}'
        '<text x="240" y="425" text-anchor="middle" font-size="12">Медианная предсказанная SE</text>'
        '<text x="14" y="200" transform="rotate(-90 14 200)" text-anchor="middle" font-size="12">Средняя абсолютная ошибка</text>'
        '</svg>')
    CALIBRATION_SVG.write_text(svg, encoding="utf-8")


def _fmt_ci(value: float, ci: list[float] | None, *, percent=False) -> str:
    if ci is None:
        return "н/д"
    scale = 100.0 if percent else 1.0
    suffix = "%" if percent else ""
    return (f"{value * scale:.1f}{suffix} "
            f"[{ci[0] * scale:.1f}{suffix}; {ci[1] * scale:.1f}{suffix}]")


def _build_report(payload: dict) -> str:
    lines = [
        "# Отчёт Части 4в (проверка бюджета и доступные результаты)", "",
        "## Простыми словами", "",
        "В начале собраны результаты Части 4б, чтобы увидеть исходные различия между teacher, оценками CNN/МНК и резервным ПИ. "
        + ("Для трёх дополнительных уровней шума рассчитана кривая стабилизации на обоих validation-наборах. "
           if payload["noise_curve_elapsed_seconds"] > 0 else
           "Дополнительные уровни шума ещё не рассчитывались в этом промежуточном рендере. ")
        + ("Также проверены типовые пробные сигналы и оценено время полного перебора по малой стратифицированной выборке. "
           if payload.get("probe_smoke") else
           "Проверка новых пробных сигналов ещё не запускалась в этом промежуточном рендере. ")
        + "Полный перебор не запускается, если прогноз превышает двухчасовой CPU-бюджет; это предотвращает незапланированный тяжёлый расчёт. "
        + "Таблицы идентификации, Fisher-границы и закрытый контур будут отмечены как выполненные только после фактического запуска. "
        + "Запечатанный `v2_test` не использовался, а prereg-документы не менялись.", "",
        "## 0. Исходная стабилизация по типам и резервный ПИ", "",
        "Для шумов `0, 0.5, 1, 2%` ниже приведены ранее рассчитанные результаты Части 4б; 95%-е интервалы кластеризованы по физическим объектам.", "",
        "| Split | Шум σy | Метод | Тип | Стабилизация [95% ДИ] |", "|---|---:|---|---|---:|",
    ]
    rates = payload["stabilization_curve"]
    for row in rates:
        if row["noise_std"] not in (0.0, 0.005, 0.01, 0.02):
            continue
        method = METHODS.get(row["method"], row["method"])
        lines.append(
            f"| `{row['split']}` | {row['noise_std'] * 100:.2f}% | {method} | "
            f"`{row['kind']}` | {_fmt_ci(row['estimate'], row['ci95'], percent=True)} |")
    lines.extend(("", "### Сходимость резервного ПИ на колебательных объектах", "",
                  "Это повторно использованные измерения Части 4б: доля объектов, у которых хвостовая ошибка укладывается в исходный критерий; средний IAE посчитан по всем конечным эпизодам.", "",
                  "| Split | Шум | Профиль | Стабилизация [95% ДИ] | Средний IAE [95% ДИ] | Не сошлись (медианы ωn/ζ) |",
                  "|---|---:|---|---:|---:|---:|"))
    pi_lookup = payload["pi_evaluation"]
    for row in pi_lookup:
        failure = row["failure_median_omega_zeta"]
        lines.append(
            f"| `{row['split']}` | {row['noise_std'] * 100:.1f}% | `{row['profile']}` | "
            f"{_fmt_ci(row['stabilized_fraction'], row['ci95'], percent=True)} | "
            f"{row['mean_iae']:.3f} [{row['mean_iae_ci95'][0]:.3f}; {row['mean_iae_ci95'][1]:.3f}] | "
            f"{failure['failure_count']} ({failure['omega_n']:.3f}/{failure['zeta']:.3f}) |")
    lines.extend(("", "### Калибровка неопределённости МНК", "",
                  f"График: ![SE против фактической ошибки](part_4c_uncertainty_calibration.svg). "
                  f"Калибровка рассчитана в Части 4б; это повторное использование, не новый шумовой прогон.", "",
                  "| Split | Шум | Тип | Параметр | N / кластеры | Факт. средняя ошибка | Median SE | Coverage ±1.96 SE |", "|---|---:|---|---|---:|---:|---:|---:|"))
    for row in payload["uncertainty_calibration"]:
        lines.append(
            f"| `{row['split']}` | {row['noise_std'] * 100:.1f}% | `{row['kind']}` | "
            f"`{row['parameter']}` | {row['objects']} / {row['physical_clusters']} | "
            f"{row['mean_actual_error']:.3f} | {row['median_standard_error']:.3f} | "
            f"{_fmt_ci(row['coverage_1_96se'], row['coverage_1_96se_ci95'], percent=True)} |")
    lines.extend(("", "## Дополнительная шумовая кривая", "",
                  "Точки `0, 0.5, 1, 2%` взяты из Части 4б. Точки `0.25, 0.75, 1.5%` рассчитаны отдельно при одинаковых шумовых отсчётах для сравниваемых регуляторов.", "",
                  "| Split | Метод | Шум % | Тип | Доля стабилизаций [95% ДИ] |", "|---|---|---:|---|---:|"))
    for row in sorted(payload["stabilization_curve"],
                       key=lambda item: (item["split"], item["method"],
                                         item["noise_std"], str(item["kind"]))):
        if row["noise_std"] in (0.0, 0.005, 0.01, 0.02):
            continue
        lines.append(
            f"| `{row['split']}` | {METHODS.get(row['method'], row['method'])} | "
            f"{row['noise_std'] * 100:.2f} | `{row['kind']}` | "
            f"{_fmt_ci(row['estimate'], row['ci95'], percent=True)} |")
    lines.extend(("", "### Пересечение суммарной стабилизации с 90%", "",
                  "Пересечение найдено линейной интерполяцией между измеренными соседними уровнями шума; значение не является новым prereg-порогом.", "",
                  "| Split | Метод | σy при 90% (интерполяция) |", "|---|---|---:|"))
    for row in payload["noise_90_crossing"]:
        value = row["noise_std"]
        text = "выше 2%" if value is None and row["all_above"] else (
            "≤0%" if value is None else f"{value * 100:.2f}%")
        lines.append(f"| `{row['split']}` | {METHODS.get(row['method'], row['method'])} | {text} |")
    if payload.get("identification_rows"):
        lines.extend(("", "## 1. Ошибка идентификации: медиана, p90 и допуск", "",
                      "Ошибка — абсолютная относительная ошибка; для `sign.K` учитывается неправильный знак, для задержки ошибка нормирована на истинную задержку. ДИ — кластерный bootstrap по физическим объектам.", "",
                      "| Split | Шум | Такт | Тип | Параметр | Оценщик | Медиана [95% ДИ] | p90 [95% ДИ] | σ* (%) | В допуске [95% ДИ] |", "|---|---:|---:|---|---|---|---:|---:|---:|---:|"))
        lookup = {}
        for row in payload["identification_rows"]:
            lookup[(row["split"], row["noise_std"], row["tick"], row["kind"],
                    row["parameter"], row["estimator"], row["metric"])] = row
        for key in sorted({key[:6] for key in lookup}):
            median = lookup.get((*key, "median"))
            p90 = lookup.get((*key, "p90"))
            if median is None or p90 is None:
                continue
            fraction = median["within_tolerance"]
            censoring = median.get("sigma_star_censoring", "crossing")
            sigma_label = ("<" if censoring == "below_tested_range" else
                           ">" if censoring == "above_tested_range" else "")
            lines.append(
                f"| `{key[0]}` | {key[1] * 100:.2f}% | {key[2]} | `{key[3]}` | "
                f"`{key[4]}` | `{key[5]}` | "
                f"{_fmt_ci(median['estimate'], median['ci95'])} | "
                f"{_fmt_ci(p90['estimate'], p90['ci95'])} | "
                f"{sigma_label}{median['sigma_star_percent']:.1f}% | "
                f"{_fmt_ci(fraction['estimate'], fraction['ci95'], percent=True)} |")
    if payload.get("crlb_rows"):
        lines.extend(("", "## 2. Fisher/CRLB текущей пробы", "",
                      "CRLB — стандартная ошибка в координатах модели для текущего сигнала `0.08` на шести тактах; NLS-ошибка взята из кэша Части 4б при той же предыстории. Для сопоставления медианы абсолютной ошибки используется масштаб `0.674·SE` (ожидаемая медиана модуля нормальной ошибки); это диагностическое сравнение, а не строгая проверка эффективности оценщика.", "",
                      "| Split | Шум | Тип | Параметр | CRLB median / p90 [95% ДИ] | NLS median / p90 [95% ДИ] | median abs error / (0.674·CRLB SE) [95% ДИ] |", "|---|---:|---|---|---:|---:|---:|"))
        grouped = {}
        for row in payload["crlb_rows"]:
            if row["measure"] == "median_error_to_bound_ratio":
                grouped.setdefault((row["split"], row["noise_std"], row["kind"],
                                    row["parameter"]), {})["ratio"] = row
            else:
                grouped.setdefault((row["split"], row["noise_std"], row["kind"],
                                    row["parameter"]), {}).setdefault(
                                        row["measure"], {})[row["metric"]] = row
        for key, values in sorted(grouped.items()):
            c = values.get("CRLB_std", {})
            n = values.get("NLS_error", {})
            ratio = values.get("ratio")
            if "median" not in c or "p90" not in c or "median" not in n or "p90" not in n:
                continue
            c_text = (f"{_fmt_ci(c['median']['estimate'], c['median']['ci95'])} / "
                      f"{_fmt_ci(c['p90']['estimate'], c['p90']['ci95'])}")
            n_text = (f"{_fmt_ci(n['median']['estimate'], n['median']['ci95'])} / "
                      f"{_fmt_ci(n['p90']['estimate'], n['p90']['ci95'])}")
            lines.append(
                f"| `{key[0]}` | {key[1] * 100:.1f}% | `{key[2]}` | `{key[3]}` | "
                f"{c_text} | {n_text} | "
                f"{_fmt_ci(ratio['estimate'], ratio['ci95'])} |")
    if payload.get("p3_oscillatory_requirements"):
        lines.extend(("", "## Требуемая стабилизация oscillatory для P3", "",
                      "Требуемая доля вычислена из фактических долей остальных типов с весами `0.4/0.4/0.2`. Интервал — консервативная комбинация маргинальных 95% ДИ unstable/sign, а не совместный bootstrap; фактическая oscillatory-доля имеет свой кластерный 95% ДИ.", "",
                      "| Split | Метод | Шум | P3 цель | Требуется oscillatory [консервативный диапазон] | Фактически [95% ДИ] | Требование >100% |", "|---|---|---:|---:|---:|---:|---|"))
        for row in payload["p3_oscillatory_requirements"]:
            req_ci = row["required_oscillatory_conservative_ci95"]
            lines.append(
                f"| `{row['split']}` | {METHODS.get(row['method'], row['method'])} | "
                f"{row['noise_std'] * 100:.1f}% | {row['target_overall'] * 100:.1f}% | "
                f"{row['required_oscillatory'] * 100:.1f}% "
                f"[{req_ci[0] * 100:.1f}; {req_ci[1] * 100:.1f}] | "
                f"{_fmt_ci(row['actual_oscillatory'], row['actual_oscillatory_ci95'], percent=True)} | "
                f"{'да' if row['required_exceeds_one'] else 'нет'} |")
    if payload.get("probe_smoke"):
        lines.extend(("", "## 3. Smoke: пробные сигналы и бюджет", "",
                      "Проверены три репрезентативные формы на 5% стратифицированной выборке каждого split. Это оценка времени/риска и не является выбором топ-3.", "",
                      "| Split | Сигнал | Тип | N | NLS median / p90 ошибки | Пик cold start max | Safety по выборке |", "|---|---|---|---:|---|---:|---|"))
        smoke = payload["probe_smoke"]
        for split, data in smoke["candidate_rows_by_split"].items():
            for candidate in data["candidate_rows"]:
                for kind in KINDS:
                    item = candidate["by_kind"][kind]
                    errors = ", ".join(
                        f"{name} {values['median_relative_error']:.3f}/{values['p90_relative_error']:.3f}"
                        for name, values in item["parameters"].items())
                    safe = (item["within_peak_limit_5"]
                            and item["not_worse_than_control_median"]
                            and candidate["max_abs_u"] <= 5.0)
                    lines.append(
                        f"| `{split}` | `{candidate['name']}` | `{kind}` | "
                        f"{item['sample_objects']} | {errors} | {item['cold_peak_max']:.3f} | "
                        f"{'да (только smoke)' if safe else 'нет/не подтверждено'} |")
        lines.extend(("", f"Скорость NLS в smoke: {smoke['mean_fit_seconds']:.4f} с/fit; "
                      f"Fisher: {smoke['mean_fisher_seconds']:.4f} с/оценку.",
                      f"Прогноз полного перебора 30 сигналов × 3 шума: "
                      f"{smoke['estimated_full_hours']:.2f} ч ({smoke['estimated_full_seconds']:.0f} с), "
                      "без классификации и онлайн-переоценок.",
                      f"Полный перебор разрешён бюджетом: `{'да' if smoke['full_probe_sweep_allowed'] else 'нет'}`."))
    if payload.get("probe_full"):
        probe = payload["probe_full"]
        selection = probe.get("selection")
        lines.extend(("", "## 3б. Полный sweep пробных сигналов", ""))
        if selection:
            lines.extend((
                f"Выбор только по `v2_val`: top-3 индексы `{selection['top3_indices']}`; "
                f"допустимых по safety кандидатов: {selection['n_admissible']}.",
                "`v2_valb` приведён только для подтверждения и не использовался для переотбора.", "",
                "Все 30 кандидатов, условия и подробные CRLB/NLS-метрики по параметрам сохранены в `part_4c.json`; ниже — ranking и подробности top-3.", "",
                "| Ранг | Индекс | Сигнал | Допустим | Joint unstable K+θ [95% ДИ] | Oscillatory ωn [95% ДИ] | Median worst CRLB/σ* [95% ДИ] | v2_valb: safety |",
                "|---:|---:|---|---|---:|---:|---:|---|"))
            for rank, row in enumerate(selection["ranked_v2_val"], start=1):
                safety = "ожидает"
                if str(row["index"]) in selection["v2_valb_confirmation"]:
                    safety = str(selection["v2_valb_confirmation"][str(row["index"])]
                                  ["admissible"])
                lines.append(
                    f"| {rank} | {row['index']} | `{row['name']}` | "
                    f"{'да' if row['admissible'] else 'нет'} | "
                    f"{_fmt_ci(row['score']['unstable_K_theta_joint_min_fraction'], row['score']['unstable_K_theta_joint_min_fraction_ci95'], percent=True)} | "
                    f"{_fmt_ci(row['score']['oscillatory_omega_min_fraction'], row['score']['oscillatory_omega_min_fraction_ci95'], percent=True)} | "
                    f"{_fmt_ci(row['score']['worst_primary_crlb_over_tolerance'], row['score']['worst_primary_crlb_over_tolerance_ci95'])} | {safety} |")
            lines.extend(("", "### Детальные метрики top-3 на обоих split", "",
                          "В каждой ячейке `NLS` и `CRLB-SE` приведены медиана/p90; для NLS также показана доля в `σ*` с кластерным 95% ДИ.", "",
                          "| Сигнал | Split | Шум | Тип/параметр | NLS median / p90 | CRLB-SE median / p90 | В σ* [95% ДИ] |", "|---|---|---:|---|---:|---:|---:|"))
            for signal_index in selection["top3_indices"]:
                signal_entry = probe["candidate_results"][str(signal_index)]
                for split in ("v2_val", "v2_valb"):
                    if split not in signal_entry["by_split"]:
                        continue
                    summary = signal_entry["by_split"][split]
                    for noise_row in summary["noise_rows"]:
                        for kind in KINDS:
                            for parameter, metrics in noise_row["by_kind"][kind].items():
                                nls = metrics["nls_error"]
                                crlb = metrics["crlb_se"]
                                frac = metrics["within_tolerance"]
                                frac_text = ("нет допуска" if frac is None else
                                             _fmt_ci(frac["estimate"], frac["ci95"],
                                                     percent=True))
                                lines.append(
                                    f"| `{summary['name']}` | `{split}` | "
                                    f"{noise_row['noise_std'] * 100:.1f}% | "
                                    f"`{kind}.{parameter}` | "
                                    f"{_fmt_ci(nls['median']['estimate'], nls['median']['ci95'])} / "
                                    f"{_fmt_ci(nls['p90']['estimate'], nls['p90']['ci95'])} | "
                                    f"{_fmt_ci(crlb['median']['estimate'], crlb['median']['ci95'])} / "
                                    f"{_fmt_ci(crlb['p90']['estimate'], crlb['p90']['ci95'])} | "
                                    f"{frac_text} |")
        else:
            lines.append("Полный перебор ещё не завершён; результаты сохранены по кандидатам в JSON/progress.")
    if payload.get("classification"):
        classification = payload["classification"]
        lines.extend(("", "## 4. Ранняя классификация типа", "",
                      "Nearest-centroid обучен по `v2_train`; признаки частичного отклика заданы в протоколе. Надёжность — accuracy ≥95% и recall ≥90% для каждого типа; таблица показывает validation-оценки с кластерными интервалами.", "",
                      "| Шум | Такт | Split | Accuracy [95% ДИ] | Recall unstable | Recall oscillatory | Recall sign |", "|---:|---:|---|---:|---:|---:|---:|"))
        for row in classification["metrics"]:
            recalls = row["recall_by_kind"]
            lines.append(
                f"| {row['noise_std'] * 100:.1f}% | {row['tick']} | `{row['split']}` | "
                f"{_fmt_ci(row['overall_accuracy']['estimate'], row['overall_accuracy']['ci95'], percent=True)} | "
                + " | ".join(_fmt_ci(recalls[kind]["estimate"],
                                      recalls[kind]["ci95"], percent=True)
                               for kind in KINDS) + " |")
        lines.extend(("", "| Шум | Первый надёжный такт по v2_val | Подтверждён v2_valb |",
                      "|---:|---:|---|"))
        for noise, result in classification["reliable_ticks"].items():
            tick = result["selected_tick_from_v2_val"]
            lines.append(f"| {float(noise) * 100:.1f}% | {tick if tick is not None else 'не найден'} | "
                         f"{'да' if result['v2_valb_confirmed'] else 'нет'} |")
        lines.append("")
        lines.append(f"Схема короткая проба → тип → проба по типу: **не запускалась** — {classification['type_specific_probe_reason']}; не подменялся провал порога надёжности.")
    if payload.get("online_smoke"):
        smoke = payload["online_smoke"]
        lines.extend(("", "## 5. Smoke замкнутой идентификации", "",
                      "Начальные коэффициенты получены как `CNN→KNN`; обновления `NLS→KNN` выполняются на 600/1000/2000 и компенсируют интегратор в момент переключения. Smoke использует 5% `v2_val`, один профиль и шум 1%; он предназначен только для оценки времени и кода переключения.", "",
                      "| N объектов | Fit NLS | Время (с) | Прогноз полный (ч) | Max Δu на переключении | Пропуски Ki≈0 | Доля стабилизаций adaptive / frozen (smoke) |", "|---:|---:|---:|---:|---:|---:|---:|",
                      f"| {len(smoke['sample_rows'])} | {smoke['fit_count']} | {smoke['elapsed_seconds']:.1f} | {smoke['estimated_all_splits_profiles_noise_seconds'] / 3600:.2f} | {smoke['bumpless_max_delta']:.3e} | {smoke['skipped_switch_count']} | {smoke['adaptive_settled_fraction']:.1%} / {smoke['frozen_settled_fraction']:.1%} |",
                      ""))
    if payload.get("early_start_smoke"):
        early = payload["early_start_smoke"]
        lines.extend(("## 5а. Цена раннего старта (smoke)", "",
                      f"Сравнение выполнено на {early['sample_size']} объектах `v2_val`; это только диагностический фрагмент, а не P1/P3 оценка.", "",
                      "| Такт включения | Шум | Стабилизация | Пик cold start unstable p95 / max | Max Δu на переключении | Время (с) |", "|---:|---:|---:|---:|---:|---:|"))
        for row in early["conditions"]:
            lines.append(
                f"| {row['activation_tick']} | {row['noise_std'] * 100:.1f}% | "
                f"{row['stabilized_fraction']:.1%} | "
                f"{row['cold_peak_unstable_p95']:.3f} / {row['cold_peak_unstable_max']:.3f} | "
                f"{row['bumpless_max_delta']:.3e} | {row['elapsed_seconds']:.1f} |")
        lines.append("")
    if payload.get("online_full", {}).get("summary"):
        summary = payload["online_full"]["summary"]
        lines.extend(("## 5б. Полный замкнутый контур: P1/P3 и сравнение", "",
                      "Начальная настройка заморожена после первого `CNN→KNN`; обновления на 600/1000/2000 используют NLS на известном (y,u) и профиле возмущения, затем выполняется безударная компенсация интегратора.", "",
                      "| Split | Критерий | Метод | Шум | Цель | Суммарная стабилизация [95% ДИ] | По точке | Нижняя граница ДИ |", "|---|---|---|---:|---:|---:|---|---|"))
        for row in summary["p1_p3_thresholds"]:
            overall = row["overall"]
            target = 0.97 if row["criterion"] == "P1" else row["target"]
            target_text = "97% + ≥95% каждый тип" if row["criterion"] == "P1" else f"{target * 100:.0f}%"
            lines.append(
                f"| `{row['split']}` | {row['criterion']} | "
                f"{METHODS.get(row['method'], row['method'])} | "
                f"{row['noise_std'] * 100:.1f}% | {target_text} | "
                f"{_fmt_ci(overall['estimate'], overall['ci95'], percent=True)} | "
                f"{'да' if row['point_pass'] else 'нет'} | "
                f"{'да' if row['ci_lower_pass'] else 'нет'} |")
        lines.extend(("", "### Стабилизация по типам", "",
                      "| Split | Шум | Метод | Тип | Доля [95% ДИ] |", "|---|---:|---|---|---:|"))
        for row in summary["stabilization"]:
            if row["kind"] == "overall":
                continue
            lines.append(
                f"| `{row['split']}` | {row['noise_std'] * 100:.1f}% | "
                f"{METHODS.get(row['method'], row['method'])} | `{row['kind']}` | "
                f"{_fmt_ci(row['estimate'], row['ci95'], percent=True)} |")
        lines.extend(("", "### Парное IAE и безударное переключение", "",
                      "IAE-отношение рассчитано только на эпизодах, стабилизированных обоими вариантами.", "",
                      "| Split | Шум | Профиль | IAE ratio adaptive/frozen [95% ДИ] | Общих стабилизированных | max Δu при смене | Пропуски Ki≈0 |", "|---|---:|---|---:|---:|---:|---:|"))
        switch_map = {(row["split"], row["noise_std"], row["profile"]): row
                      for row in summary["switching"]}
        for row in summary["iae_ratios"]:
            switch = switch_map[(row["split"], row["noise_std"], row["profile"])]
            ratio = row["estimate"]
            ci = row["ci95"]
            ratio_text = ("нет общих объектов" if ratio is None or ci is None
                          else _fmt_ci(ratio, ci))
            lines.append(
                f"| `{row['split']}` | {row['noise_std'] * 100:.1f}% | `{row['profile']}` | "
                f"{ratio_text} | {row['n_common_stabilized']} | "
                f"{switch['max_bumpless_delta_u']:.3e} | {switch['skipped_switch_count']} |")
        lines.extend(("", "### Фактическая ошибка оценок после активации", "",
                      "На такте 300 показана CNN-оценка, далее — NLS. Ошибки усреднены по трём профилям внутри каждого физического объекта перед кластерным bootstrap.", "",
                      "| Split | Шум | Такт | Тип.параметр | Медиана / p90 ошибки [95% ДИ] | Доля успешных NLS fits |", "|---|---:|---:|---|---:|---:|"))
        error_index = {}
        for row in summary["parameter_errors"]:
            if row["metric"] == "median":
                error_index[(row["split"], row["noise_std"], row["tick"],
                             row["kind"], row["parameter"])] = {"median": row}
            else:
                error_index.setdefault((row["split"], row["noise_std"], row["tick"],
                                        row["kind"], row["parameter"]), {})["p90"] = row
        for key, values in sorted(error_index.items()):
            median, p90 = values.get("median"), values.get("p90")
            if not median or not p90:
                continue
            lines.append(
                f"| `{key[0]}` | {key[1] * 100:.1f}% | {key[2]} | "
                f"`{key[3]}.{key[4]}` | "
                f"{_fmt_ci(median['estimate'], median['ci95'])} / "
                f"{_fmt_ci(p90['estimate'], p90['ci95'])} | "
                f"{median['success_fraction']:.1%} |")
    lines.extend(("", "## Выполнение остальных пунктов 4в", "",
                  "| Пункт | Статус |", "|---|---|"))
    for item in payload["completion_status"]:
        lines.append(f"| {item['item']} | {item['status']} |")
    identification_timing = payload.get("identification_timing", {})
    crlb_timing = payload.get("crlb_timing", {})
    probe_timing = payload.get("probe_full", {})
    online_timing = payload.get("online_full", {})
    identification_elapsed = (f"{identification_timing['elapsed_seconds']:.1f} с"
                              if identification_timing.get("timings") else "не сохранён")
    lines.extend(("", "### Учёт времени выполнения", "",
                  "| Этап | Измеренное время | Пояснение |", "|---|---:|---|",
                  f"| Дополнительная шумовая кривая | {payload['noise_curve_elapsed_seconds']:.1f} с | 6 условий, оба validation split |",
                  f"| CRLB текущей пробы | {crlb_timing.get('elapsed_seconds', 0.0):.2f} с | вычисление/агрегация сохранены |",
                  f"| Идентификация t=300/1000/2990 | {identification_elapsed} | исходный NLS runtime не сохранён; результаты восстановлены из checkpoint |"))
    if payload.get("probe_smoke"):
        probe_smoke = payload["probe_smoke"]
        signal_runtime = probe_timing.get("signal_evaluation_elapsed_seconds_total")
        signal_runtime_text = (f"{signal_runtime:.1f} с" if signal_runtime is not None
                               else "не сохранён")
        lines.append(
            f"| Sweep проб | {signal_runtime_text} (smoke-прогноз "
            f"{probe_smoke['estimated_full_seconds']:.0f} с) | повторная агрегация кэшей: "
            f"{probe_timing.get('summary_elapsed_seconds_total', 0.0):.1f} с; "+
            "исходный суммарный runtime signal-fitting не восстановлен |")
    if payload.get("online_smoke"):
        online_runtime = online_timing.get("elapsed_seconds_total")
        online_text = f"{online_runtime:.1f} с" if online_runtime is not None else "не сохранён"
        lines.append(
            f"| Полный замкнутый контур | {online_text} (smoke-прогноз "
            f"{payload['online_smoke']['estimated_all_splits_profiles_noise_seconds']:.0f} с) | "
            f"последний блок: {online_timing.get('elapsed_seconds_this_block', 0.0):.1f} с; "
            "суммарный runtime не аккумулировался |")
    if payload.get("early_start_smoke"):
        lines.append(
            f"| Ранний старт smoke | {payload['early_start_smoke']['elapsed_seconds']:.1f} с | "
            "4 условия на 5% `v2_val` |")
    lines.extend(("", "Время, утраченное при возобновлении/агрегации, не реконструировалось как CPU runtime; приведены исходный smoke-прогноз и доступные измеренные интервалы.", ""))
    lines.extend(("", "## Ограничения и честный вывод", "",
                  "- Все измерения только на synthetic validation-семействе. Для `sign` эффективное число независимых физических кластеров равно двум.",
                  "- CRLB задержки является локальной конечной разностью для модели с целочисленным задерживанием и не является строгой гладкой границей.",
                  "- Percentile-bootstrap ДИ могут не содержать точечную оценку при сильно асимметричных распределениях; для `sign` это особенно чувствительно, так как имеется только два физических кластера.",
                  "- Перенос результатов Части 4б не делает исходные метрики независимым повторным экспериментом.",
                  "- Никаких выводов о финальном prereg-успехе или реальном оборудовании не делается.",
                  "- `v2_test_opened=false`; `prereg_changed=false`; `amendment_2_changed=false`.", "",
                  "## Файлы и воспроизведение", "",
                  "- Протокол: `ideal_v2/reports/part_4c_protocol.md`; код: `ideal_v2/part4c_core.py`, `ideal_v2/run_part4c.py`; тест: `ideal_v2/tests/test_part4c.py`.",
                  "- Воспроизведение по этапам: `--base`, `--identification`, `--crlb`, `--probe-smoke`; затем `--probe-full --start-index N --count 6` для `N=0,6,12,18,24`, `--probe-confirm`, `--classification`, `--online-smoke`; далее `--online-full --start-index N --count 6` для `N=0,6,12,18`, `--early-start-smoke` и `--render-report`.",
                  "- Ранжирование использует все кандидаты только из `v2_val`; `--probe-confirm` загружает только top-3 на `v2_valb`. Расчёты сохраняют checkpoint по сигналу/условию.",
                  f"- Seeds: основной `{SEED}`, bootstrap `{BOOTSTRAP_SEED}`; elapsed шумовой кривой: {payload['noise_curve_elapsed_seconds']:.1f} с.",
                  "- Все новые файлы находятся в `ideal_v2/`.", ""))
    return "\n".join(lines)


def _noise_crossings(rows: list[dict]) -> list[dict]:
    crossings = []
    keys = sorted({(row["split"], row["method"]) for row in rows})
    for split, method in keys:
        points = sorted((row["noise_std"], row["estimate"])
                        for row in rows if row["split"] == split
                        and row["method"] == method and row["kind"] == "overall")
        crossing = None
        all_above = bool(points) and all(value >= 0.90 for _, value in points)
        if points and points[0][1] < 0.90:
            crossing = 0.0
        else:
            for (x0, y0), (x1, y1) in zip(points, points[1:]):
                if y0 >= 0.90 > y1:
                    crossing = x0 + (0.90 - y0) * (x1 - x0) / (y1 - y0)
                    break
        crossings.append({"split": split, "method": method,
                          "noise_std": crossing, "all_above": all_above})
    return crossings


def _p3_oscillatory_requirements(rows: list[dict]) -> list[dict]:
    indexed = {(row["split"], row["method"], row["noise_std"], row["kind"]): row
               for row in rows}
    result = []
    for (split, method, noise), target in sorted({
            (row["split"], row["method"], row["noise_std"]):
            P3_TARGETS[row["noise_std"]]
            for row in rows if row["kind"] == "overall"
            and row["noise_std"] in P3_TARGETS}.items()):
        unstable = indexed[(split, method, noise, "unstable")]
        oscillatory = indexed[(split, method, noise, "oscillatory")]
        sign = indexed[(split, method, noise, "sign")]
        required = (target - 0.4 * unstable["estimate"]
                    - 0.2 * sign["estimate"]) / 0.4
        u_ci, s_ci, o_ci = unstable["ci95"], sign["ci95"], oscillatory["ci95"]
        conservative_ci = [
            (target - 0.4 * u_ci[1] - 0.2 * s_ci[1]) / 0.4,
            (target - 0.4 * u_ci[0] - 0.2 * s_ci[0]) / 0.4,
        ]
        result.append({
            "split": split, "method": method, "noise_std": noise,
            "target_overall": target, "required_oscillatory": required,
            "required_oscillatory_conservative_ci95": conservative_ci,
            "actual_oscillatory": oscillatory["estimate"],
            "actual_oscillatory_ci95": o_ci,
            "required_exceeds_one": required > 1.0,
            "actual_meets_requirement": oscillatory["estimate"] >= required,
        })
    return result


def _execute_base(include_extra_noise: bool = True) -> dict:
    if not (ROOT / "reports" / "part_4c_protocol.md").exists():
        raise FileNotFoundError("part_4c_protocol.md must be written before the smoke")
    if not PART4B_PATH.exists():
        raise FileNotFoundError("Part 4b result is required")
    torch.set_num_threads(2)
    started = time.perf_counter()
    part4b_result = json.loads(PART4B_PATH.read_text(encoding="utf-8"))
    train, labels, cnn = part4b._load_cnn_and_labels()
    objects_by_split = {
        split: load_split(DATA_DIR / f"{split}.npz")
        for split in ("v2_val", "v2_valb")
    }
    curve = _existing_rates(part4b_result)
    extra_noise_time = 0.0
    if include_extra_noise:
        extra_rows, timing = _new_noise_conditions(train, labels, cnn, part4b_result)
        curve.extend(extra_rows)
        extra_noise_time = timing["elapsed_seconds"]
    pi_eval = part4b_result["pi_evaluation"]
    calibration = part4b_result["uncertainty_calibration"]
    all_payload = {
        "task": "Part 4c: identification/probe information and follow-up constraints",
        "protocol": "ideal_v2/reports/part_4c_protocol.md",
        "smoke": True, "v2_test_opened": False,
        "prereg_changed": False, "amendment_2_changed": False,
        "seeds": {"base": SEED, "bootstrap": BOOTSTRAP_SEED,
                  "bootstrap_repeats": BOOTSTRAP_REPEATS},
        "stabilization_curve": curve,
        "noise_90_crossing": _noise_crossings(curve),
        "p3_oscillatory_requirements": _p3_oscillatory_requirements(curve),
        "pi_evaluation": pi_eval,
        "uncertainty_calibration": calibration,
        "probe_smoke": None,
        "identification_rows": [], "crlb_rows": [],
        "noise_curve_elapsed_seconds": extra_noise_time,
        "total_elapsed_seconds": time.perf_counter() - started,
        "inputs_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (DATA_DIR / "v2_train.npz", DATA_DIR / "v2_val.npz",
                         DATA_DIR / "v2_valb.npz", RESULTS_DIR / "part_4a_cma_labels.npz")},
        "completion_status": [
            {"item": "0: rates, PI reserve, NLS uncertainty calibration", "status": (
                "выполнено (исходные таблицы Части 4б; дополнительные уровни рассчитаны)"
                if include_extra_noise else
                "частично: исходные таблицы Части 4б; дополнительные уровни не рассчитывались")},
            {"item": "1: CNN/NLS error median, p90, tolerance fraction", "status": "выполняется отдельной командой после базы"},
            {"item": "2: CRLB for current probe", "status": "выполняется отдельной командой после идентификации"},
            {"item": "3: full 30-signal ranking/validation confirmation", "status": "ожидает smoke-бюджета"},
            {"item": "4: early type classification and staged probe", "status": "не выполнено"},
            {"item": "5: closed-loop NLS updates with bumpless switching", "status": "не выполнено"},
        ],
    }
    _write_json(SMOKE_PATH, all_payload)
    _write_calibration_svg(part4b_result)
    REPORT_PATH.write_text(_build_report(all_payload), encoding="utf-8")
    print(json.dumps({"result": str(SMOKE_PATH), "report": str(REPORT_PATH),
                      "noise_curve_conditions": (6 if include_extra_noise else 0),
                      "elapsed_seconds": all_payload["total_elapsed_seconds"],
                      "v2_test_opened": False}, ensure_ascii=False, indent=2))
    return all_payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--base", action="store_true")
    mode.add_argument("--identification", action="store_true")
    mode.add_argument("--crlb", action="store_true")
    mode.add_argument("--probe-smoke", action="store_true")
    mode.add_argument("--probe-full", action="store_true")
    mode.add_argument("--probe-confirm", action="store_true")
    mode.add_argument("--classification", action="store_true")
    mode.add_argument("--online-smoke", action="store_true")
    mode.add_argument("--online-full", action="store_true")
    mode.add_argument("--early-start-smoke", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--full", action="store_true")
    mode.add_argument("--render-report", action="store_true")
    parser.add_argument("--no-extra-noise", action="store_true")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--count", type=int, default=5)
    args = parser.parse_args(argv)
    if args.render_report:
        result_path = RESULT_PATH if RESULT_PATH.exists() else SMOKE_PATH
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        report_path = REPORT_PATH
        report_path.write_text(_build_report(payload), encoding="utf-8")
        print(f"Отчёт сохранён: {report_path}")
        return
    if args.full:
        smoke = json.loads(SMOKE_PATH.read_text(encoding="utf-8"))
        probe = smoke.get("probe_smoke")
        if probe is None:
            raise SystemExit("Сначала выполните --probe-smoke после пунктов 1 и 2")
        estimate = probe["estimated_full_seconds"]
        if estimate > 7200.0:
            raise SystemExit(
                f"Полный перебор запрещён протоколом: прогноз {estimate:.0f} с > 7200 с; "
                "используйте smoke-отчёт для передачи оценки времени человеку.")
        raise SystemExit("Для полного прогона требуется отдельное решение о CPU-бюджете.")
    if args.base or args.smoke:
        payload = _execute_base(include_extra_noise=not args.no_extra_noise)
    else:
        if not SMOKE_PATH.exists():
            raise SystemExit("Сначала выполните --base")
        payload = json.loads(SMOKE_PATH.read_text(encoding="utf-8"))
    payload["p3_oscillatory_requirements"] = _p3_oscillatory_requirements(
        payload["stabilization_curve"])
    if args.identification:
        train, _, cnn = part4b._load_cnn_and_labels()
        rows, timing = _run_identification(train, cnn)
        payload["identification_rows"] = rows
        payload["identification_timing"] = timing
        payload["completion_status"][1]["status"] = "выполнено"
    elif args.crlb:
        objects = {split: load_split(DATA_DIR / f"{split}.npz")
                   for split in ("v2_val", "v2_valb")}
        rows, timing = _run_crlb(objects, payload)
        payload["crlb_rows"] = rows
        payload["crlb_timing"] = timing
        payload["completion_status"][2]["status"] = "выполнено"
    elif args.probe_smoke:
        train, labels, cnn = part4b._load_cnn_and_labels()
        objects = {split: load_split(DATA_DIR / f"{split}.npz")
                   for split in ("v2_val", "v2_valb")}
        probe = _candidate_smoke(objects, train, cnn)
        payload["probe_smoke"] = probe
        payload["completion_status"][3]["status"] = (
            "smoke выполнен; полный перебор "
            + ("разрешён оценкой времени" if probe["full_probe_sweep_allowed"]
               else "отклонён: прогноз превышает 2 часа CPU"))
    elif args.probe_full:
        _, _, cnn = part4b._load_cnn_and_labels()
        # All candidates are ranked on v2_val; v2_valb is reserved for top-3.
        probe = _run_probe_full(
            args.start_index, args.count, cnn, split_names=("v2_val",))
        payload["probe_full"] = probe
        if (probe.get("selection")
                and not probe["selection"]["pending_v2_valb_indices"]):
            payload["completion_status"][3]["status"] = (
                "полный sweep 30 сигналов завершён; top-3 выбраны по v2_val "
                "и подтверждены на v2_valb")
        elif probe.get("selection"):
            payload["completion_status"][3]["status"] = (
                f"выбрано top-3 по v2_val; ждём v2_valb для "
                f"{len(probe['selection']['pending_v2_valb_indices'])} сигналов")
        else:
            payload["completion_status"][3]["status"] = (
                f"полный sweep продолжается: {len(probe['completed_indices'])}/30 кандидатов")
    elif args.probe_confirm:
        _, _, cnn = part4b._load_cnn_and_labels()
        progress = json.loads(PROBE_PROGRESS_PATH.read_text(encoding="utf-8"))
        current_selection = _select_probe_top3(progress["completed"])
        pending = current_selection["pending_v2_valb_indices"]
        probe = _run_probe_full(
            0, 1, cnn, split_names=("v2_valb",), candidate_indices=pending)
        payload["probe_full"] = probe
        if probe.get("selection") and not probe["selection"]["pending_v2_valb_indices"]:
            payload["completion_status"][3]["status"] = (
                "полный sweep завершён; top-3 выбраны по v2_val и подтверждены на v2_valb")
        else:
            payload["completion_status"][3]["status"] = (
                f"top-3 на v2_valb: осталось {len(probe.get('selection', {}).get('pending_v2_valb_indices', []))} подтверждений")
    elif args.classification:
        classification = _run_early_classification()
        payload["classification"] = classification
        payload["completion_status"][4]["status"] = (
            "точность измерена; типоспецифический сигнал не запускался из-за отсутствия надёжного подтверждённого такта"
            if classification["type_specific_probe_reason"].startswith("не запускалась")
            else "точность измерена; стадийная схема требует отдельного безопасного прогона")
    elif args.online_smoke:
        smoke = _run_online_smoke()
        payload["online_smoke"] = smoke
        payload["completion_status"][5]["status"] = (
            "smoke выполнен; полный режим "
            + ("укладывается в 2 часа CPU" if smoke["under_two_hours"]
               else "прогноз превышает 2 часа CPU"))
    elif args.online_full:
        smoke = payload.get("online_smoke")
        if not smoke or not smoke["under_two_hours"]:
            raise SystemExit("Полный режим заблокирован: сначала нужен допустимый online-smoke")
        result = _run_online_full(args.start_index, args.count)
        payload["online_full"] = result
        payload["completion_status"][5]["status"] = (
            "полный расчёт завершён" if result["all_complete"] else
            f"выполнено условий: {result['completed_conditions']}/{result['total_conditions']}")
    elif args.early_start_smoke:
        early = _run_early_start_smoke()
        payload["early_start_smoke"] = early
        payload["completion_status"][5]["status"] += "; ранний старт t=100/200 проверен на smoke"
    _write_json(SMOKE_PATH, payload)
    _write_json(RESULT_PATH, payload)
    REPORT_PATH.write_text(_build_report(payload), encoding="utf-8")
    print(json.dumps({"result": str(RESULT_PATH), "report": str(REPORT_PATH),
                      "completed": [item["status"] for item in payload["completion_status"]],
                      "v2_test_opened": False}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()