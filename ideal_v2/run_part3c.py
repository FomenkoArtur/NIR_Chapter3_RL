"""Дополнительная оценка допуска по ошибке модели, CNN и PID-коэффициентов."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from step2_family import KINDS, _metrics, tune_individual

from . import evalkit
from .baselines import load_individual_reference, load_split
from .evalkit import (BOOTSTRAP_REPEATS, BOOTSTRAP_SEED, PIDRegulator,
                      _bootstrap_median_ratio, _cluster_mean_ci,
                      evaluate_profile, summarize_outcomes)
from .run_part2_diagnostics import (CapturingCNNRegulator, _load_policy,
                                    _make_regulators, _true_teacher_gains)
from .run_part3b import (PROFILE_SEED, SCENARIOS, _load_train_labels,
                         knn_predict)


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
REPORTS_DIR = ROOT / "reports"
SIGMAS = (0.02, 0.05, 0.10, 0.20)
GAIN_SIGMAS = (0.05, 0.10, 0.20, 0.30)
CNN_TICKS = (300, 1000, 2990)
CNN_NOISES = (0.0, 0.01)
PARAMS_BY_KIND = {
    "unstable": ("K", "T", "theta"),
    "oscillatory": ("K", "omega_n", "zeta", "theta"),
    "sign": ("K", "T", "theta"),
}
PARAM_ARRAYS = {"K": "K", "T": "T", "omega_n": "omega_n",
                "zeta": "zeta", "theta": "delay"}
SPLITS = ("v2_val", "v2_valb")
RESULT_PATH = RESULTS_DIR / "part_3c.json"
SMOKE_PATH = RESULTS_DIR / "part_3c_smoke_common_draws.json"
REPORT_PATH = REPORTS_DIR / "part_3c.md"
SMOKE_REPORT_PATH = REPORTS_DIR / "part_3c_smoke.md"
PROGRESS_PATH = RESULTS_DIR / "part_3c_progress.json"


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


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2),
                    encoding="utf-8")


def _subset(objects: dict, rows: np.ndarray) -> dict:
    return {name: values[rows].copy() for name, values in objects.items()}


def _stratified_indices(objects: dict, per_kind: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rows = []
    for kind in KINDS:
        available = np.flatnonzero(objects["kind"] == kind)
        if len(available) < per_kind:
            raise ValueError(f"not enough `{kind}` examples for smoke")
        rows.extend(rng.choice(available, per_kind, replace=False).tolist())
    return np.asarray(rows, dtype=np.int64)


def _perturb_estimate(objects: dict, mode: str, sigma: float,
                      seed: int) -> dict:
    estimate = {name: values.copy() for name, values in objects.items()}
    kind = str(objects["kind"][0])
    params = PARAMS_BY_KIND[kind] if mode == "all" else (mode,)
    rng = np.random.default_rng(seed)
    for parameter in params:
        name = PARAM_ARRAYS[parameter]
        factors = np.exp(rng.normal(0.0, sigma, size=len(objects["kind"])))
        if parameter == "theta":
            estimate[name] = np.maximum(
                0, np.rint(estimate[name] * factors)).astype(estimate[name].dtype)
        else:
            estimate[name] *= factors
    return estimate


def _interpolated_sigma_limit(sigmas: np.ndarray, rates: np.ndarray,
                              target: float) -> tuple[float, str]:
    if rates[0] < target:
        return float(sigmas[0]), "below_tested_range"
    for index in range(1, len(sigmas)):
        if rates[index] < target <= rates[index - 1]:
            high_rate, low_rate = rates[index - 1], rates[index]
            if high_rate == low_rate:
                return float(sigmas[index]), "crossing"
            fraction = (high_rate - target) / (high_rate - low_rate)
            return float(sigmas[index - 1]
                         + fraction * (sigmas[index] - sigmas[index - 1])), "crossing"
    return float(sigmas[-1]), "above_tested_range"


def _sigma_limit_ci(flags_by_sigma: np.ndarray, target: float, *, seed: int
                    ) -> dict:
    flags_by_sigma = np.asarray(flags_by_sigma, dtype=bool)
    sigmas = np.asarray(SIGMAS, dtype=float)
    point, censoring = _interpolated_sigma_limit(
        sigmas, flags_by_sigma.mean(axis=0), target)
    rng = np.random.default_rng(seed)
    samples = np.empty(BOOTSTRAP_REPEATS, dtype=float)
    batch_size = 128
    for start in range(0, BOOTSTRAP_REPEATS, batch_size):
        size = min(batch_size, BOOTSTRAP_REPEATS - start)
        selected = rng.integers(0, len(flags_by_sigma),
                                size=(size, len(flags_by_sigma)))
        rates = flags_by_sigma[selected].mean(axis=1)
        for offset, curve in enumerate(rates):
            samples[start + offset], _ = _interpolated_sigma_limit(
                sigmas, curve, target)
    return {
        "estimate": point,
        "ci95": [float(value) for value in np.quantile(samples, [0.025, 0.975])],
        "censoring": censoring,
        "target_fraction": float(target),
    }


def _parameter_error_analysis(objects: dict, split: str) -> dict:
    split_index = SPLITS.index(split)
    by_kind = {}
    for kind_index, kind in enumerate(KINDS):
        kind_rows = np.flatnonzero(objects["kind"] == kind)
        local = _subset(objects, kind_rows)
        modes = ("all",) + PARAMS_BY_KIND[kind]
        mode_results = {}
        for mode_index, mode in enumerate(modes):
            flags_by_sigma = []
            cells = []
            for sigma_index, sigma in enumerate(SIGMAS):
                estimate = _perturb_estimate(
                    local, mode, sigma,
                    seed=41_203_400 + split_index * 100_000
                    + kind_index * 10_000 + mode_index * 100)
                indices = np.arange(len(estimate["kind"]), dtype=np.int64)
                gains, _, _ = tune_individual(estimate, indices)
                outcome = evaluate_profile(
                    PIDRegulator(gains), estimate, "setpoint_step",
                    seed=PROFILE_SEED + split_index,
                    plant_objects=local)
                flags = outcome["settled"].copy()
                flags_by_sigma.append(flags)
                ci = _cluster_mean_ci(
                    flags[:, None], seed=BOOTSTRAP_SEED + 40_000
                    + split_index * 1_000 + kind_index * 100
                    + mode_index * 10 + sigma_index)
                cells.append({
                    "sigma": float(sigma),
                    "stabilized_fraction": float(flags.mean()),
                    "ci95": ci,
                    "objects": int(len(flags)),
                })
            matrix = np.column_stack(flags_by_sigma)
            target = 0.97 if split == "v2_val" else 0.95
            mode_results[mode] = {
                "cells": cells,
                "raw_stabilized_by_sigma": matrix.tolist(),
                "sigma_limit": _sigma_limit_ci(
                    matrix, target,
                    seed=BOOTSTRAP_SEED + 50_000 + split_index * 1_000
                    + kind_index * 100 + mode_index),
            }
        by_kind[kind] = mode_results
    return by_kind


def _gain_error_analysis(objects: dict, reference_gains: np.ndarray,
                         split: str) -> dict:
    split_index = SPLITS.index(split)
    copies = 5
    repeated = {name: np.repeat(values, copies, axis=0)
                for name, values in objects.items()}
    by_sigma = {}
    for sigma_index, sigma in enumerate(GAIN_SIGMAS):
        rng = np.random.default_rng(
            41_203_400 + split_index * 100_000 + 80_000 + sigma_index)
        factors = np.exp(rng.normal(
            0.0, sigma,
            size=(len(objects["kind"]), copies, reference_gains.shape[1])))
        gains = (np.repeat(reference_gains, copies, axis=0)
                 * factors.reshape(-1, reference_gains.shape[1]))
        profile_flags = []
        for profile_index, profile in enumerate(SCENARIOS):
            outcome = evaluate_profile(
                PIDRegulator(gains), repeated, profile,
                seed=PROFILE_SEED + split_index * 100 + sigma_index * 10
                + profile_index)
            profile_flags.append(outcome["settled"].reshape(-1, copies))
        matrix = np.concatenate(profile_flags, axis=1)
        by_kind = {}
        for kind_index, kind in enumerate(KINDS):
            rows = np.flatnonzero(objects["kind"] == kind)
            local = matrix[rows]
            by_kind[kind] = {
                "objects": int(len(rows)),
                "stabilized_fraction": float(local.mean()),
                "ci95": _cluster_mean_ci(
                    local, seed=BOOTSTRAP_SEED + 60_000
                    + split_index * 1_000 + sigma_index * 10 + kind_index),
            }
        by_sigma[f"{sigma:g}"] = {"sigma_g": float(sigma), "by_kind": by_kind}
    return by_sigma


def _cnn_parameter_errors(objects: dict, split: str, model_components: tuple,
                          noise_std: float) -> list[dict]:
    _, model, policy, scales, target_mean, target_scale = model_components
    split_index = SPLITS.index(split)
    regulator = CapturingCNNRegulator(
        model, scales, target_mean, target_scale, policy,
        gain_scale=1.0, object_count=len(objects["kind"]),
        capture_ticks=CNN_TICKS)
    evaluate_profile(
        regulator, objects, "setpoint_step", noise_std=noise_std,
        seed=41_203_500 + split_index * 100 + int(noise_std * 1000))
    result = []
    for tick in CNN_TICKS:
        estimate = regulator.captured.get(tick)
        if estimate is None:
            raise RuntimeError(f"CNN did not capture required tick {tick}")
        predicted_k = np.exp(np.clip(estimate[:, 4], -8.0, 8.0))
        errors = {
            "K": np.abs(predicted_k - np.abs(objects["K"]))
            / np.maximum(np.abs(objects["K"]), 1.0e-12),
            "T": np.abs(np.exp(np.clip(estimate[:, 5], -8.0, 8.0))
                         - np.where(np.isfinite(objects["T"]), objects["T"], 1.0))
            / np.maximum(np.where(np.isfinite(objects["T"]), objects["T"], 1.0),
                         1.0e-12),
            "omega_n": np.abs(np.exp(np.clip(estimate[:, 6], -8.0, 8.0))
                               - np.where(np.isfinite(objects["omega_n"]),
                                          objects["omega_n"], 1.0))
            / np.maximum(np.where(np.isfinite(objects["omega_n"]),
                                  objects["omega_n"], 1.0), 1.0e-12),
            "zeta": np.abs(estimate[:, 7] - np.where(
                np.isfinite(objects["zeta"]), objects["zeta"], 1.0))
            / np.maximum(np.where(np.isfinite(objects["zeta"]),
                                  objects["zeta"], 1.0), 1.0e-12),
            "theta": np.abs(estimate[:, 8] - objects["delay"] * evalkit.DT)
            / np.maximum(objects["delay"] * evalkit.DT, evalkit.DT),
        }
        for kind_index, kind in enumerate(KINDS):
            rows = np.flatnonzero(objects["kind"] == kind)
            for param_index, parameter in enumerate(PARAMS_BY_KIND[kind]):
                values = errors[parameter][rows]
                result.append({
                    "tick": tick,
                    "parameter": parameter,
                    "kind": kind,
                    "mean_absolute_relative_error": float(values.mean()),
                    "values": values.tolist(),
                    "ci95": _cluster_mean_ci(
                        values[:, None], seed=BOOTSTRAP_SEED + 70_000
                        + split_index * 10_000 + int(noise_std * 10_000)
                        + tick + kind_index * 10 + param_index),
                    "objects": int(len(rows)),
                })
    return result


def _train_cma_grid_comparison(*, smoke: bool) -> dict:
    train_objects, cma_gains, _ = _load_train_labels(
        RESULTS_DIR / "part_3b_train_knn_labels.npz")
    if smoke:
        selected = []
        for kind in KINDS:
            rows = np.flatnonzero(train_objects["kind"] == kind)[:10]
            selected.extend(rows.tolist())
        selected = np.asarray(selected, dtype=np.int64)
        train_objects = _subset(train_objects, selected)
        cma_gains = cma_gains[selected]
    indices = np.arange(len(train_objects["kind"]), dtype=np.int64)
    grid_gains, _, _ = tune_individual(train_objects, indices)
    cma_settled, cma_iae, _ = _metrics(train_objects, cma_gains)
    grid_settled, grid_iae, _ = _metrics(train_objects, grid_gains)
    common = cma_settled & grid_settled
    result = {"objects": int(len(indices)), "by_kind": {}}
    for kind_index, kind in enumerate(KINDS):
        rows = np.flatnonzero(train_objects["kind"] == kind)
        local_common = common[rows]
        ratio = _bootstrap_median_ratio(
            cma_iae[rows], grid_iae[rows], local_common,
            seed=BOOTSTRAP_SEED + 80_000 + kind_index)
        result["by_kind"][kind] = {
            "objects": int(len(rows)),
            "cma_stabilized_fraction": float(cma_settled[rows].mean()),
            "cma_stabilized_ci95": _cluster_mean_ci(
                cma_settled[rows, None], seed=BOOTSTRAP_SEED + 81_000 + kind_index),
            "grid_stabilized_fraction": float(grid_settled[rows].mean()),
            "grid_stabilized_ci95": _cluster_mean_ci(
                grid_settled[rows, None], seed=BOOTSTRAP_SEED + 82_000 + kind_index),
            "iae_ratio_cma_over_grid_common_stable": ratio,
        }
    result["overall"] = {
        "cma_stabilized_fraction": float(cma_settled.mean()),
        "cma_stabilized_ci95": _cluster_mean_ci(
            cma_settled[:, None], seed=BOOTSTRAP_SEED + 83_000),
        "grid_stabilized_fraction": float(grid_settled.mean()),
        "grid_stabilized_ci95": _cluster_mean_ci(
            grid_settled[:, None], seed=BOOTSTRAP_SEED + 84_000),
        "iae_ratio_cma_over_grid_common_stable": _bootstrap_median_ratio(
            cma_iae, grid_iae, common, seed=BOOTSTRAP_SEED + 85_000),
        "common_stabilized_objects": int(common.sum()),
    }
    return result


def _teacher_and_knn(objects_by_split: dict, sample_rows: dict) -> dict:
    train_objects, train_gains, _ = _load_train_labels(
        RESULTS_DIR / "part_3b_train_knn_labels.npz")
    policy = _load_policy(ROOT.parent / "ideal" / "data")
    result = {"legacy_teacher": {}, "individual_pid": {}, "knn": {},
              "iae_ratio_cells": []}
    for split_index, split in enumerate(SPLITS):
        objects = objects_by_split[split]
        reference_gains, _ = load_individual_reference(
            DATA_DIR / f"{split}_pid_reference.npz")
        reference_gains = reference_gains[sample_rows[split]]
        reference_outcomes = {}
        for profile_index, profile in enumerate(SCENARIOS):
            reference_outcomes[profile] = evaluate_profile(
                PIDRegulator(reference_gains), objects, profile,
                seed=PROFILE_SEED + profile_index)
        reference_summary = summarize_outcomes(
            objects, reference_outcomes,
            seed=BOOTSTRAP_SEED + 89_000 + split_index)
        result["individual_pid"][split] = \
            reference_summary["stabilization"]["by_kind"]
        teacher_gains = _true_teacher_gains(objects, policy)
        teacher_outcomes = {}
        for profile_index, profile in enumerate(SCENARIOS):
            teacher_outcomes[profile] = evaluate_profile(
                PIDRegulator(teacher_gains), objects, profile,
                seed=PROFILE_SEED + profile_index)
        teacher_summary = summarize_outcomes(
            objects, teacher_outcomes,
            seed=BOOTSTRAP_SEED + 90_000 + split_index * 100)
        result["legacy_teacher"][split] = teacher_summary["stabilization"]["by_kind"]
        controller_outcomes = {"legacy_teacher": teacher_outcomes}
        for controller in ("knn_k1", "knn_k5"):
            k = int(controller[-1])
            gains = knn_predict(train_objects, train_gains, objects, k=k)
            outcomes = {}
            for profile_index, profile in enumerate(SCENARIOS):
                outcomes[profile] = evaluate_profile(
                    PIDRegulator(gains), objects, profile,
                    seed=PROFILE_SEED + profile_index)
            summary = summarize_outcomes(
                objects, outcomes,
                seed=BOOTSTRAP_SEED + 90_000 + split_index * 100 + k)
            result["knn"].setdefault(controller, {})[split] = \
                summary["stabilization"]["by_kind"]
            controller_outcomes[controller] = outcomes
        for controller, outcomes in controller_outcomes.items():
            for profile_index, profile in enumerate(SCENARIOS):
                candidate = outcomes[profile]
                reference = reference_outcomes[profile]
                for kind_index, kind in enumerate(KINDS):
                    rows = np.flatnonzero(objects["kind"] == kind)
                    common = (candidate["settled"][rows]
                              & reference["settled"][rows])
                    ratio = _bootstrap_median_ratio(
                        candidate["iae"][rows], reference["iae"][rows], common,
                        seed=BOOTSTRAP_SEED + 91_000 + split_index * 1_000
                        + (0 if controller == "legacy_teacher" else
                           int(controller[-1]) * 100)
                        + profile_index * 10 + kind_index)
                    result["iae_ratio_cells"].append({
                        "split": split,
                        "controller": controller,
                        "profile": profile,
                        "kind": kind,
                        "estimate": ratio["estimate"],
                        "ci95": ratio["ci95"],
                        "common_stabilized": ratio["n_common_stabilized"],
                    })
    return result


def _budget_vs_cnn(result: dict) -> list[dict]:
    rows = []
    for split_index, split in enumerate(SPLITS):
        target = 0.97 if split == "v2_val" else 0.95
        for kind_index, kind in enumerate(KINDS):
            for mode_index, (mode, budget) in enumerate(
                    result["parameter_error_budget"][split][kind].items()):
                flags = np.asarray(budget["raw_stabilized_by_sigma"], dtype=bool)
                parameters = PARAMS_BY_KIND[kind] if mode == "all" else (mode,)
                for noise in CNN_NOISES:
                    noise_rows = result["cnn_estimation_error"][split][f"{noise:g}"]
                    for tick in CNN_TICKS:
                        current = [
                            item for item in noise_rows
                            if item["kind"] == kind and item["tick"] == tick
                        ]
                        error_by_parameter = {
                            item["parameter"]: np.asarray(item["values"], dtype=float)
                            for item in current
                        }
                        if mode == "all":
                            actual_by_object = np.column_stack([
                                error_by_parameter[parameter]
                                for parameter in parameters]).mean(axis=1)
                        else:
                            actual_by_object = error_by_parameter[mode]
                        sigma_limit = budget["sigma_limit"]
                        allowed = np.expm1(sigma_limit["estimate"])
                        allowed_ci = np.expm1(np.asarray(sigma_limit["ci95"]))
                        actual = float(actual_by_object.mean())
                        rng = np.random.default_rng(
                            BOOTSTRAP_SEED + 100_000 + split_index * 10_000
                            + kind_index * 1_000 + mode_index * 100
                            + int(noise * 10_000) + tick)
                        margins = np.empty(BOOTSTRAP_REPEATS, dtype=float)
                        actual_samples = np.empty(BOOTSTRAP_REPEATS, dtype=float)
                        allowance_samples = np.empty(BOOTSTRAP_REPEATS, dtype=float)
                        count = len(actual_by_object)
                        batch_size = 128
                        for start in range(0, BOOTSTRAP_REPEATS, batch_size):
                            size = min(batch_size, BOOTSTRAP_REPEATS - start)
                            selected = rng.integers(0, count, size=(size, count))
                            sampled_flags = flags[selected].mean(axis=1)
                            sampled_errors = actual_by_object[selected].mean(axis=1)
                            for offset in range(size):
                                sigma, _ = _interpolated_sigma_limit(
                                    np.asarray(SIGMAS), sampled_flags[offset], target)
                                allowance_samples[start + offset] = np.expm1(sigma)
                            actual_samples[start:start + size] = sampled_errors
                            margins[start:start + size] = (
                                allowance_samples[start:start + size] - sampled_errors)
                        rows.append({
                            "split": split,
                            "kind": kind,
                            "mode": mode,
                            "noise_std": float(noise),
                            "tick": int(tick),
                            "sigma_limit": sigma_limit,
                            "allowed_relative_error": float(allowed),
                            "allowed_relative_error_ci95": [
                                float(value) for value in allowed_ci],
                            "actual_mean_relative_error": actual,
                            "actual_mean_relative_error_ci95": [
                                float(value) for value in np.quantile(
                                    actual_samples, [0.025, 0.975])],
                            "margin": float(allowed - actual),
                            "margin_ci95": [float(value) for value in np.quantile(
                                margins, [0.025, 0.975])],
                        })
    return rows


def run(*, smoke: bool = False) -> dict:
    torch.set_num_threads(2)
    output = SMOKE_PATH if smoke else RESULT_PATH
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    if not smoke and not SMOKE_PATH.exists():
        raise RuntimeError("run Part 3c smoke before full validation")
    if not smoke:
        timing = json.loads(SMOKE_PATH.read_text(encoding="utf-8"))
        if timing.get("estimated_full_seconds", float("inf")) >= 7200:
            raise RuntimeError("smoke projects >=2h on CPU; full run refused")
    started = time.perf_counter()
    source_splits = {name: load_split(DATA_DIR / f"{name}.npz")
                     for name in SPLITS}
    sample_rows = {}
    objects_by_split = {}
    for index, (name, objects) in enumerate(source_splits.items()):
        if smoke:
            sample_rows[name] = _stratified_indices(
                objects, 10, 41_203_300 + index)
            objects_by_split[name] = _subset(objects, sample_rows[name])
        else:
            sample_rows[name] = np.arange(len(objects["kind"]), dtype=np.int64)
            objects_by_split[name] = objects
    result = {
        "task": "Part 3c teacher quality, uncertainty budget and coefficient tolerance",
        "protocol": "ideal_v2/reports/part_3c_protocol.md",
        "smoke": bool(smoke),
        "v2_test_opened": False,
        "prereg_changed": False,
        "amendment_2_applied": False,
        "bootstrap": {"repeats": BOOTSTRAP_REPEATS, "seed": BOOTSTRAP_SEED,
                      "cluster": "physical validation/train object"},
    }
    result["teacher_and_knn"] = _teacher_and_knn(
        objects_by_split, sample_rows)

    result["parameter_error_budget"] = {}
    for split in SPLITS:
        result["parameter_error_budget"][split] = _parameter_error_analysis(
            objects_by_split[split], split)

    result["cnn_estimation_error"] = {}
    ideal_data = ROOT.parent / "ideal" / "data"
    _, model, policy, scales, target_mean, target_scale, _ = \
        _make_regulators(ideal_data)
    cnn_components = (None, model, policy, scales, target_mean, target_scale)
    for split in SPLITS:
        result["cnn_estimation_error"][split] = {}
        for noise in CNN_NOISES:
            result["cnn_estimation_error"][split][f"{noise:g}"] = \
                _cnn_parameter_errors(
                    objects_by_split[split], split, cnn_components, noise)

    result["pid_coefficient_error"] = {}
    for split in SPLITS:
        reference_gains, _ = load_individual_reference(
            DATA_DIR / f"{split}_pid_reference.npz")
        if smoke:
            reference_gains = reference_gains[sample_rows[split]]
        result["pid_coefficient_error"][split] = _gain_error_analysis(
            objects_by_split[split], reference_gains, split)

    result["cma_es_vs_grid_train"] = _train_cma_grid_comparison(smoke=smoke)
    result["budget_vs_cnn"] = _budget_vs_cnn(result)
    for split_values in result["parameter_error_budget"].values():
        for kind_values in split_values.values():
            for mode_values in kind_values.values():
                mode_values.pop("raw_stabilized_by_sigma", None)
    for split_values in result["cnn_estimation_error"].values():
        for noise_values in split_values.values():
            for row in noise_values:
                row.pop("values", None)
    result["elapsed_seconds"] = time.perf_counter() - started
    result["v2_test_opened"] = False
    if smoke:
        # A conservative linear projection uses validation and train sample ratios.
        result["estimated_full_seconds"] = result["elapsed_seconds"] * (500.0 / 30.0)
        result["estimated_full_under_two_hours"] = (
            result["estimated_full_seconds"] < 7200)
    _write_json(output, result)
    if smoke:
        SMOKE_REPORT_PATH.write_text(_build_report(result), encoding="utf-8")
    else:
        _write_json(PROGRESS_PATH, {
            "phase": "complete", "elapsed_seconds": result["elapsed_seconds"],
            "v2_test_opened": False,
        })
        report = _build_report(result)
        REPORT_PATH.write_text(report, encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "elapsed_seconds": result["elapsed_seconds"],
        "estimated_full_seconds": result.get("estimated_full_seconds"),
        "v2_test_opened": False,
    }, ensure_ascii=False, indent=2))
    return result


def _rate_text(estimate: float, ci: list[float]) -> str:
    return f"{100 * estimate:.1f}% [{100 * ci[0]:.1f}; {100 * ci[1]:.1f}]"


def _most_sensitive_parameter(candidates: dict) -> tuple[str, str, list[float]]:
    minimum = min(value["estimate"] for value in candidates.values())
    tied = [mode for mode, value in candidates.items()
            if np.isclose(value["estimate"], minimum)]
    selected = [candidates[mode] for mode in tied]
    censoring = selected[0]["censoring"]
    if censoring in ("below_tested_range", "above_tested_range"):
        tied = [mode for mode, value in candidates.items()
                if value["censoring"] == censoring]
        selected = [candidates[mode] for mode in tied]
    ci = [min(value["ci95"][0] for value in selected),
          max(value["ci95"][1] for value in selected)]
    label = ", ".join(tied) if len(tied) > 1 else tied[0]
    return label, censoring, ci


def _build_report(result: dict) -> str:
    lines = [
        "# Отчёт Части 3в: допуск по ошибке параметров и PID",
        "",
        "## Простыми словами",
        "",
        "Проверено, насколько сильно можно ошибиться в параметрах объекта и коэффициентах PID до заметной потери стабилизации. Отдельно рассмотрены одновременная ошибка всех параметров и ошибки каждого параметра по одному. Каноническая CNN измерялась на раннем, среднем и позднем этапе эпизода без шума и при шуме измерения 1%; последняя оценка к концу 60-секундного эпизода доступна на такте 2990. KNN с одним и пятью соседями сопоставлен с существующим учителем при точных параметрах. На train-срезе отдельно измерена разница IAE между метками CMA-ES и обычной сетки. Эти validation-результаты описывают пределы проверенной симуляции, но не открывают тест и не подтверждают критерии на нём.",
        "",
        "## Протокол и ограничения",
        "",
        "Условия до запуска зафиксированы в [`part_3c_protocol.md`](part_3c_protocol.md). Использованы только `v2_train`, `v2_val` и `v2_valb`; `v2_test` не загружался. Все CI — 95%-й кластерный bootstrap по объектам, 10 000 повторов, seed `20261215`.",
        "",
        "## Учитель и KNN при истинных параметрах",
        "",
        "При расчёте учитель получает истинные параметры объекта; teacher, KNN и индивидуальный PID пересчитаны на одинаковых объектах и профилях. Доля стабилизаций агрегирована по трём профилям; медианное IAE-отношение относится к конкретной ячейке «профиль × тип» и рассчитано на общих стабилизированных эпизодах.",
        "",
        "| Split | Регулятор | Тип | Стабилизация по 3 профилям [95% ДИ] |",
        "|---|---|---|---:|",
    ]
    teacher = result["teacher_and_knn"]["legacy_teacher"]
    knn = result["teacher_and_knn"]["knn"]
    for split in SPLITS:
        for controller, values in (("legacy_teacher", teacher[split]),
                                   ("individual_pid", result["teacher_and_knn"]["individual_pid"][split]),
                                   ("knn_k1", knn["knn_k1"][split]),
                                   ("knn_k5", knn["knn_k5"][split])):
            for kind in KINDS:
                row = values[kind]
                fraction = row["stabilized_fraction"]
                ci = row.get("ci95", row.get("stabilized_ci95"))
                lines.append(
                    f"| `{split}` | `{controller}` | `{kind}` | "
                    f"{_rate_text(fraction, ci)} |")
    lines.extend((
        "",
        "### Проверка P1 по типам при точных параметрах",
        "",
        "Эмпирическая возможность оценивается по индивидуальному PID-эталону: это не доказательство для всех параметров и не проверка `v2_test`.",
        "",
        "| Тип | v2_val | v2_valb | Вывод по точечной оценке 95% |",
        "|---|---:|---:|---|",
    ))
    for kind in KINDS:
        val = result["teacher_and_knn"]["individual_pid"]["v2_val"][kind]
        valb = result["teacher_and_knn"]["individual_pid"]["v2_valb"][kind]
        passes = (val["stabilized_fraction"] >= 0.95
                  and valb["stabilized_fraction"] >= 0.95)
        lines.append(
            f"| `{kind}` | {_rate_text(val['stabilized_fraction'], val['stabilized_ci95'])} | "
            f"{_rate_text(valb['stabilized_fraction'], valb['stabilized_ci95'])} | "
            f"{'достигнут в обеих выборках' if passes else 'не выполнен одновременно в обеих выборках'} |")
    lines.extend((
        "",
        "### IAE относительно индивидуально перенастроенного PID",
        "",
        "| Split | Регулятор | Профиль | Тип | Медианное IAE ratio [95% ДИ] | Общих стабилизированных эпизодов |",
        "|---|---|---|---|---:|---:|",
    ))
    for row in result["teacher_and_knn"]["iae_ratio_cells"]:
        ci = row["ci95"]
        value = ("н/д" if row["estimate"] is None or ci is None
                 else f"{row['estimate']:.3f} [{ci[0]:.3f}; {ci[1]:.3f}]")
        lines.append(
            f"| `{row['split']}` | `{row['controller']}` | `{row['profile']}` | "
            f"`{row['kind']}` | {value} | {row['common_stabilized']} |")

    lines.extend((
        "",
        "## Бюджет ошибки параметров",
        "",
        "В каждой строке индивидуальный grid-PID перенастроен на возмущённой оценке параметров, затем проверен на неизменном истинном объекте; используется `setpoint_step`. `σ*` — линейно интерполированная граница между заданными уровнями ошибки. Для `v2_val` применён целевой порог 97%, для `v2_valb` — 95%; обозначения `<` и `≥` означают левое/правое цензурирование сеткой σ.",
        "",
        "| Split | Тип | Ошибка | σ* для целевого уровня [95% ДИ] |",
        "|---|---|---|---:|",
    ))
    for split in SPLITS:
        for kind in KINDS:
            for mode, value in result["parameter_error_budget"][split][kind].items():
                limit = value["sigma_limit"]
                prefix = "<" if limit["censoring"] == "below_tested_range" else (
                    "≥" if limit["censoring"] == "above_tested_range" else "")
                lines.append(
                    f"| `{split}` | `{kind}` | `{mode}` | {prefix}"
                    f"{limit['estimate']:.3f} [{limit['ci95'][0]:.3f}; "
                    f"{limit['ci95'][1]:.3f}] |")
    lines.extend((
        "",
        "### Доли стабилизации на опорных σ",
        "",
        "| Split | Тип | Ошибка | σ | Стабилизировано [95% ДИ] |",
        "|---|---|---|---:|---:|",
    ))
    for split in SPLITS:
        for kind in KINDS:
            for mode, value in result["parameter_error_budget"][split][kind].items():
                for cell in value["cells"]:
                    lines.append(
                        f"| `{split}` | `{kind}` | `{mode}` | {cell['sigma']:.2f} | "
                        f"{_rate_text(cell['stabilized_fraction'], cell['ci95'])} |")

    lines.extend((
        "",
        "## Допустимая ошибка | фактическая ошибка CNN | запас",
        "",
        "Для сопоставления σ в log-параметрах с относительной ошибкой применяется приближение `exp(σ*)−1`; для `all` фактическая ошибка — среднее по параметрам типа. Запас — разность допустимой относительной ошибки и средней ошибки CNN; его 95%-й интервал рассчитан парным bootstrap по тем же объектам. Это диагностическое сопоставление разных процедур оценки, а не строгая граница безопасности.",
        "",
        "| Split | Тип | Ошибка оценки | Шум | Такт | Допуск, относит. ошибка % [95% ДИ] | CNN, средняя относит. ошибка % [95% ДИ] | Запас, п.п. [95% ДИ] |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ))
    tightest_1pct = []
    for row in result["budget_vs_cnn"]:
        sigma_ci = row["allowed_relative_error_ci95"]
        actual_ci = row["actual_mean_relative_error_ci95"]
        margin_ci = row["margin_ci95"]
        lines.append(
            f"| `{row['split']}` | `{row['kind']}` | `{row['mode']}` | "
            f"{row['noise_std']:.2f} | {row['tick']} | "
            f"{100 * row['allowed_relative_error']:.1f} "
            f"[{100 * sigma_ci[0]:.1f}; {100 * sigma_ci[1]:.1f}] | "
            f"{100 * row['actual_mean_relative_error']:.1f} "
            f"[{100 * actual_ci[0]:.1f}; {100 * actual_ci[1]:.1f}] | "
            f"{100 * row['margin']:.1f} "
            f"[{100 * margin_ci[0]:.1f}; {100 * margin_ci[1]:.1f}] |")
        if (row["noise_std"] == 0.01 and row["tick"] == 2990
                and row["mode"] != "all"):
            tightest_1pct.append(row)

    lines.extend((
        "",
        "## Ошибка канонической CNN по времени и шуму",
        "",
        "Показана средняя абсолютная относительная ошибка оценки соответствующего параметра. `t=3000` в таблице соответствует последней доступной оценке на индексе 2990: горизонт содержит 3000 шагов с индексами 0–2999, а CNN обновляется через каждые 10 шагов. Для `ζ` ошибка нормирована на истинное значение, чтобы её можно было ориентировочно сопоставить с относительными ошибками других параметров.",
        "",
        "| Split | Шум σᵧ | Такт оценки | Тип | Параметр | Средняя относительная ошибка [95% ДИ] |",
        "|---|---:|---:|---|---|---:|",
    ))
    for split in SPLITS:
        for noise in CNN_NOISES:
            rows = result["cnn_estimation_error"][split][f"{noise:g}"]
            for row in rows:
                tick_label = "3000 (последняя оценка: 2990)" if row["tick"] == 2990 else str(row["tick"])
                ci = row["ci95"]
                lines.append(
                    f"| `{split}` | {noise:.2f} | {tick_label} | `{row['kind']}` | "
                    f"`{row['parameter']}` | "
                    f"{row['mean_absolute_relative_error']:.3f} "
                    f"[{ci[0]:.3f}; {ci[1]:.3f}] |")

    lines.extend((
        "",
        "## Допуск по ошибке PID-коэффициентов",
        "",
        "Коэффициенты индивидуального CMA-ES PID возмущены независимыми лог-нормальными множителями; доля агрегирована по трём профилям и пяти повторным возмущениям на объект.",
        "",
        "| Split | σ_g | Тип | Стабилизировано [95% ДИ] |",
        "|---|---:|---|---:|",
    ))
    for split in SPLITS:
        for sigma, data in result["pid_coefficient_error"][split].items():
            for kind in KINDS:
                row = data["by_kind"][kind]
                lines.append(
                    f"| `{split}` | {float(sigma):.2f} | `{kind}` | "
                    f"{_rate_text(row['stabilized_fraction'], row['ci95'])} |")
    lines.extend((
        "",
        "Синхронный sweep всех коэффициентов из Part 2: значения приведены ниже для сопоставления; эти общие множители не эквивалентны независимому шуму трёх коэффициентов.",
        "",
        "| Split | Общий gain_scale | Тип | Стабилизировано [95% ДИ] |",
        "|---|---:|---|---:|",
    ))
    part2 = json.loads((RESULTS_DIR / "part_2_diagnostics.json").read_text(
        encoding="utf-8"))
    for split in SPLITS:
        for scale, values in part2["pid_gain_scale"][split].items():
            for kind in KINDS:
                row = values["by_kind"][kind]
                lines.append(
                    f"| `{split}` | {float(scale):.1f} | `{kind}` | "
                    f"{_rate_text(row['stabilized_fraction'], row['stabilized_ci95'])} |")

    train = result["cma_es_vs_grid_train"]
    overall = train["overall"]
    ratio = overall["iae_ratio_cma_over_grid_common_stable"]
    lines.extend((
        "",
        "## CMA-ES метки против меток сетки на train",
        "",
        "Обе настройки применены к одному фиксированному набору train-объектов. Отношение IAE — отношение медиан CMA-ES/grid только среди объектов, где оба PID стабилизируют модель; отдельно приведены доли стабилизации.",
        "",
        "| Объекты | CMA-ES: стабилизация [95% ДИ] | Сетка: стабилизация [95% ДИ] | Медианное IAE ratio CMA-ES/grid [95% ДИ] | Общих стабилизированных |",
        "|---:|---:|---:|---:|---:|",
        f"| {train['objects']} | {_rate_text(overall['cma_stabilized_fraction'], overall['cma_stabilized_ci95'])} | "
        f"{_rate_text(overall['grid_stabilized_fraction'], overall['grid_stabilized_ci95'])} | "
        f"{ratio['estimate']:.3f} [{ratio['ci95'][0]:.3f}; {ratio['ci95'][1]:.3f}] | "
        f"{overall['common_stabilized_objects']} |",
        "",
        "| Тип | CMA-ES: стабилизация [95% ДИ] | Сетка: стабилизация [95% ДИ] | Медианное IAE ratio [95% ДИ] |",
        "|---|---:|---:|---:|",
    ))
    for kind in KINDS:
        row = train["by_kind"][kind]
        ratio = row["iae_ratio_cma_over_grid_common_stable"]
        ratio_text = ("н/д" if ratio["estimate"] is None else
                      f"{ratio['estimate']:.3f} [{ratio['ci95'][0]:.3f}; "
                      f"{ratio['ci95'][1]:.3f}]")
        lines.append(
            f"| `{kind}` | {_rate_text(row['cma_stabilized_fraction'], row['cma_stabilized_ci95'])} | "
            f"{_rate_text(row['grid_stabilized_fraction'], row['grid_stabilized_ci95'])} | "
            f"{ratio_text} |")

    risk_lines = [
        "",
        "## Какой параметр требует наибольшей точности",
        "",
        "Для каждого типа ниже выбран одно-параметрический режим с наименьшей σ*-границей; меньшая граница означает более высокую чувствительность.",
        "",
        "| Split | Тип | Наиболее опасный параметр | σ* [95% ДИ] |",
        "|---|---|---|---:|",
    ]
    for split in SPLITS:
        for kind in KINDS:
            candidates = {
                mode: value["sigma_limit"]
                for mode, value in result["parameter_error_budget"][split][kind].items()
                if mode != "all"
            }
            mode, censoring, ci = _most_sensitive_parameter(candidates)
            limit_value = min(value["estimate"] for value in candidates.values())
            if censoring == "below_tested_range":
                prefix = "<"
                mode = f"неразличимо: {mode}"
            elif censoring == "above_tested_range":
                prefix = "≥"
                mode = f"неразличимо в сетке: {mode}"
            else:
                prefix = ""
            risk_lines.append(
                f"| `{split}` | `{kind}` | {mode} | {prefix}{limit_value:.3f} "
                f"[{ci[0]:.3f}; {ci[1]:.3f}] |")
    risk_lines.extend((
        "",
        "При 1% шуме и последнем доступном обновлении к концу эпизода (индекс 2990) наименьший запас среди одиночных параметров:",
        "",
    ))
    for split in SPLITS:
        local = [row for row in tightest_1pct if row["split"] == split]
        if local:
            worst = min(local, key=lambda row: row["margin"])
            risk_lines.append(
                f"- `{split}`: `{worst['kind']}` / `{worst['mode']}`, запас "
                f"{100 * worst['margin']:.1f} п.п. "
                f"[{100 * worst['margin_ci95'][0]:.1f}; "
                f"{100 * worst['margin_ci95'][1]:.1f}].")
    lines.extend(risk_lines)

    lines.extend((
        "",
        "## Выводы и ограничения",
        "",
        "Решение о достижимости P1 относится только к текущей проверке на validation: тип можно считать эмпирически достигающим 95%, если при точных параметрах есть валидированный результат ≥95% на каждом split; это не доказывает достижимость при шуме или на `v2_test`. Чтобы определить тип/параметр с наименьшим запасом, сравниваются интерполированные границы σ и наблюдаемая ошибка CNN, учитывая, что это разные статистические величины.",
        "",
        "- Проверена только симуляция идеализированных объектов; аппаратная применимость не исследовалась.",
        "- Случайные параметрические ошибки и коэффициентные ошибки не являются доказательством робастности для всех непрерывных условий.",
        "- Исходные P1–P3 сохранены; `PREREG.md` не изменялся, `PREREG_AMENDMENT_2.md` не применялся.",
        "- `v2_test_opened=false`.",
        "",
        "## Воспроизводимость",
        "",
        "- Протокол: `ideal_v2/reports/part_3c_protocol.md`.",
        "- Runner: `ideal_v2/run_part3c.py`; результаты: `ideal_v2/results/part_3c.json`.",
        "- Проверка времени: `python -m ideal_v2.run_part3c --smoke`; полный запуск только если smoke прогнозирует менее двух часов: `python -m ideal_v2.run_part3c`.",
        f"- {'Время smoke' if result['smoke'] else 'Время полного расчёта'}: "
        f"{result['elapsed_seconds']:.1f} с.",
        "- Новые артефакты созданы только в `ideal_v2/`; lock `v2_test` не создавался.",
        "",
    ))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--render-report", action="store_true")
    args = parser.parse_args()
    if args.render_report:
        result = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
        REPORT_PATH.write_text(_build_report(result), encoding="utf-8")
        print(f"report written: {REPORT_PATH}")
    else:
        run(smoke=args.smoke)


if __name__ == "__main__":
    main()