"""Сквозная проверка оценки параметров без онлайн-адаптации (Часть 4б)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.stats import spearmanr

from step2_family import KINDS
from step3_data import STEPS
from step5_adapt import PROBE_U, _infer_encoder, _pid_from_estimate, _window

from . import evalkit
from .baselines import (load_individual_reference, load_split,
                        load_step5c_selected_cnn)
from .evalkit import (BOOTSTRAP_SEED, DT, ControllerContext, PIDRegulator,
                      reference_signals)
from .run_part3b import SCENARIOS
from .run_part2_diagnostics import CapturingCNNRegulator
from .run_part4a import (_bounds_for_kind, _cnn_parameter_dict,
                         _cnn_parameter_start, _knn_predict, _prior_start,
                         _simulate_zoh_window,
                         _write_json, _jsonable)


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
REPORTS_DIR = ROOT / "reports"
PROTOCOL_PATH = REPORTS_DIR / "part_4b_protocol.md"
LABELS_PATH = RESULTS_DIR / "part_4a_cma_labels.npz"
PART4A_PATH = RESULTS_DIR / "part_4a.json"
PART3C_PATH = RESULTS_DIR / "part_3c.json"
SMOKE_PATH = RESULTS_DIR / "part_4b_smoke.json"
RESULT_PATH = RESULTS_DIR / "part_4b.json"
PROGRESS_PATH = RESULTS_DIR / "part_4b_progress.json"
REPORT_PATH = REPORTS_DIR / "part_4b.md"

NOISES = (0.0, 0.005, 0.01, 0.02)
P3_TARGETS = {0.005: 0.95, 0.01: 0.90, 0.02: 0.85}
SEED = 41_206_000
UNCERTAINTY_THRESHOLDS = (0.05, 0.10, 0.20, 0.35, 0.50, 1.00, float("inf"))
PI_KP_GRID = (0.0, 0.02, 0.05, 0.10, 0.20)
PI_KI_GRID = (0.005, 0.01, 0.02, 0.05, 0.10, 0.20)
P2_RATIO_LIMIT = 1.30
P2_CI_UPPER_LIMIT = 1.50
P1_TYPE_LIMIT = 0.95
P1_OVERALL_LIMIT = 0.97
NLS_MAX_NFEV = 35
BOOTSTRAP_REPEATS_FIXED = 10_000
MAX_BATCH_REGULATORS = 5
PARAM_NAMES = ("K", "T", "omega_n", "zeta", "theta")
PARAM_INDEX = {name: index for index, name in enumerate(PARAM_NAMES)}


def _condition_seed(split_index: int, noise_index: int, profile_index: int) -> int:
    return SEED + split_index * 100_000 + noise_index * 1_000 + profile_index * 10


def _object_key(objects: dict, row: int) -> tuple:
    names = ("K", "T", "omega_n", "zeta")
    values = tuple(None if not np.isfinite(objects[name][row]) else
                   round(float(objects[name][row]), 9) for name in names)
    return (str(objects["kind"][row]),) + values + (int(objects["delay"][row]),)


def _physical_groups(objects: dict, rows: np.ndarray | None = None) -> list[np.ndarray]:
    if rows is None:
        rows = np.arange(len(objects["kind"]), dtype=np.int64)
    groups: dict[tuple, list[int]] = {}
    for row in rows:
        groups.setdefault(_object_key(objects, int(row)), []).append(int(row))
    return [np.asarray(group, dtype=np.int64) for group in groups.values()]


def _cluster_matrix(values: np.ndarray, objects: dict,
                    rows: np.ndarray | None = None) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    if rows is None:
        rows = np.arange(len(objects["kind"]), dtype=np.int64)
    groups = _physical_groups(objects, rows)
    if len(values) == len(objects["kind"]):
        value_groups = groups
    elif len(values) == len(rows):
        local_index = {int(row): index for index, row in enumerate(rows)}
        value_groups = [np.asarray([local_index[int(row)] for row in group], dtype=np.int64)
                        for group in groups]
    else:
        raise ValueError("values must align with all objects or with the selected rows")
    return np.asarray([np.nanmean(values[group], axis=0) for group in value_groups], dtype=float)


def _cluster_mean_ci(values: np.ndarray, objects: dict, *, seed: int,
                     rows: np.ndarray | None = None) -> list[float] | None:
    clusters = _cluster_matrix(values, objects, rows)
    if not clusters.size:
        return None
    rng = np.random.default_rng(seed)
    samples = np.empty(BOOTSTRAP_REPEATS_FIXED, dtype=float)
    batch = 256
    for start in range(0, BOOTSTRAP_REPEATS_FIXED, batch):
        size = min(batch, BOOTSTRAP_REPEATS_FIXED - start)
        picks = rng.integers(0, len(clusters), size=(size, len(clusters)))
        samples[start:start + size] = clusters[picks].mean(axis=(1, 2))
    return [float(v) for v in np.quantile(samples, [0.025, 0.975])]


def _cluster_stratified_overall_ci(values: np.ndarray, objects: dict, *, seed: int,
                                   repeats: int = BOOTSTRAP_REPEATS_FIXED) -> list[float]:
    """Resample physical objects within each type and retain family weights."""
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    weights = {"unstable": 0.4, "oscillatory": 0.4, "sign": 0.2}
    cluster_values = {}
    for kind in KINDS:
        rows = np.flatnonzero(objects["kind"] == kind)
        cluster_values[kind] = _cluster_matrix(values, objects, rows)
    rng = np.random.default_rng(seed)
    samples = np.zeros(repeats, dtype=float)
    batch = 256
    for start in range(0, repeats, batch):
        size = min(batch, repeats - start)
        for kind in KINDS:
            clusters = cluster_values[kind]
            picks = rng.integers(0, len(clusters), size=(size, len(clusters)))
            samples[start:start + size] += weights[kind] * clusters[picks].mean(axis=(1, 2))
    return [float(v) for v in np.quantile(samples, [0.025, 0.975])]


def _cluster_median_ratio(numerator: np.ndarray, denominator: np.ndarray,
                          common: np.ndarray, objects: dict, *, seed: int,
                          rows: np.ndarray | None = None) -> dict:
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    common = np.asarray(common, dtype=bool)
    if rows is None:
        rows = np.arange(len(objects["kind"]), dtype=np.int64)
    clusters = []
    for group in _physical_groups(objects, rows):
        eligible = group[common[group]]
        if eligible.size:
            clusters.append((float(np.median(numerator[eligible])),
                             float(np.median(denominator[eligible]))))
    if not clusters:
        return {"estimate": None, "ci95": None, "n_clusters": 0,
                "n_common_stabilized": 0}
    pairs = np.asarray(clusters, dtype=float)
    estimate = float(np.median(pairs[:, 0]) / np.median(pairs[:, 1]))
    rng = np.random.default_rng(seed)
    samples = np.empty(BOOTSTRAP_REPEATS_FIXED, dtype=float)
    batch = 256
    for start in range(0, BOOTSTRAP_REPEATS_FIXED, batch):
        size = min(batch, BOOTSTRAP_REPEATS_FIXED - start)
        picks = rng.integers(0, len(pairs), size=(size, len(pairs)))
        top = np.median(pairs[picks, 0], axis=1)
        bottom = np.median(pairs[picks, 1], axis=1)
        samples[start:start + size] = top / np.maximum(bottom, 1.0e-12)
    return {"estimate": estimate,
            "ci95": [float(v) for v in np.quantile(samples, [0.025, 0.975])],
            "n_clusters": int(len(pairs)),
            "n_common_stabilized": int(common[np.asarray(rows)].sum())}


def _build_history(objects: dict, profile: str, noise_std: float,
                   seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Replays the exact common pre-activation part of evalkit."""
    count = len(objects["kind"])
    noise = _measurement_noise(count, noise_std, seed)
    y_history = np.zeros((count, evalkit.IDENTIFICATION_TICKS), dtype=np.float32)
    u_history = np.zeros_like(y_history)
    for kind in KINDS:
        rows = np.flatnonzero(objects["kind"] == kind)
        if not len(rows):
            continue
        plant = evalkit._make_plant(objects, rows, kind)
        for tick in range(evalkit.IDENTIFICATION_TICKS):
            output = plant.output()
            measured = (output if noise is None else output + noise[rows, tick])
            y_history[rows, tick] = measured
            _, disturbance = reference_signals(profile, tick)
            command = PROBE_U if tick < evalkit.PROBE_TICKS else 0.0
            u_history[rows, tick] = command
            plant.step(command + disturbance)
    return y_history, u_history


def _measurement_noise(count: int, noise_std: float, seed: int) -> np.ndarray | None:
    return (np.random.default_rng(seed).normal(0.0, noise_std, (count, STEPS))
            if noise_std else None)


def _parameter_dict_to_arrays(parameters: dict[str, float]) -> np.ndarray:
    return np.asarray([parameters.get(name, np.nan) for name in PARAM_NAMES], dtype=float)


def _estimate_to_object(objects: dict, parameter_values: np.ndarray) -> dict:
    result = {
        "kind": objects["kind"].copy(),
        "K": parameter_values[:, PARAM_INDEX["K"]].copy(),
        "T": parameter_values[:, PARAM_INDEX["T"]].copy(),
        "omega_n": parameter_values[:, PARAM_INDEX["omega_n"]].copy(),
        "zeta": parameter_values[:, PARAM_INDEX["zeta"]].copy(),
        "delay": parameter_values[:, PARAM_INDEX["theta"]] / DT,
    }
    return result


def _project_query_to_train(train: dict, query: dict) -> tuple[dict, dict]:
    """Clip physical estimates to the type/sign support seen in v2_train."""
    projected = {name: values.copy() for name, values in query.items()}
    counts = {}
    for kind in KINDS:
        query_rows = np.flatnonzero(query["kind"] == kind)
        train_rows = np.flatnonzero(train["kind"] == kind)
        if not query_rows.size:
            continue
        local_counts = {}
        for field in ("K", "T", "omega_n", "zeta", "delay"):
            if field in ("T",) and kind == "oscillatory":
                continue
            if field in ("omega_n", "zeta") and kind != "oscillatory":
                continue
            if field == "K" and kind == "sign":
                for sign in (-1.0, 1.0):
                    rows = query_rows[np.sign(query["K"][query_rows]) == sign]
                    reference = train_rows[np.sign(train["K"][train_rows]) == sign]
                    if not rows.size:
                        continue
                    if not reference.size:
                        reference = train_rows
                    low = float(np.min(np.abs(train["K"][reference])))
                    high = float(np.max(np.abs(train["K"][reference])))
                    raw = np.abs(query["K"][rows])
                    invalid = ~np.isfinite(raw)
                    raw[invalid] = (low + high) / 2.0
                    bounded = np.clip(raw, low, high)
                    projected["K"][rows] = sign * bounded
                    local_counts[f"K_sign_{int(sign):+d}"] = int(
                        np.count_nonzero(invalid | (raw != bounded)))
                continue
            reference = train[field][train_rows].astype(float)
            reference = reference[np.isfinite(reference)]
            if field == "K":
                reference = np.abs(reference)
            low, high = float(reference.min()), float(reference.max())
            raw = projected[field][query_rows].astype(float)
            if field == "K":
                raw = np.abs(raw)
            invalid = ~np.isfinite(raw)
            raw[invalid] = (low + high) / 2.0
            bounded = np.clip(raw, low, high)
            if field == "K":
                signs = np.sign(query["K"][query_rows])
                signs[~np.isfinite(signs) | (signs == 0)] = 1.0
                bounded *= signs
            projected[field][query_rows] = bounded
            local_counts[field] = int(np.count_nonzero(invalid | (raw != bounded)))
        counts[kind] = local_counts
    return projected, counts


def _fit_nls_with_covariance(kind: str, command: np.ndarray, measured_y: np.ndarray,
                             cnn_estimate: np.ndarray) -> dict:
    lower, upper = _bounds_for_kind(kind)
    cnn_start, cnn_sign = _cnn_parameter_start(kind, cnn_estimate)
    cnn_start = np.nan_to_num(cnn_start, nan=0.0, posinf=8.0, neginf=-8.0)
    cnn_start = np.clip(cnn_start, lower + 1.0e-6, upper - 1.0e-6)
    prior = np.clip(_prior_start(kind), lower + 1.0e-6, upper - 1.0e-6)
    signs = (cnn_sign, -cnn_sign) if kind == "sign" else (1.0,)
    scale = max(float(np.std(measured_y)), 0.02)
    best = None
    attempts = 0
    for sign in signs:
        for start in (cnn_start, prior):
            attempts += 1

            def residual(values):
                prediction = _simulate_zoh_window(
                    kind, values, sign, command, np.zeros(2 if kind == "oscillatory" else 1))
                return (prediction - measured_y) / scale

            try:
                fit = least_squares(
                    residual, start, bounds=(lower, upper), max_nfev=NLS_MAX_NFEV,
                    ftol=1.0e-5, xtol=1.0e-5, gtol=1.0e-5, method="trf")
                rss = float(np.dot(fit.fun, fit.fun))
                score = rss / max(len(fit.fun), 1)
                if not np.isfinite(score) or (best is not None and score >= best["score"]):
                    continue
                dof = max(1, len(fit.fun) - len(fit.x))
                information = fit.jac.T @ fit.jac
                singular_values = np.linalg.svd(information, compute_uv=False)
                rank = int(np.linalg.matrix_rank(information))
                condition = (float(singular_values[0] / singular_values[-1])
                             if singular_values.size and singular_values[-1] > 0 else float("inf"))
                covariance = np.linalg.pinv(information, rcond=1e-12) * (rss / dof)
                se = np.sqrt(np.maximum(np.diag(covariance), 0.0))
                values = fit.x
                if kind in ("unstable", "sign"):
                    params = {"K": sign * np.exp(values[0]), "T": np.exp(values[1]),
                              "omega_n": np.nan, "zeta": np.nan,
                              "theta": values[2] * DT}
                    se_params = {"K": se[0], "T": se[1], "omega_n": np.nan,
                                 "zeta": np.nan, "theta": se[2]}
                    names = ("K", "T", "theta")
                    theta_index = 2
                else:
                    params = {"K": sign * np.exp(values[0]), "T": np.nan,
                              "omega_n": np.exp(values[1]), "zeta": np.exp(values[2]),
                              "theta": values[3] * DT}
                    se_params = {"K": se[0], "T": np.nan, "omega_n": se[1],
                                 "zeta": se[2], "theta": se[3]}
                    names = ("K", "omega_n", "zeta", "theta")
                    theta_index = 3
                relative_se = {name: float(se_params[name]) for name in names}
                relative_se["theta"] /= max(abs(values[theta_index]), 1.0)
                ill = rank < len(fit.x) or condition > 1.0e12
                uncertainty = float(max(relative_se.values())) if relative_se else float("inf")
                if ill:
                    uncertainty = float("inf")
                best = {
                    "parameters": params, "standard_errors": se_params,
                    "relative_standard_errors": relative_se,
                    "uncertainty_score": uncertainty, "success": bool(fit.success),
                    "ill_conditioned": bool(ill), "jacobian_condition": condition,
                    "rank": rank, "nfev": int(fit.nfev), "score": score,
                    "sign": float(sign), "attempts": attempts,
                }
            except (ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError):
                continue
    if best is None:
        fallback = _cnn_parameter_dict(kind, cnn_estimate)
        return {"parameters": fallback,
                "standard_errors": {name: float("inf") for name in PARAM_NAMES},
                "relative_standard_errors": {name: float("inf") for name in PARAM_NAMES},
                "uncertainty_score": float("inf"), "success": False,
                "ill_conditioned": True, "jacobian_condition": float("inf"),
                "rank": 0, "nfev": 0, "score": float("inf"),
                "sign": float(np.sign(fallback["K"])), "attempts": attempts}
    best["attempts"] = attempts
    return best


def _estimate_condition(objects: dict, *, model, scales, target_mean, target_scale,
                        policy, profile: str, noise: float, seed: int,
                        smoke: bool = False) -> dict:
    started = time.perf_counter()
    y_history, u_history = _build_history(objects, profile, noise, seed)
    window = _window(y_history, u_history, evalkit.IDENTIFICATION_TICKS)
    count = len(objects["kind"])
    cnn_estimates = np.empty((count, len(target_mean)), dtype=np.float64)
    with torch.no_grad():
        # Match LegacyCNNRegulator: infer each plant family in its own row batch.
        for kind in KINDS:
            rows = np.flatnonzero(objects["kind"] == kind)
            if rows.size:
                cnn_estimates[rows] = _infer_encoder(
                    model, window[rows], scales, target_mean, target_scale)
        canonical_gains = _pid_from_estimate(cnn_estimates, policy)
    cnn_params = np.full((count, len(PARAM_NAMES)), np.nan, dtype=float)
    nls_params = np.full_like(cnn_params, np.nan)
    nls_standard_errors = np.full_like(cnn_params, np.nan)
    uncertainty = np.full(count, np.inf, dtype=float)
    fit_success = np.zeros(count, dtype=bool)
    ill_conditioned = np.ones(count, dtype=bool)
    fit_details = []
    for row, kind_value in enumerate(objects["kind"]):
        kind = str(kind_value)
        cnn_parameter_dict = _cnn_parameter_dict(kind, cnn_estimates[row])
        cnn_params[row] = _parameter_dict_to_arrays(cnn_parameter_dict)
        fitted = _fit_nls_with_covariance(
            kind, u_history[row].astype(float), y_history[row].astype(float),
            cnn_estimates[row])
        nls_params[row] = _parameter_dict_to_arrays(fitted["parameters"])
        nls_standard_errors[row] = _parameter_dict_to_arrays(fitted["standard_errors"])
        uncertainty[row] = fitted["uncertainty_score"]
        fit_success[row] = fitted["success"]
        ill_conditioned[row] = fitted["ill_conditioned"]
        if smoke:
            fit_details.append({"row": row, "kind": kind, "fit": fitted})
    return {
        "cnn_params": cnn_params, "nls_params": nls_params,
        "canonical_gains": canonical_gains,
        "nls_standard_errors": nls_standard_errors,
        "uncertainty": uncertainty, "fit_success": fit_success,
        "ill_conditioned": ill_conditioned,
        "nls_success_fraction": float(fit_success.mean()),
        "ill_conditioned_fraction": float(ill_conditioned.mean()),
        "elapsed_seconds": time.perf_counter() - started,
        "fit_details": fit_details,
    }


def _estimate_cache_path(split: str, noise_index: int, profile: str) -> Path:
    return RESULTS_DIR / f"part_4b_projected1_estimates_{split}_n{noise_index}_{profile}.npz"


def _save_estimates(path: Path, estimates: dict) -> None:
    np.savez_compressed(
        path, cnn_params=estimates["cnn_params"], nls_params=estimates["nls_params"],
        canonical_gains=estimates["canonical_gains"],
        nls_standard_errors=estimates["nls_standard_errors"],
        uncertainty=estimates["uncertainty"], fit_success=estimates["fit_success"],
        ill_conditioned=estimates["ill_conditioned"],
        nls_success_fraction=np.asarray(estimates["nls_success_fraction"]),
        ill_conditioned_fraction=np.asarray(estimates["ill_conditioned_fraction"]),
        elapsed_seconds=np.asarray(estimates["elapsed_seconds"]))


def _load_estimates(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name].copy() for name in archive.files}


def _eval_cache_path(split: str, noise_index: int, profile: str, controller: str) -> Path:
    return RESULTS_DIR / f"part_4b_projected1_eval_{split}_n{noise_index}_{profile}_{controller}.npz"


def _evaluate_cached(objects: dict, controller: str, regulator, *, split: str,
                     noise_index: int, profile: str, seed: int,
                     noise: float, force: bool = False) -> dict:
    path = _eval_cache_path(split, noise_index, profile, controller)
    if path.exists() and not force:
        with np.load(path, allow_pickle=False) as archive:
            return {name: archive[name].copy() for name in archive.files}
    outcome = evalkit.evaluate_profile(
        regulator, objects, profile, noise_std=noise, seed=seed)
    stored = {name: outcome[name] for name in
              ("settled", "iae", "peak_y", "cold_peak", "max_abs_u", "max_delta_u")}
    np.savez_compressed(path, **stored)
    return stored


def _evaluate_many(objects: dict, controllers: dict[str, np.ndarray], *,
                   profile: str, noise: float, seed: int) -> dict[str, dict]:
    names = list(controllers)
    if not names:
        return {}
    if len(names) > MAX_BATCH_REGULATORS:
        result = {}
        for start in range(0, len(names), MAX_BATCH_REGULATORS):
            batch_names = names[start:start + MAX_BATCH_REGULATORS]
            result.update(_evaluate_many(
                objects, {name: controllers[name] for name in batch_names},
                profile=profile, noise=noise, seed=seed))
        return result
    count = len(objects["kind"])
    stacked_objects = {
        name: np.concatenate([values] * len(names), axis=0)
        for name, values in objects.items()
    }
    regulators = [
        PIDRegulator(np.asarray(controllers[name], dtype=float))
        if isinstance(controllers[name], (np.ndarray, list, tuple)) else controllers[name]
        for name in names
    ]
    noise_samples = _measurement_noise(count, noise, seed)
    stacked_noise = (None if noise_samples is None else
                     np.tile(noise_samples, (len(names), 1)))
    outcome = evalkit.evaluate_profile(
        _StackedRegulator(regulators, count), stacked_objects, profile, noise_std=noise,
        seed=seed, noise_samples=stacked_noise)
    fields = ("settled", "iae", "peak_y", "cold_peak", "max_abs_u", "max_delta_u")
    result = {}
    for index, name in enumerate(names):
        block = slice(index * count, (index + 1) * count)
        result[name] = {field: outcome[field][block].copy() for field in fields}
    return result


class _StackedRegulator:
    """Routes each duplicated object block to its own resettable regulator."""

    def __init__(self, regulators: list, block_size: int):
        self.regulators = regulators
        self.block_size = int(block_size)

    def reset(self, context: ControllerContext) -> None:
        block_ids = context.indices // self.block_size
        self.routes = []
        for block_index, regulator in enumerate(self.regulators):
            positions = np.flatnonzero(block_ids == block_index)
            if not positions.size:
                continue
            local_indices = context.indices[positions] - block_index * self.block_size
            local_context = ControllerContext(
                kind=context.kind, indices=local_indices,
                objects={name: values[positions] for name, values in context.objects.items()},
                y_history=context.y_history[positions], u_history=context.u_history[positions],
                previous_error=context.previous_error[positions],
                derivative=context.derivative[positions],
                activation_tick=context.activation_tick,
                initial_plant_state=context.initial_plant_state[positions],
                initial_delay_state=context.initial_delay_state[positions])
            regulator.reset(local_context)
            self.routes.append((positions, regulator))

    def step(self, measurement, reference, tick):
        measurement = np.asarray(measurement)
        command = np.empty(len(measurement), dtype=float)
        for positions, regulator in self.routes:
            local_command = np.asarray(
                regulator.step(measurement[positions], reference, tick), dtype=float)
            if local_command.ndim == 0:
                local_command = np.full(len(positions), local_command.item())
            command[positions] = local_command
        return command


def _evaluate_many_cached(objects: dict, controllers: dict[str, np.ndarray], *,
                          split: str, noise_index: int, profile: str,
                          seed: int, noise: float,
                          progress: dict | None = None) -> dict[str, dict]:
    result = {}
    missing = {}
    for name in controllers:
        path = _eval_cache_path(split, noise_index, profile, name)
        if path.exists():
            with np.load(path, allow_pickle=False) as archive:
                result[name] = {field: archive[field].copy() for field in archive.files}
        else:
            missing[name] = controllers[name]
    if missing:
        names = list(missing)
        completed_batches = 0
        for start in range(0, len(names), MAX_BATCH_REGULATORS):
            batch_names = names[start:start + MAX_BATCH_REGULATORS]
            computed = _evaluate_many(
                objects, {name: missing[name] for name in batch_names},
                profile=profile, noise=noise, seed=seed)
            for name, values in computed.items():
                np.savez_compressed(_eval_cache_path(split, noise_index, profile, name), **values)
            result.update(computed)
            completed_batches += 1
            if progress is not None:
                _write_progress({**progress, "completed_batches": completed_batches,
                                 "total_batches": int(np.ceil(len(names)
                                                              / MAX_BATCH_REGULATORS))})
    return result


def _p3_requirement(r_unstable: float, r_sign: float, target: float) -> float:
    return (target - 0.4 * r_unstable - 0.2 * r_sign) / 0.4


def _required_oscillatory_rate(objects: dict, outcomes: dict,
                              target: float, *, seed: int) -> dict:
    by_kind = {}
    cluster_by_kind = {}
    for kind in KINDS:
        rows = np.flatnonzero(objects["kind"] == kind)
        flags = np.column_stack([outcomes[p]["settled"][rows] for p in SCENARIOS])
        clusters = _cluster_matrix(flags, objects, rows)
        cluster_by_kind[kind] = clusters.mean(axis=1)
        by_kind[kind] = float(cluster_by_kind[kind].mean())
    point = _p3_requirement(by_kind["unstable"], by_kind["sign"], target)
    rng = np.random.default_rng(seed)
    samples = np.empty(BOOTSTRAP_REPEATS_FIXED, dtype=float)
    batch = 256
    for start in range(0, BOOTSTRAP_REPEATS_FIXED, batch):
        size = min(batch, BOOTSTRAP_REPEATS_FIXED - start)
        us = cluster_by_kind["unstable"]
        ss = cluster_by_kind["sign"]
        u = us[rng.integers(0, len(us), size=(size, len(us)))].mean(axis=1)
        s = ss[rng.integers(0, len(ss), size=(size, len(ss)))].mean(axis=1)
        samples[start:start + size] = _p3_requirement(u, s, target)
    return {"target": target, "required_oscillatory_rate": point,
            "ci95": [float(v) for v in np.quantile(samples, [0.025, 0.975])],
            "actual_unstable_rate": by_kind["unstable"],
            "actual_sign_rate": by_kind["sign"],
            "impossible": bool(point > 1.0)}


def _strategy_summaries(objects_by_split: dict, all_outcomes: dict) -> dict:
    summaries = {"cell_metrics": [], "aggregates": [], "p2": [], "p3": [], "p1": []}
    strategy_names = sorted({key[3] for key in all_outcomes})
    seed_offset = 0
    for split_index, split in enumerate(("v2_val", "v2_valb")):
        objects = objects_by_split[split]
        for noise_index, noise in enumerate(NOISES):
            for strategy in strategy_names:
                controller_outcomes = {
                    profile: all_outcomes[(split, noise_index, profile, strategy)]
                    for profile in SCENARIOS
                    if (split, noise_index, profile, strategy) in all_outcomes
                }
                baseline_outcomes = {
                    profile: all_outcomes[(split, noise_index, profile, "individual_pid")]
                    for profile in SCENARIOS
                }
                if len(controller_outcomes) != len(SCENARIOS):
                    continue
                for profile_index, profile in enumerate(SCENARIOS):
                    outcome = controller_outcomes[profile]
                    baseline = baseline_outcomes[profile]
                    for kind_index, kind in enumerate(KINDS):
                        rows = np.flatnonzero(objects["kind"] == kind)
                        flags = outcome["settled"][rows]
                        ci = _cluster_mean_ci(flags[:, None], objects,
                                              seed=BOOTSTRAP_SEED + 300_000 + seed_offset,
                                              rows=rows)
                        summaries["cell_metrics"].append({
                            "split": split, "noise_std": noise,
                            "profile": profile, "strategy": strategy, "kind": kind,
                            "stabilized_fraction": float(flags.mean()), "ci95": ci,
                            "clusters": len(_physical_groups(objects, rows)),
                        })
                        common = outcome["settled"] & baseline["settled"]
                        ratio = _cluster_median_ratio(
                            outcome["iae"], baseline["iae"], common, objects,
                            seed=BOOTSTRAP_SEED + 310_000 + seed_offset, rows=rows)
                        summaries["p2"].append({
                            "split": split, "noise_std": noise,
                            "profile": profile, "strategy": strategy, "kind": kind,
                            **ratio,
                            "point_margin": (None if ratio["estimate"] is None else
                                             P2_RATIO_LIMIT - ratio["estimate"]),
                            "ci_upper_margin": (None if ratio["ci95"] is None else
                                                P2_CI_UPPER_LIMIT - ratio["ci95"][1]),
                        })
                        seed_offset += 1

                flags = np.column_stack([controller_outcomes[p]["settled"]
                                         for p in SCENARIOS])
                aggregate_rows = [{
                    "split": split, "noise_std": noise, "strategy": strategy,
                    "kind": "overall", "stabilized_fraction": float(flags.mean()),
                    "ci95": _cluster_stratified_overall_ci(
                        flags, objects, seed=BOOTSTRAP_SEED + 320_000 + seed_offset),
                    "clusters": sum(len(_physical_groups(
                        objects, np.flatnonzero(objects["kind"] == kind))) for kind in KINDS),
                }]
                for kind in KINDS:
                    rows = np.flatnonzero(objects["kind"] == kind)
                    local = flags[rows]
                    aggregate_rows.append({
                        "split": split, "noise_std": noise, "strategy": strategy,
                        "kind": kind, "stabilized_fraction": float(local.mean()),
                        "ci95": _cluster_mean_ci(
                            local, objects, seed=BOOTSTRAP_SEED + 321_000 + seed_offset,
                            rows=rows),
                        "clusters": len(_physical_groups(objects, rows)),
                    })
                    seed_offset += 1
                summaries["aggregates"].extend(aggregate_rows)
                if noise == 0.0:
                    for row in aggregate_rows:
                        target = P1_OVERALL_LIMIT if row["kind"] == "overall" else P1_TYPE_LIMIT
                        row = {**row, "threshold": target,
                               "lower_margin": row["ci95"][0] - target,
                               "pass_point": row["stabilized_fraction"] >= target,
                               "pass_lower_ci": row["ci95"][0] >= target}
                        summaries["p1"].append(row)
                if noise in P3_TARGETS:
                    overall = aggregate_rows[0]
                    target = P3_TARGETS[noise]
                    summaries["p3"].append({
                        **overall, "threshold": target,
                        "lower_margin": overall["ci95"][0] - target,
                        "pass_point": overall["stabilized_fraction"] >= target,
                        "pass_lower_ci": overall["ci95"][0] >= target,
                    })
                    req = _required_oscillatory_rate(
                        objects, controller_outcomes, target,
                        seed=BOOTSTRAP_SEED + 330_000 + split_index * 1000
                        + noise_index * 10 + strategy_names.index(strategy))
                    summaries.setdefault("p3_required", []).append({
                        "split": split, "noise_std": noise, "strategy": strategy, **req})
    return summaries


def _mean_iae_summary(values: np.ndarray, objects: dict, rows: np.ndarray,
                      *, seed: int) -> dict:
    local = np.asarray(values, dtype=float)[rows]
    groups = _physical_groups(objects, rows)
    cluster_means = np.asarray([local[np.isin(rows, group)].mean() for group in groups])
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(cluster_means),
                         size=(BOOTSTRAP_REPEATS_FIXED, len(cluster_means)))
    draws = cluster_means[picks].mean(axis=1)
    return {"mean_iae": float(local.mean()), "ci95": [float(v) for v in
            np.quantile(draws, [0.025, 0.975])], "clusters": int(len(groups))}


def _pi_grid_scores(objects: dict, outcomes: dict, *, split: str) -> list[dict]:
    rows = np.flatnonzero(objects["kind"] == "oscillatory")
    results = []
    for kp in PI_KP_GRID:
        for ki in PI_KI_GRID:
            candidate = {"Kp": kp, "Ki": ki, "Kd": 0.0, "conditions": []}
            stable_rates = []
            stable_iae = []
            for noise in (0.0, 0.01):
                noise_index = NOISES.index(noise)
                for profile_index, profile in enumerate(SCENARIOS):
                    key = (split, noise_index, profile, f"pi_{kp:.3f}_{ki:.3f}")
                    if key not in outcomes:
                        continue
                    result = outcomes[key]
                    flags = result["settled"][rows]
                    stable_rates.append(float(flags.mean()))
                    stable_iae.extend(result["iae"][rows][flags].tolist())
                    candidate["conditions"].append({
                        "noise_std": noise, "profile": profile,
                        "stabilized_fraction": float(flags.mean()),
                        "ci95": _cluster_mean_ci(
                            flags[:, None], objects,
                            seed=BOOTSTRAP_SEED + 340_000 + int(kp * 10000)
                            + int(ki * 1000) + noise_index * 10 + profile_index,
                            rows=rows),
                        "mean_iae": float(result["iae"][rows].mean()),
                    })
            candidate["minimum_stabilization"] = min(stable_rates, default=0.0)
            candidate["mean_stable_iae"] = (float(np.mean(stable_iae))
                                             if stable_iae else float("inf"))
            results.append(candidate)
    return results


def _select_pi_candidate(scores: list[dict]) -> dict:
    if not scores:
        raise ValueError("PI grid has no scored candidates")
    chosen = min(scores, key=lambda row: (-row["minimum_stabilization"],
                                          row["mean_stable_iae"], row["Ki"], row["Kp"]))
    return {"Kp": chosen["Kp"], "Ki": chosen["Ki"], "Kd": 0.0,
            "minimum_stabilization_on_v2_val": chosen["minimum_stabilization"],
            "mean_stable_iae_on_v2_val": chosen["mean_stable_iae"]}


def _threshold_score(objects: dict, outcomes: dict, threshold: float) -> dict:
    targets_met = 0
    margins = []
    one_pct_iae = []
    for noise in P3_TARGETS:
        noise_index = NOISES.index(noise)
        flags = np.column_stack([
            outcomes[("v2_val", noise_index, profile,
                     f"hybrid_thr_{_threshold_token(threshold)}")]["settled"]
            for profile in SCENARIOS])
        overall = float(flags.mean())
        margin = overall - P3_TARGETS[noise]
        targets_met += int(margin >= 0.0)
        margins.append(margin)
        if noise == 0.01:
            for profile in SCENARIOS:
                result = outcomes[("v2_val", noise_index, profile,
                                  f"hybrid_thr_{_threshold_token(threshold)}")]
                mask = result["settled"]
                one_pct_iae.extend(result["iae"][mask].tolist())
    return {"threshold": threshold, "p3_targets_met": targets_met,
            "minimum_p3_margin": min(margins) if margins else -1.0,
            "median_iae_1pct_common": (float(np.median(one_pct_iae))
                                       if one_pct_iae else float("inf"))}


def _threshold_token(threshold: float) -> str:
    return "inf" if np.isinf(threshold) else f"{threshold:.2f}".replace(".", "p")


def _select_uncertainty_threshold(objects: dict, outcomes: dict) -> dict:
    candidates = [_threshold_score(objects, outcomes, threshold)
                  for threshold in UNCERTAINTY_THRESHOLDS]
    chosen = min(candidates, key=lambda row: (-row["p3_targets_met"],
                                               -row["minimum_p3_margin"],
                                               row["median_iae_1pct_common"],
                                               -row["threshold"]))
    return {"selected_threshold": chosen["threshold"],
            "selection_scores": candidates,
            "rule": "max number P3 targets met; then max minimum P3 margin; then lower median IAE at 1%; tie higher threshold"}


def _fit_calibration(objects_by_split: dict, estimate_cache: dict) -> list[dict]:
    rows_out = []
    for split_index, split in enumerate(("v2_val", "v2_valb")):
        objects = objects_by_split[split]
        for noise_index, noise in enumerate(NOISES):
            estimates = estimate_cache[(split, noise_index, "setpoint_step")]
            nls = estimates["nls_params"]
            ses = estimates["nls_standard_errors"]
            for kind_index, kind in enumerate(KINDS):
                group_rows = np.flatnonzero(objects["kind"] == kind)
                unique_groups = _physical_groups(objects, group_rows)
                use_rows = np.asarray([group[0] for group in unique_groups], dtype=np.int64)
                for parameter in ("K", "T", "omega_n", "zeta", "theta"):
                    index = PARAM_INDEX[parameter]
                    truth_all = (objects["delay"].astype(float) * DT
                                 if parameter == "theta" else objects[parameter])
                    valid = (np.isfinite(truth_all[use_rows])
                             & np.isfinite(nls[use_rows, index]))
                    if parameter not in ("K", "T", "theta") and kind != "oscillatory":
                        valid[:] = False
                    if parameter == "T" and kind == "oscillatory":
                        valid[:] = False
                    selected = use_rows[valid]
                    if not len(selected):
                        continue
                    truth = truth_all[selected].astype(float)
                    pred = nls[selected, index]
                    if parameter == "K":
                        errors = np.abs(np.log(np.maximum(np.abs(pred), 1e-12)
                                               / np.maximum(np.abs(truth), 1e-12)))
                        sign_bad = np.sign(pred) != np.sign(truth)
                    elif parameter == "theta":
                        errors = np.abs(pred - truth) / np.maximum(np.abs(truth), DT)
                        sign_bad = np.zeros(len(selected), dtype=bool)
                    else:
                        errors = np.abs(np.log(np.maximum(pred, 1e-12)
                                               / np.maximum(truth, 1e-12)))
                        sign_bad = np.zeros(len(selected), dtype=bool)
                    if parameter == "theta":
                        se = ses[selected, index] / np.maximum(objects["delay"][selected], 1)
                    else:
                        se = ses[selected, index]
                    se = np.where(np.isfinite(se), se, np.inf)
                    valid_se = np.isfinite(errors)
                    if not valid_se.any():
                        continue
                    e, s, bad = errors[valid_se], se[valid_se], sign_bad[valid_se]
                    cover_1 = (e <= s).astype(float)
                    cover_196 = (e <= 1.96 * s).astype(float)
                    corr = (float(spearmanr(s, e).statistic)
                            if len(e) > 1 and np.std(s) > 0 and np.std(e) > 0 else None)
                    ci1 = _cluster_mean_ci(
                        cover_1[:, None], objects,
                        seed=BOOTSTRAP_SEED + 350_000 + split_index * 10_000
                        + noise_index * 1_000 + kind_index * 100 + index * 10,
                        rows=selected[valid_se])
                    ci196 = _cluster_mean_ci(
                        cover_196[:, None], objects,
                        seed=BOOTSTRAP_SEED + 360_000 + split_index * 10_000
                        + noise_index * 1_000 + kind_index * 100 + index * 10,
                        rows=selected[valid_se])
                    rows_out.append({
                        "split": split, "noise_std": noise, "kind": kind,
                        "parameter": parameter, "objects": int(len(e)),
                        "physical_clusters": int(len(_physical_groups(objects,
                                                               selected[valid_se]))),
                        "mean_actual_error": float(e.mean()),
                        "median_standard_error": float(np.median(s)),
                        "coverage_1se": float(cover_1.mean()), "coverage_1se_ci95": ci1,
                        "coverage_1_96se": float(cover_196.mean()),
                        "coverage_1_96se_ci95": ci196,
                        "spearman_se_vs_error": corr,
                        "sign_error_fraction": float(bad.mean()) if parameter == "K" else None,
                        "ill_conditioned_fraction": float(
                            estimates["ill_conditioned"][selected[valid_se]].mean()),
                    })
    return rows_out


def _lower_ci_margin(rate: float, ci: list[float], threshold: float) -> float:
    return float(ci[0] - threshold)


def _teacher_tables() -> dict:
    if not PART4A_PATH.exists() or not PART3C_PATH.exists():
        raise FileNotFoundError("Part 4a and Part 3c results are required")
    part4a = json.loads(PART4A_PATH.read_text(encoding="utf-8"))
    part3c = json.loads(PART3C_PATH.read_text(encoding="utf-8"))
    candidates = []
    for name, score in part4a["selection"]["scores"].items():
        candidates.append({"teacher": name, **score})
    p1_rows = []
    p2_rows = []
    for teacher, splits in part4a["validation"].items():
        for split, data in splits.items():
            for row in data["stabilization"]:
                threshold = P1_TYPE_LIMIT
                p1_rows.append({"split": split, "teacher": teacher,
                                "kind": row["kind"], "rate": row["estimate"],
                                "ci95": row["ci95"], "threshold": threshold,
                                "lower_margin": _lower_ci_margin(
                                    row["estimate"], row["ci95"], threshold)})
            overall = data["overall_stabilization"]
            p1_rows.append({"split": split, "teacher": teacher, "kind": "overall",
                            "rate": overall["estimate"], "ci95": overall["ci95"],
                            "threshold": P1_OVERALL_LIMIT,
                            "lower_margin": _lower_ci_margin(
                                overall["estimate"], overall["ci95"], P1_OVERALL_LIMIT)})
            for row in data["iae_ratio_cells"]:
                ratio, ci = row["estimate"], row["ci95"]
                p2_rows.append({"split": split, "teacher": teacher, **row,
                                "point_margin": P2_RATIO_LIMIT - ratio,
                                "upper_margin": P2_CI_UPPER_LIMIT - ci[1]})
    p3_rows = []
    for row in part4a["noise_validation"]:
        if row["controller"] not in ("individual_pid", "knn_k1"):
            continue
        threshold = (P3_TARGETS.get(float(row["noise_std"]))
                     if row["kind"] == "overall" else None)
        p3_rows.append({**row, "threshold": threshold,
                        "lower_margin": (None if threshold is None else
                                         row["ci95"][0] - threshold)})
    parameter_rows = []
    tolerance_data = part3c["parameter_error_budget"]
    for split, result in part4a["parameter_errors"].items():
        for row in result["rows"]:
            tolerance = tolerance_data[split][row["kind"]][row["parameter"]]["sigma_limit"]
            sigma_star = float(tolerance["estimate"])
            relative_allowance = float(np.expm1(sigma_star))
            mean_error = row["mean_relative_error"]
            margin = (None if mean_error is None else relative_allowance - mean_error)
            parameter_rows.append({
                **row, "sigma_star": sigma_star,
                "sigma_censoring": tolerance["censoring"],
                "sigma_star_ci95": tolerance["ci95"],
                "relative_allowance_approx": relative_allowance,
                "margin": margin,
            })
    return {"candidates": candidates, "p1_rows": p1_rows, "p2_rows": p2_rows,
            "p3_rows": p3_rows, "parameter_rows": parameter_rows}


def _fmt_ci(value: float | None, ci: list[float] | None, decimals: int = 3) -> str:
    if value is None:
        return "н/д"
    if ci is None:
        return f"{value:.{decimals}f} [ДИ н/д]"
    return f"{value:.{decimals}f} [{ci[0]:.{decimals}f}; {ci[1]:.{decimals}f}]"


def _fmt_number(value, decimals: int = 3) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "н/д"
    if np.isnan(number):
        return "н/д"
    if np.isposinf(number):
        return "∞"
    if np.isneginf(number):
        return "−∞"
    return f"{number:.{decimals}f}"


def _fmt_rate(value: float, ci: list[float] | None) -> str:
    if ci is None:
        return f"{value:.1%} [ДИ н/д]"
    return f"{value:.1%} [{ci[0]:.1%}; {ci[1]:.1%}]"


def _build_report(result: dict) -> str:
    source = result["copied_part4a"]
    lines = [
        "# Отчёт Части 4б: сквозная оценка без онлайн-адаптации", "",
        "## Простыми словами", "",
        "В каждой схеме коэффициенты вычисляются один раз по общей истории до такта 300 и замораживаются на весь эпизод. CNN-оценка и нелинейный МНК с CNN-инициализацией передают физические параметры в KNN `k=1`, обученный только на CMA-ES-метках `v2_train`; дополнительно сравниваются точные параметры и каноническая CNN. Для колебательных объектов отдельно проверен общий малый ПИ и заранее заданное переключение на него при высокой неопределённости МНК. ПИ и порог выбраны только на `v2_val`, затем фиксированная конфигурация проверена на `v2_valb`. Ни тестовая выборка, ни онлайн-подстройка не использовались.",
        "", "## Протокол, вычисления и ограничения", "",
        f"Протокол: [`part_4b_protocol.md`](part_4b_protocol.md). Финальная сборка таблиц заняла {result['elapsed_seconds']:.1f} с; суммарное время первоначальных симуляций не удалось восстановить после возобновления по кэшам. Вычисления выполнены на `v2_val` и `v2_valb`, шумы `{', '.join(f'{v:.3f}' for v in NOISES)}`, три профиля. Успешная сходимость NLS: "
        + "; ".join(f"`{split}` {value:.1%}" for split, value in result["nls_fit_success_fraction"].items())
        + ". Все интервалы ниже — cluster bootstrap по физическим объектам, 10 000 повторов; для `sign` учтены только два уникальных объекта.",
        "Каноническая CNN оставлена как исходный `LegacyCNNRegulator` внутри пакетного оценщика; на smoke она совпала с отдельным runtime по стабилизации и IAE (максимальная разница IAE — 0). Самостоятельная PID-копия с теми же коэффициентами отличалась не более чем на 0.001 IAE и в полной оценке не использовалась.",
        "Проекция CNN/NLS в область `v2_train` включена как техническая защита перед KNN; сырые предсказания использованы для диагностики, а число скорректированных параметров приведено ниже.",
        "", "### Скопированные таблицы Части 4а: выбор teacher", "",
        "Кандидаты, использованные для выбора учителя (как в `part_4a.md`):", "",
        "| Teacher | Min стабилизация | Худший median IAE ratio | Верх CI | Стабилизация ≥95% |", "|---|---:|---:|---:|---|",
    ]
    for row in source["candidates"]:
        lines.append(f"| `{row['teacher']}` | {row['minimum_stabilization']:.1%} | "
                     f"{row['worst_cell_iae_ratio']:.3f} | "
                     f"{row['worst_cell_iae_ratio_ci_upper']:.3f} | "
                     f"{'да' if row['all_cells_stabilize_95'] else 'нет'} |")
    lines.extend(("", "P1 всех четырёх кандидатов; `нижний запас = CI_low − порог`: ", "",
                  "| Split | Учитель | Тип | Стабилизация [95% ДИ] | Порог | Нижний запас |",
                  "|---|---|---|---:|---:|---:|"))
    for row in source["p1_rows"]:
        lines.append(f"| `{row['split']}` | `{row['teacher']}` | `{row['kind']}` | "
                     f"{_fmt_rate(row['rate'], row['ci95'])} | {row['threshold']:.0%} | "
                     f"{row['lower_margin']:+.1%} |")
    lines.extend(("", "P2 всех четырёх кандидатов; запасы: `1.30 − оценка` и `1.50 − верхняя граница CI`: ", "",
                  "| Split | Учитель | Профиль | Тип | IAE ratio [95% ДИ] | n общих | Запас точки | Запас верхней CI |",
                  "|---|---|---|---|---:|---:|---:|---:|"))
    for row in source["p2_rows"]:
        ci = row["ci95"]
        lines.append(f"| `{row['split']}` | `{row['teacher']}` | `{row['profile']}` | `{row['kind']}` | "
                     f"{_fmt_ci(row['estimate'], ci)} | {row['n_common_stabilized']} | "
                     f"{row['point_margin']:+.3f} | {row['upper_margin']:+.3f} |")
    lines.extend(("", "P3 по типам и итогу для `knn_k1` и индивидуального PID; значения/CI из `part_4a.md`; `нижний запас = CI_low − порог`: ", "",
                  "| Split | Регулятор | σy | Доля стабилизаций [95% ДИ] | Порог | Нижний запас |",
                  "|---|---|---:|---:|---:|---:|"))
    for row in source["p3_rows"]:
        threshold = "—" if row["threshold"] is None else f"{row['threshold']:.0%}"
        margin = "—" if row["lower_margin"] is None else f"{row['lower_margin']:+.1%}"
        lines.append(f"| `{row['split']}` | `{row['controller']}` | {row['noise_std']:.3f} | "
                     f"{_fmt_rate(row['stabilized_fraction'], row['ci95'])} | "
                     f"{threshold} | {margin} |")
    lines.append("\nЧасть 4а не оценивала P3 для `knn_k3`, `knn_k5` и `mlp`; эти клетки не экстраполируются из результатов другого teacher.")
    lines.extend(("", "### Скопированная таблица идентификации из Части 4а, с колонкой запаса", "",
                  "Значение `σ*` и исходные ошибки — из `part_4a.md`/`part_4a.json`; `approx allowance = exp(σ*)−1`; `запас = allowance − mean relative error`. Для цензурированной `σ*` это ориентир по границе, а не строгий допуск; 3000 обозначает последний CNN-такт 2990.", "",
                  "| Split | Шум | Такт | Тип | Параметр | Оценщик | Ошибка [95% ДИ] | σ* [95% ДИ] | Допуск approx. | Запас |", "|---|---:|---:|---|---|---|---:|---:|---:|---:|"))
    for row in source["parameter_rows"]:
        tick = "3000 (2990)" if row["tick"] == 2990 else str(row["tick"])
        err_ci = row["mean_ci95"]
        error = _fmt_ci(row["mean_relative_error"], err_ci)
        censor = "<" if row["sigma_censoring"] == "below_tested_range" else (
            "≥" if row["sigma_censoring"] == "above_tested_range" else "")
        sigma_ci = row["sigma_star_ci95"]
        sigma_text = f"{censor}{row['sigma_star']:.3f} [{sigma_ci[0]:.3f}; {sigma_ci[1]:.3f}]"
        margin = "н/д" if row["margin"] is None else f"{row['margin']:+.3f}"
        lines.append(f"| `{row['split']}` | {row['noise_std']:.3f} | {tick} | "
                     f"`{row['kind']}` | `{row['parameter']}` | `{row['estimator']}` | "
                     f"{error} | {sigma_text} | {row['relative_allowance_approx']:.3f} | {margin} |")

    projection_totals = {}
    for key, estimators in result["parameter_projection_counts"].items():
        split = key.split("|", 1)[0]
        for estimator, by_kind in estimators.items():
            for kind, fields in by_kind.items():
                for parameter, count in fields.items():
                    total_key = (split, estimator, kind, parameter)
                    projection_totals[total_key] = projection_totals.get(total_key, 0) + count
    lines.extend(("", "### Проекции оценённых параметров перед KNN", "",
                  "Это суммарные числа замен/ограничений по всем четырём уровням шума и трём профилям; ноль означает, что исходная оценка была в train-диапазоне.", "",
                  "| Split | Оценщик | Тип | Параметр | Число проекций |", "|---|---|---|---|---:|"))
    for (split, estimator, kind, parameter), count in sorted(projection_totals.items()):
        lines.append(f"| `{split}` | `{estimator}` | `{kind}` | `{parameter}` | {count} |")

    lines.extend(("", "## Сквозной тест: стабилизация и P2-подобное IAE", "",
                  "Один estimator call на такте 300; дальше все gains фиксированы. IAE ratio — отношение медиан к индивидуальному PID только по общим стабилизированным эпизодам.", "",
                  "| Split | Стратегия | Шум | Профиль | Тип | Стабилизация [95% ДИ] | IAE ratio [95% ДИ] | Запас P2 точки / CI |", "|---|---|---:|---|---|---:|---:|---:|"))
    for row in result["summaries"]["cell_metrics"]:
        ratio = next((p for p in result["summaries"]["p2"] if
                      p["split"] == row["split"] and p["strategy"] == row["strategy"]
                      and p["noise_std"] == row["noise_std"] and p["profile"] == row["profile"]
                      and p["kind"] == row["kind"]), None)
        ratio_text = "н/д" if ratio is None else _fmt_ci(ratio["estimate"], ratio["ci95"])
        margins = "н/д" if ratio is None or ratio["point_margin"] is None else (
            f"{ratio['point_margin']:+.3f} / {ratio['ci_upper_margin']:+.3f}")
        lines.append(f"| `{row['split']}` | `{row['strategy']}` | {row['noise_std']:.3f} | "
                     f"`{row['profile']}` | `{row['kind']}` | "
                     f"{_fmt_rate(row['stabilized_fraction'], row['ci95'])} | "
                     f"{ratio_text} | {margins} |")
    lines.extend(("", "### Сводные P1/P3 запасы по стратегиям", "",
                  "| Split | Стратегия | Шум | Тип/итог | Доля [95% ДИ] | Порог | Нижний запас | Точечный критерий |", "|---|---|---:|---|---:|---:|---:|---|"))
    for row in result["summaries"]["p1"] + result["summaries"]["p3"]:
        lines.append(f"| `{row['split']}` | `{row['strategy']}` | {row['noise_std']:.3f} | "
                     f"`{row['kind']}` | {_fmt_rate(row['stabilized_fraction'], row['ci95'])} | "
                     f"{row['threshold']:.0%} | {row['lower_margin']:+.1%} | "
                     f"{'да' if row['pass_point'] else 'нет'} |")
    lines.extend(("", "### Какая доля oscillatory нужна для P3", "",
                  "Расчёт использует веса семейства 0.4/0.4/0.2 и фактическую стабилизацию двух остальных типов.", "",
                  "| Split | Стратегия | Шум | Цель P3 | Факт unstable | Факт sign | Требуется oscillatory [95% ДИ] | Возможна (≤100%) |", "|---|---|---:|---:|---:|---:|---:|---|"))
    for row in result["summaries"].get("p3_required", []):
        lines.append(f"| `{row['split']}` | `{row['strategy']}` | {row['noise_std']:.3f} | "
                     f"{row['target']:.0%} | {row['actual_unstable_rate']:.1%} | "
                     f"{row['actual_sign_rate']:.1%} | "
                     f"{_fmt_ci(row['required_oscillatory_rate'], row['ci95'])} | "
                     f"{'нет' if row['impossible'] else 'да'} |")

    lines.extend(("", "## ПИ-резерв и неопределённость", "",
                  f"Выбран ПИ: `Kp={result['pi_selection']['Kp']:.3f}`, `Ki={result['pi_selection']['Ki']:.3f}`, `Kd=0`; порог неопределённости: `{result['uncertainty_selection']['selected_threshold']}`. Оба решения отобраны только по `v2_val`.", "",
                  "Неустойчивые хвосты резерва чаще лежат среди объектов с небольшими `ωn` и `ζ`; это согласуется с медленной и слабо демпфированной динамикой, но не доказывает причинность.",
                  "| Split | Шум | Профиль | Стратегия | Стабилизация oscillatory [95% ДИ] | Средний IAE всех oscillatory [95% ДИ] | Число отказов | Медианные ωn / ζ отказов |", "|---|---:|---|---|---:|---:|---:|---:|"))
    for row in result["pi_evaluation"]:
        params = row["failure_median_omega_zeta"]
        lines.append(f"| `{row['split']}` | {row['noise_std']:.3f} | `{row['profile']}` | "
                     f"`pi_backup` | {_fmt_rate(row['stabilized_fraction'], row['ci95'])} | "
                     f"{_fmt_ci(row['mean_iae'], row['mean_iae_ci95'])} | "
                     f"{params['failure_count']} | "
                     f"{_fmt_number(params['omega_n'])} / {_fmt_number(params['zeta'])} |")
    lines.extend(("", "### Калибровка стандартных ошибок NLS", "",
                  "SE получены из `JᵀJ` и остаточной дисперсии; фактическая ошибка и SE сопоставлены в параметрическом пространстве. Для `sign` число физических кластеров равно двум.", "",
                  "| Split | Шум | Тип | Параметр | N / кластеры | Факт. средняя ошибка | Median SE | Coverage ±1 SE [95% ДИ] | Coverage ±1.96 SE [95% ДИ] | Spearman(SE,error) | Ошибка знака K | ill-conditioned |", "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"))
    for row in result["uncertainty_calibration"]:
        corr_text = ("н/д" if row["spearman_se_vs_error"] is None else
                     f"{row['spearman_se_vs_error']:.3f}")
        sign_text = ("—" if row["sign_error_fraction"] is None else
                     f"{row['sign_error_fraction']:.1%}")
        lines.append(f"| `{row['split']}` | {row['noise_std']:.3f} | `{row['kind']}` | "
                     f"`{row['parameter']}` | {row['objects']} / {row['physical_clusters']} | "
                     f"{_fmt_number(row['mean_actual_error'])} | "
                     f"{_fmt_number(row['median_standard_error'])} | "
                     f"{_fmt_rate(row['coverage_1se'], row['coverage_1se_ci95'])} | "
                     f"{_fmt_rate(row['coverage_1_96se'], row['coverage_1_96se_ci95'])} | "
                     f"{corr_text} | {sign_text} | "
                     f"{row['ill_conditioned_fraction']:.1%} |")

    lines.extend(("", "## Итог и ограничения", ""))
    for split in ("v2_val", "v2_valb"):
        selected_p1 = [row for row in result["summaries"]["p1"]
                       if row["split"] == split and row["strategy"] == "nls_pi_fallback"]
        p1pass = bool(selected_p1) and all(row["pass_point"] for row in selected_p1)
        selected_p3 = [row for row in result["summaries"]["p3"]
                       if row["split"] == split and row["strategy"] == "nls_pi_fallback"]
        p3pass = bool(selected_p3) and all(row["pass_point"] for row in selected_p3)
        lines.append(f"- `{split}`: выбранный резервный конвейер P1-подобно {'проходит' if p1pass else 'не проходит'} по точечным validation-долям; P3-подобно {'проходит' if p3pass else 'не проходит'} по точечным долям. Нижние CI-запасы приведены в таблице и могут быть отрицательными.")
    lines.extend((
        "- Это проверка на синтетических validation-наборах, не оценка на запечатанном тесте; никакой критерий PREREG не изменён.",
        "- NLS uncertainty — локальная ковариационная аппроксимация, особенно ненадёжная при параметрах на границах и плохо обусловленном Якобиане; отдельные fit-ошибки и ошибки sign не исчезают при переключении.",
        "- ПИ-резерв общий для колебательного семейства; неработающие регионы показаны через медианные `ωn, ζ` неустабилизированных случаев, но причинность параметров не доказана.",
        "- `v2_test_opened=false`; `prereg_changed=false`; `amendment_2_changed=false`; `online_adaptation=false`.",
        "", "## Созданные файлы и воспроизведение", "",
        "- `ideal_v2/reports/part_4b_protocol.md`, `ideal_v2/run_part4b.py`, `ideal_v2/tests/test_part4b.py`, `ideal_v2/reports/part_4b.md`, `ideal_v2/results/part_4b*.json`, `ideal_v2/results/part_4b*.npz`.",
        "- Smoke: `python -m ideal_v2.run_part4b --smoke`; полный расчёт: `python -m ideal_v2.run_part4b --full`.",
        f"- Длительность полного расчёта: {result['elapsed_seconds']:.1f} с; повторяемость seed и hashes inputs записаны в JSON.",
        ""))
    return "\n".join(lines)


def _load_cnn_and_labels() -> tuple[dict, np.ndarray, dict]:
    if not LABELS_PATH.exists():
        raise FileNotFoundError(f"missing Part 4a CMA labels: {LABELS_PATH}")
    train = load_split(DATA_DIR / "v2_train.npz")
    with np.load(LABELS_PATH, allow_pickle=False) as archive:
        labels = archive["gains"].copy()
        rows = archive["source_rows"].copy()
    if len(labels) != len(train["kind"]) or not np.array_equal(
            rows, np.arange(len(train["kind"]))):
        raise RuntimeError("Part 4a CMA labels are not aligned to full v2_train")
    regulator, details = load_step5c_selected_cnn(ROOT.parent / "ideal" / "data")
    return train, labels, {"model": regulator.model, "scales": regulator.input_scales,
                           "target_mean": regulator.target_mean,
                           "target_scale": regulator.target_scale,
                           "policy": regulator.policy, "details": details,
                           "regulator": regulator}


def _smoke_run() -> dict:
    if not PROTOCOL_PATH.exists():
        raise FileNotFoundError("write part_4b_protocol.md before running the smoke")
    train, labels, cnn = _load_cnn_and_labels()
    smoke_started = time.perf_counter()
    fit_seconds = []
    batch_eval_seconds = {"five": [], "thirty": [], "seven": [], "one": []}
    runtime_cnn_seconds = []
    canonical_equivalent = []
    objects_by_split = {}
    for split_index, split in enumerate(("v2_val", "v2_valb")):
        full = load_split(DATA_DIR / f"{split}.npz")
        rows = []
        for kind in KINDS:
            rows.extend(np.flatnonzero(full["kind"] == kind)[:5].tolist())
        objects = {name: value[rows].copy() for name, value in full.items()}
        objects_by_split[split] = objects
        seed = _condition_seed(split_index, NOISES.index(0.01), 0)
        estimated = _estimate_condition(
            objects, model=cnn["model"], scales=cnn["scales"],
            target_mean=cnn["target_mean"], target_scale=cnn["target_scale"],
            policy=cnn["policy"], profile=SCENARIOS[0], noise=0.01, seed=seed,
            smoke=True)
        fit_seconds.append(estimated["elapsed_seconds"])
        features = _estimate_to_object(objects, estimated["nls_params"])
        features, _ = _project_query_to_train(train, features)
        nls_gains = _knn_predict(train, labels, features, k=1)
        cnn_query, _ = _project_query_to_train(
            train, _estimate_to_object(objects, estimated["cnn_params"]))
        cnn_gains = _knn_predict(train, labels, cnn_query, k=1)
        exact_gains = _knn_predict(train, labels, objects, k=1)
        individual_gains = load_individual_reference(
            DATA_DIR / f"{split}_pid_reference.npz")[0][rows]
        five_gains = {
            "individual_pid": individual_gains,
            "canonical_cnn": cnn["regulator"],
            "exact_teacher_knn1": exact_gains,
            "cnn_params_knn1": cnn_gains,
            "nls_params_knn1": nls_gains,
        }
        started = time.perf_counter()
        batched = _evaluate_many(objects, five_gains, profile=SCENARIOS[0],
                                 noise=0.01, seed=seed)
        batch_eval_seconds["five"].append(time.perf_counter() - started)
        # Compare the standard frozen runtime with its single computed gain vector.
        started = time.perf_counter()
        capturing = CapturingCNNRegulator(
            cnn["model"], cnn["scales"], cnn["target_mean"], cnn["target_scale"],
            cnn["policy"], object_count=len(rows), capture_ticks=(300,),
            gain_scale=1.0, derivative_alpha=0.90)
        legacy = evalkit.evaluate_profile(capturing, objects, SCENARIOS[0],
                                          noise_std=0.01, seed=seed,
                                          record_indices=(0, 5, 10))
        runtime_cnn_seconds.append(time.perf_counter() - started)
        captured_gains = _pid_from_estimate(capturing.captured[300], cnn["policy"])
        gain_delta = float(np.max(np.abs(captured_gains - estimated["canonical_gains"])))
        started = time.perf_counter()
        isolated = evalkit.evaluate_profile(
            PIDRegulator(estimated["canonical_gains"]), objects, SCENARIOS[0],
            noise_std=0.01, seed=seed, record_indices=(0, 5, 10))
        batch_eval_seconds["one"].append(time.perf_counter() - started)
        trace_differences = {}
        for index in (0, 5, 10):
            legacy_trace = legacy["traces"][index]
            frozen_trace = isolated["traces"][index]
            y_delta = np.abs(legacy_trace["y"] - frozen_trace["y"])
            u_delta = np.abs(legacy_trace["u"] - frozen_trace["u"])
            trace_differences[str(index)] = {
                "max_y_difference": float(y_delta.max()),
                "max_u_difference": float(u_delta.max()),
                "first_y_difference_tick": (int(np.flatnonzero(y_delta > 1e-10)[0])
                                             if np.any(y_delta > 1e-10) else None),
                "first_u_difference_tick": (int(np.flatnonzero(u_delta > 1e-10)[0])
                                             if np.any(u_delta > 1e-10) else None),
            }
        canonical_equivalent.append({
            "settled_match": bool(np.array_equal(legacy["settled"],
                                                  isolated["settled"])),
            "max_iae_abs_difference_runtime_vs_isolated": float(np.max(np.abs(
                legacy["iae"] - isolated["iae"]))),
            "batched_cnn_settled_match": bool(np.array_equal(
                legacy["settled"], batched["canonical_cnn"]["settled"])),
            "max_iae_abs_difference_runtime_vs_batch": float(np.max(np.abs(
                legacy["iae"] - batched["canonical_cnn"]["iae"]))),
            "max_gain_abs_difference": gain_delta,
            "trajectory_differences": trace_differences,
            "frozen_matches_runtime": bool(
                np.array_equal(legacy["settled"], isolated["settled"])
                and np.allclose(legacy["iae"], isolated["iae"], rtol=1e-8, atol=1e-8)),
        })
        pi_gains = {
            f"pi_{kp:.3f}_{ki:.3f}": np.broadcast_to([kp, ki, 0.0],
                                                       (len(rows), 3)).copy()
            for kp in PI_KP_GRID for ki in PI_KI_GRID
        }
        started = time.perf_counter()
        _evaluate_many(objects, pi_gains, profile=SCENARIOS[0], noise=0.01, seed=seed)
        batch_eval_seconds["thirty"].append(time.perf_counter() - started)
        threshold_gains = {
            f"hybrid_thr_{_threshold_token(threshold)}": nls_gains.copy()
            for threshold in UNCERTAINTY_THRESHOLDS
        }
        started = time.perf_counter()
        _evaluate_many(objects, threshold_gains, profile=SCENARIOS[0],
                       noise=0.01, seed=seed)
        batch_eval_seconds["seven"].append(time.perf_counter() - started)
    mean_fit = float(np.mean(fit_seconds) / 15.0)
    fit_count_full = 2 * 500 * len(NOISES) * len(SCENARIOS)
    projected_fit = mean_fit * fit_count_full
    scale_to_full = 500.0 / 15.0
    projected_eval = (
        float(np.mean(batch_eval_seconds["five"])) * scale_to_full
        * (2 * len(NOISES) * len(SCENARIOS))
        + float(np.mean(batch_eval_seconds["thirty"])) * scale_to_full
        * (2 * len(SCENARIOS))
        + float(np.mean(batch_eval_seconds["seven"])) * scale_to_full
        * (len(NOISES) * len(SCENARIOS))
        + float(np.mean(batch_eval_seconds["one"])) * scale_to_full
        * (2 * 2 * len(SCENARIOS) + len(NOISES) * len(SCENARIOS)))
    projected_eval *= 1.20
    projected_full = projected_fit + projected_eval + 900.0
    result = {
        "task": "Part 4b smoke timing and pipeline check", "smoke": True,
        "v2_test_opened": False, "prereg_changed": False,
        "amendment_2_changed": False, "online_adaptation": False,
        "split_sample_sizes": {split: len(objects["kind"])
                                for split, objects in objects_by_split.items()},
        "nls_seconds_per_object": mean_fit,
        "projected_nls_fit_count": fit_count_full,
        "projected_nls_seconds": projected_fit,
        "batch_eval_seconds_smoke": {
            key: [float(value) for value in values]
            for key, values in batch_eval_seconds.items()},
        "canonical_runtime_eval_seconds_smoke": [float(value)
                                                  for value in runtime_cnn_seconds],
        "canonical_frozen_matches_runtime": canonical_equivalent,
        "projected_eval_conditions": {
            "five_controller_batches": 2 * len(NOISES) * len(SCENARIOS),
            "pi_grid_batches": 2 * len(SCENARIOS),
            "uncertainty_threshold_batches": len(NOISES) * len(SCENARIOS),
            "single_controller_batches": 2 * 2 * len(SCENARIOS)
            + len(NOISES) * len(SCENARIOS)},
        "projected_evaluation_seconds": projected_eval,
        "estimated_full_seconds": projected_full,
        "estimated_full_under_two_hours": projected_full < 7200,
        "elapsed_seconds": time.perf_counter() - smoke_started,
    }
    _write_json(SMOKE_PATH, result)
    print(json.dumps(_jsonable(result), ensure_ascii=False, indent=2))
    return result


def _write_progress(payload: dict) -> None:
    _write_json(PROGRESS_PATH, {**payload, "v2_test_opened": False,
                                "prereg_changed": False,
                                "amendment_2_changed": False,
                                "online_adaptation": False})


def _full_run(*, overwrite: bool = False) -> dict:
    if not PROTOCOL_PATH.exists():
        raise FileNotFoundError("write part_4b_protocol.md before running experiments")
    if RESULT_PATH.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite {RESULT_PATH}")
    if not SMOKE_PATH.exists():
        raise RuntimeError("run --smoke and inspect CPU projection first")
    smoke = json.loads(SMOKE_PATH.read_text(encoding="utf-8"))
    if not smoke.get("estimated_full_under_two_hours", False):
        raise RuntimeError("projected full run is >=2 hours; full run refused")
    started = time.perf_counter()
    train, labels, cnn = _load_cnn_and_labels()
    objects_by_split = {
        split: load_split(DATA_DIR / f"{split}.npz")
        for split in ("v2_val", "v2_valb")
    }
    reference_gains = {
        split: load_individual_reference(DATA_DIR / f"{split}_pid_reference.npz")[0]
        for split in objects_by_split
    }
    estimates_cache = {}
    all_outcomes = {}
    nls_fit_success_fraction = {}
    parameter_projection_counts = {}
    condition_count = 0
    for split_index, (split, objects) in enumerate(objects_by_split.items()):
        for noise_index, noise in enumerate(NOISES):
            for profile_index, profile in enumerate(SCENARIOS):
                seed = _condition_seed(split_index, noise_index, profile_index)
                path = _estimate_cache_path(split, noise_index, profile)
                if path.exists():
                    estimates = _load_estimates(path)
                else:
                    estimates = _estimate_condition(
                        objects, model=cnn["model"], scales=cnn["scales"],
                        target_mean=cnn["target_mean"], target_scale=cnn["target_scale"],
                        policy=cnn["policy"], profile=profile, noise=noise, seed=seed)
                    _save_estimates(path, estimates)
                estimates_cache[(split, noise_index, profile)] = estimates
                nls_fit_success_fraction.setdefault(split, []).append(
                    float(np.mean(estimates["fit_success"])))

                exact_gains = _knn_predict(train, labels, objects, k=1)
                cnn_query, cnn_projection = _project_query_to_train(
                    train, _estimate_to_object(objects, estimates["cnn_params"]))
                nls_query, nls_projection = _project_query_to_train(
                    train, _estimate_to_object(objects, estimates["nls_params"]))
                parameter_projection_counts[f"{split}|{noise:g}|{profile}"] = {
                    "cnn": cnn_projection, "nls": nls_projection}
                controller_gains = {
                    "individual_pid": reference_gains[split],
                    "canonical_cnn": cnn["regulator"],
                    "exact_teacher_knn1": exact_gains,
                    "cnn_params_knn1": _knn_predict(train, labels, cnn_query, k=1),
                    "nls_params_knn1": _knn_predict(train, labels, nls_query, k=1),
                }
                batched = _evaluate_many_cached(
                    objects, controller_gains, split=split, noise_index=noise_index,
                    profile=profile, seed=seed, noise=noise)
                for name, outcome in batched.items():
                    all_outcomes[(split, noise_index, profile, name)] = outcome
                condition_count += 1
                _write_progress({"phase": "base_controllers", "completed_conditions": condition_count,
                                 "total_conditions": 2 * len(NOISES) * len(SCENARIOS),
                                 "elapsed_seconds": time.perf_counter() - started})

    # PI selection: the full fixed grid is evaluated only on v2_val.
    pi_grid_outcomes = {}
    val_objects = objects_by_split["v2_val"]
    for noise in (0.0, 0.01):
        noise_index = NOISES.index(noise)
        for profile_index, profile in enumerate(SCENARIOS):
            seed = _condition_seed(0, noise_index, profile_index)
            gains_by_name = {}
            for kp in PI_KP_GRID:
                for ki in PI_KI_GRID:
                    name = f"pi_{kp:.3f}_{ki:.3f}"
                    gains_by_name[name] = np.broadcast_to(
                        np.asarray([kp, ki, 0.0]), (len(val_objects["kind"]), 3)).copy()
            batched = _evaluate_many_cached(
                val_objects, gains_by_name, split="v2_val", noise_index=noise_index,
                profile=profile, seed=seed, noise=noise,
                progress={"phase": "pi_grid", "noise_std": noise,
                          "profile": profile})
            for name, outcome in batched.items():
                pi_grid_outcomes[("v2_val", noise_index, profile, name)] = outcome
    pi_scores = _pi_grid_scores(val_objects, pi_grid_outcomes, split="v2_val")
    pi_selection = _select_pi_candidate(pi_scores)

    # Score the uncertainty-triggered PI fallback thresholds only on v2_val.
    threshold_outcomes = {}
    for noise_index, noise in enumerate(NOISES):
        for profile_index, profile in enumerate(SCENARIOS):
            estimates = estimates_cache[("v2_val", noise_index, profile)]
            base_gains = _knn_predict(
                train, labels,
                _estimate_to_object(val_objects, estimates["nls_params"]), k=1)
            gains_by_name = {}
            for threshold in UNCERTAINTY_THRESHOLDS:
                name = f"hybrid_thr_{_threshold_token(threshold)}"
                gains = base_gains.copy()
                fallback = ((val_objects["kind"] == "oscillatory")
                            & (estimates["uncertainty"] > threshold))
                gains[fallback] = np.asarray([pi_selection["Kp"],
                                              pi_selection["Ki"], 0.0])
                gains_by_name[name] = gains
            seed = _condition_seed(0, noise_index, profile_index)
            batched = _evaluate_many_cached(
                val_objects, gains_by_name, split="v2_val", noise_index=noise_index,
                profile=profile, seed=seed, noise=noise,
                progress={"phase": "uncertainty_thresholds", "noise_std": noise,
                          "profile": profile})
            for name, outcome in batched.items():
                threshold_outcomes[("v2_val", noise_index, profile, name)] = outcome
    uncertainty_selection = _select_uncertainty_threshold(val_objects, threshold_outcomes)
    selected_threshold = uncertainty_selection["selected_threshold"]
    selected_hybrid_name = f"hybrid_thr_{_threshold_token(selected_threshold)}"
    for key, values in threshold_outcomes.items():
        if key[3] == selected_hybrid_name:
            all_outcomes[key] = values
    # Apply the already selected PI and uncertainty threshold once to v2_valb.
    valb_objects = objects_by_split["v2_valb"]
    for split_index, split in enumerate(("v2_val", "v2_valb")):
        objects = objects_by_split[split]
        for noise_index, noise in enumerate(NOISES):
            for profile_index, profile in enumerate(SCENARIOS):
                if split == "v2_val":
                    estimate = estimates_cache[(split, noise_index, profile)]
                    pi_gains = np.broadcast_to(
                        [pi_selection["Kp"], pi_selection["Ki"], 0.0],
                        (len(objects["kind"]), 3)).copy()
                    # Preserve selected threshold outcomes already computed above.
                    for strategy, gains in (("pi_backup", pi_gains),):
                        seed = _condition_seed(split_index, noise_index, profile_index)
                        all_outcomes[(split, noise_index, profile, strategy)] = _evaluate_cached(
                            objects, strategy, PIDRegulator(gains), split=split,
                            noise_index=noise_index, profile=profile, seed=seed, noise=noise)
                else:
                    estimate = estimates_cache[(split, noise_index, profile)]
                    pi_gains = np.broadcast_to(
                        [pi_selection["Kp"], pi_selection["Ki"], 0.0],
                        (len(objects["kind"]), 3)).copy()
                    seed = _condition_seed(split_index, noise_index, profile_index)
                    pi_name = "pi_backup"
                    nls_gains = _knn_predict(
                        train, labels,
                        _estimate_to_object(objects, estimate["nls_params"]), k=1)
                    fallback = ((objects["kind"] == "oscillatory")
                                & (estimate["uncertainty"] > selected_threshold))
                    hybrid_gains = nls_gains.copy()
                    hybrid_gains[fallback] = [pi_selection["Kp"], pi_selection["Ki"], 0.0]
                    batched = _evaluate_many_cached(
                        objects, {pi_name: pi_gains,
                                  "nls_pi_fallback": hybrid_gains},
                        split=split, noise_index=noise_index, profile=profile,
                        seed=seed, noise=noise)
                    for name, outcome in batched.items():
                        all_outcomes[(split, noise_index, profile, name)] = outcome
    # Include the selected hybrid under a stable public strategy name for v2_val.
    for noise_index, noise in enumerate(NOISES):
        for profile in SCENARIOS:
            all_outcomes[("v2_val", noise_index, profile, "nls_pi_fallback")] = \
                all_outcomes[("v2_val", noise_index, profile, selected_hybrid_name)]
            all_outcomes.pop(("v2_val", noise_index, profile, selected_hybrid_name), None)

    summaries = _strategy_summaries(objects_by_split, all_outcomes)
    pi_evaluation = []
    for split_index, split in enumerate(("v2_val", "v2_valb")):
        objects = objects_by_split[split]
        osc_rows = np.flatnonzero(objects["kind"] == "oscillatory")
        for noise in (0.0, 0.01):
            noise_index = NOISES.index(noise)
            for profile_index, profile in enumerate(SCENARIOS):
                key = (split, noise_index, profile, "pi_backup")
                outcome = all_outcomes[key]
                flags = outcome["settled"][osc_rows]
                iae = outcome["iae"][osc_rows]
                ci = _cluster_mean_ci(flags[:, None], objects,
                                      seed=BOOTSTRAP_SEED + 370_000 + split_index * 1000
                                      + noise_index * 100 + profile_index,
                                      rows=osc_rows)
                failures = osc_rows[~flags]
                failure_params = {
                    "omega_n": float(np.median(objects["omega_n"][failures]))
                    if len(failures) else float("nan"),
                    "zeta": float(np.median(objects["zeta"][failures]))
                    if len(failures) else float("nan"),
                    "failure_count": int(len(failures)),
                }
                mean_iae = _mean_iae_summary(
                    outcome["iae"], objects, osc_rows,
                    seed=BOOTSTRAP_SEED + 371_000 + split_index * 1000
                    + noise_index * 100 + profile_index)
                pi_evaluation.append({
                    "split": split, "noise_std": noise, "profile": profile,
                    "stabilized_fraction": float(flags.mean()), "ci95": ci,
                    "mean_iae": mean_iae["mean_iae"],
                    "mean_iae_ci95": mean_iae["ci95"],
                    "failure_median_omega_zeta": failure_params,
                })

    calibration = _fit_calibration(objects_by_split, estimates_cache)
    elapsed = time.perf_counter() - started
    copied = _teacher_tables()
    result = {
        "task": "Part 4b: closed-loop end-to-end parameter estimation without online adaptation",
        "protocol": str(PROTOCOL_PATH.relative_to(ROOT.parent)),
        "smoke": False, "v2_test_opened": False, "prereg_changed": False,
        "amendment_2_changed": False, "online_adaptation": False,
        "seeds": {"base": SEED, "bootstrap": BOOTSTRAP_SEED,
                  "bootstrap_repeats": BOOTSTRAP_REPEATS_FIXED},
        "noise_levels": list(NOISES), "profiles": list(SCENARIOS),
        "nls_fit_success_fraction": {
            split: float(np.mean(values)) for split, values in nls_fit_success_fraction.items()},
        "parameter_projection_counts": parameter_projection_counts,
        "pi_grid": pi_scores, "pi_selection": pi_selection,
        "uncertainty_selection": uncertainty_selection,
        "summaries": summaries, "pi_evaluation": pi_evaluation,
        "uncertainty_calibration": calibration,
        "canonical_smoke_validation": json.loads(
            SMOKE_PATH.read_text(encoding="utf-8"))["canonical_frozen_matches_runtime"],
        "cnn_checkpoint": cnn["details"],
        "elapsed_seconds": elapsed,
        "elapsed_scope": "final aggregation only; full evaluation was resumed from caches; total simulation wall time not captured",
        "total_simulation_wall_time_captured": False,
        "inputs": {"train_objects": int(len(train["kind"])),
                   "validation_objects": {split: int(len(obj["kind"]))
                                          for split, obj in objects_by_split.items()},
                   "cma_label_file": str(LABELS_PATH.relative_to(ROOT.parent)),
                   "sha256": {
                       str(path.relative_to(ROOT.parent)): hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in (DATA_DIR / "v2_train.npz", DATA_DIR / "v2_val.npz",
                                    DATA_DIR / "v2_valb.npz", LABELS_PATH)}},
        "copied_part4a": copied,
    }
    _write_json(RESULT_PATH, result)
    REPORT_PATH.write_text(_build_report(result), encoding="utf-8")
    _write_progress({"phase": "complete", "state": "complete",
                     "elapsed_seconds": elapsed})
    print(json.dumps({"result": str(RESULT_PATH), "report": str(REPORT_PATH),
                      "pi": pi_selection, "uncertainty_threshold": selected_threshold,
                      "elapsed_seconds": elapsed, "v2_test_opened": False},
                     ensure_ascii=False, indent=2))
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--full", action="store_true")
    mode.add_argument("--render-report", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    if args.smoke:
        _smoke_run()
    elif args.full:
        _full_run(overwrite=args.overwrite)
    else:
        result = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
        REPORT_PATH.write_text(_build_report(result), encoding="utf-8")
        print(f"Отчёт сохранён: {REPORT_PATH}")


if __name__ == "__main__":
    main()