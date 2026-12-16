"""Оставшиеся диагностики Части 2 на validation-выборках v2."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
import warnings

import numpy as np
import torch

from step2_family import KINDS
from step4_rung0 import _predict_gains
from step5_adapt import (ADAPT_STRIDE, MAX_U, _infer_encoder, _load_policy,
                         _pid_from_estimate, _window)
from step8_final import SCENARIOS

from . import evalkit
from .baselines import (load_individual_reference, load_split,
                        load_step5c_selected_cnn)
from .evalkit import (BOOTSTRAP_REPEATS, BOOTSTRAP_SEED, DT,
                      LegacyCNNRegulator, PIDRegulator, _cluster_mean_ci,
                      _cluster_quantile_ci, evaluate_profile)
from .run_part2_gain_noise import GAIN_SCALES, NOISE_SEED, _load_cache


ROOT = Path(__file__).resolve().parent
IDEAL_DATA_DIR = ROOT.parent / "ideal" / "data"
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
REPORTS_DIR = ROOT / "reports"
PROFILE_SEEDS = {profile: NOISE_SEED + index
                 for index, profile in enumerate(SCENARIOS)}
ERROR_TICKS = (300, 400, 500, 700, 1100, 1500, 2000, 2990)
ACTIVATION_TICKS = (100, 200, 300, 400)
SENSITIVITY_SIGMAS = (0.05, 0.1, 0.2, 0.3, 0.5)
SENSITIVITY_VARIANTS = (
    ("K", "unstable"), ("K", "oscillatory"), ("K", "sign"),
    ("T", "unstable"), ("T", "sign"),
    ("omega_n", "oscillatory"), ("zeta", "oscillatory"),
    ("delay", "unstable"), ("delay", "oscillatory"), ("delay", "sign"),
)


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
        if math.isnan(number):
            return "NaN"
        if math.isinf(number):
            return "Infinity" if number > 0 else "-Infinity"
        return number
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _cache_path(name: str) -> Path:
    return RESULTS_DIR / f"part_2_diag_{name}.npz"


def _save_outcomes(path: Path, outcomes: dict, extra: dict | None = None) -> None:
    payload = {}
    for profile, metrics in outcomes.items():
        for key in ("settled", "iae", "peak_y", "cold_peak"):
            payload[f"{profile}__{key}"] = metrics[key]
    for key, value in (extra or {}).items():
        if isinstance(value, dict):
            for metric, array in value.items():
                payload[f"extra__{key}__{metric}"] = np.asarray(array)
        else:
            payload[f"extra__{key}"] = np.asarray(value)
    np.savez_compressed(path, **payload)


def _load_outcomes(path: Path) -> tuple[dict, dict]:
    outcomes = {}
    extra = {}
    with np.load(path, allow_pickle=False) as archive:
        for profile in SCENARIOS:
            if f"{profile}__settled" not in archive:
                continue
            outcomes[profile] = {"profile": profile}
            for key in ("settled", "iae", "peak_y", "cold_peak"):
                outcomes[profile][key] = archive[f"{profile}__{key}"].copy()
        for key in archive.files:
            if not key.startswith("extra__"):
                continue
            extra_key = key.removeprefix("extra__")
            if "__" in extra_key:
                profile, metric = extra_key.split("__", 1)
                extra.setdefault(profile, {})[metric] = archive[key].copy()
            else:
                extra[extra_key] = archive[key].copy()
    return outcomes, extra


def _evaluate_profiles(objects: dict, regulator, *, profiles=SCENARIOS,
                       name: str, progress: dict, total_steps: int,
                       activation_tick: int | None = None,
                       record_indices=(), plant_objects=None) -> tuple[dict, dict]:
    path = _cache_path(name)
    if path.exists():
        outcomes, extra = _load_outcomes(path)
        if all(profile in outcomes for profile in profiles):
            return outcomes, extra
    else:
        outcomes, extra = {}, {}

    original_tick = evalkit.IDENTIFICATION_TICKS
    if activation_tick is not None:
        evalkit.IDENTIFICATION_TICKS = activation_tick
    try:
        for profile in profiles:
            if profile in outcomes:
                continue
            if hasattr(regulator, "begin_episode"):
                regulator.begin_episode()
            result = evaluate_profile(
                regulator, objects, profile,
                seed=PROFILE_SEEDS[profile], record_indices=record_indices,
                plant_objects=plant_objects)
            result.pop("common_start_signature_by_kind", None)
            result.pop("traces", None)
            outcomes[profile] = result
            if hasattr(regulator, "episode_metrics"):
                extra[profile] = regulator.episode_metrics()
            _save_outcomes(path, outcomes, extra)
            progress["completed_steps"] = int(progress.get("completed_steps", 0)) + 1
            progress["last_condition"] = name
            progress["last_profile"] = profile
            progress["v2_test_opened"] = False
            progress["elapsed_seconds"] = time.perf_counter() - progress["started"]
            progress["estimated_total_steps"] = total_steps
            (RESULTS_DIR / "part_2_diagnostics_progress.json").write_text(
                json.dumps(_jsonable(progress), ensure_ascii=False, indent=2),
                encoding="utf-8")
    finally:
        evalkit.IDENTIFICATION_TICKS = original_tick
    return outcomes, extra


def _summary(objects: dict, outcomes: dict, *, seed=BOOTSTRAP_SEED) -> dict:
    profiles = [profile for profile in SCENARIOS if profile in outcomes]
    flags = np.column_stack([outcomes[profile]["settled"] for profile in profiles])
    iae = np.column_stack([outcomes[profile]["iae"] for profile in profiles])
    result = {
        "objects": int(len(objects["kind"])),
        "profiles": profiles,
        "episodes": int(flags.size),
        "stabilized_fraction": float(flags.mean()),
        "stabilized_ci95": _cluster_mean_ci(flags, seed=seed),
        "median_iae_on_stable": float(np.median(iae[flags])) if flags.any() else None,
        "median_iae_on_stable_ci95": _cluster_pooled_quantile_ci(
            iae, 0.5, seed=seed + 1, eligible=flags) if flags.any() else None,
        "by_kind": {},
    }
    for kind_index, kind in enumerate(KINDS):
        rows = np.flatnonzero(objects["kind"] == kind)
        local_flags = flags[rows]
        local_iae = iae[rows]
        result["by_kind"][kind] = {
            "objects": int(len(rows)),
            "stabilized_fraction": float(local_flags.mean()),
            "stabilized_ci95": _cluster_mean_ci(
                local_flags, seed=seed + kind_index + 10),
            "median_iae_on_stable": (
                float(np.median(local_iae[local_flags])) if local_flags.any() else None),
        }
    return result


def _true_teacher_gains(objects: dict, policy) -> np.ndarray:
    return _predict_gains(objects, np.arange(len(objects["kind"])), *policy)


def _cluster_pooled_quantile_ci(values: np.ndarray, quantile: float, *, seed: int,
                                eligible: np.ndarray | None = None) -> list[float] | None:
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    if eligible is None:
        mask = np.ones_like(values, dtype=bool)
    else:
        mask = np.asarray(eligible, dtype=bool)
        if mask.ndim == 1:
            mask = mask[:, None]
        mask = np.broadcast_to(mask, values.shape)
    if not mask.any():
        return None
    rng = np.random.default_rng(seed)
    samples = np.empty(BOOTSTRAP_REPEATS, dtype=float)
    batch_size = 128
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        for start in range(0, BOOTSTRAP_REPEATS, batch_size):
            size = min(batch_size, BOOTSTRAP_REPEATS - start)
            indices = rng.integers(0, len(values), size=(size, len(values)))
            sampled_values = values[indices].reshape(size, -1)
            sampled_mask = mask[indices].reshape(size, -1)
            selected = np.where(sampled_mask, sampled_values, np.nan)
            samples[start:start + size] = np.nanquantile(
                selected, quantile, axis=1)
    finite = samples[np.isfinite(samples)]
    if not finite.size:
        return None
    return [float(v) for v in np.quantile(finite, [0.025, 0.975])]


def _paired_iae_ratio(objects: dict, teacher: dict, individual: dict, *,
                      seed: int) -> dict:
    profiles = [profile for profile in SCENARIOS
                if profile in teacher and profile in individual]
    teacher_iae = np.column_stack([teacher[p]["iae"] for p in profiles])
    individual_iae = np.column_stack([individual[p]["iae"] for p in profiles])
    common = np.column_stack([
        teacher[p]["settled"] & individual[p]["settled"] for p in profiles
    ])

    def summarize(rows: np.ndarray, local_seed: int) -> dict:
        top = teacher_iae[rows]
        bottom = individual_iae[rows]
        mask = common[rows]
        if not mask.any():
            return {"median_iae_ratio": None, "ci95": None,
                    "common_stabilized_episodes": 0}
        estimate = float(np.median(top[mask]) / np.median(bottom[mask]))
        rng = np.random.default_rng(local_seed)
        samples = np.full(BOOTSTRAP_REPEATS, np.nan, dtype=float)
        batch_size = 128
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for start in range(0, BOOTSTRAP_REPEATS, batch_size):
                size = min(batch_size, BOOTSTRAP_REPEATS - start)
                selected = rng.integers(0, len(rows), size=(size, len(rows)))
                selected_top = top[selected].reshape(size, -1)
                selected_bottom = bottom[selected].reshape(size, -1)
                selected_mask = mask[selected].reshape(size, -1)
                numerator = np.nanmedian(np.where(selected_mask, selected_top, np.nan), axis=1)
                denominator = np.nanmedian(np.where(selected_mask, selected_bottom, np.nan), axis=1)
                valid = np.isfinite(numerator) & np.isfinite(denominator) & (denominator > 0)
                samples[start:start + size][valid] = numerator[valid] / denominator[valid]
        finite = samples[np.isfinite(samples)]
        return {
            "median_iae_ratio": estimate,
            "ci95": ([float(value) for value in np.quantile(finite, [0.025, 0.975])]
                     if finite.size else None),
            "common_stabilized_episodes": int(mask.sum()),
        }

    result = {"overall": summarize(np.arange(len(objects["kind"])), seed),
              "by_kind": {}}
    for kind_index, kind in enumerate(KINDS):
        rows = np.flatnonzero(objects["kind"] == kind)
        result["by_kind"][kind] = summarize(rows, seed + kind_index + 1)
    return result


class UpdatingCNNRegulator(LegacyCNNRegulator):
    """Step8 CNN variant that replaces gains at every adaptation stride."""

    def __init__(self, *args, object_count: int, **kwargs):
        super().__init__(*args, **kwargs)
        self.object_count = int(object_count)
        self.begin_episode()

    def begin_episode(self):
        self.jump_sum = np.zeros(self.object_count, dtype=float)
        self.jump_max = np.zeros(self.object_count, dtype=float)
        self.jump_count = np.zeros(self.object_count, dtype=np.int32)

    def reset(self, context):
        super().reset(context)

    def step(self, measurement, reference, tick):
        error = np.asarray(reference) - np.asarray(measurement)
        self.derivative = (
            self.derivative_alpha * self.derivative
            + (1.0 - self.derivative_alpha)
            * (error - self.previous_error) / DT
        )
        self.previous_error = error.copy()
        old_gains = self.pid_gains.copy()
        was_initialized = self.initialized.copy()
        if tick >= self.context.activation_tick and tick % ADAPT_STRIDE == 0:
            windows = _window(self.context.y_history, self.context.u_history, tick)
            estimate = _infer_encoder(
                self.model, windows, self.input_scales,
                self.target_mean, self.target_scale)
            self.pid_gains[:] = (
                _pid_from_estimate(estimate, self.policy) * self.gain_scale)
            self.initialized[:] = True
        self.integral += np.clip(error, -1.0e4, 1.0e4) * DT
        if was_initialized.any():
            delta_gains = self.pid_gains - old_gains
            old_command = (old_gains[:, 0] * error
                           + old_gains[:, 1] * self.integral
                           + old_gains[:, 2] * self.derivative)
            new_command = (self.pid_gains[:, 0] * error
                           + self.pid_gains[:, 1] * self.integral
                           + self.pid_gains[:, 2] * self.derivative)
            jump = np.abs(np.clip(new_command, -MAX_U, MAX_U)
                          - np.clip(old_command, -MAX_U, MAX_U))
            jump[~was_initialized] = 0.0
            rows = self.context.indices
            self.jump_sum[rows] += jump
            self.jump_max[rows] = np.maximum(self.jump_max[rows], jump)
            self.jump_count[rows] += (was_initialized & (tick % ADAPT_STRIDE == 0))
        return (self.pid_gains[:, 0] * error
                + self.pid_gains[:, 1] * self.integral
                + self.pid_gains[:, 2] * self.derivative)

    def episode_metrics(self):
        return {"jump_sum": self.jump_sum.copy(),
                "jump_max": self.jump_max.copy(),
                "jump_count": self.jump_count.copy()}


class CapturingCNNRegulator(LegacyCNNRegulator):
    """Step8-identical frozen CNN while recording estimates at selected ticks."""

    def __init__(self, *args, object_count: int, capture_ticks=ERROR_TICKS, **kwargs):
        super().__init__(*args, **kwargs)
        self.object_count = int(object_count)
        self.capture_ticks = set(capture_ticks)
        self.captured = {}

    def step(self, measurement, reference, tick):
        error = np.asarray(reference) - np.asarray(measurement)
        self.derivative = (
            self.derivative_alpha * self.derivative
            + (1.0 - self.derivative_alpha)
            * (error - self.previous_error) / DT
        )
        self.previous_error = error.copy()
        estimate = None
        if tick >= self.context.activation_tick and tick % ADAPT_STRIDE == 0:
            windows = _window(self.context.y_history, self.context.u_history, tick)
            estimate = _infer_encoder(
                self.model, windows, self.input_scales,
                self.target_mean, self.target_scale)
            fresh = ~self.initialized
            if fresh.any():
                self.pid_gains[fresh] = (
                    _pid_from_estimate(estimate[fresh], self.policy)
                    * self.gain_scale)
                self.initialized[fresh] = True
            if tick in self.capture_ticks:
                values = self.captured.setdefault(
                    tick, np.full((self.object_count, estimate.shape[1]), np.nan))
                values[self.context.indices] = estimate
        self.integral += np.clip(error, -1.0e4, 1.0e4) * DT
        return (self.pid_gains[:, 0] * error
                + self.pid_gains[:, 1] * self.integral
                + self.pid_gains[:, 2] * self.derivative)

    def episode_metrics(self):
        return {f"estimate_tick_{tick}": values.copy()
                for tick, values in self.captured.items()}


def _perturb_parameter_estimate(objects: dict, parameter: str, kind: str,
                                sigma: float, seed: int):
    mask = objects["kind"] == kind
    physical = {key: value[mask].copy() for key, value in objects.items()}
    estimate = {key: value.copy() for key, value in physical.items()}
    factors = np.exp(np.random.default_rng(seed).normal(
        0.0, sigma, size=len(physical["kind"])))
    if parameter == "K":
        estimate["K"] *= factors
    elif parameter == "delay":
        estimate["delay"] = np.rint(estimate["delay"] * factors).astype(
            estimate["delay"].dtype)
    else:
        estimate[parameter] *= factors
    return physical, estimate, factors


def _parameter_variant_batch(objects: dict, sigma: float, seed: int):
    physical_blocks = []
    estimate_blocks = []
    details = []
    for variant_index, (parameter, kind) in enumerate(SENSITIVITY_VARIANTS):
        physical, estimate, factors = _perturb_parameter_estimate(
            objects, parameter, kind, sigma, seed + variant_index)
        start = sum(len(block["kind"]) for block in physical_blocks)
        physical_blocks.append(physical)
        estimate_blocks.append(estimate)
        stop = start + len(physical["kind"])
        details.append({"kind": kind, "parameter": parameter,
                        "rows": [start, stop], "factors": factors})
    keys = physical_blocks[0].keys()
    physical_batch = {key: np.concatenate([block[key] for block in physical_blocks])
                      for key in keys}
    estimate_batch = {key: np.concatenate([block[key] for block in estimate_blocks])
                      for key in keys}
    return physical_batch, estimate_batch, details


def _summarize_sensitivity(physical: dict, outcomes: dict, details: list[dict],
                           *, sigma: float, seed: int) -> list[dict]:
    flags = outcomes["setpoint_step"]["settled"]
    iae = outcomes["setpoint_step"]["iae"]
    result = []
    for index, item in enumerate(details):
        start, stop = item["rows"]
        local_flags = flags[start:stop]
        local_iae = iae[start:stop]
        factors = item["factors"]
        result.append({
            "kind": item["kind"], "parameter": item["parameter"],
            "sigma": float(sigma), "objects": int(len(local_flags)),
            "multiplier_median": float(np.median(factors)),
            "multiplier_median_ci95": _cluster_quantile_ci(
                factors, 0.5, seed=seed + index * 3 + 1),
            "stabilized_fraction": float(local_flags.mean()),
            "stabilized_ci95": _cluster_mean_ci(
                local_flags[:, None], seed=seed + index * 3),
            "median_iae_stable": (float(np.median(local_iae[local_flags]))
                                  if local_flags.any() else None),
            "median_iae_stable_ci95": _cluster_pooled_quantile_ci(
                local_iae[:, None], 0.5, seed=seed + index * 3 + 2,
                eligible=local_flags[:, None]) if local_flags.any() else None,
        })
    return result


def _estimation_errors(objects: dict, captured: dict) -> list[dict]:
    result = []
    for tick in ERROR_TICKS:
        estimate = captured.get(tick)
        if estimate is None:
            continue
        elapsed = tick - 300
        predicted_gain = np.exp(np.clip(estimate[:, 4], -8.0, 8.0))
        true_gain = np.abs(objects["K"])
        errors = {"K_relative_error": np.abs(predicted_gain - true_gain)
                  / np.maximum(true_gain, 1e-12)}
        delay_true = objects["delay"] * DT
        delay_est = estimate[:, 8]
        errors["delay_relative_error"] = np.abs(delay_est - delay_true) / np.maximum(
            delay_true, DT)
        T_true = np.where(np.isfinite(objects["T"]), objects["T"], 1.0)
        T_est = np.exp(np.clip(estimate[:, 5], -8.0, 8.0))
        errors["T_relative_error"] = np.abs(T_est - T_true) / T_true
        omega_true = np.where(np.isfinite(objects["omega_n"]),
                              objects["omega_n"], 1.0)
        omega_est = np.exp(np.clip(estimate[:, 6], -8.0, 8.0))
        errors["omega_n_relative_error"] = np.abs(omega_est - omega_true) / omega_true
        zeta_true = np.where(np.isfinite(objects["zeta"]), objects["zeta"], 1.0)
        errors["zeta_absolute_error"] = np.abs(estimate[:, 7] - zeta_true)
        for kind_index, kind in enumerate(KINDS):
            rows = np.flatnonzero(objects["kind"] == kind)
            expected = {
                "unstable": ("K_relative_error", "T_relative_error",
                             "delay_relative_error"),
                "oscillatory": ("K_relative_error", "omega_n_relative_error",
                                "zeta_absolute_error", "delay_relative_error"),
                "sign": ("K_relative_error", "T_relative_error",
                         "delay_relative_error"),
            }[kind]
            for metric_index, metric in enumerate(expected):
                values = errors[metric][rows]
                if not np.isfinite(values).all():
                    continue
                result.append({
                    "tick": tick, "elapsed_since_enable": elapsed,
                    "kind": kind, "metric": metric, "n_objects": int(len(rows)),
                    "mean_absolute_error": float(values.mean()),
                    "mean_absolute_error_ci95": _cluster_mean_ci(
                        values[:, None], seed=BOOTSTRAP_SEED + 700
                        + tick + 10 * kind_index + metric_index),
                    "median_absolute_error": float(np.median(values)),
                })
    return result


def _jump_summary(objects: dict, extras: dict) -> dict:
    result = {"by_kind": {}}
    for kind_index, kind in enumerate(KINDS):
        rows = np.flatnonzero(objects["kind"] == kind)
        per_profile = [extras[profile] for profile in SCENARIOS if profile in extras]
        if not per_profile:
            continue
        sums = np.column_stack([item["jump_sum"][rows] for item in per_profile])
        counts = np.column_stack([item["jump_count"][rows] for item in per_profile])
        maxima = np.column_stack([item["jump_max"][rows] for item in per_profile])
        average = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
        result["by_kind"][kind] = {
            "objects": int(len(rows)),
            "mean_switch_jump": float(sums.sum() / max(1, counts.sum())),
            "mean_switch_jump_ci95": _cluster_mean_ci(
                average, seed=BOOTSTRAP_SEED + 810 + kind_index),
            "median_object_max_jump": float(np.median(maxima.max(axis=1))),
            "p95_object_max_jump": float(np.quantile(maxima.max(axis=1), 0.95)),
            "p95_object_max_jump_ci95": _cluster_quantile_ci(
                maxima.max(axis=1), 0.95,
                seed=BOOTSTRAP_SEED + 820 + kind_index),
            "switch_events_per_object": float(counts.sum() / len(rows)),
            "objects_over_0_1_jump_fraction": float(
                np.mean(np.any(maxima > 0.1, axis=1))),
            "objects_over_1_jump_fraction": float(
                np.mean(np.any(maxima > 1.0, axis=1))),
        }
    return result


def _cold_start_summary(objects: dict, outcomes: dict, activation: int,
                        *, seed: int) -> dict:
    profiles = [profile for profile in SCENARIOS if profile in outcomes]
    flags = np.column_stack([outcomes[profile]["settled"] for profile in profiles])
    cold = np.column_stack([outcomes[profile]["cold_peak"] for profile in profiles])
    return {
        "activation_tick": activation,
        "unstable_objects": int(len(objects["kind"])),
        "profiles": profiles,
        "stabilized_fraction": float(flags.mean()),
        "stabilized_ci95": _cluster_mean_ci(flags, seed=seed),
        "median_cold_peak": float(np.median(cold)),
        "median_cold_peak_ci95": _cluster_pooled_quantile_ci(
            cold, 0.5, seed=seed + 1),
        "p95_cold_peak": float(np.quantile(cold, 0.95)),
        "p95_cold_peak_ci95": _cluster_pooled_quantile_ci(
            cold, 0.95, seed=seed + 2),
    }


def _write_pid_cnn_plot(pid_results: dict, cnn_results: dict, path: Path) -> None:
    width, height = 1150, 610
    colors = {"unstable": "#c23b22", "oscillatory": "#2364aa", "sign": "#238636"}
    labels = {"unstable": "Нестабильные", "oscillatory": "Колебательные",
              "sign": "Разнознаковые"}
    x_min, x_max = min(GAIN_SCALES), max(GAIN_SCALES)
    panels = (("v2_val", 85), ("v2_valb", 620))
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
             f'height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<style>text{font-family:Arial,sans-serif;fill:#222}</style>',
             '<text x="575" y="27" text-anchor="middle" font-size="20">'
             'Частота стабилизации: масштаб индивидуального ПИД и CNN</text>',
             '<text x="575" y="49" text-anchor="middle" font-size="12">'
             'Сплошная линия — каноническая CNN; штриховая — индивидуальный PID; '
             'усы — 95% кластерный ДИ</text>']
    for split, left in panels:
        top, plot_width, plot_height = 75, 390, 400
        right, bottom = left + plot_width, top + plot_height
        parts.append(f'<text x="{left + plot_width / 2}" y="66" text-anchor="middle" '
                     f'font-size="15">{split}</text>')
        for percent in (0, 20, 40, 60, 80, 100):
            y = bottom - percent / 100.0 * plot_height
            parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{right}" '
                         f'y2="{y:.1f}" stroke="#ddd"/>')
            parts.append(f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" '
                         f'font-size="10">{percent}%</text>')
        parts.extend((f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" '
                      'stroke="#333"/>',
                      f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" '
                      'stroke="#333"/>'))
        for scale in GAIN_SCALES:
            x = left + (scale - x_min) / (x_max - x_min) * plot_width
            parts.append(f'<line x1="{x:.1f}" y1="{bottom}" x2="{x:.1f}" '
                         f'y2="{bottom + 5}" stroke="#333"/>')
            parts.append(f'<text x="{x:.1f}" y="{bottom + 18}" text-anchor="middle" '
                         f'font-size="10">{scale:g}</text>')
        for kind in KINDS:
            for variant, source, dash in (
                    ("CNN", cnn_results, ""),
                    ("PID", pid_results, ' stroke-dasharray="6,4"')):
                points = []
                for scale in GAIN_SCALES:
                    if variant == "CNN":
                        row = source[split][f"{scale:g}"]["summary"]["by_kind"][kind]
                    else:
                        row = source[split][f"{scale:g}"]["by_kind"][kind]
                    x = left + (scale - x_min) / (x_max - x_min) * plot_width
                    fraction = row["stabilized_fraction"]
                    y = bottom - fraction * plot_height
                    points.append(f"{x:.1f},{y:.1f}")
                    interval = row["stabilized_ci95"]
                    y_low = bottom - interval[0] * plot_height
                    y_high = bottom - interval[1] * plot_height
                    parts.append(f'<line x1="{x:.1f}" y1="{y_high:.1f}" '
                                 f'x2="{x:.1f}" y2="{y_low:.1f}" '
                                 f'stroke="{colors[kind]}" stroke-width="1"/>')
                    parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" '
                                 f'fill="{colors[kind]}"/>')
                parts.append(f'<polyline points="{" ".join(points)}" fill="none" '
                             f'stroke="{colors[kind]}" stroke-width="2"{dash}/>')
        parts.append(f'<text x="{left + plot_width / 2}" y="{bottom + 36}" '
                     'text-anchor="middle" font-size="12">Множитель всех '
                     'PID-усилений</text>')
    legend_y = 555
    x = 170
    for kind in KINDS:
        parts.append(f'<line x1="{x}" y1="{legend_y}" x2="{x + 25}" '
                     f'y2="{legend_y}" stroke="{colors[kind]}" stroke-width="3"/>')
        parts.append(f'<text x="{x + 30}" y="{legend_y + 4}" font-size="11">'
                     f'{labels[kind]}</text>')
        x += 165
    parts.append('<line x1="700" y1="555" x2="730" y2="555" stroke="#333" '
                 'stroke-width="2"/><text x="735" y="559" font-size="11">CNN</text>')
    parts.append('<line x1="805" y1="555" x2="835" y2="555" stroke="#333" '
                 'stroke-width="2" stroke-dasharray="6,4"/>'
                 '<text x="840" y="559" font-size="11">Индивидуальный PID</text>')
    parts.append('</svg>')
    path.write_text("\n".join(parts), encoding="utf-8")


def _format_pct(value: float | None) -> str:
    return "н/д" if value is None else f"{100 * value:.1f}%"


def _format_ci(interval, scale=100.0) -> str:
    if interval is None:
        return "н/д"
    return f"[{scale * interval[0]:.1f}; {scale * interval[1]:.1f}]"


def _decision_rows(result: dict) -> tuple[list[tuple[str, str, str]], bool]:
    teacher_gaps = [
        result["teacher_ceiling"][split]["stabilized_fraction"]
        - result["individual_nominal"][split]["stabilized_fraction"]
        for split in ("v2_val", "v2_valb")
    ]
    teacher_needs_work = float(np.mean(teacher_gaps)) < -0.03
    rows = []
    if all(gap < 0 for gap in teacher_gaps):
        teacher_observation = "На обеих validation-выборках потолок текущего учителя ниже индивидуально настроенного PID."
    elif teacher_needs_work:
        teacher_observation = "В среднем по двум validation-выборкам потолок текущего учителя ниже индивидуально настроенного PID."
    else:
        teacher_observation = "Потолок текущего учителя близок к индивидуально настроенному PID или выше него на validation-выборках."
    rows.append((
        teacher_observation,
        "Ограничение отображения «параметры → PID» и/или несовершенство имеющихся весов учителя.",
        "Часть 3 — сравнить качество обычного и робастного teacher; если потолок подтверждается, затем обучать ученика по этой цели в Части 4.",
    ))

    sensitivity_drops = []
    for split in ("v2_val", "v2_valb"):
        low_sigma = result["parameter_sensitivity"][split]["0.05"]
        high_sigma = result["parameter_sensitivity"][split]["0.5"]
        high_by_key = {(row["kind"], row["parameter"]): row
                       for row in high_sigma}
        sensitivity_drops.extend(
            high_by_key[(row["kind"], row["parameter"])]["stabilized_fraction"]
            - row["stabilized_fraction"] for row in low_sigma)
    if min(sensitivity_drops) < -1e-12:
        sensitivity_observation = "При увеличении σ хотя бы некоторые отдельные ошибки параметров ухудшают стабилизацию учителя."
        sensitivity_cause = "Запас по устойчивости недостаточен для части оценочных ошибок; задержка дополнительно квантована целыми тактами."
        sensitivity_plan = "Часть 3 — устойчивые коэффициенты с запасом; Часть 4 — проекция диапазона и осторожный режим по неопределённости."
        teacher_needs_work = True
    else:
        sensitivity_observation = "На этой сетке σ не найдено снижения стабилизации между крайними уровнями для проверенных одиночных ошибок."
        sensitivity_cause = "Для этих validation-объектов чувствительность не стала видимым ограничением в выбранном профиле."
        sensitivity_plan = "Сохранить проверку робастности в Части 3; основное усилие перенести на ошибки ученика и реализацию обновлений в Части 4."
    rows.append((sensitivity_observation, sensitivity_cause, sensitivity_plan))

    estimation_rows = result["student_estimation_error"]["v2_val"]
    estimator_trends = []
    for kind in KINDS:
        start = next((row["mean_absolute_error"] for row in estimation_rows
                      if row["kind"] == kind and row["metric"] == "K_relative_error"
                      and row["tick"] == 300), None)
        end = next((row["mean_absolute_error"] for row in estimation_rows
                    if row["kind"] == kind and row["metric"] == "K_relative_error"
                    and row["tick"] == 2990), None)
        if start is not None and end is not None:
            estimator_trends.append(end - start)
    if estimator_trends and min(estimator_trends) < 0 < max(estimator_trends):
        error_observation = "Ошибка оценки K меняется неодинаково по типам в течение эпизода."
    elif estimator_trends and max(estimator_trends) < 0:
        error_observation = "К концу эпизода ошибка оценки K ниже начальной для всех типов."
    else:
        error_observation = "К концу эпизода ошибка оценки K не снижается согласованно для всех типов."
    rows.append((
        error_observation,
        "Информативность истории и смещение обучающих траекторий зависят от типа объекта и времени.",
        "Часть 4 — A-RMA/DAgger на прогнозах ученика; Часть 5 — шумовая аугментация и регуляризация гладкости.",
    ))

    update_gaps = []
    largest_jump = 0.0
    for split in ("v2_val", "v2_valb"):
        frozen = result["frozen_vs_updated"][split]["frozen"]["by_kind"]
        updated = result["frozen_vs_updated"][split]["updated"]["by_kind"]
        jumps = result["frozen_vs_updated"][split]["gain_switch_jumps"]["by_kind"]
        update_gaps.extend(updated[kind]["stabilized_fraction"]
                            - frozen[kind]["stabilized_fraction"] for kind in KINDS)
        largest_jump = max(largest_jump, *(
            float(jumps[kind]["p95_object_max_jump"]) for kind in KINDS))
    if min(update_gaps) < 0 < max(update_gaps):
        update_observation = "Частые обновления улучшают одни типы объектов, но ухудшают другие."
    elif max(update_gaps) <= 0:
        update_observation = "Частые обновления не превзошли замороженные коэффициенты ни по одному типу на обоих split."
    elif min(update_gaps) == 0:
        update_observation = "Частые обновления не ухудшили стабилизацию, но для части типов не дали выигрыша."
    else:
        update_observation = "Частые обновления улучшили стабилизацию по типам на validation-выборках."
    rows.append((
        (f"{update_observation} Скачки выходят на границу ограничения привода."
         if largest_jump >= 2.0 * MAX_U else
         f"{update_observation} При каждом переключении измерялись скачки команды после ограничения привода."),
        "Оценка меняется по ходу эпизода, а переключение коэффициентов не компенсирует интегральную составляющую.",
        "Часть 4 — ограничить скорость лог-коэффициентов и реализовать bumpless transfer; при неопределённости замораживать или смешивать с робастным режимом.",
    ))

    cold = result["cold_start"]
    early_rate = np.mean([next(row for row in cold[split]
                               if row["activation_tick"] == 100)["stabilized_fraction"]
                          for split in ("v2_val", "v2_valb")])
    late_rate = np.mean([next(row for row in cold[split]
                              if row["activation_tick"] == 400)["stabilized_fraction"]
                         for split in ("v2_val", "v2_valb")])
    early_peak = np.mean([next(row for row in cold[split]
                               if row["activation_tick"] == 100)["p95_cold_peak"]
                          for split in ("v2_val", "v2_valb")])
    late_peak = np.mean([next(row for row in cold[split]
                              if row["activation_tick"] == 400)["p95_cold_peak"]
                         for split in ("v2_val", "v2_valb")])
    if early_rate > late_rate and early_peak < late_peak:
        cold_observation = "Раннее включение одновременно повышает долю стабилизации и уменьшает p95 холодного пика."
    elif early_rate < late_rate and early_peak > late_peak:
        cold_observation = "Более раннее включение не помогло одновременно по стабилизации и холодному пику."
    else:
        cold_observation = "Эффект раннего включения смешанный: доля стабилизации и холодный пик меняются не в одном направлении."
    rows.append((
        cold_observation,
        "Открытый участок до активации повышает риск роста выхода, но слишком раннее управление также не универсально безопасно.",
        "Часть 4 — отдельно проверить раннюю активацию и ограниченный пробный сигнал; выбирать режим по типам, не обещая универсальной гарантии.",
    ))

    pid_cnn_differences = []
    for split in ("v2_val", "v2_valb"):
        for kind in KINDS:
            pid = result["pid_gain_scale"][split]["1"]["by_kind"][kind]["stabilized_fraction"]
            cnn = result["cnn_gain_scale"][split]["1"]["summary"]["by_kind"][kind]["stabilized_fraction"]
            pid_cnn_differences.append(pid - cnn)
    if min(pid_cnn_differences) > 0:
        gain_observation = "При масштабе 1 индивидуально настроенный PID стабилизирует больше объектов во всех типах и split."
    elif max(pid_cnn_differences) < 0:
        gain_observation = "При масштабе 1 каноническая CNN стабилизирует больше объектов во всех типах и split."
    else:
        gain_observation = "При масштабе 1 преимущество PID/CNN зависит от типа объекта или validation split."
    rows.append((
        gain_observation,
        "Масштабирование PID и CNN не эквивалентны: у CNN меняются предсказанные PID-коэффициенты из исторического окна.",
        "Часть 3 — проверить цену запаса для PID-эталона; Часть 4 — безопасные пределы и плавные обновления CNN.",
    ))

    noise = json.loads((RESULTS_DIR / "part_2_gain_noise.json").read_text(
        encoding="utf-8"))["noisy_checkpoint_noise_sweep"]["results"]
    noisy_clean = noise["0"]["1"]["summary"]["stabilized_fraction"]
    noisy_2pct = noise["0.02"]["1"]["summary"]["stabilized_fraction"]
    if noisy_2pct < noisy_clean:
        noise_observation = "На предыдущем прогоне noisy-checkpoint терял стабилизацию при росте измерительного шума."
    else:
        noise_observation = "В предыдущем прогоне noisy-checkpoint не показал потери общей стабилизации на самом высоком проверенном шуме."
    rows.append((
        noise_observation,
        "Шум истории и производной измерения меняет оценку CNN; noisy-checkpoint и канонические веса ведут себя по-разному.",
        "Часть 5 — шумовая смесь, CAPS и фильтры как отдельные абляции, с проверкой на обоих validation split.",
    ))
    return rows, teacher_needs_work


def _write_report(result: dict, path: Path) -> None:
    lines = [
        "# Часть 2. Диагностика узких мест CNN-регулятора",
        "",
        "## Простыми словами",
        "",
        "На validation-выборках проверен привилегированный регулятор, который получает истинные параметры объекта, и измерено, насколько он уступает индивидуально перенастроенному PID. Затем изучено, как меняется результат, когда учитель получает ошибочные оценки параметров, и как точность CNN-оценок меняется по ходу эпизода. Отдельно сопоставлены замороженные коэффициенты с обновлением через каждые десять тактов и проверены четыре момента включения для неустойчивых объектов. В ещё одной серии масштаб всех коэффициентов индивидуального PID менялся от 0.5 до 2.0; результаты сопоставлены с ранее завершённым таким же sweep канонической CNN. На графике сопоставлены зависимости стабилизации PID и CNN от масштаба по типам объектов и validation split. Доверительные интервалы получены повторной выборкой целых объектов, а три профиля одного объекта сохранялись как общий кластер там, где прогонялись все профили. Новые модели не обучались, пороги и `PREREG.md` не менялись, `v2_test` не открывался.",
        "",
        "## Протокол и ограничения",
        "",
        "- Выборки: только `v2_val` и `v2_valb`; чистое измерение, три зарегистрированных профиля, одинаковое стартовое состояние, ограничение `|u|≤1000` из общего оценщика.",
        "- Учитель — имеющийся `ideal/data/rung0_model.npz`, вызванный с истинными параметрами через `step4_rung0._predict_gains`; дополнительное обучение на `v2_train` не требовалось.",
        "- Каноническая CNN — `adapt_encoder.npz`, `gain_scale=1.0`, `derivative_alpha=0.90`; режим заморозки соответствует исходному `step8_final.py`.",
        "- Пункт 6 Части 2 (частотные запасы перенастроенного PID: `Ms` и gain margin по типам и split) уже выполнен в [добавке к Части 2](part_2_addendum.md), раздел «Запас перенастроенного PID и сопоставление»; sweep CNN приведён там же.",
        "- Интервалы — 95%-й percentile cluster bootstrap по объектам, 10 000 повторов, фиксированные seed. Для чувствительности σ прогон использует `setpoint_step`; остальные основные сравнения используют три профиля.",
        "- Множитель ошибок параметров — `exp(N(0, σ²))`; параметры учителя изменяются в оценке, физический объект остаётся исходным. Задержка округляется до ближайшего целого такта.",
        "- Персонально перенастроенный PID в чувствительности служит номинальным эталоном. Он не перенастраивался под ошибочные оценки; для него не приписывается не измеренная здесь устойчивость к ошибке идентификации.",
        "",
        "## 1. Потолок учителя с истинными параметрами",
        "",
        "Доля стабильных эпизодов — из 1 500 (500 объектов × 3 профиля) на каждом split.",
        "",
        "| Split | Тип | Учитель, стабилизация [95% ДИ] | Индивидуальный PID, стабилизация [95% ДИ] | Медианное IAE-отношение учитель/PID на общих стабильных эпизодах [95% ДИ] |",
        "|---|---|---:|---:|---:|",
    ]
    for split in ("v2_val", "v2_valb"):
        teacher = result["teacher_ceiling"][split]
        individual = result["individual_nominal"][split]
        for kind in (*KINDS, "все"):
            if kind == "все":
                t_rate, t_ci = teacher["stabilized_fraction"], teacher["stabilized_ci95"]
                i_rate, i_ci = individual["stabilized_fraction"], individual["stabilized_ci95"]
                ratio = teacher["iae_ratio_vs_individual"]["overall"]
            else:
                t = teacher["by_kind"][kind]
                i = individual["by_kind"][kind]
                t_rate, t_ci = t["stabilized_fraction"], t["stabilized_ci95"]
                i_rate, i_ci = i["stabilized_fraction"], i["stabilized_ci95"]
                ratio = teacher["iae_ratio_vs_individual"]["by_kind"][kind]
            ratio_ci = (f"[{ratio['ci95'][0]:.3f}; {ratio['ci95'][1]:.3f}]"
                        if ratio["ci95"] is not None else "н/д")
            ratio_text = (f"{ratio['median_iae_ratio']:.3f} {ratio_ci} "
                          f"(n={ratio['common_stabilized_episodes']})"
                          if ratio["median_iae_ratio"] is not None else "н/д")
            lines.append(f"| `{split}` | `{kind}` | {_format_pct(t_rate)} "
                         f"{_format_ci(t_ci)} | {_format_pct(i_rate)} "
                         f"{_format_ci(i_ci)} | {ratio_text} |")
    lines.extend(("", "## 2. Чувствительность учителя к ошибке параметров", "",
                  "Физика validation-объекта неизменна; менялась только оценка, которую учитель преобразует в PID-коэффициенты. В каждой σ-строке один тип объекта и один параметр возмущены отдельно.",
                  ""))
    for split in ("v2_val", "v2_valb"):
        lines.extend((f"### `{split}`", "",
                      "| σ | Тип | Ошибочная оценка | Стабилизация [95% ДИ] |",
                      "|---:|---|---|---:|"))
        for sigma in SENSITIVITY_SIGMAS:
            for row in result["parameter_sensitivity"][split][f"{sigma:g}"]:
                lines.append(f"| {sigma:.2f} | `{row['kind']}` | `{row['parameter']}` | "
                             f"{_format_pct(row['stabilized_fraction'])} "
                             f"{_format_ci(row['stabilized_ci95'])} |")
        lines.append("")
    lines.extend(("## 3. Ошибка CNN-оценки по времени и типу объекта", "",
                  "Точки измерены на `setpoint_step` без шума, начиная с включения на такте 300. Ошибка выражена как средняя абсолютная относительная ошибка параметра (для ζ — абсолютная ошибка); сеть вызывается каждые 10 тактов, но эти прогнозы записывались только для диагностики и не влияли на замороженный регулятор.",
                  ""))
    for split in ("v2_val", "v2_valb"):
        lines.extend((f"### `{split}`", "",
                      "| Прошло тактов | Тип | Оцениваемый параметр | Средняя ошибка [95% ДИ] |",
                      "|---:|---|---|---:|"))
        rows = result["student_estimation_error"][split]
        for row in rows:
            if row["tick"] in (300, 500, 1100, 2990):
                label = row["metric"].replace("_relative_error", "").replace(
                    "_absolute_error", "")
                lines.append(f"| {row['elapsed_since_enable']} | `{row['kind']}` | "
                             f"`{label}` | {row['mean_absolute_error']:.3f} "
                             f"[{row['mean_absolute_error_ci95'][0]:.3f}; "
                             f"{row['mean_absolute_error_ci95'][1]:.3f}] |")
        lines.append("")
    lines.extend(("## 4. Замороженные коэффициенты и обновление каждые 10 тактов", "",
                  "Режим `freeze` — исходная CNN. `update` использует те же веса и данные, но применяет каждый прогноз; никакого сглаживания, ограничения скорости или anti-windup не добавлялось.",
                  "",
                  "| Split | Тип | Заморожено [95% ДИ] | Обновление [95% ДИ] | Средний Δu после ограничения `|u|≤1000` [95% ДИ] | p95 макс. Δu/объект [95% ДИ] |",
                  "|---|---|---:|---:|---:|---:|"))
    for split in ("v2_val", "v2_valb"):
        frozen = result["frozen_vs_updated"][split]["frozen"]
        updated = result["frozen_vs_updated"][split]["updated"]
        jumps = result["frozen_vs_updated"][split]["gain_switch_jumps"]["by_kind"]
        for kind in (*KINDS, "все"):
            if kind == "все":
                f = frozen["stabilized_fraction"], frozen["stabilized_ci95"]
                u = updated["stabilized_fraction"], updated["stabilized_ci95"]
                jump = "—"
                p95 = "—"
            else:
                frow, urow, jrow = frozen["by_kind"][kind], updated["by_kind"][kind], jumps[kind]
                f = frow["stabilized_fraction"], frow["stabilized_ci95"]
                u = urow["stabilized_fraction"], urow["stabilized_ci95"]
                jump = (f"{jrow['mean_switch_jump']:.3g} "
                        f"[{jrow['mean_switch_jump_ci95'][0]:.3g}; "
                        f"{jrow['mean_switch_jump_ci95'][1]:.3g}]")
                p95 = (f"{jrow['p95_object_max_jump']:.3g} "
                       f"[{jrow['p95_object_max_jump_ci95'][0]:.3g}; "
                       f"{jrow['p95_object_max_jump_ci95'][1]:.3g}]")
            lines.append(f"| `{split}` | `{kind}` | {_format_pct(f[0])} "
                         f"{_format_ci(f[1])} | {_format_pct(u[0])} "
                         f"{_format_ci(u[1])} | {jump} | {p95} |")
    lines.extend(("", "## 5. Влияние момента включения для неустойчивых объектов", "",
                  "На каждом значении оценщик заново формировал общее состояние ровно к заданному такту; teacher gains рассчитаны по истинным параметрам.",
                  "",
                  "| Split | Такт включения | Стабилизация [95% ДИ] | Медианный холодный пик `|y|` [95% ДИ] | p95 холодного пика [95% ДИ] |",
                  "|---|---:|---:|---:|---:|"))
    for split in ("v2_val", "v2_valb"):
        for row in result["cold_start"][split]:
            lines.append(f"| `{split}` | {row['activation_tick']} | "
                         f"{_format_pct(row['stabilized_fraction'])} "
                         f"{_format_ci(row['stabilized_ci95'])} | "
                         f"{row['median_cold_peak']:.3g} "
                         f"[{row['median_cold_peak_ci95'][0]:.3g}; "
                         f"{row['median_cold_peak_ci95'][1]:.3g}] | "
                         f"{row['p95_cold_peak']:.3g} "
                         f"[{row['p95_cold_peak_ci95'][0]:.3g}; "
                         f"{row['p95_cold_peak_ci95'][1]:.3g}] |")
    lines.extend(("", "## 6. Масштаб индивидуального PID и канонической CNN", "",
                  "Частота стабилизации показана на общем графике с разбивкой по типам и split. CNN использует уже завершённые канонические результаты из `part_2_gain_noise.json`; PID — индивидуально тюнингованные коэффициенты каждого объекта, все три коэффициента умножены на один scale.",
                  "",
                  "![Сравнение масштаба индивидуального PID и CNN](part_2_pid_cnn_gain_scale.svg)",
                  ""))
    for split in ("v2_val", "v2_valb"):
        lines.extend((f"### `{split}`", "",
                      "| Scale | Тип | Индивидуальный PID [95% ДИ] | Каноническая CNN [95% ДИ] |",
                      "|---:|---|---:|---:|"))
        for scale in GAIN_SCALES:
            for kind in KINDS:
                p = result["pid_gain_scale"][split][f"{scale:g}"]["by_kind"][kind]
                c = result["cnn_gain_scale"][split][f"{scale:g}"]["summary"]["by_kind"][kind]
                lines.append(f"| {scale:g} | `{kind}` | "
                             f"{_format_pct(p['stabilized_fraction'])} "
                             f"{_format_ci(p['stabilized_ci95'])} | "
                             f"{_format_pct(c['stabilized_fraction'])} "
                             f"{_format_ci(c['stabilized_ci95'])} |")
        lines.append("")
    decision_rows, teacher_needs_work = _decision_rows(result)
    lines.extend(("## Решающий вывод: наблюдение → причина → часть работы", "",
                  "| Наблюдение | Вероятная причина (гипотеза, не доказательство) | Что адресует |",
                  "|---|---|---|"))
    lines.extend(f"| {observation} | {cause} | {action} |"
                 for observation, cause, action in decision_rows)
    part3_text = ("Часть 3 первой: измерения показывают, что запас по качеству/устойчивости учителя требует проверки и улучшения до обучения ученика."
                  if teacher_needs_work else
                  "Часть 4 первой: существующий teacher не демонстрирует выраженного дефицита на validation; следующий измеренный риск — качество оценок и переключений. Часть 3 оставить контрольной проверкой запаса.")
    lines.extend(("",
                  "### Предлагаемый порядок Частей 3–5",
                  "",
                  f"1. {part3_text}",
                  "2. Часть 4 — A-RMA, безопасный старт, ограниченные/безударные обновления и осторожный режим; сначала проверять чистые `v2_val`/`v2_valb`.",
                  "3. Часть 5 — после фиксации чистой конфигурации добавить шум, CAPS и фильтрацию отдельными абляциями.",
                  "",
                  "## Что не удалось или вызывает сомнение",
                  "",
                  "- Диагностика чувствительности использует одиночный профиль `setpoint_step`, чтобы изолировать параметрическую ошибку; вывод о других профилях из неё напрямую не следует.",
                  "- У индивидуального PID здесь не выполнялся повторный CMA-ES на ошибочных оценках. Его валидный результат — только номинальный эталон; прогоны шума параметров характеризуют чувствительность текущего учителя.",
                  "- Частота ошибки оценки CNN измерена на одном профиле без шума; её зависимость от профиля и шума ещё предстоит проверить.",
                  "- Дискретизация задержки в целых тактах скрывает мелкие ошибки на малых задержках; результаты `delay` следует трактовать с учётом квантования.",
                  "- Это численная диагностика идеализированного семейства, а не подтверждение робастности на реальном оборудовании.",
                  "",
                  "## Воспроизводимость",
                  "",
                  "- Runner: `ideal_v2/run_part2_diagnostics.py`; результат JSON: `ideal_v2/results/part_2_diagnostics.json`.",
                  "- График сравнения: `ideal_v2/reports/part_2_pid_cnn_gain_scale.svg`; исходная CNN-кривая в `part_2_gain_scale.svg`.",
                  "- Основной запуск: `& '.venv\\Scripts\\python.exe' '-m' 'ideal_v2.run_part2_diagnostics'`.",
                  "- Smoke: `& '.venv\\Scripts\\python.exe' '-m' 'ideal_v2.run_part2_diagnostics' '--smoke'`.",
                  "- Bootstrap: 10 000 повторов, seed `20261215`; noise/profile seed: `20261715`–`20261717`.",
                  "- Файлы текущего этапа: новый runner и тест в `ideal_v2/`, расширение `ideal_v2/evalkit.py` для раздельных оценочных и физических параметров, этот отчёт, SVG и JSON с кэшами условий.",
                  f"- Время полного прогона: {result['elapsed_seconds']:.1f} с.",
                  "- `v2_test` не загружался, lock отсутствует; `PREREG.md` не изменялся.",
                  ""))
    path.write_text("\n".join(lines), encoding="utf-8")


def _load_cnn_gain_sweep() -> dict:
    data_path = RESULTS_DIR / "part_2_gain_noise.json"
    data = json.loads(data_path.read_text(encoding="utf-8"))
    return data["gain_scale_sweep"]


def _make_regulators(data_dir: Path):
    canonical, cnn_details = load_step5c_selected_cnn(data_dir)
    model = canonical.model
    policy = canonical.policy
    scales = canonical.input_scales
    target_mean = canonical.target_mean
    target_scale = canonical.target_scale
    return canonical, model, policy, scales, target_mean, target_scale, cnn_details


def _run_smoke() -> None:
    torch.set_num_threads(2)
    all_objects = load_split(DATA_DIR / "v2_val.npz")
    selected = np.concatenate([np.flatnonzero(all_objects["kind"] == kind)[:6]
                               for kind in KINDS])
    objects = {key: value[selected] for key, value in all_objects.items()}
    policy = _load_policy(IDEAL_DATA_DIR)
    true_gains = _true_teacher_gains(objects, policy)
    canonical, model, cnn_policy, scales, target_mean, target_scale, _ = \
        _make_regulators(IDEAL_DATA_DIR)
    start = time.perf_counter()
    for regulator, label in ((PIDRegulator(true_gains), "teacher"),
                              (UpdatingCNNRegulator(
                                  model, scales, target_mean, target_scale,
                                  cnn_policy, gain_scale=1.0,
                                  object_count=len(objects["kind"])), "update")):
        outcome = evaluate_profile(regulator, objects, SCENARIOS[0],
                                  seed=PROFILE_SEEDS[SCENARIOS[0]])
        if label == "teacher":
            assert outcome["settled"].shape == (len(selected),)
    physical, estimate, details = _parameter_variant_batch(objects, 0.1, 987654)
    noisy_gains = _true_teacher_gains(estimate, policy)
    sensitivity = evaluate_profile(
        PIDRegulator(noisy_gains), estimate, SCENARIOS[0],
        seed=PROFILE_SEEDS[SCENARIOS[0]], plant_objects=physical)
    elapsed = time.perf_counter() - start
    full_equivalent_rows = (
        2 * 500 * (7 * len(SCENARIOS) + len(SCENARIOS) + 1)
        + 2 * 200 * len(ACTIVATION_TICKS) * len(SCENARIOS)
        + 2 * 1700 * len(SENSITIVITY_SIGMAS)
    )
    smoke_rows = 2 * len(selected) + len(physical["kind"])
    projected = elapsed * full_equivalent_rows / smoke_rows
    print(json.dumps({
        "smoke_objects": int(len(selected)),
        "sensitivity_variants": len(details),
        "sensitivity_objects": int(len(physical["kind"])),
        "sensitivity_stabilized_fraction": float(sensitivity["settled"].mean()),
        "smoke_seconds": elapsed,
        "rough_full_seconds": projected,
        "rough_full_minutes": projected / 60,
        "v2_test_opened": False,
    }, ensure_ascii=False, indent=2))


def run() -> dict:
    torch.set_num_threads(2)
    result_path = RESULTS_DIR / "part_2_diagnostics.json"
    if result_path.exists():
        raise FileExistsError(f"refusing to overwrite {result_path}")
    started = time.perf_counter()
    progress = {"phase": "starting", "started": started, "completed_steps": 0,
                "v2_test_opened": False}
    progress_path = RESULTS_DIR / "part_2_diagnostics_progress.json"
    progress_path.write_text(json.dumps(progress, indent=2), encoding="utf-8")

    splits = {name: load_split(DATA_DIR / f"{name}.npz")
              for name in ("v2_val", "v2_valb")}
    references = {
        name: load_individual_reference(DATA_DIR / f"{name}_pid_reference.npz")[0]
        for name in splits
    }
    policy = _load_policy(IDEAL_DATA_DIR)
    canonical, model, cnn_policy, input_scales, target_mean, target_scale, cnn_details = \
        _make_regulators(IDEAL_DATA_DIR)
    cnn_scale_sweep = _load_cnn_gain_sweep()
    result = {
        "task": "Part 2 remaining diagnostics: teacher, uncertainty, update/freeze, cold start, PID/CNN gain sweep",
        "validation_splits_only": list(splits),
        "profiles": list(SCENARIOS),
        "teacher_model": "existing ideal/data/rung0_model.npz, true privileged features; no retraining",
        "teacher_gains_policy": {
            "source": str((IDEAL_DATA_DIR / "rung0_model.npz").relative_to(ROOT.parent)),
            "fit": "not performed; checkpoint already exists",
        },
        "canonical_cnn": cnn_details,
        "bootstrap": {"method": "percentile cluster bootstrap over object, 3 profiles kept together",
                      "repeats": BOOTSTRAP_REPEATS, "seed": BOOTSTRAP_SEED},
        "profile_seeds": PROFILE_SEEDS,
        "v2_test_opened": False,
        "teacher_ceiling": {},
        "individual_nominal": {},
        "parameter_sensitivity": {},
        "student_estimation_error": {},
        "frozen_vs_updated": {},
        "cold_start": {},
        "pid_gain_scale": {},
        "cnn_gain_scale": cnn_scale_sweep,
    }
    estimated_steps = 2 * (3 + 3 + len(GAIN_SCALES) * 3 + 3 + 1
                           + len(ACTIVATION_TICKS) * 3
                           + len(SENSITIVITY_SIGMAS))
    progress["phase"] = "full_validation"
    progress["estimated_total_steps"] = estimated_steps

    for split_index, (split, objects) in enumerate(splits.items()):
        count = len(objects["kind"])
        teacher_gains = _true_teacher_gains(objects, policy)
        teacher_outcomes, _ = _evaluate_profiles(
            objects, PIDRegulator(teacher_gains), name=f"teacher_{split}",
            progress=progress, total_steps=estimated_steps)
        result["teacher_ceiling"][split] = _summary(
            objects, teacher_outcomes, seed=BOOTSTRAP_SEED + split_index * 100)

        individual_outcomes, _ = _evaluate_profiles(
            objects, PIDRegulator(references[split]), name=f"individual_{split}",
            progress=progress, total_steps=estimated_steps)
        result["individual_nominal"][split] = _summary(
            objects, individual_outcomes, seed=BOOTSTRAP_SEED + split_index * 100 + 1)
        result["teacher_ceiling"][split]["iae_ratio_vs_individual"] = \
            _paired_iae_ratio(
                objects, teacher_outcomes, individual_outcomes,
                seed=BOOTSTRAP_SEED + split_index * 100 + 30)

        result["pid_gain_scale"][split] = {}
        for scale_index, gain_scale in enumerate(GAIN_SCALES):
            pid = PIDRegulator(references[split] * gain_scale)
            outcomes, _ = _evaluate_profiles(
                objects, pid, name=f"pid_gain_{split}_{gain_scale:g}".replace(".", "p"),
                progress=progress, total_steps=estimated_steps)
            result["pid_gain_scale"][split][f"{gain_scale:g}"] = _summary(
                objects, outcomes,
                seed=BOOTSTRAP_SEED + split_index * 1000 + scale_index * 10)

        frozen_path = _cache_path(f"frozen_{split}")
        if frozen_path.exists():
            frozen_outcomes, _ = _load_outcomes(frozen_path)
        else:
            gain_path = RESULTS_DIR / f"part_2_gain_noise_gain_{split}_1.npz"
            if not gain_path.exists():
                raise FileNotFoundError(f"missing prior canonical CNN cache: {gain_path}")
            frozen_outcomes, _ = _load_cache(gain_path)
            _save_outcomes(frozen_path, frozen_outcomes)
        frozen_summary = _summary(objects, frozen_outcomes,
                                  seed=BOOTSTRAP_SEED + split_index * 100 + 20)
        updated_regulator = UpdatingCNNRegulator(
            model, input_scales, target_mean, target_scale, cnn_policy,
            gain_scale=1.0, object_count=count)
        updated_outcomes, update_extras = _evaluate_profiles(
            objects, updated_regulator, name=f"updated_{split}",
            progress=progress, total_steps=estimated_steps)
        result["frozen_vs_updated"][split] = {
            "frozen": frozen_summary,
            "updated": _summary(objects, updated_outcomes,
                                seed=BOOTSTRAP_SEED + split_index * 100 + 21),
            "gain_switch_jumps": _jump_summary(objects, update_extras),
        }

        capturing = CapturingCNNRegulator(
            model, input_scales, target_mean, target_scale, cnn_policy,
            gain_scale=1.0, object_count=count)
        _, capture_extras = _evaluate_profiles(
            objects, capturing, profiles=("setpoint_step",),
            name=f"estimation_trace_{split}", progress=progress,
            total_steps=estimated_steps)
        stored_estimates = capture_extras.get("setpoint_step", {})
        capturing.captured = {
            int(key.removeprefix("estimate_tick_")): value
            for key, value in stored_estimates.items()
        }
        result["student_estimation_error"][split] = _estimation_errors(
            objects, capturing.captured)

        result["cold_start"][split] = []
        unstable = objects["kind"] == "unstable"
        unstable_objects = {key: value[unstable].copy()
                            for key, value in objects.items()}
        unstable_gains = teacher_gains[unstable]
        for tick_index, activation_tick in enumerate(ACTIVATION_TICKS):
            outcomes, _ = _evaluate_profiles(
                unstable_objects, PIDRegulator(unstable_gains),
                name=f"cold_{split}_{activation_tick}", progress=progress,
                total_steps=estimated_steps, activation_tick=activation_tick)
            result["cold_start"][split].append(_cold_start_summary(
                unstable_objects, outcomes, activation_tick,
                seed=BOOTSTRAP_SEED + split_index * 100 + tick_index * 5))

        result["parameter_sensitivity"][split] = {}
        for sigma_index, sigma in enumerate(SENSITIVITY_SIGMAS):
            physical_batch, estimate_batch, variant_details = \
                _parameter_variant_batch(
                    objects, sigma,
                    seed=412700 + split_index * 1000 + sigma_index * 20)
            perturbed_gains = _true_teacher_gains(estimate_batch, policy)
            outcomes, _ = _evaluate_profiles(
                estimate_batch, PIDRegulator(perturbed_gains),
                profiles=("setpoint_step",),
                name=f"sensitivity_{split}_{sigma:g}".replace(".", "p"),
                progress=progress, total_steps=estimated_steps,
                plant_objects=physical_batch)
            result["parameter_sensitivity"][split][f"{sigma:g}"] = \
                _summarize_sensitivity(
                    physical_batch, outcomes, variant_details, sigma=sigma,
                    seed=BOOTSTRAP_SEED + split_index * 1000 + sigma_index * 100)

    for split in splits:
        result["cnn_gain_scale"][split] = cnn_scale_sweep[split]
    result["elapsed_seconds"] = time.perf_counter() - started
    result["v2_test_opened"] = False
    result["outputs"] = {
        "report": str((REPORTS_DIR / "part_2.md").relative_to(ROOT.parent)),
        "combined_gain_plot": str((REPORTS_DIR / "part_2_pid_cnn_gain_scale.svg").relative_to(ROOT.parent)),
    }
    result_path.write_text(json.dumps(_jsonable(result), ensure_ascii=False, indent=2),
                           encoding="utf-8")
    _write_pid_cnn_plot(result["pid_gain_scale"], result["cnn_gain_scale"],
                        REPORTS_DIR / "part_2_pid_cnn_gain_scale.svg")
    _write_report(result, REPORTS_DIR / "part_2.md")
    progress.update({"phase": "complete", "elapsed_seconds": result["elapsed_seconds"],
                     "v2_test_opened": False})
    progress_path.write_text(json.dumps(_jsonable(progress), ensure_ascii=False, indent=2),
                             encoding="utf-8")
    print(json.dumps({
        "result": str(result_path),
        "report": str(REPORTS_DIR / "part_2.md"),
        "combined_gain_plot": str(REPORTS_DIR / "part_2_pid_cnn_gain_scale.svg"),
        "elapsed_seconds": result["elapsed_seconds"],
        "teacher_val": result["teacher_ceiling"]["v2_val"]["stabilized_fraction"],
        "updated_val": result["frozen_vs_updated"]["v2_val"]["updated"]["stabilized_fraction"],
        "v2_test_opened": False,
    }, ensure_ascii=False, indent=2))
    return result


def refresh_clipped_update_metrics() -> dict:
    torch.set_num_threads(2)
    result_path = RESULTS_DIR / "part_2_diagnostics.json"
    if not result_path.exists():
        raise FileNotFoundError(f"run the diagnostics first: {result_path}")
    started = time.perf_counter()
    result = json.loads(result_path.read_text(encoding="utf-8"))
    _, model, cnn_policy, input_scales, target_mean, target_scale, _ = \
        _make_regulators(IDEAL_DATA_DIR)
    progress = {"phase": "refresh_clipped_update_metrics", "started": started,
                "completed_steps": 0, "estimated_total_steps": 6,
                "v2_test_opened": False}
    for split_index, split in enumerate(("v2_val", "v2_valb")):
        objects = load_split(DATA_DIR / f"{split}.npz")
        teacher_outcomes, _ = _load_outcomes(_cache_path(f"teacher_{split}"))
        individual_outcomes, _ = _load_outcomes(_cache_path(f"individual_{split}"))
        result["teacher_ceiling"][split]["iae_ratio_vs_individual"] = \
            _paired_iae_ratio(
                objects, teacher_outcomes, individual_outcomes,
                seed=BOOTSTRAP_SEED + split_index * 100 + 30)
        regulator = UpdatingCNNRegulator(
            model, input_scales, target_mean, target_scale, cnn_policy,
            gain_scale=1.0, object_count=len(objects["kind"]))
        outcomes, extras = _evaluate_profiles(
            objects, regulator, name=f"updated_clipped_{split}",
            progress=progress, total_steps=6)
        result["frozen_vs_updated"][split]["updated"] = _summary(
            objects, outcomes,
            seed=BOOTSTRAP_SEED + split_index * 100 + 21)
        result["frozen_vs_updated"][split]["gain_switch_jumps"] = \
            _jump_summary(objects, extras)
    refresh_elapsed = time.perf_counter() - started
    previous_refresh_elapsed = float(
        result.get("update_jump_refresh_elapsed_seconds", 0.0))
    base_run_elapsed = float(result.get(
        "base_run_elapsed_seconds", result.get("elapsed_seconds", 0.0)))
    result["base_run_elapsed_seconds"] = base_run_elapsed
    result["update_jump_metric"] = (
        "difference between old/new PID commands after clipping each to [-MAX_U, MAX_U]"
    )
    result["update_jump_refresh_elapsed_seconds"] = max(
        previous_refresh_elapsed, refresh_elapsed)
    result["elapsed_seconds"] = (base_run_elapsed
                                  + result["update_jump_refresh_elapsed_seconds"])
    result_path.write_text(json.dumps(_jsonable(result), ensure_ascii=False, indent=2),
                           encoding="utf-8")
    _write_pid_cnn_plot(result["pid_gain_scale"], result["cnn_gain_scale"],
                        REPORTS_DIR / "part_2_pid_cnn_gain_scale.svg")
    _write_report(result, REPORTS_DIR / "part_2.md")
    print(json.dumps({
        "result": str(result_path),
        "report": str(REPORTS_DIR / "part_2.md"),
        "refresh_elapsed_seconds": result["update_jump_refresh_elapsed_seconds"],
        "v2_val_updated_stabilized": result["frozen_vs_updated"]["v2_val"]["updated"]["stabilized_fraction"],
        "v2_test_opened": False,
    }, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--refresh-clipped-jumps", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        _run_smoke()
    elif args.refresh_clipped_jumps:
        refresh_clipped_update_metrics()
    else:
        run()