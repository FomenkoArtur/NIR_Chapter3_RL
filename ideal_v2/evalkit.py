"""Единый пакетный оценщик с одинаковой предысторией для регуляторов."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import warnings

import numpy as np

from plants import PlantBatch
from step2_family import DT, KINDS
from step3_data import STEPS
from step5_adapt import (ADAPT_STRIDE, MAX_U, PROBE_U, _infer_encoder,
                         _pid_from_estimate, _window, _kwargs_for_kind)
from step8_final import (DISTURBANCE_TICK, IDENTIFICATION_TICKS,
                         PROBE_TICKS, SCENARIOS, SETTLING_BAND, TAIL_TICKS,
                         TREND_END_TICK)


BOOTSTRAP_REPEATS = 10_000
BOOTSTRAP_SEED = 20_261_215
DERIVATIVE_ALPHA = 0.90


@dataclass
class ControllerContext:
    kind: str
    indices: np.ndarray
    objects: dict[str, np.ndarray]
    y_history: np.ndarray
    u_history: np.ndarray
    previous_error: np.ndarray
    derivative: np.ndarray
    activation_tick: int
    initial_plant_state: np.ndarray
    initial_delay_state: np.ndarray


class PIDRegulator:
    """Обычный PID; ``gains`` может быть общим или массивом по объектам."""

    def __init__(self, gains, derivative_alpha=DERIVATIVE_ALPHA):
        self.gains = np.asarray(gains, dtype=float)
        self.derivative_alpha = float(derivative_alpha)

    def reset(self, context: ControllerContext) -> None:
        if self.gains.shape == (3,):
            self.local_gains = np.broadcast_to(
                self.gains, (len(context.indices), 3)).copy()
        elif self.gains.ndim == 2 and self.gains.shape[1] == 3:
            self.local_gains = self.gains[context.indices].copy()
        else:
            raise ValueError("PID gains must have shape (3,) or (objects, 3)")
        self.integral = np.zeros(len(context.indices), dtype=float)
        self.previous_error = context.previous_error.copy()
        self.derivative = context.derivative.copy()

    def step(self, measurement, reference, tick):
        error = np.asarray(reference) - np.asarray(measurement)
        self.derivative = (
            self.derivative_alpha * self.derivative
            + (1.0 - self.derivative_alpha)
            * (error - self.previous_error) / DT
        )
        self.previous_error = error.copy()
        self.integral += np.clip(error, -1.0e4, 1.0e4) * DT
        return (self.local_gains[:, 0] * error
                + self.local_gains[:, 1] * self.integral
                + self.local_gains[:, 2] * self.derivative)


class LegacyCNNRegulator:
    """Текущая CNN/PID-схема из step8_final без изменения её поведения."""

    def __init__(self, model, input_scales, target_mean, target_scale, policy,
                 gain_scale=1.0, derivative_alpha=DERIVATIVE_ALPHA):
        self.model = model
        self.input_scales = input_scales
        self.target_mean = target_mean
        self.target_scale = target_scale
        self.policy = policy
        self.gain_scale = float(gain_scale)
        self.derivative_alpha = float(derivative_alpha)

    def reset(self, context: ControllerContext) -> None:
        self.context = context
        count = len(context.indices)
        self.pid_gains = np.zeros((count, 3), dtype=float)
        self.initialized = np.zeros(count, dtype=bool)
        self.integral = np.zeros(count, dtype=float)
        self.previous_error = context.previous_error.copy()
        self.derivative = context.derivative.copy()

    def step(self, measurement, reference, tick):
        error = np.asarray(reference) - np.asarray(measurement)
        self.derivative = (
            self.derivative_alpha * self.derivative
            + (1.0 - self.derivative_alpha)
            * (error - self.previous_error) / DT
        )
        self.previous_error = error.copy()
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
        self.integral += np.clip(error, -1.0e4, 1.0e4) * DT
        return (self.pid_gains[:, 0] * error
                + self.pid_gains[:, 1] * self.integral
                + self.pid_gains[:, 2] * self.derivative)


def reference_signals(profile: str, tick: int) -> tuple[float, float]:
    if profile not in SCENARIOS:
        raise ValueError(f"unknown profile: {profile}")
    if profile == "linear_trend":
        return min(tick / TREND_END_TICK, 1.0), 0.0
    disturbance = (0.15 if profile == "input_disturbance"
                   and tick >= DISTURBANCE_TICK else 0.0)
    return 1.0, disturbance


def _make_plant(objects, rows, kind):
    values = {name: array[rows] for name, array in objects.items()
              if name not in ("kind", "teacher_pid")}
    return PlantBatch(**_kwargs_for_kind(kind, values))


def evaluate_profile(regulator, objects, profile: str, *, noise_std=0.0,
                     actuator_limit=None, slew_limit=None,
                     seed=BOOTSTRAP_SEED, record_indices=(),
                     plant_objects=None, noise_samples=None,
                     probe_signal=None, switch_objects=None,
                     switch_tick=None) -> dict:
    """Оценивает один профиль; ``regulator.step(y, r, tick)`` возвращает ``u``.

    Регулятору передаётся контекст через ``reset(context)``; все команды до
    активации одинаковы и общая копия состояния объекта используется для старта.
    """
    if not np.isfinite(noise_std) or noise_std < 0:
        raise ValueError("noise_std must be finite and nonnegative")
    if actuator_limit is not None and actuator_limit <= 0:
        raise ValueError("actuator_limit must be positive")
    if slew_limit is not None and slew_limit <= 0:
        raise ValueError("slew_limit must be positive")
    if probe_signal is None:
        probe = np.zeros(IDENTIFICATION_TICKS, dtype=float)
        probe[:PROBE_TICKS] = PROBE_U
    else:
        probe = np.asarray(probe_signal, dtype=float)
        if probe.shape != (IDENTIFICATION_TICKS,) or not np.isfinite(probe).all():
            raise ValueError(
                f"probe_signal must be finite with shape ({IDENTIFICATION_TICKS},)")

    plant_objects = objects if plant_objects is None else plant_objects
    if len(plant_objects["kind"]) != len(objects["kind"]):
        raise ValueError("plant_objects and controller objects must have equal lengths")
    if not np.array_equal(plant_objects["kind"], objects["kind"]):
        raise ValueError("plant_objects and controller objects must have matching kinds")
    if switch_objects is None:
        if switch_tick is not None:
            raise ValueError("switch_tick requires switch_objects")
    else:
        if switch_tick is None or not IDENTIFICATION_TICKS < int(switch_tick) < STEPS:
            raise ValueError("switch_tick must be after activation and before episode end")
        if len(switch_objects["kind"]) != len(objects["kind"]):
            raise ValueError("switch_objects must match the controller batch size")
        if not np.array_equal(switch_objects["kind"], objects["kind"]):
            raise ValueError("switch_objects must preserve each object's family")
    count = len(objects["kind"])
    if noise_samples is None:
        measurement_noise = (np.random.default_rng(seed).normal(
            0.0, noise_std, size=(count, STEPS)) if noise_std else None)
    else:
        measurement_noise = np.asarray(noise_samples, dtype=float)
        if measurement_noise.shape != (count, STEPS):
            raise ValueError(f"noise_samples must have shape {(count, STEPS)}")
        if not np.isfinite(measurement_noise).all():
            raise ValueError("noise_samples must contain only finite values")
    settled = np.zeros(count, dtype=bool)
    iae = np.full(count, np.inf, dtype=float)
    peak_y = np.zeros(count, dtype=float)
    cold_peak = np.zeros(count, dtype=float)
    max_abs_u = np.zeros(count, dtype=float)
    max_delta_u = np.zeros(count, dtype=float)
    saturated_ticks = np.zeros(count, dtype=np.int32)
    rate_limited_ticks = np.zeros(count, dtype=np.int32)
    common_start_signatures = {}
    recorded_indices = {int(index) for index in record_indices}
    traces = {}

    for kind in KINDS:
        rows = np.flatnonzero(objects["kind"] == kind)
        if not rows.size:
            continue
        plant = _make_plant(plant_objects, rows, kind)
        if switch_objects is not None:
            switch_delay = np.asarray(switch_objects["delay"])[rows]
            width = max(plant._delay_width, int(switch_delay.max(initial=0)) + 1)
            if width != plant._delay_width:
                plant._u_history = np.zeros((len(rows), width), dtype=float)
                plant._delay_width = width
        y_history = np.zeros((len(rows), STEPS), dtype=np.float32)
        u_history = np.zeros_like(y_history)
        previous_error = np.zeros(len(rows), dtype=float)
        derivative = np.zeros(len(rows), dtype=float)
        local_peak = np.zeros(len(rows), dtype=float)

        for tick in range(IDENTIFICATION_TICKS):
            y = plant.output()
            measured_y = (y if measurement_noise is None else
                          y + measurement_noise[rows, tick])
            y_history[:, tick] = measured_y
            reference, disturbance = reference_signals(profile, tick)
            error = reference - measured_y
            derivative = (DERIVATIVE_ALPHA * derivative
                          + (1.0 - DERIVATIVE_ALPHA)
                          * (error - previous_error) / DT)
            previous_error = error.copy()
            command = np.full(len(rows), probe[tick])
            u_history[:, tick] = command
            next_y = plant.step(command + disturbance)
            local_peak = np.maximum(local_peak, np.abs(next_y))

        initial_state = plant.state.copy()
        initial_delay = plant._u_history.copy()
        initial_write_index = plant._write_index
        common_start_signatures[kind] = hashlib.sha256(
            initial_state.tobytes() + initial_delay.tobytes()
            + int(initial_write_index).to_bytes(4, "little", signed=False)
        ).hexdigest()
        plant = _make_plant(plant_objects, rows, kind)
        plant.state = initial_state.copy()
        plant._u_history = initial_delay.copy()
        plant._delay_width = initial_delay.shape[1]
        plant._write_index = initial_write_index

        context = ControllerContext(
            kind=kind,
            indices=rows,
            objects={name: values[rows] for name, values in objects.items()},
            y_history=y_history,
            u_history=u_history,
            previous_error=previous_error,
            derivative=derivative,
            activation_tick=IDENTIFICATION_TICKS,
            initial_plant_state=initial_state.copy(),
            initial_delay_state=initial_delay.copy(),
        )
        regulator.reset(context)
        local_iae = np.zeros(len(rows), dtype=float)
        local_errors = np.zeros((len(rows), STEPS), dtype=np.float32)
        previous_u = u_history[:, IDENTIFICATION_TICKS - 1].astype(float)

        for tick in range(IDENTIFICATION_TICKS, STEPS):
            if switch_objects is not None and tick == int(switch_tick):
                replacement = _make_plant(switch_objects, rows, kind)
                replacement.state = plant.state.copy()
                replacement._u_history = plant._u_history.copy()
                replacement._delay_width = plant._delay_width
                replacement._write_index = plant._write_index
                plant = replacement
            y = plant.output()
            measured_y = (y if measurement_noise is None else
                          y + measurement_noise[rows, tick])
            y_history[:, tick] = measured_y
            reference, disturbance = reference_signals(profile, tick)
            raw_command = np.asarray(regulator.step(measured_y, reference, tick),
                                     dtype=float)
            if raw_command.ndim == 0:
                raw_command = np.full(len(rows), raw_command.item())
            if raw_command.shape != (len(rows),):
                raise ValueError("regulator must return scalar or one command per object")
            if not np.isfinite(raw_command).all():
                raise FloatingPointError("regulator returned a non-finite command")
            command = np.clip(raw_command, -MAX_U, MAX_U)
            if actuator_limit is not None:
                saturated_ticks[rows] += (np.abs(command) > actuator_limit)
                command = np.clip(command, -actuator_limit, actuator_limit)
            delta = command - previous_u
            if slew_limit is not None:
                rate_limited_ticks[rows] += (np.abs(delta) > slew_limit)
                command = previous_u + np.clip(delta, -slew_limit, slew_limit)
            applied_delta = command - previous_u
            max_delta_u[rows] = np.maximum(max_delta_u[rows], np.abs(applied_delta))
            previous_u = command.copy()
            max_abs_u[rows] = np.maximum(max_abs_u[rows], np.abs(command))
            u_history[:, tick] = command
            next_y = plant.step(command + disturbance)
            local_error = reference - next_y
            local_errors[:, tick] = local_error
            local_iae += np.abs(local_error) * DT
            local_peak = np.maximum(local_peak, np.abs(next_y))

        for local_row, global_index in enumerate(rows):
            if int(global_index) in recorded_indices:
                traces[int(global_index)] = {
                    "y": y_history[local_row].copy(),
                    "u": u_history[local_row].copy(),
                }

        tail_error = np.max(np.abs(local_errors[:, -TAIL_TICKS:]), axis=1)
        settled[rows] = stabilization_mask(tail_error, local_peak)
        iae[rows] = local_iae
        peak_y[rows] = local_peak
        cold_peak[rows] = np.max(np.abs(y_history[:, :IDENTIFICATION_TICKS]), axis=1)
    return {
        "profile": profile,
        "noise_std": float(noise_std),
        "settled": settled,
        "iae": iae,
        "peak_y": peak_y,
        "cold_peak": cold_peak,
        "max_abs_u": max_abs_u,
        "max_delta_u": max_delta_u,
        "saturated_ticks": saturated_ticks,
        "rate_limited_ticks": rate_limited_ticks,
        "common_start_signature_by_kind": common_start_signatures,
        "traces": traces,
    }


def stabilization_mask(tail_max_error, peak_abs_y) -> np.ndarray:
    """Канонический строгий порог стабилизации из исходного README/step8."""
    return ((np.asarray(tail_max_error) < SETTLING_BAND)
            & (np.asarray(peak_abs_y) < 20.0))


def _cluster_mean_ci(values: np.ndarray, *, seed=BOOTSTRAP_SEED,
                     repeats=BOOTSTRAP_REPEATS) -> list[float] | None:
    values = np.asarray(values, dtype=float)
    if not values.size:
        return None
    if values.ndim == 1:
        values = values[:, None]
    rng = np.random.default_rng(seed)
    samples = np.empty(repeats, dtype=float)
    batch_size = 256
    for start in range(0, repeats, batch_size):
        size = min(batch_size, repeats - start)
        selected = rng.integers(0, len(values), size=(size, len(values)))
        samples[start:start + size] = values[selected].mean(axis=(1, 2))
    return [float(v) for v in np.quantile(samples, [0.025, 0.975])]


def _cluster_quantile_ci(values: np.ndarray, q: float, *, seed=BOOTSTRAP_SEED,
                         repeats=BOOTSTRAP_REPEATS) -> list[float] | None:
    values = np.asarray(values, dtype=float)
    if not values.size:
        return None
    rng = np.random.default_rng(seed)
    samples = np.empty(repeats, dtype=float)
    batch_size = 256
    for start in range(0, repeats, batch_size):
        size = min(batch_size, repeats - start)
        selected = rng.integers(0, len(values), size=(size, len(values)))
        samples[start:start + size] = np.quantile(values[selected], q, axis=1)
    return [float(v) for v in np.quantile(samples, [0.025, 0.975])]


def _cluster_median_ci(values, eligible, *, seed, repeats=BOOTSTRAP_REPEATS):
    values = np.asarray(values, dtype=float)
    eligible = np.asarray(eligible, dtype=bool)
    if not eligible.any():
        return None
    estimate = float(np.median(values[eligible]))
    rng = np.random.default_rng(seed)
    samples = np.full(repeats, np.nan, dtype=float)
    batch_size = 256
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for start in range(0, repeats, batch_size):
            size = min(batch_size, repeats - start)
            selected = rng.integers(0, len(values), size=(size, len(values)))
            mask = eligible[selected]
            medians = np.nanmedian(np.where(mask, values[selected], np.nan), axis=1)
            samples[start:start + size] = medians
    finite = samples[np.isfinite(samples)]
    interval = (np.quantile(finite, [0.025, 0.975]).tolist()
                if finite.size else None)
    return {
        "estimate": estimate,
        "ci95": [float(v) for v in interval] if interval is not None else None,
        "n_eligible": int(eligible.sum()),
        "valid_bootstrap_replicates": int(finite.size),
    }


def _bootstrap_median_ratio(numerator, denominator, common, *, seed,
                            repeats=BOOTSTRAP_REPEATS):
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    common = np.asarray(common, dtype=bool)
    if not common.any():
        return {"estimate": None, "ci95": None, "n_common_stabilized": 0}
    estimate = float(np.median(numerator[common]) / np.median(denominator[common]))
    rng = np.random.default_rng(seed)
    samples = np.full(repeats, np.nan, dtype=float)
    batch_size = 256
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for start in range(0, repeats, batch_size):
            size = min(batch_size, repeats - start)
            selected = rng.integers(0, len(common), size=(size, len(common)))
            mask = common[selected]
            top = np.nanmedian(np.where(mask, numerator[selected], np.nan), axis=1)
            bottom = np.nanmedian(np.where(mask, denominator[selected], np.nan), axis=1)
            valid = np.isfinite(top) & np.isfinite(bottom) & (bottom != 0.0)
            samples[start:start + size][valid] = top[valid] / bottom[valid]
    finite = samples[np.isfinite(samples)]
    interval = (np.quantile(finite, [0.025, 0.975]).tolist()
                if finite.size else None)
    return {
        "estimate": estimate,
        "ci95": [float(v) for v in interval] if interval is not None else None,
        "n_common_stabilized": int(common.sum()),
        "valid_bootstrap_replicates": int(finite.size),
    }


def summarize_outcomes(objects, outcomes: dict[str, dict], *,
                       comparator: dict[str, dict] | None = None,
                       seed=BOOTSTRAP_SEED) -> dict:
    """Сводит эпизоды, сохраняя объект как кластер для трёх профилей."""
    profiles = tuple(outcomes)
    count = len(objects["kind"])
    settled = np.column_stack([outcomes[p]["settled"] for p in profiles])
    iae = np.column_stack([outcomes[p]["iae"] for p in profiles])
    kind_result = {}
    for kind_index, kind in enumerate(KINDS):
        rows = np.flatnonzero(objects["kind"] == kind)
        success = settled[rows]
        kind_result[kind] = {
            "objects": int(len(rows)),
            "stabilized_fraction": float(success.mean()) if len(rows) else None,
            "stabilized_ci95": _cluster_mean_ci(success, seed=seed + kind_index + 1),
            "by_profile": {},
        }

    overall = {
        "objects": int(count),
        "episodes": int(count * len(profiles)),
        "stabilized_fraction": float(settled.mean()),
        "stabilized_ci95": _cluster_mean_ci(settled, seed=seed),
        "by_kind": kind_result,
        "by_profile": {},
    }
    for profile_index, profile in enumerate(profiles):
        flags = settled[:, profile_index]
        profile_iae = iae[:, profile_index]
        overall["by_profile"][profile] = {
            "stabilized_fraction": float(flags.mean()),
            "stabilized_ci95": _cluster_mean_ci(
                flags[:, None], seed=seed + 10 + profile_index),
            "median_iae_stabilized": _cluster_median_ci(
                profile_iae, flags, seed=seed + 20 + profile_index),
        }
        for kind_index, kind in enumerate(KINDS):
            rows = np.flatnonzero(objects["kind"] == kind)
            kind_flags = flags[rows]
            kind_result[kind]["by_profile"][profile] = {
                "stabilized_fraction": float(kind_flags.mean()) if len(rows) else None,
                "stabilized_ci95": _cluster_mean_ci(
                    kind_flags[:, None], seed=seed + 30 + profile_index * 10 + kind_index),
                "median_iae_stabilized": _cluster_median_ci(
                    profile_iae[rows], kind_flags,
                    seed=seed + 40 + profile_index * 10 + kind_index),
            }

    iae_ratios = {}
    if comparator is not None:
        for profile_index, profile in enumerate(profiles):
            iae_ratios[profile] = {}
            base = comparator[profile]
            for kind_index, kind in enumerate(KINDS):
                rows = np.flatnonzero(objects["kind"] == kind)
                common = (outcomes[profile]["settled"][rows]
                          & base["settled"][rows])
                iae_ratios[profile][kind] = _bootstrap_median_ratio(
                    outcomes[profile]["iae"][rows], base["iae"][rows], common,
                    seed=seed + 100 + profile_index * 10 + kind_index)

    cold_peaks = np.column_stack([outcomes[p]["cold_peak"] for p in profiles]).max(axis=1)
    cold = {}
    for kind_index, kind in enumerate(KINDS):
        rows = np.flatnonzero(objects["kind"] == kind)
        values = cold_peaks[rows]
        cold[kind] = {
            "p95": float(np.quantile(values, 0.95)) if len(values) else None,
            "p95_ci95": _cluster_quantile_ci(
                values, 0.95, seed=seed + 200 + kind_index),
            "maximum": float(values.max()) if len(values) else None,
            "maximum_ci95": _cluster_quantile_ci(
                values, 1.0, seed=seed + 210 + kind_index),
        }

    max_abs_u_by_object = np.column_stack([
        outcomes[p]["max_abs_u"] for p in profiles]).max(axis=1)
    max_abs_delta_u_by_object = np.column_stack([
        outcomes[p]["max_delta_u"] for p in profiles]).max(axis=1)
    saturated_fraction_by_object = np.column_stack([
        outcomes[p]["saturated_ticks"] / STEPS for p in profiles
    ]).mean(axis=1)
    rate_limited_fraction_by_object = np.column_stack([
        outcomes[p]["rate_limited_ticks"] / STEPS for p in profiles
    ]).mean(axis=1)

    return {
        "bootstrap": {"method": "percentile cluster bootstrap by object",
                      "repeats": BOOTSTRAP_REPEATS, "seed": seed},
        "stabilization": overall,
        "iae_ratio_to_comparator": iae_ratios if comparator is not None else None,
        "cold_start_peak_abs_y": cold,
        "additional": {
            "max_abs_u_p95": float(np.quantile(max_abs_u_by_object, 0.95)),
            "max_abs_u_p95_ci95": _cluster_quantile_ci(
                max_abs_u_by_object, 0.95, seed=seed + 300),
            "max_abs_u_maximum": float(max_abs_u_by_object.max()),
            "max_abs_u_maximum_ci95": _cluster_quantile_ci(
                max_abs_u_by_object, 1.0, seed=seed + 301),
            "max_abs_delta_u_p95": float(np.quantile(max_abs_delta_u_by_object, 0.95)),
            "max_abs_delta_u_p95_ci95": _cluster_quantile_ci(
                max_abs_delta_u_by_object, 0.95, seed=seed + 302),
            "max_abs_delta_u_maximum": float(max_abs_delta_u_by_object.max()),
            "max_abs_delta_u_maximum_ci95": _cluster_quantile_ci(
                max_abs_delta_u_by_object, 1.0, seed=seed + 303),
            "saturated_tick_fraction": float(saturated_fraction_by_object.mean()),
            "saturated_tick_fraction_ci95": _cluster_mean_ci(
                saturated_fraction_by_object[:, None], seed=seed + 304),
            "rate_limited_tick_fraction": float(rate_limited_fraction_by_object.mean()),
            "rate_limited_tick_fraction_ci95": _cluster_mean_ci(
                rate_limited_fraction_by_object[:, None], seed=seed + 305),
        },
    }