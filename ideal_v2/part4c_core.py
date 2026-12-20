"""Математические утилиты диагностики идентификации для Части 4в."""

from __future__ import annotations

import numpy as np

PARAMETERS_BY_KIND = {
    "unstable": ("K", "T", "theta"),
    "oscillatory": ("K", "omega_n", "zeta", "theta"),
    "sign": ("K", "T", "theta"),
}


def probe_candidates(current_amplitude: float = 0.08,
                     seed: int = 41_207_001) -> list[dict]:
    """Возвращает фиксированные 12 импульсных, 9 ПСП и 9 ступенчатых проб."""
    amplitudes = (current_amplitude, current_amplitude * 2.5,
                  current_amplitude * 5.0)
    candidates = []
    horizon = 300
    for amplitude_index, amplitude in enumerate(amplitudes):
        for duration in (5, 20, 50, 100):
            signal = np.zeros(horizon, dtype=float)
            signal[:duration] = amplitude
            candidates.append({
                "name": f"pulse_a{amplitude_index + 1}_l{duration}",
                "family": "pulse", "amplitude": amplitude,
                "duration": duration, "signal": signal,
            })
    for amplitude_index, amplitude in enumerate(amplitudes):
        for duration in (20, 50, 100):
            rng = np.random.default_rng(seed + amplitude_index * 100 + duration)
            bits = rng.integers(0, 2, size=duration, dtype=np.int8) * 2 - 1
            if duration % 2 == 0 and int(bits.sum()) != 0:
                bits[-1] = -bits[-1]
            signal = np.zeros(horizon, dtype=float)
            signal[:duration] = amplitude * bits
            candidates.append({
                "name": f"prbs_a{amplitude_index + 1}_l{duration}",
                "family": "prbs", "amplitude": amplitude,
                "duration": duration, "signal": signal,
            })
    for amplitude_index, amplitude in enumerate(amplitudes):
        for duration in (20, 50, 100):
            signal = np.zeros(horizon, dtype=float)
            edges = np.linspace(0, duration, 5, dtype=int)
            levels = np.asarray([-amplitude, -amplitude / 3.0,
                                 amplitude / 3.0, amplitude])
            for index, level in enumerate(levels):
                signal[edges[index]:edges[index + 1]] = level
            candidates.append({
                "name": f"stairs_a{amplitude_index + 1}_l{duration}",
                "family": "stairs", "amplitude": amplitude,
                "duration": duration, "signal": signal,
            })
    return candidates


def physical_groups(objects: dict, rows: np.ndarray | None = None) -> list[np.ndarray]:
    if rows is None:
        rows = np.arange(len(objects["kind"]), dtype=np.int64)
    groups: dict[tuple, list[int]] = {}
    for row in np.asarray(rows, dtype=np.int64):
        kind = str(objects["kind"][row])
        fields = ("K", "T", "omega_n", "zeta")
        vals = tuple(None if not np.isfinite(objects[field][row]) else
                     round(float(objects[field][row]), 9) for field in fields)
        key = (kind, *vals, int(objects["delay"][row]))
        groups.setdefault(key, []).append(int(row))
    return [np.asarray(group, dtype=np.int64) for group in groups.values()]


def _clustered_values(values: np.ndarray, objects: dict,
                      rows: np.ndarray | None = None) -> np.ndarray:
    values = np.asarray(values, dtype=float).reshape(-1)
    if rows is None:
        rows = np.arange(len(objects["kind"]), dtype=np.int64)
    rows = np.asarray(rows, dtype=np.int64)
    local = {int(row): index for index, row in enumerate(rows)}
    result = []
    for group in physical_groups(objects, rows):
        indices = np.asarray([local[int(row)] for row in group], dtype=np.int64)
        local_values = values[indices]
        result.append(float(np.mean(local_values))
                      if np.isfinite(local_values).all() else float("inf"))
    return np.asarray(result, dtype=float)


def bootstrap_summary(values: np.ndarray, objects: dict, *, statistic: str,
                      seed: int, repeats: int = 10_000,
                      rows: np.ndarray | None = None) -> dict:
    """Кластерный bootstrap медианы, p90 или доли положительных значений."""
    values = np.asarray(values, dtype=float).reshape(-1)
    if rows is None:
        rows = np.arange(len(objects["kind"]), dtype=np.int64)
    rows = np.asarray(rows, dtype=np.int64)
    if len(values) == len(objects["kind"]):
        selected = values[rows]
    elif len(values) == len(rows):
        selected = values
    else:
        raise ValueError("values must align with all objects or with selected rows")
    cluster = _clustered_values(selected, objects, rows)
    samples_for_stat = (cluster[np.isfinite(cluster)] if statistic == "fraction"
                        else cluster)
    if not samples_for_stat.size:
        return {"estimate": None, "ci95": None, "n_clusters": 0}

    def apply(sample: np.ndarray) -> float:
        if statistic == "median":
            return float(np.median(sample))
        if statistic == "p90":
            return float(np.quantile(sample, 0.90))
        if statistic == "fraction":
            return float(np.mean(sample))
        raise ValueError(f"unsupported statistic: {statistic}")

    point = apply(samples_for_stat)
    rng = np.random.default_rng(seed)
    samples = np.empty(repeats, dtype=float)
    for start in range(0, repeats, 256):
        count = min(256, repeats - start)
        draw = rng.integers(0, len(samples_for_stat),
                            size=(count, len(samples_for_stat)))
        if statistic == "median":
            samples[start:start + count] = np.median(samples_for_stat[draw], axis=1)
        elif statistic == "p90":
            samples[start:start + count] = np.quantile(
                samples_for_stat[draw], 0.90, axis=1)
        elif statistic == "fraction":
            samples[start:start + count] = samples_for_stat[draw].mean(axis=1)
        else:
            raise ValueError(f"unsupported statistic: {statistic}")
    ci = np.quantile(samples, [0.025, 0.975])
    return {"estimate": point, "ci95": [float(ci[0]), float(ci[1])],
            "n_clusters": int(len(samples_for_stat))}


def true_coordinates(kind: str, values: dict, row: int) -> tuple[np.ndarray, float]:
    """Параметры модели в координатах log-параметров и задержки в тактах."""
    sign = float(np.sign(values["K"][row]))
    if kind in ("unstable", "sign"):
        vector = np.asarray([np.log(abs(values["K"][row])),
                             np.log(values["T"][row]),
                             float(values["delay"][row])], dtype=float)
    else:
        vector = np.asarray([np.log(abs(values["K"][row])),
                             np.log(values["omega_n"][row]),
                             np.log(values["zeta"][row]),
                             float(values["delay"][row])], dtype=float)
    return vector, sign


def fisher_crlb(kind: str, values: dict, row: int, command: np.ndarray,
                noise_std: float) -> dict:
    """Локальная CRLB из численного отклика; задержка аппроксимируется ±1 tick."""
    if noise_std <= 0.0:
        raise ValueError("CRLB requires positive Gaussian noise standard deviation")
    from .run_part4a import _simulate_zoh_window

    theta, sign = true_coordinates(kind, values, row)
    initial_state = np.zeros(2 if kind == "oscillatory" else 1, dtype=float)
    output = _simulate_zoh_window(kind, theta, sign, command, initial_state)
    jacobian = np.empty((len(output), len(theta)), dtype=float)
    for index in range(len(theta)):
        plus = theta.copy()
        minus = theta.copy()
        step = 1.0 if index == len(theta) - 1 else 1.0e-4
        plus[index] += step
        minus[index] -= step
        if index == len(theta) - 1:
            minus[index] = max(minus[index], 0.0)
        plus_output = _simulate_zoh_window(
            kind, plus, sign, command, initial_state)
        minus_output = _simulate_zoh_window(
            kind, minus, sign, command, initial_state)
        denominator = plus[index] - minus[index]
        jacobian[:, index] = (plus_output - minus_output) / denominator
    information = (jacobian.T @ jacobian) / (noise_std * noise_std)
    singular_values = np.linalg.svd(information, compute_uv=False)
    condition = (float(singular_values[0] / singular_values[-1])
                 if singular_values.size and singular_values[-1] > 0 else float("inf"))
    rank = int(np.linalg.matrix_rank(information))
    names = PARAMETERS_BY_KIND[kind]
    if rank != len(theta) or condition > 1.0e12:
        errors = {name: float("inf") for name in names}
    else:
        covariance = np.linalg.inv(information)
        standard = np.sqrt(np.maximum(np.diag(covariance), 0.0))
        errors = {name: float(standard[index]) for index, name in enumerate(names)}
        delay_name = "theta"
        errors[delay_name] /= max(abs(theta[-1]), 1.0)
    return {"standard_error": errors, "condition": condition, "rank": rank,
            "parameters": list(names)}


def relative_parameter_error(kind: str, parameter: str, estimate: float,
                             truth: float) -> float:
    if not np.isfinite(estimate) or not np.isfinite(truth) or truth == 0.0:
        return float("inf")
    if parameter == "theta":
        return float(abs(estimate - truth) / max(abs(truth), 0.02))
    if parameter == "K" and kind == "sign":
        return float(abs(estimate - truth) / abs(truth))
    return float(abs(estimate / truth - 1.0))
