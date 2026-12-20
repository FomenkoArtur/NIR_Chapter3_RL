"""Deterministic gain lookup with a finite uncertainty safety filter."""

from __future__ import annotations

from itertools import product

import numpy as np

from step2_family import KINDS, _simulate_pid

from .robust_search import maximum_sensitivity


MS_MAX = 2.5
FREQUENCY_COUNT = 2_049
DELAY_OFFSETS = (-2, -1, 0, 1, 2)
GAIN_SCALES = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)
ROBUST_CHUNK_OBJECTS = 8


def uncertainty_radius(score: float) -> float:
    """Map the NLS relative-SE score to a declared 20–40% parameter radius."""
    if not np.isfinite(score):
        return 0.4
    return float(0.2 + min(0.2, 0.4 * max(float(score), 0.0)))


def gain_magnitude_limits(train: dict, labels: np.ndarray) -> dict:
    """Compute train-only 99.5th-percentile absolute-gain limits by family."""
    labels = np.asarray(labels, dtype=float)
    if labels.shape != (len(train["kind"]), 3):
        raise ValueError("labels must have shape (number of train objects, 3)")
    if not np.isfinite(labels).all():
        raise ValueError("train gains must be finite")
    limits = {}
    for kind in KINDS:
        kind_rows = np.flatnonzero(train["kind"] == kind)
        if kind_rows.size:
            limits[kind] = np.quantile(np.abs(labels[kind_rows]), 0.995, axis=0)
    return limits


def project_gain_box(gains: np.ndarray, objects: dict,
                     limits: dict) -> np.ndarray:
    """Project each gain magnitude to its train-only box and preserve K sign."""
    result = np.asarray(gains, dtype=float).copy()
    if result.shape != (len(objects["kind"]), 3):
        raise ValueError("gains must have shape (number of query objects, 3)")
    for kind in KINDS:
        kind_rows = np.flatnonzero(objects["kind"] == kind)
        if not kind_rows.size:
            continue
        cap = np.asarray(limits[kind], dtype=float)
        result[kind_rows] = (np.sign(result[kind_rows])
                             * np.minimum(np.abs(result[kind_rows]), cap[None, :]))
    if not np.isfinite(result).all():
        raise ValueError("gain projection produced non-finite values")
    return result


def parameter_corner_batch(objects: dict, uncertainty: np.ndarray) -> tuple[dict, int]:
    """Build all joint parameter-sign corners and delay offsets for one kind."""
    count = len(objects["kind"])
    uncertainty = np.asarray(uncertainty, dtype=float)
    if uncertainty.shape != (count,):
        raise ValueError("uncertainty must align with query objects")
    if count and np.any(objects["kind"] != objects["kind"][0]):
        raise ValueError("corner batches must contain one object kind")
    kind = str(objects["kind"][0]) if count else ""
    if kind not in KINDS:
        raise ValueError(f"unknown object kind: {kind}")
    parameter_names = ("K", "T") if kind in ("unstable", "sign") else (
        "K", "omega_n", "zeta")
    signs = tuple(product((-1.0, 1.0), repeat=len(parameter_names)))
    corner_count = 1 + len(signs) * len(DELAY_OFFSETS)
    corners = {name: [] for name in objects}
    for row in range(count):
        delta = uncertainty_radius(float(uncertainty[row]))
        base = {name: values[row].item() for name, values in objects.items()}
        base["delay"] = int(np.rint(base["delay"]))
        local = [base.copy()]
        for parameter_signs in signs:
            varied = base.copy()
            for name, direction in zip(parameter_names, parameter_signs):
                varied[name] = base[name] * (1.0 + delta * direction)
            for offset in DELAY_OFFSETS:
                corner = varied.copy()
                corner["delay"] = max(0, int(round(base["delay"])) + offset)
                local.append(corner)
        for name in objects:
            corners[name].extend(item[name] for item in local)
    return ({name: np.asarray(values, dtype=objects[name].dtype)
             for name, values in corners.items()}, corner_count)


def choose_scale_index(feasible_by_scale: np.ndarray) -> np.ndarray:
    """Select the first feasible scale, or the smallest scale if none pass."""
    feasible = np.asarray(feasible_by_scale, dtype=bool)
    if feasible.ndim != 2 or feasible.shape[0] != len(GAIN_SCALES):
        raise ValueError("feasible_by_scale must have shape (scales, objects)")
    result = np.full(feasible.shape[1], len(GAIN_SCALES) - 1, dtype=np.int64)
    found = feasible.any(axis=0)
    if found.any():
        result[found] = np.argmax(feasible[:, found], axis=0)
    return result


def select_robust_gains(objects: dict, gains: np.ndarray,
                        uncertainty: np.ndarray, *,
                        limits: dict,
                        chunk_objects: int = ROBUST_CHUNK_OBJECTS) -> dict:
    """Apply a deterministic robust scale search over declared plant corners."""
    if chunk_objects <= 0:
        raise ValueError("chunk_objects must be positive")
    count = len(objects["kind"])
    uncertainty = np.asarray(uncertainty, dtype=float)
    if uncertainty.shape != (count,):
        raise ValueError("uncertainty must align with query objects")
    bounded_gains = project_gain_box(gains, objects, limits)
    selected_gains = np.empty_like(bounded_gains)
    selected_scale = np.empty(count, dtype=float)
    robust_feasible = np.zeros(count, dtype=bool)
    selected_max_ms = np.full(count, np.inf, dtype=float)
    corner_counts = np.zeros(count, dtype=np.int32)

    for kind in KINDS:
        kind_rows = np.flatnonzero(objects["kind"] == kind)
        for start in range(0, len(kind_rows), chunk_objects):
            rows = kind_rows[start:start + chunk_objects]
            local_objects = {name: values[rows].copy()
                             for name, values in objects.items()}
            local_gains = bounded_gains[rows]
            local_uncertainty = uncertainty[rows]
            corners, corner_count = parameter_corner_batch(
                local_objects, local_uncertainty)
            candidate_objects = {
                name: np.concatenate([values] * len(GAIN_SCALES))
                for name, values in corners.items()
            }
            repeated_base = np.repeat(local_gains, corner_count, axis=0)
            candidate_gains = np.concatenate(
                [repeated_base * scale for scale in GAIN_SCALES], axis=0)
            indices = np.arange(len(candidate_gains), dtype=np.int64)
            settled, _, _ = _simulate_pid(candidate_objects, indices,
                                           candidate_gains)
            max_ms = maximum_sensitivity(
                candidate_objects, candidate_gains,
                frequency_count=FREQUENCY_COUNT)
            settled = settled.reshape(len(GAIN_SCALES), len(rows), corner_count)
            max_ms = max_ms.reshape(len(GAIN_SCALES), len(rows), corner_count)
            feasible = (settled.all(axis=2) & np.isfinite(max_ms).all(axis=2)
                        & (max_ms <= MS_MAX).all(axis=2))
            chosen = choose_scale_index(feasible)
            local_ids = np.arange(len(rows), dtype=np.int64)
            scales = np.asarray(GAIN_SCALES, dtype=float)[chosen]
            selected_scale[rows] = scales
            robust_feasible[rows] = feasible[chosen, local_ids]
            selected_max_ms[rows] = max_ms[chosen, local_ids].max(axis=1)
            corner_counts[rows] = corner_count
            selected_gains[rows] = local_gains * scales[:, None]

    return {
        "gains": selected_gains,
        "selected_scale": selected_scale,
        "robust_feasible": robust_feasible,
        "max_ms": selected_max_ms,
        "corner_count": corner_counts,
        "uncertainty_radius": np.asarray(
            [uncertainty_radius(value) for value in uncertainty], dtype=float),
    }