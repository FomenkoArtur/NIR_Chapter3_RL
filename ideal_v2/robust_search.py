"""CMA-ES-подбор PID с конечной проверкой неопределённости объекта."""

from __future__ import annotations

from itertools import product

import numpy as np

from plants import PlantBatch
from step2_family import DT, KINDS, _simulate_pid
from step5b_switch import _candidate_gains


DELTA = 0.20
DELAY_OFFSETS = (-2, -1, 0, 1, 2)
PID_ALPHA = 0.90
SEARCH_FREQUENCIES = 2_049
FINAL_FREQUENCIES = 16_385
PENALTY_BASE = 1.0e6
PENALTY_UNSTABLE = 1.0e6
PENALTY_MS = 1.0e4


def _copy_rows(objects: dict[str, np.ndarray], rows: np.ndarray) -> dict:
    return {name: values[rows].copy() for name, values in objects.items()}


def parameter_corners(objects: dict[str, np.ndarray], row: int) -> dict:
    """Return the nominal plant and every declared parameter/delay corner."""
    kind = str(objects["kind"][row])
    parameters = ["K", "T"] if kind in ("unstable", "sign") else [
        "K", "omega_n", "zeta"]
    nominal = {name: values[row].item() for name, values in objects.items()}
    variants = [nominal]
    for signs in product((-1.0, 1.0), repeat=len(parameters)):
        varied = nominal.copy()
        for name, sign in zip(parameters, signs):
            varied[name] = nominal[name] * (1.0 + DELTA * sign)
        for delay_offset in DELAY_OFFSETS:
            corner = varied.copy()
            corner["delay"] = max(0, int(nominal["delay"]) + delay_offset)
            variants.append(corner)
    result = {}
    for name in objects:
        if name == "kind":
            result[name] = np.full(len(variants), kind, dtype=objects[name].dtype)
        else:
            result[name] = np.asarray([variant[name] for variant in variants],
                                      dtype=objects[name].dtype)
    return result


def maximum_sensitivity(objects: dict[str, np.ndarray], gains: np.ndarray,
                        *, frequency_count: int) -> np.ndarray:
    """Calculate max sensitivity for exact ZOH plants and discrete filtered PID."""
    gains = np.asarray(gains, dtype=float)
    if gains.shape != (len(objects["kind"]), 3):
        raise ValueError("gains must have shape (number of plants, 3)")
    frequencies = np.linspace(1.0e-5, np.pi, frequency_count)
    z = np.exp(1j * frequencies)[None, :]
    z_inv = 1.0 / z
    integral = DT / (1.0 - z_inv)
    derivative = ((1.0 - PID_ALPHA) / DT * (1.0 - z_inv)
                  / (1.0 - PID_ALPHA * z_inv))
    response = np.full(len(gains), np.inf, dtype=float)
    for kind in KINDS:
        rows = np.flatnonzero(objects["kind"] == kind)
        if not rows.size:
            continue
        plant_kind = "unstable" if kind == "sign" else kind
        kwargs = {"kind": plant_kind, "K": objects["K"][rows],
                  "dt": DT, "delay": objects["delay"][rows]}
        if plant_kind == "unstable":
            kwargs["T"] = objects["T"][rows]
        else:
            kwargs["omega_n"] = objects["omega_n"][rows]
            kwargs["zeta"] = objects["zeta"][rows]
        plant = PlantBatch(**kwargs)
        delay_phase = np.exp(-1j * frequencies[None, :]
                             * plant.delay[:, None])
        if plant.order == 1:
            numerator = plant._Bd[:, 0, None]
            denominator = z - plant._Ad[:, 0, 0, None]
        else:
            a, b = plant._Ad, plant._Bd
            numerator = ((z - a[:, 1, 1, None]) * b[:, 0, None]
                         + a[:, 0, 1, None] * b[:, 1, None])
            denominator = ((z - a[:, 0, 0, None])
                           * (z - a[:, 1, 1, None])
                           - a[:, 0, 1, None] * a[:, 1, 0, None])
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            transfer = numerator / denominator * delay_phase
            local = gains[rows]
            controller = (local[:, 0, None] + local[:, 1, None] * integral
                          + local[:, 2, None] * derivative)
            sensitivity = 1.0 / (1.0 + transfer * controller)
            values = np.max(np.abs(sensitivity), axis=1)
        response[rows] = np.nan_to_num(values, nan=np.inf, posinf=np.inf,
                                       neginf=np.inf)
    return response


def _score_population(objects: dict, row: int, candidates: np.ndarray,
                      ms_max: float, *, frequency_count: int) -> tuple[np.ndarray, dict]:
    population = len(candidates)
    nominal_rows = np.full(population, row, dtype=np.int64)
    gains = _candidate_gains(objects, nominal_rows, candidates)
    nominal = _copy_rows(objects, nominal_rows)
    nominal_settled, nominal_iae, _ = _simulate_pid(
        nominal, np.arange(population), gains)

    corners = parameter_corners(objects, row)
    corner_count = len(corners["kind"])
    repeated_corners = {
        name: np.tile(values, population) for name, values in corners.items()}
    repeated_gains = np.repeat(gains, corner_count, axis=0)
    corner_rows = np.arange(population * corner_count, dtype=np.int64)
    corner_settled, _, _ = _simulate_pid(
        repeated_corners, corner_rows, repeated_gains)
    corner_settled = corner_settled.reshape(population, corner_count)
    corner_gains = repeated_gains
    corner_ms = maximum_sensitivity(
        repeated_corners, corner_gains, frequency_count=frequency_count
    ).reshape(population, corner_count)

    feasible = (nominal_settled & corner_settled.all(axis=1)
                & np.isfinite(corner_ms).all(axis=1)
                & (corner_ms <= ms_max).all(axis=1))
    unstable_fraction = 1.0 - corner_settled.mean(axis=1)
    ms_excess = np.maximum(0.0, corner_ms / ms_max - 1.0)
    ms_excess_sum = np.where(np.isfinite(ms_excess), ms_excess, 1.0e3).sum(axis=1)
    penalty = (PENALTY_BASE + PENALTY_UNSTABLE * unstable_fraction
               + PENALTY_MS * ms_excess_sum)
    scores = np.where(feasible, nominal_iae, penalty)
    return scores, {
        "feasible": feasible,
        "nominal_settled": nominal_settled,
        "nominal_iae": nominal_iae,
        "corner_settled": corner_settled,
        "corner_ms": corner_ms,
    }


def tune_robust_object(objects: dict[str, np.ndarray], row: int, *,
                       ms_max: float, seed: int,
                       population: int = 10, iterations: int = 18,
                       frequency_count: int = SEARCH_FREQUENCIES) -> dict:
    """Diagonal CMA-ES with hard robust feasibility and declared penalties."""
    if ms_max not in (2.0, 2.5):
        raise ValueError("MS_MAX must be 2.0 or 2.5")
    dimension = 3
    mu = population // 2
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    weights /= weights.sum()
    mueff = 1.0 / np.sum(weights ** 2)
    cc = (4.0 + mueff / dimension) / (dimension + 4.0 + 2.0 * mueff / dimension)
    cs = (mueff + 2.0) / (dimension + mueff + 5.0)
    c1 = 2.0 / ((dimension + 1.3) ** 2 + mueff)
    cmu = min(1.0 - c1, 2.0 * (mueff - 2.0 + 1.0 / mueff)
              / ((dimension + 2.0) ** 2 + mueff))
    damping = (1.0 + 2.0 * max(0.0, np.sqrt((mueff - 1.0)
                                              / (dimension + 1.0)) - 1.0) + cs)
    chi_n = np.sqrt(dimension) * (1.0 - 1.0 / (4.0 * dimension)
                                  + 1.0 / (21.0 * dimension ** 2))
    mean = np.log(np.asarray([1.4, 0.12, 0.05]))
    sigma = 0.8
    covariance = np.ones(dimension)
    path_c = np.zeros(dimension)
    path_sigma = np.zeros(dimension)
    best_x = mean.copy()
    best_score = np.inf
    rng = np.random.default_rng(seed)

    for generation in range(iterations):
        candidates = mean + sigma * np.sqrt(covariance) * rng.standard_normal(
            (population, dimension))
        candidates = np.clip(candidates, -4.5, 4.5)
        scores, _ = _score_population(
            objects, row, candidates, ms_max,
            frequency_count=frequency_count)
        order = np.argsort(scores)
        elite = candidates[order[:mu]]
        if scores[order[0]] < best_score:
            best_x = candidates[order[0]].copy()
            best_score = float(scores[order[0]])
        old_mean = mean.copy()
        mean = weights @ elite
        step = (mean - old_mean) / max(sigma, 1e-12)
        path_sigma = ((1.0 - cs) * path_sigma
                      + np.sqrt(cs * (2.0 - cs) * mueff)
                      * step / np.sqrt(np.maximum(covariance, 1e-9)))
        path_norm = np.linalg.norm(path_sigma)
        sigma *= np.exp((cs / damping) * (path_norm / chi_n - 1.0))
        sigma = float(np.clip(sigma, 0.08, 2.0))
        hsig = (path_norm / np.sqrt(1.0 - (1.0 - cs) ** (2.0 * (generation + 1)))
                < (1.4 + 2.0 / (dimension + 1.0)) * chi_n)
        path_c = ((1.0 - cc) * path_c
                  + float(hsig) * np.sqrt(cc * (2.0 - cc) * mueff) * step)
        normalized_elite = (elite - old_mean[None, :]) / max(sigma, 1e-12)
        rank_mu = weights @ (normalized_elite ** 2)
        covariance = ((1.0 - c1 - cmu) * covariance
                      + c1 * (path_c ** 2 + (1.0 - float(hsig)) * cc
                              * (2.0 - cc) * covariance)
                      + cmu * rank_mu)
        covariance = np.clip(covariance, 1.0e-4, 100.0)

    gains = _candidate_gains(
        objects, np.asarray([row]), best_x[None, :])[0]
    final_scores, diagnostics = _score_population(
        objects, row, best_x[None, :], ms_max,
        frequency_count=FINAL_FREQUENCIES)
    feasible = bool(diagnostics["feasible"][0])
    final_ms = diagnostics["corner_ms"][0]
    return {
        "gains": gains.tolist() if feasible else None,
        "candidate_gains": gains.tolist(),
        "feasible": feasible,
        "score": float(final_scores[0]),
        "search_score": float(best_score),
        "nominal_settled": bool(diagnostics["nominal_settled"][0]),
        "nominal_iae": float(diagnostics["nominal_iae"][0]),
        "corner_settled_fraction": float(diagnostics["corner_settled"][0].mean()),
        "corner_ms_max": float(np.max(final_ms)),
        "corner_ms_median": float(np.median(final_ms)),
        "corner_count": int(len(final_ms)),
        "ms_max": float(ms_max),
        "seed": int(seed),
        "iterations": int(iterations),
        "population": int(population),
        "evaluations": int(iterations * population),
    }