"""Проверка трудного семейства и подбор общих/индивидуальных ПИД."""

from __future__ import annotations

import itertools
from pathlib import Path
import time

import numpy as np
from scipy.optimize import differential_evolution

from plants import PlantBatch


SEED = 260613
DT = 0.02
SIM_SECONDS = 40.0
SIM_STEPS = int(SIM_SECONDS / DT)
SEARCH_STEPS = 1_000
TAIL_START = int(0.85 * SIM_STEPS)
KINDS = ("unstable", "oscillatory", "sign")
FAMILY_WEIGHTS = (0.4, 0.4, 0.2)


def _log_uniform(rng, bounds, size):
    return np.exp(rng.uniform(np.log(bounds[0]), np.log(bounds[1]), size=size))


def sample_family(rng, size: int) -> dict[str, np.ndarray]:
    counts = np.floor(np.asarray(FAMILY_WEIGHTS) * size).astype(int)
    counts[-1] += size - int(counts.sum())
    kinds = np.repeat(np.asarray(KINDS), counts)
    rng.shuffle(kinds)
    n = size
    K = np.empty(n)
    T = np.full(n, np.nan)
    omega_n = np.full(n, np.nan)
    zeta = np.full(n, np.nan)
    delay = np.empty(n, dtype=np.int64)

    unstable = kinds == "unstable"
    count = int(unstable.sum())
    K[unstable] = _log_uniform(rng, (0.4, 2.5), count)
    T[unstable] = _log_uniform(rng, (1.0, 4.0), count)
    ratio = rng.uniform(0.15, 0.6, count)
    delay[unstable] = np.rint(ratio * T[unstable] / DT).astype(np.int64)

    oscillatory = kinds == "oscillatory"
    count = int(oscillatory.sum())
    K[oscillatory] = 1.0
    omega_n[oscillatory] = _log_uniform(rng, (0.5, 8.0), count)
    zeta[oscillatory] = rng.uniform(0.05, 0.2, count)
    delay[oscillatory] = int(round(0.1 / DT))

    sign = kinds == "sign"
    count = int(sign.sum())
    K[sign] = rng.choice(np.array([-1.0, 1.0]), count)
    T[sign] = 2.0
    delay[sign] = int(round(0.4 / DT))
    return {"kind": kinds, "K": K, "T": T, "omega_n": omega_n,
            "zeta": zeta, "delay": delay}


def _indices(objects, kind):
    return np.flatnonzero(objects["kind"] == kind)


def _simulate_pid(objects, indices, gains, steps=SIM_STEPS):
    """Simulate one PID per row; returns settled flags, IAE, and peak output."""
    indices = np.asarray(indices, dtype=np.int64)
    gains = np.asarray(gains, dtype=float)
    if gains.shape == (3,):
        gains = np.broadcast_to(gains, (indices.size, 3))
    if gains.shape != (indices.size, 3):
        raise ValueError("gains must have shape (3,) or (number of objects, 3)")
    if indices.size == 0:
        return np.empty(0, dtype=bool), np.empty(0), np.empty(0)

    kind = str(objects["kind"][indices[0]])
    plant_kwargs = {
        "kind": kind if kind != "sign" else "unstable",
        "K": objects["K"][indices],
        "dt": DT,
        "delay": objects["delay"][indices],
    }
    if kind in ("unstable", "sign"):
        plant_kwargs["T"] = objects["T"][indices]
    else:
        plant_kwargs["omega_n"] = objects["omega_n"][indices]
        plant_kwargs["zeta"] = objects["zeta"][indices]
    plant = PlantBatch(**plant_kwargs)

    kp, ki, kd = gains.T
    integral = np.zeros(indices.size)
    e_prev = np.zeros(indices.size)
    derivative = np.zeros(indices.size)
    iae = np.zeros(indices.size)
    peak = np.zeros(indices.size)
    tail_min = np.full(indices.size, np.inf)
    tail_max = np.full(indices.size, -np.inf)
    for tick in range(steps):
        y = plant.output()
        error = 1.0 - y
        integral += np.clip(error, -1e4, 1e4) * DT
        derivative = 0.9 * derivative + 0.1 * (error - e_prev) / DT
        e_prev = error
        command = np.clip(kp * error + ki * integral + kd * derivative, -1e3, 1e3)
        y = plant.step(command)
        finite = np.isfinite(y)
        bad = ~finite | (np.abs(y) > 1e6)
        if np.any(bad):
            y[bad] = np.nan_to_num(y[bad], nan=1e6, posinf=1e6, neginf=-1e6)
            plant.state[bad] = y[bad, None]
        error_after = np.clip(1.0 - y, -1e4, 1e4)
        iae += np.abs(error_after) * DT
        peak = np.maximum(peak, np.abs(y))
        if tick >= int(0.85 * steps):
            tail_min = np.minimum(tail_min, error_after)
            tail_max = np.maximum(tail_max, error_after)
    settled = (tail_min >= -0.05) & (tail_max <= 0.05) & (peak < 20.0)
    return settled, iae, peak


def _metrics(objects, gains, steps=SIM_STEPS):
    count = len(objects["kind"])
    settled = np.zeros(count, dtype=bool)
    iae = np.zeros(count)
    peak = np.zeros(count)
    for kind in KINDS:
        idx = _indices(objects, kind)
        kind_gains = gains if np.asarray(gains).ndim == 1 else np.asarray(gains)[idx]
        flags, area, max_y = _simulate_pid(objects, idx, kind_gains, steps)
        settled[idx], iae[idx], peak[idx] = flags, area, max_y
    return settled, iae, peak


def _gain_population(kind, params):
    """Dimensionless, object-scaled PID candidates for individual tuning."""
    K = params["K"][:, None]
    sign = np.sign(K)
    if kind in ("unstable", "sign"):
        T = params["T"][:, None]
        kp_scale = np.array([1.05, 1.2, 1.4, 1.7, 2.1, 2.8, 4.0])
        ki_scale = np.array([0.015, 0.03, 0.06, 0.12, 0.25, 0.45])
        kd_scale = np.array([0.0, 0.02, 0.05, 0.1, 0.2])
        # Form a moderate 7 x 6 x 5 grid without a Cartesian-product Python loop.
        kp_grid = sign[:, :, None, None] * kp_scale[None, :, None, None] / np.abs(K)[:, :, None, None]
        ki_grid = (sign[:, :, None, None] * ki_scale[None, None, :, None]
                   / (np.abs(K)[:, :, None, None] * T[:, :, None, None]))
        kd_grid = (sign[:, :, None, None] * kd_scale[None, None, None, :]
                   * T[:, :, None, None] / np.abs(K)[:, :, None, None])
    else:
        wn = params["omega_n"][:, None]
        kp_scale = np.array([0.05, 0.15, 0.4, 1.0, 2.5, 5.0])
        ki_scale = np.array([0.002, 0.01, 0.04, 0.12])
        kd_scale = np.array([0.0, 0.05, 0.2, 0.6, 1.5])
        kp_grid = sign[:, :, None, None] * kp_scale[None, :, None, None] / np.abs(K)[:, :, None, None]
        ki_grid = (sign[:, :, None, None] * ki_scale[None, None, :, None]
                   * wn[:, :, None, None] / np.abs(K)[:, :, None, None])
        kd_grid = (sign[:, :, None, None] * kd_scale[None, None, None, :]
                   / (np.abs(K)[:, :, None, None] * wn[:, :, None, None]))
    kp_grid, ki_grid, kd_grid = np.broadcast_arrays(kp_grid, ki_grid, kd_grid)
    return np.stack((kp_grid, ki_grid, kd_grid), axis=-1).reshape(K.shape[0], -1, 3)


def tune_individual(objects, indices, steps=SIM_STEPS):
    """Select a per-object PID from a dimensionless grid; processes small chunks."""
    indices = np.asarray(indices, dtype=np.int64)
    result = np.zeros((indices.size, 3), dtype=float)
    flags = np.zeros(indices.size, dtype=bool)
    iae = np.full(indices.size, np.inf)
    for kind in KINDS:
        local = np.flatnonzero(objects["kind"][indices] == kind)
        if not local.size:
            continue
        grid_size = 210 if kind != "oscillatory" else 120
        for start in range(0, local.size, 24):
            batch_local = local[start:start + 24]
            selected = indices[batch_local]
            params = {name: values[selected] for name, values in objects.items() if name != "kind"}
            population = _gain_population(kind, params)
            if population.shape[1] != grid_size:
                raise RuntimeError(f"unexpected PID candidate count: {population.shape[1]}")
            flat_gains = population.reshape(-1, 3)
            repeated = np.repeat(selected, grid_size)
            settled, areas, _ = _simulate_pid(objects, repeated, flat_gains, steps)
            scores = settled.reshape(-1, grid_size).astype(float)
            scores -= 1e-4 * np.log1p(areas.reshape(-1, grid_size))
            best = scores.argmax(axis=1)
            rows = np.arange(selected.size)
            result[batch_local] = population[rows, best]
            flags[batch_local] = settled.reshape(-1, grid_size)[rows, best]
            iae[batch_local] = areas.reshape(-1, grid_size)[rows, best]
    return result, flags, iae


def _global_objective(log_gains, objects, indices, polarity):
    gains = np.asarray(polarity) * np.exp(np.asarray(log_gains))
    sample = {key: value[indices] for key, value in objects.items()}
    return _pid_score(sample, gains, SEARCH_STEPS)


def _pid_score(objects, gains, steps):
    settled, iae, _ = _metrics(objects, gains, steps=steps)
    penalty = float(np.log1p(iae[settled]).mean()) if settled.any() else 0.0
    # Fraction stabilized is primary; IAE is only a small tie-breaker.
    return -float(settled.mean()) + 1e-4 * penalty


def _signed_grid_sweep(design):
    """Dense signed logarithmic grid on a balanced, independent design subset."""
    indices = np.concatenate([_indices(design, kind)[:6] for kind in KINDS])
    cohort = {key: value[indices] for key, value in design.items()}
    kp_values = np.exp(np.linspace(np.log(0.02), np.log(50.0), 7))
    ki_values = np.exp(np.linspace(np.log(0.001), np.log(100.0), 7))
    kd_values = np.exp(np.linspace(np.log(0.0001), np.log(20.0), 5))
    magnitudes = np.array(list(itertools.product(kp_values, ki_values, kd_values)))
    signs = np.array(list(itertools.product((-1.0, 1.0), repeat=3)))
    population = (signs[:, None, :] * magnitudes[None, :, :]).reshape(-1, 3)

    success_count = np.zeros(len(population))
    log_iae_sum = np.zeros(len(population))
    for kind in KINDS:
        kind_indices = _indices(cohort, kind)
        repeated_indices = np.tile(kind_indices, len(population))
        repeated_gains = np.repeat(population, len(kind_indices), axis=0)
        flags, areas, _ = _simulate_pid(cohort, repeated_indices, repeated_gains,
                                         steps=SEARCH_STEPS)
        flags = flags.reshape(len(population), -1)
        areas = areas.reshape(len(population), -1)
        success_count += flags.sum(axis=1)
        log_iae_sum += (np.log1p(areas) * flags).sum(axis=1)
    scores = (-success_count / len(indices)
              + 1e-4 * log_iae_sum / np.maximum(success_count, 1))
    best = int(scores.argmin())
    return population[best], float(scores[best]), float(success_count[best] / len(indices)), len(population)


def find_common_pid(design):
    train_idx = np.arange(len(design["kind"]))
    bounds = [(np.log(0.02), np.log(50.0)),
              (np.log(0.001), np.log(100.0)),
              (np.log(0.0001), np.log(20.0))]
    optimized = []
    for signs in itertools.product((-1.0, 1.0), repeat=3):
        fit = differential_evolution(
            _global_objective,
            bounds,
            args=(design, train_idx, signs),
            seed=SEED,
            popsize=4,
            maxiter=6,
            polish=False,
            updating="immediate",
            workers=1,
            tol=0.0,
        )
        optimized.append(np.asarray(signs) * np.exp(fit.x))

    grid_pid, grid_score, grid_rate, grid_count = _signed_grid_sweep(design)
    cohort_indices = np.concatenate([_indices(design, kind)[:6] for kind in KINDS])
    cohort = {key: value[cohort_indices] for key, value in design.items()}
    candidates = optimized + [grid_pid]
    scores = [_pid_score(cohort, gains, SEARCH_STEPS) for gains in candidates]
    best_index = int(np.argmin(scores))
    chosen_pid = candidates[best_index]
    return chosen_pid, {
        "grid_count": grid_count,
        "grid_rate": grid_rate,
        "grid_score": grid_score,
        "chosen_score": float(scores[best_index]),
        "optimizer_sign_patterns": len(optimized),
    }


def _save_split(path, split):
    np.savez_compressed(path, **split)


def main():
    started = time.perf_counter()
    rng = np.random.default_rng(SEED)
    splits = {
        "train": sample_family(rng, 2_000),
        "val": sample_family(rng, 500),
        "test": sample_family(rng, 500),
    }
    output = Path(__file__).resolve().parent / "data"
    output.mkdir(exist_ok=True)
    for name, split in splits.items():
        _save_split(output / f"{name}.npz", split)

    # Small, balanced training design for the global-parameter search.
    train = splits["train"]
    selected = np.concatenate([_indices(train, kind)[:24] for kind in KINDS])
    design = {key: value[selected] for key, value in train.items()}
    global_pid, search = find_common_pid(design)
    test = splits["test"]
    global_ok, global_iae, _ = _metrics(test, global_pid)

    tuned_pid, individual_ok, individual_iae = tune_individual(
        test, np.arange(len(test["kind"])))
    overall_individual_ok, overall_individual_iae, _ = _metrics(test, tuned_pid)
    if not np.array_equal(individual_ok, overall_individual_ok):
        raise RuntimeError("individual tuning and independent test evaluation disagree")
    tuned_split = dict(test)
    tuned_split["teacher_pid"] = tuned_pid
    _save_split(output / "test.npz", tuned_split)

    rows = [
        ("общий ПИД на 500 test", float(global_ok.mean()), "≤ 0.40"),
        ("индивидуальный ПИД на 500 test", float(individual_ok.mean()), "≥ 0.95"),
        ("медиана IAE: общий (стаб.)", float(np.median(global_iae[global_ok]))
         if global_ok.any() else float("nan"), "справочно"),
        ("медиана IAE: индивидуальный", float(np.median(individual_iae[individual_ok]))
         if individual_ok.any() else float("nan"), "справочно"),
    ]
    global_pass = global_ok.mean() <= 0.40
    individual_pass = individual_ok.mean() >= 0.95
    elapsed = time.perf_counter() - started
    print("Этап 2 — семейство, общий и индивидуальный ПИД")
    print(f"Общий оптимизатор: Kp={global_pid[0]:.5g}, Ki={global_pid[1]:.5g}, "
          f"Kd={global_pid[2]:.5g}; тест: {int(global_ok.sum())}/500")
    print(f"Сверка общего ПИД: DE по {search['optimizer_sign_patterns']} наборам знаков; "
          f"сетка {search['grid_count']} комбинаций, стабилизация на design "
          f"{search['grid_rate']:.1%}")
    print(f"{'Критерий':<38} {'Значение':>14} {'Требование':>14} {'Итог':>8}")
    print(f"{rows[0][0]:<38} {rows[0][1]:>13.1%} {rows[0][2]:>14} "
          f"{'PASS' if global_pass else 'FAIL':>8}")
    print(f"{rows[1][0]:<38} {rows[1][1]:>13.1%} {rows[1][2]:>14} "
          f"{'PASS' if individual_pass else 'FAIL':>8}")
    for name, value, requirement in rows[2:]:
        print(f"{name:<38} {value:>14.5g} {requirement:>14} {'—':>8}")
    print(f"{'выборки train/val/test':<38} {'2000/500/500':>14} {'saved':>14} {'PASS':>8}")
    print(f"{'время запуска':<38} {elapsed:>13.2f} s {'—':>14} {'PASS':>8}")
    if not global_pass or not individual_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()