"""Development-only CMA-ES tuning for the one robust family PID baseline."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from h4_b4_experts import (
    IncrementalB4PID,
    _canonical_sha256,
    build_expert_registry,
    validate_expert_registry,
    validate_expert_registry_sources,
)
from h4_b4_rollouts import HORIZON, SCENARIOS, B4RolloutEnvironment, expand_profile_scenarios, sample_b4_profiles

ROOT = Path(__file__).resolve().parents[1]
DESIGN_SEED = 80_000_000
DESIGN_PROFILE_COUNT = 24
DESIGN_SENSOR_SEED_START = 80_100_000
ROBUST_TUNING_SEED = 80_000_100
ROBUST_EVAL_BUDGET = 1000
POPULATION_SIZE = 10
MAX_ITERATIONS = 100


def _atomic_json(path, payload):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite B4 design artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return path


def _tile_params(params, copies):
    return {key: np.tile(value, (copies,) + (1,) * (value.ndim - 1))
            for key, value in params.items()}


def _simulate_population(log_gain_population, base_params, base_scenarios, base_sensor_seeds):
    population = np.asarray(log_gain_population, dtype=float)
    if population.ndim != 2 or population.shape[1] != 3:
        raise ValueError("CMA-ES population must have shape (population, 3)")
    candidate_count = population.shape[0]
    episodes_per_candidate = len(base_scenarios)
    expanded_params = _tile_params(base_params, candidate_count)
    scenarios = list(base_scenarios) * candidate_count
    sensor_seeds = list(base_sensor_seeds) * candidate_count
    env = B4RolloutEnvironment(expanded_params, scenarios, sensor_seeds, horizon=HORIZON,
                               split="design", candidate_frozen=False)
    gains = np.exp(population)
    repeated = np.repeat(gains, episodes_per_candidate, axis=0)
    controller = IncrementalB4PID({key: np.repeat(repeated[:, index, None], 8, axis=1)
                                   for index, key in enumerate(("kp", "ki", "kd"))},
                                  deadband=0.0, name="cma_es_robust_family_pid")
    controller.reset(env.batch_size)
    for tick in range(HORIZON - 1):
        env.step(controller.act(env.error, env.previous_applied, tick))
    episode_rows = env.episode_rows()
    episode_iae = np.asarray([row["IAE"] for row in episode_rows], dtype=float).reshape(
        candidate_count, episodes_per_candidate)
    episode_diverged = env.diverged.reshape(candidate_count, episodes_per_candidate)
    return episode_iae.mean(axis=1) + 1e6 * episode_diverged.mean(axis=1), {
        "episode_iae": episode_iae,
        "episode_diverged": episode_diverged,
    }


def tune_robust_family_pid(seed=ROBUST_TUNING_SEED, max_evaluations=ROBUST_EVAL_BUDGET):
    """Tune one common gain triplet using only registered development profiles."""
    if int(seed) != seed or seed < 0 or int(max_evaluations) != max_evaluations:
        raise ValueError("seed and max_evaluations must be nonnegative/positive integers")
    if max_evaluations < POPULATION_SIZE or max_evaluations > ROBUST_EVAL_BUDGET:
        raise ValueError("max_evaluations must be between one population and the frozen budget")
    if max_evaluations % POPULATION_SIZE:
        raise ValueError("max_evaluations must be a whole number of frozen CMA-ES populations")
    import cma

    profiles = sample_b4_profiles(DESIGN_SEED, DESIGN_PROFILE_COUNT, level=0)
    base_params, scenarios, sensor_seeds, profile_indices = expand_profile_scenarios(
        profiles, SCENARIOS, DESIGN_SENSOR_SEED_START)
    if len(set(sensor_seeds)) != len(sensor_seeds):
        raise RuntimeError("development sensor seeds unexpectedly overlap")
    x0 = np.log(np.asarray([0.6, 0.05, 0.05], dtype=float))
    log_bounds = [float(np.log(0.01)), float(np.log(12.0))]
    options = {
        "bounds": [np.full(3, log_bounds[0]).tolist(), np.full(3, log_bounds[1]).tolist()],
        "seed": int(seed),
        "popsize": POPULATION_SIZE,
        "maxiter": MAX_ITERATIONS,
        "maxfevals": int(max_evaluations),
        "verb_disp": 0,
        "verb_log": 0,
        "verbose": -9,
    }
    strategy = cma.CMAEvolutionStrategy(x0, 0.5, options)
    evaluations = 0
    while not strategy.stop():
        candidates = strategy.ask()
        scores, _ = _simulate_population(candidates, base_params, scenarios, sensor_seeds)
        strategy.tell(candidates, scores.tolist())
        evaluations += len(candidates)
        if evaluations >= int(max_evaluations):
            break
    result = strategy.result
    if result.xbest is None or not np.isfinite(result.xbest).all():
        raise RuntimeError("CMA-ES did not return finite robust PID gains")
    kp, ki, kd = np.exp(np.asarray(result.xbest, dtype=float))
    best_score = float(result.fbest)
    _, final_metrics = _simulate_population(np.asarray([result.xbest]), base_params, scenarios, sensor_seeds)
    return {"kp": float(kp), "ki": float(ki), "kd": float(kd)}, {
        "seed": int(seed),
        "design_profile_seed_start": DESIGN_SEED,
        "design_profile_seeds": list(range(DESIGN_SEED, DESIGN_SEED + DESIGN_PROFILE_COUNT)),
        "sensor_seed_start": DESIGN_SENSOR_SEED_START,
        "optimizer_seed": int(seed),
        "design_profiles": DESIGN_PROFILE_COUNT,
        "scenarios": list(SCENARIOS),
        "max_evaluations": int(max_evaluations),
        "actual_evaluations": int(evaluations),
        "population_size": POPULATION_SIZE,
        "max_iterations": MAX_ITERATIONS,
        "objective": "mean episode IAE over 24 design profiles x S1-S5 plus 1e6 per-diverged episode fraction",
        "best_objective": best_score,
        "best_mean_IAE": float(final_metrics["episode_iae"].mean()),
        "best_divergence_episodes": int(final_metrics["episode_diverged"].sum()),
        "profile_ids": list(dict.fromkeys(
            B4RolloutEnvironment(base_params, scenarios, sensor_seeds, split="design").profile_ids)),
        "base_profile_indices": profile_indices.tolist(),
    }


def freeze_baseline_registry(robust_gains, tuning_report):
    registry = build_expert_registry()
    registry.pop("registry_sha256")
    registry["robust_family_pid"] = {
        "gains": {key: float(robust_gains[key]) for key in ("kp", "ki", "kd")},
        "tuning": tuning_report,
    }
    registry["registry_sha256"] = _canonical_sha256(registry)
    validate_expert_registry(registry)
    validate_expert_registry_sources(registry)
    return registry


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=ROBUST_TUNING_SEED)
    parser.add_argument("--max-evaluations", type=int, default=ROBUST_EVAL_BUDGET)
    parser.add_argument("--report", type=Path,
                        default=ROOT / "diagnostics" / "h4_b4_baseline_tuning_design_20261209.json")
    parser.add_argument("--registry", type=Path,
                        default=ROOT / "diagnostics" / "h4_b4_expert_registry.json")
    args = parser.parse_args(argv)
    if args.report.exists() or args.registry.exists():
        raise FileExistsError("baseline tuning output already exists; refusing to overwrite")
    robust_gains, tuning_report = tune_robust_family_pid(args.seed, args.max_evaluations)
    registry = freeze_baseline_registry(robust_gains, tuning_report)
    report = {
        "schema": "h4-b4-baseline-tuning-design-v1",
        "status": "DEVELOPMENT_ONLY",
        "robust_gains": robust_gains,
        "tuning": tuning_report,
        "registry_sha256": registry["registry_sha256"],
        "registry_source_hashes": registry["source_hashes"],
    }
    _atomic_json(args.registry, registry)
    _atomic_json(args.report, report)
    print(f"robust family PID gains: {robust_gains}")
    print(f"design IAE={tuning_report['best_mean_IAE']:.6g}; divergence episodes="
          f"{tuning_report['best_divergence_episodes']}")
    print(f"registry sha256: {registry['registry_sha256']}")
    print(f"report: {args.report}")
    print(f"registry: {args.registry}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())