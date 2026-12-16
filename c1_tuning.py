"""Paired CMA-ES tuning and evaluation for the C1 PID reference controllers."""

from __future__ import annotations

from dataclasses import dataclass

import cma
import numpy as np

import c1_rollouts as Rollouts
import plant_c1 as Plant
from c1_controllers import C1IncrementalPID
from c1_experts import GAIN_BOUNDS, class_rule_gain_initialization

POPULATION = 10
DEFAULT_BUDGET = 500
SMOKE_BUDGET = 2 * POPULATION
DIVERGENCE_PENALTY = 1_000_000.0


@dataclass(frozen=True)
class RolloutBatch:
    params: dict
    scenarios: tuple[str, ...]
    noise_seeds: np.ndarray
    switch_params: dict | None
    profile_indices: np.ndarray


def build_rollout_batch(params, noise_seeds, scenarios_per_profile=Rollouts.SCENARIOS,
                        switch_params=None):
    """Expand profile-level inputs into paired profile/scenario episodes."""
    Plant.validate_params(params)
    profile_count = params["K"].shape[0]
    scenarios_per_profile = tuple(scenarios_per_profile)
    if not scenarios_per_profile or any(name not in Rollouts.SCENARIOS for name in scenarios_per_profile):
        raise ValueError("scenarios_per_profile must be a non-empty subset of the registered C1 scenarios")
    seeds = np.asarray(noise_seeds)
    if seeds.shape != (profile_count, len(scenarios_per_profile)):
        raise ValueError("noise_seeds must have shape (profiles, scenarios_per_profile)")
    if not np.isfinite(seeds).all() or np.any(seeds != np.floor(seeds)):
        raise ValueError("noise_seeds must contain integer values")
    indices = np.repeat(np.arange(profile_count), len(scenarios_per_profile))
    expanded = {key: np.asarray(value)[indices].copy() for key, value in params.items()}
    flat_scenarios = tuple(scenarios_per_profile) * profile_count
    flat_seeds = seeds.reshape(-1).astype(np.int64)
    expanded_switch = None
    if switch_params is not None:
        Plant.validate_params(switch_params)
        if switch_params["K"].shape != params["K"].shape:
            raise ValueError("switch_params must contain one switch target per profile")
        expanded_switch = {key: np.asarray(value)[indices].copy()
                           for key, value in switch_params.items()}
    elif "S5" in flat_scenarios:
        raise ValueError("S5 rollouts require switch_params")
    return RolloutBatch(expanded, flat_scenarios, flat_seeds, expanded_switch, indices)


def _environment(batch, horizon=Rollouts.HORIZON):
    return Rollouts.C1Environment(batch.params, batch.scenarios, batch.noise_seeds,
                                  horizon=horizon, switch_params=batch.switch_params)


def _run_gain_batch(batch, gains, horizon=Rollouts.HORIZON):
    env = _environment(batch, horizon)
    gains = np.asarray(gains, dtype=float)
    if gains.shape != (env.batch, 3, Plant.N_X) or not np.isfinite(gains).all():
        raise ValueError(f"gains must be finite with shape ({env.batch}, 3, {Plant.N_X})")
    controller = C1IncrementalPID(
        {name: gains[:, index, :] for index, name in enumerate(("kp", "ki", "kd"))},
        name="c1_cmaes_pid")
    controller.reset(env.batch)
    for tick in range(env.horizon - 1):
        request = controller.act(env.measured[:, tick], env.reference[:, tick],
                                 env.applied_input, tick)
        env.step(request)
    return env


def evaluate_pid(params, gains, noise_seeds, scenarios_per_profile=Rollouts.SCENARIOS,
                 switch_params=None, horizon=Rollouts.HORIZON):
    """Evaluate one fixed gain vector or one matched gain vector per profile."""
    batch = build_rollout_batch(params, noise_seeds, scenarios_per_profile, switch_params)
    gain_array = np.asarray(gains, dtype=float)
    profile_count = params["K"].shape[0]
    if gain_array.shape == (3, Plant.N_X):
        episode_gains = np.broadcast_to(gain_array, (len(batch.scenarios), 3, Plant.N_X)).copy()
    elif gain_array.shape == (profile_count, 3, Plant.N_X):
        episode_gains = gain_array[batch.profile_indices]
    else:
        raise ValueError("gains must have shape (3,8) or (profiles,3,8)")
    env = _run_gain_batch(batch, episode_gains, horizon)
    rows = Rollouts.profile_metrics(env)
    for row, profile_index in zip(rows, batch.profile_indices):
        row["profile_index"] = int(profile_index)
    return rows


def _score_population(log_population, batch, horizon=Rollouts.HORIZON):
    population = np.asarray(log_population, dtype=float)
    if population.ndim != 2 or population.shape[1] != 3 * Plant.N_X:
        raise ValueError("CMA-ES population must have shape (population, 24)")
    count = len(population)
    gains = np.exp(population).reshape(count, 3, Plant.N_X)
    episode_count = len(batch.scenarios)
    repeated_params = {key: np.tile(value, (count,) + (1,) * (value.ndim - 1))
                       for key, value in batch.params.items()}
    repeated_switch = None if batch.switch_params is None else {
        key: np.tile(value, (count,) + (1,) * (value.ndim - 1))
        for key, value in batch.switch_params.items()}
    repeated_batch = RolloutBatch(
        repeated_params,
        batch.scenarios * count,
        np.tile(batch.noise_seeds, count),
        repeated_switch,
        np.tile(batch.profile_indices, count),
    )
    episode_gains = np.repeat(gains, episode_count, axis=0)
    env = _run_gain_batch(repeated_batch, episode_gains, horizon)
    error = env.true_error.reshape(count, episode_count, horizon, Plant.N_X)
    iae = np.abs(error).sum(axis=(2, 3))
    diverged = (~np.isfinite(error).all(axis=(2, 3))) | (np.abs(error).max(axis=(2, 3)) > 1e3)
    active = np.asarray([scenario != "S4" for scenario in batch.scenarios], dtype=bool)
    if not active.any():
        raise ValueError("CMA-ES objective requires at least one active scenario")
    scores = iae[:, active].mean(axis=1) + DIVERGENCE_PENALTY * diverged.mean(axis=1)
    scores = np.nan_to_num(scores, nan=DIVERGENCE_PENALTY, posinf=DIVERGENCE_PENALTY,
                           neginf=DIVERGENCE_PENALTY)
    return scores, {"episode_IAE": iae, "episode_diverged": diverged}


def _initial_log_gains(params, robust):
    gains = class_rule_gain_initialization(params)
    initial = np.exp(np.mean(np.log(np.clip(gains, *GAIN_BOUNDS)), axis=0)) if robust else gains[0]
    return np.log(np.clip(initial, *GAIN_BOUNDS).reshape(-1))


def tune_pid(params, noise_seeds, *, optimizer_seed, robust, budget=DEFAULT_BUDGET,
             switch_params=None, horizon=Rollouts.HORIZON, infrastructure_smoke=False):
    """Tune one robust per-channel PID or one profile-matched PID using CMA-ES."""
    Plant.validate_params(params)
    if not robust and params["K"].shape[0] != 1:
        raise ValueError("profile-matched tuning requires exactly one profile")
    if not robust and switch_params is not None and switch_params["K"].shape[0] != 1:
        raise ValueError("profile-matched switch target must contain exactly one profile")
    if infrastructure_smoke:
        if budget != SMOKE_BUDGET:
            raise ValueError(f"infrastructure smoke requires exactly {SMOKE_BUDGET} evaluations")
    elif budget != DEFAULT_BUDGET:
        raise ValueError(f"C1 primary fit budget is frozen at {DEFAULT_BUDGET} evaluations")
    batch = build_rollout_batch(params, noise_seeds, switch_params=switch_params)
    start = _initial_log_gains(params, robust)
    lower = np.full(start.shape, np.log(GAIN_BOUNDS[0]))
    upper = np.full(start.shape, np.log(GAIN_BOUNDS[1]))
    strategy = cma.CMAEvolutionStrategy(start, 0.5, {
        "bounds": [lower.tolist(), upper.tolist()],
        "seed": int(optimizer_seed),
        "popsize": POPULATION,
        "maxiter": int(budget) // POPULATION,
        "maxfevals": int(budget),
        "verb_disp": 0,
        "verb_log": 0,
        "verbose": -9,
    })
    evaluations = 0
    best_log = None
    best_score = float("inf")
    while evaluations < budget:
        candidates = np.asarray(strategy.ask(), dtype=float)
        scores, _ = _score_population(candidates, batch, horizon)
        strategy.tell(candidates.tolist(), scores.tolist())
        index = int(np.argmin(scores))
        if float(scores[index]) < best_score:
            best_score = float(scores[index])
            best_log = candidates[index].copy()
        evaluations += len(candidates)
    if evaluations != budget or best_log is None:
        raise RuntimeError("C1 CMA-ES did not consume its complete frozen budget")
    result = np.exp(best_log).reshape(3, Plant.N_X)
    return result, {
        "optimizer_seed": int(optimizer_seed),
        "robust": bool(robust),
        "objective_evaluations": int(evaluations),
        "rollouts_per_candidate": len(batch.scenarios),
        "best_design_objective": float(best_score),
        "initialization": "class-rule formula; tuned PID is CMA-ES output",
        "gain_bounds": list(GAIN_BOUNDS),
        "population": POPULATION,
        "horizon": int(horizon),
    }


def tune_individual_profiles(params, noise_seeds, optimizer_seeds, switch_profiles=None,
                             budget=DEFAULT_BUDGET, horizon=Rollouts.HORIZON):
    """Tune each profile separately, returning (profiles,3,8) gains and metadata."""
    Plant.validate_params(params)
    profile_count = params["K"].shape[0]
    if np.asarray(noise_seeds).shape != (profile_count, len(Rollouts.SCENARIOS)):
        raise ValueError("noise_seeds must have shape (profiles, 5 scenarios)")
    if np.asarray(optimizer_seeds).shape != (profile_count,):
        raise ValueError("optimizer_seeds must contain one seed per profile")
    if switch_profiles is None:
        switch_profiles = [Plant.sample_switch_profile(np.random.default_rng(180_000_000 + i),
                                                       {key: value[i:i + 1]
                                                        for key, value in params.items()})
                           for i in range(profile_count)]
        switch_params = {key: np.concatenate([profile[key] for profile in switch_profiles], axis=0)
                         for key in switch_profiles[0]}
    else:
        Plant.validate_params(switch_profiles)
        switch_params = switch_profiles
    rows = []
    metadata = []
    for index in range(profile_count):
        one_profile = {key: value[index:index + 1].copy() for key, value in params.items()}
        one_switch = {key: value[index:index + 1].copy() for key, value in switch_params.items()}
        gains, row_metadata = tune_pid(
            one_profile, np.asarray(noise_seeds)[index:index + 1],
            optimizer_seed=int(optimizer_seeds[index]), robust=False, budget=budget,
            switch_params=one_switch, horizon=horizon)
        rows.append(gains)
        metadata.append(row_metadata)
    return np.stack(rows), metadata
