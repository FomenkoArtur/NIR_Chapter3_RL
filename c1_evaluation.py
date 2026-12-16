"""Paired profile-cluster evaluation utilities for C1 train/validation splits."""

from __future__ import annotations

import numpy as np

import c1_rollouts as Rollouts
import c1_tuning as Tuning
import plant_c1 as Plant
from c1_controllers import C1ScheduledPID
from c1_policy import C1CNNController


def _profile_gain_matrix(gains, profile_count):
    value = np.asarray(gains, dtype=float)
    if value.shape == (3, Plant.N_X):
        value = np.broadcast_to(value, (profile_count, 3, Plant.N_X)).copy()
    if value.shape != (profile_count, 3, Plant.N_X) or not np.isfinite(value).all():
        raise ValueError(f"gains must have shape (3,8) or ({profile_count},3,8)")
    return value


def _run_controller(params, switch_params, scenarios, seeds, profile_gains,
                    switch_gains=None, policy=None, horizon=Rollouts.HORIZON):
    batch = Tuning.build_rollout_batch(params, seeds, scenarios,
                                       switch_params=switch_params)
    env = Rollouts.C1Environment(batch.params, batch.scenarios, batch.noise_seeds,
                                 horizon=horizon, switch_params=batch.switch_params)
    if policy is not None:
        controller = C1CNNController(policy, device="cpu")
    else:
        initial = _profile_gain_matrix(profile_gains, params["K"].shape[0])
        target = initial if switch_gains is None else _profile_gain_matrix(
            switch_gains, params["K"].shape[0])
        controller = C1ScheduledPID(initial, target, batch.profile_indices, batch.scenarios)
    rows = Rollouts.run_controller(env, controller)
    for row, profile_index in zip(rows, batch.profile_indices):
        row["profile_index"] = int(profile_index)
    return rows


def evaluate_paired(params, switch_params, fixed_gains, profile_gains, switch_gains,
                    noise_seeds, *, policy=None, scenarios=Rollouts.SCENARIOS,
                    horizon=Rollouts.HORIZON):
    """Evaluate fixed PID, switch-aware matched PID, and optional CNN on common seeds.

    `noise_seeds` has shape (profiles, scenarios, repeats). Profile clusters, not
    individual scenario/repeat rows, are the aggregation unit.
    """
    Plant.validate_params(params)
    Plant.validate_params(switch_params)
    count = params["K"].shape[0]
    scenarios = tuple(scenarios)
    seeds = np.asarray(noise_seeds)
    if seeds.ndim != 3 or seeds.shape[:2] != (count, len(scenarios)) or seeds.shape[2] < 1:
        raise ValueError("noise_seeds must have shape (profiles, scenarios, repeats)")
    if not np.isfinite(seeds).all() or np.any(seeds != np.floor(seeds)):
        raise ValueError("noise_seeds must contain finite integer values")
    fixed_rows, matched_rows, cnn_rows = [], [], []
    for repeat in range(seeds.shape[2]):
        paired = seeds[:, :, repeat]
        fixed_rows.append(_run_controller(params, switch_params, scenarios, paired,
                                          fixed_gains, horizon=horizon))
        matched_rows.append(_run_controller(params, switch_params, scenarios, paired,
                                            profile_gains, switch_gains, horizon=horizon))
        if policy is not None:
            cnn_rows.append(_run_controller(params, switch_params, scenarios, paired,
                                            None, None, policy=policy, horizon=horizon))
    return {
        "fixed": _aggregate_profile_rows(fixed_rows, count, scenarios),
        "profile_tuned": _aggregate_profile_rows(matched_rows, count, scenarios),
        "cnn": None if policy is None else _aggregate_profile_rows(cnn_rows, count, scenarios),
        "paired_repeats": int(seeds.shape[2]),
        "profile_count": count,
    }


def _aggregate_profile_rows(repeats, profile_count, scenarios):
    result = []
    safe_mean = lambda values: (float(np.mean(values))
                                if len(values) and np.isfinite(np.asarray(values, dtype=float)).all()
                                else None)
    for profile_index in range(profile_count):
        rows = [row for repeat in repeats for row in repeat
                if row["profile_index"] == profile_index]
        by_scenario = {name: [row for row in rows if row["scenario"] == name]
                       for name in scenarios}
        active = [row for name, scenario_rows in by_scenario.items() if name != "S4"
                  for row in scenario_rows]
        quiet = by_scenario.get("S4", [])
        result.append({
            "profile_index": profile_index,
            "primary_iae": safe_mean([row["IAE"] for row in active]),
            "divergence": bool(any(row["divergence"] for row in rows)),
            "false_action_s4": safe_mean([row["FA"] for row in quiet]) if quiet else 0.0,
            "tail_bias": safe_mean([row["tail_bias"] for row in active]),
            "scenario_iae": {name: [float(row["IAE"]) if np.isfinite(row["IAE"]) else None
                                     for row in scenario_rows]
                             for name, scenario_rows in by_scenario.items()},
        })
    return result


def gap_closure(fixed_rows, reference_rows, candidate_rows):
    """Ratio-of-means IAE gap closure with an explicit undefined denominator."""
    if not (len(fixed_rows) == len(reference_rows) == len(candidate_rows)) or not fixed_rows:
        raise ValueError("gap closure requires non-empty paired profile rows")
    fixed = np.asarray([row["primary_iae"] for row in fixed_rows], dtype=float)
    reference = np.asarray([row["primary_iae"] for row in reference_rows], dtype=float)
    candidate = np.asarray([row["primary_iae"] for row in candidate_rows], dtype=float)
    denominator = float(fixed.mean() - reference.mean())
    if (not np.isfinite(fixed).all() or not np.isfinite(reference).all()
            or not np.isfinite(candidate).all() or not np.isfinite(denominator)):
        return {"status": "UNDEFINED", "denominator": None}
    if denominator <= 0.0:
        return {"status": "UNDEFINED", "denominator": denominator}
    closure = float((fixed.mean() - candidate.mean()) / denominator)
    profile_denominators = fixed - reference
    profile_closures = [
        float((fixed[index] - candidate[index]) / profile_denominators[index])
        if profile_denominators[index] > 0.0 else None
        for index in range(len(fixed))
    ]
    return {
        "status": "DEFINED",
        "closure_ratio_of_means": closure,
        "median_profile_closure": (float(np.median([value for value in profile_closures
                                                      if value is not None]))
                                   if any(value is not None for value in profile_closures) else None),
        "denominator": denominator,
        "mean_iae_fixed": float(fixed.mean()),
        "mean_iae_reference": float(reference.mean()),
        "mean_iae_candidate": float(candidate.mean()),
        "profile_closure": profile_closures,
    }
