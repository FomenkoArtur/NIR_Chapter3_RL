"""Post-hoc B4 baseline-only fallback: one robust PID and one-use qualification."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

import plant_reduced_b4 as B4
from h4_b4_experts import (
    IncrementalB4PID,
    frozen_nominal_params,
    incremental_pid_gains,
)
from h4_b4_rollouts import HORIZON, SCENARIOS, B4RolloutEnvironment, expand_profile_scenarios
from h4_b4_structural_design import (
    DESIGN_ITERATIONS,
    _class_representative_gains,
    _ratio_bootstrap,
    sample_structural_profiles,
)

ROOT = Path(__file__).resolve().parent
ITERATION = 3
ROBUST_DESIGN_PROFILE_COUNT = 24
ROBUST_CMA_SEED = 88_950_001
ROBUST_SENSOR_SEED_START = 88_900_000
ROBUST_EVAL_BUDGET = 1_000
ROBUST_POPULATION = 10
FAMILY_SEED_START = 89_000_000
FAMILY_SENSOR_SEED_START = 89_010_000
CROSS_PROFILE_SEED_START = 89_100_000
CROSS_SENSOR_SEED_START = 89_200_000
BOOTSTRAP_FAMILY_SEED = 89_240_001
BOOTSTRAP_CROSS_SEED = 89_240_011
FAMILY_PROFILE_COUNT = 60
CROSS_PROFILES_PER_CLASS = 40
LOWER_RATIO_REQUIRED = 1.5


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path, payload):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite B4 fallback result: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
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


def _profile_metrics(params, sensor_seed_start, gains, target_class=None):
    expanded, scenarios, sensor_seeds, base_indices = expand_profile_scenarios(
        params, SCENARIOS, sensor_seed_start)
    env = B4RolloutEnvironment(expanded, scenarios, sensor_seeds, horizon=HORIZON,
                               split="qualification", candidate_frozen=False)
    controller_gains = gains(expanded) if callable(gains) else gains
    controller = IncrementalB4PID(controller_gains, name="b4_structural_fallback")
    controller.reset(env.batch_size)
    target_mask = np.ones_like(expanded["class_id"], dtype=bool)
    if target_class is not None:
        target_mask = expanded["class_id"] == int(target_class)
        if not np.all(target_mask.sum(axis=1) == 2):
            raise RuntimeError("cross-tuning profiles must contain two target-class channels")
    for tick in range(HORIZON - 1):
        requested = controller.act(env.error, env.previous_applied, tick)
        if target_class is not None:
            requested = np.where(target_mask, requested, env.previous_applied)
        env.step(requested)
    channel_episode_iae = np.abs(env.error_history).sum(axis=1) * target_mask
    profile_count = int(np.max(base_indices)) + 1
    totals = np.zeros((profile_count, B4.N_X), dtype=float)
    scenario_counts = np.zeros(profile_count, dtype=np.int64)
    divergence = np.zeros(profile_count, dtype=bool)
    for episode, profile_index in enumerate(base_indices):
        totals[profile_index] += channel_episode_iae[episode]
        scenario_counts[profile_index] += 1
        divergence[profile_index] |= bool(env.diverged[episode])
    if np.any(scenario_counts != len(SCENARIOS)):
        raise RuntimeError("unexpected number of scenarios per qualification profile")
    return totals / scenario_counts[:, None], divergence


def _population_objective(log_population, base_params, scenarios, sensor_seeds):
    population = np.asarray(log_population, dtype=float)
    if population.ndim != 2 or population.shape[1] != 3:
        raise ValueError("CMA-ES candidate population must have shape (population, 3)")
    count = population.shape[0]
    episodes = len(scenarios)
    expanded = {key: np.tile(value, (count,) + (1,) * (value.ndim - 1))
                for key, value in base_params.items()}
    env = B4RolloutEnvironment(expanded, list(scenarios) * count,
                               list(sensor_seeds) * count, horizon=HORIZON,
                               split="design", candidate_frozen=False)
    gains = np.exp(population)
    repeated = np.repeat(gains, episodes, axis=0)
    controller = IncrementalB4PID({key: np.repeat(repeated[:, index, None], B4.N_X, axis=1)
                                   for index, key in enumerate(("kp", "ki", "kd"))},
                                  deadband=0.0, name="b4_unified_cmaes_robust_pid")
    controller.reset(env.batch_size)
    for tick in range(HORIZON - 1):
        env.step(controller.act(env.error, env.previous_applied, tick))
    profile_episode_iae = np.abs(env.error_history).sum(axis=(1, 2)).reshape(count, episodes)
    profile_divergence = env.diverged.reshape(count, episodes)
    objective = profile_episode_iae.mean(axis=1) + 1e6 * profile_divergence.mean(axis=1)
    return objective, {
        "episode_iae": profile_episode_iae,
        "episode_diverged": profile_divergence,
    }


def _robust_design_profiles():
    per_class = ROBUST_DESIGN_PROFILE_COUNT // len(B4.CLASS_NAMES)
    profiles = []
    for class_id in range(len(B4.CLASS_NAMES)):
        group = sample_structural_profiles(
            88_600_000 + class_id * 100, per_class, ITERATION)
        profiles.append({key: value.copy() for key, value in group.items()})
    return {key: np.concatenate([group[key] for group in profiles], axis=0)
            for key in profiles[0]}


def tune_unified_robust_pid(max_evaluations=ROBUST_EVAL_BUDGET, seed=ROBUST_CMA_SEED):
    if int(max_evaluations) != max_evaluations or not ROBUST_POPULATION <= max_evaluations <= ROBUST_EVAL_BUDGET:
        raise ValueError("max_evaluations must be an integer within the registered 10..1000 budget")
    if max_evaluations % ROBUST_POPULATION:
        raise ValueError("max_evaluations must be a whole number of CMA-ES populations")
    import cma

    profiles = _robust_design_profiles()
    base_params, scenarios, sensor_seeds, profile_indices = expand_profile_scenarios(
        profiles, SCENARIOS, ROBUST_SENSOR_SEED_START)
    x0 = np.log(np.asarray([0.6, 0.05, 0.05], dtype=float))
    bounds = [np.full(3, np.log(0.01)).tolist(), np.full(3, np.log(12.0)).tolist()]
    strategy = cma.CMAEvolutionStrategy(x0, 0.5, {
        "bounds": bounds,
        "seed": int(seed),
        "popsize": ROBUST_POPULATION,
        "maxiter": ROBUST_EVAL_BUDGET // ROBUST_POPULATION,
        "maxfevals": int(max_evaluations),
        "verb_disp": 0,
        "verb_log": 0,
        "verbose": -9,
    })
    evaluations = 0
    while not strategy.stop():
        candidates = strategy.ask()
        scores, _ = _population_objective(candidates, base_params, scenarios, sensor_seeds)
        strategy.tell(candidates, scores.tolist())
        evaluations += len(candidates)
        if evaluations >= max_evaluations:
            break
    best = np.asarray(strategy.result.xbest, dtype=float)
    if best.shape != (3,) or not np.isfinite(best).all():
        raise RuntimeError("CMA-ES returned invalid robust PID parameters")
    best_metrics, best_detail = _population_objective(best[None, :], base_params, scenarios, sensor_seeds)
    return {
        "schema": "h4-b4-structural-robust-pid-tuning-v1",
        "status": "DEVELOPMENT_ONLY",
        "class_family_iteration": ITERATION,
        "ranges": DESIGN_ITERATIONS[ITERATION],
        "gains": dict(zip(("kp", "ki", "kd"), np.exp(best).tolist())),
        "cma": {"seed": int(seed), "population": ROBUST_POPULATION,
                "max_evaluations": int(max_evaluations), "actual_evaluations": int(evaluations),
                "log_gain_bounds": [float(np.log(0.01)), float(np.log(12.0))],
                "objective": "mean total IAE over 24 design profiles x S1-S5 plus 1e6 times divergence fraction"},
        "design": {"profile_seeds_reused_from_iteration_3": [
                       f"{88_600_000 + class_id * 100}..{88_600_000 + class_id * 100 + 5}"
                       for class_id in range(4)],
                   "sensor_seed_start": ROBUST_SENSOR_SEED_START,
                   "profile_ids": list(dict.fromkeys(
                       B4RolloutEnvironment(base_params, scenarios, sensor_seeds,
                                            split="design").profile_ids)),
                   "expanded_scenario_profile_indices": profile_indices.tolist()},
        "fit": {"best_objective": float(best_metrics[0]),
                "mean_total_IAE": float(best_detail["episode_iae"].mean()),
                "divergent_episodes": int(best_detail["episode_diverged"].sum())},
        "source_hashes": {
            "h4_b4_structural_fallback.py": sha256_file(__file__),
            "h4_b4_structural_design.py": sha256_file(ROOT / "h4_b4_structural_design.py"),
            "plant_reduced_b4.py": sha256_file(ROOT / "plant_reduced_b4.py"),
            "h4_b4_rollouts.py": sha256_file(ROOT / "h4_b4_rollouts.py"),
            "h4_b4_experts.py": sha256_file(ROOT / "h4_b4_experts.py"),
        },
        "access": {"learner": False, "control": False, "final": False,
                   "level_1_or_2": False, "n300": False},
    }


def qualify_path2(robust_tuning_path, protocol_path, expected_protocol_sha256):
    tuning_path = Path(robust_tuning_path)
    protocol_path = Path(protocol_path)
    tuning = json.loads(tuning_path.read_text(encoding="utf-8"))
    tuning_sha256 = sha256_file(tuning_path)
    if tuning.get("status") != "DEVELOPMENT_ONLY" or tuning.get("class_family_iteration") != ITERATION:
        raise ValueError("robust PID tuning artifact is not a valid development-only iteration-3 result")
    if tuning.get("cma", {}).get("actual_evaluations", 0) > ROBUST_EVAL_BUDGET:
        raise ValueError("robust tuning exceeded the preregistered CMA-ES evaluation budget")
    protocol_sha = expected_protocol_sha256.lower()
    if len(protocol_sha) != 64 or any(character not in "0123456789abcdef" for character in protocol_sha):
        raise ValueError("expected protocol SHA-256 must be a 64-digit hexadecimal digest")
    if sha256_file(protocol_path) != protocol_sha:
        raise ValueError("published protocol hash does not match the supplied protocol file")
    expected_sources = {
        "h4_b4_structural_fallback.py": sha256_file(__file__),
        "h4_b4_structural_design.py": sha256_file(ROOT / "h4_b4_structural_design.py"),
        "plant_reduced_b4.py": sha256_file(ROOT / "plant_reduced_b4.py"),
        "h4_b4_rollouts.py": sha256_file(ROOT / "h4_b4_rollouts.py"),
        "h4_b4_experts.py": sha256_file(ROOT / "h4_b4_experts.py"),
    }
    for source, expected_hash in expected_sources.items():
        if tuning.get("source_hashes", {}).get(source) != expected_hash:
            raise ValueError(f"robust tuning source hash mismatch: {source}")
    if int(tuning.get("cma", {}).get("seed", -1)) != ROBUST_CMA_SEED:
        raise ValueError("robust tuning optimizer seed differs from the preregistered seed")

    nominal = frozen_nominal_params()
    fixed_gains = dict(zip(("kp", "ki", "kd"), incremental_pid_gains(nominal)))
    robust_gains = tuning["gains"]
    retuned = lambda params: dict(zip(("kp", "ki", "kd"), incremental_pid_gains(params)))

    family_params = sample_structural_profiles(FAMILY_SEED_START, FAMILY_PROFILE_COUNT, ITERATION)
    family_controllers = {
        "fixed_pid": fixed_gains,
        "unified_robust_pid": robust_gains,
        "retuned_expert": retuned,
    }
    family_results = {}
    for name, gains in family_controllers.items():
        values, diverged = _profile_metrics(family_params, FAMILY_SENSOR_SEED_START, gains)
        family_results[name] = {"profile_total_IAE": values.sum(axis=1),
                                "diverged": diverged}
    fixed_ratio = _ratio_bootstrap(family_results["fixed_pid"]["profile_total_IAE"],
                                   family_results["retuned_expert"]["profile_total_IAE"],
                                   BOOTSTRAP_FAMILY_SEED)
    robust_ratio = _ratio_bootstrap(family_results["unified_robust_pid"]["profile_total_IAE"],
                                    family_results["retuned_expert"]["profile_total_IAE"],
                                    BOOTSTRAP_FAMILY_SEED + 1)
    expert_divergence = int(family_results["retuned_expert"]["diverged"].sum())
    fixed_gate = (fixed_ratio.get("status") == "ESTIMATED"
                  and fixed_ratio["lower_one_sided_95"] >= LOWER_RATIO_REQUIRED)
    robust_gate = (robust_ratio.get("status") == "ESTIMATED"
                   and robust_ratio["lower_one_sided_95"] >= LOWER_RATIO_REQUIRED)
    family_gate = (fixed_gate and robust_gate and expert_divergence == 0)

    matrix = {}
    specialist = {name: _class_representative_gains(class_id, ITERATION)
                  for class_id, name in enumerate(B4.CLASS_NAMES)}
    for target_id, target_name in enumerate(B4.CLASS_NAMES):
        params = sample_structural_profiles(
            CROSS_PROFILE_SEED_START + target_id * 100, CROSS_PROFILES_PER_CLASS, ITERATION)
        sensor_start = CROSS_SENSOR_SEED_START + target_id * 10_000
        expert_values, expert_bad = _profile_metrics(params, sensor_start, retuned,
                                                     target_class=target_id)
        target_cells = {}
        for source_name in B4.CLASS_NAMES:
            source_values, source_bad = _profile_metrics(
                params, sensor_start, specialist[source_name], target_class=target_id)
            target_values = source_values.sum(axis=1)
            expert_target = expert_values.sum(axis=1)
            cell_index = target_id * len(B4.CLASS_NAMES) + B4.CLASS_NAMES.index(source_name)
            ratio = _ratio_bootstrap(target_values, expert_target,
                                     BOOTSTRAP_CROSS_SEED + cell_index)
            target_cells[source_name] = {
                **ratio, "status": "DESCRIPTIVE_ONLY",
                "source_controller_divergences": int(source_bad.sum()),
                "target_expert_divergences": int(expert_bad.sum()),
                "profile_IAE_source": target_values.tolist(),
                "profile_IAE_target_expert": expert_target.tolist(),
            }
        matrix[target_name] = target_cells

    fixed_divergence = int(family_results["fixed_pid"]["diverged"].sum())
    robust_divergence = int(family_results["unified_robust_pid"]["diverged"].sum())
    return {
        "schema": "h4-b4-structural-path2-qualification-v1",
        "status": "PASS" if family_gate else "FAIL",
        "protocol_sha256": protocol_sha,
        "robust_tuning_file_sha256": tuning_sha256,
        "robust_tuning_file": tuning_path.as_posix(),
        "qualification_seed_blocks": {
            "family_profiles": [FAMILY_SEED_START, FAMILY_SEED_START + FAMILY_PROFILE_COUNT - 1],
            "family_sensor_start": FAMILY_SENSOR_SEED_START,
            "cross_profiles_per_target_class": CROSS_PROFILES_PER_CLASS,
            "cross_profile_seed_start": CROSS_PROFILE_SEED_START,
            "cross_sensor_seed_start": CROSS_SENSOR_SEED_START,
            "bootstrap_family": BOOTSTRAP_FAMILY_SEED,
            "bootstrap_cross_start": BOOTSTRAP_CROSS_SEED,
            "profile_count_family": FAMILY_PROFILE_COUNT,
            "scenarios": list(SCENARIOS),
        },
        "family_gate": {
            "criterion": "one-sided 95% profile-cluster-bootstrap lower ratio-of-means bound >= 1.5",
            "fixed_pid_vs_retuned_expert": fixed_ratio,
            "unified_robust_pid_vs_retuned_expert": robust_ratio,
            "fixed_pid_mean_IAE": float(family_results["fixed_pid"]["profile_total_IAE"].mean()),
            "robust_pid_mean_IAE": float(family_results["unified_robust_pid"]["profile_total_IAE"].mean()),
            "retuned_expert_mean_IAE": float(family_results["retuned_expert"]["profile_total_IAE"].mean()),
            "fixed_pid_divergences": fixed_divergence,
            "robust_pid_divergences": robust_divergence,
            "expert_divergences": expert_divergence,
            "fixed_pid_pass": bool(fixed_gate),
            "robust_pid_pass": bool(robust_gate),
            "expert_no_divergence_pass": expert_divergence == 0,
        },
        "cross_tuning_matrix_descriptive_only": matrix,
        "summary": {
            "fixed_pid_vs_expert_gate": bool(fixed_gate),
            "unified_robust_pid_vs_expert_gate": bool(robust_gate),
            "expert_zero_divergence_gate": expert_divergence == 0,
            "fallback_baseline_qualification_pass": bool(family_gate),
            "cross_tuning_gate_used": False,
        },
        "access": {"learner": False, "control": False, "final": False,
                   "level_1_or_2": False, "n300": False},
        "source_hashes": {
            "h4_b4_structural_fallback.py": sha256_file(__file__),
            "h4_b4_structural_design.py": sha256_file(ROOT / "h4_b4_structural_design.py"),
            "plant_reduced_b4.py": sha256_file(ROOT / "plant_reduced_b4.py"),
            "h4_b4_rollouts.py": sha256_file(ROOT / "h4_b4_rollouts.py"),
            "h4_b4_experts.py": sha256_file(ROOT / "h4_b4_experts.py"),
        },
    }


__all__ = ["ROBUST_CMA_SEED", "ROBUST_EVAL_BUDGET", "ROBUST_SENSOR_SEED_START",
           "_population_objective", "_profile_metrics", "qualify_path2",
           "tune_unified_robust_pid"]