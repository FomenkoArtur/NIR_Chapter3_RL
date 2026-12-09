"""Design-only CMA-ES audit of the B4 robust PID against per-profile PID tuning.

This diagnostic reuses the already published B4 design profiles, but uses
separate sensor-noise seeds for optimization and paired evaluation. It does not
read qualification/control/final profiles and is not a new qualification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import cma
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import plant_reduced_b4 as B4
from h4_b4_experts import IncrementalB4PID, incremental_pid_gains
from h4_b4_rollouts import (
    HORIZON,
    SCENARIOS,
    B4RolloutEnvironment,
    _profile_hash,
    expand_profile_scenarios,
)
from h4_b4_structural_design import sample_structural_profiles
from h4_b4_structural_fallback import ROBUST_POPULATION, _ratio_bootstrap

ROBUST_TUNING_PATH = ROOT / "diagnostics" / "h4_b4_structural_robust_pid_tuning_20261209.json"
ROBUST_PROFILE_SEEDS = tuple(88_600_000 + class_id * 100 for class_id in range(4))
PROFILES_PER_CLASS = 6
TUNING_SENSOR_SEED_START = 88_900_000
EVALUATION_SENSOR_SEED_START = 93_000_000
BOOTSTRAP_SEED = 93_500_001
BOOTSTRAP_REPLICATES = 10_000
GAIN_BOUNDS = (0.01, 12.0)
EVAL_BUDGET = 1_000


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def design_profiles():
    """Regenerate the exact 24 B4 iteration-3 profiles used for robust tuning."""
    groups = [sample_structural_profiles(seed, PROFILES_PER_CLASS, iteration=3)
              for seed in ROBUST_PROFILE_SEEDS]
    profiles = {key: np.concatenate([group[key] for group in groups], axis=0)
                for key in groups[0]}
    expected = json.loads(ROBUST_TUNING_PATH.read_text(encoding="utf-8"))
    actual_ids = [_profile_hash(profiles, index) for index in range(PROFILES_PER_CLASS * 4)]
    if actual_ids != expected.get("design", {}).get("profile_ids"):
        raise ValueError("regenerated B4 design profiles do not match the robust tuning artifact")
    return profiles


def _validate_population(log_population):
    population = np.asarray(log_population, dtype=float)
    if population.ndim != 2 or population.shape[1] != 3 * B4.N_X:
        raise ValueError(f"population must have shape (n, {3 * B4.N_X})")
    if not len(population) or not np.isfinite(population).all():
        raise ValueError("population must be nonempty and finite")
    low, high = np.log(GAIN_BOUNDS)
    if np.any(population < low - 1e-12) or np.any(population > high + 1e-12):
        raise ValueError("population contains gains outside the registered bounds")
    return population


def _simulate_gain_population(log_population, profile, sensor_seed_start):
    """Score channel-wise PID candidates on one profile and the five registered scenarios."""
    population = _validate_population(log_population)
    count = len(population)
    profile_batch = {key: value.copy() for key, value in profile.items()}
    expanded, scenarios, sensor_seeds, _ = expand_profile_scenarios(
        profile_batch, SCENARIOS, sensor_seed_start)
    expanded = {key: np.tile(value, (count,) + (1,) * (value.ndim - 1))
                for key, value in expanded.items()}
    scenarios = scenarios * count
    sensor_seeds = sensor_seeds * count
    env = B4RolloutEnvironment(expanded, scenarios, sensor_seeds, horizon=HORIZON,
                               split="design", candidate_frozen=False)

    gains = np.exp(population).reshape(count, 3, B4.N_X)
    gains = np.repeat(gains, len(SCENARIOS), axis=0)
    controller = IncrementalB4PID({name: gains[:, index, :]
                                   for index, name in enumerate(("kp", "ki", "kd"))},
                                  name="b5_individual_cmaes_pid")
    controller.reset(env.batch_size)
    for tick in range(HORIZON - 1):
        env.step(controller.act(env.error, env.previous_applied, tick))

    episode_iae = np.abs(env.error_history).sum(axis=(1, 2)).reshape(count, len(SCENARIOS))
    episode_diverged = env.diverged.reshape(count, len(SCENARIOS))
    scores = episode_iae.mean(axis=1) + 1e6 * episode_diverged.mean(axis=1)
    return scores, {"episode_iae": episode_iae, "episode_diverged": episode_diverged}


def tune_profile_pid(profile, profile_index, *, max_evaluations=EVAL_BUDGET):
    """Tune one profile's 24 channel-wise gains with the registered CMA-ES setup."""
    if int(max_evaluations) != max_evaluations or max_evaluations < ROBUST_POPULATION:
        raise ValueError("max_evaluations must be an integer >= the CMA-ES population size")
    if max_evaluations % ROBUST_POPULATION:
        raise ValueError("max_evaluations must be a whole number of CMA-ES populations")

    expert = incremental_pid_gains(profile)
    x0_gains = np.stack([np.asarray(values, dtype=float)[0] for values in expert])
    x0_gains = np.clip(x0_gains, *GAIN_BOUNDS)
    x0 = np.log(x0_gains.reshape(-1))
    lower = np.full(3 * B4.N_X, np.log(GAIN_BOUNDS[0]))
    upper = np.full(3 * B4.N_X, np.log(GAIN_BOUNDS[1]))
    strategy = cma.CMAEvolutionStrategy(x0, 0.5, {
        "bounds": [lower.tolist(), upper.tolist()],
        "seed": 93_100_000 + int(profile_index),
        "popsize": ROBUST_POPULATION,
        "maxiter": int(max_evaluations) // ROBUST_POPULATION,
        "maxfevals": int(max_evaluations),
        "verb_disp": 0,
        "verb_log": 0,
        "verbose": -9,
    })

    seed_start = TUNING_SENSOR_SEED_START + int(profile_index) * len(SCENARIOS)
    evaluations = 0
    best_log_gains = x0.copy()
    best_score = float("inf")
    while not strategy.stop():
        candidates = strategy.ask()
        scores, _ = _simulate_gain_population(candidates, profile, seed_start)
        strategy.tell(candidates, scores.tolist())
        evaluations += len(candidates)
        candidate_index = int(np.argmin(scores))
        if float(scores[candidate_index]) < best_score:
            best_score = float(scores[candidate_index])
            best_log_gains = np.asarray(candidates[candidate_index], dtype=float).copy()
        if evaluations >= max_evaluations:
            break

    gains = np.exp(best_log_gains).reshape(3, B4.N_X)
    if not np.isfinite(gains).all() or gains.min() < GAIN_BOUNDS[0] or gains.max() > GAIN_BOUNDS[1]:
        raise RuntimeError("CMA-ES returned gains outside the registered finite bounds")
    return {name: gains[index].tolist()
            for index, name in enumerate(("kp", "ki", "kd"))}, {
                "objective_iae_with_divergence_penalty": best_score,
                "evaluations": evaluations,
                "optimizer_seed": 93_100_000 + int(profile_index),
                "tuning_sensor_seed_start": seed_start,
            }


def _evaluate_gains(profile, gains, profile_index, repeats=4):
    if int(repeats) != repeats or repeats < 2:
        raise ValueError("repeats must be an integer >= 2")
    tiled_profile = {key: np.repeat(value, repeats, axis=0) for key, value in profile.items()}
    seed_start = EVALUATION_SENSOR_SEED_START + int(profile_index) * 1_000
    expanded, scenarios, sensor_seeds, _ = expand_profile_scenarios(
        tiled_profile, SCENARIOS, seed_start)
    env = B4RolloutEnvironment(expanded, scenarios, sensor_seeds, horizon=HORIZON,
                               split="design", candidate_frozen=False)
    controller = IncrementalB4PID(gains, name="b5_paired_design_evaluation")
    controller.reset(env.batch_size)
    for tick in range(HORIZON - 1):
        env.step(controller.act(env.error, env.previous_applied, tick))
    episode_iae = np.abs(env.error_history).sum(axis=(1, 2)).reshape(repeats, len(SCENARIOS))
    return episode_iae.mean(axis=1), env.diverged.reshape(repeats, len(SCENARIOS)).any(axis=1)


def _bootstrap_ratio(numerator, denominator, seed, replicates=BOOTSTRAP_REPLICATES):
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    if numerator.ndim != 1 or denominator.shape != numerator.shape or len(numerator) < 2:
        raise ValueError("paired profile metric arrays must be one-dimensional and have at least two profiles")
    if not np.isfinite(numerator).all() or not np.isfinite(denominator).all():
        raise ValueError("profile metrics must be finite")
    denominator_mean = float(denominator.mean())
    if denominator_mean <= 0.0:
        raise ValueError("denominator mean must be positive")
    point = float(numerator.mean() / denominator_mean)
    rng = np.random.default_rng(int(seed))
    indices = rng.integers(0, len(numerator), size=(int(replicates), len(numerator)))
    ratios = numerator[indices].mean(axis=1) / denominator[indices].mean(axis=1)
    return {"ratio_of_profile_means": point,
            "profile_cluster_bootstrap_ci95": [float(np.quantile(ratios, 0.025)),
                                                float(np.quantile(ratios, 0.975))],
            "bootstrap_replicates": int(replicates), "bootstrap_seed": int(seed),
            "profile_count": int(len(numerator))}


def run_audit(*, max_evaluations=EVAL_BUDGET, repeats=4):
    tuning = json.loads(ROBUST_TUNING_PATH.read_text(encoding="utf-8"))
    if tuning.get("status") != "DEVELOPMENT_ONLY":
        raise ValueError("robust PID tuning artifact is not marked development-only")
    expected_sources = tuning.get("source_hashes", {})
    current_sources = {
        "h4_b4_structural_fallback.py": ROOT / "h4_b4_structural_fallback.py",
        "h4_b4_structural_design.py": ROOT / "h4_b4_structural_design.py",
        "plant_reduced_b4.py": ROOT / "plant_reduced_b4.py",
        "h4_b4_rollouts.py": ROOT / "h4_b4_rollouts.py",
        "h4_b4_experts.py": ROOT / "h4_b4_experts.py",
    }
    for name, path in current_sources.items():
        if expected_sources.get(name) != sha256_file(path):
            raise ValueError(f"robust tuning source hash mismatch: {name}")

    profiles = design_profiles()
    profile_count = profiles["K"].shape[0]
    robust_gains = {name: float(value) for name, value in tuning["gains"].items()}
    individual_gains = []
    tuning_metadata = []
    per_profile = []
    for index in range(profile_count):
        profile = {key: value[index:index + 1].copy() for key, value in profiles.items()}
        gains, metadata = tune_profile_pid(profile, index, max_evaluations=max_evaluations)
        individual_gains.append(gains)
        tuning_metadata.append(metadata)

    robust_iae, individual_iae, robust_diverged, individual_diverged = [], [], [], []
    for index in range(profile_count):
        profile = {key: value[index:index + 1].copy() for key, value in profiles.items()}
        fixed_values, fixed_bad = _evaluate_gains(profile, robust_gains, index, repeats)
        tuned_values, tuned_bad = _evaluate_gains(profile, individual_gains[index], index, repeats)
        robust_iae.append(float(fixed_values.mean()))
        individual_iae.append(float(tuned_values.mean()))
        robust_diverged.append(bool(fixed_bad.any()))
        individual_diverged.append(bool(tuned_bad.any()))
        per_profile.append({
            "profile_index": index,
            "profile_sha256": _profile_hash(profiles, index),
            "class_ids": np.asarray(profiles["class_id"][index], dtype=int).tolist(),
            "robust_pid_mean_IAE": float(fixed_values.mean()),
            "individual_pid_mean_IAE": float(tuned_values.mean()),
            "robust_pid_diverged": bool(fixed_bad.any()),
            "individual_pid_diverged": bool(tuned_bad.any()),
            "individual_gains": individual_gains[index],
            "tuning": tuning_metadata[index],
        })

    robust_iae = np.asarray(robust_iae)
    individual_iae = np.asarray(individual_iae)
    ratio = _bootstrap_ratio(robust_iae, individual_iae, BOOTSTRAP_SEED)
    source_hashes = {name: sha256_file(path) for name, path in current_sources.items()}
    return {
        "schema": "b5-individual-pid-cmaes-design-audit-v1",
        "status": "DESIGN_ONLY_DIAGNOSTIC",
        "scope": "24 previously used B4 iteration-3 design profiles only; no qualification or sealed split",
        "objective": "mean total IAE over S1-S5 plus 1e6 times divergence fraction",
        "controller_comparison": "one frozen scalar kp/ki/kd triplet shared by all channels versus profile-specific channel-wise kp/ki/kd vectors",
        "optimizer": {"name": "CMA-ES", "population": ROBUST_POPULATION,
                      "evaluations_per_individual_profile": int(max_evaluations),
                      "individual_dimension": 3 * B4.N_X,
                      "gain_bounds": list(GAIN_BOUNDS)},
        "seed_policy": {"profile_seeds_reused_for_design_only": list(ROBUST_PROFILE_SEEDS),
                        "tuning_sensor_seed_start": TUNING_SENSOR_SEED_START,
                        "evaluation_sensor_seed_start": EVALUATION_SENSOR_SEED_START,
                        "evaluation_repeats_per_profile": int(repeats),
                        "bootstrap_seed": BOOTSTRAP_SEED,
                        "independent_evaluation_noise": True},
        "robust_pid_gains": robust_gains,
        "summary": {
            "profile_count": int(profile_count),
            "robust_pid_mean_IAE": float(robust_iae.mean()),
            "individual_pid_mean_IAE": float(individual_iae.mean()),
            "robust_over_individual_ratio": ratio,
            "robust_pid_divergences": int(sum(robust_diverged)),
            "individual_pid_divergences": int(sum(individual_diverged)),
            "profiles_where_robust_iae_ge_individual": int(np.sum(robust_iae >= individual_iae)),
        },
        "profiles": per_profile,
        "limitations": [
            "Profile selection and the unified robust PID were both based on these design profiles; this paired evaluation is descriptive and selection-biased.",
            "The per-profile controller has 24 free gains while the unified controller has 3; both use 1000 CMA-ES objective evaluations, so optimization convergence is not guaranteed equally.",
            "The interval resamples design profiles only and is not an independent population qualification or proof that the individual PID is a global upper bound.",
            "No learner, qualification, control/final, Level-1/2 transfer, or N=300 data were accessed.",
        ],
        "access": {"learner": False, "qualification": False, "control": False,
                   "final": False, "level_1_or_2": False, "n300": False},
        "source_hashes": source_hashes,
    }


def _write_json_create_only(path, payload):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite diagnostic artifact: {path}")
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluations", type=int, default=EVAL_BUDGET)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "diagnostics" / "b5_individual_pid_design_audit_20261209.json")
    args = parser.parse_args(argv)
    report = run_audit(max_evaluations=args.evaluations, repeats=args.repeats)
    _write_json_create_only(args.output, report)
    summary = report["summary"]
    print(f"wrote design-only audit to {args.output}")
    print(f"robust/individual mean IAE ratio={summary['robust_over_individual_ratio']['ratio_of_profile_means']:.4f}; "
          f"95% profile bootstrap CI={summary['robust_over_individual_ratio']['profile_cluster_bootstrap_ci95']}")
    print(f"divergences robust/individual={summary['robust_pid_divergences']}/"
          f"{summary['individual_pid_divergences']}")


if __name__ == "__main__":
    main()
