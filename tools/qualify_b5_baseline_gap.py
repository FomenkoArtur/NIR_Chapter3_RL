"""One-use, baseline-only B5-C comparison of robust and per-profile PID tuning.

Run only after publishing the ``prereg-B5`` freeze.  The shared channel-wise
PID is fitted on design profiles; each individual PID is fitted on its fresh
profile using tuning-noise seeds, and all controllers are compared on separate
held-out noise seeds.  This script never loads learner/checkpoint data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import cma
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import plant_reduced_b4 as B4
from h4_b4_experts import (
    IncrementalB4PID,
    b4_expert_factory,
    build_expert_registry,
    incremental_pid_gains,
)
from h4_b4_rollouts import HORIZON, SCENARIOS, B4RolloutEnvironment, expand_profile_scenarios
from h4_b4_structural_design import sample_structural_profiles

MANIFEST_PATH = ROOT / "diagnostics" / "b5_prerun_manifest_20261209.json"
LOCK_PATH = ROOT / "diagnostics" / "b5_baseline_gap_qualification_20261209.lock"
OUTPUT_PATH = ROOT / "diagnostics" / "b5_baseline_gap_qualification_20261209.json"
PROTOCOL_PATH = "docs/PREREGISTRATION_B5.md"
TAG_NAME = "prereg-B5"
MANIFEST_RELATIVE_PATH = MANIFEST_PATH.relative_to(ROOT).as_posix()
FROZEN_INPUT_PATHS = (
    PROTOCOL_PATH,
    "docs/H4_B5_DECISION_PACKAGE.md",
    "docs/H4_B5_PHYSICAL_DATA_AUDIT.md",
    "docs/H4_B5_INDIVIDUAL_PID_AUDIT.md",
    "docs/H4_B4_PATH2_DESIGN_SENSITIVITY_DELAY128.md",
    "diagnostics/h4_b4_path2_design_sensitivity_delay128_20261209.json",
    "diagnostics/h4_b4_expert_registry.json",
    "diagnostics/b5_individual_pid_design_audit_20261209.json",
    "diagnostics/b5_individual_pid_design_audit_matched_budget_20261209.json",
    "tools/qualify_b5_baseline_gap.py",
    "tools/create_hash_manifest.py",
    "tools/audit_h4_individual_pid.py",
    "tools/analyze_b4_path2_design_sensitivity.py",
    "h4_b4_experts.py",
    "h4_b4_rollouts.py",
    "h4_b4_structural_design.py",
    "h4_b4_structural_fallback.py",
    "plant_reduced_b4.py",
    "requirements.txt",
    "requirements-lock-cpu.txt",
    "ensemble/acceptance/test_b5_baseline_gap_qualification.py",
    "ensemble/acceptance/test_b5_hash_manifest.py",
    "ensemble/acceptance/test_b5_individual_pid_audit.py",
    "ensemble/acceptance/test_b5_design_sensitivity.py",
    "ensemble/acceptance/test_h4_b4_reduced_model.py",
)

PROFILE_COUNT = 40
DESIGN_PROFILE_SEED_START = 94_000_000
DESIGN_SENSOR_SEED_START = 94_100_000
ROBUST_OPTIMIZER_SEED_START = 94_200_000
QUALIFICATION_PROFILE_SEED_START = 95_000_000
INDIVIDUAL_TUNING_SENSOR_SEED_START = 95_100_000
EVALUATION_SENSOR_SEED_START = 95_200_000
INDIVIDUAL_OPTIMIZER_SEED_START = 95_300_000
BOOTSTRAP_SEED_START = 95_400_001

PRIMARY_BUDGET = 1_000
SENSITIVITY_BUDGETS = (500, 2_000)
BUDGETS = (500, PRIMARY_BUDGET, 2_000)
PRIMARY_RESTARTS = 3
SENSITIVITY_RESTARTS = 1
POPULATION = 10
EVALUATION_REPEATS = 4
BOOTSTRAP_REPLICATES = 10_000
GATE_RATIO_LCB = 1.15
GAIN_BOUNDS = (0.01, 12.0)
OBJECTIVE_DIVERGENCE_PENALTY = 1_000_000.0
TARGET_CLASS_IDS = tuple(range(len(B4.CLASS_NAMES)))
CLASS_NAMES = tuple(B4.CLASS_NAMES)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seed_ledger():
    """Return the frozen B5 profile/noise/optimizer/bootstrap allocations."""
    evaluation_count = PROFILE_COUNT * len(SCENARIOS) * EVALUATION_REPEATS
    individual_optimizer_count = PROFILE_COUNT * 10
    return {
        "design_profiles": [DESIGN_PROFILE_SEED_START,
                            DESIGN_PROFILE_SEED_START + PROFILE_COUNT - 1],
        "design_sensor_noise": [DESIGN_SENSOR_SEED_START,
                                DESIGN_SENSOR_SEED_START + PROFILE_COUNT * len(SCENARIOS) - 1],
        "robust_optimizer": [ROBUST_OPTIMIZER_SEED_START,
                             ROBUST_OPTIMIZER_SEED_START + 4],
        "qualification_profiles": [QUALIFICATION_PROFILE_SEED_START,
                                   QUALIFICATION_PROFILE_SEED_START + PROFILE_COUNT - 1],
        "individual_tuning_noise": [INDIVIDUAL_TUNING_SENSOR_SEED_START,
                                     INDIVIDUAL_TUNING_SENSOR_SEED_START
                                     + PROFILE_COUNT * len(SCENARIOS) - 1],
        "held_out_evaluation_noise": [EVALUATION_SENSOR_SEED_START,
                                      EVALUATION_SENSOR_SEED_START + evaluation_count - 1],
        "individual_optimizer": [INDIVIDUAL_OPTIMIZER_SEED_START,
                                 INDIVIDUAL_OPTIMIZER_SEED_START + individual_optimizer_count - 1],
        "bootstrap": [BOOTSTRAP_SEED_START, BOOTSTRAP_SEED_START + 63],
    }


def validate_seed_ledger(ledger=None):
    ledger = seed_ledger() if ledger is None else ledger
    names = tuple(ledger)
    for name in names:
        start, end = ledger[name]
        if int(start) != start or int(end) != end or start < 0 or end < start:
            raise ValueError(f"invalid seed range for {name}")
    for left_index, left in enumerate(names):
        for right in names[left_index + 1:]:
            a0, a1 = ledger[left]
            b0, b1 = ledger[right]
            if max(a0, b0) <= min(a1, b1):
                raise ValueError(f"seed blocks overlap: {left} and {right}")
    return True


def _validate_manifest_entries(entries):
    paths = [item.get("path") for item in entries]
    if len(paths) != len(set(paths)):
        raise ValueError("pre-run manifest contains duplicate paths")
    missing = sorted(set(FROZEN_INPUT_PATHS) - set(paths))
    if missing:
        raise ValueError("pre-run manifest is missing frozen inputs: " + ", ".join(missing))


def verify_prerun_freeze(manifest_path=MANIFEST_PATH, require_tag=True):
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "pre-run-sha256-manifest-v1":
        raise ValueError("unexpected pre-run manifest schema")
    entries = manifest.get("files", [])
    if not entries or not any(item.get("path") == PROTOCOL_PATH for item in entries):
        raise ValueError("pre-run manifest must include the B5 preregistration")
    _validate_manifest_entries(entries)
    current = {}
    for item in entries:
        relative = Path(item["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("manifest contains an unsafe project path")
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        digest = sha256_file(path)
        if digest != item.get("sha256") or path.stat().st_size != item.get("size_bytes"):
            raise ValueError(f"frozen input differs from manifest: {item['path']}")
        current[item["path"]] = digest

    git_head = None
    tag_commit = None
    if require_tag:
        git_head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        tag_commit = subprocess.check_output(
            ["git", "rev-parse", f"refs/tags/{TAG_NAME}^{{commit}}"],
            cwd=ROOT, text=True).strip()
        if git_head != tag_commit:
            raise ValueError("qualification must run at the prereg-B5 tagged commit")
        tagged_paths = set(subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", f"refs/tags/{TAG_NAME}"],
            cwd=ROOT, text=True).splitlines())
        required_tagged_paths = set(FROZEN_INPUT_PATHS) | {MANIFEST_RELATIVE_PATH}
        missing_tagged = sorted(required_tagged_paths - tagged_paths)
        if missing_tagged:
            raise ValueError("prereg-B5 tag is missing frozen inputs: " + ", ".join(missing_tagged))
        tagged_manifest = subprocess.check_output(
            ["git", "show", f"refs/tags/{TAG_NAME}:{MANIFEST_RELATIVE_PATH}"], cwd=ROOT)
        if tagged_manifest != manifest_path.read_bytes():
            raise ValueError("working pre-run manifest differs from the prereg-B5 tagged manifest")
    return {
        "manifest_sha256": sha256_file(manifest_path),
        "protocol_sha256": current[PROTOCOL_PATH],
        "file_sha256": current,
        "git_head": git_head,
        "tag_commit": tag_commit,
    }


def _validate_log_population(log_population):
    population = np.asarray(log_population, dtype=float)
    if population.ndim != 2 or population.shape[1] != 3 * B4.N_X:
        raise ValueError(f"CMA-ES population must have shape (n, {3 * B4.N_X})")
    if len(population) < 1 or not np.isfinite(population).all():
        raise ValueError("CMA-ES population must be nonempty and finite")
    lower, upper = np.log(GAIN_BOUNDS)
    if np.any(population < lower - 1e-12) or np.any(population > upper + 1e-12):
        raise ValueError("CMA-ES population contains gains outside frozen bounds")
    return population


def _optimizer_config_hash(profiles, *, max_evaluations, optimizer_seed, sensor_seed_start, robust):
    profile_ids = [_profile_id(profiles, index) for index in range(profiles["K"].shape[0])]
    payload = {
        "algorithm": "CMA-ES",
        "role": "shared_channelwise_robust_pid" if robust else "per_profile_individual_pid",
        "population": POPULATION,
        "max_evaluations": int(max_evaluations),
        "restarts": PRIMARY_RESTARTS if max_evaluations == PRIMARY_BUDGET else SENSITIVITY_RESTARTS,
        "initial_sigma": 0.5,
        "gain_bounds": list(GAIN_BOUNDS),
        "candidate_dimension": 3 * B4.N_X,
        "objective": "mean total measured IAE across S1-S5 plus 1e6 times divergence fraction",
        "scenarios": list(SCENARIOS),
        "horizon": HORIZON,
        "optimizer_seed": int(optimizer_seed),
        "tuning_noise_seed_start": int(sensor_seed_start),
        "tuning_noise_seed_count": len(profile_ids) * len(SCENARIOS),
        "profile_ids": profile_ids,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _individual_teacher_registry(profile_ids, class_ids, selected_fits):
    if len(profile_ids) != len(selected_fits) or len(class_ids) != len(selected_fits):
        raise ValueError("teacher registry profile, class, and fit counts must match")
    if len(set(profile_ids)) != len(profile_ids):
        raise ValueError("teacher registry profile IDs must be unique")
    rows = []
    for index, fit in enumerate(selected_fits):
        gains = np.asarray(fit["gains"], dtype=float)
        if gains.shape != (3, B4.N_X) or not np.isfinite(gains).all():
            raise ValueError("individual teacher gains must be finite (3, 8) arrays")
        metadata = fit["metadata"]
        rows.append({
            "profile_id": profile_ids[index],
            "class_ids_by_channel": np.asarray(class_ids[index], dtype=int).tolist(),
            "gains": {name: gains[row].tolist() for row, name in enumerate(("kp", "ki", "kd"))},
            "optimizer": "CMA-ES",
            "optimizer_seed": int(metadata["optimizer_seed"]),
            "objective_evaluations": int(metadata["objective_evaluations"]),
            "tuning_noise_seed_start": int(metadata["tuning_noise_seed_start"]),
            "tuning_noise_seed_count": int(metadata["tuning_noise_seed_count"]),
            "optimizer_config_sha256": metadata["optimizer_config_sha256"],
            "best_tuning_objective": float(metadata["best_tuning_objective"]),
        })
    return {
        "schema": "b5-individual-pid-teacher-registry-v1",
        "teacher_role": "per-profile CMA-ES PID for possible future imitation; not a trained learner",
        "simc_role": "secondary descriptive baseline only",
        "selection_rule": "minimum tuning objective among registered restarts; held-out evaluation noise is not used for selection",
        "profiles": rows,
    }


def _profiles(seed_start, count=PROFILE_COUNT):
    if int(count) != count or count < 1:
        raise ValueError("profile count must be a positive integer")
    if int(seed_start) != seed_start or seed_start < 0:
        raise ValueError("profile seed start must be a nonnegative integer")
    return sample_structural_profiles(int(seed_start), int(count), iteration=3, level=0)


def _gain_initial_point(params, robust):
    gain_rows = incremental_pid_gains(params)
    values = np.stack([np.asarray(item, dtype=float) for item in gain_rows], axis=0)
    if robust:
        values = np.exp(np.mean(np.log(np.clip(values, *GAIN_BOUNDS)), axis=1))
    else:
        values = values[:, 0, :]
    values = np.clip(values, *GAIN_BOUNDS)
    return np.log(values.reshape(-1))


def _score_population(log_population, profiles, sensor_seed_start):
    population = _validate_log_population(log_population)
    candidates = len(population)
    profile_count = profiles["K"].shape[0]
    expanded, scenarios, sensor_seeds, _ = expand_profile_scenarios(
        profiles, SCENARIOS, int(sensor_seed_start))
    episodes_per_candidate = len(scenarios)
    tiled = {key: np.tile(value, (candidates,) + (1,) * (value.ndim - 1))
             for key, value in expanded.items()}
    controller_scenarios = scenarios * candidates
    controller_sensor_seeds = sensor_seeds * candidates
    env = B4RolloutEnvironment(tiled, controller_scenarios, controller_sensor_seeds,
                               horizon=HORIZON, split="design", candidate_frozen=False)
    candidate_gains = np.exp(population).reshape(candidates, 3, B4.N_X)
    episode_gains = np.repeat(candidate_gains, episodes_per_candidate, axis=0)
    controller = IncrementalB4PID(
        {name: episode_gains[:, index, :] for index, name in enumerate(("kp", "ki", "kd"))},
        deadband=0.0, name="b5_cmaes_pid_candidate")
    controller.reset(env.batch_size)
    for tick in range(HORIZON - 1):
        env.step(controller.act(env.error, env.previous_applied, tick))

    episode_iae = np.abs(env.error_history).sum(axis=(1, 2)).reshape(
        candidates, profile_count, len(SCENARIOS))
    diverged = env.diverged.reshape(candidates, profile_count, len(SCENARIOS))
    per_profile = episode_iae.mean(axis=2)
    per_profile_diverged = diverged.any(axis=2)
    score = per_profile.mean(axis=1) + OBJECTIVE_DIVERGENCE_PENALTY * diverged.mean(axis=(1, 2))
    return score, {
        "profile_IAE": per_profile,
        "profile_diverged": per_profile_diverged,
        "candidate_divergence_fraction": diverged.mean(axis=(1, 2)),
    }


def _validate_cma_es_budget(max_evaluations, *, infrastructure_smoke=False):
    if infrastructure_smoke:
        if max_evaluations != 2 * POPULATION:
            raise ValueError("infrastructure smoke must use exactly two CMA-ES populations")
        return
    if max_evaluations not in BUDGETS or max_evaluations % POPULATION:
        raise ValueError("CMA-ES budget must be a preregistered multiple of population size")


def _fit_cma_es(profiles, *, max_evaluations, optimizer_seed, sensor_seed_start, robust,
                infrastructure_smoke=False):
    _validate_cma_es_budget(max_evaluations, infrastructure_smoke=infrastructure_smoke)
    start = _gain_initial_point(profiles, robust)
    lower = np.full(3 * B4.N_X, np.log(GAIN_BOUNDS[0]))
    upper = np.full(3 * B4.N_X, np.log(GAIN_BOUNDS[1]))
    strategy = cma.CMAEvolutionStrategy(start, 0.5, {
        "bounds": [lower.tolist(), upper.tolist()],
        "seed": int(optimizer_seed),
        "popsize": POPULATION,
        "maxiter": max_evaluations // POPULATION,
        "maxfevals": int(max_evaluations),
        "verb_disp": 0,
        "verb_log": 0,
        "verbose": -9,
    })
    evaluations = 0
    best_log = None
    best_score = float("inf")
    while evaluations < max_evaluations:
        candidates = np.asarray(strategy.ask(), dtype=float)
        scores, _ = _score_population(candidates, profiles, sensor_seed_start)
        strategy.tell(candidates.tolist(), scores.tolist())
        evaluated = int(len(candidates))
        evaluations += evaluated
        candidate_index = int(np.argmin(scores))
        if float(scores[candidate_index]) < best_score:
            best_score = float(scores[candidate_index])
            best_log = candidates[candidate_index].copy()
    if evaluations != max_evaluations or best_log is None:
        raise RuntimeError("CMA-ES did not consume the exact registered evaluation budget")
    gains = np.exp(best_log).reshape(3, B4.N_X)
    if not np.isfinite(gains).all() or gains.min() < GAIN_BOUNDS[0] or gains.max() > GAIN_BOUNDS[1]:
        raise RuntimeError("CMA-ES returned gains outside the frozen finite bounds")
    return gains, {
        "optimizer_seed": int(optimizer_seed),
        "objective_evaluations": evaluations,
        "best_tuning_objective": float(best_score),
        "gain_bounds": list(GAIN_BOUNDS),
        "tuning_noise_seed_start": int(sensor_seed_start),
        "tuning_noise_seed_count": int(profiles["K"].shape[0] * len(SCENARIOS)),
        "optimizer_config_sha256": _optimizer_config_hash(
            profiles, max_evaluations=max_evaluations, optimizer_seed=optimizer_seed,
            sensor_seed_start=sensor_seed_start, robust=robust),
    }


def _individual_optimizer_seed(profile_index, budget, restart):
    budget_offset = {500: 3, 1_000: restart, 2_000: 4}[int(budget)]
    return INDIVIDUAL_OPTIMIZER_SEED_START + int(profile_index) * 10 + budget_offset


def _robust_optimizer_seed(budget, restart):
    restart_offset = {500: 3, 1_000: restart, 2_000: 4}[int(budget)]
    return ROBUST_OPTIMIZER_SEED_START + restart_offset


def _fit_robust(profiles, budget):
    restart_count = PRIMARY_RESTARTS if budget == PRIMARY_BUDGET else SENSITIVITY_RESTARTS
    fits = []
    for restart in range(restart_count):
        gains, metadata = _fit_cma_es(
            profiles, max_evaluations=budget,
            optimizer_seed=_robust_optimizer_seed(budget, restart),
            sensor_seed_start=DESIGN_SENSOR_SEED_START, robust=True)
        fits.append({"gains": gains, "metadata": metadata})
    return fits


def _fit_individual(profiles, budget):
    restart_count = PRIMARY_RESTARTS if budget == PRIMARY_BUDGET else SENSITIVITY_RESTARTS
    profile_fits = []
    for profile_index in range(profiles["K"].shape[0]):
        one_profile = {key: value[profile_index:profile_index + 1].copy()
                       for key, value in profiles.items()}
        restarts = []
        for restart in range(restart_count):
            gains, metadata = _fit_cma_es(
                one_profile, max_evaluations=budget,
                optimizer_seed=_individual_optimizer_seed(profile_index, budget, restart),
                sensor_seed_start=(INDIVIDUAL_TUNING_SENSOR_SEED_START
                                   + profile_index * len(SCENARIOS)),
                robust=False)
            restarts.append({"gains": gains, "metadata": metadata})
        profile_fits.append(restarts)
    return profile_fits


def _evaluation_batch(profiles, sensor_seed_start=EVALUATION_SENSOR_SEED_START):
    profile_count = profiles["K"].shape[0]
    repeats = EVALUATION_REPEATS
    episodes_per_profile = len(SCENARIOS) * repeats
    indices = np.repeat(np.arange(profile_count), episodes_per_profile)
    expanded = {key: value[indices].copy() for key, value in profiles.items()}
    scenarios = [scenario for _profile in range(profile_count)
                 for scenario in SCENARIOS for _repeat in range(repeats)]
    sensor_seeds = [int(sensor_seed_start + profile * episodes_per_profile
                        + scenario_index * repeats + repeat)
                    for profile in range(profile_count)
                    for scenario_index, _scenario in enumerate(SCENARIOS)
                    for repeat in range(repeats)]
    profile_indices = indices
    return expanded, scenarios, sensor_seeds, profile_indices


def _profile_gain_batches(profile_gains, profile_indices):
    values = np.asarray(profile_gains, dtype=float)
    return {name: values[profile_indices, index, :]
            for index, name in enumerate(("kp", "ki", "kd"))}


def _class_specialist_gains(params, profile_indices, registry):
    class_ids = np.asarray(params["class_id"], dtype=int)
    gains = np.empty((len(class_ids), 3, B4.N_X), dtype=float)
    for profile_index, classes in enumerate(class_ids):
        for channel, class_id in enumerate(classes):
            specialist = registry["class_specialists"][CLASS_NAMES[int(class_id)]]
            for gain_index, name in enumerate(("kp", "ki", "kd")):
                gains[profile_index, gain_index, channel] = specialist[name]
    return {name: gains[:, index, :]
            for index, name in enumerate(("kp", "ki", "kd"))}


def _evaluate_controller(name, profiles, registry, *, common_gains=None, individual_gains=None):
    expanded, scenarios, sensor_seeds, profile_indices = _evaluation_batch(profiles)
    if name == "fixed_pid":
        controller = b4_expert_factory("fixed_nominal_pid", expanded, registry)
    elif name == "simc_expert":
        controller = IncrementalB4PID(
            dict(zip(("kp", "ki", "kd"), incremental_pid_gains(expanded))),
            deadband=0.0, name="b5_simc_expert")
    elif name == "rls_pid":
        controller = b4_expert_factory("rls_pid", expanded, registry)
    elif name == "class_specialists":
        controller = IncrementalB4PID(
            _class_specialist_gains(expanded, profile_indices, registry),
            deadband=0.0, name="b5_frozen_class_specialists")
    elif name == "robust_pid":
        if common_gains is None:
            raise ValueError("robust PID evaluation requires frozen common gains")
        profile_gains = np.broadcast_to(np.asarray(common_gains, dtype=float),
                                        (profiles["K"].shape[0], 3, B4.N_X))
        controller = IncrementalB4PID(
            _profile_gain_batches(profile_gains, profile_indices), deadband=0.0,
            name="b5_shared_channelwise_robust_pid")
    elif name == "individual_pid":
        if individual_gains is None or len(individual_gains) != profiles["K"].shape[0]:
            raise ValueError("individual PID evaluation requires one gain vector per profile")
        controller = IncrementalB4PID(
            _profile_gain_batches(np.asarray(individual_gains), profile_indices),
            deadband=0.0, name="b5_per_profile_cmaes_pid")
    else:
        raise ValueError(f"unknown controller {name!r}")

    env = B4RolloutEnvironment(expanded, scenarios, sensor_seeds, horizon=HORIZON,
                               split="qualification", candidate_frozen=False)
    controller.reset(env.batch_size)
    for tick in range(HORIZON - 1):
        env.step(controller.act(env.error, env.previous_applied, tick))

    profile_count = profiles["K"].shape[0]
    episode_channel_iae = np.abs(env.error_history).sum(axis=1).reshape(
        profile_count, len(SCENARIOS), EVALUATION_REPEATS, B4.N_X).mean(axis=(1, 2))
    profile_total_iae = episode_channel_iae.sum(axis=1)
    profile_class_iae = {}
    for class_id, class_name in enumerate(CLASS_NAMES):
        mask = np.asarray(profiles["class_id"], dtype=int) == class_id
        if not np.all(mask.sum(axis=1) == 2):
            raise RuntimeError("each frozen B4 profile must contain exactly two channels per class")
        profile_class_iae[class_name] = (episode_channel_iae * mask).sum(axis=1)

    episode_diverged = env.diverged.reshape(
        profile_count, len(SCENARIOS), EVALUATION_REPEATS)
    profile_diverged = episode_diverged.any(axis=(1, 2))
    rows = env.episode_rows()
    row_fa = np.asarray([np.nan if row["FA"] is None else row["FA"] for row in rows])
    row_static = np.asarray([row["static"] for row in rows], dtype=float)
    row_saturation = np.asarray([row["saturation_fraction"] for row in rows], dtype=float)
    row_slew = np.asarray([row["slew_limit_fraction"] for row in rows], dtype=float)
    episodes_per_profile = len(SCENARIOS) * EVALUATION_REPEATS
    return {
        "profile_total_IAE": profile_total_iae,
        "profile_class_IAE": profile_class_iae,
        "profile_diverged": profile_diverged,
        "mean_FA": float(np.nanmean(row_fa)) if np.isfinite(row_fa).any() else None,
        "mean_static": float(row_static.mean()),
        "mean_saturation_fraction": float(row_saturation.mean()),
        "mean_slew_limit_fraction": float(row_slew.mean()),
        "profile_count": profile_count,
        "episode_count": profile_count * episodes_per_profile,
    }


def _bootstrap_ratio(numerator, denominator, seed, replicates=BOOTSTRAP_REPLICATES):
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    if (numerator.ndim != 1 or denominator.shape != numerator.shape or len(numerator) < 2
            or not np.isfinite(numerator).all() or not np.isfinite(denominator).all()):
        raise ValueError("bootstrap inputs must be finite profile-cluster IAE arrays")
    if np.any(numerator < 0.0):
        raise ValueError("numerator IAE values must be nonnegative")
    if np.any(denominator <= 0.0):
        raise ValueError("denominator IAE values must be positive")
    point = float(numerator.mean() / denominator.mean())
    rng = np.random.default_rng(int(seed))
    indices = rng.integers(0, len(numerator), size=(int(replicates), len(numerator)))
    numerator_means = numerator[indices].mean(axis=1)
    denominator_means = denominator[indices].mean(axis=1)
    ratios = numerator_means / denominator_means
    return {
        "ratio_of_means": point,
        "profile_cluster_bootstrap_ci95": [float(np.quantile(ratios, 0.025)),
                                            float(np.quantile(ratios, 0.975))],
        "lower_one_sided_95": float(np.quantile(ratios, 0.05)),
        "upper_one_sided_95": float(np.quantile(ratios, 0.95)),
        "profile_clusters": int(len(numerator)),
        "bootstrap_replicates": int(replicates),
        "bootstrap_seed": int(seed),
    }


def _comparison(robust, individual, seed):
    overall = _bootstrap_ratio(robust["profile_total_IAE"],
                               individual["profile_total_IAE"], seed)
    by_class = {}
    for class_index, class_name in enumerate(CLASS_NAMES):
        by_class[class_name] = _bootstrap_ratio(
            robust["profile_class_IAE"][class_name],
            individual["profile_class_IAE"][class_name],
            seed + 1 + class_index)
    return {"overall": overall, "by_class": by_class}


def _qualification_status(primary_comparison, restart_comparisons, individual_divergences):
    restart_points = [item["overall"]["ratio_of_means"] for item in restart_comparisons]
    threshold = GATE_RATIO_LCB
    straddles = min(restart_points) < threshold <= max(restart_points)
    if int(individual_divergences) > 0:
        return "UNDEFINED", "individual retuned PID diverged on at least one profile"
    if straddles:
        return "UNDEFINED", "full-budget restart point estimates straddle the 1.15 margin"
    if primary_comparison["overall"]["lower_one_sided_95"] >= threshold:
        return "PASS", "primary profile-cluster LCB95 meets the proposed 1.15 margin"
    return "FAIL", "primary profile-cluster LCB95 is below the proposed 1.15 margin"


def _serialize_evaluation(result, profile_ids):
    return {
        "mean_IAE": float(np.asarray(result["profile_total_IAE"]).mean()),
        "mean_FA": result["mean_FA"],
        "mean_static": result["mean_static"],
        "mean_saturation_fraction": result["mean_saturation_fraction"],
        "mean_slew_limit_fraction": result["mean_slew_limit_fraction"],
        "diverged_profiles": int(np.asarray(result["profile_diverged"]).sum()),
        "profile_total_IAE": np.asarray(result["profile_total_IAE"], dtype=float).tolist(),
        "profile_class_IAE": {key: np.asarray(value, dtype=float).tolist()
                              for key, value in result["profile_class_IAE"].items()},
        "profile_diverged": np.asarray(result["profile_diverged"], dtype=bool).tolist(),
        "profile_ids": list(profile_ids),
    }


def _lock_attempt():
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "b5-one-use-qualification-lock-v1",
        "created_at_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "status": "ATTEMPT_STARTED",
        "seed_ledger": seed_ledger(),
        "warning": "This create-only marker consumes the single B5-C qualification attempt, including if execution fails.",
    }
    descriptor = os.open(LOCK_PATH, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _atomic_json_create_only(path, payload):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite one-use B5 result: {path}")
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


def _tuning_rollout_budget(budget, profiles, scenarios=len(SCENARIOS), restarts=PRIMARY_RESTARTS):
    return int(budget * profiles * scenarios * restarts)


def _run_budget_sensitivity(design_profiles, qualification_profiles, registry, budget):
    start = time.perf_counter()
    robust_fits = _fit_robust(design_profiles, budget)
    individual_fits = _fit_individual(qualification_profiles, budget)
    evals = []
    for restart, robust_fit in enumerate(robust_fits):
        individual_gains = np.stack([item[restart]["gains"] for item in individual_fits])
        robust_eval = _evaluate_controller(
            "robust_pid", qualification_profiles, registry, common_gains=robust_fit["gains"])
        individual_eval = _evaluate_controller(
            "individual_pid", qualification_profiles, registry, individual_gains=individual_gains)
        evals.append({"robust": robust_eval, "individual": individual_eval,
                      "robust_fit": robust_fit, "individual_fits": [item[restart] for item in individual_fits]})
    restart_count = len(evals)
    if budget == PRIMARY_BUDGET:
        robust_selected_index = int(np.argmin([item["robust_fit"]["metadata"]["best_tuning_objective"]
                                               for item in evals]))
        individual_selected = []
        for profile_index, profile_restarts in enumerate(individual_fits):
            selected = min(profile_restarts,
                           key=lambda item: item["metadata"]["best_tuning_objective"])
            individual_selected.append(selected["gains"])
        selected_individual_gains = np.asarray(individual_selected, dtype=float)
        selected_robust_fit = robust_fits[robust_selected_index]
        selected_robust_eval = _evaluate_controller(
            "robust_pid", qualification_profiles, registry,
            common_gains=selected_robust_fit["gains"])
        selected_individual_eval = _evaluate_controller(
            "individual_pid", qualification_profiles, registry,
            individual_gains=selected_individual_gains)
        return {
            "budget": int(budget), "restart_count": restart_count,
            "robust_fits": robust_fits, "individual_fits": individual_fits,
            "restart_evaluations": evals,
            "selected": {"robust_fit_index": robust_selected_index,
                         "robust_fit": selected_robust_fit,
                         "individual_gains": selected_individual_gains,
                         "individual_fits": [min(items, key=lambda fit:
                                                  fit["metadata"]["best_tuning_objective"])
                                               for items in individual_fits],
                         "robust": selected_robust_eval,
                         "individual": selected_individual_eval},
            "elapsed_seconds": time.perf_counter() - start,
        }
    return {
        "budget": int(budget), "restart_count": restart_count,
        "robust_fits": robust_fits, "individual_fits": individual_fits,
        "restart_evaluations": evals,
        "elapsed_seconds": time.perf_counter() - start,
    }


def run_qualification():
    validate_seed_ledger()
    frozen = verify_prerun_freeze(require_tag=True)
    if OUTPUT_PATH.exists():
        raise FileExistsError(f"one-use B5 qualification result already exists: {OUTPUT_PATH}")
    _lock_attempt()
    start = time.perf_counter()

    design_profiles = _profiles(DESIGN_PROFILE_SEED_START)
    qualification_profiles = _profiles(QUALIFICATION_PROFILE_SEED_START)
    _assert_disjoint_profiles(design_profiles, qualification_profiles)
    registry = build_expert_registry()
    profile_ids = [_profile_id(qualification_profiles, index) for index in range(PROFILE_COUNT)]

    outcomes = {}
    for budget in BUDGETS:
        outcomes[budget] = _run_budget_sensitivity(
            design_profiles, qualification_profiles, registry, budget)

    primary = outcomes[PRIMARY_BUDGET]
    selected = primary["selected"]
    individual_teacher_registry = _individual_teacher_registry(
        profile_ids,
        qualification_profiles["class_id"],
        selected["individual_fits"],
    )
    primary_comparison = _comparison(
        selected["robust"], selected["individual"], BOOTSTRAP_SEED_START)
    restart_comparisons = [
        _comparison(item["robust"], item["individual"], BOOTSTRAP_SEED_START + 10 + index * 5)
        for index, item in enumerate(primary["restart_evaluations"])
    ]
    individual_divergences = int(np.asarray(selected["individual"]["profile_diverged"]).sum())
    status, reason = _qualification_status(
        primary_comparison, restart_comparisons, individual_divergences)

    baseline_results = {}
    secondary_controllers = ("fixed_pid", "simc_expert", "rls_pid", "class_specialists")
    for index, name in enumerate(secondary_controllers):
        baseline_results[name] = _evaluate_controller(name, qualification_profiles, registry)

    comparison_to_individual = {}
    for index, (name, result) in enumerate(baseline_results.items()):
        comparison_to_individual[name] = _comparison(
            result, selected["individual"], BOOTSTRAP_SEED_START + 30 + index * 5)

    sensitivity = {}
    for budget in SENSITIVITY_BUDGETS:
        result = outcomes[budget]
        restart = result["restart_evaluations"][0]
        comparison = _comparison(
            restart["robust"], restart["individual"],
            BOOTSTRAP_SEED_START + (50 if budget == 500 else 55))
        sensitivity[str(budget)] = {
            "restart_count": result["restart_count"],
            "robust_vs_individual": comparison,
            "robust_diverged_profiles": int(np.asarray(
                restart["robust"]["profile_diverged"]).sum()),
            "individual_diverged_profiles": int(np.asarray(
                restart["individual"]["profile_diverged"]).sum()),
            "elapsed_seconds": result["elapsed_seconds"],
        }

    design_env, design_scenarios, design_sensor_seeds, _ = expand_profile_scenarios(
        design_profiles, SCENARIOS, DESIGN_SENSOR_SEED_START)
    design_profile_ids = [_profile_id(design_profiles, index) for index in range(PROFILE_COUNT)]
    primary_restart_rows = []
    for index, item in enumerate(primary["restart_evaluations"]):
        primary_restart_rows.append({
            "restart": index,
            "robust_optimizer": item["robust_fit"]["metadata"],
            "individual_optimizer": [fit["metadata"] for fit in item["individual_fits"]],
            "comparison": restart_comparisons[index],
            "robust_diverged_profiles": int(np.asarray(item["robust"]["profile_diverged"]).sum()),
            "individual_diverged_profiles": int(np.asarray(item["individual"]["profile_diverged"]).sum()),
        })

    result_payload = {
        "schema": "b5-c-baseline-gap-qualification-v1",
        "status": status,
        "status_basis": reason,
        "protocol_status": "AUTHOR_DRAFT_SUPERVISOR_CONFIRMATION_PENDING",
        "research_path": "C; A is the registered fallback; B is synthetic stress only",
        "primary_gate": {
            "criterion": "one-sided 95% profile-cluster bootstrap LCB of ratio-of-means IAE_robust/IAE_individual >= 1.15",
            "proposed_threshold": GATE_RATIO_LCB,
            "supervisor_approved": False,
            "comparison": primary_comparison,
            "restart_point_ratios": [item["overall"]["ratio_of_means"]
                                      for item in restart_comparisons],
            "restart_range": [float(min(item["overall"]["ratio_of_means"]
                                         for item in restart_comparisons)),
                              float(max(item["overall"]["ratio_of_means"]
                                        for item in restart_comparisons))],
            "restart_variability_straddles_threshold": (
                min(item["overall"]["ratio_of_means"] for item in restart_comparisons)
                < GATE_RATIO_LCB <= max(item["overall"]["ratio_of_means"]
                                        for item in restart_comparisons)),
            "restart_details": primary_restart_rows,
            "individual_diverged_profiles": individual_divergences,
            "robust_diverged_profiles": int(np.asarray(
                selected["robust"]["profile_diverged"]).sum()),
            "selected_robust_restart": int(selected["robust_fit_index"]),
            "selected_robust_gains": {
                key: np.asarray(selected["robust_fit"]["gains"][index], dtype=float).tolist()
                for index, key in enumerate(("kp", "ki", "kd"))},
            "selected_individual_fit_metadata": [fit["metadata"]
                                                 for fit in selected["individual_fits"]],
            "selected_robust_evaluation": _serialize_evaluation(selected["robust"], profile_ids),
            "selected_individual_evaluation": _serialize_evaluation(selected["individual"], profile_ids),
            "by_class": primary_comparison["by_class"],
        },
        "individual_pid_teacher_registry": individual_teacher_registry,
        "secondary_baselines": {
            name: {
                "evaluation": _serialize_evaluation(result, profile_ids),
                "ratio_to_individual": comparison_to_individual[name],
                "gate_role": "DESCRIPTIVE_ONLY",
            }
            for name, result in baseline_results.items()
        },
        "budget_sensitivity": sensitivity,
        "optimizer_budget": {
            "budgets_per_profile_per_restart": list(BUDGETS),
            "primary_restarts": PRIMARY_RESTARTS,
            "sensitivity_restarts": SENSITIVITY_RESTARTS,
            "population": POPULATION,
            "simulation_rollouts_per_side_primary": _tuning_rollout_budget(
                PRIMARY_BUDGET, PROFILE_COUNT, len(SCENARIOS), PRIMARY_RESTARTS),
            "robust_candidate_dimension": 3 * B4.N_X,
            "individual_candidate_dimension": 3 * B4.N_X,
            "objective": "mean total measured IAE across S1-S5 plus 1e6 times divergence fraction",
            "gain_bounds": list(GAIN_BOUNDS),
            "common_random_numbers_within_each_tuning_objective": True,
            "individual_pid_uses_profile_parameters_for_retuning": True,
            "tuning_noise_independent_of_held_out_evaluation_noise": True,
        },
        "seed_ledger": seed_ledger(),
        "profile_counts": {"design": PROFILE_COUNT, "qualification_clusters": PROFILE_COUNT,
                            "evaluation_repeats_per_profile_scenario": EVALUATION_REPEATS,
                            "scenarios": list(SCENARIOS), "level": 0,
                            "B4_iteration": 3},
        "profiles": {
            "design_profile_ids": design_profile_ids,
            "qualification_profile_ids": profile_ids,
            "qualification_class_ids": np.asarray(
                qualification_profiles["class_id"], dtype=int).tolist(),
        },
        "design_tuning": {
            "robust_restarts_by_budget": {
                str(budget): [fit["metadata"] for fit in outcomes[budget]["robust_fits"]]
                for budget in BUDGETS},
            "individual_restarts_by_budget": {
                str(budget): [[fit["metadata"] for fit in profile_fits]
                              for profile_fits in outcomes[budget]["individual_fits"]]
                for budget in BUDGETS},
            "design_profile_count": len(design_profiles["K"]),
            "design_scenarios": design_scenarios,
            "design_sensor_seeds": design_sensor_seeds,
        },
        "freeze": frozen,
        "source_hashes": {
            "tools/qualify_b5_baseline_gap.py": sha256_file(__file__),
            "plant_reduced_b4.py": sha256_file(ROOT / "plant_reduced_b4.py"),
            "h4_b4_experts.py": sha256_file(ROOT / "h4_b4_experts.py"),
            "h4_b4_rollouts.py": sha256_file(ROOT / "h4_b4_rollouts.py"),
            "h4_b4_structural_design.py": sha256_file(ROOT / "h4_b4_structural_design.py"),
        },
        "elapsed_seconds": time.perf_counter() - start,
        "access": {"learner": False, "cnn": False, "control": False, "final": False,
                   "level_1_or_2": False, "n300": False, "production_weights": False},
        "limitations": [
            "The threshold and path are author-DRAFT; supervisor confirmation is pending.",
            "The individual PID is tuned using known profile parameters and separate tuning-noise seeds; evaluation uses independent noise, but this is not a blind-model experiment.",
            "CMA-ES PID is an empirical optimizer under a fixed budget, not a proof of a global per-profile optimum.",
            "The family is the registered synthetic B4 Level-0 family; it is not measured production variation.",
            "A baseline-gap PASS does not set the CNN target X and does not authorize learner training or holdout access.",
        ],
    }
    _atomic_json_create_only(OUTPUT_PATH, result_payload)
    print(f"B5 baseline qualification result: {status} ({reason})")
    print(f"robust/individual IAE ratio={primary_comparison['overall']['ratio_of_means']:.4f}; "
          f"LCB95={primary_comparison['overall']['lower_one_sided_95']:.4f}")
    print(f"result: {OUTPUT_PATH}")
    return result_payload


def _profile_id(params, index):
    digest = hashlib.sha256()
    for key in sorted(params):
        value = np.ascontiguousarray(params[key][index])
        digest.update(key.encode("utf-8"))
        digest.update(value.dtype.str.encode("ascii"))
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(value.tobytes())
    return digest.hexdigest()


def _assert_disjoint_profiles(design_profiles, qualification_profiles):
    design_count = int(np.asarray(design_profiles["K"]).shape[0])
    qualification_count = int(np.asarray(qualification_profiles["K"]).shape[0])
    if any(_profile_id(design_profiles, i) == _profile_id(qualification_profiles, j)
           for i in range(design_count) for j in range(qualification_count)):
        raise RuntimeError("design and qualification profile fingerprints overlap")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="print the frozen one-use run plan without creating a lock or consuming seeds")
    parser.add_argument("--verify-freeze", action="store_true",
                        help="also require the manifest and all frozen inputs to match the prereg-B5 tag")
    args = parser.parse_args(argv)
    validate_seed_ledger()
    if args.dry_run:
        frozen = verify_prerun_freeze(require_tag=True) if args.verify_freeze else None
        print(json.dumps({"profile_count": PROFILE_COUNT, "budgets": BUDGETS,
                          "primary_restarts": PRIMARY_RESTARTS,
                          "sensitivity_restarts": SENSITIVITY_RESTARTS,
                          "evaluation_repeats": EVALUATION_REPEATS,
                          "seed_ledger": seed_ledger(),
                          "freeze_verified": frozen is not None,
                          "attempt_lock_exists": LOCK_PATH.exists(),
                          "result_exists": OUTPUT_PATH.exists()}, indent=2))
        return 0
    run_qualification()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
