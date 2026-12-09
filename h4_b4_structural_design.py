"""Baseline-only structural family design and cross-tuning screens for B4."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

import plant_reduced_b4 as B4
from h4_b4_experts import IncrementalB4PID, incremental_pid_gains
from h4_b4_rollouts import (
    HORIZON,
    SCENARIOS,
    B4RolloutEnvironment,
    _profile_hash,
    expand_profile_scenarios,
)

ROOT = Path(__file__).resolve().parent
PROFILES_PER_TARGET_CLASS = 40
BOOTSTRAP_REPLICATES = 10_000
IAE_CROSS_TUNING_LCB_MIN = 1.5

DESIGN_ITERATIONS = {
    1: {
        "A_theta_over_T": (0.01, 0.10), "B_theta_over_T": (1.5, 6.0),
        "C_T2_over_T1": (4.0, 10.0), "C_theta_over_T1": (0.02, 0.20),
        "D_zeta": (0.15, 0.40),
    },
    2: {
        "A_theta_over_T": (0.01, 0.06), "B_theta_over_T": (2.0, 6.0),
        "C_T2_over_T1": (6.0, 10.0), "C_theta_over_T1": (0.01, 0.12),
        "D_zeta": (0.15, 0.32),
    },
    3: {
        "A_theta_over_T": (0.01, 0.04), "B_theta_over_T": (3.0, 6.0),
        "C_T2_over_T1": (8.0, 10.0), "C_theta_over_T1": (0.01, 0.08),
        "D_zeta": (0.15, 0.25),
    },
}


def design_seed_blocks(iteration):
    if iteration not in DESIGN_ITERATIONS:
        raise ValueError("design iteration must be 1, 2, or 3")
    offset = (iteration - 1) * 300_000
    return {
        "profile_start": 88_000_000 + offset,
        "sensor_start": 88_100_000 + offset,
        "bootstrap_start": 88_200_000 + offset,
    }


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _log_uniform(rng, limits):
    return float(np.exp(rng.uniform(np.log(limits[0]), np.log(limits[1]))))


def sample_structural_profile(seed, iteration, level=0):
    if iteration not in DESIGN_ITERATIONS:
        raise ValueError("design iteration must be 1, 2, or 3")
    if level != 0:
        raise ValueError("this design screen is restricted to Level 0")
    rng = np.random.default_rng(int(seed))
    class_ids = np.repeat(np.arange(4, dtype=np.int64), 2)
    rng.shuffle(class_ids)
    params = B4.product_params(class_ids=class_ids)
    ranges = DESIGN_ITERATIONS[iteration]
    for channel, class_id in enumerate(class_ids):
        params["K"][0, channel] = _log_uniform(rng, (0.5, 3.0 if class_id == 0 else 2.0))
        if class_id == 0:
            ratio_limits = ranges["A_theta_over_T"]
            min_process_time = max(8.0, 0.5 / ratio_limits[1])
            process_time = _log_uniform(rng, (min_process_time, 40.0))
            theta_ratio = rng.uniform(max(ratio_limits[0], 0.5 / process_time),
                                      min(ratio_limits[1], 2.0 / process_time))
            params["T"][0, channel] = process_time
            params["theta"][0, channel] = process_time * theta_ratio
        elif class_id == 1:
            ratio_min, ratio_max = ranges["B_theta_over_T"]
            min_process_time = max(1.0, 2.0 / ratio_max)
            max_process_time = min(4.0, 6.0 / ratio_min)
            process_time = rng.uniform(min_process_time, max_process_time)
            lower_theta = max(2.0, ratio_min * process_time)
            upper_theta = min(6.0, ratio_max * process_time)
            theta = rng.uniform(lower_theta, upper_theta) if lower_theta < upper_theta else lower_theta
            params["T"][0, channel] = process_time
            params["theta"][0, channel] = theta
        elif class_id == 2:
            theta_ratio_min, theta_ratio_max = ranges["C_theta_over_T1"]
            min_process_time = max(2.0, 0.25 / theta_ratio_max)
            process_time = _log_uniform(rng, (min_process_time, 12.0))
            ratio = rng.uniform(*ranges["C_T2_over_T1"])
            theta_ratio = rng.uniform(max(theta_ratio_min, 0.25 / process_time),
                                      min(theta_ratio_max, 1.5 / process_time))
            params["T1"][0, channel] = process_time
            params["T2"][0, channel] = process_time * ratio
            params["theta"][0, channel] = process_time * theta_ratio
        else:
            params["wn"][0, channel] = _log_uniform(rng, (0.2, 0.8))
            params["zeta"][0, channel] = rng.uniform(*ranges["D_zeta"])
            params["theta"][0, channel] = rng.uniform(0.5, 2.0)
    B4.validate_params(params)
    return params


def sample_structural_profiles(seed_start, count, iteration, level=0):
    if int(count) != count or count < 1:
        raise ValueError("count must be a positive integer")
    profiles = [sample_structural_profile(seed_start + offset, iteration, level)
                for offset in range(int(count))]
    return {key: np.concatenate([profile[key] for profile in profiles], axis=0)
            for key in profiles[0]}


def _class_representative_gains(class_id, iteration):
    ranges = DESIGN_ITERATIONS[iteration]
    params = B4.product_params(class_ids=np.full(B4.N_X, class_id, dtype=np.int64))
    params["K"][:] = np.sqrt(0.5 * (3.0 if class_id == 0 else 2.0))
    if class_id == 0:
        process_time = np.sqrt(8.0 * 40.0)
        ratio = np.clip(np.mean(ranges["A_theta_over_T"]), 0.5 / process_time, 2.0 / process_time)
        params["T"][:] = process_time
        params["theta"][:] = process_time * ratio
    elif class_id == 1:
        ratio = np.mean(ranges["B_theta_over_T"])
        process_time = min(2.0, 6.0 / ratio)
        params["T"][:] = process_time
        params["theta"][:] = max(2.0, process_time * ratio)
    elif class_id == 2:
        process_time = np.sqrt(2.0 * 12.0)
        params["T1"][:] = process_time
        params["T2"][:] = process_time * np.mean(ranges["C_T2_over_T1"])
        ratio = np.clip(np.mean(ranges["C_theta_over_T1"]), 0.25 / process_time, 1.5 / process_time)
        params["theta"][:] = process_time * ratio
    else:
        params["wn"][:] = np.sqrt(0.2 * 0.8)
        params["zeta"][:] = np.mean(ranges["D_zeta"])
        params["theta"][:] = 1.25
    gains = incremental_pid_gains(params, forced_class=class_id)
    return {name: float(values[0, 0]) for name, values in zip(("kp", "ki", "kd"), gains)}


def _profile_iae(params, sensor_seed_start, source_gains, target_class):
    expanded, scenarios, sensor_seeds, base_indices = expand_profile_scenarios(
        params, SCENARIOS, sensor_seed_start)
    env = B4RolloutEnvironment(expanded, scenarios, sensor_seeds, horizon=HORIZON,
                               split="design", candidate_frozen=False)
    gains = source_gains(expanded) if callable(source_gains) else source_gains
    controller = IncrementalB4PID(gains, name="design_class_specialist")
    controller.reset(env.batch_size)
    target_mask = expanded["class_id"] == int(target_class)
    if not np.all(target_mask.sum(axis=1) == 2):
        raise RuntimeError("design profile must contain exactly two channels per class")
    for tick in range(HORIZON - 1):
        requested = controller.act(env.error, env.previous_applied, tick)
        requested = np.where(target_mask, requested, env.previous_applied)
        env.step(requested)
    error = np.abs(env.error_history) * target_mask[:, None, :]
    episode_iae = error.sum(axis=(1, 2))
    profile_count = int(np.max(base_indices)) + 1
    totals = np.zeros(profile_count, dtype=float)
    scenario_counts = np.zeros(profile_count, dtype=np.int64)
    diverged = np.zeros(profile_count, dtype=bool)
    for episode, profile_index in enumerate(base_indices):
        totals[profile_index] += episode_iae[episode]
        scenario_counts[profile_index] += 1
        diverged[profile_index] |= bool(env.diverged[episode])
    if np.any(scenario_counts != len(SCENARIOS)):
        raise RuntimeError("unexpected number of paired design scenarios")
    return totals / scenario_counts, diverged


def _ratio_bootstrap(numerator, denominator, seed, replicates=BOOTSTRAP_REPLICATES):
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    if (numerator.shape != denominator.shape or numerator.ndim != 1 or len(numerator) < 2
            or not np.isfinite(numerator).all() or not np.isfinite(denominator).all()
            or denominator.mean() <= 1e-12):
        return {"status": "UNDEFINED", "reason": "invalid_or_nonpositive_paired_profile_metrics"}
    point = float(numerator.mean() / denominator.mean())
    rng = np.random.default_rng(int(seed))
    lower = np.empty(int(replicates), dtype=float)
    for start in range(0, int(replicates), 256):
        count = min(256, int(replicates) - start)
        indices = rng.integers(0, len(numerator), size=(count, len(numerator)))
        means_num = numerator[indices].mean(axis=1)
        means_den = denominator[indices].mean(axis=1)
        lower[start:start + count] = np.divide(
            means_num, means_den, out=np.full(count, np.inf), where=means_den > 1e-12)
    return {"status": "ESTIMATED", "mean_ratio": point,
            "lower_one_sided_95": float(np.quantile(lower, 0.05, method="linear")),
            "bootstrap_replicates": int(replicates), "bootstrap_seed": int(seed),
            "profiles": int(len(numerator)),
            "formula": "ratio of paired profile-cluster mean IAE; not mean of ratios"}


def _feature_summary(params, class_id):
    mask = params["class_id"] == class_id
    if class_id == 0:
        values = {"theta_over_T": params["theta"][mask] / params["T"][mask]}
    elif class_id == 1:
        values = {"theta_over_T": params["theta"][mask] / params["T"][mask]}
    elif class_id == 2:
        values = {"T2_over_T1": params["T2"][mask] / params["T1"][mask],
                  "theta_over_T1": params["theta"][mask] / params["T1"][mask]}
    else:
        values = {"zeta": params["zeta"][mask]}
    return {key: {"min": float(value.min()), "max": float(value.max()),
                  "median": float(np.median(value)), "n_channels": int(value.size)}
            for key, value in values.items()}


def evaluate_cross_tuning_design(iteration, output_path):
    if iteration not in DESIGN_ITERATIONS:
        raise ValueError("design iteration must be 1, 2, or 3")
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite design iteration report: {output_path}")
    seeds = design_seed_blocks(iteration)
    matrix = {}
    specialists = {name: _class_representative_gains(class_id, iteration)
                   for class_id, name in enumerate(B4.CLASS_NAMES)}
    divergence_totals = {name: 0 for name in B4.CLASS_NAMES}

    for target_id, target_name in enumerate(B4.CLASS_NAMES):
        profile_start = seeds["profile_start"] + target_id * 100
        sensor_start = seeds["sensor_start"] + target_id * 10_000
        params = sample_structural_profiles(profile_start, PROFILES_PER_TARGET_CLASS, iteration)
        target_matrix = {}
        expert_iae, expert_diverged = _profile_iae(
            params, sensor_start,
            lambda expanded: dict(zip(("kp", "ki", "kd"), incremental_pid_gains(expanded))),
            target_id)
        divergence_totals[target_name] += int(expert_diverged.sum())
        for source_id, source_name in enumerate(B4.CLASS_NAMES):
            candidate_iae, candidate_diverged = _profile_iae(
                params, sensor_start, specialists[source_name], target_id)
            divergence_totals[source_name] += int(candidate_diverged.sum())
            cell_id = target_id * len(B4.CLASS_NAMES) + source_id
            ratio = _ratio_bootstrap(candidate_iae, expert_iae,
                                     seeds["bootstrap_start"] + cell_id)
            if source_id == target_id:
                status = "REFERENCE_ONLY"
            elif (ratio["status"] != "ESTIMATED" or candidate_diverged.any()
                  or expert_diverged.any() or ratio["lower_one_sided_95"] < IAE_CROSS_TUNING_LCB_MIN):
                status = "FAIL"
            else:
                status = "PASS"
            target_matrix[source_name] = {
                **ratio, "status": status, "source_class": source_name,
                "target_class": target_name,
                "source_controller_divergences": int(candidate_diverged.sum()),
                "target_expert_divergences": int(expert_diverged.sum()),
                "profile_IAE_source": candidate_iae.tolist(),
                "profile_IAE_target_expert": expert_iae.tolist(),
                "profile_ids": [_profile_hash(params, i)
                    for i in range(PROFILES_PER_TARGET_CLASS)],
            }
        matrix[target_name] = target_matrix

    off_diagonal = [matrix[target][source]
                    for target_id, target in enumerate(B4.CLASS_NAMES)
                    for source_id, source in enumerate(B4.CLASS_NAMES)
                    if target_id != source_id]
    return {
        "schema": "h4-b4-structural-cross-tuning-design-v1",
        "status": "DESIGN_ONLY",
        "iteration": iteration,
        "ranges": DESIGN_ITERATIONS[iteration],
        "range_sha256": hashlib.sha256(json.dumps(
            DESIGN_ITERATIONS[iteration], sort_keys=True, separators=(",", ":")
        ).encode("utf-8")).hexdigest(),
        "code_sha256": {"h4_b4_structural_design.py": sha256_file(__file__),
                        "plant_reduced_b4.py": sha256_file(ROOT / "plant_reduced_b4.py"),
                        "h4_b4_experts.py": sha256_file(ROOT / "h4_b4_experts.py"),
                        "h4_b4_rollouts.py": sha256_file(ROOT / "h4_b4_rollouts.py")},
        "seeds": {"profile_seed_start": seeds["profile_start"],
                  "sensor_seed_start": seeds["sensor_start"],
                  "bootstrap_seed_start": seeds["bootstrap_start"],
                  "profiles_per_target_class": PROFILES_PER_TARGET_CLASS,
                  "scenarios": list(SCENARIOS),
                  "level": 0},
        "expert_gains": specialists,
        "target_feature_coverage": {
            name: _feature_summary(sample_structural_profiles(
                seeds["profile_start"] + class_id * 100, PROFILES_PER_TARGET_CLASS, iteration), class_id)
            for class_id, name in enumerate(B4.CLASS_NAMES)
        },
        "matrix": matrix,
        "off_diagonal_pass_count": sum(item["status"] == "PASS" for item in off_diagonal),
        "off_diagonal_fail_count": sum(item["status"] == "FAIL" for item in off_diagonal),
        "cross_tuning_pass": bool(off_diagonal) and all(item["status"] == "PASS" for item in off_diagonal),
        "divergence_counts_by_controller": divergence_totals,
        "access": {"learner": False, "control": False, "final": False,
                   "level_1_or_2": False, "n300": False},
    }


def atomic_write_json(path, payload):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite design result: {path}")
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