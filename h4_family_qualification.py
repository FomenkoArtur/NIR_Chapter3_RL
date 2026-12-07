"""Baseline-only qualification for whether an H4 FOPDT family needs retuning."""

from __future__ import annotations

import numpy as np

from h4_sanity import evaluate


QUALIFICATION_SCENARIOS = ("S1", "S2", "S3")
FAMILY_RATIO_MIN = 1.5
BOOTSTRAP_RESAMPLES = 10_000


def _cluster_bootstrap(profile_rows, resamples, seed):
    by_scenario = {}
    for row in profile_rows:
        by_scenario.setdefault(row["scenario"], []).append(row)
    if any(not rows for rows in by_scenario.values()):
        raise ValueError("each preregistered disturbance family must have profile clusters")
    rng = np.random.default_rng(seed)
    differences = np.empty(resamples, dtype=float)
    ratios = np.empty(resamples, dtype=float)
    scenario_rows = tuple(by_scenario.values())
    for draw in range(resamples):
        selected = [rows[int(index)]
                    for rows in scenario_rows
                    for index in rng.integers(0, len(rows), size=len(rows))]
        fixed = np.asarray([row["IAE_fixed_PI"] for row in selected], dtype=float)
        expert = np.asarray([row["IAE_expert"] for row in selected], dtype=float)
        differences[draw] = float(np.mean(fixed - expert))
        denominator = float(np.mean(expert))
        ratios[draw] = float(np.mean(fixed) / denominator) if denominator > 1e-12 else np.nan
    finite_ratios = ratios[np.isfinite(ratios)]
    if not finite_ratios.size:
        return {
            "difference_ci95": [float(np.quantile(differences, 0.025)),
                                float(np.quantile(differences, 0.975))],
            "difference_lower_95_one_sided": float(np.quantile(differences, 0.05)),
            "ratio_ci95": None,
            "ratio_lower_95_one_sided": None,
            "bootstrap_resamples": int(resamples),
            "bootstrap_unit": "profile cluster, stratified by S1/S2/S3; seeds averaged within profile",
        }
    return {
        "difference_ci95": [float(np.quantile(differences, 0.025)),
                            float(np.quantile(differences, 0.975))],
        "difference_lower_95_one_sided": float(np.quantile(differences, 0.05)),
        "ratio_ci95": [float(np.quantile(finite_ratios, 0.025)),
                       float(np.quantile(finite_ratios, 0.975))],
        "ratio_lower_95_one_sided": float(np.quantile(finite_ratios, 0.05)),
        "bootstrap_resamples": int(resamples),
        "bootstrap_unit": "profile cluster, stratified by S1/S2/S3; seeds averaged within profile",
    }


def _paired_noise_interval(fixed_values, expert_values, seed, resamples=2000):
    fixed = np.asarray(fixed_values, dtype=float)
    expert = np.asarray(expert_values, dtype=float)
    if fixed.shape != expert.shape or fixed.ndim != 1 or fixed.size < 2:
        raise ValueError("paired per-profile noise samples must have equal one-dimensional shapes")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, fixed.size, size=(resamples, fixed.size))
    fixed_means = fixed[indices].mean(axis=1)
    expert_means = expert[indices].mean(axis=1)
    differences = fixed_means - expert_means
    ratios = np.divide(fixed_means, expert_means, out=np.full_like(fixed_means, np.nan),
                       where=expert_means > 1e-12)
    finite_ratios = ratios[np.isfinite(ratios)]
    return {
        "gap_ci95": [float(np.quantile(differences, 0.025)),
                     float(np.quantile(differences, 0.975))],
        "ratio_ci95": [float(np.quantile(finite_ratios, 0.025)),
                       float(np.quantile(finite_ratios, 0.975))]
        if finite_ratios.size else None,
        "bootstrap_resamples": int(resamples),
        "bootstrap_unit": "paired sensor-noise seed within one physical profile",
    }


def qualify_fopdt_family(registry, level, profiles_per_scenario=40, noise_replicates=4,
                         seed=None, bootstrap_resamples=BOOTSTRAP_RESAMPLES,
                         device="cpu", previous_level_result=None,
                         previous_level_result_sha256=None, incremental_fopdt=False):
    """Evaluate fixed-base PI versus the profile-specific expert, without loading a CNN."""
    if level not in (0, 1):
        raise ValueError("baseline FOPDT family qualification supports levels 0 and 1 only")
    if level == 1:
        gates = ("overfit_one_profile", "family_5_to_10_profiles", "dagger_vs_privileged")
        prior_qualification = (previous_level_result.get("family_qualification")
                              if isinstance(previous_level_result, dict) else None)
        valid_previous = (
            isinstance(previous_level_result, dict)
            and previous_level_result.get("level") == 0
            and previous_level_result.get("status") == "PASS"
            and previous_level_result.get("expert_registry_sha256") == registry["registry_sha256"]
            and all(previous_level_result.get(name, {}).get("status") == "PASS" for name in gates)
            and isinstance(prior_qualification, dict)
            and prior_qualification.get("status") == "PASS"
            and bool(previous_level_result_sha256)
            and bool(previous_level_result.get("qualification_sha256"))
        )
        if not valid_previous:
            raise ValueError("level-1 family qualification is blocked until every level-0 sanity gate passes")
    if int(profiles_per_scenario) != profiles_per_scenario or profiles_per_scenario < 8:
        raise ValueError("profiles_per_scenario must be an integer >= 8")
    if int(noise_replicates) != noise_replicates or noise_replicates < 2:
        raise ValueError("noise_replicates must be an integer >= 2")
    if int(bootstrap_resamples) != bootstrap_resamples or bootstrap_resamples < 1000:
        raise ValueError("bootstrap_resamples must be an integer >= 1000")
    if seed is None:
        seed = 64_300_000 + int(level) * 100_000
    if int(seed) != seed or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    scenario_names = [name for name in QUALIFICATION_SCENARIOS
                      for _ in range(int(profiles_per_scenario))]
    batch_size = len(scenario_names)
    profile_seed = int(seed)
    disturbance_seed = int(seed) + 10_000
    controller_rows = {"fixed": [], "expert": []}
    sensor_seeds = [int(seed) + 20_000 + index for index in range(int(noise_replicates))]
    for replicate, sensor_seed in enumerate(sensor_seeds):
        shared = {
            "profile_seed": profile_seed,
            "disturbance_seed": disturbance_seed,
            "sensor_seed": sensor_seed,
        }
        for controller in ("fixed", "expert"):
            controller_rows[controller].extend(evaluate(
                level, registry, seed + replicate, batch_size, scenario_names,
                **shared, adr_progress=1.0, horizon=140,
                controller=controller, split="family_qualification",
                device=device, setpoint_excitation=False,
                incremental_fopdt=incremental_fopdt))

    groups = {}
    for controller, rows in controller_rows.items():
        for row in rows:
            key = row["profile_id"]
            groups.setdefault(key, {
                "profile_id": key, "scenario": row["scenario"],
                "fixed_iae": [], "expert_iae": [],
                "fixed_diverged": [], "expert_diverged": [],
            })
            groups[key][f"{controller}_iae" if controller == "expert" else "fixed_iae"].append(row["IAE"])
            groups[key][f"{controller}_diverged" if controller == "expert" else "fixed_diverged"].append(
                bool(row["diverged"]))

    per_profile = []
    for key in sorted(groups):
        group = groups[key]
        fixed = float(np.mean(group["fixed_iae"]))
        expert = float(np.mean(group["expert_iae"]))
        per_profile.append({
            "profile_id": key,
            "scenario": group["scenario"],
            "IAE_fixed_PI": fixed,
            "IAE_expert": expert,
            "absolute_gap_fixed_minus_expert": fixed - expert,
            "ratio_fixed_over_expert": fixed / expert if expert > 1e-12 else None,
            "uncertainty": _paired_noise_interval(group["fixed_iae"], group["expert_iae"],
                                                  seed + int(key[:8], 16)),
            "fixed_PI_diverged": any(group["fixed_diverged"]),
            "fixed_PI_divergence_fraction": float(np.mean(group["fixed_diverged"])),
            "expert_diverged": any(group["expert_diverged"]),
            "expert_divergence_fraction": float(np.mean(group["expert_diverged"])),
            "noise_replicates": int(noise_replicates),
        })

    fixed_mean = float(np.mean([row["IAE_fixed_PI"] for row in per_profile]))
    expert_mean = float(np.mean([row["IAE_expert"] for row in per_profile]))
    absolute_gap = fixed_mean - expert_mean
    ratio = fixed_mean / expert_mean if expert_mean > 1e-12 else float("nan")
    uncertainty = _cluster_bootstrap(per_profile, int(bootstrap_resamples), seed + 90_001)
    defined = uncertainty["ratio_lower_95_one_sided"] is not None
    qualified = (defined and uncertainty["difference_lower_95_one_sided"] > 0.0
                 and uncertainty["ratio_lower_95_one_sided"] >= FAMILY_RATIO_MIN)
    fixed_divergence_profiles = sum(row["fixed_PI_diverged"] for row in per_profile)
    expert_divergence_profiles = sum(row["expert_diverged"] for row in per_profile)
    return {
        "schema": "h4-fopdt-family-qualification-v2" if incremental_fopdt
        else "h4-fopdt-family-qualification-v1",
        "level": int(level),
        "status": "PASS" if qualified else "FAIL" if defined else "UNDEFINED",
        "defined": defined,
        "network_loaded": False,
        "cnn_outcomes_evaluated": False,
        "expert_registry_sha256": registry["registry_sha256"],
        "expert_action_interface": "incremental_request" if incremental_fopdt else "legacy_bounded_command",
        "previous_level_result_sha256": previous_level_result_sha256,
        "profile_split": "family_qualification; baseline-only; not train/validation/control/final",
        "family_ranges": {"K_over_K0": [0.3, 3.0], "tau_over_tau0": [0.5, 2.0],
                          "theta_over_theta0": [0.5, 3.0], "theta0_ticks": 1.0},
        "scenarios": list(QUALIFICATION_SCENARIOS),
        "profiles_per_scenario": int(profiles_per_scenario),
        "profile_clusters": len(per_profile),
        "noise_replicates": int(noise_replicates),
        "profile_seed": profile_seed,
        "disturbance_seed": disturbance_seed,
        "sensor_seeds": sensor_seeds,
        "fixed_PI_mean_IAE": fixed_mean,
        "expert_mean_IAE": expert_mean,
        "absolute_gap_fixed_minus_expert": absolute_gap,
        "ratio_fixed_over_expert": ratio if np.isfinite(ratio) else None,
        "qualification_rule": {
            "difference_lower_95_one_sided_gt_zero": True,
            "ratio_lower_95_one_sided_at_least": FAMILY_RATIO_MIN,
            "computed_from_baselines_only": True,
        },
        "uncertainty": uncertainty,
        "fixed_PI_divergent_profiles": fixed_divergence_profiles,
        "fixed_PI_divergent_profile_fraction": fixed_divergence_profiles / len(per_profile),
        "expert_divergent_profiles": expert_divergence_profiles,
        "expert_divergent_profile_fraction": expert_divergence_profiles / len(per_profile),
        "per_profile": per_profile,
    }