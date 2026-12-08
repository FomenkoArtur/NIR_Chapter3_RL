"""Design-only sensitivity of B3 baseline qualification to the synthetic delay floor."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tools.analyze_b3_fixed_pi_stability import analyze as analyze_stability
from tools.qualify_b3_reduced_family import (
    BOOTSTRAP_RESAMPLES,
    DELAY_GRID_TICKS,
    FROZEN_FAMILY_K_EXPANSION_FACTOR,
    FROZEN_FAMILY_TAU_EXPANSION_FACTOR,
    FROZEN_FAMILY_THETA_EXPANSION_FACTOR,
    NOISE_REPLICATES,
    PROFILE_COUNT,
    qualify,
    _sha256,
)


IDENTIFICATION = Path("diagnostics/h4_b3_reduced_model_identification_20261207_run4.json")
FLOORS = (0.0, DELAY_GRID_TICKS, 0.5)
DESIGN_SEED = 64_900_002
DESIGN_SEED_BLOCK = (64_900_000, 65_000_000)
ANALYTIC_PROFILE_COUNT = 2_000


def run_sensitivity(report, seed=DESIGN_SEED, profiles_per_scenario=PROFILE_COUNT,
                    noise_replicates=NOISE_REPLICATES,
                    bootstrap_resamples=BOOTSTRAP_RESAMPLES,
                    analytic_profiles=ANALYTIC_PROFILE_COUNT):
    """Use common design seeds across floor variants; never consume qualification splits."""
    if int(seed) != seed or not DESIGN_SEED_BLOCK[0] <= seed < DESIGN_SEED_BLOCK[1]:
        raise ValueError("design sensitivity seed must remain inside the reserved 64,900,000 design block")
    if int(profiles_per_scenario) != profiles_per_scenario or profiles_per_scenario < 8:
        raise ValueError("at least eight profiles per scenario are required")
    if int(noise_replicates) != noise_replicates or noise_replicates < 2:
        raise ValueError("at least two paired noise replicates are required")
    if int(analytic_profiles) != analytic_profiles or analytic_profiles < 100:
        raise ValueError("at least 100 analytic profiles are required")

    rows = []
    for floor in FLOORS:
        baseline = qualify(
            report, profiles_per_scenario=int(profiles_per_scenario),
            noise_replicates=int(noise_replicates), seed=int(seed), level=0,
            bootstrap_resamples=int(bootstrap_resamples), expansion_factor=None,
            k_expansion_factor=FROZEN_FAMILY_K_EXPANSION_FACTOR,
            tau_expansion_factor=FROZEN_FAMILY_TAU_EXPANSION_FACTOR,
            theta_expansion_factor=FROZEN_FAMILY_THETA_EXPANSION_FACTOR,
            range_mode="source_relative", theta_zero_floor_ticks=floor)
        reserve = analyze_stability(
            report, profiles=int(analytic_profiles), seed=int(seed),
            k_expansion=FROZEN_FAMILY_K_EXPANSION_FACTOR,
            tau_expansion=FROZEN_FAMILY_TAU_EXPANSION_FACTOR,
            theta_expansion=FROZEN_FAMILY_THETA_EXPANSION_FACTOR,
            theta_zero_floor_ticks=floor)
        crossings = reserve["incremental_reserve_exit_by_case"]["K_theta"]
        rows.append({
            "theta_zero_boundary_floor_ticks": floor,
            "floor_is_synthetic": True,
            "baseline_design": {
                "status_is_descriptive_not_fresh_qualification": baseline["status"],
                "fixed_PI_mean_IAE": baseline["fixed_PI_mean_IAE"],
                "expert_mean_IAE": baseline["expert_mean_IAE"],
                "ratio_of_mean_IAE_fixed_over_expert": baseline["ratio_fixed_over_expert"],
                "ratio_lower_one_sided_95": baseline["uncertainty"]["ratio_lower_95_one_sided"],
                "profile_count": len(baseline["per_profile"]),
                "noise_replicates_per_profile": int(noise_replicates),
                "fixed_divergent_profiles": baseline["fixed_divergent_profiles"],
                "expert_divergent_profiles": baseline["expert_divergent_profiles"],
            },
            "reserve_crossing": {
                "case": "K_theta changes only; pre-existing source-profile reserve violations excluded from new-crossing numerator",
                "profile_count": crossings["profile_count"],
                "new_crossing_profiles": crossings["profiles_newly_crossing_reserve"],
                "fraction": crossings["new_crossing_fraction_all_profiles"],
                "wilson_95": crossings["new_crossing_wilson_95_all_profiles"],
                "conditional_fraction": crossings["new_crossing_fraction_conditional"],
            },
        })

    return {
        "schema": "b3-delay-floor-sensitivity-design-v1",
        "scope": "baseline-only design sensitivity; not a new qualification and not learner evaluation",
        "seed_block": list(DESIGN_SEED_BLOCK),
        "design_seed": int(seed),
        "paired_profiles_and_noise": True,
        "family_expansion_factors": {
            "K": FROZEN_FAMILY_K_EXPANSION_FACTOR,
            "T1_T2": FROZEN_FAMILY_TAU_EXPANSION_FACTOR,
            "theta": FROZEN_FAMILY_THETA_EXPANSION_FACTOR,
        },
        "reserve_radius": 0.99,
        "reserve_radius_is_diagnostic_only": True,
        "analytic_profile_count_per_floor": int(analytic_profiles),
        "qualification_profiles_per_scenario": int(profiles_per_scenario),
        "qualification_noise_replicates": int(noise_replicates),
        "bootstrap_resamples": int(bootstrap_resamples),
        "sensitivity": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identification", default=str(IDENTIFICATION))
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=DESIGN_SEED)
    parser.add_argument("--profiles-per-scenario", type=int, default=PROFILE_COUNT)
    parser.add_argument("--noise-replicates", type=int, default=NOISE_REPLICATES)
    parser.add_argument("--bootstrap-resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    parser.add_argument("--analytic-profiles", type=int, default=ANALYTIC_PROFILE_COUNT)
    args = parser.parse_args(argv)

    identification_path = Path(args.identification)
    report = json.loads(identification_path.read_text(encoding="utf-8"))
    result = run_sensitivity(report, args.seed, args.profiles_per_scenario,
                             args.noise_replicates, args.bootstrap_resamples,
                             args.analytic_profiles)
    result["identification_sha256"] = _sha256(identification_path)
    result["qualifier_sha256"] = _sha256(Path("tools/qualify_b3_reduced_family.py"))
    result["stability_analyzer_sha256"] = _sha256(Path("tools/analyze_b3_fixed_pi_stability.py"))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite an existing report: {output}")
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                      encoding="utf-8")
    for row in result["sensitivity"]:
        baseline, crossing = row["baseline_design"], row["reserve_crossing"]
        print(f"floor={row['theta_zero_boundary_floor_ticks']:.2f}: "
              f"IAE ratio={baseline['ratio_of_mean_IAE_fixed_over_expert']:.4f}, "
              f"new reserve crossings={crossing['fraction']:.3%} "
              f"({crossing['new_crossing_profiles']}/{crossing['profile_count']})")
    print(f"Saved design-only sensitivity report: {output}")


if __name__ == "__main__":
    main()
