"""Summarize the frozen-time servo/LQI diagnostic JSON without rerunning it."""

import argparse
import json
import math
import os

DEFAULT_INPUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "diagnostics", "servo_subspace_feasibility.json")
CONTROLLERS = {
    "PID": "pid_integrators_disabled_on_x3_x6",
    "MPC": "mpc_integrators_disabled_on_x3_x6",
    "CNN": "cnn_accumulators_disabled_on_x3_x6",
}


def _range(values):
    finite = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return {"min": min(finite), "max": max(finite)} if finite else None


def summarize_report(report):
    """Return concise gate counts and ranges from the per-case analysis artifact."""
    cases = report.get("cases", [])
    if not cases:
        raise ValueError("report must contain at least one frozen-time case")

    static = {}
    for first in cases[0]["static_scenario_feasibility"]["scenarios"]:
        name = first["scenario"]
        rows = [next(row for row in case["static_scenario_feasibility"]["scenarios"]
                     if row["scenario"] == name) for case in cases]
        all_eight = [row["all_eight_outputs"] for row in rows]
        six = [row["six_independent_outputs"] for row in rows]
        static[name] = {
            "interpretation": rows[0].get("interpretation", "persistent DC disturbance"),
            "all_eight_minimum_residual_norm": _range(row["bounded_min_output_norm"] for row in all_eight),
            "all_eight_x3_residual": _range(row["bounded_residual_x3"] for row in all_eight),
            "all_eight_x6_residual": _range(row["bounded_residual_x6"] for row in all_eight),
            "six_output_minimum_residual_norm": _range(row["bounded_min_output_norm"] for row in six),
            "six_output_unregulated_x3_residual": _range(row["bounded_residual_x3"] for row in six),
            "six_output_unregulated_x6_residual": _range(row["bounded_residual_x6"] for row in six),
            "all_eight_peak_state_deviation_scaled": _range(
                row["bounded_state_deviation_peak_scaled"] for row in all_eight),
            "six_output_peak_state_deviation_scaled": _range(
                row["bounded_state_deviation_peak_scaled"] for row in six),
            "six_output_peak_abs_u": _range(row["bounded_peak_abs_u"] for row in six),
            "all_eight_unbounded_required_peak_abs_u": _range(
                row.get("unconstrained_required_peak_abs_u") for row in all_eight),
            "six_output_unbounded_required_peak_abs_u": _range(
                row.get("unconstrained_required_peak_abs_u") for row in six),
            "state_equilibrium_with_input_limit_cases_all8": sum(
                bool(row.get("bounded_input_state_equilibrium_exists", row.get("bounded_equilibrium_exists")))
                for row in all_eight),
            "state_equilibrium_with_input_limit_cases_six": sum(
                bool(row.get("bounded_input_state_equilibrium_exists", row.get("bounded_equilibrium_exists")))
                for row in six),
        }

    lqi = [case["lqi_six_output_integrals"] for case in cases]
    first_stage = [row["stages"]["1_unconstrained_output_radius"] for row in lqi]
    candidates = [stage.get("best_candidate") or stage.get("best_finite_candidate_unfiltered")
                  for stage in first_stage]
    stage2_failures = [row["stages"]["2_add_absolute_u_limit"].get("first_failure_if_any") for row in lqi]
    stage3_failures = [row["stages"]["3_add_incremental_du_limit"].get("first_failure_if_any") for row in lqi]
    rho_limit = float(report["thresholds_unchanged"]["rho_limit"])
    lqi_summary = {
        "output_asymptotically_stable_cases_rho_lt_1": sum(
            bool(stage["passes_rho_lt_1"]) for stage in first_stage),
        "output_radius_cases_below_limit": sum(bool(stage["passes_rho_lt_limit"]) for stage in first_stage),
        "cases_passing_rho_then_abs_u": sum(
            bool(row["stages"]["2_add_absolute_u_limit"]["passes"]) for row in lqi),
        "cases_passing_rho_abs_u_and_du": sum(
            bool(row["stages"]["3_add_incremental_du_limit"]["passes"]) for row in lqi),
        "augmented_pair_stabilizable_for_dare_cases": sum(
            bool(row["lqi_augmented_pair_stabilizable_for_dare"]) for row in lqi),
        "best_output_radius_range": _range(
            candidate.get("output_visible_closed_loop_radius") for candidate in candidates if candidate),
        "best_output_stable_candidate_u_gate_cases": sum(bool(candidate.get("u_gate")) for candidate in candidates
                                                         if candidate),
        "best_output_stable_candidate_du_gate_cases": sum(bool(candidate.get("du_gate")) for candidate in candidates
                                                          if candidate),
        "best_output_stable_candidate_peak_abs_u": _range(
            candidate.get("peak_abs_u") for candidate in candidates if candidate),
        "best_output_stable_candidate_peak_abs_du": _range(
            candidate.get("peak_abs_du") for candidate in candidates if candidate),
        "absolute_u_stage_failure_reasons": {
            reason: stage2_failures.count(reason) for reason in sorted(set(stage2_failures))},
        "increment_stage_failure_reasons": {
            reason: stage3_failures.count(reason) for reason in sorted(set(stage3_failures))},
        "rho_limit": rho_limit,
        "x3_x6_treatment": (
            "no integral states; zero-centered quadratic LQI output penalty, which is soft and is not a hard corridor constraint"),
    }

    controller_summary = {}
    for label, key in CONTROLLERS.items():
        available = [case[key] for case in cases if case[key].get("available", True)]
        radii = [row.get("output_visible_closed_loop_radius") for row in available]
        finite_radii = [float(value) for value in radii if value is not None and math.isfinite(float(value))]
        controller_summary[label] = {
            "available_cases": len(finite_radii),
            "output_radius_range": _range(finite_radii),
            "cases_rho_lt_1": sum(value < 1.0 for value in finite_radii),
            "cases_rho_below_limit": sum(value < rho_limit for value in finite_radii),
            "linearization_note": (available[0].get("linearization") if label == "CNN" and available else
                                   "configured controller; x3/x6 integrator/estimator states disabled"),
        }

    return {
        "case_count": len(cases),
        "products": report.get("products", []),
        "ticks": report.get("ticks", []),
        "six_output_rosenbrock_condition_number": _range(
            case["static_scenario_feasibility"]["six_output_rosenbrock"]
            ["condition_number_nonzero_singular_values"] for case in cases),
        "six_output_rosenbrock_full_row_rank_cases": sum(
            bool(case["static_scenario_feasibility"]["six_output_rosenbrock"]["full_row_rank"])
            for case in cases),
        "scenarios": static,
        "reduced_lqi": lqi_summary,
        "controllers_with_x3_x6_integrators_disabled": controller_summary,
        "interpretation": (
            "Frozen-time linear diagnostics only. They are not nonlinear acceptance, do not prove global reachability, "
            "and do not approve changing thresholds or promoting a checkpoint."
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--compact", action="store_true", help="print a short numerical summary")
    args = parser.parse_args(argv)
    with open(args.input, encoding="utf-8") as stream:
        report = json.load(stream)
    summary = summarize_report(report)
    if args.compact:
        print(f"R6 condition number range: {summary['six_output_rosenbrock_condition_number']}")
        for name, row in summary["scenarios"].items():
            print(f"{name}: all8 residual norm={row['all_eight_minimum_residual_norm']}; "
                  f"x3={row['all_eight_x3_residual']}; x6={row['all_eight_x6_residual']}; "
                  f"six-output residual norm={row['six_output_minimum_residual_norm']}; "
                  f"state deviation peak all8/six="
                  f"{row['all_eight_peak_state_deviation_scaled']}/"
                  f"{row['six_output_peak_state_deviation_scaled']}; "
                  f"six-output unregulated x3/x6="
                  f"{row['six_output_unregulated_x3_residual']}/"
                  f"{row['six_output_unregulated_x6_residual']}; "
                  f"unbounded |u| peak all8/six="
                  f"{row['all_eight_unbounded_required_peak_abs_u']}/"
                  f"{row['six_output_unbounded_required_peak_abs_u']}")
        print(f"Reduced LQI: {summary['reduced_lqi']}")
        for name, row in summary["controllers_with_x3_x6_integrators_disabled"].items():
            print(f"{name} output rho: {row['output_radius_range']}; "
                  f"rho<1: {row['cases_rho_lt_1']}/{row['available_cases']}; "
                  f"rho<{summary['reduced_lqi']['rho_limit']}: "
                  f"{row['cases_rho_below_limit']}/{row['available_cases']}")
    else:
        print(json.dumps(summary, ensure_ascii=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())