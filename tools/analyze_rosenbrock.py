"""Analyze steady-state output-regulation feasibility at z=1.

This is a frozen-time structural diagnostic. It does not change acceptance
limits, synthesize a controller, run nonlinear acceptance, or train a CNN.
"""

import argparse
import itertools
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np

import plant_equations as O
from config import T_TOTAL
from gui.nomenclature import PRODUCT_OF
from tools.analyze_modal_feasibility import analyze_modes

DEFAULT_TICKS = (40, 70, 85, 100)
DEFAULT_RANK_TOLERANCE = 1e-8
RANK_SENSITIVITY_TOLERANCES = (1e-10, 1e-9, 1e-8, 1e-7)
DEFAULT_UNIT_TOLERANCE = 1e-7
NEAR_UNIT_RADIUS = 0.999
DEFAULT_DRIFT_HORIZON = 100
GENERIC_Z_SAMPLES = (0.37 + 0.29j, -0.5 + 0.7j, 1.4 + 0.2j)
DEFAULT_OUTPUT = os.path.join(ROOT, "diagnostics", "rosenbrock_static_feasibility.json")

STATE_NAMES = (
    "VB_turning", "TH_turning", "X_turning", "F_turning", "RA_turning", "AV_turning",
    "VB_milling", "TH_milling", "X_milling", "F_milling", "RA_milling", "AV_milling",
    "T_furnace", "P_heater", "T_part", "T_oil", "AG_agitator",
)
OUTPUT_NAMES = tuple(f"x{i}" for i in range(1, O.N_X + 1))
INPUT_NAMES = tuple(f"u{i}" for i in range(1, O.N_X + 1))


def _validate_matrices(A, B, C, state_scale, rank_tolerance):
    A, B, C = (np.asarray(value, dtype=float) for value in (A, B, C))
    state_scale = np.asarray(state_scale, dtype=float).reshape(-1)
    if (A.ndim != 2 or A.shape[0] != A.shape[1] or B.ndim != 2 or B.shape[0] != A.shape[0]
            or C.ndim != 2 or C.shape[1] != A.shape[0] or state_scale.shape != (A.shape[0],)
            or not all(np.isfinite(value).all() for value in (A, B, C, state_scale))
            or np.any(state_scale <= 0.0) or not 0.0 < rank_tolerance < 1.0):
        raise ValueError("A, B, C and positive state_scale must be finite compatible matrices")
    return A, B, C, state_scale


def _rank_and_svd(matrix, tolerance):
    singular = np.linalg.svd(matrix, compute_uv=False)
    leading = float(singular[0]) if singular.size else 0.0
    relative = singular / leading if leading > 0.0 else np.zeros_like(singular)
    rank = int(np.count_nonzero(relative > tolerance))
    return rank, singular, relative


def _top_components(vector, labels, limit=8):
    order = np.argsort(np.abs(vector))[::-1][:limit]
    return [{"name": labels[int(index)], "value": float(vector[index]),
             "absolute_share": float(abs(vector[index]) / max(np.linalg.norm(vector), np.finfo(float).tiny))}
            for index in order if abs(vector[index]) > 0.0]


def _basis_rows(basis, labels, limit=8):
    rows = []
    for index in range(basis.shape[1]):
        vector = basis[:, index]
        rows.append({"basis_index": index, "dominant_components": _top_components(vector, labels, limit),
                     "components": {name: float(value) for name, value in zip(labels, vector)}})
    return rows


def _matrix_rank(matrix, tolerance):
    rank, _, _ = _rank_and_svd(matrix, tolerance)
    return rank


def _real_eigenspace_basis(eigenvectors, tolerance):
    """Orthonormalize the real span of eigenvectors, including complex pairs."""
    vectors = np.asarray(eigenvectors, dtype=complex)
    if vectors.size == 0:
        return np.zeros((vectors.shape[0], 0), dtype=float)
    real_span = np.concatenate((vectors.real, vectors.imag), axis=1)
    U, singular, _ = np.linalg.svd(real_span, full_matrices=False)
    if not singular.size or singular[0] == 0.0:
        return np.zeros((vectors.shape[0], 0), dtype=float)
    rank = int(np.count_nonzero(singular > tolerance * singular[0]))
    return U[:, :rank]


def _dc_output_subsets(A, B, C, output_names, tolerance):
    """Find largest output subsets passing the zero-frequency servo rank test."""
    n, m = B.shape
    eligible = []
    output_count = C.shape[0]
    for size in range(1, min(output_count, m) + 1):
        for indices in itertools.combinations(range(output_count), size):
            selected = C[np.asarray(indices)]
            matrix = np.block([[A - np.eye(n), B], [selected, np.zeros((size, m))]])
            rank = _matrix_rank(matrix, tolerance)
            if rank == n + size:
                eligible.append({"indices": list(indices), "outputs": [output_names[i] for i in indices],
                                 "rank": rank, "row_count": n + size})
    maximum = max((len(item["indices"]) for item in eligible), default=0)
    maximal = [item for item in eligible if len(item["indices"]) == maximum]
    union = sorted({index for item in maximal for index in item["indices"]})
    intersection = (sorted(set.intersection(*(set(item["indices"]) for item in maximal))) if maximal else [])
    return {
        "maximum_outputs_passing_rosenbrock_servo_rank_test": maximum,
        "maximum_integral_action_candidate_subsets": maximal,
        "outputs_in_at_least_one_maximum_candidate_subset": [output_names[i] for i in union],
        "outputs_in_every_maximum_candidate_subset": [output_names[i] for i in intersection],
        "all_outputs_pass_rosenbrock_servo_rank_test": maximum == output_count,
        "interpretation": (
            "A subset is a candidate for integral augmentation when its Rosenbrock matrix has full row rank at z=1. "
            "This excludes a zero-frequency invariant-zero obstruction for that output subset and makes it a candidate "
            "for integral augmentation; it is not by itself a stability, detectability, actuator-limit, or nonlinear-performance certificate."
        ),
    }


def analyze_rosenbrock(A, B, C, state_scale=None, rank_tolerance=DEFAULT_RANK_TOLERANCE,
                       unit_tolerance=DEFAULT_UNIT_TOLERANCE):
    """Return scaled Rosenbrock rank, left/right null directions and z=1 PBH tests.

    State deviations are scaled by ``state_scale``; actuator coordinates retain
    their native normalized command units and output coordinates are the
    normalized deviations produced by ``plant_equations.linearize``.
    """
    A0 = np.asarray(A, dtype=float)
    if A0.ndim != 2 or A0.shape[0] != A0.shape[1]:
        raise ValueError("A must be square")
    if state_scale is None:
        state_scale = np.ones(A0.shape[0])
    A, B, C, scale = _validate_matrices(A, B, C, state_scale, rank_tolerance)
    if not 0.0 < unit_tolerance < 1.0:
        raise ValueError("unit_tolerance must lie in (0, 1)")

    n, m = B.shape
    p = C.shape[0]
    A_scaled = (A * scale[None, :]) / scale[:, None]
    B_scaled = B / scale[:, None]
    C_scaled = C * scale[None, :]
    rosenbrock = np.block([
        [A_scaled - np.eye(n), B_scaled],
        [C_scaled, np.zeros((p, m))],
    ])
    rank, singular, relative = _rank_and_svd(rosenbrock, rank_tolerance)
    generic_rank_samples = []
    for z in GENERIC_Z_SAMPLES:
        matrix = np.block([
            [z * np.eye(n) - A_scaled, B_scaled.astype(complex)],
            [C_scaled.astype(complex), np.zeros((p, m), dtype=complex)],
        ])
        sample_rank, sample_singular, _ = _rank_and_svd(matrix, rank_tolerance)
        generic_rank_samples.append({
            "z": [float(z.real), float(z.imag)],
            "rank": sample_rank,
            "smallest_singular_value": float(sample_singular[-1]),
        })
    generic_rank_lower_bound = max(row["rank"] for row in generic_rank_samples)
    U, _, Vh = np.linalg.svd(rosenbrock, full_matrices=True)
    right_null = Vh[rank:, :].T
    left_null = U[:, rank:]
    # PBH tests at exactly z=1. The left eigenvectors determine controllability;
    # the right eigenvectors determine output visibility.
    unit_defect = A_scaled - np.eye(n)
    _, eig_singular, eig_relative = _rank_and_svd(unit_defect, rank_tolerance)
    pbh_control = np.hstack((unit_defect, B_scaled))
    pbh_observe = np.vstack((unit_defect, C_scaled))
    control_rank, control_sv, control_rel = _rank_and_svd(pbh_control, rank_tolerance)
    observe_rank, observe_sv, observe_rel = _rank_and_svd(pbh_observe, rank_tolerance)
    eigvals, eigvectors = np.linalg.eig(A_scaled)
    left_eigvals, left_eigvectors = np.linalg.eig(A_scaled.T)
    unit_indices = np.flatnonzero(np.abs(eigvals - 1.0) <= unit_tolerance)
    left_unit_indices = np.flatnonzero(np.abs(left_eigvals - 1.0) <= unit_tolerance)
    near_one = [complex(eigvals[index]) for index in unit_indices]
    right_eigenspace = _real_eigenspace_basis(eigvectors[:, unit_indices], rank_tolerance)
    left_eigenspace = _real_eigenspace_basis(left_eigvectors[:, left_unit_indices], rank_tolerance)
    left_input_coupling = left_eigenspace.T @ B_scaled
    controllable_unit_dimension = _matrix_rank(left_input_coupling, rank_tolerance)
    output_eigenspace = C_scaled @ right_eigenspace
    observable_unit_dimension = _matrix_rank(output_eigenspace, rank_tolerance)
    modal_report = analyze_modes(A_scaled, B_scaled, C_scaled, rank_tolerance=rank_tolerance)
    near_unit_modes = []
    for mode in modal_report["modes"]:
        if mode["radius"] >= NEAR_UNIT_RADIUS:
            near_unit_modes.append({
                key: mode[key] for key in ("eigenvalue", "radius", "controllable", "observable", "category",
                                           "pbh_control_min_relative_singular_value",
                                           "pbh_observe_min_relative_singular_value")
            } | {"amplitude_factor_over_100_ticks": float(mode["radius"] ** DEFAULT_DRIFT_HORIZON),
                 "drift_horizon_ticks": DEFAULT_DRIFT_HORIZON})

    right_rows = []
    for index in range(right_null.shape[1]):
        vector = right_null[:, index]
        state_direction, input_direction = vector[:n], vector[n:]
        output_residual = C_scaled @ state_direction
        right_rows.append({
            "basis_index": index,
            "dominant_state_components": _top_components(state_direction, STATE_NAMES[:n]),
            "state_components_scaled": {name: float(value) for name, value in zip(STATE_NAMES[:n], state_direction)},
            "dominant_input_components": _top_components(input_direction, INPUT_NAMES[:m]),
            "input_components": {name: float(value) for name, value in zip(INPUT_NAMES[:m], input_direction)},
            "output_constraint_residuals": {name: float(value) for name, value in zip(OUTPUT_NAMES[:p], output_residual)},
            "norm_state_component": float(np.linalg.norm(state_direction)),
            "norm_input_component": float(np.linalg.norm(input_direction)),
        })
    left_rows = []
    for index in range(left_null.shape[1]):
        vector = left_null[:, index]
        state_multipliers, output_multipliers = vector[:n], vector[n:]
        left_rows.append({
            "basis_index": index,
            "dominant_state_balance_components": _top_components(state_multipliers, STATE_NAMES[:n]),
            "state_balance_multipliers": {name: float(value) for name, value in zip(STATE_NAMES[:n], state_multipliers)},
            "dominant_output_constraint_components": _top_components(output_multipliers, OUTPUT_NAMES[:p]),
            "output_constraint_multipliers": {name: float(value) for name, value in zip(OUTPUT_NAMES[:p], output_multipliers)},
            "norm_state_balance_component": float(np.linalg.norm(state_multipliers)),
            "norm_output_constraint_component": float(np.linalg.norm(output_multipliers)),
        })

    return {
        "state_dimension": int(n),
        "input_dimension": int(m),
        "output_dimension": int(p),
        "rank_tolerance_relative": float(rank_tolerance),
        "state_scaling": "state deviations divided by maximum absolute nominal trajectory value (minimum scale 1); input units remain normalized command; outputs are divided by time-varying tolerance",
        "scaled_rosenbrock_matrix_shape": list(rosenbrock.shape),
        "rosenbrock_rank": rank,
        "rosenbrock_rank_deficiency": int(min(n + p, n + m) - rank),
        "rosenbrock_full_rank": bool(rank == min(n + p, n + m)),
        "generic_rosenbrock_rank_samples": generic_rank_samples,
        "generic_rosenbrock_rank_lower_bound": generic_rank_lower_bound,
        "z1_rank_drop_vs_generic_sampled_max": int(generic_rank_lower_bound - rank),
        "rank_at_relative_tolerances": {
            f"{tolerance:.0e}": int(np.count_nonzero(relative > tolerance))
            for tolerance in RANK_SENSITIVITY_TOLERANCES
        },
        "singular_values_descending": singular.tolist(),
        "relative_singular_values_descending": relative.tolist(),
        "smallest_singular_values": singular[-min(6, len(singular)):].tolist(),
        "left_nullspace_dimension": int(left_null.shape[1]),
        "right_nullspace_dimension": int(right_null.shape[1]),
        "right_null_directions": right_rows,
        "left_null_directions": left_rows,
        "unit_mode_pbh": {
            "unit_tolerance_eigenvalue_distance": float(unit_tolerance),
            "eigenvalues_within_unit_tolerance": [[float(value.real), float(value.imag)] for value in near_one],
            "unit_eigenspace_geometric_dimension": int(right_eigenspace.shape[1]),
            "unit_left_eigenspace_geometric_dimension": int(left_eigenspace.shape[1]),
            "unit_eigenspace_algebraic_multiplicity_within_tolerance": len(near_one),
            "unit_eigenspace_jordan_defect_estimate": int(max(len(near_one) - right_eigenspace.shape[1], 0)),
            "unit_eigenspace_controllable_dimension": int(controllable_unit_dimension),
            "unit_eigenspace_uncontrollable_dimension": int(max(left_eigenspace.shape[1] - controllable_unit_dimension, 0)),
            "unit_eigenspace_output_visible_dimension": int(observable_unit_dimension),
            "unit_eigenspace_output_hidden_dimension": int(max(right_eigenspace.shape[1] - observable_unit_dimension, 0)),
            "unit_right_eigenvectors": _basis_rows(right_eigenspace, STATE_NAMES[:n]),
            "unit_left_eigenvectors": _basis_rows(left_eigenspace, STATE_NAMES[:n]),
            "pbh_controllability_rank": int(control_rank),
            "pbh_controllability_required_rank": int(n),
            "pbh_controllability_full": bool(control_rank == n),
            "pbh_controllability_singular_values": control_sv.tolist(),
            "pbh_controllability_relative_singular_values": control_rel.tolist(),
            "pbh_observability_rank": int(observe_rank),
            "pbh_observability_required_rank": int(n),
            "pbh_observability_full": bool(observe_rank == n),
            "pbh_observability_singular_values": observe_sv.tolist(),
            "pbh_observability_relative_singular_values": observe_rel.tolist(),
            "A_minus_I_singular_values": eig_singular.tolist(),
            "A_minus_I_relative_singular_values": eig_relative.tolist(),
            "interpretation": "PBH ranks apply at z=1. The left unit eigenspace couples to B for controllability; the right unit eigenspace is seen through C for output visibility. For repeated/defective poles, only subspace dimensions are invariant, not individual basis vectors.",
        },
        "near_unit_modes": near_unit_modes,
        "dc_output_subset_test": _dc_output_subsets(A_scaled, B_scaled, C_scaled, OUTPUT_NAMES[:p], rank_tolerance),
        "nullspace_interpretation": "Right null directions satisfy (A-I)delta_x + B delta_u = 0 and C delta_x = 0. A left direction [q; v] satisfies q^T(A-I)+v^T C=0 and q^T B=0, expressing a compatibility constraint on state-balance and output equations. Neither nullspace alone proves that a specific finite-horizon disturbance has irreducible output error. Null bases may rotate when nullity exceeds one; subspaces, dimensions, and singular values are invariant.",
    }


def analyze_operating_point(product, tick, rank_tolerance=DEFAULT_RANK_TOLERANCE,
                            unit_tolerance=DEFAULT_UNIT_TOLERANCE):
    if product not in O.PRODUCTS:
        raise ValueError(f"unknown product {product!r}")
    tick = int(tick)
    if not 0 <= tick < T_TOTAL:
        raise ValueError(f"tick must be in [0, {T_TOTAL - 1}]")
    params = O.product_params(product, 1)
    nominal, states = O.nominal_program(params, T_TOTAL, states=True)
    bands = O.band(nominal)
    A, B, C = O.linearize(params, tick, states[0, tick], bands[0, tick])
    state_scale = np.maximum(np.max(np.abs(states[0]), axis=0), 1.0)
    result = analyze_rosenbrock(A, B, C, state_scale, rank_tolerance, unit_tolerance)
    product_key = next((key for key, name in PRODUCT_OF.items() if name == product), product)
    result.update({"product_key": product_key, "product": product, "tick": tick,
                   "state_scale": state_scale.tolist(), "nominal_output": nominal[0, tick].tolist()})
    return result


def build_report(products=None, ticks=DEFAULT_TICKS, rank_tolerance=DEFAULT_RANK_TOLERANCE,
                 unit_tolerance=DEFAULT_UNIT_TOLERANCE):
    products = list(O.PRODUCTS) if products is None else list(products)
    ticks = tuple(int(tick) for tick in ticks)
    if not products or any(product not in O.PRODUCTS for product in products):
        raise ValueError("products must be selected from plant_equations.PRODUCTS")
    if not ticks or any(tick < 0 or tick >= T_TOTAL for tick in ticks):
        raise ValueError("all operating ticks must be valid simulation ticks")
    cases = [analyze_operating_point(product, tick, rank_tolerance, unit_tolerance)
             for product in products for tick in ticks]
    max_counts = [case["dc_output_subset_test"]["maximum_outputs_passing_rosenbrock_servo_rank_test"] for case in cases]
    return {
        "study": "scaled frozen-time Rosenbrock steady-state feasibility at z=1",
        "rosenbrock_definition": "R(1) = [[A-I, B], [C, 0]] for discrete-time state/output deviations",
        "products": products,
        "ticks": list(ticks),
        "case_count": len(cases),
        "rank_tolerance_relative": float(rank_tolerance),
        "unit_eigenvalue_distance_tolerance": float(unit_tolerance),
        "cases": cases,
        "summary": {
            "full_output_rosenbrock_rank_cases": sum(case["rosenbrock_full_rank"] for case in cases),
            "maximum_full_output_rank_deficiency": max(case["rosenbrock_rank_deficiency"] for case in cases),
            "cases_with_generic_rank_25_and_z1_rank_drop_2": sum(
                case["generic_rosenbrock_rank_lower_bound"] == 25 and case["z1_rank_drop_vs_generic_sampled_max"] == 2
                for case in cases),
            "rank_counts_by_relative_tolerance": {
                f"{tolerance:.0e}": {
                    str(rank_value): sum(case["rank_at_relative_tolerances"][f"{tolerance:.0e}"] == rank_value
                                         for case in cases)
                    for rank_value in range(1, O.N_S + O.N_X + 1)
                    if any(case["rank_at_relative_tolerances"][f"{tolerance:.0e}"] == rank_value for case in cases)
                }
                for tolerance in RANK_SENSITIVITY_TOLERANCES
            },
            "maximum_outputs_passing_rosenbrock_servo_rank_test_range": [min(max_counts), max(max_counts)],
            "maximum_integral_action_candidate_output_sets": sorted({
                tuple(sorted(tuple(subset["outputs"])
                             for subset in case["dc_output_subset_test"]["maximum_integral_action_candidate_subsets"]))
                for case in cases
            }),
            "cases_with_all_8_outputs_passing_rosenbrock_servo_rank_test": sum(
                case["dc_output_subset_test"]["all_outputs_pass_rosenbrock_servo_rank_test"] for case in cases),
            "z1_pbh_controllable_cases": sum(case["unit_mode_pbh"]["pbh_controllability_full"] for case in cases),
            "z1_pbh_observable_cases": sum(case["unit_mode_pbh"]["pbh_observability_full"] for case in cases),
            "smallest_singular_value_range": [
                min(case["smallest_singular_values"][-1] for case in cases),
                max(case["smallest_singular_values"][-1] for case in cases),
            ],
            "second_smallest_singular_value_range": [
                min(case["smallest_singular_values"][-2] for case in cases),
                max(case["smallest_singular_values"][-2] for case in cases),
            ],
            "near_unit_mode_instances": sum(len(case["near_unit_modes"]) for case in cases),
            "near_unit_radius_range": [
                min(mode["radius"] for case in cases for mode in case["near_unit_modes"]),
                max(mode["radius"] for case in cases for mode in case["near_unit_modes"]),
            ],
            "near_unit_100_tick_amplitude_factor_range": [
                min(mode["amplitude_factor_over_100_ticks"] for case in cases for mode in case["near_unit_modes"]),
                max(mode["amplitude_factor_over_100_ticks"] for case in cases for mode in case["near_unit_modes"]),
            ],
            "near_unit_uncontrollable_visible_instances": sum(
                not mode["controllable"] and mode["observable"]
                for case in cases for mode in case["near_unit_modes"]),
            "near_unit_unobservable_unstable_instances": sum(
                not mode["observable"] and mode["radius"] >= 1.0
                for case in cases for mode in case["near_unit_modes"]),
        },
        "proposed_criteria_not_approved": {
            "stability": "Evaluate asymptotic stability on the stabilizable and detectable output-relevant realization. Report every discarded mode separately; do not discard any unobservable/uncontrollable mode with |lambda| >= 1. Do not silently call a defective unit/Jordan mode bounded-neutral.",
            "uncontrollable_drift": "For each uncontrollable but output-visible unit/near-unit mode, report the worst output deviation over the fixed 100-tick horizon in units of h_i; require a supervisor-approved bound on this finite-horizon drift, not zero steady-state error.",
            "integral_action": "Add integrators only for output subsets whose reduced Rosenbrock matrix has full row rank at z=1, then re-run PBH stabilizability/detectability and constrained LQI checks. This structural subset is a candidate, not an accepted regulator.",
            "static_error_limits": "Keep existing static-error limits unchanged until approved. Propose channel-specific reachable/unreachable criteria using the matrix result and a declared finite horizon; if limits are changed, freeze once before all-controller evaluation and training.",
        },
        "scope": "Structural frozen-time analysis only; no thresholds changed, no controller synthesized, no nonlinear acceptance or CNN training, no production checkpoint modified.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--products", default=",".join(PRODUCT_OF), help="product keys separated by commas")
    parser.add_argument("--ticks", default=",".join(map(str, DEFAULT_TICKS)), help="frozen-time ticks")
    parser.add_argument("--rank-tolerance", type=float, default=DEFAULT_RANK_TOLERANCE)
    parser.add_argument("--unit-tolerance", type=float, default=DEFAULT_UNIT_TOLERANCE)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    try:
        keys = [value.strip() for value in args.products.split(",") if value.strip()]
        products = [PRODUCT_OF.get(key, key) for key in keys]
        report = build_report(products, [int(value) for value in args.ticks.split(",") if value.strip()],
                              args.rank_tolerance, args.unit_tolerance)
    except (ValueError, np.linalg.LinAlgError) as error:
        parser.error(str(error))
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print("product | tick | rank(R) | nullity | PBH z=1 (control/observe) | max servo-rank candidate outputs")
    for case in report["cases"]:
        mode = case["unit_mode_pbh"]
        subset = case["dc_output_subset_test"]
        print(f"{case['product_key']} | {case['tick']} | {case['rosenbrock_rank']}/25 | "
              f"{case['rosenbrock_rank_deficiency']} | {mode['pbh_controllability_full']}/{mode['pbh_observability_full']} | "
              f"{subset['maximum_outputs_passing_rosenbrock_servo_rank_test']}/8")
        for direction in case["right_null_directions"]:
            state = ", ".join(item["name"] for item in direction["dominant_state_components"][:4])
            inputs = ", ".join(item["name"] for item in direction["dominant_input_components"][:4])
            print(f"  right-null[{direction['basis_index']}]: state={state or 'none'}; input={inputs or 'none'}")
        for direction in case["left_null_directions"]:
            states = ", ".join(item["name"] for item in direction["dominant_state_balance_components"][:4])
            outputs = ", ".join(item["name"] for item in direction["dominant_output_constraint_components"][:4])
            print(f"  left-null[{direction['basis_index']}]: state-balance={states or 'none'}; output-constraint={outputs or 'none'}")
        sets = ["{" + ",".join(item["outputs"]) + "}"
                for item in subset["maximum_integral_action_candidate_subsets"]]
        print(f"  max output subsets: {', '.join(sets)}")
        unit_states = [", ".join(item["name"] for item in row["dominant_components"][:3])
                       for row in mode["unit_right_eigenvectors"]]
        print(f"  z=1 eigenspace: geom/algebraic={mode['unit_eigenspace_geometric_dimension']}/"
              f"{mode['unit_eigenspace_algebraic_multiplicity_within_tolerance']}; "
              f"ctrl/visible dims={mode['unit_eigenspace_controllable_dimension']}/"
              f"{mode['unit_eigenspace_output_visible_dimension']}; states={unit_states}")
        print(f"  smallest scaled singular values: "
              f"{[float(f'{value:.3e}') for value in case['smallest_singular_values']]}")
    print(f"Summary: {report['summary']}")
    print(f"JSON report: {os.path.abspath(args.output)}")
    print("No acceptance limits, controller weights, or production checkpoints were changed; CNN training was not started.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())