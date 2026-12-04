"""Constrained DC-servo and six-output LQI feasibility diagnostics.

This report is exploratory and frozen-time only. It does not change acceptance
limits, production controllers/checkpoints, or start CNN training.
"""

import argparse
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
from scipy.optimize import LinearConstraint, linprog, minimize

import freq_analysis as FA
import ode_regulators as R
import ode_scenarios as Sc
import plant_equations as O
from config import N_PARAMS, T_TOTAL, WINDOW
from config_rl import RL
from gui.nomenclature import PRODUCT_OF
from tools import stage3_feasibility as S3

DEFAULT_TICKS = (40, 70, 85, 100)
DEFAULT_WEIGHTS = os.path.join(ROOT, "controller_rl.pt")
DEFAULT_OUTPUT = os.path.join(ROOT, "diagnostics", "servo_subspace_feasibility.json")
SIX_OUTPUT_INDICES = (0, 1, 3, 4, 6, 7)
NONINTEGRATED_INDICES = (2, 5)
SIX_OUTPUT_NAMES = tuple(f"x{i + 1}" for i in SIX_OUTPUT_INDICES)
NONINTEGRATED_NAMES = tuple(f"x{i + 1}" for i in NONINTEGRATED_INDICES)
INTEGRATOR_MASK = np.ones(N_PARAMS, dtype=float)
INTEGRATOR_MASK[list(NONINTEGRATED_INDICES)] = 0.0
SCENARIO_NAMES = ("S1", "S2", "S3")
RANK_TOLERANCE = 1e-10
EQUILIBRIUM_TOLERANCE = 1e-8


def disturbance_jacobian(product, tick, step=1e-4):
    """Finite-difference state and direct-output disturbance maps at a frozen point."""
    P = O.product_params(product, 1)
    nominal, states = O.nominal_program(P, T_TOTAL, states=True)
    bands = O.band(nominal)
    S = states[:, tick]
    u = np.zeros((1, N_PARAMS))
    E = np.zeros((O.N_S, N_PARAMS))
    D = np.zeros((N_PARAMS, N_PARAMS))
    for channel in range(N_PARAMS):
        delta = np.zeros((1, N_PARAMS))
        delta[0, channel] = step
        state_plus = O.advance(S, u, delta, float(tick), P)
        state_minus = O.advance(S, u, -delta, float(tick), P)
        output_plus = O.outputs(S, u, delta, float(tick), P)
        output_minus = O.outputs(S, u, -delta, float(tick), P)
        E[:, channel] = ((state_plus - state_minus)[0] / (2.0 * step))
        D[:, channel] = ((output_plus - output_minus)[0] / (2.0 * step * bands[0, tick]))
    A, B, C, state_scale = S3.scaled_linearization(product, tick)
    return A, B, C, E / state_scale[:, None], D, state_scale


def _bounded_output_fit(A, B, C, E, D, disturbance, output_indices, u_limit=1.0):
    """Minimize selected steady output error subject to exact state balance and |u| <= limit."""
    n, m = B.shape
    rows = np.asarray(output_indices, dtype=int)
    dynamic = np.hstack((np.eye(n) - A, -B))
    rhs = E @ disturbance
    U, singular, Vh = np.linalg.svd(dynamic, full_matrices=True)
    rank = int(np.count_nonzero(singular > singular[0] * RANK_TOLERANCE)) if singular.size else 0
    particular = (Vh[:rank].T @ ((U[:, :rank].T @ rhs) / singular[:rank])
                  if rank else np.zeros(n + m))
    balance_error = float(np.linalg.norm(dynamic @ particular - rhs))
    null = Vh[rank:].T
    if balance_error > EQUILIBRIUM_TOLERANCE * max(1.0, float(np.linalg.norm(rhs))):
        return {"equilibrium_exists": False, "state_balance_residual_norm": balance_error,
                "reason": "persistent forcing has no exact frozen-time state equilibrium"}

    y0 = C[rows] @ particular[:n] + D[rows] @ disturbance
    y_map = C[rows] @ null[:n]
    u0 = particular[n:]
    u_map = null[n:]
    free_dim = null.shape[1]

    # Unbounded-input optimum reports the command required to minimize the selected outputs.
    if free_dim:
        tie_weight = 1e-10
        matrix = np.vstack((y_map, tie_weight * u_map))
        target = np.r_[-y0, -tie_weight * u0]
        q_unbounded = np.linalg.lstsq(matrix, target, rcond=RANK_TOLERANCE)[0]
    else:
        q_unbounded = np.zeros(0)
    y_unbounded = y0 + y_map @ q_unbounded
    u_unbounded = u0 + u_map @ q_unbounded
    x_unbounded = particular[:n] + null[:n] @ q_unbounded
    full_y_unbounded = C @ x_unbounded + D @ disturbance

    q_bounded = None
    if free_dim:
        feasible = linprog(np.zeros(free_dim), A_ub=np.vstack((u_map, -u_map)),
                           b_ub=np.r_[u_limit - u0, u_limit + u0],
                           bounds=[(None, None)] * free_dim, method="highs")
        if feasible.success:
            q0 = feasible.x
            constraint = LinearConstraint(u_map, -u_limit - u0, u_limit - u0)

            def objective(q):
                error = y0 + y_map @ q
                command = u0 + u_map @ q
                return float(error @ error + 1e-10 * (command @ command))

            def gradient(q):
                error = y0 + y_map @ q
                command = u0 + u_map @ q
                return 2.0 * (y_map.T @ error + 1e-10 * u_map.T @ command)

            optimized = minimize(objective, q0, jac=gradient, constraints=[constraint], method="SLSQP",
                                 options={"ftol": 1e-12, "maxiter": 1000})
            q_bounded = optimized.x if optimized.success else q0
            optimizer_success = bool(optimized.success)
            optimizer_message = str(optimized.message)
        else:
            optimizer_success, optimizer_message = False, feasible.message
    else:
        optimizer_success = bool(np.max(np.abs(u0), initial=0.0) <= u_limit + 1e-9)
        optimizer_message = "no free equilibrium direction"
        if optimizer_success:
            q_bounded = np.zeros(0)

    if q_bounded is None:
        return {
            "equilibrium_exists": True, "bounded_equilibrium_exists": False,
            "bounded_input_state_equilibrium_exists": False,
            "state_balance_residual_norm": balance_error,
            "unconstrained_min_output_norm": float(np.linalg.norm(y_unbounded)),
            "unconstrained_output_residual_selected": y_unbounded.tolist(),
            "unconstrained_output_residual_all_channels": full_y_unbounded.tolist(),
            "unconstrained_residual_x3": float(full_y_unbounded[2]),
            "unconstrained_residual_x6": float(full_y_unbounded[5]),
            "unconstrained_state_deviation_scaled": x_unbounded.tolist(),
            "unconstrained_state_deviation_norm_scaled": float(np.linalg.norm(x_unbounded)),
            "unconstrained_state_deviation_peak_scaled": float(np.max(np.abs(x_unbounded), initial=0.0)),
            "unconstrained_required_u": u_unbounded.tolist(),
            "unconstrained_required_peak_abs_u": float(np.max(np.abs(u_unbounded), initial=0.0)),
            "output_feasibility_note": (
                "bounded_input_state_equilibrium_exists only means a state-balance solution exists with |u| within its limit; "
                "it does not mean the selected output residual is zero or within an acceptance tolerance."),
            "optimizer_success": False, "optimizer_message": str(optimizer_message),
        }

    y_bounded = y0 + y_map @ q_bounded
    u_bounded = u0 + u_map @ q_bounded
    x_bounded = particular[:n] + null[:n] @ q_bounded
    full_output = C @ x_bounded + D @ disturbance
    return {
        "equilibrium_exists": True,
        "bounded_equilibrium_exists": True,
        "bounded_input_state_equilibrium_exists": True,
        "state_balance_residual_norm": balance_error,
        "selected_outputs": [f"x{i + 1}" for i in rows],
        "bounded_min_output_norm": float(np.linalg.norm(y_bounded)),
        "bounded_output_residual_selected": y_bounded.tolist(),
        "bounded_output_residual_all_channels": full_output.tolist(),
        "bounded_residual_x3": float(full_output[2]),
        "bounded_residual_x6": float(full_output[5]),
        "bounded_state_deviation_scaled": x_bounded.tolist(),
        "bounded_state_deviation_norm_scaled": float(np.linalg.norm(x_bounded)),
        "bounded_state_deviation_peak_scaled": float(np.max(np.abs(x_bounded), initial=0.0)),
        "bounded_u": u_bounded.tolist(),
        "bounded_peak_abs_u": float(np.max(np.abs(u_bounded), initial=0.0)),
        "bounded_peak_abs_du": None,
        "unconstrained_min_output_norm": float(np.linalg.norm(y_unbounded)),
        "unconstrained_output_residual_selected": y_unbounded.tolist(),
        "unconstrained_output_residual_all_channels": full_y_unbounded.tolist(),
        "unconstrained_residual_x3": float(full_y_unbounded[2]),
        "unconstrained_residual_x6": float(full_y_unbounded[5]),
        "unconstrained_required_u": u_unbounded.tolist(),
        "unconstrained_required_peak_abs_u": float(np.max(np.abs(u_unbounded), initial=0.0)),
        "optimizer_success": bool(optimizer_success),
        "optimizer_message": str(optimizer_message),
        "output_feasibility_note": (
            "bounded_input_state_equilibrium_exists only means a state-balance solution exists with |u| within its limit; "
            "it does not mean the selected output residual is zero or within an acceptance tolerance."),
        "objective_note": "Euclidean norm of selected steady normalized outputs; 1e-10 command penalty only breaks ties. State deviations are unbounded, so large reported shifts may lie outside the local-linearization validity region.",
    }


def static_scenario_report(product, tick, A, B, C, E, D):
    P = O.product_params(product, 1)
    _, nominal = O.nominal_program(P, T_TOTAL, states=True)
    scale = np.maximum(np.max(np.abs(nominal[0]), axis=0), 1.0)
    rows = []
    for scenario_name in SCENARIO_NAMES:
        profile = Sc.scenario(scenario_name, T=T_TOTAL)[0]
        persistent = profile[-1].copy()
        item = {"scenario": scenario_name, "persistent_disturbance_physical": persistent.tolist()}
        if scenario_name == "S2":
            active_ticks = np.flatnonzero(np.max(np.abs(profile), axis=1) > 0.0)
            impulse = profile[int(active_ticks[0])] if active_ticks.size else np.zeros(N_PARAMS)
            transient = {"0": {"normalized_output": (D @ impulse).tolist(),
                                "x3": float((D @ impulse)[2]), "x6": float((D @ impulse)[5])}}
            state = E @ impulse
            for elapsed in (1, 10, 100):
                state_at = np.linalg.matrix_power(A, elapsed - 1) @ state
                y = C @ state_at
                transient[str(elapsed)] = {"normalized_output": y.tolist(),
                                           "x3": float(y[2]), "x6": float(y[5])}
            item["interpretation"] = "S2 is a one-tick pulse, so it has no persistent DC forcing; report pulse transient separately."
            item["pulse_transient_frozen_model_after_ticks"] = transient
        disturbance = persistent
        item["all_eight_outputs"] = _bounded_output_fit(
            A, B, C, E, D, disturbance, tuple(range(N_PARAMS)))
        item["six_independent_outputs"] = _bounded_output_fit(
            A, B, C, E, D, disturbance, SIX_OUTPUT_INDICES)
        rows.append(item)
    selected_C = C[list(SIX_OUTPUT_INDICES)]
    reduced_rosenbrock = np.block([
        [A - np.eye(A.shape[0]), B],
        [selected_C, np.zeros((len(SIX_OUTPUT_INDICES), B.shape[1]))],
    ])
    singular = np.linalg.svd(reduced_rosenbrock, compute_uv=False)
    relative = singular / max(float(singular[0]), np.finfo(float).tiny)
    rank = int(np.count_nonzero(relative > RANK_TOLERANCE))
    return {
        "scenarios": rows,
        "six_output_rosenbrock": {
            "outputs": list(SIX_OUTPUT_NAMES), "shape": list(reduced_rosenbrock.shape),
            "relative_rank_tolerance": RANK_TOLERANCE, "rank": rank,
            "required_full_row_rank": reduced_rosenbrock.shape[0],
            "full_row_rank": rank == reduced_rosenbrock.shape[0],
            "condition_number_nonzero_singular_values": float(singular[0] / singular[-1]) if singular[-1] > 0 else None,
            "smallest_singular_value": float(singular[-1]),
            "relative_smallest_singular_value": float(relative[-1]),
            "interpretation": "Condition number is for the row-full-rank rectangular servo matrix, in scaled state/output coordinates.",
        },
        "state_scale": scale.tolist(),
        "actuator_bound": 1.0,
    }


def _cnn_linearization(weights_path):
    try:
        from tools.linearize_network import _load_actor, linearize

        feat, ac, loader = _load_actor(weights_path)
        (fir, _, _, _, _, u_prev_active, _) = linearize(ac, WINDOW)
        digest = hashlib.sha256()
        with open(weights_path, "rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return {"available": True, "source": os.path.abspath(weights_path), "sha256": digest.hexdigest(),
                "loader": loader, "features": feat, "fir": fir,
                "u_prev_jac": u_prev_active}
    except Exception as error:
        return {"available": False, "source": os.path.abspath(weights_path),
                "error": f"{type(error).__name__}: {error}"}


def _masked_spectrum(matrix, C, rho_limit):
    output = np.zeros((C.shape[0], matrix.shape[0]))
    output[:, :C.shape[1]] = C
    report = S3._closed_loop_spectrum(matrix, output, rho_limit)
    return {key: report[key] for key in (
        "full_closed_loop_radius", "output_visible_closed_loop_radius", "unobservable_internal_radius",
        "spectral_gate", "asymptotic_output_stability", "unobservable_internal_modes_unstable",
        "hidden_internal_bounded_neutrality")}


def analyze_case(product, tick, horizon, rho_limit, cnn):
    A, B, C, E, D, state_scale = disturbance_jacobian(product, tick)
    modal = S3.modal_effort(A, B, C, horizon=horizon, near_unit_radius=rho_limit)
    six_lqi = S3.synthesize_lqi(
        A, B, C, modal["near_unit_modes"], horizon=horizon, rho_limit=rho_limit,
        u_limit=1.0, du_limit=float(RL["HEAD"]["DU_MAX"]),
        integral_indices=SIX_OUTPUT_INDICES, constraint_indices=NONINTEGRATED_INDICES,
        constraint_weight=10.0)

    gains, gain_source = S3._pid_gains(product)
    pid_matrix, pid_output, pid_u, pid_du = S3._pid_closed_loop(
        A, B, C, gains["kp"], gains["ki"], gains["kd"], integral_mask=INTEGRATOR_MASK)
    pid_spectrum = S3._closed_loop_spectrum(pid_matrix, pid_output, rho_limit)
    mpc_matrix, mpc_output, _, _ = S3._mpc_closed_loop(
        A, B, C, product, tick, integral_mask=INTEGRATOR_MASK)
    mpc_spectrum = S3._closed_loop_spectrum(mpc_matrix, mpc_output, rho_limit)

    cnn_spectrum = {"available": False, "reason": "CNN checkpoint linearization unavailable"}
    if cnn["available"]:
        cnn_matrix = FA.closed_loop_matrix(
            A, B, C, cnn["fir"], u_prev_jac=cnn["u_prev_jac"],
            command_integrator_mask=INTEGRATOR_MASK)
        cnn_spectrum = {"available": True, **_masked_spectrum(cnn_matrix, C, rho_limit),
                        "disabled_command_integrators": list(NONINTEGRATED_NAMES),
                        "linearization": "active unsaturated actor branch; command accumulator removed on x3/x6"}

    return {
        "product": product,
        "product_key": next((key for key, name in PRODUCT_OF.items() if name == product), product),
        "tick": int(tick),
        "state_scale": state_scale.tolist(),
        "integral_output_indices": list(SIX_OUTPUT_INDICES),
        "integral_outputs": list(SIX_OUTPUT_NAMES),
        "nonintegrated_constraint_outputs": list(NONINTEGRATED_NAMES),
        "nonintegrated_output_penalty": (
            "zero-centered quadratic penalty in the LQI state cost; this is a soft penalty, not a hard corridor constraint "
            "or a deadband penalty applied only outside the acceptance band"),
        "lqi_six_output_integrals": six_lqi,
        "pid_integrators_disabled_on_x3_x6": {
            "gain_source": gain_source,
            **_masked_spectrum(pid_matrix, C, rho_limit),
            "disabled_pid_integrators": list(NONINTEGRATED_NAMES),
        },
        "mpc_integrators_disabled_on_x3_x6": {
            **_masked_spectrum(mpc_matrix, C, rho_limit),
            "disabled_disturbance_estimators": list(NONINTEGRATED_NAMES),
        },
        "cnn_accumulators_disabled_on_x3_x6": cnn_spectrum,
        "static_scenario_feasibility": static_scenario_report(product, tick, A, B, C, E, D),
    }


def build_report(products=None, ticks=DEFAULT_TICKS, horizon=100, rho_limit=0.999,
                 weights_path=DEFAULT_WEIGHTS):
    products = list(O.PRODUCTS) if products is None else list(products)
    ticks = tuple(int(tick) for tick in ticks)
    if not products or any(product not in O.PRODUCTS for product in products):
        raise ValueError("products must be selected from plant_equations.PRODUCTS")
    if not ticks or any(tick < 0 or tick >= T_TOTAL for tick in ticks):
        raise ValueError("all operating ticks must be valid simulation ticks")
    if horizon < 1 or not 0.0 < rho_limit < 1.0:
        raise ValueError("horizon must be positive and rho_limit must lie in (0, 1)")
    cnn = _cnn_linearization(weights_path)
    cases = [analyze_case(product, tick, horizon, rho_limit, cnn)
             for product in products for tick in ticks]
    return {
        "study": "constrained steady-state output feasibility and six-output-integral LQI counterfactual",
        "selected_integral_outputs": list(SIX_OUTPUT_NAMES),
        "x3_x6_treatment": (
            "no x3/x6 integral states; outputs receive a zero-centered quadratic LQI state penalty and remain in full "
            "output stability tests; the penalty is soft, not a hard corridor constraint"),
        "integrator_mask": INTEGRATOR_MASK.astype(int).tolist(),
        "thresholds_unchanged": {"rho_limit": float(rho_limit), "abs_u": 1.0,
                                 "abs_du": float(RL["HEAD"]["DU_MAX"])},
        "products": products, "ticks": list(ticks), "horizon_ticks": int(horizon),
        "cnn_checkpoint": {key: value for key, value in cnn.items() if key not in ("fir", "u_prev_jac")},
        "case_count": len(cases), "cases": cases,
        "proposed_criteria_not_approved": {
            "static": "Keep existing static-error limits unchanged. Present bounded minimum steady residual and x3/x6 separately; S2 is transient because its disturbance is a one-tick pulse.",
            "lqi": "Use integrators only on x1,x2,x4,x5,x7,x8; x3/x6 currently receive a soft zero-centered quadratic penalty, not a hard band constraint. A band-aware constrained design and nonlinear acceptance remain future work.",
            "stability": "Compare frozen-time output-visible and internal radii after removing only the specified x3/x6 accumulator states; this is a counterfactual, not a production-controller change.",
        },
        "cnn_training_started": False,
        "production_checkpoint_modified": False,
        "scope": "Frozen-time linear analysis; no nonlinear acceptance or training was run.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--products", default=",".join(PRODUCT_OF))
    parser.add_argument("--ticks", default=",".join(map(str, DEFAULT_TICKS)))
    parser.add_argument("--horizon", type=int, default=100)
    parser.add_argument("--rho-limit", type=float, default=0.999)
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    products = [PRODUCT_OF.get(key.strip(), key.strip()) for key in args.products.split(",") if key.strip()]
    ticks = [int(value.strip()) for value in args.ticks.split(",") if value.strip()]
    try:
        report = build_report(products, ticks, args.horizon, args.rho_limit, args.weights)
    except (ValueError, np.linalg.LinAlgError) as error:
        parser.error(str(error))
    parent = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(parent, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print("product | tick | R6 cond/rank | static S1/S2/S3 | rho output PID/MPC/CNN (x3/x6 integrators off)")
    for case in report["cases"]:
        dc = case["static_scenario_feasibility"]
        residuals = [row["all_eight_outputs"].get("bounded_min_output_norm") for row in dc["scenarios"]]
        radii = [case[name].get("output_visible_closed_loop_radius")
                 for name in ("pid_integrators_disabled_on_x3_x6", "mpc_integrators_disabled_on_x3_x6")]
        radii.append(case["cnn_accumulators_disabled_on_x3_x6"].get("output_visible_closed_loop_radius"))
        print(f"{case['product_key']} | {case['tick']} | "
              f"{dc['six_output_rosenbrock']['condition_number_nonzero_singular_values']:.3e}/"
              f"{dc['six_output_rosenbrock']['rank']} | "
              f"{[None if value is None else round(value, 6) for value in residuals]} | "
              f"{[None if value is None else round(value, 8) for value in radii]}")
    print(f"CNN checkpoint: {'available' if report['cnn_checkpoint']['available'] else 'unavailable'}")
    if not report["cnn_checkpoint"]["available"]:
        print(f"  {report['cnn_checkpoint']['error']}")
    print(f"JSON report: {os.path.abspath(args.output)}")
    print("No acceptance thresholds or production checkpoints were changed; CNN training was not started.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
