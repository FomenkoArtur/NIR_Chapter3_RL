"""Compare the unchanged spectral gate with horizon-aware diagnostics.

This is a frozen-time, unsaturated linear study only. It does not modify
acceptance limits, production weights, or start CNN training.
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh

import ode_regulators as R
import plant_equations as O
import ode_scenarios as Sc
from config import T_TOTAL
from config_rl import RL
from tools import servo_subspace_feasibility as SERVO
from tools import stage3_feasibility as S3

DEFAULT_OUTPUT = os.path.join(ROOT, "diagnostics", "stage3_criteria_comparison.json")
DEFAULT_RHO = 0.999
DEFAULT_HORIZON = 100
PRODUCT_ALIASES = {**SERVO.PRODUCT_OF, "axis": "Ось Ø60, сталь 45"}
INTEGRATOR_MASK = SERVO.INTEGRATOR_MASK
SIX_OUTPUT_INDICES = SERVO.SIX_OUTPUT_INDICES
NONINTEGRATED_INDICES = SERVO.NONINTEGRATED_INDICES


def complex_stability_radius(matrix, grid_points=256, refine_count=6):
    """Return the complex unstructured discrete-time stability radius.

    For a strictly stable matrix F, this is min_{|z|=1} sigma_min(zI-F),
    the smallest spectral-norm additive complex perturbation to F that can
    move a pole to the unit circle. It is coordinate dependent and is not a
    plant-uncertainty margin. An already unstable/marginal F has margin zero.
    """
    matrix = np.asarray(matrix, dtype=float)
    if (matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]
            or not np.isfinite(matrix).all() or grid_points < 16 or refine_count < 1):
        raise ValueError("matrix must be finite and square; grid_points >= 16 and refine_count >= 1")
    radius = float(np.max(np.abs(np.linalg.eigvals(matrix))))
    if radius >= 1.0:
        return {"radius": 0.0, "peak_resolvent": None, "closed_loop_radius": radius,
                "strictly_stable": False, "frequency_rad_per_tick": None}

    identity = np.eye(matrix.shape[0], dtype=complex)

    def sigma_min(omega):
        return float(np.linalg.svd(np.exp(1j * omega) * identity - matrix,
                                   compute_uv=False)[-1])

    grid = np.linspace(0.0, np.pi, grid_points + 1)
    values = np.asarray([sigma_min(omega) for omega in grid])
    local_minima = [index for index in range(1, grid_points)
                    if values[index] <= values[index - 1] and values[index] <= values[index + 1]]
    candidates = [(float(values[0]), 0.0), (float(values[-1]), np.pi)]
    for index in sorted(local_minima, key=lambda item: values[item])[:refine_count]:
        result = minimize_scalar(sigma_min, bounds=(grid[index - 1], grid[index + 1]),
                                 method="bounded", options={"xatol": 1e-11})
        candidates.append((float(result.fun), float(result.x)))
    margin, omega = min(candidates)
    return {"radius": margin, "peak_resolvent": (1.0 / margin if margin > 0.0 else None),
            "closed_loop_radius": radius, "strictly_stable": True,
            "frequency_rad_per_tick": omega, "frequency_cycles_per_tick": omega / (2.0 * np.pi),
            "definition": "min_{|z|=1} sigma_min(zI-F); complex unstructured additive perturbation of full closed-loop F"}


def finite_horizon_induced_gain(F, G, H, J, horizon=DEFAULT_HORIZON,
                               max_iterations=3000, tolerance=1e-9):
    """Estimate the finite-horizon induced l2 gain of w -> y.

    Dynamics are x[k+1]=F x[k]+G w[k], y[k]=H x[k]+J w[k], x[0]=0.
    The gain is the spectral norm of the finite block-Toeplitz map from a
    length-horizon disturbance sequence to the same-length output sequence.
    """
    F, G, H, J = (np.asarray(value, dtype=float) for value in (F, G, H, J))
    if (F.ndim != 2 or F.shape[0] != F.shape[1] or G.ndim != 2 or G.shape[0] != F.shape[0]
            or H.ndim != 2 or H.shape[1] != F.shape[0] or J.shape != (H.shape[0], G.shape[1])
            or horizon < 1 or max_iterations < 1 or tolerance <= 0.0
            or not all(np.isfinite(value).all() for value in (F, G, H, J))):
        raise ValueError("incompatible finite state-space matrices or invalid iteration parameters")
    state_dim, input_dim = G.shape
    output_dim = H.shape[0]

    def forward(sequence):
        state = np.zeros(state_dim)
        output = np.empty((horizon, output_dim))
        for tick in range(horizon):
            output[tick] = H @ state + J @ sequence[tick]
            state = F @ state + G @ sequence[tick]
        return output

    def adjoint(sequence):
        costate = np.zeros(state_dim)
        gradient = np.empty((horizon, input_dim))
        for tick in range(horizon - 1, -1, -1):
            gradient[tick] = J.T @ sequence[tick] + G.T @ costate
            costate = H.T @ sequence[tick] + F.T @ costate
        return gradient

    dimension = horizon * input_dim
    seed = np.arange(1, dimension + 1, dtype=float)
    initial = np.sin(seed * 0.7548776662466927) + np.cos(seed * 0.5698402909980532)
    initial /= np.linalg.norm(initial)

    def gramian_action(vector):
        sequence = np.asarray(vector).reshape(horizon, input_dim)
        return adjoint(forward(sequence)).reshape(-1)

    gramian = LinearOperator((dimension, dimension), matvec=gramian_action, dtype=float)
    eigenvalues = eigenvectors = None
    try:
        eigenvalues, eigenvectors = eigsh(gramian, k=1, which="LA", tol=tolerance,
                                         maxiter=max_iterations, v0=initial)
    except ArpackNoConvergence as error:
        eigenvalues, eigenvectors = error.eigenvalues, error.eigenvectors
    if eigenvalues is None or len(eigenvalues) == 0:
        return {"induced_l2_gain": None, "horizon_ticks": int(horizon),
                "converged": False, "eigen_residual": None,
                "iteration_limit": int(max_iterations),
                "input_definition": "eight disturbance channels scaled by ode_scenarios.AMP_NOM; unit l2 norm over the full horizon",
                "output_definition": "eight true process-output deviations normalized by the time-local tolerance; measurement noise excluded"}
    eigenvalue = max(float(eigenvalues[0]), 0.0)
    eigenvector = eigenvectors[:, 0]
    residual = float(np.linalg.norm(gramian_action(eigenvector) - eigenvalue * eigenvector))
    converged = residual <= tolerance * max(1.0, eigenvalue)
    gain = float(np.sqrt(eigenvalue))
    return {"induced_l2_gain": gain, "horizon_ticks": int(horizon),
            "converged": bool(converged), "eigen_residual": residual,
            "iteration_limit": int(max_iterations),
            "input_definition": "eight disturbance channels scaled by ode_scenarios.AMP_NOM; unit l2 norm over the full horizon",
            "output_definition": "eight true process-output deviations normalized by the time-local tolerance; measurement noise excluded"}


def _lqi_realization(A, B, C, E, D, product, tick, rho_limit):
    modal = S3.modal_effort(A, B, C, horizon=DEFAULT_HORIZON, near_unit_radius=rho_limit)
    report = S3.synthesize_lqi(
        A, B, C, modal["near_unit_modes"], horizon=DEFAULT_HORIZON, rho_limit=rho_limit,
        u_limit=1.0, du_limit=float(RL["HEAD"]["DU_MAX"]),
        integral_indices=SIX_OUTPUT_INDICES, constraint_indices=NONINTEGRATED_INDICES,
        constraint_weight=10.0)
    candidate = report["stages"]["1_unconstrained_output_radius"]["best_candidate"]
    if candidate is None:
        raise RuntimeError(f"no output-stable reduced LQI candidate for {product} at tick {tick}")
    A_aug, B_aug, gain = S3._lqi_matrices(
        A, B, C, candidate["integral_weight"], candidate["increment_weight"],
        SIX_OUTPUT_INDICES, NONINTEGRATED_INDICES, 10.0)
    F = A_aug - B_aug @ gain
    H = np.zeros((C.shape[0], F.shape[0]))
    H[:, :C.shape[1]] = C
    G = np.zeros((F.shape[0], E.shape[1]))
    G[:E.shape[0]] = E
    return F, G, H, D, report, candidate


def _pid_realization(A, B, C, E, D, product):
    gains, source = S3._pid_gains(product)
    F, H, _, _ = S3._pid_closed_loop(
        A, B, C, gains["kp"], gains["ki"], gains["kd"], integral_mask=INTEGRATOR_MASK)
    n, m = B.shape
    Kp, Ki, Kd = (np.diag(gains[key]) for key in ("kp", "ki", "kd"))
    integral_mask = np.diag(INTEGRATOR_MASK)
    measured_to_command = (Kp + Kd) @ D
    G = np.vstack((E + B @ measured_to_command,
                   integral_mask @ Ki @ D,
                   D,
                   measured_to_command))
    return F, G, H, D, {"gain_source": source, "disabled_integrators": ["x3", "x6"]}


def _mpc_disturbance_map(product, tick, A, B, E, D, eps=1e-5):
    """Differentiate the same active MPC step used for F with respect to process disturbance."""
    m = B.shape[1]
    controller = R.MPC(product)
    controller.integral_mask = INTEGRATOR_MASK.copy()
    controller.reset(m)
    controller.dS = np.zeros((m, A.shape[0]))
    controller.d = np.zeros((m, m))
    controller.u = np.zeros((m, m))
    disturbance_inputs = np.eye(m) * eps
    measured = disturbance_inputs @ D.T
    observed_n = 1.0 / (1.0 + np.exp(-np.clip(measured / SERVO.S3.S_MIN, -50.0, 50.0)))
    old_deadband = R.DB
    try:
        R.DB = 0.0
        command = controller.act(observed_n, tick)
    finally:
        R.DB = old_deadband
    x_next = command @ B.T + disturbance_inputs @ E.T
    next_state = np.concatenate((x_next, controller.dS, controller.d, command), axis=1)
    return next_state.T / eps


def _controller_realizations(product, tick, rho_limit):
    A, B, C, E, D, _ = SERVO.disturbance_jacobian(product, tick)
    amplitude = np.asarray(Sc.AMP_NOM, dtype=float)
    E_scaled, D_scaled = E * amplitude[None, :], D * amplitude[None, :]
    F_lqi, G_lqi, H_lqi, J_lqi, lqi_report, candidate = _lqi_realization(
        A, B, C, E_scaled, D_scaled, product, tick, rho_limit)

    F_pid, G_pid, H_pid, J_pid, pid_info = _pid_realization(
        A, B, C, E_scaled, D_scaled, product)

    F_mpc, H_mpc, _, _ = S3._mpc_closed_loop(
        A, B, C, product, tick, integral_mask=INTEGRATOR_MASK)
    G_mpc = _mpc_disturbance_map(product, tick, A, B, E_scaled, D_scaled)
    J_mpc = D_scaled
    mpc_info = {"disabled_disturbance_estimators": ["x3", "x6"],
                "linearization": "active unsaturated MPC branch; finite-difference disturbance injection"}
    return {
        "reduced_lqi": (F_lqi, G_lqi, H_lqi, J_lqi,
                        {"integral_weight": candidate["integral_weight"],
                         "increment_weight": candidate["increment_weight"],
                         "candidate_output_radius": candidate["output_visible_closed_loop_radius"],
                         "dare_stabilizable": lqi_report["lqi_augmented_pair_stabilizable_for_dare"],
                         "state_feedback": True}),
        "pid": (F_pid, G_pid, H_pid, D_scaled, pid_info),
        "mpc": (F_mpc, G_mpc, H_mpc, J_mpc, mpc_info),
    }


def analyze_case(product, product_key, tick, rho_limit=DEFAULT_RHO, horizon=DEFAULT_HORIZON):
    A, B, C, _, _, _ = SERVO.disturbance_jacobian(product, tick)
    controllers = _controller_realizations(product, tick, rho_limit)
    rows = {}
    for name, (F, G, H, J, details) in controllers.items():
        spectrum = S3._closed_loop_spectrum(F, H, rho_limit)
        robustness = complex_stability_radius(F)
        finite = finite_horizon_induced_gain(F, G, H, J, horizon=horizon)
        rows[name] = {
            "full_closed_loop_radius": spectrum["full_closed_loop_radius"],
            "output_visible_radius": spectrum["output_visible_closed_loop_radius"],
            "unobservable_internal_radius": spectrum["unobservable_internal_radius"],
            "all_internal_modes_asymptotically_stable": bool(spectrum["full_closed_loop_radius"] < 1.0),
            "output_asymptotically_stable": bool(spectrum["asymptotic_output_stability"]),
            "passes_unchanged_rho_0_999": bool(spectrum["spectral_gate"]),
            "complex_unstructured_stability_radius": robustness,
            "finite_horizon_disturbance_gain": finite,
            "controller_details": details,
        }
    return {"product": product, "product_key": product_key, "tick": int(tick), "controllers": rows}


def _range(values):
    values = [float(value) for value in values if value is not None and np.isfinite(value)]
    return {"min": min(values), "median": float(np.median(values)), "max": max(values)} if values else None


def build_report(products=None, ticks=SERVO.DEFAULT_TICKS, rho_limit=DEFAULT_RHO, horizon=DEFAULT_HORIZON):
    products = list(O.PRODUCTS) if products is None else list(products)
    ticks = tuple(int(value) for value in ticks)
    if not products or any(value not in O.PRODUCTS for value in products):
        raise ValueError("products must be selected from plant_equations.PRODUCTS")
    if not ticks or any(value < 0 or value >= T_TOTAL for value in ticks):
        raise ValueError("ticks must be valid plant ticks")
    if horizon < 1 or not 0.0 < rho_limit < 1.0:
        raise ValueError("horizon must be positive and rho_limit must lie in (0, 1)")
    cases = [analyze_case(product, key, tick, rho_limit, horizon)
             for key, product in ((key, SERVO.PRODUCT_OF[key])
                                  for key in SERVO.PRODUCT_OF if SERVO.PRODUCT_OF[key] in products)
             for tick in ticks]
    missing = [product for product in products if product not in [case["product"] for case in cases]]
    cases.extend(analyze_case(product, next((key for key, name in SERVO.PRODUCT_OF.items() if name == product), product), tick,
                              rho_limit, horizon)
                 for product in missing for tick in ticks)
    summary = {}
    for name in ("reduced_lqi", "pid", "mpc"):
        rows = [case["controllers"][name] for case in cases]
        summary[name] = {
            "case_count": len(rows),
            "output_stable_cases": sum(row["output_asymptotically_stable"] for row in rows),
            "all_internal_modes_stable_cases": sum(row["all_internal_modes_asymptotically_stable"] for row in rows),
            "unchanged_rho_0_999_passes": sum(row["passes_unchanged_rho_0_999"] for row in rows),
            "full_radius": _range(row["full_closed_loop_radius"] for row in rows),
            "output_radius": _range(row["output_visible_radius"] for row in rows),
            "complex_unstructured_stability_radius": _range(
                row["complex_unstructured_stability_radius"]["radius"] for row in rows),
            "finite_horizon_induced_l2_gain": _range(
                row["finite_horizon_disturbance_gain"]["induced_l2_gain"] for row in rows),
            "finite_horizon_gain_converged_cases": sum(
                row["finite_horizon_disturbance_gain"]["converged"] for row in rows),
        }
    return {
        "study": "stage3 criterion A/B comparison on shared frozen-time product/tick cases",
        "case_count": len(cases), "products": products, "ticks": list(ticks), "horizon_ticks": horizon,
        "criterion_A": {"unchanged_rho_limit": rho_limit,
                        "note": "No other acceptance threshold changed; existing nonlinear S1-S4 gates remain separate."},
        "criterion_B_proposal_not_approved": {
            "stability": "all output-visible closed-loop modes strictly inside the unit circle; any discarded internal modes must be stable or explicitly proven bounded-neutral",
            "robustness_metric": "complex unstructured additive stability radius of the full closed-loop state matrix in the declared normalized coordinates",
            "finite_horizon_metric": "induced l2 gain from a 100-tick sequence of nominal-amplitude process disturbances to true normalized outputs",
            "thresholds": "not selected; numerical thresholds require supervisor approval before any candidate evaluation or training",
        },
        "common_normalization": {
            "plant_states": "nominal-state-scaled coordinates from the frozen-time ODE linearization",
            "outputs": "true deviations divided by time-local tolerance; measurement noise excluded",
            "disturbance_inputs": "eight process disturbances scaled by ode_scenarios.AMP_NOM",
            "actuator_limits": {"abs_u": 1.0, "abs_du": float(RL["HEAD"]["DU_MAX"])},
        },
        "summary": summary,
        "cases": cases,
        "interpretation": (
            "Frozen-time unsaturated linear diagnostics only. The reduced LQI uses full-state feedback, so it is a benchmark, "
            "not yet a deployable output-feedback imitation teacher. PID/MPC are local active-branch approximations. "
            "No threshold was changed, no CNN training was run, and production checkpoints were not modified."
        ),
        "cnn_training_started": False,
        "production_checkpoint_modified": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--products", default="all",
                        help="all products, or comma-separated product aliases: shaft,flange,housing,axis,new")
    parser.add_argument("--ticks", default=",".join(map(str, SERVO.DEFAULT_TICKS)))
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    parser.add_argument("--rho-limit", type=float, default=DEFAULT_RHO)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    selected_products = (list(O.PRODUCTS) if args.products.strip().lower() == "all" else
                         [PRODUCT_ALIASES.get(value.strip(), value.strip()) for value in args.products.split(",")
                          if value.strip()])
    selected_ticks = [int(value.strip()) for value in args.ticks.split(",") if value.strip()]
    try:
        report = build_report(selected_products, selected_ticks, args.rho_limit, args.horizon)
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
        parser.error(str(error))
    parent = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(parent, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(f"Criterion A rho<{args.rho_limit:g}; cases={report['case_count']}; horizon={args.horizon}")
    for name, row in report["summary"].items():
        print(f"{name}: output-stable={row['output_stable_cases']}/{row['case_count']}; "
              f"rho gate={row['unchanged_rho_0_999_passes']}/{row['case_count']}; "
              f"complex stability radius={row['complex_unstructured_stability_radius']}; "
              f"finite-horizon gain={row['finite_horizon_induced_l2_gain']}")
    print(f"Report: {os.path.abspath(args.output)}")
    print("No acceptance limits or production checkpoints were changed; CNN training was not started.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())