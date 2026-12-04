"""Feasibility-first PBH effort and matched-model incremental LQI analysis.

This diagnostic synthesizes only frozen-time linear controllers. It does not
run nonlinear acceptance, alter production weights, or start CNN training.
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
from scipy.linalg import solve_discrete_are

import ode_regulators as R
import plant_equations as O
from config import T_TOTAL
from config_rl import RL
from gui.nomenclature import PRODUCT_OF
from plant_batch import S_MIN
from tools.analyze_modal_feasibility import DEFAULT_RANK_TOLERANCE, DEFAULT_TICKS, analyze_modes

NEAR_UNIT_RADIUS = 0.999
NUMERICAL_STABILITY_TOLERANCE = 1e-8
DEFAULT_HORIZON = 100
LQI_INTEGRAL_WEIGHTS = (1.0, 10.0, 100.0)
LQI_INCREMENT_WEIGHTS = (0.01, 0.1, 1.0, 10.0)
DEFAULT_OUTPUT = os.path.join(ROOT, "diagnostics", "stage3_feasibility.json")
PID_PROFILE_PATH = os.path.join(ROOT, "tuned", "pid_ode_profiles.json")


def scaled_linearization(product, tick):
    """Return the plant linearization in nominal-state and normalized-output units."""
    params = O.product_params(product, 1)
    nominal, states = O.nominal_program(params, T_TOTAL, states=True)
    bands = O.band(nominal)
    A, B, C = O.linearize(params, tick, states[0, tick], bands[0, tick])
    scale = np.maximum(np.max(np.abs(states[0]), axis=0), 1.0)
    return ((A * scale[None, :]) / scale[:, None], B / scale[:, None],
            C * scale[None, :], scale)


def _rate_plant(A, B):
    """Augment the plant with its held command; the LQI input is du."""
    n, m = B.shape
    return np.block([[A, B], [np.zeros((m, n)), np.eye(m)]]), np.vstack((B, np.eye(m)))


def _reachability_matrix(A, B, horizon):
    """Map chronological inputs to the terminal state over a finite horizon."""
    powers = [np.eye(A.shape[0])]
    for _ in range(horizon):
        powers.append(A @ powers[-1])
    return np.concatenate([powers[horizon - 1 - k] @ B for k in range(horizon)], axis=1)


def minimum_energy_transfer(A, B, target, horizon=DEFAULT_HORIZON):
    """Minimum-L2 input for target state; include du and accumulated-u peaks.

    The sequence is unconstrained. A sequence within limits is a constructive
    witness; an over-limit minimum-energy sequence alone is inconclusive.
    """
    A, B, target = np.asarray(A, float), np.asarray(B, float), np.asarray(target, float)
    horizon = int(horizon)
    if (A.ndim != 2 or A.shape[0] != A.shape[1] or B.ndim != 2 or B.shape[0] != A.shape[0]
            or target.shape != (A.shape[0],) or horizon < 1
            or not all(np.isfinite(value).all() for value in (A, B, target))):
        raise ValueError("expected finite compatible A, B, target and positive horizon")
    reach = _reachability_matrix(A, B, horizon)
    inputs, _, rank, singular = np.linalg.lstsq(reach, target, rcond=1e-12)
    residual = reach @ inputs - target
    sequence = inputs.reshape(horizon, B.shape[1])
    command = np.cumsum(sequence, axis=0)
    return {
        "horizon_ticks": horizon,
        "input_energy_sum_du_squared": float(np.sum(sequence ** 2)),
        "input_rms_du": float(np.sqrt(np.mean(sequence ** 2))),
        "peak_abs_du": float(np.max(np.abs(sequence))),
        "peak_abs_command_u": float(np.max(np.abs(command))),
        "target_residual_norm": float(np.linalg.norm(residual)),
        "reachability_rank": int(rank),
        "reachability_dimension": int(A.shape[0]),
        "reachability_min_singular_value": float(singular[-1]) if singular.size else 0.0,
        "controllability_gramian_min_eigenvalue": float(singular[-1] ** 2) if singular.size else 0.0,
        "du_sequence": sequence,
        "u_sequence": command,
    }


def _real_mode_directions(eigenvector):
    """Return unit directions spanning a real mode or sampled phases of a complex pair."""
    vector = np.asarray(eigenvector, dtype=complex)
    if np.linalg.norm(vector.imag) <= 1e-10:
        candidates = [vector.real]
    else:
        candidates = [np.cos(phase) * vector.real + np.sin(phase) * vector.imag
                      for phase in np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)]
    directions = []
    for candidate in candidates:
        norm = np.linalg.norm(candidate)
        if norm > 1e-12:
            directions.append(candidate / norm)
    return directions


def modal_effort(A, B, C, horizon=DEFAULT_HORIZON, near_unit_radius=NEAR_UNIT_RADIUS,
                 rank_tolerance=DEFAULT_RANK_TOLERANCE):
    """PBH values and Gramian/minimum-energy effort for every |pole| >= threshold."""
    structural = analyze_modes(A, B, C, rank_tolerance=rank_tolerance,
                               target_radius=near_unit_radius)
    A_rate, B_rate = _rate_plant(A, B)
    poles, vectors = np.linalg.eig(A)
    identity = np.eye(A.shape[0], dtype=complex)
    modes = []
    for index, pole in enumerate(poles):
        if abs(pole) < near_unit_radius:
            continue
        pbh_control = np.hstack((pole * identity - A, B.astype(complex)))
        pbh_observe = np.vstack((pole * identity - A, C.astype(complex)))
        control_sv = np.linalg.svd(pbh_control, compute_uv=False)
        observe_sv = np.linalg.svd(pbh_observe, compute_uv=False)
        directions = []
        for direction_index, direction in enumerate(_real_mode_directions(vectors[:, index])):
            target = np.r_[direction, np.zeros(B.shape[1])]
            transfer = minimum_energy_transfer(A_rate, B_rate, target, horizon)
            directions.append({
                "real_direction_index": direction_index,
                "unit_scaled_state_target": direction.tolist(),
                "min_energy_sum_du_squared": transfer["input_energy_sum_du_squared"],
                "rms_du": transfer["input_rms_du"],
                "peak_du_min_energy_sequence": transfer["peak_abs_du"],
                "peak_u_min_energy_sequence": transfer["peak_abs_command_u"],
                "target_residual_norm": transfer["target_residual_norm"],
                "reachability_rank": transfer["reachability_rank"],
                "reachability_min_singular_value": transfer["reachability_min_singular_value"],
            })
        modes.append({
            "eigenvalue": [float(pole.real), float(pole.imag)],
            "radius": float(abs(pole)),
            "pbh_control_min_relative_singular_value": float(control_sv[-1] / control_sv[0]),
            "pbh_observe_min_relative_singular_value": float(observe_sv[-1] / observe_sv[0]),
            "pbh_control_rank_at_relative_1e-8": int(np.linalg.matrix_rank(pbh_control, tol=1e-8 * control_sv[0])),
            "pbh_observe_rank_at_relative_1e-8": int(np.linalg.matrix_rank(pbh_observe, tol=1e-8 * observe_sv[0])),
            "directions": directions,
        })
    return {
        "near_unit_threshold_inclusive": float(near_unit_radius),
        "near_unit_modes": modes,
        "near_unit_mode_count_including_conjugates": len(modes),
        "gramian_input_model": "incremental actuator: state [scaled plant deviation, previous u], input du",
        "target_definition": "unit Euclidean norm in scaled plant-state eigenvector direction, terminal previous command zero",
        "energy_interpretation": (
            "finite-horizon unconstrained minimum sum(du^2); feasible peak sequence is a witness, but an over-limit "
            "minimum-energy sequence does not alone prove constrained infeasibility"),
        "structural_pbh_near_unit_modes": structural["near_unit_modes"],
    }


def _lqi_augmented_plant(A, B, C, integral_indices=None):
    """Build the plant with a held command and selected output-error integrators."""
    n, m = B.shape
    integral_indices = (np.arange(C.shape[0]) if integral_indices is None
                        else np.asarray(integral_indices, dtype=int))
    if integral_indices.ndim != 1 or np.any(integral_indices < 0) or np.any(integral_indices >= C.shape[0]):
        raise ValueError("integral_indices must select valid output rows")
    C_integral = C[integral_indices]
    p = C_integral.shape[0]
    A_aug = np.block([
        [A, B, np.zeros((n, p))],
        [np.zeros((m, n)), np.eye(m), np.zeros((m, p))],
        [C_integral, np.zeros((p, m)), np.eye(p)],
    ])
    B_aug = np.vstack((B, np.eye(m), np.zeros((p, m))))
    return A_aug, B_aug


def _lqi_matrices(A, B, C, integral_weight, increment_weight, integral_indices=None,
                  constraint_indices=(), constraint_weight=10.0):
    """Build incremental-actuator LQI with selected integrals and output penalties."""
    n, m = B.shape
    integral_indices = (np.arange(C.shape[0]) if integral_indices is None
                        else np.asarray(integral_indices, dtype=int))
    constraint_indices = np.asarray(constraint_indices, dtype=int)
    if (integral_indices.ndim != 1 or np.any(integral_indices < 0) or np.any(integral_indices >= C.shape[0])
            or constraint_indices.ndim != 1 or np.any(constraint_indices < 0)
            or np.any(constraint_indices >= C.shape[0]) or constraint_weight < 0.0):
        raise ValueError("invalid LQI integral/constraint output indices or weight")
    p = len(integral_indices)
    A_aug, B_aug = _lqi_augmented_plant(A, B, C, integral_indices)
    Q = np.diag(np.r_[np.ones(n), np.full(m, 0.01), np.full(p, integral_weight)])
    if constraint_indices.size:
        C_constraint = C[constraint_indices]
        Q[:n, :n] += float(constraint_weight) * (C_constraint.T @ C_constraint)
    R = np.eye(m) * increment_weight
    solution = solve_discrete_are(A_aug, B_aug, Q, R)
    gain = np.linalg.solve(R + B_aug.T @ solution @ B_aug, B_aug.T @ solution @ A_aug)
    return A_aug, B_aug, gain


def _pole_clusters(poles, tolerance=1e-8):
    """Group numerically repeated eigenvalues so PBH tests do not double-count modes."""
    clusters = []
    for index, pole in enumerate(poles):
        match = next((cluster for cluster in clusters
                      if abs(pole - cluster["representative"]) <= tolerance * max(1.0, abs(pole))), None)
        if match is None:
            clusters.append({"representative": pole, "indices": [index]})
        else:
            match["indices"].append(index)
            match["representative"] = np.mean(poles[match["indices"]])
    return clusters


def _closed_loop_spectrum(matrix, output_matrix, rho_limit, internal_tolerance=NUMERICAL_STABILITY_TOLERANCE):
    """Classify output-visible and internal modes using PBH observability at repeated poles."""
    poles, vectors = np.linalg.eig(matrix)
    clusters = _pole_clusters(poles)
    pending_modes = []
    for cluster in clusters:
        pole = cluster["representative"]
        observability = np.vstack((pole * np.eye(matrix.shape[0]) - matrix, output_matrix))
        singular = np.linalg.svd(observability, compute_uv=False)
        relative = singular / max(float(singular[0]), np.finfo(float).tiny)
        nullity = int(np.count_nonzero(relative <= 1e-8))
        eigenspace = vectors[:, cluster["indices"]]
        eigenspace_singular = np.linalg.svd(eigenspace, compute_uv=False)
        eigenspace_rank = int(np.count_nonzero(eigenspace_singular > eigenspace_singular[0] * 1e-8))
        basis = np.linalg.svd(eigenspace, full_matrices=False)[0][:, :eigenspace_rank]
        output_singular = np.linalg.svd(output_matrix @ basis, compute_uv=False)
        pending_modes.append({
            "eigenvalue": [float(pole.real), float(pole.imag)],
            "radius": float(abs(pole)),
            "algebraic_multiplicity": len(cluster["indices"]),
            "eigenspace_dimension": eigenspace_rank,
            "pbh_observability_nullity": nullity,
            "pbh_observability_min_relative_singular_value": float(relative[-1]),
            "output_projection_singular_values": output_singular,
            "eigenspace_basis": basis,
        })
    output_reference = max((float(row["output_projection_singular_values"][0])
                            for row in pending_modes if row["output_projection_singular_values"].size), default=0.0)
    mode_rows = []
    for row in pending_modes:
        output_singular = row.pop("output_projection_singular_values")
        row.pop("eigenspace_basis")
        threshold = output_reference * 1e-8
        output_rank = int(np.count_nonzero(output_singular > threshold)) if output_reference > 0.0 else 0
        eigenspace_rank = row["eigenspace_dimension"]
        row["output_visible_eigenspace_dimension"] = output_rank
        row["hidden_eigenspace_dimension"] = max(eigenspace_rank - output_rank, 0)
        row["jordan_defect"] = max(row["algebraic_multiplicity"] - eigenspace_rank, 0)
        row["output_visible"] = bool(output_rank > 0)
        mode_rows.append(row)
    output_modes = [row for row in mode_rows if row["output_visible"]]
    hidden_modes = [row for row in mode_rows if row["hidden_eigenspace_dimension"] > 0]
    hidden_jordan_modes = [row for row in hidden_modes
                           if row["radius"] >= 1.0 - internal_tolerance and row["jordan_defect"] > 0]
    output_mode = max(output_modes, key=lambda row: row["radius"], default=None)
    full_index = int(np.argmax(np.abs(poles)))
    output_rho = output_mode["radius"] if output_mode else 0.0
    hidden_rho = max((row["radius"] for row in hidden_modes), default=0.0)
    full_rho = float(np.max(np.abs(poles)))
    near_modes = [row for row in mode_rows if row["radius"] >= rho_limit]
    return {
        "full_closed_loop_radius": full_rho,
        "output_visible_closed_loop_radius": output_rho,
        "unobservable_internal_radius": hidden_rho,
        "max_full_mode": {"eigenvalue": [float(poles[full_index].real), float(poles[full_index].imag)],
                           "radius": full_rho},
        "max_output_visible_mode": output_mode,
        "near_unit_closed_loop_modes": near_modes,
        "unobservable_internal_modes_numerically_marginal": sum(
            row["hidden_eigenspace_dimension"] for row in hidden_modes
            if 1.0 - internal_tolerance <= row["radius"] <= 1.0 + internal_tolerance),
        "unobservable_internal_modes_unstable": sum(
            row["hidden_eigenspace_dimension"] for row in hidden_modes
            if row["radius"] > 1.0 + internal_tolerance),
        "hidden_internal_jordan_defective_near_unit_modes": hidden_jordan_modes,
        "hidden_internal_bounded_neutrality": not hidden_jordan_modes,
        "spectral_gate": bool(output_rho < rho_limit and hidden_rho <= 1.0 + internal_tolerance
                               and not hidden_jordan_modes),
        "asymptotic_output_stability": bool(output_rho < 1.0 and hidden_rho <= 1.0 + internal_tolerance
                                            and not hidden_jordan_modes),
    }


def _augmented_pbh_screen(matrix, inputs, outputs, near_unit_radius, tolerance=DEFAULT_RANK_TOLERANCE):
    """List near-unit LQI-augmentation modes with PBH controllability/visibility ratios."""
    poles, vectors = np.linalg.eig(matrix)
    identity = np.eye(matrix.shape[0], dtype=complex)
    modes = []
    for cluster in _pole_clusters(poles):
        pole = cluster["representative"]
        if abs(pole) < near_unit_radius:
            continue
        control_matrix = np.hstack((pole * identity - matrix, inputs.astype(complex)))
        control_singular = np.linalg.svd(control_matrix, compute_uv=False)
        control_relative = control_singular / max(float(control_singular[0]), np.finfo(float).tiny)
        control_nullity = int(np.count_nonzero(control_relative <= tolerance))
        observe_matrix = np.vstack((pole * identity - matrix, outputs))
        observe_singular = np.linalg.svd(observe_matrix, compute_uv=False)
        observe_relative = observe_singular / max(float(observe_singular[0]), np.finfo(float).tiny)
        observe_nullity = int(np.count_nonzero(observe_relative <= tolerance))
        eigenspace = vectors[:, cluster["indices"]]
        eigenspace_singular = np.linalg.svd(eigenspace, compute_uv=False)
        eigenspace_rank = int(np.count_nonzero(eigenspace_singular > eigenspace_singular[0] * tolerance))
        output_singular = np.linalg.svd(outputs @ eigenspace, compute_uv=False)
        output_rank = int(np.count_nonzero(output_singular > output_singular[0] * tolerance)) if output_singular.size else 0
        modes.append({
            "eigenvalue": [float(pole.real), float(pole.imag)],
            "radius": float(abs(pole)),
            "algebraic_multiplicity": len(cluster["indices"]),
            "eigenspace_dimension": eigenspace_rank,
            "output_visible_eigenspace_dimension": output_rank,
            "hidden_eigenspace_dimension": max(eigenspace_rank - output_rank, 0),
            "pbh_control_nullity": control_nullity,
            "pbh_control_min_relative_singular_value": float(control_relative[-1]),
            "pbh_observe_nullity": observe_nullity,
            "pbh_observe_min_relative_singular_value": float(observe_relative[-1]),
            "pbh_controllable_at_tolerance": bool(control_nullity == 0),
            "output_visible_at_tolerance": bool(output_rank > 0),
        })
    unit_or_unstable = [mode for mode in modes if mode["radius"] >= 1.0 - 1e-9]
    return {
        "near_unit_modes": modes,
        "stabilizable_for_discrete_dare": all(mode["pbh_controllable_at_tolerance"] for mode in unit_or_unstable),
        "near_unit_uncontrollable_modes": [mode for mode in modes if not mode["pbh_controllable_at_tolerance"]],
        "near_unit_output_unobservable_modes": [mode for mode in modes if not mode["output_visible_at_tolerance"]],
        "relative_pbh_tolerance": float(tolerance),
        "dare_precondition_note": "Uncontrollable modes on or outside the unit circle prevent a stabilizing discrete algebraic Riccati solution.",
    }


def _closed_loop_modal_effort(matrix, output_matrix, u_map, du_map, horizon, u_limit, du_limit,
                              near_unit_radius=NEAR_UNIT_RADIUS):
    """Peak actuator demand caused by unit-norm near-unit closed-loop modes."""
    poles, vectors = np.linalg.eig(matrix)
    projection = np.linalg.norm(output_matrix @ vectors, axis=0) / np.maximum(
        np.linalg.norm(vectors, axis=0), np.finfo(float).tiny)
    threshold = max(float(projection.max()) * 1e-8, np.finfo(float).tiny)
    rows = []
    for index, pole in enumerate(poles):
        if abs(pole) < near_unit_radius:
            continue
        for direction_index, direction in enumerate(_real_mode_directions(vectors[:, index])):
            state = direction.copy()
            peak_u, peak_du = 0.0, 0.0
            for _ in range(horizon):
                u = u_map @ state
                du = du_map @ state
                peak_u = max(peak_u, float(np.max(np.abs(u))))
                peak_du = max(peak_du, float(np.max(np.abs(du))))
                state = matrix @ state
            rows.append({
                "eigenvalue": [float(pole.real), float(pole.imag)],
                "radius": float(abs(pole)),
                "output_visible": bool(projection[index] > threshold),
                "real_direction_index": direction_index,
                "peak_abs_u": peak_u,
                "peak_u_to_limit": peak_u / u_limit,
                "peak_abs_du": peak_du,
                "peak_du_to_limit": peak_du / du_limit,
                "u_within_limit": bool(peak_u <= u_limit),
                "du_within_limit": bool(peak_du <= du_limit),
            })
    max_u = max(rows, key=lambda row: row["peak_abs_u"], default=None)
    max_du = max(rows, key=lambda row: row["peak_abs_du"], default=None)
    return {
        "initial_condition_definition": "unit Euclidean norm in the closed-loop eigenvector direction; unsaturated linear response",
        "horizon_ticks": int(horizon),
        "near_unit_mode_efforts": rows,
        "max_peak_u_mode": max_u,
        "max_peak_du_mode": max_du,
        "peak_abs_u": 0.0 if max_u is None else max_u["peak_abs_u"],
        "peak_u_to_limit": 0.0 if max_u is None else max_u["peak_u_to_limit"],
        "peak_abs_du": 0.0 if max_du is None else max_du["peak_abs_du"],
        "peak_du_to_limit": 0.0 if max_du is None else max_du["peak_du_to_limit"],
        "u_gate": bool(max_u is None or max_u["u_within_limit"]),
        "du_gate": bool(max_du is None or max_du["du_within_limit"]),
    }


def _pid_closed_loop(A, B, C, kp, ki, kd, integral_mask=None):
    """Active linear PID branch; an optional mask removes selected integral states."""
    n, m = B.shape
    Kp, Ki, Kd = (np.diag(np.asarray(value, dtype=float)) for value in (kp, ki, kd))
    mask = (np.ones(m, dtype=float) if integral_mask is None
            else np.asarray(integral_mask, dtype=float))
    if mask.shape != (m,) or not np.isfinite(mask).all():
        raise ValueError(f"integral_mask must be a finite vector of shape ({m},)")
    mask = np.clip(mask, 0.0, 1.0)
    integral_state = np.diag(mask)
    dimension = n + 3 * m
    u_map = np.hstack((Kp @ C + Kd @ C, integral_state, -Kd, np.zeros((m, m))))
    integral_row = np.hstack((integral_state @ Ki @ C, integral_state, np.zeros((m, 2 * m))))
    previous_error_row = np.hstack((C, np.zeros((C.shape[0], 3 * m))))
    previous_u_row = u_map
    plant_row = A @ np.hstack((np.eye(n), np.zeros((n, 3 * m)))) + B @ u_map
    matrix = np.vstack((plant_row, integral_row, previous_error_row, previous_u_row))
    output = np.hstack((C, np.zeros((C.shape[0], 3 * m))))
    previous_u_selector = np.zeros((m, dimension))
    previous_u_selector[:, n + 2 * m:n + 3 * m] = np.eye(m)
    return matrix, output, u_map, u_map - previous_u_selector


def _pid_gains(product):
    """Load the exact saved product PID profile, or tune in memory if it is absent."""
    try:
        with open(PID_PROFILE_PATH, encoding="utf-8") as stream:
            profile = json.load(stream).get("products", {}).get(product)
    except (OSError, ValueError, TypeError):
        profile = None
    if isinstance(profile, dict):
        try:
            gains = {key: np.asarray(profile[key], dtype=float) for key in ("kp", "ki", "kd")}
            if all(value.shape == (O.N_X,) and np.isfinite(value).all() for value in gains.values()):
                return gains, "tuned/pid_ode_profiles.json"
        except (KeyError, TypeError, ValueError):
            pass
    pid = R.tune_pid(product)
    return {key: np.asarray(getattr(pid, key), dtype=float) for key in ("kp", "ki", "kd")}, "ode_regulators.tune_pid in-memory fallback"


_MPC_CACHE = {}


def _mpc_closed_loop(A, B, C, product, tick, eps=1e-6, integral_mask=None):
    """Numerically linearize the configured MPC's active unsaturated one-step map."""
    controller = _MPC_CACHE.get(product)
    if controller is None:
        controller = R.MPC(product)
        _MPC_CACHE[product] = controller
    if integral_mask is not None:
        mask = np.asarray(integral_mask, dtype=float)
        if mask.shape != (B.shape[1],) or not np.isfinite(mask).all():
            raise ValueError(f"integral_mask must be a finite vector of shape ({B.shape[1]},)")
        controller.integral_mask = np.clip(mask, 0.0, 1.0)
    n, m = B.shape
    dimension = 2 * n + 2 * m
    probes = np.vstack((np.zeros((1, dimension)), np.eye(dimension) * eps))
    x = probes[:, :n]
    observer = probes[:, n:2 * n]
    disturbance = probes[:, 2 * n:2 * n + m]
    previous_u = probes[:, 2 * n + m:]
    controller.reset(len(probes))
    controller.dS = observer.copy()
    controller.d = disturbance.copy()
    controller.u = previous_u.copy()
    measured = x @ C.T
    logits = np.clip(measured / S_MIN, -50.0, 50.0)
    observed_n = 1.0 / (1.0 + np.exp(-logits))
    old_deadband = R.DB
    try:
        R.DB = 0.0
        command = controller.act(observed_n, tick)
    finally:
        R.DB = old_deadband
    x_next = x @ A.T + command @ B.T
    next_state = np.concatenate((x_next, controller.dS, controller.d, command), axis=1)
    matrix = ((next_state[1:] - next_state[0]) / eps).T
    u_map = ((command[1:] - command[0]) / eps).T
    previous_u_selector = np.zeros((m, dimension))
    previous_u_selector[:, 2 * n + m:] = np.eye(m)
    output = np.hstack((C, np.zeros((C.shape[0], dimension - n))))
    return matrix, output, u_map, u_map - previous_u_selector


def _baseline_report(matrix, output, u_map, du_map, horizon, rho_limit, u_limit, du_limit, controller, details=None):
    spectrum = _closed_loop_spectrum(matrix, output, rho_limit)
    effort = _closed_loop_modal_effort(matrix, output, u_map, du_map, horizon, u_limit, du_limit, rho_limit)
    failures = []
    if spectrum["output_visible_closed_loop_radius"] >= rho_limit:
        failures.append(f"output-visible radius is not below {rho_limit:g}")
    if spectrum["unobservable_internal_radius"] > 1.0 + NUMERICAL_STABILITY_TOLERANCE:
        failures.append("an unobservable internal mode is unstable beyond numerical tolerance")
    if not spectrum["hidden_internal_bounded_neutrality"]:
        failures.append("an unobservable near-unit mode has a Jordan defect and is not bounded-neutral")
    if not effort["u_gate"]:
        failures.append("near-unit modal command demand exceeds |u| limit")
    if not effort["du_gate"]:
        failures.append("near-unit modal increment demand exceeds |du| limit")
    return {
        "controller": controller,
        "linearization_branch": "active, unsaturated local branch; controller deadband disabled for derivative",
        "spectrum": spectrum,
        "effort": effort,
        "passes_rho_lt_1": spectrum["asymptotic_output_stability"],
        "passes_rho_lt_limit": spectrum["spectral_gate"],
        "passes_rho_and_u": bool(spectrum["spectral_gate"] and effort["u_gate"]),
        "passes_rho_u_and_du": bool(spectrum["spectral_gate"] and effort["u_gate"] and effort["du_gate"]),
        "failure_reasons": failures,
        "details": details or {},
    }


def synthesize_lqi(A, B, C, modes, horizon=DEFAULT_HORIZON, rho_limit=NEAR_UNIT_RADIUS,
                   u_limit=1.0, du_limit=1.0, integral_weights=LQI_INTEGRAL_WEIGHTS,
                   increment_weights=LQI_INCREMENT_WEIGHTS, integral_indices=None,
                   constraint_indices=(), constraint_weight=10.0):
    """Sweep LQI weights with selected integrators and penalties on monitored outputs."""
    n, m = B.shape
    p = C.shape[0]
    integral_indices = (np.arange(p) if integral_indices is None
                        else np.asarray(integral_indices, dtype=int))
    constraint_indices = np.asarray(constraint_indices, dtype=int)
    p_integral = len(integral_indices)
    C_aug = np.hstack((C, np.zeros((p, m + p_integral))))
    candidates = []
    for q_integral in integral_weights:
        for r_increment in increment_weights:
            try:
                A_aug, B_aug, gain = _lqi_matrices(
                    A, B, C, q_integral, r_increment, integral_indices,
                    constraint_indices, constraint_weight)
                closed = A_aug - B_aug @ gain
                spectrum = _closed_loop_spectrum(closed, C_aug, rho_limit)
                select_previous_u = np.zeros((m, A_aug.shape[0]))
                select_previous_u[:, n:n + m] = np.eye(m)
                du_map = -gain
                u_map = select_previous_u + du_map
                effort = _closed_loop_modal_effort(closed, C_aug, u_map, du_map, horizon,
                                                   u_limit, du_limit, rho_limit)
                candidates.append({
                    "integral_weight": float(q_integral),
                    "increment_weight": float(r_increment),
                    "synthesis_status": "ok",
                    **spectrum,
                    **effort,
                })
            except (ValueError, np.linalg.LinAlgError) as error:
                candidates.append({"integral_weight": float(q_integral),
                                    "increment_weight": float(r_increment),
                                    "synthesis_status": "failed", "synthesis_error": str(error)})
    solved = [item for item in candidates if item["synthesis_status"] == "ok"]
    asymptotically_stable = [item for item in solved if item["asymptotic_output_stability"]]
    target_candidates = [item for item in solved if item["spectral_gate"]]
    command_candidates = [item for item in target_candidates if item["u_gate"]]
    rate_candidates = [item for item in command_candidates if item["du_gate"]]

    def best(rows):
        return min(rows, key=lambda item: item["output_visible_closed_loop_radius"], default=None)

    best_raw = best(solved)
    best_unconstrained = best(asymptotically_stable)
    best_target = best(target_candidates)
    best_u = best(command_candidates)
    best_du = best(rate_candidates)
    augmentation_A, augmentation_B = _lqi_augmented_plant(A, B, C, integral_indices)
    augmented_modes = _augmented_pbh_screen(augmentation_A, augmentation_B, C_aug, rho_limit)

    def candidate_digest(item):
        if item is None:
            return None
        return {key: value for key, value in item.items() if key != "near_unit_mode_efforts"}

    if not solved:
        stage1_failure = "all DARE candidates failed; no unconstrained LQI spectrum was obtained"
    elif not best_unconstrained:
        stage1_failure = "no finite candidate has rho_out < 1 with non-unstable hidden modes"
    elif best_target is None:
        stage1_failure = (f"no candidate met rho_out < {rho_limit:g}; best output-stable candidate "
                          f"rho_out={best_unconstrained['output_visible_closed_loop_radius']:.9f}")
    elif not augmented_modes["stabilizable_for_discrete_dare"]:
        stage1_failure = "output candidate meets spectral gate, but augmented pair fails PBH stabilizability; DARE is exploratory"
    else:
        stage1_failure = None
    return {
        "controller": "matched-model incremental LQI with full-state feedback (frozen-time)",
        "input": "du; u(t)=u(t-1)+du(t)",
        "integral_state": "sum of normalized output deviation C x; anti-windup/nonlinear saturation not modeled",
        "integral_output_indices": integral_indices.tolist(),
        "nonintegrated_constraint_output_indices": constraint_indices.tolist(),
        "constraint_penalty_weight": float(constraint_weight),
        "weights_swept": {"Q_integral": list(integral_weights), "R_increment": list(increment_weights)},
        "limits": {"abs_u": float(u_limit), "abs_du": float(du_limit)},
        "required_output_radius_strictly_below": float(rho_limit),
        "lqi_augmented_pair_stabilizable_for_dare": augmented_modes["stabilizable_for_discrete_dare"],
        "lqi_augmented_near_unit_pbh": augmented_modes,
        "near_unit_plant_mode_count": sum(len(mode["directions"]) for mode in modes),
        "solver_candidate_count": len(solved),
        "solver_failure_count": len(candidates) - len(solved),
        "solver_failures": [{key: item[key] for key in ("integral_weight", "increment_weight", "synthesis_error")}
                             for item in candidates if item["synthesis_status"] == "failed"],
        "stages": {
            "1_unconstrained_output_radius": {
                "best_candidate": candidate_digest(best_unconstrained),
                "best_finite_candidate_unfiltered": candidate_digest(best_raw),
                "passes_rho_lt_1": bool(best_unconstrained),
                "passes_rho_lt_limit": bool(best_target),
                "certified_passes_rho_lt_limit": bool(best_target and augmented_modes["stabilizable_for_discrete_dare"]),
                "first_failure_if_any": stage1_failure,
            },
            "2_add_absolute_u_limit": {
                "best_candidate": candidate_digest(best_u),
                "passes": bool(best_u),
                "certified_passes": bool(best_u and augmented_modes["stabilizable_for_discrete_dare"]),
                "first_failure_if_any": ("blocked: no candidate meets rho target" if not best_target else
                                          "command |u| exceeds limit" if not best_u else None),
            },
            "3_add_incremental_du_limit": {
                "best_candidate": candidate_digest(best_du),
                "passes": bool(best_du),
                "certified_passes": bool(best_du and augmented_modes["stabilizable_for_discrete_dare"]),
                "first_failure_if_any": ("blocked: no candidate meets rho and |u| limits" if not best_u else
                                          "increment |du| exceeds limit" if not best_du else None),
            },
        },
        "candidate_summaries": [{key: value for key, value in item.items()
                                  if key != "near_unit_mode_efforts"} for item in candidates],
        "state_feedback_caveat": (
            "Full-state active linear branch only. An unsolved DARE is a failure of this LQI formulation/numerics, not proof "
            "that the plant itself is unreachable. Nonlinear saturation, output observer, product/tick switching and S1-S4 "
            "acceptance are not tested."),
    }


def analyze_case(product, tick, horizon=DEFAULT_HORIZON, rho_limit=NEAR_UNIT_RADIUS,
                 u_limit=1.0, du_limit=None):
    A, B, C, state_scale = scaled_linearization(product, tick)
    du_limit = float(RL["HEAD"]["DU_MAX"] if du_limit is None else du_limit)
    effort = modal_effort(A, B, C, horizon=horizon, near_unit_radius=rho_limit)
    lqi = synthesize_lqi(A, B, C, effort["near_unit_modes"], horizon=horizon,
                         rho_limit=rho_limit, u_limit=u_limit, du_limit=du_limit)

    gains, gain_source = _pid_gains(product)
    pid_matrix, pid_output, pid_u, pid_du = _pid_closed_loop(A, B, C, gains["kp"], gains["ki"], gains["kd"])
    pid_report = _baseline_report(pid_matrix, pid_output, pid_u, pid_du, horizon, rho_limit,
                                  u_limit, du_limit, "configured tuned PID",
                                  {"gain_source": gain_source, **{key: value.tolist() for key, value in gains.items()}})
    mpc_matrix, mpc_output, mpc_u, mpc_du = _mpc_closed_loop(A, B, C, product, tick)
    mpc_report = _baseline_report(mpc_matrix, mpc_output, mpc_u, mpc_du, horizon, rho_limit,
                                  u_limit, du_limit, "configured MPC",
                                  {"deadband": float(R.DB), "finite-difference_step": 1e-6})
    return {
        "product": product,
        "product_key": next((key for key, name in PRODUCT_OF.items() if name == product), product),
        "tick": int(tick),
        "state_scale": state_scale.tolist(),
        "linearization": {"A": A.tolist(), "B": B.tolist(), "C": C.tolist()},
        "open_loop_modal_effort": effort,
        "matched_lqi": lqi,
        "pid": pid_report,
        "mpc": mpc_report,
        "case_gates": {
            "lqi_rho_lt_1": bool(lqi["stages"]["1_unconstrained_output_radius"]["passes_rho_lt_1"]),
            "lqi_rho": bool(lqi["stages"]["1_unconstrained_output_radius"]["passes_rho_lt_limit"]),
            "lqi_rho_u": bool(lqi["stages"]["2_add_absolute_u_limit"]["passes"]),
            "lqi_rho_u_du": bool(lqi["stages"]["3_add_incremental_du_limit"]["passes"]),
            "lqi_dare_certified": bool(lqi["lqi_augmented_pair_stabilizable_for_dare"]),
            "lqi_certified_rho": bool(lqi["stages"]["1_unconstrained_output_radius"]["certified_passes_rho_lt_limit"]),
            "lqi_certified_rho_u": bool(lqi["stages"]["2_add_absolute_u_limit"]["certified_passes"]),
            "lqi_certified_rho_u_du": bool(lqi["stages"]["3_add_incremental_du_limit"]["certified_passes"]),
            "pid_rho_u_du": pid_report["passes_rho_u_and_du"],
            "mpc_rho_u_du": mpc_report["passes_rho_u_and_du"],
        },
    }


def build_report(products=None, ticks=DEFAULT_TICKS, horizon=DEFAULT_HORIZON,
                 rho_limit=NEAR_UNIT_RADIUS, u_limit=1.0, du_limit=None):
    products = list(O.PRODUCTS) if products is None else list(products)
    ticks = tuple(int(tick) for tick in ticks)
    if not products or any(product not in O.PRODUCTS for product in products):
        raise ValueError("products must be selected from plant_equations.PRODUCTS")
    if not ticks or any(tick < 0 or tick >= T_TOTAL for tick in ticks):
        raise ValueError("all operating ticks must be valid simulation ticks")
    if horizon < 1 or not 0.0 < rho_limit < 1.0 or u_limit <= 0.0 or (du_limit is not None and du_limit <= 0.0):
        raise ValueError("horizon and actuator limits must be positive; radius must lie in (0, 1)")
    cases = [analyze_case(product, tick, horizon, rho_limit, u_limit, du_limit)
             for product in products for tick in ticks]
    near_modes = [mode for case in cases for mode in case["open_loop_modal_effort"]["near_unit_modes"]]
    mode_directions = [direction for mode in near_modes for direction in mode["directions"]]
    lqi_passes = [case["case_gates"]["lqi_rho_u_du"] for case in cases]
    lqi_asymptotic_passes = [case["case_gates"]["lqi_rho_lt_1"] for case in cases]
    lqi_certified_passes = [case["case_gates"]["lqi_certified_rho_u_du"] for case in cases]
    pid_passes = [case["case_gates"]["pid_rho_u_du"] for case in cases]
    mpc_passes = [case["case_gates"]["mpc_rho_u_du"] for case in cases]
    lqi_gate_candidates = [case["matched_lqi"]["stages"]["3_add_incremental_du_limit"]["best_candidate"]
                           for case in cases if case["case_gates"]["lqi_rho_u_du"]]
    baseline_failure_counts = {}
    for controller_name in ("pid", "mpc"):
        reasons = [reason for case in cases for reason in case[controller_name]["failure_reasons"]]
        baseline_failure_counts[controller_name] = {
            reason: reasons.count(reason) for reason in dict.fromkeys(reasons)
        }
    return {
        "study": "Stage 3 feasibility-first modal effort; LQI bisection and tuned PID/MPC frozen-time comparison",
        "threshold": {"near_unit_inclusive": float(rho_limit), "required_rho_strictly_below": float(rho_limit)},
        "limits": {"abs_u": float(u_limit), "abs_du": float(RL["HEAD"]["DU_MAX"] if du_limit is None else du_limit)},
        "finite_horizon_ticks": int(horizon),
        "seed_status": "deterministic frozen-time calculation; no stochastic evaluation",
        "case_count": len(cases),
        "cases": cases,
        "near_unit_mode_summary": {
            "mode_instances": len(near_modes),
            "pbh_control_relative_singular_value_min": min(
                (mode["pbh_control_min_relative_singular_value"] for mode in near_modes), default=None),
            "pbh_observation_relative_singular_value_min": min(
                (mode["pbh_observe_min_relative_singular_value"] for mode in near_modes), default=None),
            "minimum_energy_sum_du_squared_range": [
                min((mode["directions"][i]["min_energy_sum_du_squared"]
                     for mode in near_modes for i in range(len(mode["directions"]))), default=0.0),
                max((mode["directions"][i]["min_energy_sum_du_squared"]
                     for mode in near_modes for i in range(len(mode["directions"]))), default=0.0),
            ],
            "minimum_energy_peak_u_range": [
                min((direction["peak_u_min_energy_sequence"] for direction in mode_directions), default=0.0),
                max((direction["peak_u_min_energy_sequence"] for direction in mode_directions), default=0.0),
            ],
            "minimum_energy_peak_du_range": [
                min((direction["peak_du_min_energy_sequence"] for direction in mode_directions), default=0.0),
                max((direction["peak_du_min_energy_sequence"] for direction in mode_directions), default=0.0),
            ],
            "limits": {"abs_u": float(u_limit),
                       "abs_du": float(RL["HEAD"]["DU_MAX"] if du_limit is None else du_limit)},
        },
        "gate_counts": {
            "lqi_rho_lt_1": sum(lqi_asymptotic_passes),
            "lqi_rho_target": sum(case["case_gates"]["lqi_rho"] for case in cases),
            "lqi_rho_then_u": sum(case["case_gates"]["lqi_rho_u"] for case in cases),
            "lqi_rho_then_u_then_du": sum(lqi_passes),
            "lqi_dare_certified_cases": sum(case["case_gates"]["lqi_dare_certified"] for case in cases),
            "lqi_certified_rho_then_u_then_du": sum(lqi_certified_passes),
            "tuned_pid_rho_u_du": sum(pid_passes),
            "mpc_rho_u_du": sum(mpc_passes),
            "case_count": len(cases),
        },
        "lqi_output_gate_candidate_metrics": {
            "candidate_count": len(lqi_gate_candidates),
            "output_radius_range": [
                min((candidate["output_visible_closed_loop_radius"] for candidate in lqi_gate_candidates), default=None),
                max((candidate["output_visible_closed_loop_radius"] for candidate in lqi_gate_candidates), default=None),
            ],
            "hidden_internal_radius_range": [
                min((candidate["unobservable_internal_radius"] for candidate in lqi_gate_candidates), default=None),
                max((candidate["unobservable_internal_radius"] for candidate in lqi_gate_candidates), default=None),
            ],
            "maximum_peak_u_to_limit": max((candidate["peak_u_to_limit"] for candidate in lqi_gate_candidates), default=None),
            "maximum_peak_du_to_limit": max((candidate["peak_du_to_limit"] for candidate in lqi_gate_candidates), default=None),
        },
        "baseline_failure_reason_counts": baseline_failure_counts,
        "all_cases_output_gate_feasible": all(lqi_passes),
        "all_cases_feasible": all(lqi_passes),
        "all_cases_with_certified_lqi_feasible": all(lqi_certified_passes),
        "interpretation": (
            "Frozen-time active-branch feasibility only. The LQI sequence separately tests rho < 1, rho < 0.999, then "
            "|u| and |du|. PID and MPC use the same output-visible rho and unit-mode actuator-demand criteria. "
            "Unobservable internal modes must be stable or numerically marginal. This does not prove nonlinear or "
            "output-feedback acceptance and does not authorize CNN training. Riccati gains from an augmented pair that fails "
            "the PBH stabilizability test are exploratory candidates, not certified infinite-horizon LQI solutions."),
        "cnn_or_training_started": False,
        "production_checkpoint_modified": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--products", default=",".join(PRODUCT_OF), help="product keys separated by commas")
    parser.add_argument("--ticks", default=",".join(map(str, DEFAULT_TICKS)))
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    parser.add_argument("--rho-limit", type=float, default=NEAR_UNIT_RADIUS)
    parser.add_argument("--u-limit", type=float, default=1.0)
    parser.add_argument("--du-limit", type=float, default=None,
                        help="defaults to configured RL HEAD.DU_MAX")
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    try:
        products = [PRODUCT_OF.get(key.strip(), key.strip()) for key in args.products.split(",") if key.strip()]
        ticks = [int(value.strip()) for value in args.ticks.split(",") if value.strip()]
        report = build_report(products, ticks, args.horizon, args.rho_limit, args.u_limit, args.du_limit)
    except (ValueError, np.linalg.LinAlgError) as error:
        parser.error(str(error))
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print("product | tick | LQI out/internal; max u:du; <1/.999/u/du | DARE PBH | PID out/internal; u:du | MPC out/internal; u:du")
    for case in report["cases"]:
        lqi = case["matched_lqi"]["stages"]
        best = (lqi["1_unconstrained_output_radius"]["best_candidate"] or
                lqi["1_unconstrained_output_radius"]["best_finite_candidate_unfiltered"])
        rho_out = ("n/a" if best is None else f"{best['output_visible_closed_loop_radius']:.9f}/"
                   f"{best['unobservable_internal_radius']:.12f};{best['peak_u_to_limit']:.2f}:"
                   f"{best['peak_du_to_limit']:.2f}")
        lqi_passes = (lqi["1_unconstrained_output_radius"]["passes_rho_lt_1"],
                      lqi["1_unconstrained_output_radius"]["passes_rho_lt_limit"],
                      lqi["2_add_absolute_u_limit"]["passes"],
                      lqi["3_add_incremental_du_limit"]["passes"])
        lqi_status = "/".join("P" if passes else "F" for passes in lqi_passes)
        pbh_status = "P" if case["matched_lqi"]["lqi_augmented_pair_stabilizable_for_dare"] else "F"
        pid_status = (f"{case['pid']['spectrum']['output_visible_closed_loop_radius']:.9f}/"
                      f"{case['pid']['spectrum']['unobservable_internal_radius']:.12f};"
                      f"{case['pid']['effort']['peak_u_to_limit']:.2f}:{case['pid']['effort']['peak_du_to_limit']:.2f}")
        mpc_status = (f"{case['mpc']['spectrum']['output_visible_closed_loop_radius']:.9f}/"
                      f"{case['mpc']['spectrum']['unobservable_internal_radius']:.12f};"
                      f"{case['mpc']['effort']['peak_u_to_limit']:.2f}:{case['mpc']['effort']['peak_du_to_limit']:.2f}")
        print(f"{case['product_key']} | {case['tick']} | {rho_out} {lqi_status} | {pbh_status} | "
              f"{pid_status} | {mpc_status}")
        for controller_name in ("pid", "mpc"):
            failures = case[controller_name]["failure_reasons"]
            if failures:
                print(f"  {controller_name.upper()} fail reason: {'; '.join(failures)}")
        lqi_failure = lqi["1_unconstrained_output_radius"]["first_failure_if_any"]
        if lqi_failure:
            print(f"  LQI spectral/DARE diagnosis: {lqi_failure}")
        lqi_failure = lqi["3_add_incremental_du_limit"]["first_failure_if_any"]
        if lqi_failure:
            print(f"  LQI stage stop: {lqi_failure}")
    summary = report["near_unit_mode_summary"]
    print(f"Near-unit PBH minima: control={summary['pbh_control_relative_singular_value_min']:.3e}, "
          f"observation={summary['pbh_observation_relative_singular_value_min']:.3e}; "
          f"minimum-energy peak |u| range={summary['minimum_energy_peak_u_range']}")
    gates = report["gate_counts"]
    print(f"Gates passed: LQI rho<1={gates['lqi_rho_lt_1']}/{gates['case_count']}, "
          f"rho<{args.rho_limit:g}={gates['lqi_rho_target']}/{gates['case_count']}, "
          f"rho+u={gates['lqi_rho_then_u']}/{gates['case_count']}, "
          f"rho+u+du={gates['lqi_rho_then_u_then_du']}/{gates['case_count']}; "
          f"DARE-PBH={gates['lqi_dare_certified_cases']}/{gates['case_count']}, "
          f"certified LQI={gates['lqi_certified_rho_then_u_then_du']}/{gates['case_count']}; "
          f"PID={gates['tuned_pid_rho_u_du']}/{gates['case_count']}; MPC={gates['mpc_rho_u_du']}/{gates['case_count']}")
    print(f"Stage 3 feasibility: {'PASS' if report['all_cases_feasible'] else 'FAIL'}; "
          f"report: {os.path.abspath(args.output)}")
    print("No nonlinear acceptance, CNN training, or production checkpoint update was performed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())