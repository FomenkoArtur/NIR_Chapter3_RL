"""Frozen-time frequency analysis of the physical plant and a learned incremental controller.

The actor is represented by its local FIR Jacobian over the complete input window;
the command accumulator and any local dependence on the previous command are
included explicitly. The analysis is local to an unsaturated active branch
because saturation and the command deadzone are nonlinear.
"""

import json
from pathlib import Path

import numpy as np

import plant_equations as O
from config import N_PARAMS, T_START, T_TOTAL
from plant_batch import S_MIN

DEFAULT_CONTROLLER_PATH = Path(__file__).resolve().parent / 'tools' / 'controller_freq.json'
FEATURE_PER_Y = 1.0 / (2.0 * S_MIN)
DEFAULT_LINEARIZATION_T = min(100, T_TOTAL - 2)
DEFAULT_FREQUENCY_TICKS = tuple(sorted({T_START, *O.T_SWITCH, DEFAULT_LINEARIZATION_T}))
STABILITY_MARGIN = 1e-3
STABILITY_TOL = 1e-5
OBSERVABILITY_TOL = 1e-8
_NOMINAL_CACHE = {}


def classify_poles(poles, tolerance=STABILITY_TOL):
    """Classify a discrete local loop by its spectral radius and the unit circle."""
    poles = np.asarray(poles, dtype=complex).reshape(-1)
    if poles.size == 0 or not np.isfinite(poles).all():
        raise ValueError('Для классификации нужны конечные дискретные полюса')
    rho = float(np.max(np.abs(poles)))
    if rho < 1.0 - STABILITY_MARGIN:
        status = 'stable'
    elif rho <= 1.0 + tolerance:
        status = 'marginal'
    else:
        status = 'unstable'
    return status, rho


def load_controller_fir(path=DEFAULT_CONTROLLER_PATH):
    """Load per-channel actor FIR coefficients from the torch-side export tool."""
    with open(path, encoding='utf-8') as f:
        data = json.load(f)
    fir = np.asarray(data['fir_du_dfeature'], dtype=float)
    if fir.ndim != 2 or fir.shape[0] != N_PARAMS or not np.isfinite(fir).all():
        raise ValueError(f'Некорректная FIR-матрица регулятора в {path}')
    point_fir = np.asarray(data.get('fir_at_operating_point', fir), dtype=float)
    if point_fir.shape != fir.shape or not np.isfinite(point_fir).all():
        raise ValueError(f'Некорректная FIR-матрица рабочей точки регулятора в {path}')
    data['fir_at_operating_point'] = point_fir.tolist()
    for key in ('du_du_prev_active', 'du_du_prev_at_operating_point'):
        data[key] = _command_jacobian(data.get(key)).tolist()
    return fir, data


def plant_linearization(product, t=DEFAULT_LINEARIZATION_T):
    """Return the normalized-output discrete plant (A, B, C) frozen at schedule tick t."""
    if product not in _NOMINAL_CACHE:
        P = O.product_params(product, 1)
        x_star, states = O.nominal_program(P, T_TOTAL, states=True)
        _NOMINAL_CACHE[product] = (P, x_star, states, O.band(x_star))
    P, _, states, bands = _NOMINAL_CACHE[product]
    A, B, C = O.linearize(P, t, states[0, t], bands[0, t])
    return A, B, C


def _command_jacobian(u_prev_jac):
    if u_prev_jac is None:
        return np.zeros((N_PARAMS, N_PARAMS), dtype=float)
    jac = np.asarray(u_prev_jac, dtype=float)
    if jac.shape != (N_PARAMS, N_PARAMS) or not np.isfinite(jac).all():
        raise ValueError(f'Ожидается конечная матрица du/du_prev формы ({N_PARAMS}, {N_PARAMS})')
    return jac


def controller_response(taps, omega, feature_per_y=FEATURE_PER_Y, u_prev_jac=None):
    """Controller transfer matrix from normalized plant error to applied command.

    FIR columns are ordered like the actor input window: oldest to newest.
    Convert them to delay order (current sample first) for the z transform.
    ``u_prev_jac`` contributes to the denominator ``I - (I+Ku)z^-1``.
    """
    taps = np.asarray(taps, dtype=float)
    if taps.ndim != 2 or taps.shape[0] != N_PARAMS:
        raise ValueError(f'Ожидается FIR формы ({N_PARAMS}, window), получено {taps.shape}')
    taps = taps[:, ::-1]
    w = np.asarray(omega, dtype=float).reshape(-1)
    delays = np.arange(taps.shape[1])
    fir = np.exp(-1j * w[:, None] * delays[None, :]) @ taps.T
    command_state = np.eye(N_PARAMS) + _command_jacobian(u_prev_jac)
    Cc = np.empty((w.size, N_PARAMS, N_PARAMS), dtype=complex)
    for k, delay in enumerate(np.exp(-1j * w)):
        denominator = np.eye(N_PARAMS, dtype=complex) - delay * command_state
        numerator = np.diag(feature_per_y * fir[k])
        Cc[k] = np.linalg.solve(denominator, numerator)
    return Cc


def open_loop_response(A, B, C, taps, omega, u_prev_jac=None):
    """Return plant-loop matrices and eigenloci L(e^jw)=G(e^jw)C(e^jw)."""
    w = np.asarray(omega, dtype=float).reshape(-1)
    z = np.exp(1j * w)
    plant = np.empty((w.size, N_PARAMS, N_PARAMS), dtype=complex)
    eye = np.eye(A.shape[0])
    for k, zk in enumerate(z):
        plant[k] = C @ np.linalg.solve(zk * eye - A, B)
    controller = controller_response(taps, w, u_prev_jac=u_prev_jac)
    loop = plant @ controller
    eigenloci = np.linalg.eigvals(loop).T
    characteristic = np.linalg.det(np.eye(N_PARAMS)[None, :, :] + loop)
    return plant, controller, loop, eigenloci, characteristic


def closed_loop_matrix(A, B, C, taps, feature_per_y=FEATURE_PER_Y, u_prev_jac=None,
                       command_integrator_mask=None):
    """Build the exact local state matrix including FIR history and command state.

    ``taps`` follows the actor input-window order (oldest to newest); the state
    update uses the newest coefficient first.
    """
    taps = np.asarray(taps, dtype=float) * feature_per_y
    if taps.ndim != 2 or taps.shape[0] != N_PARAMS:
        raise ValueError(f'Ожидается FIR формы ({N_PARAMS}, window), получено {taps.shape}')
    taps = taps[:, ::-1]
    integrator_mask = (np.ones(N_PARAMS, dtype=float) if command_integrator_mask is None
                       else np.asarray(command_integrator_mask, dtype=float))
    if (integrator_mask.shape != (N_PARAMS,) or not np.isfinite(integrator_mask).all()
            or np.any((integrator_mask < 0.0) | (integrator_mask > 1.0))):
        raise ValueError(f'command_integrator_mask must be a finite vector in [0, 1] of shape ({N_PARAMS},)')
    command_state = np.diag(integrator_mask) + _command_jacobian(u_prev_jac)
    n, width = A.shape[0], taps.shape[1]
    # State: [plant_state, previous_command, y(t-1), ..., y(t-width+1)].
    history = max(width - 1, 0)
    size = n + N_PARAMS + history * N_PARAMS
    M = np.zeros((size, size), dtype=float)
    xs = slice(0, n)
    us = slice(n, n + N_PARAMS)
    M[xs, xs] = A + B @ np.diag(taps[:, 0]) @ C
    M[xs, us] = B @ command_state
    M[us, xs] = np.diag(taps[:, 0]) @ C
    M[us, us] = command_state
    for lag in range(1, width):
        ys = slice(n + N_PARAMS * lag, n + N_PARAMS * (lag + 1))
        M[xs, ys] = B @ np.diag(taps[:, lag])
        M[us, ys] = np.diag(taps[:, lag])
    if history:
        y0 = slice(n + N_PARAMS, n + 2 * N_PARAMS)
        M[y0, xs] = C
        for lag in range(2, history + 1):
            current = slice(n + N_PARAMS * lag, n + N_PARAMS * (lag + 1))
            previous = slice(current.start - N_PARAMS, current.stop - N_PARAMS)
            M[current, previous] = np.eye(N_PARAMS)
    return M


def closed_loop_poles(A, B, C, taps, u_prev_jac=None):
    """Discrete-time poles of the local unsaturated feedback system."""
    return np.linalg.eigvals(closed_loop_matrix(A, B, C, taps, u_prev_jac=u_prev_jac))


def discrete_mikhailov_analysis(state_matrix, points=1600, boundary_tolerance=1e-8):
    """Build the Mikhailov hodograph for a discrete characteristic polynomial.

    The bilinear map ``s=(z-1)/(z+1)`` maps the open unit disk to the open
    left half-plane. The transformed polynomial is evaluated from its mapped
    roots; its real coefficients are returned after a positive frequency scale
    normalization. A pole at ``z=-1`` maps to infinity and lowers its finite
    polynomial degree, but is still reported as a unit-circle boundary pole.
    """
    matrix = np.asarray(state_matrix, dtype=float)
    tolerance = float(boundary_tolerance)
    if (matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.size == 0
            or not np.isfinite(matrix).all() or int(points) < 32
            or not np.isfinite(tolerance) or tolerance <= 0.0):
        raise ValueError('Ожидаются конечная квадратная матрица состояния и points >= 32')
    return discrete_mikhailov_from_poles(np.linalg.eigvals(matrix), points, tolerance)


def discrete_mikhailov_from_poles(poles, points=1600, boundary_tolerance=1e-8):
    """Pole-vector variant for numeric reports where the state matrix is unavailable."""
    poles = np.asarray(poles, dtype=complex).reshape(-1)
    tolerance = float(boundary_tolerance)
    if (poles.size == 0 or int(points) < 32 or not np.isfinite(poles).all()
            or not np.isfinite(tolerance) or tolerance <= 0.0):
        raise ValueError('Ожидаются конечные полюса системы, points >= 32 и tolerance > 0')
    radii = np.abs(poles)
    boundary = np.abs(radii - 1.0) <= tolerance
    minus_one = np.abs(poles + 1.0) <= tolerance
    status = ('unstable' if np.any(radii > 1.0 + tolerance) else
              'marginal' if np.any(boundary) else 'stable')

    finite_poles = poles[~minus_one]
    bilinear_poles = (finite_poles - 1.0) / (finite_poles + 1.0)
    scale = max(1.0, float(np.max(np.abs(bilinear_poles))) if bilinear_poles.size else 1.0)
    normalized_poles = bilinear_poles / scale
    coefficients_complex = np.poly(normalized_poles)
    coefficient_scale = max(1.0, float(np.max(np.abs(coefficients_complex))))
    coefficient_residual = (float(np.max(np.abs(coefficients_complex.imag))) / coefficient_scale
                            if np.iscomplexobj(coefficients_complex) else 0.0)
    coefficients = np.atleast_1d(np.asarray(coefficients_complex.real, dtype=float))
    if not np.isfinite(coefficients).all():
        raise ValueError('Коэффициенты преобразованного полинома содержат NaN/Inf')

    root_scales = np.abs(normalized_poles)
    nonzero_scales = root_scales[root_scales > np.finfo(float).tiny]
    low = max(1e-10, float(np.min(nonzero_scales)) * 1e-3) if nonzero_scales.size else 1e-6
    high = max(1e6, float(np.max(root_scales)) * 1e4) if root_scales.size else 1e6
    omega = np.geomspace(low, high, int(points))
    omega = np.concatenate(([0.0], omega))
    if bilinear_poles.size:
        special = np.abs(bilinear_poles.imag[boundary[~minus_one]]) / scale
        omega = np.concatenate((omega, special))
        for root_scale in nonzero_scales:
            omega = np.concatenate((omega, root_scale * np.array([1e-2, 0.1, 1.0, 10.0, 100.0])))
    omega = np.unique(omega[np.isfinite(omega) & (omega >= 0.0)])

    factors = 1j * omega[:, None] - normalized_poles[None, :]
    with np.errstate(divide='ignore', invalid='ignore'):
        log_magnitude = np.log(np.abs(factors)).sum(axis=1) if normalized_poles.size else np.zeros(omega.size)
    phase = np.unwrap(np.angle(factors), axis=0).sum(axis=1) if normalized_poles.size else np.zeros(omega.size)
    finite_magnitude = np.isfinite(log_magnitude)
    max_log_magnitude = float(np.max(log_magnitude[finite_magnitude])) if finite_magnitude.any() else 0.0
    magnitude = np.zeros(omega.size, dtype=float)
    magnitude[finite_magnitude] = np.exp(np.clip(
        log_magnitude[finite_magnitude] - max_log_magnitude, -745.0, 0.0))
    response = magnitude * np.exp(1j * phase)

    boundary_count = int(np.count_nonzero(boundary))
    unstable_count = int(np.count_nonzero(np.real(bilinear_poles) > tolerance))
    stable_count = int(np.count_nonzero(np.real(bilinear_poles) < -tolerance))
    if boundary_count:
        phase_change = expected_phase = phase_error = None
        phase_consistent = False
    else:
        phase_change = float(phase[-1] - phase[0])
        expected_phase = float((stable_count - unstable_count) * np.pi / 2.0)
        phase_error = float(abs(phase_change - expected_phase))
        phase_consistent = (coefficient_residual <= 1e-8
                            and phase_error <= max(0.02, len(bilinear_poles) * 1e-4))

    return {
        'status': status,
        'spectral_radius': float(np.max(radii)),
        'boundary_roots': boundary_count,
        'minus_one_roots': int(np.count_nonzero(minus_one)),
        'unstable_transformed_roots': unstable_count,
        'stable_transformed_roots': stable_count,
        'bilinear_scale': scale,
        'bilinear_poles': bilinear_poles,
        'normalized_bilinear_poles': normalized_poles,
        'characteristic_coefficients': coefficients,
        'characteristic_degree': int(coefficients.size - 1),
        'coefficient_imaginary_residual': coefficient_residual,
        'omega': omega,
        'response': response,
        'phase_rad': phase,
        'phase_change_rad': phase_change,
        'expected_phase_change_rad': expected_phase,
        'phase_error_rad': phase_error,
        'phase_consistent': phase_consistent,
    }


def _pole_summary(poles):
    poles = np.asarray(poles, dtype=complex).reshape(-1)
    if poles.size == 0:
        return {'status': 'stable', 'radius': 0.0}
    status, radius = classify_poles(poles)
    return {'status': status, 'radius': radius}


def classify_state_modes(state_matrix, output_matrix, observability_tolerance=OBSERVABILITY_TOL):
    """Separate output-observable poles from internal modes using right eigenvectors.

    The output test is invariant to eigenvector normalization and treats a mode as
    observable when its output projection is non-negligible relative to ``C``.
    Internal marginal modes are reported separately; hidden unstable modes remain
    a rejection rather than being silently ignored.
    """
    state_matrix = np.asarray(state_matrix, dtype=float)
    output_matrix = np.asarray(output_matrix, dtype=float)
    if (state_matrix.ndim != 2 or state_matrix.shape[0] != state_matrix.shape[1]
            or output_matrix.ndim != 2 or output_matrix.shape[1] != state_matrix.shape[0]
            or not np.isfinite(state_matrix).all() or not np.isfinite(output_matrix).all()):
        raise ValueError('Ожидаются конечная квадратная матрица состояния и совместимая матрица выхода')
    poles, vectors = np.linalg.eig(state_matrix)
    projections = np.linalg.norm(output_matrix @ vectors, axis=0)
    scales = np.linalg.norm(output_matrix, ord=2) * np.linalg.norm(vectors, axis=0)
    observable = projections > float(observability_tolerance) * np.maximum(scales, np.finfo(float).tiny)
    visible, hidden = poles[observable], poles[~observable]
    full_summary = _pole_summary(poles)
    output_summary = _pole_summary(visible)
    internal_summary = _pole_summary(hidden)
    accepted = output_summary['status'] == 'stable' and internal_summary['status'] != 'unstable'
    return {
        'full_poles': poles,
        'output_poles': visible,
        'internal_poles': hidden,
        'full_status': full_summary['status'],
        'full_radius': full_summary['radius'],
        'output_status': output_summary['status'],
        'output_radius': output_summary['radius'],
        'internal_status': internal_summary['status'],
        'internal_radius': internal_summary['radius'],
        'accepted': accepted,
    }


def analyze(product, taps, t=DEFAULT_LINEARIZATION_T, points=1200, u_prev_jac=None):
    """Convenience API: matrices, response and local closed-loop poles for one product."""
    A, B, C = plant_linearization(product, t)
    omega = np.linspace(1e-4, np.pi, points)
    plant, controller, loop, eigenloci, characteristic = open_loop_response(
        A, B, C, taps, omega, u_prev_jac=u_prev_jac)
    state_matrix = closed_loop_matrix(A, B, C, taps, u_prev_jac=u_prev_jac)
    output_matrix = np.zeros((C.shape[0], state_matrix.shape[0]), dtype=float)
    output_matrix[:, :A.shape[0]] = C
    modes = classify_state_modes(state_matrix, output_matrix)
    poles = modes['full_poles']
    return {'A': A, 'B': B, 'C': C, 'omega': omega, 'plant': plant,
            'controller': controller, 'loop': loop, 'eigenloci': eigenloci,
            'characteristic': characteristic, 'poles': poles, 'modes': modes,
            'state_matrix': state_matrix, 'tick': t,
            'u_prev_jac': _command_jacobian(u_prev_jac)}