"""Frozen-time local stability screen for a PID plus bounded residual actor."""
from __future__ import annotations

import numpy as np

import plant_equations as O
from config import N_PARAMS, T_TOTAL, WINDOW
from config_rl import RL
from freq_analysis import FEATURE_PER_Y, classify_state_modes
from tools.linearize_network import linearize as linearize_actor
from rl_core_ode import hybrid_local_gain_scale

RHO_ALLOWANCE = 0.005
SMALL_GAIN_LIMIT = 0.5
FREQUENCY_POINTS = 256
_FROZEN_CASE_CACHE = {}


def hybrid_closed_loop_matrix(A, B, C, taps, kp, ki, kd, residual_scale,
                              active_pid=True):
    """Augment plant, PID integrator/derivative memory, and full CNN window state."""
    A, B, C = (np.asarray(value, dtype=float) for value in (A, B, C))
    taps = np.asarray(taps, dtype=float)
    kp, ki, kd = (np.asarray(value, dtype=float).reshape(N_PARAMS) for value in (kp, ki, kd))
    if (A.ndim != 2 or A.shape[0] != A.shape[1] or B.shape != (A.shape[0], N_PARAMS)
            or C.shape != (N_PARAMS, A.shape[0]) or taps.shape != (N_PARAMS, WINDOW)
            or not all(np.isfinite(value).all() for value in (A, B, C, taps, kp, ki, kd))
            or not np.isfinite(residual_scale) or residual_scale < 0.0):
        raise ValueError('incompatible/non-finite frozen model or residual FIR')
    n, m, history = A.shape[0], N_PARAMS, WINDOW - 1
    index_pid_integral = slice(n, n + m)
    index_error_previous = slice(n + m, n + 2 * m)
    index_history = slice(n + 2 * m, n + 2 * m + history * m)
    state_size = n + 2 * m + history * m
    matrix = np.zeros((state_size, state_size), dtype=float)

    active_scale = 1.0 if active_pid else 0.0
    kp_d = kp * active_scale
    ki_d = ki * active_scale
    kd_d = kd * active_scale
    residual_taps = taps * (float(residual_scale) * FEATURE_PER_Y)
    current_gain = kp_d + kd_d + residual_taps[:, -1]
    matrix[:n, :n] = A + B @ np.diag(current_gain) @ C
    matrix[:n, index_pid_integral] = B
    matrix[:n, index_error_previous] = B @ np.diag(-kd_d)
    for tap in range(history):
        history_state = slice(index_history.start + tap * m, index_history.start + (tap + 1) * m)
        matrix[:n, history_state] = B @ np.diag(residual_taps[:, tap])

    matrix[index_pid_integral, :n] = np.diag(ki_d) @ C
    matrix[index_pid_integral, index_pid_integral] = np.eye(m)
    matrix[index_error_previous, :n] = C
    for tap in range(history - 1):
        current = slice(index_history.start + tap * m, index_history.start + (tap + 1) * m)
        following = slice(index_history.start + (tap + 1) * m, index_history.start + (tap + 2) * m)
        matrix[current, following] = np.eye(m)
    newest = slice(index_history.start + (history - 1) * m, index_history.stop)
    matrix[newest, :n] = C
    return matrix


def _small_gain_product(A, B, C, taps, kp, ki, kd, residual_scale):
    frequencies = np.geomspace(1e-4, np.pi - 1e-4, FREQUENCY_POINTS)
    z = np.exp(1j * frequencies)
    z_inverse = 1.0 / z
    eye = np.eye(A.shape[0])
    plant = np.empty((frequencies.size, N_PARAMS, N_PARAMS), dtype=complex)
    for index, value in enumerate(z):
        plant[index] = C @ np.linalg.solve(value * eye - A, B)

    gains = []
    for value in z_inverse:
        controller = np.diag(kp + kd * (1.0 - value) + ki / (1.0 - value))
        loop = plant[len(gains)] @ controller
        try:
            gains.append(np.linalg.solve(np.eye(N_PARAMS) + loop, plant[len(gains)]))
        except np.linalg.LinAlgError:
            return float('inf'), float('inf'), float('inf')
    sensitivity_norm = max(float(np.linalg.svd(value, compute_uv=False)[0]) for value in gains)

    delays = np.arange(WINDOW)
    taps_delay_order = np.asarray(taps, dtype=float)[:, ::-1]
    fir = np.exp(-1j * frequencies[:, None] * delays[None, :]) @ taps_delay_order.T
    residual_norm = max(float(np.linalg.svd(np.diag(row * residual_scale * FEATURE_PER_Y),
                                             compute_uv=False)[0]) for row in fir)
    return sensitivity_norm, residual_norm, sensitivity_norm * residual_norm


def _mode_radii(matrix, output_matrix):
    modes = classify_state_modes(matrix, output_matrix)
    return {
        'full': modes['full_radius'], 'output': modes['output_radius'],
        'internal': modes['internal_radius'], 'full_status': modes['full_status'],
        'output_status': modes['output_status'], 'internal_status': modes['internal_status'],
    }


def analyze_hybrid_stability(actor, fixed_pid_gains, products=None, ticks=(40, 70, 85, 100),
                             alpha=None, residual_max=None, local_gain_limit=None,
                             apply_local_gain_limit=None):
    """Report active/point branch radii and small-gain reserve for frozen nominal plants."""
    hybrid_cfg = RL['HYBRID']
    alpha = float(hybrid_cfg['ALPHA'] if alpha is None else alpha)
    residual_max = float(hybrid_cfg['RESIDUAL_MAX'] if residual_max is None else residual_max)
    local_gain_limit = float(hybrid_cfg['LOCAL_GAIN_LIMIT'] if local_gain_limit is None
                             else local_gain_limit)
    apply_local_gain_limit = (bool(hybrid_cfg.get('APPLY_LOCAL_GAIN_LIMIT', False))
                              if apply_local_gain_limit is None else bool(apply_local_gain_limit))
    products = tuple(O.PRODUCTS) if products is None else tuple(products)
    policy_actor = getattr(actor, 'actor', actor)
    taps, _, _, _, _, _, _ = linearize_actor(
        policy_actor, WINDOW, output_scale=1.0, deadzone=0.0)
    projected_local_gain = None
    if apply_local_gain_limit:
        import torch

        parameter = next(policy_actor.parameters())
        features = torch.zeros((1, N_PARAMS, WINDOW), dtype=parameter.dtype, device=parameter.device)
        scale, _, _ = hybrid_local_gain_scale(policy_actor, features, local_gain_limit, residual_max)
        projected_local_gain = float(scale[0].cpu())
        taps = taps * projected_local_gain
    kp, ki, kd = (np.asarray(fixed_pid_gains[key], dtype=float) for key in ('kp', 'ki', 'kd'))
    cache_key = (products, tuple(int(tick) for tick in ticks))
    if cache_key not in _FROZEN_CASE_CACHE:
        frozen = []
        for product in products:
            params = O.product_params(product, 1)
            nominal, states = O.nominal_program(params, T_TOTAL, states=True)
            band = O.band(nominal)
            for tick in ticks:
                A, B, C = O.linearize(params, tick, states[0, tick], band[0, tick])
                frozen.append((product, int(tick), A, B, C))
        _FROZEN_CASE_CACHE[cache_key] = tuple(frozen)
    cases = []
    for product, tick, A, B, C in _FROZEN_CASE_CACHE[cache_key]:
        branch_rows = []
        output_matrix = np.zeros((N_PARAMS, A.shape[0] + 2 * N_PARAMS + (WINDOW - 1) * N_PARAMS))
        output_matrix[:, :A.shape[0]] = C
        for active, branch in ((True, 'active'), (False, 'point')):
            base = hybrid_closed_loop_matrix(A, B, C, np.zeros_like(taps), kp, ki, kd,
                                              alpha * residual_max, active_pid=active)
            hybrid = hybrid_closed_loop_matrix(A, B, C, taps, kp, ki, kd,
                                                alpha * residual_max, active_pid=active)
            base_modes = _mode_radii(base, output_matrix)
            hybrid_modes = _mode_radii(hybrid, output_matrix)
            rho_base, rho_hybrid = base_modes['output'], hybrid_modes['output']
            row = {
                'product': product, 'tick': tick, 'branch': branch,
                'rho_pid': rho_base, 'rho_hybrid': rho_hybrid,
                'rho_pid_full': base_modes['full'], 'rho_hybrid_full': hybrid_modes['full'],
                'rho_pid_internal': base_modes['internal'], 'rho_hybrid_internal': hybrid_modes['internal'],
                'rho_pid_output_status': base_modes['output_status'],
                'rho_hybrid_output_status': hybrid_modes['output_status'],
                'rho_pid_internal_status': base_modes['internal_status'],
                'rho_hybrid_internal_status': hybrid_modes['internal_status'],
                'local_gain_projection_scale': projected_local_gain,
                'rho_allowance': RHO_ALLOWANCE,
                'rho_pass': bool(rho_hybrid <= rho_base + RHO_ALLOWANCE
                                 and hybrid_modes['internal_status'] != 'unstable'),
                'internal_modes_safe': hybrid_modes['internal_status'] != 'unstable',
                'rho_0p999_reference_only': bool(rho_hybrid < 0.999),
            }
            cases.append(row)
            branch_rows.append(row)
        sensitivity, residual, product_gain = _small_gain_product(
            A, B, C, taps, kp, ki, kd, alpha * residual_max)
        for row in branch_rows:
            row['small_gain_base_sensitivity_norm'] = sensitivity
            row['small_gain_residual_norm'] = residual
            row['small_gain_product'] = product_gain
            row['small_gain_limit'] = SMALL_GAIN_LIMIT
            row['small_gain_pass'] = bool(product_gain <= SMALL_GAIN_LIMIT)
            row['linearization_note'] = (
                'local Jacobian limiter applied to the actor FIR' if apply_local_gain_limit
                else 'local Jacobian limiter disabled for this candidate')
    return {
        'case_count': len(cases),
        'rho_margin_pass': all(item['rho_pass'] for item in cases),
        'small_gain_pass': all(item['small_gain_pass'] for item in cases),
        'combined_pass': all(item['rho_pass'] and item['small_gain_pass'] for item in cases),
        'maximum_rho_increase': max(item['rho_hybrid'] - item['rho_pid'] for item in cases),
        'maximum_small_gain_product': max(item['small_gain_product'] for item in cases),
        'rho_0p999_is_reference_only': True,
        'cases': cases,
    }