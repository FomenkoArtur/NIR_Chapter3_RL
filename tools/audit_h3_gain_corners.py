"""Frozen-time corner screen for a nonlinear PID gain scheduler; no training."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import itertools
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np

import plant_equations as O
from config import N_PARAMS, T_TOTAL
from freq_analysis import (OBSERVABILITY_TOL, STABILITY_MARGIN, STABILITY_TOL,
                           classify_state_modes)
from tools.screen_stage4_baselines import _load_base_pid

DEFAULT_JSON = os.path.join(ROOT, 'diagnostics', 'stage4_a4_gain_corner_screen.json')
DEFAULT_MD = os.path.join(ROOT, 'docs', 'STAGE4_A4_GAIN_CORNER_SCREEN.md')
TICKS = (40, 70, 85, 100)
RHO_ALLOWANCE = 0.005
PID_STATE_DIM = O.N_S + 2 * N_PARAMS


def gain_scheduled_pid_matrix(A, B, C, kp, ki, kd):
    """Linearize scheduled positional PID at zero error; kp0 is the local P gain."""
    A, B, C = (np.asarray(value, dtype=float) for value in (A, B, C))
    kp, ki, kd = (np.asarray(value, dtype=float).reshape(N_PARAMS) for value in (kp, ki, kd))
    if (A.shape != (O.N_S, O.N_S) or B.shape != (O.N_S, N_PARAMS)
            or C.shape != (N_PARAMS, O.N_S)
            or not all(np.isfinite(value).all() for value in (A, B, C, kp, ki, kd))):
        raise ValueError('incompatible or non-finite frozen model/gains')
    matrix = np.zeros((PID_STATE_DIM, PID_STATE_DIM), dtype=float)
    integral = slice(O.N_S, O.N_S + N_PARAMS)
    previous_error = slice(O.N_S + N_PARAMS, PID_STATE_DIM)
    matrix[:O.N_S, :O.N_S] = A + B @ np.diag(kp + kd) @ C
    matrix[:O.N_S, integral] = B
    matrix[:O.N_S, previous_error] = B @ np.diag(-kd)
    matrix[integral, :O.N_S] = np.diag(ki) @ C
    matrix[integral, integral] = np.eye(N_PARAMS)
    matrix[previous_error, :O.N_S] = C
    return matrix


def _output_radius(matrix, C):
    modes = classify_state_modes(matrix, np.pad(C, ((0, 0), (0, matrix.shape[0] - C.shape[1]))))
    return modes['output_radius'], modes['internal_radius'], modes['internal_status']


def _radius_status(radius):
    if radius < 1.0 - STABILITY_MARGIN:
        return 'stable'
    if radius <= 1.0 + STABILITY_TOL:
        return 'marginal'
    return 'unstable'


def _corner_matrix_batch(A, B, C, gains, low, high, bit_rows):
    count = len(bit_rows)
    matrices = np.zeros((count, PID_STATE_DIM, PID_STATE_DIM), dtype=float)
    identity = np.eye(N_PARAMS)[None, :, :]
    kp_multiplier = np.where(bit_rows[:, :N_PARAMS], high, low)
    ki_multiplier = np.where(bit_rows[:, N_PARAMS:], high, low)
    kp = kp_multiplier * gains['kp'][None, :]
    ki = ki_multiplier * gains['ki'][None, :]
    kd = np.broadcast_to(gains['kd'], (count, N_PARAMS))
    integral = slice(O.N_S, O.N_S + N_PARAMS)
    previous_error = slice(O.N_S + N_PARAMS, PID_STATE_DIM)
    matrices[:, :O.N_S, :O.N_S] = A + np.matmul(
        B[None, :, :], np.matmul(np.eye(N_PARAMS)[None, :, :] * (kp + kd)[:, None, :], C[None, :, :]))
    matrices[:, :O.N_S, integral] = B[None, :, :]
    matrices[:, :O.N_S, previous_error] = np.matmul(
        B[None, :, :], -identity * kd[:, None, :])
    matrices[:, integral, :O.N_S] = np.matmul(identity * ki[:, :, None], C[None, :, :])
    matrices[:, integral, integral] = np.broadcast_to(identity, (count, N_PARAMS, N_PARAMS))
    matrices[:, previous_error, :O.N_S] = C[None, :, :]
    return matrices


def _batch_mode_radii(matrices, C, batch_size):
    output = np.pad(C, ((0, 0), (0, matrices.shape[1] - C.shape[1])))
    output_norm = float(np.linalg.norm(output, ord=2))
    all_output_radii = []
    all_internal_radii = []
    all_full_radii = []
    for start in range(0, len(matrices), batch_size):
        batch = matrices[start:start + batch_size]
        poles, vectors = np.linalg.eig(batch)
        projections = np.linalg.norm(np.matmul(output[None, :, :], vectors), axis=1)
        vector_norms = np.linalg.norm(vectors, axis=1)
        observable = projections > OBSERVABILITY_TOL * np.maximum(
            output_norm * vector_norms, np.finfo(float).tiny)
        radii = np.abs(poles)
        batch_output_radii = np.max(np.where(observable, radii, 0.0), axis=1)
        batch_internal_radii = np.max(np.where(~observable, radii, 0.0), axis=1)
        all_output_radii.extend(batch_output_radii.tolist())
        all_internal_radii.extend(batch_internal_radii.tolist())
        all_full_radii.extend(radii.max(axis=1).tolist())
    return (np.asarray(all_output_radii), np.asarray(all_internal_radii),
            np.asarray(all_full_radii))


def _frozen_cases(products):
    result = []
    for product in products:
        params = O.product_params(product, 1)
        nominal, states = O.nominal_program(params, T_TOTAL, states=True)
        bands = O.band(nominal)
        for tick in TICKS:
            A, B, C = O.linearize(params, tick, states[0, tick], bands[0, tick])
            result.append((product, tick, A, B, C))
    return result


def screen_range(low=0.5, high=3.0, products=None, batch_size=128,
                 stop_on_first_failure=True, full_corners=True):
    if not (np.isfinite(low) and np.isfinite(high) and 0.0 < low <= high):
        raise ValueError('gain multiplier bounds must be finite, positive, and ordered')
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    gains, gains_path = _load_base_pid()
    gains = {key: np.asarray(gains[key], dtype=float) for key in ('kp', 'ki', 'kd')}
    cases = _frozen_cases(tuple(O.PRODUCTS) if products is None else tuple(products))
    endpoints = [np.full(2 * N_PARAMS, low, dtype=bool), np.full(2 * N_PARAMS, high, dtype=bool)]
    corner_count = 2 ** (2 * N_PARAMS)
    rows = []
    total_checked = 0
    failed = False
    for case_index, (product, tick, A, B, C) in enumerate(cases, start=1):
        baseline_matrix = gain_scheduled_pid_matrix(A, B, C, gains['kp'], gains['ki'], gains['kd'])
        baseline_output_rho, baseline_internal_rho, baseline_internal_status = _output_radius(
            baseline_matrix, C)
        max_rho = -np.inf
        max_full = -np.inf
        max_internal = -np.inf
        worst_bits = None
        checked = 0
        candidate_rows = []
        if full_corners:
            patterns = itertools.product((False, True), repeat=2 * N_PARAMS)
            pattern_iter = (np.asarray(pattern, dtype=bool) for pattern in patterns)
        else:
            pattern_iter = iter(endpoints)
        pending = []
        for bits in pattern_iter:
            pending.append(bits)
            if len(pending) < batch_size:
                continue
            matrix_batch = _corner_matrix_batch(A, B, C, gains, low, high, np.stack(pending))
            corner_rho, corner_internal, corner_full = _batch_mode_radii(matrix_batch, C, batch_size)
            checked += len(pending)
            total_checked += len(pending)
            batch_max_index = int(np.argmax(corner_rho))
            rho_out = float(corner_rho[batch_max_index])
            rho_internal = float(corner_internal.max(initial=0.0))
            rho_full = float(corner_full.max(initial=0.0))
            if rho_out > max_rho:
                max_rho = rho_out
                worst_bits = np.stack(pending)[batch_max_index].astype(int).tolist()
            max_internal, max_full = max(max_internal, rho_internal), max(max_full, rho_full)
            failures = np.flatnonzero((corner_rho > baseline_output_rho + RHO_ALLOWANCE)
                                      | (corner_internal > 1.0 + STABILITY_TOL))
            if failures.size:
                failed = True
                failure_index = int(failures[0])
                failure_bits = np.stack(pending)[failure_index].astype(int).tolist()
                candidate_rows.append({'product': product, 'tick': tick,
                                       'rho_pid_output': baseline_output_rho,
                                       'rho_h3_output': float(corner_rho[failure_index]),
                                       'rho_allowance': RHO_ALLOWANCE,
                                       'rho_delta': float(corner_rho[failure_index] - baseline_output_rho),
                                       'rho_internal': float(corner_internal[failure_index]),
                                       'internal_status': _radius_status(float(corner_internal[failure_index])),
                                       'kp0_multiplier_bits': failure_bits[:N_PARAMS],
                                       'ki_multiplier_bits': failure_bits[N_PARAMS:],
                                       'checked_corners_before_counterexample': checked})
                break
            pending = []
        if not failed and pending:
            matrix_batch = _corner_matrix_batch(A, B, C, gains, low, high, np.stack(pending))
            corner_rho, corner_internal, corner_full = _batch_mode_radii(matrix_batch, C, batch_size)
            checked += len(pending)
            total_checked += len(pending)
            batch_max_index = int(np.argmax(corner_rho))
            rho_out = float(corner_rho[batch_max_index])
            rho_internal = float(corner_internal.max(initial=0.0))
            rho_full = float(corner_full.max(initial=0.0))
            if rho_out > max_rho:
                max_rho = rho_out
                worst_bits = np.stack(pending)[batch_max_index].astype(int).tolist()
            max_internal, max_full = max(max_internal, rho_internal), max(max_full, rho_full)
            failures = np.flatnonzero((corner_rho > baseline_output_rho + RHO_ALLOWANCE)
                                      | (corner_internal > 1.0 + STABILITY_TOL))
            if failures.size:
                failed = True
                failure_index = int(failures[0])
                failure_bits = np.stack(pending)[failure_index].astype(int).tolist()
                candidate_rows.append({'product': product, 'tick': tick,
                                       'rho_pid_output': baseline_output_rho,
                                       'rho_h3_output': float(corner_rho[failure_index]),
                                       'rho_allowance': RHO_ALLOWANCE,
                                       'rho_delta': float(corner_rho[failure_index] - baseline_output_rho),
                                       'rho_internal': float(corner_internal[failure_index]),
                                       'internal_status': _radius_status(float(corner_internal[failure_index])),
                                       'kp0_multiplier_bits': failure_bits[:N_PARAMS],
                                       'ki_multiplier_bits': failure_bits[N_PARAMS:],
                                       'checked_corners_before_counterexample': checked})
        if not candidate_rows:
            candidate_rows.append({
                'product': product, 'tick': tick,
                'rho_pid_output': baseline_output_rho,
                'rho_pid_internal': baseline_internal_rho,
                'pid_internal_status': baseline_internal_status,
                'rho_h3_max_output': max_rho,
                'rho_h3_max_internal': max_internal,
                'rho_h3_max_full': max_full,
                'rho_allowance': RHO_ALLOWANCE,
                'rho_pass': bool(max_rho <= baseline_output_rho + RHO_ALLOWANCE
                                 and _radius_status(max_internal) != 'unstable'),
                'corners_checked': checked,
                'corners_required': corner_count if full_corners else len(endpoints),
                'worst_corner_bits': worst_bits,
                'kp1_note': 'kp1 has zero derivative at the nominal zero-error point; it does not change this frozen small-signal matrix.',
            })
        rows.extend(candidate_rows)
        print(f'case {case_index}/{len(cases)}, tick {tick}: checked={checked}, '
              f'rho_pid={baseline_output_rho:.8g}, '
              f'rho_h3_max={max_rho:.8g}, pass={not failed}', flush=True)
        if failed and stop_on_first_failure:
            break
    expected_cases = len(cases)
    complete = not failed and len(rows) == expected_cases
    return {
        'study': 'H3 gain-scheduler frozen-time corner screen; no training',
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'PASS_ALL_ENUMERATED_CORNERS' if complete else
                  'FAIL_COUNTEREXAMPLE_FOUND' if failed else 'INCOMPLETE',
        'training_started': False, 'control_final_opened': False,
        'base_pid_path': os.path.relpath(gains_path, ROOT),
        'base_pid_gains': {key: value.tolist() for key, value in gains.items()},
        'gain_multiplier_bounds': [float(low), float(high)],
        'parameterization': {
            'kp0': 'per-channel multiplier of the fixed shaft PID kp; local proportional slope at zero error',
            'kp1': 'per-channel multiplier of the fixed shaft PID kp; nonlinear high-error endpoint; no first-order effect at zero error',
            'ki': 'per-channel multiplier of the fixed shaft PID ki',
            'kd': 'fixed at shaft PID gains',
            'unique_local_linearization_corner_count': corner_count,
            'reason_kp1_is_not_enumerated': 'all 2^24 endpoints collapse to 2^16 unique frozen zero-error Jacobians because kp1 has zero derivative at the nominal point',
        },
        'rho_allowance': RHO_ALLOWANCE,
        'corner_mode': 'complete_2^16' if full_corners else 'all-low/all-high-only',
        'batch_size': int(batch_size), 'corners_evaluated_total': int(total_checked),
        'cases': rows,
        'overall_pass': bool(complete and all(row.get('rho_pass', False) for row in rows)),
    }


def _markdown(report):
    rows = []
    for item in report['cases']:
        if 'rho_h3_max_output' in item:
            rows.append(f"| {item['product']} | {item['tick']} | {item['rho_pid_output']:.8g} | "
                        f"{item['rho_h3_max_output']:.8g} | {item['corners_checked']}/{item['corners_required']} | "
                        f"{item['rho_pass']} |")
        else:
            rows.append(f"| {item['product']} | {item['tick']} | {item['rho_pid_output']:.8g} | "
                        f"{item['rho_h3_output']:.8g} | {item['checked_corners_before_counterexample']} | FAIL |")
    return '\n'.join([
        '# H3 PID gain-scheduler: frozen-time range screen', '',
        f"Status: **{report['status']}**. Training: `{report['training_started']}`; holdouts opened: `{report['control_final_opened']}`.",
        f"Checked range: `{report['gain_multiplier_bounds']}`; rule: `rho_H3 <= rho_PID + {report['rho_allowance']}`.",
        '', '| Product | Tick | PID output rho | H3 maximum/counterexample rho | Corners checked | Gate |',
        '|---|---:|---:|---:|---:|:---:|', *rows, '',
        'At zero error, `kp1` does not affect the first-order frozen Jacobian; all endpoint settings for `kp1` therefore collapse to the same local matrix. This screen does not prove nonlinear or switched-time stability. No training or holdout evaluation was performed.', '',
    ])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--low', type=float, default=0.5)
    parser.add_argument('--high', type=float, default=3.0)
    parser.add_argument('--product', action='append', choices=tuple(O.PRODUCTS))
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--quick', action='store_true', help='check only all-low/all-high corners; diagnostic only')
    parser.add_argument('--output', default=DEFAULT_JSON)
    parser.add_argument('--markdown', default=DEFAULT_MD)
    args = parser.parse_args(argv)
    report = screen_range(args.low, args.high, args.product, args.batch_size,
                          stop_on_first_failure=True, full_corners=not args.quick)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, 'w', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    with open(args.markdown, 'w', encoding='utf-8', newline='\n') as stream:
        stream.write(_markdown(report))
    print(f"status={report['status']}; checked={report['corners_evaluated_total']}; "
          f"saved={os.path.relpath(args.output, ROOT)}", flush=True)
    return 0 if report['overall_pass'] else 2


if __name__ == '__main__':
    raise SystemExit(main())