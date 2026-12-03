"""Tune bounded teacher gains with response, false-alarm, S4 and local-stability costs."""

import argparse
import json
import os
from types import SimpleNamespace

import numpy as np

import closed_loop as CL
import ode_scenarios as Sc
import plant_equations as O
from config import DELTA, IDLE_THRESHOLD, N_CONS, N_PARAMS, T_OBS, T_START, T_TOTAL, WINDOW
from config_rl import RL
import freq_analysis as FA
from gui.ahp_weights import weighted_k
from gui.nomenclature import PRODUCT_OF
from plant_batch import S_MIN, PlantBatch
import teacher as T
from teacher import teacher_du
from tools.validate_graphs import (RESP_EPS, TAIL_FA, TAIL_STATIC, THRESH, U_FA,
                                   frequency_report, gate, metrics)

DU_MAX, DEAD = RL['HEAD']['DU_MAX'], RL['HEAD']['DEADZONE_DU']
ERROR_DEADBAND = RL['TEACHER']['E_DEADBAND']
ERROR_DEADBAND_WINDOW = RL['TEACHER']['E_DEADBAND_WINDOW']
KI_KP0_MAX_RATIO = RL['TEACHER']['KI_KP0_MAX_RATIO']
PRODUCT_KEYS = list(PRODUCT_OF)
PRODUCTS = [PRODUCT_OF[key] for key in PRODUCT_KEYS if PRODUCT_OF[key] != O.NEW_PRODUCT]
VALIDATION_PRODUCTS = [PRODUCT_OF[key] for key in PRODUCT_KEYS]
AMP = np.array([3.0, 0.15, 0.8, 12.0, 0.06, 0.8, 0.8, 0.20])    # амплитуды настроечных возмущений (физические единицы)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tuned', 'teacher_ode_candidate.json')
STABILITY_TICKS = tuple(sorted({T_START, *O.T_SWITCH, min(100, T_TOTAL - 2)}))
STABILITY_LIMIT = 1.0 - FA.STABILITY_MARGIN
STABILITY_WEIGHT = 10000.0
S4_TAIL = 60
S4_WEIGHT = 300.0
TEACHER_EVAL_SEEDS = (11, 22, 33)
_RESPONSE_CACHE = {}


def constrain_gains(th):
    """Apply the configured integral-to-proportional gain bound to candidate arrays."""
    return T.constrain_gains(th, KI_KP0_MAX_RATIO)


def stability_penalty(radii):
    """Zero inside the required active-branch margin; penalize every radius above it."""
    return STABILITY_WEIGHT * np.maximum(np.asarray(radii, dtype=float) - STABILITY_LIMIT, 0.0)


def best_joint_candidate(scores):
    """Choose one complete gain vector by aggregate cost, never merge channel-wise winners."""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim == 1:
        joint = scores
    elif scores.ndim == 2 and scores.shape[1] == N_PARAMS:
        joint = scores.mean(axis=1)
    else:
        raise ValueError(f'Ожидается цена формы (кандидаты,) или (кандидаты, {N_PARAMS})')
    if not joint.size or not np.isfinite(joint).all():
        raise ValueError('Цена кандидатов должна содержать конечные значения')
    return int(np.argmin(joint))


def _channel_state_matrices(A, B, C, taps):
    """Build independent-channel screening matrices for all candidate FIRs."""
    candidates, channels, width = taps.shape
    n = A.shape[0]
    size = n + width
    matrices = np.zeros((candidates, channels, size, size), dtype=float)
    for channel in range(channels):
        b, c = B[:, channel], C[channel]
        h = taps[:, channel, :] * FA.FEATURE_PER_Y
        matrices[:, channel, :n, :n] = A + np.einsum('i,c,j->cij', b, h[:, 0], c)
        matrices[:, channel, :n, n] = b
        matrices[:, channel, n, :n] = h[:, 0, None] * c
        matrices[:, channel, n, n] = 1.0
        for lag in range(1, width):
            history = n + lag
            matrices[:, channel, :n, history] = b[None, :] * h[:, lag, None]
            matrices[:, channel, n, history] = h[:, lag]
        matrices[:, channel, n + 1, :n] = c
        for history in range(2, width):
            matrices[:, channel, n + history, n + history - 1] = 1.0
    return matrices


def teacher_stability_radii(th, products=PRODUCTS, ticks=STABILITY_TICKS):
    """Screen each scalar channel loop with the physical plant's output-visible poles.

    This inexpensive diagonal screening is included in candidate cost. The assembled
    teacher is subsequently checked with the full MIMO frequency model before saving.
    """
    gains = constrain_gains(th)
    kp0, ki = gains['kp0'], gains['ki']
    if kp0.ndim == 1:
        kp0, ki = kp0[None, :], ki[None, :]
    candidates = kp0.shape[0]
    taps = np.zeros((candidates, N_PARAMS, WINDOW), dtype=float)
    m = T.M_AVG
    derivative_scale = np.asarray(RL['TEACHER']['DERIVATIVE_SCALE'], dtype=float)[None, :, None]
    taps[:, :, -m:] += kp0[:, :, None] * derivative_scale / (2.0 * m)
    taps[:, :, -m - 1:-1] -= kp0[:, :, None] * derivative_scale / (2.0 * m)
    taps[:, :, -m:] += ki[:, :, None] / (2.0 * m)
    taps *= np.asarray(RL['TEACHER']['POLARITY'], dtype=float)[None, :, None]
    radii = np.zeros((candidates, N_PARAMS), dtype=float)
    for product in products:
        for tick in ticks:
            A, B, C = FA.plant_linearization(product, int(tick))
            matrices = _channel_state_matrices(A, B, C, taps)
            poles, vectors = np.linalg.eig(matrices.reshape(-1, matrices.shape[-1], matrices.shape[-1]))
            poles = poles.reshape(candidates, N_PARAMS, -1)
            vectors = vectors.reshape(candidates, N_PARAMS, matrices.shape[-1], matrices.shape[-1])
            projections = np.abs(np.einsum('in,cinj->cij', C, vectors[:, :, :A.shape[0], :]))
            scales = (np.linalg.norm(C, axis=1)[None, :, None]
                      * np.linalg.norm(vectors, axis=2))
            visible = projections > FA.OBSERVABILITY_TOL * np.maximum(scales, np.finfo(float).tiny)
            channel_radii = np.max(np.where(visible, np.abs(poles), 0.0), axis=2)
            radii = np.maximum(radii, channel_radii)
    return radii


def _batch(C, kind, ns, seed, chans=None, amps=None, products=None):
    products = PRODUCTS if products is None else products
    P = [O.product_params(p, C) for p in products]
    P = {k: np.concatenate([p[k] for p in P]) for k in P[0]}
    B = C * len(products)
    D = np.zeros((B, T_TOTAL, N_PARAMS))
    if kind != 'none':
        for i in (range(N_PARAMS) if chans is None else chans):
            amp = AMP[i] if amps is None else amps.get(i, AMP[i])
            D[:, :, i] = Sc.profile(np.array([kind]), [amp], [T_START], T_TOTAL, ramp_len=[60])[0][None, :]
    noise = np.random.default_rng(seed).standard_normal((B, T_TOTAL, N_PARAMS))
    return PlantBatch(P, D, noise, np.full(B, ns))


def _run(C, th, kind, ns, seed=11, chans=None, amps=None, products=None):
    products = PRODUCTS if products is None else products
    env = _batch(C, kind, ns, seed, chans, amps, products)
    constrained = constrain_gains(th)
    g = {k: np.tile(v, (len(products), 1)) for k, v in constrained.items()}
    for t in range(T_TOTAL):
        if t >= WINDOW - 1:
            w = (env.window(WINDOW) - 0.5) * 2.0
            du = teacher_du(w, g, DU_MAX * 0.9, error_deadband=ERROR_DEADBAND,
                            error_window=ERROR_DEADBAND_WINDOW, u_prev=env.u,
                            unwind_gain=RL['TEACHER']['UNWIND_GAIN'],
                            unwind_error_min=RL['TEACHER']['UNWIND_ERROR_MIN'],
                            polarity=RL['TEACHER']['POLARITY'],
                            error_direction=RL['TEACHER']['ERROR_DIRECTION'],
                            error_release_scale=RL['TEACHER']['ERROR_RELEASE_SCALE'],
                            persistence_window=RL['TEACHER']['PERSISTENCE_WINDOW'],
                            derivative_scale=RL['TEACHER']['DERIVATIVE_SCALE'],
                            release_persistence_window=RL['TEACHER']['RELEASE_PERSISTENCE_WINDOW'],
                            release_deadband=RL['TEACHER']['RELEASE_DEADBAND'],
                            fast_persistence_window=RL['TEACHER']['FAST_PERSISTENCE_WINDOW'],
                            fast_error_threshold=RL['TEACHER']['FAST_ERROR_THRESHOLD'],
                            fast_trend_window=RL['TEACHER']['FAST_TREND_WINDOW'],
                            fast_trend_threshold=RL['TEACHER']['FAST_TREND_THRESHOLD'],
                            fast_gate_channels=RL['TEACHER']['FAST_GATE_CHANNELS'])
            du = np.sign(du) * np.maximum(np.abs(du) - DEAD, 0.0)
            u = np.clip(env.u + du, -1.0, 1.0)
        else:
            u = np.zeros((env.B, N_PARAMS))
        env.step(u)
    return env


def _settling(y):
    """Первый N_CONS-тактный участок в допуске для каждого эпизода и канала."""
    error = 0.5 * np.tanh(y[:, T_START:T_START + T_OBS] / (2.0 * S_MIN))
    ok = np.abs(error) <= DELTA
    windows = np.lib.stride_tricks.sliding_window_view(ok, N_CONS, axis=1).all(axis=-1)
    return np.where(windows.any(axis=1), windows.argmax(axis=1), T_OBS)


def _scenario_response_masks(scenario):
    """Use the acceptance definition of a physically responding output channel."""
    if scenario not in _RESPONSE_CACHE:
        disturbance = Sc.scenario(scenario)
        active_ticks = np.flatnonzero(np.max(np.abs(disturbance[0]), axis=1) > 0.0)
        t0 = int(active_ticks[0]) if active_ticks.size else T_START
        masks = []
        for product in PRODUCTS:
            env = CL.simulate_batch(product, disturbance, np.zeros_like(disturbance))
            deviation = np.max(np.abs(env.Y_TRUE[0, t0:]), axis=0)
            masks.append(deviation > RESP_EPS)
        _RESPONSE_CACHE[scenario] = np.asarray(masks, dtype=bool)
    return _RESPONSE_CACHE[scenario]


def _scenario_gate_cost(env, scenario):
    """Vectorized normalized penalties for the official scenario gates."""
    rep, candidates = len(PRODUCTS), env.B // len(PRODUCTS)
    response = np.repeat(_scenario_response_masks(scenario)[:, None, :], candidates, axis=1)
    response = response.reshape(env.B, N_PARAMS)
    error = 0.5 * np.tanh(env.Y_TRUE / (2.0 * S_MIN))
    tail = error[:, -TAIL_STATIC:]
    static_k = np.abs(weighted_k(error)[:, -TAIL_STATIC:].mean(axis=1))
    channel_bias = np.abs(tail.mean(axis=1))
    static_ch = np.where(response, channel_bias, 0.0).max(axis=1)
    static = np.maximum(static_k, static_ch)

    active_error = np.abs(error[:, T_START:T_START + T_OBS])
    in_band = np.ones((env.B, T_OBS), dtype=bool)
    for channel in range(N_PARAMS):
        in_band &= ~response[:, channel, None] | (active_error[:, :, channel] <= DELTA)
    windows = np.lib.stride_tricks.sliding_window_view(in_band, N_CONS, axis=1).all(axis=-1)
    settling = np.where(windows.any(axis=1), windows.argmax(axis=1), T_OBS).astype(float)

    k_error = weighted_k(error)[:, T_START:T_START + T_OBS]
    sign = np.sign(k_error[:, :5].mean(axis=1))
    peak = np.abs(k_error[:, :min(T_OBS, 20)]).max(axis=1)
    peak = np.where(peak > 0.0, peak, 1.0)
    overshoot = np.where(sign != 0.0,
                         np.maximum((-sign[:, None] * k_error).max(axis=1), 0.0) / peak,
                         0.0)

    quiet = ~response
    quiet_actions = np.abs(env.U[:, T_TOTAL - TAIL_FA:, :])
    quiet_actions = np.where(quiet[:, None, :], quiet_actions, 0.0)
    false_alarm = np.any(quiet_actions > U_FA, axis=2).mean(axis=1)

    values = {'static': static, 'Ts': settling, 'OS': overshoot, 'FA': false_alarm}
    penalties = np.zeros(env.B)
    for metric, limit in THRESH[scenario].items():
        if metric in values:
            penalties += 1000.0 * np.maximum(values[metric] / float(limit) - 1.0, 0.0)
    return penalties.reshape(rep, candidates).mean(axis=0)


FA_U = IDLE_THRESHOLD


def cost(C, th):
    th = constrain_gains(th)
    rep = len(PRODUCTS)
    a, b = _run(C, th, 'step', 1.0), _run(C, th, 'ramp', 1.0)
    s1 = _run(C, th, 'step', 1.0, 41, chans=(0,), amps={0: 3.0})
    s2 = _run(C, th, 'pulse', 1.0, 43, chans=(5,), amps={5: 6.0})
    s3 = _run(C, th, 'step', 1.0, 45, chans=(7,), amps={7: 0.25})
    shape = (rep, C, N_PARAMS)
    ya, yb = np.abs(a.Y_TRUE[:, T_START:]), np.abs(b.Y_TRUE[:, T_START:])
    settle = (_settling(a.Y_TRUE) + _settling(b.Y_TRUE)) / (2.0 * T_OBS)
    sa = np.sign(a.Y_TRUE[:, T_START + 1:T_START + 6].mean(1))
    over = np.maximum((-sa[:, None, :] * a.Y_TRUE[:, T_START + 10:]).max(1), 0.0)
    fa = np.zeros((rep * C, N_PARAMS))
    s4_fail = np.zeros(rep * C)
    for seed in (21, 22, 23):                                     # спокойные эпизоды: три реализации шума, шум x1.3
        q = _run(C, th, 'none', 1.3, seed)
        quiet_u = np.abs(q.U[:, T_TOTAL - S4_TAIL:])
        fa += (quiet_u.max(1) > FA_U) / 3.0
        s4_fail += (quiet_u.max(axis=(1, 2)) > FA_U) / 3.0
    c2 = _run(C, th, 'step', 1.0, 31, chans=(0, 5))               # S1/S2-подобное возмущение: влияние связей на остальные каналы
    fc = (np.abs(c2.U[:, WINDOW:]).max(1) > FA_U).astype(float)
    response = np.abs(c2.Y_TRUE[:, T_START:]).max(axis=1) > 0.01
    fc[response] = 0.0
    c = (ya.sum(1) / 100.0 + 3.0 * over + 4.0 * ya[:, -20:].mean(1)
         + yb.sum(1) / 100.0 + 4.0 * yb[:, -20:].mean(1)
         + 3.0 * settle + 300.0 * fa + 300.0 * fc)
    score = c.reshape(shape).mean(0)
    for scenario, env in (('S1', s1), ('S2', s2), ('S3', s3)):
        score += _scenario_gate_cost(env, scenario)[:, None]
    score += S4_WEIGHT * s4_fail.reshape(rep, C).mean(0)[:, None]
    return score


def full_mimo_stability(th):
    """Check normal, unwind and exact deadzone branches of the assembled MIMO loop."""
    gains = {key: np.asarray(value, dtype=float) for key, value in constrain_gains(th).items()}
    fir = T.teacher_fir(gains, WINDOW, integral_active=True,
                        polarity=RL['TEACHER']['POLARITY'],
                        error_direction=RL['TEACHER']['ERROR_DIRECTION'],
                        error_release_scale=RL['TEACHER']['ERROR_RELEASE_SCALE'],
                        derivative_scale=RL['TEACHER']['DERIVATIVE_SCALE'],
                        active_error_direction=-1)
    active = frequency_report(list(PRODUCT_OF), fir, n_w=120, ticks=STABILITY_TICKS)
    opposite_fir = T.teacher_fir(gains, WINDOW, integral_active=True,
                                 polarity=RL['TEACHER']['POLARITY'],
                                 error_direction=RL['TEACHER']['ERROR_DIRECTION'],
                                 error_release_scale=RL['TEACHER']['ERROR_RELEASE_SCALE'],
                                 derivative_scale=RL['TEACHER']['DERIVATIVE_SCALE'],
                                 active_error_direction=1)
    opposite = frequency_report(list(PRODUCT_OF), opposite_fir,
                                n_w=120, ticks=STABILITY_TICKS)
    unwind_gains = np.asarray(RL['TEACHER']['UNWIND_GAIN'], dtype=float)
    if unwind_gains.ndim == 0:
        unwind_gains = np.full(N_PARAMS, float(unwind_gains))
    recovery_fir = T.teacher_fir(
        gains, WINDOW, integral_active=True,
        polarity=RL['TEACHER']['POLARITY'],
        error_direction=RL['TEACHER']['ERROR_DIRECTION'],
        error_release_scale=RL['TEACHER']['ERROR_RELEASE_SCALE'],
        derivative_scale=RL['TEACHER']['DERIVATIVE_SCALE'],
        recovery_channels=unwind_gains > 0.0,
        active_error_direction=-1,
    )
    unwind_jac = -np.diag(unwind_gains)
    unwind = frequency_report(list(PRODUCT_OF), recovery_fir, n_w=120,
                              u_prev_jac=unwind_jac, ticks=STABILITY_TICKS)
    hold = frequency_report(list(PRODUCT_OF), np.zeros_like(fir), n_w=120, ticks=STABILITY_TICKS)
    return active, unwind, opposite, hold


def evaluate_candidate(th, seeds=(11, 22, 33)):
    """Run official S1-S4 gates for every product and supplied deterministic seed."""

    scenario_specs = {
        'S1': ('step', (0,), {0: 3.0}),
        'S2': ('pulse', (5,), {5: 6.0}),
        'S3': ('step', (7,), {7: 0.25}),
        'S4': ('none', None, None),
    }
    products = VALIDATION_PRODUCTS
    keys = PRODUCT_KEYS
    report, all_passed = {}, True
    for scenario, (kind, channels, amplitudes) in scenario_specs.items():
        entries = []
        disturbance = Sc.scenario(scenario)
        for seed in seeds:
            env = _run(1, th, kind, 1.0, seed, channels, amplitudes, products)
            for index, key in enumerate(keys):
                result = SimpleNamespace(N=env.N[index], u=env.U[index], Y_TRUE=env.Y_TRUE[index])
                values = metrics(result, disturbance, key)
                checks = gate(scenario, values)
                passed = all(check[3] for check in checks)
                all_passed &= passed
                entries.append({'product': key, 'seed': int(seed), 'metrics': values,
                                'passed': bool(passed)})
        report[scenario] = {'passed': all(entry['passed'] for entry in entries),
                            'runs': entries}
    return report, bool(all_passed)


def main(n_cand=256, n_refine=128, rounds=3, seed=0, output=OUT):
    if n_cand < 1 or n_refine < 1 or rounds < 0:
        raise ValueError('n_cand/n_refine должны быть положительными, rounds — неотрицательным')
    rng = np.random.default_rng(seed)
    lg = lambda lo, hi, n: np.exp(rng.uniform(np.log(lo), np.log(hi), (n, N_PARAMS)))
    th = constrain_gains({'kp0': lg(0.1, 4.0, n_cand),
                          'kp1': lg(0.5, 10.0, n_cand),
                          'ki': lg(0.01, 0.6, n_cand)})
    for key in ('kp0', 'kp1', 'ki'):
        th[key][0] = np.asarray(RL['TEACHER'][key], dtype=float)
    th = constrain_gains(th)
    c = cost(n_cand, th)
    best = best_joint_candidate(c)
    cur = {key: value[best].copy() for key, value in th.items()}
    cur_cost = c[best].copy()
    print(f'случайный поиск: суммарная цена {cur_cost.mean():.3f}; '
          f'поканально {np.round(cur_cost, 3)}', flush=True)
    for round_index in range(rounds):
        scale = 0.45 / (round_index + 1)
        for channel in rng.permutation(N_PARAMS):
            cand = {key: np.broadcast_to(value, (n_refine, N_PARAMS)).copy()
                    for key, value in cur.items()}
            for key in cur:
                cand[key][:, channel] *= np.exp(rng.normal(0.0, scale, n_refine))
            cand = constrain_gains(cand)
            for key in cur:
                cand[key][0] = cur[key]
            c2 = cost(n_refine, cand)
            best_local = best_joint_candidate(c2)
            if c2[best_local].mean() < cur_cost.mean():
                cur = {key: value[best_local].copy() for key, value in cand.items()}
                cur_cost = c2[best_local].copy()
        print(f'уточнение {round_index + 1}: суммарная цена {cur_cost.mean():.3f}; '
              f'поканально {np.round(cur_cost, 3)}', flush=True)
    res = {k: [float(x) for x in cur[k]] for k in cur}
    res['POLARITY'] = list(RL['TEACHER']['POLARITY'])
    res['ERROR_DIRECTION'] = list(RL['TEACHER']['ERROR_DIRECTION'])
    res['ERROR_RELEASE_SCALE'] = list(RL['TEACHER']['ERROR_RELEASE_SCALE'])
    res['DERIVATIVE_SCALE'] = list(RL['TEACHER']['DERIVATIVE_SCALE'])
    res['PERSISTENCE_WINDOW'] = RL['TEACHER']['PERSISTENCE_WINDOW']
    res['RELEASE_PERSISTENCE_WINDOW'] = RL['TEACHER']['RELEASE_PERSISTENCE_WINDOW']
    res['RELEASE_DEADBAND'] = RL['TEACHER']['RELEASE_DEADBAND']
    res['FAST_PERSISTENCE_WINDOW'] = RL['TEACHER']['FAST_PERSISTENCE_WINDOW']
    res['FAST_ERROR_THRESHOLD'] = RL['TEACHER']['FAST_ERROR_THRESHOLD']
    res['FAST_TREND_WINDOW'] = RL['TEACHER']['FAST_TREND_WINDOW']
    res['FAST_TREND_THRESHOLD'] = RL['TEACHER']['FAST_TREND_THRESHOLD']
    res['FAST_GATE_CHANNELS'] = list(RL['TEACHER']['FAST_GATE_CHANNELS'])
    res['UNWIND_GAIN'] = RL['TEACHER']['UNWIND_GAIN']
    res['UNWIND_ERROR_MIN'] = RL['TEACHER']['UNWIND_ERROR_MIN']
    res['cost_best'] = float(cur_cost.mean())
    res['cost_by_channel'] = [float(x) for x in cur_cost]
    res['teacher_config'] = {'error_deadband': ERROR_DEADBAND, 'integral_window': T.M_AVG,
                             'error_deadband_window': ERROR_DEADBAND_WINDOW,
                             'ki_kp0_max_ratio': KI_KP0_MAX_RATIO,
                             'polarity': list(RL['TEACHER']['POLARITY']),
                             'error_direction': list(RL['TEACHER']['ERROR_DIRECTION']),
                             'error_release_scale': list(RL['TEACHER']['ERROR_RELEASE_SCALE']),
                             'derivative_scale': list(RL['TEACHER']['DERIVATIVE_SCALE']),
                             'persistence_window': RL['TEACHER']['PERSISTENCE_WINDOW'],
                             'release_persistence_window': RL['TEACHER']['RELEASE_PERSISTENCE_WINDOW'],
                             'release_deadband': RL['TEACHER']['RELEASE_DEADBAND'],
                             'fast_persistence_window': RL['TEACHER']['FAST_PERSISTENCE_WINDOW'],
                             'fast_error_threshold': RL['TEACHER']['FAST_ERROR_THRESHOLD'],
                             'fast_trend_window': RL['TEACHER']['FAST_TREND_WINDOW'],
                             'fast_trend_threshold': RL['TEACHER']['FAST_TREND_THRESHOLD'],
                             'fast_gate_channels': list(RL['TEACHER']['FAST_GATE_CHANNELS']),
                             'du_deadzone': DEAD,
                             'unwind_gain': RL['TEACHER']['UNWIND_GAIN'],
                             'unwind_error_min': RL['TEACHER']['UNWIND_ERROR_MIN']}
    radii = teacher_stability_radii(cur)
    ((rows, stable), (unwind_rows, unwind_stable),
     (opposite_rows, opposite_stable), (hold_rows, hold_stable)) = full_mimo_stability(cur)
    scenario_report, scenarios_passed = evaluate_candidate(cur, TEACHER_EVAL_SEEDS)
    res['stability_screen'] = {'method': 'per-channel SISO approximation; diagnostic only, not the acceptance gate',
                              'ticks': list(STABILITY_TICKS), 'max_rho_out': float(radii.max()),
                              'gate_limit': STABILITY_LIMIT, 'passed': bool(radii.max() < STABILITY_LIMIT)}
    res['active_mimo_stability'] = {'passed': bool(stable),
                                    'max_rho_out': float(max(row['radius'] for row in rows)),
                                    'ticks': list(STABILITY_TICKS),
                                    'scope': 'normal active branch'}
    res['unwind_mimo_stability'] = {'passed': bool(unwind_stable),
                                    'max_rho_out': float(max(row['radius'] for row in unwind_rows)),
                                    'ticks': list(STABILITY_TICKS),
                                    'u_prev_jacobian': (-np.asarray(RL['TEACHER']['UNWIND_GAIN'], dtype=float)).tolist(),
                                    'scope': 'active sign-aware unwind branch'}
    res['opposite_error_mimo_stability'] = {
        'passed': bool(opposite_stable),
        'max_rho_out': float(max(row['radius'] for row in opposite_rows)),
        'ticks': list(STABILITY_TICKS),
        'scope': 'x8 opposite-sign low-gain branch'}
    res['hold_branch'] = {'asymptotically_stable': bool(hold_stable),
                          'max_rho_out': float(max(row['radius'] for row in hold_rows)),
                          'status': max(hold_rows, key=lambda row: row['radius'])['stability'],
                          'scope': 'exact deadzone branch; reported separately, outside the active-branch gate'}
    res['scenario_acceptance'] = {'passed': scenarios_passed,
                                  'seeds': list(TEACHER_EVAL_SEEDS), 'products': PRODUCT_KEYS,
                                  'results': scenario_report}
    frequency_passed = bool(stable and unwind_stable and opposite_stable)
    res['frequency_acceptance'] = {'passed': frequency_passed,
                                   'active_branch_passed': bool(stable),
                                   'unwind_branch_passed': bool(unwind_stable),
                                   'opposite_error_branch_passed': bool(opposite_stable),
                                   'hold_branch_reported_separately': True}
    res['overall_acceptance'] = {'passed': bool(scenarios_passed and frequency_passed),
                                 'requires': 'all S1-S4 runs and normal, unwind, opposite-sign MIMO branches; exact hold branch is diagnostic'}
    res['candidate_status'] = 'diagnostic_only_not_promoted'
    output = os.path.abspath(output)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    for k in ('kp0', 'kp1', 'ki', 'cost_best'):
        print(f'{k:9s}', np.round(res[k], 3))
    print(f"screen max rho_out={radii.max():.6f} (limit {STABILITY_LIMIT:.6f}); "
          f"full MIMO normal={'PASS' if stable else 'FAIL'} "
          f"rho_out={res['active_mimo_stability']['max_rho_out']:.6f}, "
          f"unwind={'PASS' if unwind_stable else 'FAIL'} "
          f"rho_out={res['unwind_mimo_stability']['max_rho_out']:.6f}, "
          f"opposite-error={'PASS' if opposite_stable else 'FAIL'} "
          f"rho_out={res['opposite_error_mimo_stability']['max_rho_out']:.6f}")
    print(f"hold branch={res['hold_branch']['status']} "
          f"(rho_out={res['hold_branch']['max_rho_out']:.6f}); "
          f"S1-S4 gates={'PASS' if scenarios_passed else 'FAIL'}; "
          f"overall={'PASS' if res['overall_acceptance']['passed'] else 'FAIL'}")
    print('записано:', output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n-cand', type=int, default=256)
    parser.add_argument('--n-refine', type=int, default=128)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', default=OUT,
                        help='output JSON; defaults to tuned/teacher_ode_candidate.json')
    args = parser.parse_args()
    main(args.n_cand, args.n_refine, args.rounds, args.seed, args.output)
