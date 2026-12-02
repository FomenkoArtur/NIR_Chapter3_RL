"""
tune_teacher.py - подбор коэффициентов учителя по каналам на физическом объекте (numpy, ~1-3 минуты, без видеокарты).
Для каждого канала ищется (kp0, kp1, ki) случайным поиском в логарифмическом масштабе; цена - ошибка и перерегулирование
при скачке и при тренде, статическая ошибка и штраф за ложные срабатывания на спокойном эпизоде. Усреднение по трём изделиям
(вал, фланец, корпус). Результат пишется в tuned/teacher_ode.json (его читает config_rl.py).

    python tune_teacher.py
"""

import argparse
import json
import os

import numpy as np

import ode_scenarios as Sc
import plant_equations as O
from config import DELTA, IDLE_THRESHOLD, N_CONS, N_PARAMS, T_OBS, T_START, T_TOTAL, WINDOW
from config_rl import RL
from plant_batch import S_MIN, PlantBatch
from teacher import teacher_du

DU_MAX, DEAD = RL['HEAD']['DU_MAX'], RL['HEAD']['DEADZONE_DU']
PRODUCTS = ['Вал Ø32, сталь 45', 'Фланец Ø80, сталь 40Х', 'Корпус, сталь 20']
AMP = np.array([3.0, 0.15, 0.8, 12.0, 0.06, 0.8, 0.8, 0.20])    # амплитуды настроечных возмущений (физические единицы)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tuned', 'teacher_ode.json')


def _batch(C, kind, ns, seed, chans=None, amps=None):
    P = [O.product_params(p, C) for p in PRODUCTS]
    P = {k: np.concatenate([p[k] for p in P]) for k in P[0]}
    B = C * len(PRODUCTS)
    D = np.zeros((B, T_TOTAL, N_PARAMS))
    if kind != 'none':
        for i in (range(N_PARAMS) if chans is None else chans):
            amp = AMP[i] if amps is None else amps.get(i, AMP[i])
            D[:, :, i] = Sc.profile(np.array([kind]), [amp], [T_START], T_TOTAL, ramp_len=[60])[0][None, :]
    noise = np.random.default_rng(seed).standard_normal((B, T_TOTAL, N_PARAMS))
    return PlantBatch(P, D, noise, np.full(B, ns))


def _run(C, th, kind, ns, seed=11, chans=None, amps=None):
    env = _batch(C, kind, ns, seed, chans, amps)
    g = {k: np.tile(v, (len(PRODUCTS), 1)) for k, v in th.items()}   # (B, 8): те же коэффициенты на каждом изделии
    for t in range(T_TOTAL):
        if t >= WINDOW - 1:
            w = (env.window(WINDOW) - 0.5) * 2.0
            du = teacher_du(w, g, DU_MAX * 0.9)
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


FA_U = IDLE_THRESHOLD                                            # согласовано с порогом ложных срабатываний приёмки


def cost(C, th):
    rep = len(PRODUCTS)
    a, b = _run(C, th, 'step', 1.0), _run(C, th, 'ramp', 1.0)
    pulse = _run(C, th, 'pulse', 1.0, 41)
    pulse6 = _run(C, th, 'pulse', 1.0, 43, chans=(5,), amps={5: 6.0})
    shape = (rep, C, N_PARAMS)
    ya, yb = np.abs(a.Y_TRUE[:, T_START:]), np.abs(b.Y_TRUE[:, T_START:])
    yp = np.abs(pulse.Y_TRUE[:, T_START:])
    yp6 = np.abs(pulse6.Y_TRUE[:, T_START:])
    settle = (_settling(a.Y_TRUE) + _settling(b.Y_TRUE)) / (2.0 * T_OBS)
    sa = np.sign(a.Y_TRUE[:, T_START + 1:T_START + 6].mean(1))
    over = np.maximum((-sa[:, None, :] * a.Y_TRUE[:, T_START + 10:]).max(1), 0.0)
    fa = np.zeros((rep * C, N_PARAMS))
    for seed in (21, 22, 23):                                     # спокойные эпизоды: три реализации шума, шум x1.3
        q = _run(C, th, 'none', 1.3, seed)
        fa += (np.abs(q.U[:, WINDOW:]).max(1) > FA_U) / 3.0       # доля реализаций с ложным срабатыванием (по каналам)
    c2 = _run(C, th, 'step', 1.0, 31, chans=(0, 5))               # S1/S2-подобное возмущение: влияние связей на остальные каналы
    fc = (np.abs(c2.U[:, WINDOW:]).max(1) > FA_U).astype(float)
    response = np.abs(c2.Y_TRUE[:, T_START:]).max(axis=1) > 0.01
    fc[response] = 0.0
    c = (ya.sum(1) / 100.0 + 3.0 * over + 4.0 * ya[:, -20:].mean(1)
         + yb.sum(1) / 100.0 + 4.0 * yb[:, -20:].mean(1)
         + yp.sum(1) / 200.0 + 8.0 * yp[:, -20:].mean(1)
         + yp6.sum(1) / 200.0 + 8.0 * yp6[:, -20:].mean(1)
         + 3.0 * settle + 300.0 * fa + 300.0 * fc)
    return c.reshape(shape).mean(0)


def main(n_cand=256, n_refine=128, rounds=3, seed=0, output=OUT):
    rng = np.random.default_rng(seed)
    lg = lambda lo, hi, n: np.exp(rng.uniform(np.log(lo), np.log(hi), (n, N_PARAMS)))
    th = {'kp0': lg(0.1, 4.0, n_cand), 'kp1': lg(0.5, 10.0, n_cand), 'ki': lg(0.01, 0.6, n_cand)}
    th['kp1'] = np.maximum(th['kp1'], th['kp0'])
    c = cost(n_cand, th)
    best = c.argmin(0)
    ar = np.arange(N_PARAMS)
    cur = {k: v[best, ar] for k, v in th.items()}                      # лучшие по каналам: (8,)
    cur_cost = c[best, ar]
    print('случайный поиск: цена по каналам', np.round(cur_cost, 3), flush=True)
    for r in range(rounds):                                             # уточнение: поиск вокруг лучшего (+-30 % в логарифме)
        sc = 0.3 / (r + 1)
        cand = {k: cur[k][None, :] * np.exp(rng.normal(0.0, sc, (n_refine, N_PARAMS))) for k in cur}
        cand['kp1'] = np.maximum(cand['kp1'], cand['kp0'])
        for k in cur:                                                   # первым кандидатом остаётся текущее лучшее
            cand[k][0] = cur[k]
        c2 = cost(n_refine, cand)
        b2 = c2.argmin(0)
        better = c2[b2, ar] < cur_cost
        for k in cur:
            cur[k] = np.where(better, cand[k][b2, ar], cur[k])
        cur_cost = np.minimum(cur_cost, c2[b2, ar])
        print(f'уточнение {r + 1}: цена по каналам', np.round(cur_cost, 3), flush=True)
    res = {k: [float(x) for x in cur[k]] for k in cur}
    res['cost_best'] = [float(x) for x in cur_cost]
    output = os.path.abspath(output)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    for k in ('kp0', 'kp1', 'ki', 'cost_best'):
        print(f'{k:9s}', np.round(res[k], 3))
    print('записано:', output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n-cand', type=int, default=256)
    parser.add_argument('--n-refine', type=int, default=128)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', default=OUT,
                        help='output JSON; defaults to tuned/teacher_ode.json')
    args = parser.parse_args()
    main(args.n_cand, args.n_refine, args.rounds, args.seed, args.output)
