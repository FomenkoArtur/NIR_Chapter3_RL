"""
teacher.py - учитель сети (и эталон для проверки): инкрементный ПИ по каждому каналу с нелинейным усилением P.
Один код для numpy (подбор коэффициентов, tune_teacher.py) и torch (имитация в rl_core.py).

Вход w (B, 8, WINDOW) - окно N_i в шкале (N - 0.5) * 2, то есть w = 2 * ez, ez = N_i - g. Шум датчика сглаживается скользящим
средним по M = 3 последним тактам: e_t = mean(ez[t-2..t]). Для канала i
    du = kp_i(|e_t|) * (e_t - e_{t-1}) + ki_i * e_t,   kp_i = kp0_i + (kp1_i - kp0_i) * smoothstep(|e_t|; q1, q2).
В зоне шума (|ez| < q1) усиление малое (kp0): ложных срабатываний нет; на большом отклонении оно растёт до kp1:
быстрый возврат без накопления интеграла. Коэффициенты (8,) подобраны по каналам на физическом объекте (tune_teacher.py).
"""

import numpy as np

Q1, Q2 = 0.05, 0.15                                              # границы нелинейности по |ez|
M_AVG = 5                                                        # сглаживание шума: среднее по последним M тактам


def teacher_du(w, th, lim, xp=np):
    """th: словарь {'kp0', 'kp1', 'ki'} массивов (8,) (numpy или torch на нужном устройстве); lim - предел |du|."""
    mean = (lambda x: x.mean(axis=2)) if xp is np else (lambda x: x.mean(dim=2))
    ez_t = mean(w[:, :, -M_AVG:]) * 0.5                          # сглаженная ошибка на такте t
    ez_1 = mean(w[:, :, -M_AVG - 1:-1]) * 0.5                    # и на такте t - 1
    a = np.abs(ez_t) if xp is np else ez_t.abs()
    s = (a - Q1) / (Q2 - Q1)
    s = np.clip(s, 0.0, 1.0) if xp is np else xp.clamp(s, 0.0, 1.0)
    kp = th['kp0'] + (th['kp1'] - th['kp0']) * s * s * (3.0 - 2.0 * s)
    du = kp * (ez_t - ez_1) + th['ki'] * ez_t
    return np.clip(du, -lim, lim) if xp is np else xp.clamp(du, -lim, lim)
