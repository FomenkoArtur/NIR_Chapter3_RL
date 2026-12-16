"""Проверка «семейство объектов, которое один ПИД стабилизировать не может».

Идея: у каждого объекта семейства ЕСТЬ свой стабилизирующий ПИД (это «перенастроенный ПИД»),
но ОБЩЕГО ПИД для всего семейства НЕТ. Скрипт считает это перебором ПИД по логарифмической сетке.
Это численная проверка, а не доказательство: окончательно подтверждать надо оптимизатором (CMA-ES) по доле стабилизированных.

Запуск:  python family_check.py
Зависимости: numpy, scipy.   Время: ~30 с.
"""
import itertools
import numpy as np
from scipy.signal import cont2discrete

DT, T_END = 0.02, 80.0
N = int(T_END / DT)


def plant(kind, p):
    """Возвращает (A, B, C, задержка в тактах). Все объекты — элементарные звенья."""
    if kind == "unstable":      # K e^{-θs} / (T s - 1): неустойчивое апериодическое + запаздывание
        K, T, th = p
        return np.array([[1 / T]]), np.array([[K / T]]), np.array([[1.0]]), int(round(th / DT))
    if kind == "osc":           # K ωn² e^{-θs} / (s² + 2ζωn s + ωn²): колебательное звено
        K, wn, z, th = p
        return (np.array([[0, 1], [-wn ** 2, -2 * z * wn]]), np.array([[0], [K * wn ** 2]]),
                np.array([[1.0, 0]]), int(round(th / DT)))
    if kind == "stable":        # K e^{-θs} / (T s + 1): апериодическое устойчивое
        K, T, th = p
        return np.array([[-1 / T]]), np.array([[K / T]]), np.array([[1.0]]), int(round(th / DT))
    raise ValueError(kind)


def simulate(kind, p, gains, strict=True):
    """Замкнутый контур с ПИД (с фильтром на D) на скачок задания 1. gains: (G,3) = kp, ki, kd.
    Возвращает булев массив (G,): «стабилизирует»."""
    A, B, C, d = plant(kind, p)
    Ad, Bd, _, _, _ = cont2discrete((A, B, C, np.zeros((1, 1))), DT, "zoh")
    G, n = gains.shape[0], A.shape[0]
    x = np.zeros((G, n)); integ = np.zeros(G); e_prev = np.zeros(G); df = np.zeros(G)
    buf = np.zeros((G, d + 1)); ys = np.zeros((G, N))
    kp, ki, kd = gains.T
    for k in range(N):
        y = (x @ C.T)[:, 0]; ys[:, k] = y
        e = 1.0 - y
        integ += e * DT
        df = 0.9 * df + 0.1 * (e - e_prev) / DT; e_prev = e
        u = np.clip(kp * e + ki * integ + kd * df, -1e3, 1e3)
        buf = np.roll(buf, 1, axis=1); buf[:, 0] = u
        x = x @ Ad.T + buf[:, d][:, None] * Bd.T
        x = np.nan_to_num(x, nan=1e6, posinf=1e6, neginf=-1e6)
    if strict:   # вышел на задание ±5 % к концу
        tail = ys[:, int(0.85 * N):]
        return (np.abs(tail - 1).max(1) < 0.05) & (np.abs(ys).max(1) < 20)
    tail = ys[:, int(0.8 * N):]   # только «не расходится»
    return (np.abs(ys).max(1) < 5) & ((tail.max(1) - tail.min(1)) < 0.3)


def pid_grid(kp, ki, kd, n=16, m=6):
    return np.array(list(itertools.product(
        np.logspace(*np.log10(kp), n), np.logspace(*np.log10(ki), n),
        np.concatenate([[0], np.logspace(*np.log10(kd), m - 1)]))))


def report(name, kind, plants, gains, strict=True):
    ok = np.array([simulate(kind, p, gains, strict) for p in plants])
    print(f"{name}\n   объектов {len(plants)}, ПИД в сетке {len(gains)}: "
          f"каждый объект стабилизируют ПИД min/мед = {ok.sum(1).min()}/{int(np.median(ok.sum(1)))}; "
          f"у каждого есть свой ПИД: {bool(ok.any(1).all())}; ОБЩИХ ПИД на всё семейство: {int(ok.all(0).sum())}\n")


if __name__ == "__main__":
    g = pid_grid((0.05, 30), (0.01, 30), (0.01, 10), n=18)
    # 1) Неустойчивое звено с запаздыванием: ХОРОШЕЕ семейство
    fam = [(K, T, r * T) for K in (0.4, 1, 2.5) for T in (1.0, 4.0) for r in (0.15, 0.4, 0.6)]
    report("A. неустойчивое K/(Ts-1)e^{-θs}, K 0.4..2.5, T 1..4, θ/T 0.15..0.6  [ХОРОШЕЕ]", "unstable", fam, g)
    # 2) Колебательное, сильный разброс частоты
    fam = [(1.0, wn, z, 0.1) for wn in (0.5, 1, 2, 4, 8) for z in (0.05, 0.2)]
    report("B. колебательное, ωn 0.5..8, ζ 0.05..0.2, θ=0.1  [ХОРОШЕЕ]", "osc",
           fam, pid_grid((0.05, 30), (0.01, 60), (0.01, 10)))
    # 3) Смена знака усиления (положительные коэффициенты ПИД)
    ok = [simulate("unstable", (K, 2.0, 0.4), g) for K in (-1.0, 1.0)]
    print("C. смена знака усиления K=-1 / +1: стабилизирующих ПИД с положительными коэффициентами:",
          [int(o.sum()) for o in ok], "общих:", int(np.logical_and(*ok).sum()), "  [ХОРОШЕЕ, но нужна идентификация знака]\n")
    # 4) КОНТРОЛЬ: только устойчивые апериодические звенья с большим разбросом K, T — ПИД остаётся устойчивым (просто медленным)
    fam = [(K, T, th) for K in (0.1, 1, 10) for T in (0.5, 5, 20) for th in (0.1, 1.0)]
    report("D. устойчивые апериодические K 0.1..10, T 0.5..20, θ 0.1..1  [ПЛОХОЕ: общий ПИД есть]", "stable",
           fam, pid_grid((0.01, 30), (0.001, 30), (0.01, 10), n=14), strict=False)
