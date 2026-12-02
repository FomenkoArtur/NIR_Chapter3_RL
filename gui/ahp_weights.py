"""Расчёт динамических весов суперкритерия K и отчётности МАИ (Саати).

Модуль не участвует в обучении регулятора. Веса частных критериев меняются по
этапам обработки и используются при расчёте K в отображении, метриках GUI и
приёмочной диагностике.

Реализация по Саати:
    1. Нормализация столбцов парной матрицы сравнений, среднее по строкам -> вектор приоритетов w.
    2. lambda_max = mean((A w)_i / w_i), CI = (lambda_max - n) / (n - 1).
    3. CR = CI / RI[n], где RI[n] - таблица случайных индексов Саати.
    4. Согласованно, если CR < 0.10.
"""
from __future__ import annotations

import numpy as np

from config import T_START, T_TOTAL

# Таблица средних случайных индексов RI (Шкала Саати), n = 1..15.
_RI = {
    1: 0.00, 2: 0.00, 3: 0.52, 4: 0.89, 5: 1.11,
    6: 1.25, 7: 1.35, 8: 1.40, 9: 1.45, 10: 1.49,
    11: 1.52, 12: 1.54, 13: 1.56, 14: 1.58, 15: 1.59,
}

# Максимально допустимое значение отношения согласованности Saaty.
CR_LIMIT = 0.10


def ahp_weights(matrix, t=None):
    """Приоритетные веса критериев методом парных сравнений Саати.

    Parameters
    ----------
    matrix : array-like, shape (n, n)
        Парная матрица сравнений критериев (шкала 1..9; a_ij = важность i
        относительно j, a_ji = 1/a_ij).
    t : float, optional
        Время (такт профиля обработки). Принимается для совместимости с
        временными профилями (см. weights_at), в самой функции не используется.

    Returns
    -------
    w : np.ndarray, shape (n,)
        Вектор весов приоритетов (сумма равна 1).
    ci : float
        Индекс согласованности Saaty, CI = (lambda_max - n) / (n - 1).
    cr : float
        Отношение согласованности, CR = CI / RI[n].
    lam_max : float
        Оценка наибольшего собственного числа парной матрицы.
    """
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("парная матрица должна быть квадратной")
    n = matrix.shape[0]
    if n == 0 or not np.isfinite(matrix).all() or np.any(matrix <= 0.0):
        raise ValueError("парная матрица должна содержать конечные положительные значения")
    if not np.allclose(np.diag(matrix), 1.0, rtol=0.0, atol=1e-8):
        raise ValueError("диагональ парной матрицы должна состоять из единиц")
    if not np.allclose(matrix * matrix.T, 1.0, rtol=1e-7, atol=1e-8):
        raise ValueError("парная матрица должна быть взаимно-обратной")

    col_sum = matrix.sum(axis=0)
    norm = matrix / col_sum[None, :]
    w = norm.mean(axis=1)
    w = w / w.sum()

    Aw = matrix @ w
    lam_max = float((Aw / w).mean()) if np.all(w > 0) else float(n)
    ci = (lam_max - n) / (n - 1) if n > 1 else 0.0
    ri = float(_RI.get(n, _RI[max(_RI)]))
    cr = ci / ri if ri > 0 else 0.0
    return w, ci, cr, lam_max


def is_consistent(matrix):
    """True, если матрица парных сравнений согласована (CR < 0.10)."""
    _, _, cr, _ = ahp_weights(matrix)
    return bool(cr < CR_LIMIT)


def _stage_matrix(stage):
    """Парная матрица сравнений критериев для одного этапа профиля обработки.

    На каждом этапе приоритеты разные: на подготовке важнее геометрические
    показатели (x1 диаметр, x4 размер), на основной обработке — температурный
    режим (x7) и охлаждение (x8), на завершении — вибрация (x3, x6).
    """
    n = 8
    m = np.ones((n, n))
    if stage == "prep":
        important = {0, 3}  # диаметр и размер
        for i in important:
            for j in range(n):
                if j not in important:
                    m[i, j] = 3.0
                    m[j, i] = 1.0 / 3.0
    elif stage == "proc":
        thermal = {6, 7}   # температура и охлаждение
        surface = {0, 1, 2, 3, 4, 5}
        for i in thermal:
            for j in surface:
                m[i, j] = 3.0
        for i in surface:
            for j in thermal:
                m[i, j] = 1.0 / 3.0
    elif stage == "finish":
        important = {2, 5}  # вибрация в зоне резания
        for i in important:
            for j in range(n):
                if j not in important:
                    m[i, j] = 2.0
                    m[j, i] = 1.0 / 2.0
    else:
        raise ValueError(f"неизвестный этап профиля обработки: {stage!r}")
    return m


def _stage_weights(stage, n_params):
    """Приоритетные веса для одного этапа через ahp_weights."""
    matrix = _stage_matrix(stage)
    if matrix.shape[0] != n_params:
        full = np.ones((n_params, n_params))
        k = min(n_params, matrix.shape[0])
        full[:k, :k] = matrix[:k, :k]
        matrix = full
    w, _, _, _ = ahp_weights(matrix)
    return w


def weights_at(t, n_params=8):
    """Вектор весов МАИ, зависящий от времени t (профиль обработки).

    Профиль обработки делится на этапы, рассчитанные по длине текущего эпизода:
        t < T_START - 10              : подготовка (подбор режима),
        T_START - 10 .. T_TOTAL - 10  : основная обработка,
        t > T_TOTAL - 10              : завершение (отживление/закалка).

    На границах этапов веса интерполируются линейно (окно 20 тактов), чтобы
    не было скачков при переключении этапа. Возвращает вектор длины n_params
    (сумма равна 1).
    """
    t = float(t)
    n = int(n_params)
    t_prep_end = T_START - 10.0
    t_proc_end = T_TOTAL - 10.0
    blend = 20.0

    if t <= t_prep_end:
        return _stage_weights("prep", n)
    if t >= t_proc_end:
        return _stage_weights("finish", n)

    w = _stage_weights("proc", n)
    s_in = min(max((t - t_prep_end) / blend, 0.0), 1.0)
    if s_in < 1.0:
        w = (1.0 - s_in) * _stage_weights("prep", n) + s_in * w
    s_out = min(max((t - (t_proc_end - blend)) / blend, 0.0), 1.0)
    if s_out > 0.0:
        w = (1.0 - s_out) * w + s_out * _stage_weights("finish", n)

    w = np.asarray(w, dtype=float)
    return w / w.sum()


def weights_trajectory(n_ticks, n_params=8, start=0):
    """Матрица весов для последовательности тактов: shape (T, n_params)."""
    n_ticks, start = int(n_ticks), int(start)
    if n_ticks < 0:
        raise ValueError("n_ticks не может быть отрицательным")
    if n_ticks == 0:
        return np.empty((0, int(n_params)), dtype=float)
    return np.stack([weights_at(start + t, n_params) for t in range(n_ticks)])


def weighted_k(values, start=0):
    """Взвешенный суперкритерий K для рядов формы (..., T, n_params)."""
    values = np.asarray(values, dtype=float)
    if values.ndim < 2:
        raise ValueError("values должны иметь форму (..., T, n_params)")
    weights = weights_trajectory(values.shape[-2], values.shape[-1], start)
    return np.einsum("...ti,ti->...t", values, weights)


def ahp_report(matrix):
    """Словарь с результатами расчёта весов Саати (для вывода в GUI)."""
    w, ci, cr, lam_max = ahp_weights(matrix)
    return {
        "weights": w,
        "lambda_max": lam_max,
        "CI": ci,
        "CR": cr,
        "consistent": bool(cr < CR_LIMIT),
    }
