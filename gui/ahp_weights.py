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

from plant_equations import T_RAMP, T_SWITCH, T_QUENCH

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
    """Парная матрица критериев для фактической фазы технологического расписания."""
    n = 8
    m = np.ones((n, n))
    priorities = {
        "rough": ({0, 3, 6}, 3.0),
        "quench": ({6, 7}, 3.0),
        "turn_finish": ({1, 2, 6, 7}, 2.0),
        "mill_finish": ({4, 5, 6, 7}, 2.0),
    }
    if stage not in priorities:
        raise ValueError(f"неизвестный этап профиля обработки: {stage!r}")
    important, ratio = priorities[stage]
    for i in important:
        for j in range(n):
            if j not in important:
                m[i, j] = ratio
                m[j, i] = 1.0 / ratio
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


_AHP_PHASES = (
    (0, "Черновое точение/фрезерование и нагрев", "rough"),
    (int(T_QUENCH), "Начало закалки в масле", "quench"),
    (int(max(T_RAMP, T_SWITCH[0])), "Конец нагрева и чистовое точение", "turn_finish"),
    (int(max(T_SWITCH)), "Чистовое фрезерование", "mill_finish"),
)


def ahp_stage_reports(n_params=8):
    """CR/CI и priority vector исходных матриц Саати по фазам процесса."""
    reports = []
    for tick, label, stage in _AHP_PHASES:
        matrix = _stage_matrix(stage)
        report = ahp_report(matrix)
        if n_params != matrix.shape[0]:
            report["weights"] = _stage_weights(stage, n_params)
        reports.append({"tick": tick, "label": label, "stage": stage, **report})
    return reports


def weights_at(t, n_params=8):
    """Вектор приоритетов МАИ, плавно следующий за реальными переходами расписания.

    Начало закалки берётся из ``T_QUENCH``; окончание нагрева и переходы
    черновой/чистовой обработки — из ``T_RAMP`` и ``T_SWITCH``. Переходы станков
    используют то же шеститактовое окно, что и ``plant_equations.schedule``;
    закалочная фаза начинается в момент включения физического gate и плавно
    достигает полного веса за шесть тактов. Веса всегда нормированы.
    """
    t, n = float(t), int(n_params)
    w = _stage_weights("rough", n)
    transitions = (
        (float(T_QUENCH), float(T_QUENCH) + 6.0, "quench"),
        (float(max(T_RAMP, T_SWITCH[0])) - 3.0,
         float(max(T_RAMP, T_SWITCH[0])) + 3.0, "turn_finish"),
        (float(T_SWITCH[1]) - 3.0, float(T_SWITCH[1]) + 3.0, "mill_finish"),
    )
    for start, end, stage in transitions:
        progress = min(max((t - start) / (end - start), 0.0), 1.0)
        blend = progress * progress * (3.0 - 2.0 * progress)
        target = _stage_weights(stage, n)
        w = (1.0 - blend) * w + blend * target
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
