#!/usr/bin/env python3
"""Локальная проверка управляющей достижимости новой пакетной модели ОДУ.

Это диагностика линеаризации, а не глобальная оценка времени восстановления:
для каждого рабочего такта строится матрица отклика выходов на восемь приводов
на горизонте в четыре такта. Старые оценки по ``PlantLayer`` и ``HOLD_S``
неприменимы к текущей физической модели.

Запуск: ``python tools/feasibility_bounds.py``.
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np

import plant_equations as O
from config import T_START, T_TOTAL
from gui.nomenclature import PRODUCT_OF

HORIZON = 4
TICKS = (0, T_START, 70, min(100, T_TOTAL - 2))


def authority(product, tick):
    """Return rank, singular values and output-wise gain over a four-tick horizon."""
    params = O.product_params(product, 1)
    program, states = O.nominal_program(params, T_TOTAL, states=True)
    widths = O.band(program)[0, tick]
    A, B, C = O.linearize(params, tick, states[0, tick], widths)
    blocks = [C @ np.linalg.matrix_power(A, lag) @ B for lag in range(HORIZON)]
    response = np.concatenate(blocks, axis=1)
    singular = np.linalg.svd(response, compute_uv=False)
    gains = np.linalg.norm(response, axis=1)
    return int(np.linalg.matrix_rank(response)), singular, gains


def main():
    print(f"Локальная матрица отклика выходов/приводов, горизонт {HORIZON} такта")
    print(f"{'изделие':35s} {'t':>4s} {'rank':>5s} {'s_min':>12s} {'min gain':>12s}")
    for key, product in PRODUCT_OF.items():
        for tick in dict.fromkeys(TICKS):
            rank, singular, gains = authority(product, tick)
            print(f"{key:35s} {tick:4d} {rank:5d} {singular[-1]:12.4g} {gains.min():12.4g}")


if __name__ == '__main__':
    main()
