"""
MPC-регулятор на линеаризованной дискретной модели объекта.

Принцип: на каждом такте берётся якобиан шага ОДУ — матрицы A_d и B_d
(центральные разности ``PlantLayer.linearize`` или ``PlantODESystem.step``) —
и решается задача оптимального прогноза на горизонте H:

    x_{k+1} = A_d x_k + B_d u_k + d_rate,
    J = sum_k [ Q * ||x_k - g(t + k*dt)||^2 + R * ||u_k||^2 ].

Здесь g(t) — программная уставка (setpoint), d_rate — постоянный сдвиг от
внешнего возмущения rate/dt (rate задан в единицах состояния за такт).
Ошибка прогноза штрафуется квадратично, управление — коэффициентом R;
выход ограничен насыщением ±u_max. Поиск ведётся L-BFGS-B по всему
горизонту, наружу отдаётся первое управление (принцип скользящего горизонта).

Если объект не передан, сохраняется прежняя линейная модель-двойник
``x_bar + a*(x - x_bar) + rate - c*u`` (обратная совместимость с GUI).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from plant import plant as twin_plant

_N = 8


def _finite_difference_model(plant, x0, t0, dt, eps=1e-6):
    """A_d, B_d шага plant.step(x,u,dt,t) центральными разностями.

    Используется для «сырого» PlantODESystem, у которого нет метода
    linearize. Возвращает float64-матрицы (8, 8).
    """
    x0 = np.asarray(x0, dtype=float).reshape(_N)
    u0 = np.zeros(_N, dtype=float)
    a_d = np.zeros((_N, _N), dtype=float)
    b_d = np.zeros((_N, _N), dtype=float)
    for j in range(_N):
        dx = np.zeros(_N, dtype=float)
        dx[j] = eps
        a_d[:, j] = (np.asarray(plant.step(x0 + dx, u0, dt, t0), dtype=float)
                     - np.asarray(plant.step(x0 - dx, u0, dt, t0), dtype=float)
                     ) / (2.0 * eps)
        b_d[:, j] = (np.asarray(plant.step(x0, u0 + dx, dt, t0), dtype=float)
                     - np.asarray(plant.step(x0, u0 - dx, dt, t0), dtype=float)
                     ) / (2.0 * eps)
    return a_d, b_d


class MPCController:
    """MPC с квадратичной стоимостью на горизонте прогноза.

    Параметры
    ---------
    a, c : float | array
        Параметры прежней линейной модели-двойника (используются, только
        если первый аргумент не является объектом с setpoint/step).
    horizon : int
        Горизонт прогноза H (число тактов).
    Q, R : float
        Веса ошибки прогноза и управляющих воздействий.
    u_max : float
        Предел насыщения управления по модулю.
    plant_layer : PlantLayer | None
        Явный мост к ОДУ; включает линеаризованную модель и уставку g(t).
    """

    def __init__(self, a=0.99, c=None, horizon=5, Q=1.0, R=0.1, u_max=1.0,
                 plant_layer=None):
        self.horizon = int(horizon)
        self.Q = float(Q)
        self.R = float(R)
        self.u_max = float(u_max)
        self.plant_layer = plant_layer
        self.n = _N

        # Первый позиционный аргумент может быть объектом управления
        # (PlantODESystem или PlantLayer), как в приёмочных тестах.
        plant_obj = None
        if hasattr(a, "setpoint") and hasattr(a, "step"):
            plant_obj = a
        self.a = a if plant_obj is None else None
        self.c = c

        # Явный PlantLayer имеет приоритет над «сырым» объектом.
        self.plant = plant_layer if plant_layer is not None else plant_obj
        self._dt = float(getattr(self.plant, "dt", 0.1)) if self.plant is not None else 0.1

        if self.plant is None and self.c is None:
            # Прежний путь всегда ожидал вектор c; защищаемся от None.
            self.c = np.zeros(_N, dtype=float)

    def reset(self):
        """Сброс состояния контроллера (у MPC его нет — оставлено для API)."""
        pass

    # ------------------------------------------------------------------
    # Модель и стоимость
    # ------------------------------------------------------------------
    def _model(self, x, t):
        """Дискретные A_d, B_d вокруг текущего x, u0 = 0, t0 = t."""
        if hasattr(self.plant, "linearize"):
            return self.plant.linearize(x0=x, u0=np.zeros(_N), t0=t)
        return _finite_difference_model(self.plant, x, t, self._dt)

    def _setpoints(self, t):
        """Уставки g(t + k*dt) на горизонте; shape (H, 8)."""
        ts = t + self._dt * np.arange(self.horizon, dtype=float)
        g = np.asarray(self.plant.setpoint(ts), dtype=float)
        if g.ndim == 1:
            g = np.repeat(g[None, :], self.horizon, axis=0)
        return g

    def _act_plant(self, x, t, rate):
        x = np.asarray(x, dtype=float).reshape(_N)
        a_d, b_d = self._model(x, t)
        if rate is None:
            offset = np.zeros(_N, dtype=float)
        else:
            offset = np.asarray(rate, dtype=float).reshape(_N) / self._dt
        g0 = np.asarray(self.plant.setpoint(t), dtype=float).reshape(_N)

        def cost(seq):
            u_seq = seq.reshape(self.horizon, _N)
            dev = x - g0                                        # прогноз в отклонениях от программы
            value = 0.0
            for k in range(self.horizon):
                # x_{k+1} - g_{k+1} ~ A_d (x_k - g_k) + B_d u_k + rate*dt
                dev = a_d @ dev + b_d @ u_seq[k] + offset
                if not np.all(np.isfinite(dev)):
                    # Далеко за пределами линеаризации прогноз расходится:
                    # штрафуем такой вариант, не допуская overflow.
                    return 1e12
                err = np.clip(dev, -1e6, 1e6)
                value += self.Q * np.sum(err ** 2) + self.R * np.sum(u_seq[k] ** 2)
            return value

        u0 = np.zeros(self.horizon * _N, dtype=float)
        bounds = [(-self.u_max, self.u_max)] * (self.horizon * _N)
        res = minimize(cost, u0, bounds=bounds, method="L-BFGS-B",
                       options={"maxiter": 10})
        return np.clip(res.x[:_N], -self.u_max, self.u_max)

    def _act_legacy(self, x, t, rate):
        """Прежняя линейная модель-двойник (обратная совместимость)."""
        x = np.asarray(x, dtype=float).reshape(_N)
        if rate is None:
            rate = np.zeros(_N, dtype=float)
        rate = np.asarray(rate, dtype=float).reshape(_N)
        x_bar = twin_plant.x_bar
        u0 = np.zeros(self.horizon * self.n, dtype=float)

        def cost(u_seq):
            u_seq = u_seq.reshape(self.horizon, self.n)
            value = 0.0
            x_pred = x.copy()
            for k in range(self.horizon):
                x_pred = x_bar + self.a * (x_pred - x_bar) + rate - self.c * u_seq[k]
                err = x_pred - x_bar
                value += self.Q * np.sum(err ** 2) + self.R * np.sum(u_seq[k] ** 2)
            return value

        bounds = [(-self.u_max, self.u_max)] * (self.horizon * self.n)
        res = minimize(cost, u0, bounds=bounds, method="L-BFGS-B",
                       options={"maxiter": 10})
        return np.clip(res.x[:self.n], -self.u_max, self.u_max)

    # ------------------------------------------------------------------
    # API
    # ------------------------------------------------------------------
    def act(self, x, t, rate=None):
        """Один такт MPC; x — состояние (8,), rate — темп за такт или None.

        Поддерживает batch: при x формы (B, 8) возвращает (B, 8).
        """
        if self.plant is not None:
            x_arr = np.asarray(x, dtype=float)
            if x_arr.ndim == 1:
                return self._act_plant(x_arr, t, rate)

            t_arr = np.asarray(t, dtype=float)
            rate_arr = None if rate is None else np.asarray(rate, dtype=float)
            out = []
            for i, row in enumerate(x_arr):
                t_i = float(t_arr) if t_arr.ndim == 0 else float(t_arr[i])
                if rate_arr is None:
                    rate_i = None
                elif rate_arr.ndim <= 1:
                    rate_i = rate_arr
                else:
                    rate_i = rate_arr[i]
                out.append(self._act_plant(row, t_i, rate_i))
            return np.stack(out)
        return self._act_legacy(x, t, rate)
