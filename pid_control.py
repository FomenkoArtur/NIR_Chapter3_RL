"""
ПИД-регулятор с линеаризацией дискретного шага объекта.

Классическая структура: пропорциональная (P), интегральная (I) и
дифференциальная (D) составляющие, насыщение выхода и защита от
интегрального насыщения (anti-windup).

Линеаризация вместо ручной настройки знаков
-------------------------------------------
Когда передан объект ``PlantLayer`` (или ``PlantODESystem``), знак каждого
канала берётся из дискретной матрицы ``B_d`` — якобиана шага ОДУ по
управлению. ``control_sign() = -sign(B_d[i, i])``: положительное управление
уменьшает отклонение канала тогда и только тогда, когда этот знак равен +1.
Шаг интегрирования I/D-составляющих тоже берётся из объекта: у PlantLayer
это ``dt = 2.0`` с, у «сырого» PlantODESystem — 0.1 с (как в прежних
эпизодах). Никакие знаки и такты не задаются вручную.

Дифференциальная составляющая при наличии PlantLayer считается по измерению
(``-kd * dx/dt``), а не по ошибке: это устраняет «рывок» производной при
ступенчатом изменении уставки. Для обратной совместимости со старым GUI без
PlantLayer поведение прежнее — производная по ошибке.

Единицы: ``error = x - g(t)`` в шкале контрольных карт, управление u
безразмерное и ограничено ±u_max.
"""

from __future__ import annotations

import numpy as np

_N = 8


def _sign_from_plant_step(plant, dt: float) -> np.ndarray:
    """Знак -sign(diag(B_d)) по центральной разности шага «сырого» объекта.

    Используется, когда PlantLayer недоступен: дискретный шаг вызывается с
    явным dt, поэтому якобиан соответствует реальной динамике эпизода.
    """
    x0 = np.asarray(plant.initial_state(), dtype=float).reshape(_N)
    u0 = np.zeros(_N, dtype=float)
    eps = 1e-6
    b_diag = np.zeros(_N, dtype=float)
    for j in range(_N):
        du = np.zeros(_N, dtype=float)
        du[j] = eps
        y_plus = np.asarray(plant.step(x0, u0 + du, dt, 0.0), dtype=float)
        y_minus = np.asarray(plant.step(x0, u0 - du, dt, 0.0), dtype=float)
        b_diag[j] = (y_plus[j] - y_minus[j]) / (2.0 * eps)
    sign = -np.sign(b_diag)
    sign[sign == 0.0] = 1.0
    return sign


class PIDController:
    """ПИД-регулятор с насыщением и anti-windup.

    Параметры
    ---------
    plant : PlantODESystem | PlantLayer | None
        Объект управления. Если задан, ``act`` принимает СОСТОЯНИЕ x и сам
        вычисляет ошибку ``x - setpoint(t)``; если None, ``act`` трактует
        вход как готовую ошибку (старый путь GUI).
    kp, ki, kd : float
        Коэффициенты пропорциональной, интегральной и дифференциальной
        составляющих.
    u_max : float
        Предел насыщения управления по модулю.
    plant_layer : PlantLayer | None
        Явный мост к ОДУ; имеет приоритет над ``plant`` и включает
        линеаризованный знак каналов и производную по измерению.
    kd_dt : float
        Множитель дифференциальной составляющей (1.0 — без изменения).
    """

    def __init__(self, plant=None, kp=1.0, ki=0.1, kd=0.05, u_max=1.0,
                 plant_layer=None, kd_dt=1.0):
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.u_max = float(u_max)
        self.kd_dt = float(kd_dt)

        self.plant = plant
        self.plant_layer = plant_layer
        self._ctrl_plant = plant_layer if plant_layer is not None else plant

        # PlantLayer распознаём по наличию линеаризации/control_sign, не
        # импортируя модуль (избегаем лишних зависимостей и циклов).
        self._layer = None
        if self._ctrl_plant is not None:
            if hasattr(self._ctrl_plant, "control_sign") and \
                    hasattr(self._ctrl_plant, "linearize"):
                self._layer = self._ctrl_plant

        if self._layer is not None:
            # Знак из якобиана шага ОДУ, шаг — из PlantLayer.
            self.sign = np.asarray(self._layer.control_sign(), dtype=float).reshape(_N)
            self._dt = float(getattr(self._layer, "dt", 0.1))
        elif self._ctrl_plant is not None:
            # «Сырой» PlantODESystem: якобиан считаем прямо по его step().
            self._dt = float(getattr(self._ctrl_plant, "dt", 0.1))
            self.sign = _sign_from_plant_step(self._ctrl_plant, self._dt)
        else:
            # Прежний путь GUI: вход — ошибка, знаки единичные.
            self._dt = 0.1
            self.sign = np.ones(_N, dtype=float)

        self._state_mode = self._ctrl_plant is not None
        self.reset()

    def reset(self):
        """Сброс интегратора и памяти производной (начало нового эпизода)."""
        self.integral = np.zeros(_N, dtype=float)
        self.prev_error = None
        self.prev_measurement = None

    def act(self, sig, t):
        """Один такт управления; возвращает u shape (8,), ограниченное ±u_max."""
        sig = np.asarray(sig, dtype=float)

        if self._state_mode:
            # sig — состояние x; ошибка = отклонение от программной уставки.
            x = sig
            g = np.asarray(self._ctrl_plant.setpoint(t), dtype=float)
            error = x - g
            dt = self._dt

            if self._layer is not None:
                # Дифференцируем измерение: нет рывка при смене уставки.
                if self.prev_measurement is None:
                    derivative = np.zeros_like(error, dtype=float)
                else:
                    derivative = -(x - self.prev_measurement) / dt
                self.prev_measurement = x.copy()
            else:
                if self.prev_error is None:
                    derivative = np.zeros_like(error, dtype=float)
                else:
                    derivative = (error - self.prev_error) / dt
        else:
            # Обратная совместимость: sig — уже ошибка.
            error = sig
            dt = self._dt
            if self.prev_error is None:
                derivative = np.zeros_like(error, dtype=float)
            else:
                derivative = (error - self.prev_error) / dt

        # П-, И-, Д-составляющие; знак канала — из линеаризации.
        # Интегратор копит ошибку В ЗНАКАХ ПРИВОДА (sign * e): для каналов с
        # sign = -1 иначе он наматывается в противоположную сторону и навсегда
        # запирает привод в насыщении.
        es = self.sign * error
        ds = self.sign * derivative
        u_raw = self.kp * es + self.ki * self.integral + self.kd * self.kd_dt * ds
        u = np.clip(u_raw, -self.u_max, self.u_max)

        # Anti-windup: не накапливаем интеграл, если выход насыщен и ошибка
        # толкает его дальше в насыщение (в знаках привода).
        saturated = np.abs(u_raw) >= self.u_max
        pushing = saturated & (es * u_raw > 0.0)
        self.integral = self.integral + (~pushing) * (es * dt)
        self.prev_error = error
        return u
