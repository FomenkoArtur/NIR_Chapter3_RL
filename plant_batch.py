"""
plant_batch.py - пакет сред «объект + датчики + нормализация» (формулы (6)-(9) РПЗ). Один код для numpy (GUI, ПИД, MPC, тесты)
и torch (обучение RL на видеокарте): аргумент xp - модуль numpy или torch.

На каждом такте t: x(t) = выходы ОДУ -> y_i = (x_i - x*_i(t)) / h_i(t) + шум -> фиксированная сигмоида от номинального нуля.
Регулятор получает ТОЛЬКО N_i(t) (8 значений в такт). Суперкритерий K(t) здесь не считается: он нужен лишь для графика.
"""

import numpy as np

import plant_equations as O
from config import N_PARAMS

LCL, UCL = -1.0, 1.0          # контрольные границы в долях допуска (y = (x - x*(t)) / h(t))
S_MIN = 2.0 / 6.0             # s_min = H / 6 при H = 2 допуска
NOISE_BAND = 0.04             # СКО шума измерения, доля допуска


def _sensor_matrix(value, B, xp, like, name, positive=False):
    if xp is np:
        array = np.asarray(value, dtype=float)
    else:
        array = (value.to(dtype=like.dtype, device=like.device) if hasattr(value, 'to')
                 else xp.as_tensor(value, dtype=like.dtype, device=like.device))
    if tuple(array.shape) == ():
        array = array.reshape(1, 1).expand(B, N_PARAMS) if xp is not np else np.full((B, N_PARAMS), array.item())
    elif tuple(array.shape) == (N_PARAMS,):
        array = (array.unsqueeze(0).expand(B, N_PARAMS) if xp is not np
                 else np.broadcast_to(array, (B, N_PARAMS)).copy())
    elif tuple(array.shape) == (1, N_PARAMS):
        array = (array.expand(B, N_PARAMS) if xp is not np
                 else np.broadcast_to(array, (B, N_PARAMS)).copy())
    elif tuple(array.shape) != (B, N_PARAMS):
        raise ValueError(f'{name} must be scalar, ({N_PARAMS},), or ({B}, {N_PARAMS})')
    finite = np.isfinite(array).all() if xp is np else xp.isfinite(array).all().item()
    if not finite:
        raise ValueError(f'{name} must contain only finite values')
    if positive and (np.any(array <= 0.0) if xp is np else bool((array <= 0.0).any().item())):
        raise ValueError(f'{name} must be strictly positive')
    return array


class Normalizer:
    """Fixed nominal-centered sigmoid; a rolling center would erase steady process error."""

    def __init__(self, B, xp=np, dev=None, dt=None):
        self.xp = xp

    def update(self, y):
        """Map signed tolerance-normalized errors to N in (0, 1), without adaptive centering."""
        xp = self.xp
        z = 0.5 * y / S_MIN
        return 0.5 * (1.0 + (np.tanh(z) if xp is np else xp.tanh(z)))


class PlantBatch:
    """
    B сред; P - параметры изделия (plant_equations), D (B, T, 8) - возмущения в физических единицах, noise (B, T, 8) ~ N(0, 1),
    ns (B,) - множитель шума измерения. step(u) подаёт команду u_t в [-1; 1] и переходит к такту t + 1.
    """

    def __init__(self, P, D, noise, ns=None, xp=np, dev=None, dt=None,
                 sensor_bias=None, sensor_quantization=None):
        self.xp, self.P, self.D, self.noise = xp, P, D, noise
        self.B = P['kc'].shape[0]
        self.T = D.shape[1]
        self.x_star, self.S_star = O.nominal_program(P, self.T, xp, states=True)
        self.h = O.band(self.x_star, xp)
        self.ns = (np.ones(self.B) if xp is np else xp.ones(self.B, dtype=dt, device=dev)) if ns is None else ns
        self.sensor_bias = (_sensor_matrix(np.zeros(N_PARAMS), self.B, xp, D, 'sensor_bias')
                            if sensor_bias is None else
                            _sensor_matrix(sensor_bias, self.B, xp, D, 'sensor_bias'))
        self.sensor_quantization = (None if sensor_quantization is None else
                                    _sensor_matrix(sensor_quantization, self.B, xp, D,
                                                   'sensor_quantization', positive=True))
        self.norm = Normalizer(self.B, xp, dev, dt)
        self.dev, self.dt = dev, dt
        self.S = O.initial_state(P, xp)
        z = np.zeros if xp is np else (lambda *s: xp.zeros(*s, dtype=dt, device=dev))
        self.Y, self.Y_TRUE, self.N, self.U = (z((self.B, self.T, N_PARAMS)) for _ in range(4))
        self.X = z((self.B, self.T, N_PARAMS))
        self.u = z((self.B, N_PARAMS))
        self.t = 0
        self._observe()

    def _observe(self):
        t, xp = self.t, self.xp
        x = O.outputs(self.S, self.u, self.D[:, t], float(t), self.P, xp)
        y_true = (x - self.x_star[:, t]) / self.h[:, t]
        y = y_true + NOISE_BAND * self.ns[:, None] * self.noise[:, t] + self.sensor_bias
        if self.sensor_quantization is not None:
            y = xp.round(y / self.sensor_quantization) * self.sensor_quantization
        self.Y_TRUE[:, t] = y_true
        self.Y[:, t], self.X[:, t] = y, self.x_star[:, t] + y * self.h[:, t]
        self.N[:, t] = self.norm.update(y)

    def step(self, u):
        """Команда такта t -> состояние такта t + 1 (одно запаздывание на такт: u_t влияет на y_{t+1})."""
        t = self.t
        self.U[:, t] = u
        self.u = u
        self.S = O.advance(self.S, u, self.D[:, t], float(t), self.P, self.xp)
        self.t = t + 1
        if self.t < self.T:
            self._observe()

    def switch_product(self, P):
        """Сменить параметры изделия без скачка физического состояния.

        Новый номинальный профиль начинается от текущего состояния процесса
        и далее рассчитывается с новым изделием. Это моделирует переналадку/
        смену материала на работающей линии, а не холодный рестарт эпизода.
        """
        if self.xp is not np:
            raise RuntimeError("Смена номенклатуры поддерживается только в NumPy GUI-контуре")
        if self.t >= self.T:
            raise RuntimeError("Нельзя менять изделие после окончания эпизода")
        if P.get('kc', np.empty(0)).shape != (self.B, 2):
            raise ValueError(f"Ожидались параметры нового изделия для B={self.B} сред")

        self.P = P
        reference = self.S.copy()
        zero = np.zeros((self.B, N_PARAMS))
        for tick in range(self.t, self.T):
            self.S_star[:, tick] = reference
            self.x_star[:, tick] = O.outputs(reference, zero, zero, float(tick), self.P, np)
            if tick < self.T - 1:
                reference = O.advance(reference, zero, zero, float(tick), self.P, np)
        self.h[:, self.t:] = O.band(self.x_star[:, self.t:], np)
        self._observe()

    def window(self, L):
        """Последние L значений N: (B, 8, L); слева окно дополняется тактом 0."""
        t = self.t
        idx = np.maximum(np.arange(t - L + 1, t + 1), 0)
        if self.xp is np:
            return self.N[:, idx, :].transpose(0, 2, 1)
        return self.N[:, self.xp.as_tensor(idx, device=self.dev), :].transpose(1, 2)


def y_from_n(N):
    """Оценка отклонения в долях допуска по N (обращение сигмоиды при s = s_min, m ~ 0): общий вход ПИД и MPC."""
    n = np.clip(N, 1e-6, 1 - 1e-6)
    return np.log(n / (1 - n)) * S_MIN
