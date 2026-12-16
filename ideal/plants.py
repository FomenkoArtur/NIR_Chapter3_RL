"""Пакетные идеализированные SISO-объекты с точной ZOH-дискретизацией."""

from __future__ import annotations

import time

import numpy as np
from scipy.signal import cont2discrete


KINDS = ("stable", "unstable", "oscillatory", "integrator")


def _batch_parameter(value, batch_size: int, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim == 0:
        result = np.full(batch_size, result.item(), dtype=np.float64)
    if result.shape != (batch_size,):
        raise ValueError(f"{name} must be a scalar or have shape ({batch_size},)")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite values")
    return result


class PlantBatch:
    """Векторизованная среда для одного типа звена и B наборов параметров.

    ``step(u)`` подаёт команду на один такт и возвращает выход после перехода.
    Задержка измеряется целым числом тактов: при задержке 0 команда текущего
    такта действует на текущий переход состояния.
    """

    def __init__(
        self,
        kind: str,
        K,
        dt: float,
        delay=0,
        *,
        T=None,
        omega_n=None,
        zeta=None,
    ):
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        gains = np.asarray(K, dtype=np.float64)
        if gains.ndim == 0:
            gains = gains.reshape(1)
        if gains.ndim != 1 or not np.isfinite(gains).all() or np.any(gains == 0):
            raise ValueError("K must be a finite nonzero scalar or one-dimensional batch")
        self.kind = kind
        self.dt = float(dt)
        self.K = gains
        self.batch_size = gains.size
        self.delay = _batch_parameter(delay, self.batch_size, "delay")
        if np.any(self.delay < 0) or np.any(self.delay != np.floor(self.delay)):
            raise ValueError("delay must contain nonnegative whole numbers of ticks")
        self.delay = self.delay.astype(np.int64)

        self.T = None if T is None else _batch_parameter(T, self.batch_size, "T")
        self.omega_n = (None if omega_n is None else
                        _batch_parameter(omega_n, self.batch_size, "omega_n"))
        self.zeta = None if zeta is None else _batch_parameter(zeta, self.batch_size, "zeta")
        if kind in ("stable", "unstable"):
            if self.T is None or np.any(self.T <= 0):
                raise ValueError(f"{kind} requires positive T")
        elif kind == "oscillatory":
            if (self.omega_n is None or self.zeta is None or np.any(self.omega_n <= 0)
                    or np.any(self.zeta < 0)):
                raise ValueError("oscillatory requires omega_n > 0 and zeta >= 0")

        self.order = 2 if kind == "oscillatory" else 1
        self._Ad = np.empty((self.batch_size, self.order, self.order), dtype=np.float64)
        self._Bd = np.empty((self.batch_size, self.order), dtype=np.float64)
        self._discretize()
        self.state = np.zeros((self.batch_size, self.order), dtype=np.float64)
        self._delay_width = int(self.delay.max(initial=0)) + 1
        self._u_history = np.zeros((self.batch_size, self._delay_width), dtype=np.float64)
        self._write_index = 0

    def _discretize(self) -> None:
        for i in range(self.batch_size):
            gain = self.K[i]
            if self.kind == "stable":
                A = np.array([[-1.0 / self.T[i]]])
                B = np.array([[gain / self.T[i]]])
                C = np.array([[1.0]])
            elif self.kind == "unstable":
                A = np.array([[1.0 / self.T[i]]])
                B = np.array([[gain / self.T[i]]])
                C = np.array([[1.0]])
            elif self.kind == "integrator":
                A = np.array([[0.0]])
                B = np.array([[gain]])
                C = np.array([[1.0]])
            else:
                wn, zeta = self.omega_n[i], self.zeta[i]
                A = np.array([[0.0, 1.0], [-wn * wn, -2.0 * zeta * wn]])
                B = np.array([[0.0], [gain * wn * wn]])
                C = np.array([[1.0, 0.0]])
            Ad, Bd, _, _, _ = cont2discrete((A, B, C, np.zeros((1, 1))), self.dt, method="zoh")
            self._Ad[i] = Ad
            self._Bd[i] = Bd[:, 0]

    def reset(self) -> None:
        self.state.fill(0.0)
        self._u_history.fill(0.0)
        self._write_index = 0

    def output(self) -> np.ndarray:
        return self.state[:, 0].copy()

    def step(self, u) -> np.ndarray:
        command = np.asarray(u, dtype=np.float64)
        if command.ndim == 0:
            command = np.full(self.batch_size, command.item(), dtype=np.float64)
        if command.shape != (self.batch_size,):
            raise ValueError(f"u must be a scalar or have shape ({self.batch_size},)")
        if not np.isfinite(command).all():
            raise ValueError("u must contain only finite values")

        self._write_index = (self._write_index + 1) % self._delay_width
        self._u_history[:, self._write_index] = command
        indices = (self._write_index - self.delay) % self._delay_width
        delayed_u = self._u_history[np.arange(self.batch_size), indices]
        if self.order == 1:
            self.state[:, 0] = (self._Ad[:, 0, 0] * self.state[:, 0]
                                 + self._Bd[:, 0] * delayed_u)
        else:
            self.state = (np.einsum("bij,bj->bi", self._Ad, self.state)
                          + self._Bd * delayed_u[:, None])
        return self.output()

    def simulate(self, inputs) -> np.ndarray:
        """Прогнать (steps,) общий вход или массив входов формы (B, steps)."""
        signals = np.asarray(inputs, dtype=np.float64)
        if signals.ndim == 1:
            signals = np.broadcast_to(signals, (self.batch_size, signals.size))
        if signals.ndim != 2 or signals.shape[0] != self.batch_size:
            raise ValueError(f"inputs must have shape (steps,) or ({self.batch_size}, steps)")
        result = np.empty(signals.shape, dtype=np.float64)
        for tick in range(signals.shape[1]):
            result[:, tick] = self.step(signals[:, tick])
        return result


def _analytic_step(kind, K, dt, steps, *, delay=0, T=None, omega_n=None, zeta=None):
    tick = np.maximum(np.arange(1, steps + 1) - delay, 0) * dt
    gain = np.asarray(K, dtype=float)
    if kind == "stable":
        return gain * (1.0 - np.exp(-tick / T))
    if kind == "unstable":
        return gain * (np.exp(tick / T) - 1.0)
    if kind == "integrator":
        return gain * tick
    damped_frequency = omega_n * np.sqrt(1.0 - zeta * zeta)
    return gain * (1.0 - np.exp(-zeta * omega_n * tick) * (
        np.cos(damped_frequency * tick)
        + zeta * omega_n / damped_frequency * np.sin(damped_frequency * tick)
    ))


def _self_test() -> None:
    dt, steps, delay = 0.01, 300, 3
    cases = (
        ("stable", {"K": 1.7, "T": 0.8}),
        ("unstable", {"K": 0.7, "T": 1.3}),
        ("oscillatory", {"K": -0.8, "omega_n": 2.4, "zeta": 0.18}),
        ("integrator", {"K": 0.65}),
    )
    rows = []
    for kind, params in cases:
        plant = PlantBatch(kind, dt=dt, delay=delay, **params)
        actual = plant.simulate(np.ones(steps))[0]
        expected = _analytic_step(kind, dt=dt, steps=steps, delay=delay, **params)
        error = float(np.max(np.abs(actual - expected)) / max(1.0, np.max(np.abs(expected))))
        passed = error < 0.01
        rows.append((kind, error, passed))

    started = time.perf_counter()
    benchmark = PlantBatch("stable", K=np.linspace(0.1, 2.0, 10_000),
                           T=np.linspace(0.5, 5.0, 10_000), dt=0.02)
    for _ in range(4_000):
        benchmark.step(1.0)
    elapsed = time.perf_counter() - started
    benchmark_ok = np.isfinite(benchmark.state).all() and elapsed < 60.0
    print("Этап 1 — точность ZOH (относительная ошибка < 1%) и производительность")
    print(f"{'Проверка':<25} {'Значение':>16} {'Критерий':>16} {'Итог':>8}")
    for name, error, passed in rows:
        print(f"{name:<25} {error:>15.6g} {'< 0.01':>16} {'PASS' if passed else 'FAIL':>8}")
    print(f"{'10 000 × 4 000 тактов':<25} {elapsed:>14.3f} s {'< 60 s':>16} "
          f"{'PASS' if benchmark_ok else 'FAIL':>8}")
    if not all(row[2] for row in rows) or not benchmark_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    _self_test()