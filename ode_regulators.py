"""
ode_regulators.py - эталонные регуляторы для сравнения с RL: ПИД (автоподбор по модели изделия) и MPC (предиктивный, с моделью
из линеаризации ОДУ). Оба видят то же, что RL: только N_i(t) (через обращение сигмоиды, plant_batch.y_from_n), и имеют те же
пределы привода |u| <= 1. Оба настраиваются под конкретное изделие (знают его модель) - сравнение для них не занижено.
"""

import numpy as np

import plant_equations as O
from config import IDLE_THRESHOLD, N_PARAMS, T_START, T_TOTAL
from plant_batch import PlantBatch, y_from_n

DB = 0.12                                   # зона нечувствительности по |y|, доли допуска (против реакции на шум)


class PID:
    """ПИД по каждому каналу: u = sat(kp e + kd de + I), I += ki e (антивиндап, интеграл копится при |e| > DB)."""

    def __init__(self, kp, ki, kd, imax=1.0, du_limit=None):
        self.kp, self.ki, self.kd, self.imax = (np.asarray(v, dtype=float) for v in (kp, ki, kd, imax))
        if du_limit is not None and (not np.isfinite(du_limit) or du_limit <= 0.0):
            raise ValueError("du_limit must be finite and positive, or None")
        self.du_limit = None if du_limit is None else float(du_limit)

    def reset(self, B):
        self.I = np.zeros((B, N_PARAMS))
        self.e_prev = np.zeros((B, N_PARAMS))
        self.u = np.zeros((B, N_PARAMS))

    def act(self, N, t=0, additive=None):
        e = y_from_n(N)
        act = np.abs(e) > DB
        p = np.where(act, self.kp * e + self.kd * (e - self.e_prev), 0.0)       # пропорциональная и дифференциальная части
        raw = p + self.I
        base = np.clip(raw, -1.0, 1.0)                                           # насыщение PID-части
        requested = base if additive is None else base + np.asarray(additive, dtype=float)
        if requested.shape != e.shape or not np.isfinite(requested).all():
            raise ValueError("additive correction must be finite and match the PID batch shape")
        amplitude_limited = np.clip(requested, -1.0, 1.0)
        u = amplitude_limited
        if self.du_limit is not None:
            u = self.u + np.clip(amplitude_limited - self.u, -self.du_limit, self.du_limit)
            u = np.clip(u, -1.0, 1.0)
        # Do not integrate further when the requested correction is blocked in
        # the direction of the current error (amplitude or slew saturation).
        sat = (((raw > 1.0) & (e > 0.0)) | ((raw < -1.0) & (e < 0.0))
               | (((requested - u) * e) > 0.0))
        grow = act & ~sat
        self.I = np.clip(self.I + np.where(grow, self.ki * e, 0.0), -self.imax, self.imax)   # интеграл с антивиндапом
        self.e_prev = e
        self.u = u
        return u


# амплитуды настроечного возмущения по каналам (физические единицы): одновременный скачок во всех каналах
_TUNE_D = np.array([3.0, 0.15, 0.8, 12.0, 0.06, 0.8, 0.8, 0.20])


def _tune_run(P, kp, ki, kd, D, seed, actuator_delay=0, actuator_lag_ticks=0.0,
              sensor_bias=None, sensor_quantization=None, noise_rho=0.0):
    C = kp.shape[0]
    Pc = {k: np.broadcast_to(v, (C,) + v.shape[1:]).copy() for k, v in P.items()}
    white = np.random.default_rng(seed).standard_normal((C, T_TOTAL, N_PARAMS))
    if noise_rho == 0.0:
        noise = white
    else:
        noise = np.empty_like(white)
        noise[:, 0] = white[:, 0]
        scale = np.sqrt(1.0 - noise_rho ** 2)
        for tick in range(1, T_TOTAL):
            noise[:, tick] = noise_rho * noise[:, tick - 1] + scale * white[:, tick]
    env = PlantBatch(Pc, np.broadcast_to(D, (C,) + D.shape[1:]), noise,
                     sensor_bias=sensor_bias, sensor_quantization=sensor_quantization)
    pid = PID(kp, ki, kd)
    pid.reset(C)
    queue = [np.zeros((C, N_PARAMS)) for _ in range(actuator_delay)]
    previous_applied = np.zeros((C, N_PARAMS))
    lag_decay = np.exp(-1.0 / actuator_lag_ticks) if actuator_lag_ticks > 0.0 else 0.0
    lagged = np.zeros((C, N_PARAMS))
    for t in range(T_TOTAL):
        requested = np.clip(pid.act(env.N[:, t], t), -1.0, 1.0)
        if actuator_delay:
            queue.append(requested.copy())
            requested = queue.pop(0)
        if actuator_lag_ticks > 0.0:
            lagged = lag_decay * lagged + (1.0 - lag_decay) * requested
            requested = lagged
        applied = previous_applied + np.clip(requested - previous_applied, -1.0, 1.0)
        applied = np.clip(applied, -1.0, 1.0)
        previous_applied = applied
        env.step(applied)
    return env


def tune_pid_for_params(P, n_cand=384, seed=0, actuator_delay=0, actuator_lag_ticks=0.0,
                        sensor_bias=None, sensor_quantization=None, noise_rho=0.0):
    """Tune channel-wise PID gains for one explicit NumPy plant and actuator delay."""
    if int(n_cand) < 1:
        raise ValueError('n_cand должен быть положительным')
    if int(actuator_delay) != actuator_delay or actuator_delay < 0:
        raise ValueError('actuator_delay должен быть неотрицательным целым числом')
    actuator_delay = int(actuator_delay)
    if not np.isfinite(actuator_lag_ticks) or actuator_lag_ticks < 0.0:
        raise ValueError('actuator_lag_ticks должен быть конечным и неотрицательным')
    actuator_lag_ticks = float(actuator_lag_ticks)
    if not np.isfinite(noise_rho) or abs(noise_rho) >= 1.0:
        raise ValueError('noise_rho должен быть конечным и строго лежать между -1 и 1')
    if not isinstance(P, dict) or 'kc' not in P or np.asarray(P['kc']).shape != (1, 2):
        raise ValueError("P должен содержать параметры одного изделия с kc формы (1, 2)")
    P = {key: np.asarray(value, dtype=float) for key, value in P.items()}
    if any(value.ndim == 0 or value.shape[0] != 1 or not np.isfinite(value).all()
           for value in P.values()):
        raise ValueError('Все параметры P должны быть конечными NumPy-массивами с одной средой')

    rng = np.random.default_rng(seed)
    lg = lambda lo, hi: np.exp(rng.uniform(np.log(lo), np.log(hi), (n_cand, N_PARAMS)))
    kp, ki = lg(0.05, 6.0), lg(0.002, 0.6)
    kd = lg(0.02, 3.0) * (rng.random((n_cand, N_PARAMS)) < 0.7)
    kp[0], ki[0], kd[0] = 0.6, 0.05, 0.0
    D = np.zeros((1, T_TOTAL, N_PARAMS))
    for i in range(N_PARAMS):
        D[0, :, i] = _TUNE_D[i] * (np.arange(T_TOTAL) >= T_START)
    a = _tune_run(P, kp, ki, kd, D, seed + 1, actuator_delay, actuator_lag_ticks,
                  sensor_bias, sensor_quantization, noise_rho)
    q = _tune_run(P, kp, ki, kd, np.zeros_like(D), seed + 2, actuator_delay, actuator_lag_ticks,
                  sensor_bias, sensor_quantization, noise_rho)
    y = np.abs(a.Y[:, T_START:])
    iae = y.sum(1) / 100.0
    tail = y[:, -20:].mean(1)
    pk = np.maximum(y.max(1) - 4.0, 0.0)
    fa = (np.abs(q.U[:, 31:]) > IDLE_THRESHOLD).mean(1)
    cost = iae + 4.0 * tail + 0.3 * pk + 60.0 * fa
    best = cost.argmin(0)
    ar = np.arange(N_PARAMS)
    return PID(kp[best, ar], ki[best, ar], kd[best, ar])


def tune_pid(product, n_cand=384, seed=0, actuator_delay=0, actuator_lag_ticks=0.0,
             sensor_bias=None, sensor_quantization=None, noise_rho=0.0):
    """Tune a product-specific PID using the registered digital-twin profile."""
    return tune_pid_for_params(O.product_params(product, 1), n_cand=n_cand, seed=seed,
                               actuator_delay=actuator_delay,
                               actuator_lag_ticks=actuator_lag_ticks,
                               sensor_bias=sensor_bias,
                               sensor_quantization=sensor_quantization,
                               noise_rho=noise_rho)


class MPC:
    """
    Предиктивный регулятор (offset-free MPC) по каждому каналу. Модель: линеаризация ОДУ около программы в такт t
    (A_t, B_t, C_t), ось - отклонение в долях допуска. Модель-наблюдатель dS(t+1) = A dS + B u параллельно объекту;
    разность y_изм - C dS фильтруется (оценка выходного возмущения) и считается постоянной на горизонте прогноза. Минимизируется
    sum (y + d)^2 + r sum (du)^2 при |u| <= 1: решение методом проекций градиента (одна и та же матрица для всех реализаций).
    """

    def __init__(self, product, Np=30, M=8, r=0.4, alpha=0.6, P=None, integral_mask=None):
        self.Np, self.M, self.r, self.alpha = Np, M, r, alpha
        self.integral_mask = (np.ones(N_PARAMS, dtype=float) if integral_mask is None
                              else np.asarray(integral_mask, dtype=float))
        if self.integral_mask.shape != (N_PARAMS,) or not np.isfinite(self.integral_mask).all():
            raise ValueError(f"integral_mask must be a finite vector of shape ({N_PARAMS},)")
        self.integral_mask = np.clip(self.integral_mask, 0.0, 1.0)
        P = O.product_params(product, 1) if P is None else P
        if not isinstance(P, dict) or 'kc' not in P or np.asarray(P['kc']).shape != (1, 2):
            raise ValueError("P должен содержать параметры одного изделия с kc формы (1, 2)")
        P = {key: np.asarray(value, dtype=float) for key, value in P.items()}
        if any(value.ndim == 0 or value.shape[0] != 1 or not np.isfinite(value).all()
               for value in P.values()):
            raise ValueError('Все параметры P должны быть конечными NumPy-массивами с одной средой')
        x, S = O.nominal_program(P, T_TOTAL, states=True)
        h = O.band(x)[0]
        self.A, self.Bm, self.C = [], [], []
        self.Gam, self.F, self.Hinv, self.H, self.step = [], [], [], [], []
        Dm = np.eye(M) - np.eye(M, k=-1)
        for t in range(T_TOTAL):
            A, Bm, C = O.linearize(P, t, S[0, t], h[t])
            self.A.append(A), self.Bm.append(Bm), self.C.append(C)
            Apow = [np.eye(A.shape[0])]
            for k in range(Np):
                Apow.append(Apow[-1] @ A)
            Apow = np.stack(Apow)                                              # (Np + 1, n, n)
            CA = np.einsum('in,knm->ikm', C, Apow)                             # C_i A^k: (8, Np + 1, n)
            m = np.einsum('ikn,ni->ik', CA[:, :Np], Bm)                        # марковские параметры канала i: (8, Np)
            Gam = np.zeros((N_PARAMS, Np, M))
            for k in range(1, Np + 1):
                for j in range(min(k, M)):
                    # u_j действует с такта j; для j = M-1 удерживается до конца горизонта
                    Gam[:, k - 1, j] = m[:, k - j - 1] if j < M - 1 else m[:, :k - j].sum(1)
            F = CA[:, 1:]                                                      # свободная реакция: (8, Np, n)
            H = np.stack([Gam[i].T @ Gam[i] + r * Dm.T @ Dm for i in range(N_PARAMS)])
            self.Gam.append(Gam), self.F.append(F), self.H.append(H), self.Hinv.append(np.linalg.inv(H))
            self.step.append(1.0 / np.linalg.eigvalsh(H)[:, -1])

    def reset(self, B):
        n = self.A[0].shape[0]
        self.dS = np.zeros((B, n))
        self.d = np.zeros((B, N_PARAMS))
        self.u = np.zeros((B, N_PARAMS))
        self.B = B

    def act(self, N, t=0):
        t = min(t, T_TOTAL - 1)
        y = y_from_n(N)
        y_model = self.dS @ self.C[t].T
        mask = self.integral_mask[None, :]
        self.d += self.alpha * mask * ((y - y_model) - self.d)                  # оценка выходного возмущения (ошибка модели)
        d_eff = np.where((np.abs(self.d) > DB) & (mask > 0.0), self.d, 0.0)
        Gam, F, Hinv, H = self.Gam[t], self.F[t], self.Hinv[t], self.H[t]
        f = np.einsum('bn,ikn->bik', self.dS, F) + d_eff[:, :, None]            # прогноз: свободная реакция + возмущение
        g = np.einsum('ikm,bik->bim', Gam, f)
        g[:, :, 0] -= self.r * self.u                                          # штраф на du в первом шаге: du_0 = u_0 - u_prev
        u = -np.einsum('imn,bin->bim', Hinv, g)
        u = np.clip(u, -1.0, 1.0)
        st = self.step[t][None, :, None]
        for _ in range(12):                                                    # проекция градиента (ограничения |u| <= 1)
            grad = np.einsum('imn,bin->bim', H, u) + g
            u = np.clip(u - st * grad, -1.0, 1.0)
        u0 = u[:, :, 0]
        self.dS = self.dS @ self.A[t].T + u0 @ self.Bm[t].T
        self.u = u0
        return u0
