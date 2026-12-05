"""Numpy closed-loop simulation and quality metrics for physical ODE scenarios."""

from dataclasses import dataclass, field
import json
import os
import tempfile
import threading

import numpy as np

import ode_regulators as R
import plant_equations as O
from config import G, IDLE_THRESHOLD, N_CONS, N_PARAMS, T_OBS, T_TOTAL, WINDOW
from gui.ahp_weights import weighted_k
from plant_batch import PlantBatch

DELTA_Y = 0.25
NEED_Y = 0.01
STATIC_TAIL = 20
_CACHE = {}
PID_PROFILES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tuned', 'pid_ode_profiles.json')
_PID_PROFILE_LOCK = threading.RLock()


def _read_pid_profiles():
    try:
        with open(PID_PROFILES_PATH, encoding='utf-8') as stream:
            data = json.load(stream)
    except (OSError, ValueError):
        return {'version': 1, 'products': {}}
    if not isinstance(data, dict) or not isinstance(data.get('products'), dict):
        return {'version': 1, 'products': {}}
    return data


def _pid_from_gains(gains):
    try:
        values = [np.asarray(gains[key], dtype=float) for key in ('kp', 'ki', 'kd')]
    except (KeyError, TypeError, ValueError):
        return None
    if not all(value.shape == (N_PARAMS,) and np.isfinite(value).all() for value in values):
        return None
    return R.PID(*values)


def _save_pid_profile(product, pid):
    os.makedirs(os.path.dirname(PID_PROFILES_PATH), exist_ok=True)
    with _PID_PROFILE_LOCK:
        data = _read_pid_profiles()
        data['products'][product] = {
            'kp': np.asarray(pid.kp, dtype=float).tolist(),
            'ki': np.asarray(pid.ki, dtype=float).tolist(),
            'kd': np.asarray(pid.kd, dtype=float).tolist(),
        }
        fd, temp_path = tempfile.mkstemp(prefix='pid_ode_profiles_', suffix='.tmp',
                                         dir=os.path.dirname(PID_PROFILES_PATH))
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                json.dump(data, stream, ensure_ascii=False, indent=2)
            os.replace(temp_path, PID_PROFILES_PATH)
        except Exception:
            if os.path.exists(temp_path):
                os.remove(temp_path)
            raise


def _pid_for_product(product):
    """Use saved ODE-tuned nominal gains when available; tune other products independently."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tuned', 'pid_ode.json')
    if product == O.BASE_PRODUCT and os.path.exists(path):
        try:
            with open(path, encoding='utf-8') as stream:
                gains = json.load(stream)
            values = [np.asarray(gains[key], dtype=float) for key in ('kp', 'ki', 'kd')]
            if all(value.shape == (N_PARAMS,) and np.all(np.isfinite(value)) for value in values):
                return R.PID(*values)
        except (OSError, ValueError, KeyError):
            pass
    with _PID_PROFILE_LOCK:
        saved = _read_pid_profiles()['products'].get(product)
        pid = _pid_from_gains(saved) if saved is not None else None
        if pid is not None:
            return pid
        pid = R.tune_pid(product)
        _save_pid_profile(product, pid)
        return pid


def reduction_percent(reference, candidate):
    """Percent reduction from a positive finite reference; None for a zero/invalid denominator."""
    reference, candidate = float(reference), float(candidate)
    if not np.isfinite(reference) or not np.isfinite(candidate) or reference <= np.finfo(float).eps:
        return None
    return 100.0 * (reference - candidate) / reference


@dataclass
class Result:
    X: np.ndarray
    X_star: np.ndarray
    H: np.ndarray
    Y: np.ndarray
    Y_TRUE: np.ndarray
    N: np.ndarray
    u: np.ndarray
    K: np.ndarray
    eps: np.ndarray
    t0: int
    need: np.ndarray
    metrics: dict = field(default_factory=dict)
    ts: int = 0
    iae: float = 0.0
    oc_rate: float = 0.0


def regulators(product):
    if product not in _CACHE:
        _CACHE[product] = {'pid': _pid_for_product(product), 'mpc': R.MPC(product)}
    return _CACHE[product]


def onset(D):
    nz = np.where(np.abs(D[0]).max(axis=1) > 0)[0]
    return int(nz[0]) if len(nz) else 40


def simulate_batch(product, D, noise, regulator=None, P=None, product_switch=None,
                   regulator_factory=None, sensor_bias=None, sensor_quantization=None):
    B = D.shape[0]
    env = PlantBatch(P if P is not None else O.product_params(product, B), D, noise,
                     sensor_bias=sensor_bias, sensor_quantization=sensor_quantization)
    if regulator is not None:
        regulator.reset(B)
    if product_switch is not None:
        switch_tick, next_product = product_switch
        switch_tick = int(switch_tick)
        if not 0 < switch_tick < env.T:
            raise ValueError(f"Такт смены изделия должен быть в диапазоне (0, {env.T}), получено {switch_tick}")
        if next_product == product:
            raise ValueError("Новое изделие должно отличаться от исходного")
    else:
        switch_tick, next_product = None, None

    for t in range(env.T):
        if t == switch_tick:
            env.switch_product(O.product_params(next_product, B))
            if regulator_factory is not None:
                regulator = regulator_factory(next_product)
                regulator.reset(B)
        env.step(regulator.act(env.N[:, t], t) if regulator is not None
                 else np.zeros((B, N_PARAMS)))
    return env


def channel_metrics(Y, u, need, t0, Y_TRUE=None):
    process_error = Y if Y_TRUE is None else Y_TRUE
    ay = np.abs(process_error[t0:t0 + T_OBS])
    out = {}
    if need.any():
        ya = ay[:, need]
        ok = ya <= DELTA_Y
        ts = []
        for c in range(ya.shape[1]):
            w = (np.lib.stride_tricks.sliding_window_view(ok[:, c], N_CONS).all(axis=1)
                 if len(ok) >= N_CONS else np.zeros(1, bool))
            ts.append(float(w.argmax()) if w.any() else float(T_OBS))
        tail_mean = np.abs(process_error[t0 + T_OBS - STATIC_TAIL:t0 + T_OBS, :][:, need].mean(axis=0))
        out.update(IAE=float(ya.sum(0).mean()), TS=float(np.mean(ts)),
                   STAT=float(tail_mean.mean()), PEAK=float(ya.max(0).mean()),
                   OUT=float((ya > 1.0).mean()))
    quiet = ~need
    idle = np.abs(u[WINDOW - 1:]) > IDLE_THRESHOLD
    out['FA'] = float(idle[:, quiet].mean()) if quiet.any() else 0.0
    out['FA_ANY'] = float(idle[:, quiet].any(axis=0).mean()) if quiet.any() else 0.0
    return out


def run(product, D, regulator, seed, label=''):
    noise = np.random.default_rng(seed).standard_normal((1, T_TOTAL, N_PARAMS))
    t0 = onset(D)
    open_loop = simulate_batch(product, D, noise)
    need = np.abs(open_loop.Y_TRUE[0, t0:]).max(axis=0) >= NEED_Y
    env = simulate_batch(product, D, noise, regulator)
    N, Y, Y_TRUE, u = env.N[0], env.Y[0], env.Y_TRUE[0], env.U[0]
    K = weighted_k(N)
    result = Result(env.X[0], env.x_star[0], env.h[0], Y, Y_TRUE, N, u, K, G - K, t0, need)
    result.metrics = channel_metrics(Y, u, need, t0, Y_TRUE)
    result.ts = int(result.metrics.get('TS', 0))
    result.iae = result.metrics.get('IAE', 0.0)
    result.oc_rate = float((np.abs(Y_TRUE[t0:t0 + T_OBS]) > 1.0).any(axis=1).mean())
    return result


def run_all(product, D, rl, seed):
    regs = regulators(product)
    out = {}
    if rl is not None:
        out['rl'] = run(product, D, rl, seed)
    out['pid'] = run(product, D, regs['pid'], seed)
    out['mpc'] = run(product, D, regs['mpc'], seed)
    return out