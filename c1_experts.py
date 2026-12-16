"""Deterministic class-specific incremental PID gains for C1 plants."""

from __future__ import annotations

import numpy as np

import plant_c1 as Plant
from c1_controllers import C1IncrementalPID

GAIN_BOUNDS = (0.01, 12.0)
TAU_C_FRACTION = 0.20
INTEGRAL_TIME_FACTOR = 4.0


def _simc_pi(K, tau, theta):
    tau_c = max(TAU_C_FRACTION * tau, theta)
    kp = tau / (K * max(tau_c + theta, 1e-8))
    integral_time = min(tau, INTEGRAL_TIME_FACTOR * (tau_c + theta))
    return kp, kp / max(integral_time, 1e-8), 0.0


def class_rule_gain_initialization(params):
    """Return analytic class-rule CMA-ES initial points, not tuned comparators."""
    Plant.validate_params(params)
    batch = params["K"].shape[0]
    gains = np.zeros((batch, 3, Plant.N_X), dtype=float)
    for row in range(batch):
        for channel, class_id in enumerate(params["class_id"][row]):
            class_id = int(class_id)
            K = float(params["K"][row, channel])
            theta = float(params["theta"][row, channel])
            if class_id in (0, 1):
                kp, ki, kd = _simc_pi(K, float(params["T"][row, channel]), theta)
            elif class_id == 2:
                t1 = float(params["T1"][row, channel])
                t2 = float(params["T2"][row, channel])
                tau = t1 + t2
                tau_c = max(TAU_C_FRACTION * tau, theta)
                kp = tau / (K * max(tau_c + theta, 1e-8))
                integral_time = min(tau, INTEGRAL_TIME_FACTOR * (tau_c + theta))
                ki = kp / max(integral_time, 1e-8)
                kd = kp * t1 * t2 / max(tau, 1e-8)
            else:
                wn = float(params["wn"][row, channel])
                zeta = float(params["zeta"][row, channel])
                wn_c = 1.5 * wn
                zeta_c = max(0.70, zeta)
                kp = (wn_c ** 2 - wn ** 2) / max(K * wn ** 2, 1e-8)
                kd = (2.0 * zeta_c * wn_c - 2.0 * zeta * wn) / max(K * wn ** 2, 1e-8)
                ki = 0.02 * kp * wn
            gains[row, :, channel] = np.clip((kp, ki, kd), *GAIN_BOUNDS)
    if not np.isfinite(gains).all():
        raise FloatingPointError("C1 expert gain calculation produced non-finite values")
    return gains


def class_rule_pid(params, name="c1_class_rule_pid"):
    gains = class_rule_gain_initialization(params)
    return C1IncrementalPID({key: gains[:, index, :]
                             for index, key in enumerate(("kp", "ki", "kd"))}, name=name)
