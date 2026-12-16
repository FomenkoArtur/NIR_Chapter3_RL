"""Synthetic C1 plant family using the stable B4 state-transition kernel.

C1 owns its parameter ranges and sampling protocol; historical B3/B4 plant
modules are not modified by this adapter.
"""

from __future__ import annotations

import numpy as np

import plant_reduced_b4 as _kernel

N_X = _kernel.N_X
N_S = _kernel.N_S
N_HISTORY = _kernel.N_HISTORY
MAX_DELAY = _kernel.MAX_DELAY
U_MAX = 1.0
DU_MAX = 0.20
SAMPLE_TIME = 1.0
CLASS_NAMES = ("A_lag", "B_delay", "C_two_lag", "D_oscillatory")
CLASS_COUNTS = (2, 2, 2, 2)

RANGES = {
    0: {"K": (0.5, 3.0), "T": (8.0, 40.0), "theta": (0.5, 2.0)},
    1: {"K": (0.5, 2.0), "T": (1.0, 4.0), "theta": (2.0, 12.0)},
    2: {"K": (0.5, 2.0), "T1": (2.0, 12.0), "T2_ratio": (4.0, 10.0)},
    3: {"K": (0.5, 2.0), "wn": (0.2, 0.8), "zeta": (0.05, 0.40), "theta": (0.0, 2.0)},
}


def _uniform(rng, bounds):
    return float(rng.uniform(*bounds))


def _log_uniform(rng, bounds):
    return float(np.exp(rng.uniform(np.log(bounds[0]), np.log(bounds[1]))))


def validate_params(params):
    """Validate C1-specific bounds and the balanced eight-channel profile."""
    _kernel.validate_params(params)
    classes = np.asarray(params["class_id"], dtype=np.int64)
    batch = classes.shape[0]
    for key in ("actuator_tau",):
        value = np.asarray(params.get(key))
        if value.shape != (batch, N_X) or not np.isfinite(value).all():
            raise ValueError(f"{key} must have finite shape ({batch}, {N_X})")
    actuator_tau = np.asarray(params["actuator_tau"], dtype=float)
    if np.any((actuator_tau < 0.0) | (actuator_tau > 2.0)):
        raise ValueError("actuator_tau must be in [0, 2] ticks")
    if np.any(np.asarray(params["control_polarity"]) != 1.0):
        raise ValueError("C1 uses a fixed positive control-polarity convention")
    for row in range(batch):
        if not np.array_equal(np.bincount(classes[row], minlength=4), CLASS_COUNTS):
            raise ValueError("each C1 profile must contain exactly two channels per class")
        coupling = np.asarray(params["coupling"][row], dtype=float)
        if not np.array_equal(coupling, np.eye(N_X)):
            raise ValueError("C1 Level 0 requires independent channels")
        for channel, class_id in enumerate(classes[row]):
            p = int(class_id)
            ranges = RANGES[p]
            K = float(params["K"][row, channel])
            if not ranges["K"][0] <= K <= ranges["K"][1]:
                raise ValueError("K is outside its registered C1 class range")
            theta = float(params["theta"][row, channel])
            if p in (0, 1, 3) and not ranges["theta"][0] <= theta <= ranges["theta"][1]:
                raise ValueError("theta is outside its registered C1 class range")
            if p == 0:
                T = float(params["T"][row, channel])
                if not ranges["T"][0] <= T <= ranges["T"][1] or theta / T > 0.10 + 1e-12:
                    raise ValueError("class A requires T in [8, 40] and theta/T <= 0.10")
            elif p == 1:
                T = float(params["T"][row, channel])
                if not ranges["T"][0] <= T <= ranges["T"][1] or theta / T < 1.5 - 1e-12:
                    raise ValueError("class B requires T in [1, 4] and theta/T >= 1.5")
            elif p == 2:
                T1, T2 = float(params["T1"][row, channel]), float(params["T2"][row, channel])
                if (not ranges["T1"][0] <= T1 <= ranges["T1"][1]
                        or not 4.0 <= T2 / T1 <= 10.0
                        or theta / T1 > 0.20 + 1e-12):
                    raise ValueError("class C requires T1 in [2, 12], T2/T1 in [4, 10], theta/T1 <= 0.20")
            else:
                wn, zeta = float(params["wn"][row, channel]), float(params["zeta"][row, channel])
                if not 0.2 <= wn <= 0.8 or not 0.05 <= zeta <= 0.40:
                    raise ValueError("class D requires wn in [0.2, 0.8] and zeta in [0.05, 0.40]")
    return True


def sample_profile(rng, class_ids=None):
    """Draw one reproducible profile with two channels from each dynamic class."""
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be numpy.random.Generator")
    classes = np.repeat(np.arange(4, dtype=np.int64), CLASS_COUNTS) if class_ids is None else np.asarray(class_ids)
    if (classes.shape != (N_X,) or not np.isfinite(classes).all()
            or np.any(classes != np.floor(classes)) or np.any((classes < 0) | (classes > 3))
            or not np.array_equal(np.bincount(classes.astype(int), minlength=4), CLASS_COUNTS)):
        raise ValueError("class_ids must contain two labels for each class 0..3")
    classes = classes.astype(np.int64, copy=True)
    if class_ids is None:
        rng.shuffle(classes)
    params = _kernel.product_params(class_ids=classes)
    params["actuator_tau"] = rng.uniform(0.0, 2.0, size=(1, N_X))
    for channel, class_id in enumerate(classes):
        p = int(class_id)
        params["K"][0, channel] = _log_uniform(rng, RANGES[p]["K"])
        if p == 0:
            T = _uniform(rng, RANGES[p]["T"])
            params["T"][0, channel] = T
            theta_max = min(RANGES[p]["theta"][1], 0.10 * T)
            params["theta"][0, channel] = _uniform(rng, (RANGES[p]["theta"][0], theta_max))
        elif p == 1:
            T = _uniform(rng, RANGES[p]["T"])
            params["T"][0, channel] = T
            theta_min = max(RANGES[p]["theta"][0], 1.5 * T)
            params["theta"][0, channel] = _uniform(rng, (theta_min, RANGES[p]["theta"][1]))
        elif p == 2:
            T1 = _uniform(rng, RANGES[p]["T1"])
            ratio = _uniform(rng, RANGES[p]["T2_ratio"])
            params["T1"][0, channel] = T1
            params["T2"][0, channel] = T1 * ratio
            params["theta"][0, channel] = _uniform(rng, (0.0, 0.20 * T1))
        else:
            params["wn"][0, channel] = _uniform(rng, RANGES[p]["wn"])
            params["zeta"][0, channel] = _uniform(rng, RANGES[p]["zeta"])
            params["theta"][0, channel] = _uniform(rng, RANGES[p]["theta"])
    validate_params(params)
    return params


def sample_profiles(rng, count):
    if int(count) != count or count < 1:
        raise ValueError("count must be a positive integer")
    profiles = [sample_profile(rng) for _ in range(int(count))]
    return {key: np.concatenate([profile[key] for profile in profiles], axis=0)
            for key in profiles[0]}


def sample_switch_profile(rng, source_params):
    """Draw changed gains/dynamics while preserving the channel-class layout."""
    validate_params(source_params)
    if np.asarray(source_params["K"]).shape[0] != 1:
        raise ValueError("switch target currently accepts exactly one source profile")
    return sample_profile(rng, class_ids=np.asarray(source_params["class_id"])[0])


def initial_state(params):
    validate_params(params)
    return _kernel.initial_state(params)


def advance(state, applied_input, disturbance, tick, params):
    return _kernel.advance(state, applied_input, disturbance, tick, params)


def outputs(state, applied_input, disturbance, tick, params):
    return _kernel.outputs(state, applied_input, disturbance, tick, params)


def apply_actuator(requested, previous_request):
    return _kernel.apply_actuator(requested, previous_request, u_max=U_MAX, du_max=DU_MAX)


def setpoint_profile(horizon, scenario):
    if int(horizon) != horizon or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if scenario not in {"S1", "S2", "S3", "S4", "S5"}:
        raise KeyError(scenario)
    reference = np.zeros((int(horizon), N_X), dtype=float)
    if scenario != "S4":
        if horizon > 20:
            reference[20:min(55, horizon)] = 0.50
        if horizon > 55:
            reference[55:min(90, horizon)] = -0.25
        if horizon > 90:
            reference[90:] = 0.25
    return reference


def disturbance_profile(scenario, horizon=160):
    if int(horizon) != horizon or horizon < 2:
        raise ValueError("horizon must be an integer >= 2")
    if scenario not in {"S1", "S2", "S3", "S4", "S5"}:
        raise KeyError(scenario)
    disturbance = np.zeros((int(horizon), N_X), dtype=float)
    if scenario == "S1":
        disturbance[min(40, horizon):, 0] = 0.25
    elif scenario == "S2" and horizon > 40:
        disturbance[40, 5] = 0.50
    elif scenario == "S3" and horizon > 40:
        end = min(60, horizon)
        disturbance[40:end, 7] = np.linspace(0.0, 0.30, end - 40, endpoint=False)
        if horizon > 60:
            disturbance[60:, 7] = 0.30
    return disturbance
