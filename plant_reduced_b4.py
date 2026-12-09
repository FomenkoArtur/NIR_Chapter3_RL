"""Heterogeneous stable reduced plants for the separately preregistered B4 study.

This module intentionally leaves the B3 two-lag model untouched. It exposes the
same parameter/state/step concepts while adding four distinct per-channel
families: two first-order lag classes, a two-lag cascade, and a damped oscillator.
All dynamics are stable by construction; fractional sensor/transport delay and
cross-channel input coupling are represented explicitly in the state/parameters.
"""

from __future__ import annotations

import numpy as np

N_X = 8
CLASS_NAMES = ("A_lag", "B_delay", "C_two_lag", "D_oscillatory")
CLASS_BY_OUTPUT = (1, 2, 3, 1, 2, 3, 0, 0)
MAX_DELAY = 128.0
N_HISTORY = int(MAX_DELAY)
N_S = 2 * N_X + N_HISTORY * N_X
MAX_COUPLING_ROW_SUM = 0.30
U_MAX = 1.0
DU_MAX = 0.25
SENSOR_STD = 0.01

DESIGN_RANGES = {
    0: {"K": (0.5, 3.0), "T": (8.0, 40.0), "theta": (0.5, 2.0)},
    1: {"K": (0.5, 2.0), "T": (1.0, 4.0), "theta": (2.0, 6.0)},
    2: {"K": (0.5, 2.0), "T1": (2.0, 12.0), "T2_ratio": (1.0, 5.0), "theta": (1.0, 3.0)},
    3: {"K": (0.5, 2.0), "wn": (0.2, 0.8), "zeta": (0.15, 0.6), "theta": (0.5, 2.0)},
}


def _to_numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _cat(xp, values, axis):
    return np.concatenate(values, axis=axis) if xp is np else xp.cat(values, dim=axis)


def _stack(xp, values, axis):
    return np.stack(values, axis=axis) if xp is np else xp.stack(values, dim=axis)


def _as_backend(xp, value, like=None, integer=False):
    if xp is np:
        return np.asarray(value, dtype=np.int64 if integer else float)
    if like is None:
        raise ValueError("a reference tensor is required for a Torch parameter batch")
    dtype = xp.long if integer else like.dtype
    return xp.as_tensor(value, dtype=dtype, device=like.device)


def _nominal_values(class_ids):
    batch = class_ids.shape[0]
    values = {key: np.ones((batch, N_X), dtype=float)
              for key in ("K", "T", "T1", "T2", "theta", "wn", "zeta", "control_polarity")}
    values["class_id"] = np.asarray(class_ids, dtype=np.int64).copy()
    values["coupling"] = np.broadcast_to(np.eye(N_X), (batch, N_X, N_X)).copy()
    values["K"][:] = 1.0
    values["T"][:] = 8.0
    values["T1"][:] = 2.0
    values["T2"][:] = 8.0
    values["theta"][:] = 1.0
    values["wn"][:] = 0.5
    values["zeta"][:] = 0.35
    values["control_polarity"][:] = 1.0
    for batch_index in range(batch):
        for channel, class_id in enumerate(class_ids[batch_index]):
            if class_id == 0:
                values["K"][batch_index, channel] = np.sqrt(0.5 * 3.0)
                values["T"][batch_index, channel] = np.sqrt(8.0 * 40.0)
                values["theta"][batch_index, channel] = 1.25
            elif class_id == 1:
                values["K"][batch_index, channel] = 1.0
                values["T"][batch_index, channel] = 2.5
                values["theta"][batch_index, channel] = 4.0
            elif class_id == 2:
                values["K"][batch_index, channel] = 1.0
                values["T1"][batch_index, channel] = np.sqrt(2.0 * 12.0)
                values["T2"][batch_index, channel] = values["T1"][batch_index, channel] * np.sqrt(5.0)
                values["theta"][batch_index, channel] = 2.0
            else:
                values["K"][batch_index, channel] = 1.0
                values["wn"][batch_index, channel] = 0.5
                values["zeta"][batch_index, channel] = 0.35
                values["theta"][batch_index, channel] = 1.25
    return values


def product_params(name="nominal", B=1, xp=np, like=None, level=0, class_ids=None):
    """Return a deterministic nominal profile batch; use ``sample_profiles`` for draws."""
    if name != "nominal":
        raise ValueError("B4 product parameters are synthetic; use sample_profiles for named draws")
    if int(B) != B or B < 1:
        raise ValueError("B must be a positive integer")
    if level not in (0, 1):
        raise ValueError("B4 reduced levels are 0 and 1; full ODE is Level 2")
    if class_ids is None:
        class_ids = np.tile(np.asarray(CLASS_BY_OUTPUT, dtype=np.int64), (int(B), 1))
    else:
        class_ids = np.asarray(class_ids, dtype=np.int64)
        if class_ids.shape == (N_X,):
            class_ids = np.broadcast_to(class_ids, (int(B), N_X)).copy()
        if class_ids.shape != (int(B), N_X):
            raise ValueError(f"class_ids must have shape ({int(B)}, {N_X})")
    values = _nominal_values(class_ids)
    if level == 1:
        raise ValueError("Level 1 coupling must be generated from a seeded profile; use sample_profiles")
    result = {key: _as_backend(xp, value, like, integer=(key == "class_id"))
              for key, value in values.items()}
    validate_params(result)
    return result


def _log_uniform(rng, limits):
    low, high = limits
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def _random_coupling(rng):
    matrix = np.eye(N_X, dtype=float)
    for row in range(N_X):
        columns = np.delete(np.arange(N_X), row)
        total = rng.uniform(0.0, MAX_COUPLING_ROW_SUM)
        magnitudes = rng.dirichlet(np.ones(N_X - 1)) * total
        signs = rng.choice((-1.0, 1.0), size=N_X - 1)
        matrix[row, columns] = magnitudes * signs
    return matrix


def sample_profile(rng, level=0, ranges=None):
    """Sample one eight-channel object with two channels from each class."""
    if level not in (0, 1):
        raise ValueError("B4 profile levels are 0 and 1; Level 2 is the full ODE")
    class_ids = np.repeat(np.arange(4, dtype=np.int64), 2)
    rng.shuffle(class_ids)
    values = _nominal_values(class_ids[None, :])
    selected_ranges = DESIGN_RANGES if ranges is None else ranges
    for channel, class_id in enumerate(class_ids):
        spec = selected_ranges[int(class_id)]
        values["K"][0, channel] = _log_uniform(rng, spec["K"])
        values["theta"][0, channel] = rng.uniform(*spec["theta"])
        if class_id in (0, 1):
            values["T"][0, channel] = _log_uniform(rng, spec["T"])
        elif class_id == 2:
            values["T1"][0, channel] = _log_uniform(rng, spec["T1"])
            values["T2"][0, channel] = values["T1"][0, channel] * rng.uniform(*spec["T2_ratio"])
        else:
            values["wn"][0, channel] = _log_uniform(rng, spec["wn"])
            values["zeta"][0, channel] = rng.uniform(*spec["zeta"])
    if level == 1:
        values["coupling"][0] = _random_coupling(rng)
    validate_params(values)
    return values


def sample_profiles(rng, count, level=0, ranges=None):
    """Sample independent profiles; each profile is its own statistical cluster."""
    if int(count) != count or count < 1:
        raise ValueError("count must be a positive integer")
    profiles = [sample_profile(rng, level=level, ranges=ranges) for _ in range(int(count))]
    return {key: np.concatenate([profile[key] for profile in profiles], axis=0)
            for key in profiles[0]}


def validate_params(P):
    """Validate finite parameters, stable-family bounds, and coupling constraints."""
    required = ("class_id", "K", "T", "T1", "T2", "theta", "wn", "zeta",
                "control_polarity", "coupling")
    missing = [key for key in required if key not in P]
    if missing:
        raise ValueError(f"missing B4 plant parameters: {missing}")
    values = {key: _to_numpy(P[key]) for key in required}
    class_ids = values["class_id"]
    if class_ids.ndim != 2 or class_ids.shape[1] != N_X:
        raise ValueError(f"class_id must have shape (B, {N_X})")
    batch = class_ids.shape[0]
    for key in required[1:-1]:
        if values[key].shape != (batch, N_X):
            raise ValueError(f"{key} must have shape ({batch}, {N_X})")
        if not np.isfinite(values[key]).all():
            raise ValueError(f"{key} must contain only finite values")
    if not np.isfinite(class_ids).all() or np.any(class_ids != np.floor(class_ids)):
        raise ValueError("class_id must contain integer class labels")
    if np.any((class_ids < 0) | (class_ids > 3)):
        raise ValueError("class_id values must be in [0, 3]")
    for key in ("K", "T", "T1", "T2", "wn"):
        if np.any(values[key] <= 0.0):
            raise ValueError(f"{key} must be positive")
    if np.any((values["zeta"] <= 0.0) | (values["zeta"] >= 1.0)):
        raise ValueError("zeta must be strictly between 0 and 1 for damped oscillators")
    if np.any(values["theta"] < 0.0) or np.any(values["theta"] > MAX_DELAY):
        raise ValueError(f"theta must be in [0, {MAX_DELAY:g}] ticks")
    if not np.all(np.isin(values["control_polarity"], (-1.0, 1.0))):
        raise ValueError("control_polarity must contain only -1 or +1")
    coupling = values["coupling"]
    if coupling.shape != (batch, N_X, N_X) or not np.isfinite(coupling).all():
        raise ValueError(f"coupling must have finite shape ({batch}, {N_X}, {N_X})")
    if not np.allclose(np.diagonal(coupling, axis1=1, axis2=2), 1.0, atol=1e-10):
        raise ValueError("coupling diagonal must equal one")
    off_diagonal = coupling.copy()
    diagonal = np.arange(N_X)
    off_diagonal[:, diagonal, diagonal] = 0.0
    row_sums = np.sum(np.abs(off_diagonal), axis=2)
    if np.any(row_sums > MAX_COUPLING_ROW_SUM + 1e-10):
        raise ValueError(f"off-diagonal coupling row sums must be <= {MAX_COUPLING_ROW_SUM:.2f}")
    return True


def initial_state(P, xp=np):
    """Return zero deviations and a newest-first output history for fractional delay."""
    validate_params(P)
    batch = P["K"].shape[0]
    if xp is np:
        return np.zeros((batch, N_S), dtype=float)
    return xp.zeros((batch, N_S), dtype=P["K"].dtype, device=P["K"].device)


def _current_output(S, P, xp):
    q, second = S[:, :N_X], S[:, N_X:2 * N_X]
    classes = P["class_id"]
    return xp.where(classes == 2, second, q)


def outputs(S, u, d, t, P, xp=np):
    """Return delayed normalized outputs at the current tick, shape ``(B, 8)``."""
    if S.ndim != 2 or S.shape[1] != N_S:
        raise ValueError(f"S must have shape (B, {N_S})")
    expected = (S.shape[0], N_X)
    if tuple(u.shape) != expected or tuple(d.shape) != expected:
        raise ValueError(f"u and d must have shape {expected}")
    if P["K"].shape[0] != S.shape[0]:
        raise ValueError("state and parameter batch sizes must match")
    current = _current_output(S, P, xp)
    history = S[:, 2 * N_X:].reshape(S.shape[0], N_HISTORY, N_X)
    candidates = _cat(xp, [current[:, None, :], history], axis=1)
    theta = P["theta"]
    if xp is np:
        lower = np.floor(theta).astype(np.int64)
        upper = np.minimum(lower + 1, int(MAX_DELAY))
        fraction = theta - lower
        y_lower = np.take_along_axis(candidates, lower[:, None, :], axis=1)[:, 0, :]
        y_upper = np.take_along_axis(candidates, upper[:, None, :], axis=1)[:, 0, :]
    else:
        lower = xp.floor(theta).to(dtype=xp.long)
        upper = xp.clamp(lower + 1, max=int(MAX_DELAY))
        fraction = theta - lower.to(dtype=theta.dtype)
        y_lower = xp.gather(candidates, 1, lower.unsqueeze(1)).squeeze(1)
        y_upper = xp.gather(candidates, 1, upper.unsqueeze(1)).squeeze(1)
    return (1.0 - fraction) * y_lower + fraction * y_upper


def _oscillator_step(q, velocity, target, wn, zeta):
    """One fixed-size RK4 step for the stable continuous second-order mode."""
    def derivative(position, speed):
        return speed, -(wn * wn) * position - 2.0 * zeta * wn * speed + (wn * wn) * target

    k1_q, k1_v = derivative(q, velocity)
    k2_q, k2_v = derivative(q + 0.5 * k1_q, velocity + 0.5 * k1_v)
    k3_q, k3_v = derivative(q + 0.5 * k2_q, velocity + 0.5 * k2_v)
    k4_q, k4_v = derivative(q + k3_q, velocity + k3_v)
    q_next = q + (k1_q + 2.0 * k2_q + 2.0 * k3_q + k4_q) / 6.0
    v_next = velocity + (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v) / 6.0
    return q_next, v_next


def advance(S, u, d, t, P, xp=np):
    """Advance one sample; magnitude and slew limits belong to the environment."""
    if S.ndim != 2 or S.shape[1] != N_S:
        raise ValueError(f"S must have shape (B, {N_S})")
    expected = (S.shape[0], N_X)
    if tuple(u.shape) != expected or tuple(d.shape) != expected:
        raise ValueError(f"u and d must have shape {expected}")
    if P["K"].shape[0] != S.shape[0]:
        raise ValueError("state and parameter batch sizes must match")
    q, second = S[:, :N_X], S[:, N_X:2 * N_X]
    history = S[:, 2 * N_X:].reshape(S.shape[0], N_HISTORY, N_X)
    coupling = P["coupling"]
    control = xp.einsum("bij,bj->bi", coupling, P["control_polarity"] * u)
    target = P["K"] * (d - control)
    class_id = P["class_id"]

    first_order_alpha = xp.exp(-1.0 / P["T"])
    q_ab = first_order_alpha * q + (1.0 - first_order_alpha) * target
    r_ab = q_ab

    alpha_1 = xp.exp(-1.0 / P["T1"])
    alpha_2 = xp.exp(-1.0 / P["T2"])
    q_c = alpha_1 * q + (1.0 - alpha_1) * target
    r_c = alpha_2 * second + (1.0 - alpha_2) * q_c

    q_d, v_d = _oscillator_step(q, second, target, P["wn"], P["zeta"])
    is_c = class_id == 2
    is_d = class_id == 3
    q_next = xp.where(is_c, q_c, xp.where(is_d, q_d, q_ab))
    second_next = xp.where(is_c, r_c, xp.where(is_d, v_d, r_ab))

    current = _current_output(S, P, xp)
    next_history = _cat(xp, [current[:, None, :], history[:, :-1, :]], axis=1)
    return _cat(xp, [q_next, second_next, next_history.reshape(S.shape[0], -1)], axis=1)


def nominal_program(P, T, xp=np, states=False, reference_offsets=None):
    """Return zero-input response and optional states; offsets are external setpoints."""
    if int(T) != T or T < 1:
        raise ValueError("T must be a positive integer")
    state = initial_state(P, xp)
    if reference_offsets is not None and tuple(reference_offsets.shape) != (state.shape[0], int(T), N_X):
        raise ValueError(f"reference_offsets must have shape ({state.shape[0]}, {int(T)}, {N_X})")
    if xp is np:
        zero = np.zeros((state.shape[0], N_X), dtype=float)
    else:
        zero = xp.zeros((state.shape[0], N_X), dtype=P["K"].dtype, device=P["K"].device)
    outputs_by_tick, states_by_tick = [], []
    for tick in range(int(T)):
        value = outputs(state, zero, zero, float(tick), P, xp)
        if reference_offsets is not None:
            value = value + reference_offsets[:, tick]
        outputs_by_tick.append(value)
        states_by_tick.append(state)
        state = advance(state, zero, zero, float(tick), P, xp)
    program = _stack(xp, outputs_by_tick, axis=1)
    if not states:
        return program
    return program, _stack(xp, states_by_tick, axis=1)


def band(x_star, xp=np):
    """Unit-width normalized band for every output and tick."""
    return np.ones_like(x_star) if xp is np else xp.ones_like(x_star)


def apply_actuator(requested, previous, u_max=U_MAX, du_max=DU_MAX):
    """Apply magnitude and slew bounds outside the process model."""
    requested = np.asarray(requested, dtype=float)
    previous = np.asarray(previous, dtype=float)
    if requested.shape != previous.shape or not np.isfinite(requested).all() or not np.isfinite(previous).all():
        raise ValueError("requested and previous commands must be finite and have equal shapes")
    if not np.isfinite(u_max) or u_max <= 0.0 or not np.isfinite(du_max) or du_max <= 0.0:
        raise ValueError("actuator limits must be finite and positive")
    if np.any(np.abs(previous) > u_max):
        raise ValueError("previous command must already satisfy the magnitude limit")
    bounded = np.clip(requested, -u_max, u_max)
    return previous + np.clip(bounded - previous, -du_max, du_max)


def setpoint_profile(T, N=N_X):
    """Registered deterministic reference: 0, +0.15, -0.15, +0.10 at ticks 20/55/90."""
    if int(T) != T or T < 1 or N != N_X:
        raise ValueError("T must be a positive integer and N must equal eight")
    reference = np.zeros((int(T), N_X), dtype=float)
    if T > 20:
        reference[20:min(55, T)] = 0.15
    if T > 55:
        reference[55:min(90, T)] = -0.15
    if T > 90:
        reference[90:] = 0.10
    return reference


def scenario_profile(name, T, t0=40, scale=1.0, ramp_len=30, pulse_len=2):
    """Return bounded normalized disturbance profiles S1--S5."""
    if name not in {"S1", "S2", "S3", "S4", "S5"}:
        raise KeyError(name)
    if int(T) != T or T < 2 or int(t0) != t0 or not 0 <= t0 < T:
        raise ValueError("T and disturbance onset are outside valid bounds")
    if not np.isfinite(scale) or scale < 0.0 or int(ramp_len) != ramp_len or ramp_len < 1:
        raise ValueError("scale and ramp_len must be finite and valid")
    if int(pulse_len) != pulse_len or pulse_len < 1:
        raise ValueError("pulse_len must be a positive integer")
    result = np.zeros((int(T), N_X), dtype=float)
    elapsed = np.arange(int(T), dtype=float) - int(t0)
    if name == "S1":
        result[:, 0] = 0.35 * scale * np.clip(elapsed / ramp_len, 0.0, 1.0)
    elif name == "S2":
        result[:, 5] = 0.45 * scale * ((elapsed >= 0.0) & (elapsed < pulse_len))
    elif name == "S3":
        result[:, 7] = 0.30 * scale * (elapsed >= 0.0)
    elif name == "S5":
        result[:, 6] = 0.25 * scale * (elapsed >= 0.0)
    return result


def linearize(P, t, S_star=None, h_t=None, eps=1e-6):
    """Finite-difference discrete ``(A,B,C)`` linearization for one profile."""
    validate_params(P)
    if P["K"].shape[0] != 1:
        raise ValueError("linearize supports a single profile (B=1)")
    if S_star is None:
        S_star = initial_state(P)[0]
    S_star = np.asarray(S_star, dtype=float)
    h_t = np.ones(N_X, dtype=float) if h_t is None else np.asarray(h_t, dtype=float)
    if S_star.shape != (N_S,) or h_t.shape != (N_X,) or np.any(h_t <= 0.0):
        raise ValueError("S_star and h_t have invalid shapes or values")
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError("eps must be finite and positive")
    zero = np.zeros((1, N_X), dtype=float)
    base = S_star[None, :]
    A = np.empty((N_S, N_S), dtype=float)
    C = np.empty((N_X, N_S), dtype=float)
    for column in range(N_S):
        perturbation = np.zeros_like(base)
        perturbation[0, column] = eps * max(1.0, abs(S_star[column]))
        scale = perturbation[0, column]
        A[:, column] = ((advance(base + perturbation, zero, zero, t, P) -
                         advance(base - perturbation, zero, zero, t, P))[0] / (2.0 * scale))
        C[:, column] = ((outputs(base + perturbation, zero, zero, t, P) -
                         outputs(base - perturbation, zero, zero, t, P))[0] / (2.0 * scale * h_t))
    B = np.empty((N_S, N_X), dtype=float)
    for column in range(N_X):
        perturbation = np.zeros_like(zero)
        perturbation[0, column] = eps
        B[:, column] = ((advance(base, zero + perturbation, zero, t, P) -
                         advance(base, zero - perturbation, zero, t, P))[0] / (2.0 * eps))
    return A, B, C


__all__ = ["CLASS_BY_OUTPUT", "CLASS_NAMES", "DESIGN_RANGES", "DU_MAX", "MAX_COUPLING_ROW_SUM",
           "MAX_DELAY", "N_HISTORY", "N_S", "N_X", "SENSOR_STD", "U_MAX", "advance",
           "apply_actuator", "band", "initial_state", "linearize", "nominal_program", "outputs",
           "product_params", "sample_profile", "sample_profiles", "scenario_profile",
           "setpoint_profile", "validate_params"]