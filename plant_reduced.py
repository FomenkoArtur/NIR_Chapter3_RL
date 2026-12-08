"""Reduced, stable two-lag process model for the separate B3 study.

The full `plant_equations` twin remains the detailed Level-2 reference. This
module is a declared approximation: each normalized output is a cascade of two
stable first-order lags, with a delayed measurement and optional weak coupling.
Actuator saturation and slew limits are deliberately applied by the rollout
environment through `apply_actuator`, not hidden inside `advance`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

N_X = 8
N_S = 2 * N_X + 12 * N_X
N_HISTORY = 12
MAX_DELAY = 12.0
MAX_COUPLING_ROW_SUM = 0.30
DT_S = {"machine": 10.0, "furnace": 60.0, "quench": 3.0}
T_RAMP = 70.0
T_SWITCH = (70.0, 85.0)
T_QUENCH = 25.0
DEFAULT_SENSOR_STD = 0.01


def _is_torch(xp):
    return xp is not np


def _as_array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=float)


def _to_xp(xp, value, like=None):
    if xp is np:
        return np.asarray(value, dtype=float)
    return xp.as_tensor(value, dtype=like.dtype, device=like.device)


def _cat(xp, values, axis):
    return np.concatenate(values, axis=axis) if xp is np else xp.cat(values, dim=axis)


def _stack(xp, values, axis):
    return np.stack(values, axis=axis) if xp is np else xp.stack(values, dim=axis)


def _clip(xp, value, low, high):
    return np.clip(value, low, high) if xp is np else xp.clamp(value, low, high)


def _smoothstep(xp, value):
    value = _clip(xp, value, 0.0, 1.0)
    return value * value * (3.0 - 2.0 * value)


def load_identification(path):
    """Load a frozen output from `tools.identify_reduced_model` as a dict."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def product_params(name="nominal", B=1, xp=np, like=None, level=0,
                   identification=None, regime_tick=70):
    """Build batched model parameters, optionally from full-ODE step fits.

    The built-in `nominal` values are test/illustration defaults, not measured
    values. Product-specific parameters require an identification report.
    Level 0 disables cross-channel coupling; Level 1 uses the projected,
    diagonally-dominant coupling matrix from the identification report.
    """
    if int(B) != B or B < 1:
        raise ValueError("B must be a positive integer")
    if level not in (0, 1):
        raise ValueError("reduced model levels are 0 and 1; full ODE is Level 2")
    batch = int(B)
    if identification is None:
        if name != "nominal":
            raise ValueError("product-specific parameters require a full-ODE identification report")
        values = {
            "K": np.full(N_X, 1.0),
            "T1": np.full(N_X, 2.0),
            "T2": np.full(N_X, 8.0),
            "theta": np.full(N_X, 1.0),
            "control_polarity": np.ones(N_X),
            "coupling_projected": np.eye(N_X),
        }
    else:
        try:
            regime = identification["products"][name]["regimes"][str(int(regime_tick))]
        except (KeyError, TypeError) as error:
            raise ValueError(f"identification has no profile for {name!r} at tick {regime_tick}") from error
        channels = regime["channels"]
        if len(channels) != N_X:
            raise ValueError("identification report must contain one fit per output channel")
        values = {
            "K": np.asarray([abs(row["K"]) for row in channels], dtype=float),
            "T1": np.asarray([row["T1"] for row in channels], dtype=float),
            "T2": np.asarray([row["T2"] for row in channels], dtype=float),
            "theta": np.asarray([row["theta"] for row in channels], dtype=float),
            "control_polarity": np.asarray(regime["control_polarity"], dtype=float),
            "coupling_projected": np.asarray(regime["coupling_projected"], dtype=float),
        }
    coupling = values["coupling_projected"] if level == 1 else np.eye(N_X)
    raw = {
        "K": np.broadcast_to(values["K"], (batch, N_X)).copy(),
        "T1": np.broadcast_to(values["T1"], (batch, N_X)).copy(),
        "T2": np.broadcast_to(values["T2"], (batch, N_X)).copy(),
        "theta": np.broadcast_to(values["theta"], (batch, N_X)).copy(),
        "control_polarity": np.broadcast_to(values["control_polarity"], (batch, N_X)).copy(),
        "coupling": np.broadcast_to(coupling, (batch, N_X, N_X)).copy(),
        "sensor_std": np.full((batch, N_X), DEFAULT_SENSOR_STD),
        "sensor_ar": np.full((batch, N_X), 0.35),
        "sensor_bias": np.zeros((batch, N_X)),
        "sensor_quantization": np.zeros((batch, N_X)),
    }
    params = {key: _to_xp(xp, value, like) for key, value in raw.items()}
    validate_params(params)
    return params


def validate_params(P):
    required = ("K", "T1", "T2", "theta", "control_polarity", "coupling")
    if not isinstance(P, dict) or any(key not in P for key in required):
        raise ValueError("parameters must contain K, T1, T2, theta, control_polarity, and coupling")
    arrays = {key: _as_array(P[key]) for key in required}
    K = arrays["K"]
    if K.ndim != 2 or K.shape[1] != N_X:
        raise ValueError(f"K must have shape (B, {N_X})")
    batch = K.shape[0]
    for key in ("T1", "T2", "theta", "control_polarity"):
        if arrays[key].shape != (batch, N_X):
            raise ValueError(f"{key} must have shape (B, {N_X})")
    if arrays["coupling"].shape != (batch, N_X, N_X):
        raise ValueError(f"coupling must have shape (B, {N_X}, {N_X})")
    for key, shape in (("sensor_std", (batch, N_X)), ("sensor_ar", (batch, N_X)),
                       ("sensor_bias", (batch, N_X)), ("sensor_quantization", (batch, N_X))):
        if key in P:
            optional = _as_array(P[key])
            if optional.shape != shape or not np.isfinite(optional).all():
                raise ValueError(f"{key} must be finite with shape {shape}")
    for key, value in arrays.items():
        if not np.isfinite(value).all():
            raise ValueError(f"{key} must contain only finite values")
    if np.any(K <= 0.0) or np.any(arrays["T1"] <= 0.0) or np.any(arrays["T2"] <= 0.0):
        raise ValueError("K, T1, and T2 must be strictly positive")
    if np.any(arrays["theta"] < 0.0) or np.any(arrays["theta"] > MAX_DELAY):
        raise ValueError(f"theta must be in [0, {MAX_DELAY}] ticks")
    if not np.all(np.isin(arrays["control_polarity"], (-1.0, 1.0))):
        raise ValueError("control_polarity values must be -1 or +1")
    coupling = arrays["coupling"]
    if not np.allclose(np.diagonal(coupling, axis1=1, axis2=2), 1.0, rtol=0.0, atol=1e-10):
        raise ValueError("coupling diagonal must equal 1")
    offdiag = coupling.copy()
    indices = np.arange(N_X)
    offdiag[:, indices, indices] = 0.0
    if np.any(np.abs(offdiag) > MAX_COUPLING_ROW_SUM + 1e-10):
        raise ValueError("individual off-diagonal coupling exceeds 0.30")
    if np.any(np.abs(offdiag).sum(axis=2) > MAX_COUPLING_ROW_SUM + 1e-10):
        raise ValueError("off-diagonal coupling must be diagonally dominant with row sum <= 0.30")
    if "sensor_std" in P and np.any(_as_array(P["sensor_std"]) < 0.0):
        raise ValueError("sensor_std must be nonnegative")
    if "sensor_ar" in P and np.any(np.abs(_as_array(P["sensor_ar"])) >= 1.0):
        raise ValueError("sensor_ar magnitude must be below one")
    if "sensor_quantization" in P and np.any(_as_array(P["sensor_quantization"]) < 0.0):
        raise ValueError("sensor_quantization must be nonnegative")
    return True


def randomize(P, rng, strength=1.0, ranges=None):
    """Sample positive dynamic parameters within fixed, explicit ranges."""
    if not np.isfinite(strength) or strength < 0.0:
        raise ValueError("strength must be finite and nonnegative")
    out = {key: value.copy() for key, value in P.items()}
    defaults = {"K": (0.7, 1.45), "T1": (0.7, 1.45), "T2": (0.7, 1.45)}
    bounds = defaults | (ranges or {})
    for key in ("K", "T1", "T2"):
        lo, hi = bounds[key]
        lo, hi = float(lo) ** strength, float(hi) ** strength
        if lo <= 0.0 or hi < lo:
            raise ValueError(f"invalid positive multiplier range for {key}")
        value = out[key]
        shape = _as_array(value).shape
        factors = np.exp(rng.uniform(np.log(lo), np.log(hi), shape))
        out[key] = value * value.new_tensor(factors) if hasattr(value, "detach") else value * factors
    if "theta" in (ranges or {}):
        lo, hi = ranges["theta"]
        theta = rng.uniform(float(lo), float(hi), _as_array(out["theta"]).shape)
        if hasattr(out["theta"], "detach"):
            out["theta"] = out["theta"].new_tensor(theta)
        else:
            out["theta"] = theta
    validate_params(out)
    return out


def schedule(t, P, xp=np):
    """Normalized, time-varying reference schedule with machining/thermal phases."""
    batch = P["K"].shape[0]
    like = P["K"]
    if xp is np:
        scalar = lambda value: np.full(batch, value, dtype=float)
    else:
        scalar = lambda value: xp.full((batch,), value, dtype=like.dtype, device=like.device)
    turning = _smoothstep(xp, scalar((t - T_SWITCH[0] + 3.0) / 6.0))
    milling = _smoothstep(xp, scalar((t - T_SWITCH[1] + 3.0) / 6.0))
    heating = _smoothstep(xp, scalar(t / T_RAMP))
    quench = _smoothstep(xp, scalar((t - T_QUENCH) / 18.0))
    values = [0.12 * turning, 0.06 * turning, 0.04 * turning,
              0.10 * milling, 0.05 * milling, 0.04 * milling,
              0.55 * heating, 0.30 * quench]
    return _stack(xp, values, 1)


def initial_state(P, xp=np):
    """Return the two process lag states and measurement-delay history."""
    validate_params(P)
    batch = P["K"].shape[0]
    if xp is np:
        return np.zeros((batch, N_S), dtype=float)
    return xp.zeros((batch, N_S), dtype=P["K"].dtype, device=P["K"].device)


def outputs(S, u, d, t, P, xp=np):
    """Return delayed measurements in normalized output coordinates, shape (B, 8)."""
    if S.ndim != 2 or S.shape[1] != N_S:
        raise ValueError(f"S must have shape (B, {N_S})")
    y2 = S[:, N_X:2 * N_X]
    history = S[:, 2 * N_X:].reshape(S.shape[0], N_HISTORY, N_X)
    candidates = _cat(xp, [y2[:, None, :], history], 1)
    if xp is np:
        theta = np.asarray(P["theta"], dtype=float)
        lower = np.floor(theta).astype(np.int64)
        upper = np.minimum(lower + 1, int(MAX_DELAY))
        fraction = theta - lower
        y_lower = np.take_along_axis(candidates, lower[:, None, :], axis=1)[:, 0, :]
        y_upper = np.take_along_axis(candidates, upper[:, None, :], axis=1)[:, 0, :]
    else:
        theta = P["theta"]
        lower = xp.floor(theta).to(dtype=xp.long)
        upper = xp.clamp(lower + 1, max=int(MAX_DELAY))
        fraction = theta - lower.to(dtype=theta.dtype)
        y_lower = xp.gather(candidates, 1, lower.unsqueeze(1)).squeeze(1)
        y_upper = xp.gather(candidates, 1, upper.unsqueeze(1)).squeeze(1)
    return (1.0 - fraction) * y_lower + fraction * y_upper


def advance(S, u, d, t, P, xp=np):
    """Advance one sample; actuator bounds belong to the environment, not this plant."""
    if S.ndim != 2 or S.shape[1] != N_S:
        raise ValueError(f"S must have shape (B, {N_S})")
    expected = (S.shape[0], N_X)
    if tuple(u.shape) != expected or tuple(d.shape) != expected:
        raise ValueError(f"u and d must have shape {expected}")
    if P["K"].shape[0] != S.shape[0]:
        raise ValueError("state and parameter batch sizes must match")
    x1, x2 = S[:, :N_X], S[:, N_X:2 * N_X]
    history = S[:, 2 * N_X:].reshape(S.shape[0], N_HISTORY, N_X)
    if xp is np:
        a1 = np.exp(-1.0 / np.asarray(P["T1"], dtype=float))
        a2 = np.exp(-1.0 / np.asarray(P["T2"], dtype=float))
        coupling, gain, polarity = P["coupling"], P["K"], P["control_polarity"]
    else:
        a1 = xp.exp(-1.0 / P["T1"])
        a2 = xp.exp(-1.0 / P["T2"])
        coupling, gain, polarity = P["coupling"], P["K"], P["control_polarity"]
    coupled_control = xp.einsum("bij,bj->bi", coupling, polarity * u)
    target = schedule(t, P, xp) + gain * (d - coupled_control)
    next_x1 = a1 * x1 + (1.0 - a1) * target
    next_x2 = a2 * x2 + (1.0 - a2) * next_x1
    next_history = _cat(xp, [x2[:, None, :], history[:, :-1]], 1)
    return _cat(xp, [next_x1, next_x2, next_history.reshape(S.shape[0], -1)], 1)


def band(x_star, xp=np):
    """Unit-width normalized control band for every output/tick."""
    if xp is np:
        return np.ones_like(x_star)
    return xp.ones_like(x_star)


def nominal_program(P, T, xp=np, states=False, reference_offsets=None):
    """Simulate the changing nominal reference; optionally return states by tick."""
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
    x_star = _stack(xp, outputs_by_tick, 1)
    if not states:
        return x_star
    return x_star, _stack(xp, states_by_tick, 1)


def apply_actuator(requested, previous, u_max=1.0, du_max=0.25):
    """Environment-side amplitude and slew limiter; not part of plant dynamics."""
    requested, previous = np.asarray(requested, dtype=float), np.asarray(previous, dtype=float)
    if requested.shape != previous.shape or not np.isfinite(requested).all() or not np.isfinite(previous).all():
        raise ValueError("requested and previous commands must be finite and have equal shapes")
    if not np.isfinite(u_max) or u_max <= 0.0 or not np.isfinite(du_max) or du_max <= 0.0:
        raise ValueError("actuator limits must be finite and positive")
    bounded = np.clip(requested, -u_max, u_max)
    return previous + np.clip(bounded - previous, -du_max, du_max)


def scenario_profile(name, T, t0=40, scale=1.0, ramp_len=30, pulse_len=2):
    """Return a limited normalized-equivalent disturbance profile S1--S5."""
    if name not in {"S1", "S2", "S3", "S4", "S5"}:
        raise KeyError(name)
    if int(T) != T or T < 2 or int(t0) != t0 or not 0 <= t0 < T:
        raise ValueError("T and disturbance onset are outside valid bounds")
    if not np.isfinite(scale) or scale < 0.0 or ramp_len < 1 or pulse_len < 1:
        raise ValueError("scale and durations must be finite and valid")
    result = np.zeros((int(T), N_X), dtype=float)
    elapsed = np.arange(int(T), dtype=float) - int(t0)
    if name == "S1":
        result[:, 0] = 0.35 * float(scale) * np.clip(elapsed / ramp_len, 0.0, 1.0)
    elif name == "S2":
        result[:, 5] = 0.45 * float(scale) * ((elapsed >= 0.0) & (elapsed < pulse_len))
    elif name == "S3":
        result[:, 7] = 0.30 * float(scale) * (elapsed >= 0.0)
    elif name == "S5":
        result[:, 6] = 0.25 * float(scale) * (elapsed >= 0.0)
    return result


def linearize(P, t, S_star=None, h_t=None, eps=1e-6):
    """Finite-difference discrete (A, B, C) local model, matching the full-ODE API."""
    validate_params(P)
    if P["K"].shape[0] != 1:
        raise ValueError("linearize supports a single profile (B=1)")
    if S_star is None:
        S_star = initial_state(P)[0]
    S_star = np.asarray(S_star, dtype=float)
    h_t = np.ones(N_X) if h_t is None else np.asarray(h_t, dtype=float)
    if S_star.shape != (N_S,) or h_t.shape != (N_X,) or np.any(h_t <= 0.0):
        raise ValueError("S_star and h_t have invalid shapes or values")
    base = S_star[None, :]
    zero = np.zeros((1, N_X))
    A = np.empty((N_S, N_S), dtype=float)
    C = np.empty((N_X, N_S), dtype=float)
    for index in range(N_S):
        delta = np.zeros_like(base)
        delta[0, index] = eps * max(1.0, abs(S_star[index]))
        scale = delta[0, index]
        A[:, index] = ((advance(base + delta, zero, zero, t, P) -
                        advance(base - delta, zero, zero, t, P))[0] / (2.0 * scale))
        C[:, index] = ((outputs(base + delta, zero, zero, t, P) -
                        outputs(base - delta, zero, zero, t, P))[0] / (2.0 * scale * h_t))
    Bm = np.empty((N_S, N_X), dtype=float)
    for index in range(N_X):
        delta = np.zeros_like(zero)
        delta[0, index] = eps
        Bm[:, index] = ((advance(base, zero + delta, zero, t, P) -
                         advance(base, zero - delta, zero, t, P))[0] / (2.0 * eps))
    return A, Bm, C


# B4 is a separately preregistered family; keep the B3 API and parameter schema intact.
from plant_reduced_b4 import (  # noqa: E402
    CLASS_BY_OUTPUT as B4_CLASS_BY_OUTPUT,
    CLASS_NAMES as B4_CLASS_NAMES,
    DESIGN_RANGES as B4_DESIGN_RANGES,
    DU_MAX as B4_DU_MAX,
    MAX_COUPLING_ROW_SUM as B4_MAX_COUPLING_ROW_SUM,
    MAX_DELAY as B4_MAX_DELAY,
    N_S as B4_N_S,
    SENSOR_STD as B4_SENSOR_STD,
    U_MAX as B4_U_MAX,
    advance as b4_advance,
    apply_actuator as b4_apply_actuator,
    band as b4_band,
    initial_state as b4_initial_state,
    linearize as b4_linearize,
    nominal_program as b4_nominal_program,
    outputs as b4_outputs,
    product_params as b4_product_params,
    sample_profile as b4_sample_profile,
    sample_profiles as b4_sample_profiles,
    scenario_profile as b4_scenario_profile,
    setpoint_profile as b4_setpoint_profile,
    validate_params as b4_validate_params,
)
