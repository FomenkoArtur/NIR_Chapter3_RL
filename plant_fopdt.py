"""Batched discrete FOPDT family used by the H4 scale-transfer experiment.

Outputs are normalized deviations from the reference trajectory. Positive
control reduces positive deviation. The API intentionally mirrors the
stateless parts of :mod:`plant_equations`; transport delay and actuator lag
are included in the explicit state so NumPy and Torch follow the same path.
"""

import numpy as np

N_X = 8
N_CHANNELS = N_X
MAX_DELAY = 3
N_HISTORY = MAX_DELAY
N_S = 2 * N_X + N_HISTORY * N_X
BASE_GAIN = 1.0
BASE_TAU = 8.0
BASE_THETA = 1.0
LEVELS = (0, 1, 2)
FAMILY_GAIN_RANGE = (0.3, 3.0)
FAMILY_TAU_RANGE = (0.5, 2.0)
FAMILY_THETA_RATIO_RANGE = (0.5, 3.0)
TRAIN_GAIN_TAU_RANGE = FAMILY_GAIN_RANGE
VALIDATION_EXTRAPOLATION_RANGE = (2.0, 3.0)
TRAIN_MAX_COUPLING_ROW_SUM = 0.10
VALIDATION_MAX_COUPLING_ROW_SUM = 0.10
DEVELOPMENT_MAX_COUPLING_ROW_SUM = 0.20
TRAIN_MAX_ACTUATOR_LAG = 1.5


def _is_torch(xp):
    return xp is not np


def _array(xp, value, like=None):
    if xp is np:
        return np.asarray(value, dtype=float)
    return xp.as_tensor(value, dtype=like.dtype, device=like.device)


def _concatenate(xp, values, axis):
    return np.concatenate(values, axis=axis) if xp is np else xp.cat(values, dim=axis)


def _zeros(xp, shape, like=None):
    if xp is np:
        return np.zeros(shape, dtype=float)
    return xp.zeros(shape, dtype=like.dtype, device=like.device)


def _full(xp, shape, value, like=None):
    if xp is np:
        return np.full(shape, value, dtype=float)
    return xp.full(shape, value, dtype=like.dtype, device=like.device)


def _eye_batch(xp, batch, like=None):
    if xp is np:
        return np.broadcast_to(np.eye(N_X), (batch, N_X, N_X)).copy()
    eye = xp.eye(N_X, dtype=like.dtype, device=like.device)
    return eye.unsqueeze(0).expand(batch, -1, -1).clone()


def product_params(name='nominal', B=1, xp=np, like=None):
    """Return a nominal FOPDT profile with shape ``(B, 8)`` parameters.

    Named profiles are deterministic design examples, not measured machine
    specifications. Random families should be generated with
    :func:`sample_params` and an explicit, independent RNG.
    """
    if int(B) != B or B < 1:
        raise ValueError('B must be a positive integer')
    profiles = {
        'nominal': (1.0, 1.0, 1.0, 0.0),
        'fast_response': (1.0, 0.5, 0.5, 0.0),
        'slow_response': (1.0, 1.8, 3.0, 0.5),
    }
    if name not in profiles:
        raise KeyError(f'unknown FOPDT profile: {name!r}')
    gain_ratio, tau_ratio, theta_ratio, actuator_lag = profiles[name]
    shape = (int(B), N_X)
    params = {
        'K': _full(xp, shape, BASE_GAIN * gain_ratio, like),
        'tau': _full(xp, shape, BASE_TAU * tau_ratio, like),
        'theta': _full(xp, shape, BASE_THETA * theta_ratio, like),
        'actuator_tau': _full(xp, shape, actuator_lag, like),
        'coupling': _eye_batch(xp, int(B), like),
        'sensor_bias': _zeros(xp, shape, like),
        'sensor_ar': _zeros(xp, shape, like),
        'sensor_quantization': _zeros(xp, shape, like),
        'sensor_noise_multiplier': _full(xp, (int(B),), 1.0, like),
    }
    validate_params(params)
    return params


def _log_uniform(rng, size, bounds):
    lo, hi = bounds
    if lo <= 0.0 or hi < lo:
        raise ValueError('log-uniform bounds must satisfy 0 < low <= high')
    return np.exp(rng.uniform(np.log(lo), np.log(hi), size=size))


def sample_params(rng, B, level=0, split='train', adr_progress=1.0):
    """Sample preregistered FOPDT objects for train/validation/development.

    ``final`` is deliberately not a supported split: holdout objects must be
    generated only by the frozen evaluation workflow after model selection.
    ``adr_progress`` moves the training envelope from the narrow curriculum
    start to the fixed full training range; it never changes the upper bound.
    """
    if split not in ('train', 'validation', 'development', 'family_qualification'):
        raise ValueError('only train, validation, development, and family_qualification splits may be sampled here')
    if int(B) != B or B < 1:
        raise ValueError('B must be a positive integer')
    if level not in (0, 1):
        raise ValueError('FOPDT levels must be 0 or 1; level 2 uses plant_equations')
    if not np.isfinite(adr_progress) or not 0.0 <= adr_progress <= 1.0:
        raise ValueError('adr_progress must be finite and in [0, 1]')
    if not hasattr(rng, 'uniform') or not hasattr(rng, 'integers'):
        raise TypeError('rng must be a numpy Generator')

    B = int(B)
    if split == 'train':
        start = (0.95, 1.05)
        gain_bounds = (np.exp((1.0 - adr_progress) * np.log(start[0])
                              + adr_progress * np.log(FAMILY_GAIN_RANGE[0])),
                       np.exp((1.0 - adr_progress) * np.log(start[1])
                              + adr_progress * np.log(FAMILY_GAIN_RANGE[1])))
        tau_bounds = (np.exp((1.0 - adr_progress) * np.log(start[0])
                             + adr_progress * np.log(FAMILY_TAU_RANGE[0])),
                      np.exp((1.0 - adr_progress) * np.log(start[1])
                             + adr_progress * np.log(FAMILY_TAU_RANGE[1])))
        theta_bounds = (np.exp((1.0 - adr_progress) * np.log(start[0])
                               + adr_progress * np.log(FAMILY_THETA_RATIO_RANGE[0])),
                        np.exp((1.0 - adr_progress) * np.log(start[1])
                               + adr_progress * np.log(FAMILY_THETA_RATIO_RANGE[1])))
        gain_ratio = _log_uniform(rng, (B, N_X), gain_bounds)
        tau_ratio = _log_uniform(rng, (B, N_X), tau_bounds)
        theta_ratio = _log_uniform(rng, (B, N_X), theta_bounds)
        lag_max = 0.5 + adr_progress * (TRAIN_MAX_ACTUATOR_LAG - 0.5)
        coupling_max = 0.05 + adr_progress * (TRAIN_MAX_COUPLING_ROW_SUM - 0.05)
    elif split == 'validation':
        gain_ratio = _log_uniform(rng, (B, N_X), FAMILY_GAIN_RANGE)
        tau_ratio = _log_uniform(rng, (B, N_X), FAMILY_TAU_RANGE)
        theta_ratio = _log_uniform(rng, (B, N_X), FAMILY_THETA_RATIO_RANGE)
        lag_max = TRAIN_MAX_ACTUATOR_LAG
        coupling_max = VALIDATION_MAX_COUPLING_ROW_SUM
    elif split == 'family_qualification':
        gain_ratio = _log_uniform(rng, (B, N_X), FAMILY_GAIN_RANGE)
        tau_ratio = _log_uniform(rng, (B, N_X), FAMILY_TAU_RANGE)
        theta_ratio = _log_uniform(rng, (B, N_X), FAMILY_THETA_RATIO_RANGE)
        lag_max = TRAIN_MAX_ACTUATOR_LAG
        coupling_max = VALIDATION_MAX_COUPLING_ROW_SUM
    else:
        gain_ratio = _log_uniform(rng, (B, N_X), FAMILY_GAIN_RANGE)
        tau_ratio = _log_uniform(rng, (B, N_X), FAMILY_TAU_RANGE)
        theta_ratio = _log_uniform(rng, (B, N_X), FAMILY_THETA_RATIO_RANGE)
        lag_max = 1.5
        coupling_max = DEVELOPMENT_MAX_COUPLING_ROW_SUM

    # Gain and time constant are sampled independently per output channel.
    theta = BASE_THETA * theta_ratio
    actuator_tau = rng.uniform(0.0, lag_max, size=(B, N_X))
    coupling = np.broadcast_to(np.eye(N_X), (B, N_X, N_X)).copy()
    if level == 1:
        for b in range(B):
            for row in range(N_X):
                off = np.delete(np.arange(N_X), row)
                direction = rng.uniform(-1.0, 1.0, size=N_X - 1)
                norm = np.abs(direction).sum()
                if norm > 0.0:
                    coupling[b, row, off] = direction * rng.uniform(0.0, coupling_max) / norm

    params = {
        'K': BASE_GAIN * gain_ratio,
        'tau': BASE_TAU * tau_ratio,
        'theta': theta,
        'actuator_tau': actuator_tau,
        'coupling': coupling,
        'sensor_bias': rng.uniform(-0.02, 0.02, size=(B, N_X)),
        'sensor_ar': rng.uniform(0.55, 0.80, size=(B, N_X)),
        'sensor_quantization': np.full((B, N_X), 0.02),
        'sensor_noise_multiplier': rng.uniform(0.5, 1.5, size=B),
    }
    validate_params(params)
    return params


def validate_params(P):
    """Validate finite physical arrays, delay bounds, and coupling envelope."""
    required = ('K', 'tau', 'theta', 'actuator_tau', 'coupling')
    if not isinstance(P, dict) or any(key not in P for key in required):
        raise ValueError(f'P must contain {required}')
    arrays = {}
    for key in required:
        value = P[key]
        if hasattr(value, 'detach'):
            value = value.detach().cpu().numpy()
        arrays[key] = np.asarray(value)
        if not np.isfinite(arrays[key]).all():
            raise ValueError(f'{key} must contain only finite values')
    K, tau, theta = arrays['K'], arrays['tau'], arrays['theta']
    actuator_tau, coupling = arrays['actuator_tau'], arrays['coupling']
    if K.ndim != 2 or K.shape[1] != N_X:
        raise ValueError(f'K must have shape (B, {N_X})')
    batch = K.shape[0]
    for key in ('tau', 'theta', 'actuator_tau'):
        if arrays[key].shape != (batch, N_X):
            raise ValueError(f'{key} must have shape (B, {N_X})')
    if coupling.shape != (batch, N_X, N_X):
        raise ValueError(f'coupling must have shape (B, {N_X}, {N_X})')
    optional_shapes = {
        'sensor_bias': (batch, N_X),
        'sensor_ar': (batch, N_X),
        'sensor_quantization': (batch, N_X),
        'sensor_noise_multiplier': (batch,),
    }
    for key, shape in optional_shapes.items():
        if key not in P:
            continue
        value = P[key]
        if hasattr(value, 'detach'):
            value = value.detach().cpu().numpy()
        value = np.asarray(value)
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f'{key} must be finite with shape {shape}')
        arrays[key] = value
    if np.any(K <= 0.0):
        raise ValueError('K must be strictly positive')
    if np.any(tau <= 0.0):
        raise ValueError('tau must be strictly positive')
    if np.any(theta < 0.0) or np.any(theta > MAX_DELAY):
        raise ValueError(f'theta must be a finite delay in [0, {MAX_DELAY}] ticks')
    if np.any(actuator_tau < 0.0):
        raise ValueError('actuator_tau must be nonnegative')
    if 'sensor_ar' in arrays and np.any(np.abs(arrays['sensor_ar']) >= 1.0):
        raise ValueError('sensor_ar must have magnitude below one')
    if 'sensor_quantization' in arrays and np.any(arrays['sensor_quantization'] < 0.0):
        raise ValueError('sensor_quantization must be nonnegative')
    if 'sensor_noise_multiplier' in arrays and np.any(arrays['sensor_noise_multiplier'] < 0.0):
        raise ValueError('sensor_noise_multiplier must be nonnegative')
    diagonal = np.diagonal(coupling, axis1=1, axis2=2)
    if not np.allclose(diagonal, 1.0, rtol=0.0, atol=1e-10):
        raise ValueError('coupling diagonal must equal 1')
    off_diagonal = coupling.copy()
    indices = np.arange(N_X)
    off_diagonal[:, indices, indices] = 0.0
    row_sums = np.abs(off_diagonal).sum(axis=2)
    if np.any(row_sums > DEVELOPMENT_MAX_COUPLING_ROW_SUM + 1e-10):
        raise ValueError('off-diagonal coupling row sum exceeds the development envelope 0.20')
    return True


def colored_sensor_noise(innovations, rho):
    """Filter standard-normal innovations through a stationary AR(1) sensor model."""
    innovations = np.asarray(innovations, dtype=float)
    rho = np.asarray(rho, dtype=float)
    if innovations.ndim != 3 or innovations.shape[2] != N_X or innovations.shape[1] < 1:
        raise ValueError(f'innovations must have shape (B, T>=1, {N_X})')
    if not np.isfinite(innovations).all():
        raise ValueError('innovations must be finite')
    try:
        rho = np.broadcast_to(rho, (innovations.shape[0], N_X))
    except ValueError as error:
        raise ValueError(f'rho must broadcast to (B, {N_X})') from error
    if not np.isfinite(rho).all() or np.any(np.abs(rho) >= 1.0):
        raise ValueError('rho must be finite and have magnitude below one')
    result = np.empty_like(innovations)
    result[:, 0] = innovations[:, 0]
    innovation_scale = np.sqrt(1.0 - rho ** 2)
    for tick in range(1, innovations.shape[1]):
        result[:, tick] = rho * result[:, tick - 1] + innovation_scale * innovations[:, tick]
    return result


def initial_state(P, xp=np):
    """Return ``(B, N_S)`` plant, actuator, and command-delay state."""
    validate_params(P)
    batch = P['K'].shape[0]
    return _zeros(xp, (batch, N_S), P['K'])


def outputs(S, u, d, t, P, xp=np):
    """Return normalized process deviations with shape ``(B, 8)``."""
    if S.ndim != 2 or S.shape[1] != N_S:
        raise ValueError(f'S must have shape (B, {N_S})')
    return S[:, :N_X]


def advance(S, u, d, t, P, xp=np):
    """Advance one sample using exact first-order coefficients and delayed input.

    ``d`` is an additive normalized process disturbance in equivalent input
    units. Command transport delay supports fractional values in the declared
    range through linear interpolation between adjacent command samples;
    actuator lag is the exact discrete equivalent of a first-order actuator.
    """
    if S.ndim != 2 or S.shape[1] != N_S:
        raise ValueError(f'S must have shape (B, {N_S})')
    if u.shape != (S.shape[0], N_X) or d.shape != u.shape:
        raise ValueError(f'u and d must have shape (B, {N_X})')
    if P['K'].shape[0] != S.shape[0]:
        raise ValueError('state and parameter batch sizes must match')
    y = S[:, :N_X]
    actuator = S[:, N_X:2 * N_X]
    history = S[:, 2 * N_X:].reshape(S.shape[0], N_HISTORY, N_X)

    command = u
    delayed_candidates = _concatenate(xp, [command[:, None, :], history], axis=1)
    if xp is np:
        theta = np.asarray(P['theta'], dtype=float)
        lower = np.floor(theta).astype(np.int64)
        upper = np.minimum(lower + 1, MAX_DELAY)
        fraction = theta - lower
        delayed_lower = np.take_along_axis(delayed_candidates, lower[:, None, :], axis=1)[:, 0, :]
        delayed_upper = np.take_along_axis(delayed_candidates, upper[:, None, :], axis=1)[:, 0, :]
        delayed = (1.0 - fraction) * delayed_lower + fraction * delayed_upper
        safe_lag = np.maximum(P['actuator_tau'], 1e-12)
        actuator_fraction = np.where(P['actuator_tau'] > 0.0,
                                     1.0 - np.exp(-1.0 / safe_lag), 1.0)
        plant_fraction = 1.0 - np.exp(-1.0 / P['tau'])
        coupling = P['coupling']
    else:
        theta = P['theta']
        lower = xp.floor(theta).to(dtype=xp.long)
        upper = xp.clamp(lower + 1, max=MAX_DELAY)
        fraction = theta - lower.to(dtype=theta.dtype)
        delayed_lower = xp.gather(delayed_candidates, 1, lower.unsqueeze(1)).squeeze(1)
        delayed_upper = xp.gather(delayed_candidates, 1, upper.unsqueeze(1)).squeeze(1)
        delayed = (1.0 - fraction) * delayed_lower + fraction * delayed_upper
        safe_lag = xp.clamp(P['actuator_tau'], min=1e-12)
        actuator_fraction = xp.where(P['actuator_tau'] > 0.0,
                                     1.0 - xp.exp(-1.0 / safe_lag), xp.ones_like(safe_lag))
        plant_fraction = 1.0 - xp.exp(-1.0 / P['tau'])
        coupling = P['coupling']

    next_actuator = actuator + actuator_fraction * (delayed - actuator)
    equivalent_input = P['K'] * (d - next_actuator)
    target = xp.einsum('bij,bj->bi', coupling, equivalent_input)
    next_y = (1.0 - plant_fraction) * y + plant_fraction * target
    next_history = delayed_candidates[:, :N_HISTORY, :]
    return _concatenate(xp, [next_y, next_actuator, next_history.reshape(S.shape[0], -1)], axis=1)


def nominal_program(P, T, xp=np, states=False):
    """Return zero-reference trajectory; optionally include state at each tick."""
    if int(T) != T or T < 1:
        raise ValueError('T must be a positive integer')
    S = initial_state(P, xp=xp)
    u = _zeros(xp, (S.shape[0], N_X), P['K'])
    d = _zeros(xp, (S.shape[0], N_X), P['K'])
    outputs_by_tick, states_by_tick = [], []
    for t in range(int(T)):
        outputs_by_tick.append(outputs(S, u, d, t, P, xp=xp))
        states_by_tick.append(S)
        S = advance(S, u, d, t, P, xp=xp)
    if xp is np:
        values = np.stack(outputs_by_tick, axis=1)
        trajectory = np.stack(states_by_tick, axis=1)
    else:
        values = xp.stack(outputs_by_tick, dim=1)
        trajectory = xp.stack(states_by_tick, dim=1)
    return (values, trajectory) if states else values


def band(x_star, xp=np):
    """Unit-width normalized deviation bands, shape identical to ``x_star``."""
    return np.ones_like(x_star) if xp is np else xp.ones_like(x_star)


def linearize(P, t, S_star=None, h_t=None, eps=1e-6):
    """Finite-difference discrete ``(A, B, C)`` linearization for one object."""
    validate_params(P)
    if P['K'].shape[0] != 1:
        raise ValueError('linearize supports a single profile (B=1)')
    if S_star is None:
        S_star = initial_state(P)[0]
    if h_t is None:
        h_t = np.ones(N_X)
    S_star = np.asarray(S_star, dtype=float)
    h_t = np.asarray(h_t, dtype=float)
    if S_star.shape != (N_S,) or h_t.shape != (N_X,) or np.any(h_t <= 0.0):
        raise ValueError('S_star and h_t have invalid shapes or values')
    base = S_star[None, :]
    zero_u = np.zeros((1, N_X))
    zero_d = np.zeros_like(zero_u)
    A = np.empty((N_S, N_S))
    C = np.empty((N_X, N_S))
    for index in range(N_S):
        delta = np.zeros_like(base)
        delta[0, index] = eps * max(1.0, abs(S_star[index]))
        scale = delta[0, index]
        plus = advance(base + delta, zero_u, zero_d, t, P)
        minus = advance(base - delta, zero_u, zero_d, t, P)
        A[:, index] = ((plus - minus) / (2.0 * scale))[0]
        C[:, index] = ((outputs(base + delta, zero_u, zero_d, t, P)
                        - outputs(base - delta, zero_u, zero_d, t, P)) / (2.0 * scale))[0] / h_t
    Bm = np.empty((N_S, N_X))
    for index in range(N_X):
        delta = np.zeros_like(zero_u)
        delta[0, index] = eps
        plus = advance(base, zero_u + delta, zero_d, t, P)
        minus = advance(base, zero_u - delta, zero_d, t, P)
        Bm[:, index] = ((plus - minus) / (2.0 * eps))[0]
    return A, Bm, C


def disturbance_profile(kind, amplitude, t0, T, channel, N=N_X, dtype=float):
    """Create a deterministic normalized disturbance series for a single channel."""
    if kind not in ('quiet', 'step', 'ramp', 'pulse'):
        raise ValueError('kind must be quiet, step, ramp, or pulse')
    if not 0 <= int(channel) < N or int(channel) != channel:
        raise ValueError('channel must be an integer in [0, 7]')
    if int(T) != T or T < 1 or int(t0) != t0 or t0 < 0 or t0 >= T:
        raise ValueError('T and t0 are outside valid bounds')
    D = np.zeros((int(T), N), dtype=dtype)
    if kind == 'quiet':
        return D
    ticks = np.arange(int(T))
    active = ticks >= int(t0)
    if kind == 'step':
        D[active, int(channel)] = amplitude
    elif kind == 'ramp':
        D[active, int(channel)] = amplitude * (ticks[active] - int(t0) + 1) / max(1, int(T) - int(t0))
    else:
        D[int(t0), int(channel)] = amplitude
    return D
