"""Incremental PI teacher shared by the NumPy tuner and the Torch imitation path."""

import numpy as np

Q1, Q2 = 0.05, 0.15
M_AVG = 3
DEFAULT_ERROR_DEADBAND = 0.01
DEFAULT_ERROR_WINDOW = 32
DEFAULT_PERSISTENCE_WINDOW = 8
DEFAULT_FAST_PERSISTENCE_WINDOW = 2
DEFAULT_FAST_ERROR_THRESHOLD = 0.03
DEFAULT_FAST_TREND_WINDOW = 4
DEFAULT_FAST_TREND_THRESHOLD = 0.05
DEFAULT_FAST_GATE_CHANNELS = (True, False, False, True, False, True, False, True)
DEFAULT_RELEASE_PERSISTENCE_WINDOW = 3
DEFAULT_RELEASE_DEADBAND = 0.01
DEFAULT_ERROR_RELEASE_SCALE = 0.2
DEFAULT_RECOVERY_SCALE = 0.3
DEFAULT_DERIVATIVE_SCALE = 0.05
MAX_KI_KP0_RATIO = 0.3
DEFAULT_UNWIND_GAIN = 0.08
DEFAULT_UNWIND_ERROR_MIN = 0.015


def constrain_gains(th, max_ratio=MAX_KI_KP0_RATIO):
    """Return copied gain arrays with nonnegative ``ki`` and ``ki/kp0`` bounded."""
    gains = {key: np.asarray(th[key], dtype=float).copy() for key in ('kp0', 'kp1', 'ki')}
    if not all(np.isfinite(value).all() for value in gains.values()):
        raise ValueError('Коэффициенты учителя должны быть конечными')
    if np.any(gains['kp0'] <= 0.0) or np.any(gains['ki'] < 0.0) or max_ratio < 0.0:
        raise ValueError('Требуются kp0 > 0, ki >= 0 и неотрицательный предел ki/kp0')
    gains['kp1'] = np.maximum(gains['kp1'], gains['kp0'])
    gains['ki'] = np.minimum(gains['ki'], max_ratio * gains['kp0'])
    return gains


def validate_gains(th, max_ratio=MAX_KI_KP0_RATIO):
    """Reject an active teacher configuration that violates its gain bounds."""
    gains = {key: np.asarray(th[key], dtype=float) for key in ('kp0', 'kp1', 'ki')}
    if not all(np.isfinite(value).all() for value in gains.values()):
        raise ValueError('Коэффициенты учителя должны быть конечными')
    if (gains['kp0'].shape != gains['kp1'].shape or gains['kp0'].shape != gains['ki'].shape
            or np.any(gains['kp0'] <= 0.0) or np.any(gains['kp1'] < gains['kp0'])
            or np.any(gains['ki'] < 0.0)
            or np.any(gains['ki'] > max_ratio * gains['kp0'] + 1e-12)):
        raise ValueError(f'Некорректные gains учителя: требуется 0 <= ki <= {max_ratio:g} * kp0 и kp1 >= kp0')


def teacher_du(w, th, lim, xp=np, error_deadband=DEFAULT_ERROR_DEADBAND,
               error_window=DEFAULT_ERROR_WINDOW, u_prev=None,
               unwind_gain=DEFAULT_UNWIND_GAIN,
               unwind_error_min=DEFAULT_UNWIND_ERROR_MIN, polarity=None,
               error_direction=None, error_release_scale=None,
               persistence_window=DEFAULT_PERSISTENCE_WINDOW,
               derivative_scale=None,
               release_persistence_window=DEFAULT_RELEASE_PERSISTENCE_WINDOW,
               release_deadband=DEFAULT_RELEASE_DEADBAND,
               fast_persistence_window=DEFAULT_FAST_PERSISTENCE_WINDOW,
               fast_error_threshold=DEFAULT_FAST_ERROR_THRESHOLD,
               fast_trend_window=DEFAULT_FAST_TREND_WINDOW,
               fast_trend_threshold=DEFAULT_FAST_TREND_THRESHOLD,
               fast_gate_channels=None):
    """Calculate incremental PI action with gated integration and sign-aware unwinding."""
    if w.ndim != 3 or w.shape[2] < M_AVG + 1:
        raise ValueError(f'Ожидается окно (B, channels, time) длиной не менее {M_AVG + 1}')
    error_window = int(error_window)
    if not 1 <= error_window <= w.shape[2]:
        raise ValueError('error_window должен помещаться в окно наблюдений')
    persistence_window = int(persistence_window)
    if not 1 <= persistence_window <= w.shape[2]:
        raise ValueError('persistence_window должен помещаться в окно наблюдений')
    fast_persistence_window = int(fast_persistence_window)
    if not 1 <= fast_persistence_window <= w.shape[2]:
        raise ValueError('fast_persistence_window должен помещаться в окно наблюдений')
    fast_trend_window = int(fast_trend_window)
    if not 2 <= fast_trend_window <= w.shape[2]:
        raise ValueError('fast_trend_window должен быть не меньше двух и помещаться в окно')
    release_persistence_window = int(release_persistence_window)
    if not 1 <= release_persistence_window <= w.shape[2]:
        raise ValueError('release_persistence_window должен помещаться в окно наблюдений')
    if error_deadband < 0.0 or unwind_error_min < 0.0:
        raise ValueError('Пороги ошибки должны быть неотрицательными')
    if np.isscalar(unwind_gain):
        if unwind_gain < 0.0:
            raise ValueError('Коэффициент unwinding должен быть неотрицательным')
    elif xp is np:
        unwind_gain = np.asarray(unwind_gain, dtype=float)
        if (unwind_gain.shape != (w.shape[1],) or not np.isfinite(unwind_gain).all()
                or np.any(unwind_gain < 0.0)):
            raise ValueError('unwind_gain должен быть неотрицательным скаляром или вектором каналов')
    else:
        unwind_gain = xp.as_tensor(unwind_gain, dtype=w.dtype, device=w.device)
        if tuple(unwind_gain.shape) != (w.shape[1],):
            raise ValueError('unwind_gain должен быть скаляром или вектором каналов')
    if release_deadband < 0.0 or fast_error_threshold < 0.0 or fast_trend_threshold < 0.0:
        raise ValueError('Пороги быстрого gate должны быть неотрицательными')
    mean = (lambda x: x.mean(axis=2)) if xp is np else (lambda x: x.mean(dim=2))
    ez_t = mean(w[:, :, -M_AVG:]) * 0.5                          # сглаженная ошибка на такте t
    ez_1 = mean(w[:, :, -M_AVG - 1:-1]) * 0.5                    # и на такте t - 1
    a = np.abs(ez_t) if xp is np else ez_t.abs()
    error_gate = mean(w[:, :, -error_window:]) * 0.5
    gate_magnitude = error_gate.abs() if xp is not np else np.abs(error_gate)
    recent = w[:, :, -persistence_window:] * 0.5
    persistent = xp.all(recent * error_gate.unsqueeze(2) > 0.0, dim=2) if xp is not np else np.all(
        recent * error_gate[:, :, None] > 0.0, axis=2
    )
    gate_confident = (gate_magnitude > error_deadband) & persistent
    if polarity is None:
        polarity = np.ones(w.shape[1], dtype=float)
    if xp is np:
        polarity = np.asarray(polarity, dtype=float)
    else:
        polarity = xp.as_tensor(polarity, dtype=w.dtype, device=w.device)
    if tuple(polarity.shape) != (w.shape[1],):
        raise ValueError(f'polarity должна содержать {w.shape[1]} знаков')
    if xp is np and not np.isfinite(polarity).all():
        raise ValueError('polarity должна содержать конечные знаки')
    if error_direction is None:
        error_direction = np.zeros(w.shape[1], dtype=float)
    if xp is np:
        error_direction = np.asarray(error_direction, dtype=float)
    else:
        error_direction = xp.as_tensor(error_direction, dtype=w.dtype, device=w.device)
    if tuple(error_direction.shape) != (w.shape[1],):
        raise ValueError(f'error_direction должна содержать {w.shape[1]} знаков')
    if xp is np and (not np.isfinite(error_direction).all()
                     or np.any(~np.isin(error_direction, (-1.0, 0.0, 1.0)))):
        raise ValueError('error_direction принимает только -1, 0 или 1')
    channel_active = ((error_direction == 0.0)[None, :]
                      | (error_direction[None, :] * ez_t > 0.0))
    if fast_gate_channels is None:
        fast_gate_channels = np.ones(w.shape[1], dtype=bool)
    if xp is np:
        fast_gate_channels = np.asarray(fast_gate_channels, dtype=bool)
    else:
        fast_gate_channels = xp.as_tensor(fast_gate_channels, dtype=xp.bool, device=w.device)
    if tuple(fast_gate_channels.shape) != (w.shape[1],):
        raise ValueError(f'fast_gate_channels должна содержать {w.shape[1]} флагов')
    fast_recent = w[:, :, -fast_persistence_window:] * 0.5
    fast_persistent = xp.all(fast_recent * ez_t.unsqueeze(2) > 0.0, dim=2) if xp is not np else np.all(
        fast_recent * ez_t[:, :, None] > 0.0, axis=2
    )
    trend = w[:, :, -1] - w[:, :, -fast_trend_window]
    trend_direction = trend * ez_t > 0.0
    trend_rate = (trend.abs() if xp is not np else np.abs(trend)) / (fast_trend_window - 1)
    fast_confident = ((a > fast_error_threshold) & fast_persistent & trend_direction
                      & (trend_rate > fast_trend_threshold) & fast_gate_channels[None, :])
    release_recent = w[:, :, -release_persistence_window:] * 0.5
    release_persistent = xp.all(release_recent * ez_t.unsqueeze(2) > 0.0, dim=2) if xp is not np else np.all(
        release_recent * ez_t[:, :, None] > 0.0, axis=2
    )
    release_confident = (a > release_deadband) & release_persistent
    if u_prev is None:
        reverse_command = xp.zeros_like(gate_confident)
    else:
        if u_prev.shape != ez_t.shape:
            raise ValueError(f'u_prev должен иметь форму {tuple(ez_t.shape)}')
        reverse_command = u_prev * polarity * ez_t < 0.0
    gate_confident = (((gate_confident | fast_confident) & channel_active)
                      | (release_confident & (~channel_active | reverse_command)))
    s = (a - Q1) / (Q2 - Q1)
    s = np.clip(s, 0.0, 1.0) if xp is np else xp.clamp(s, 0.0, 1.0)
    kp = th['kp0'] + (th['kp1'] - th['kp0']) * s * s * (3.0 - 2.0 * s)
    if error_release_scale is None:
        error_release_scale = np.ones(w.shape[1], dtype=float)
    if xp is np:
        error_release_scale = np.asarray(error_release_scale, dtype=float)
    else:
        error_release_scale = xp.as_tensor(error_release_scale, dtype=w.dtype, device=w.device)
    if tuple(error_release_scale.shape) != (w.shape[1],):
        raise ValueError(f'error_release_scale должна содержать {w.shape[1]} коэффициентов')
    if xp is np and (not np.isfinite(error_release_scale).all()
                     or np.any((error_release_scale < 0.0) | (error_release_scale > 1.0))):
        raise ValueError('error_release_scale должна лежать в [0, 1]')
    if derivative_scale is None:
        derivative_scale = np.ones(w.shape[1], dtype=float)
    if xp is np:
        derivative_scale = np.asarray(derivative_scale, dtype=float)
    else:
        derivative_scale = xp.as_tensor(derivative_scale, dtype=w.dtype, device=w.device)
    if tuple(derivative_scale.shape) != (w.shape[1],):
        raise ValueError(f'derivative_scale должна содержать {w.shape[1]} коэффициентов')
    if xp is np and (not np.isfinite(derivative_scale).all()
                     or np.any((derivative_scale < 0.0) | (derivative_scale > 1.0))):
        raise ValueError('derivative_scale должна лежать в [0, 1]')
    release = xp.where(channel_active & ~reverse_command,
                       xp.ones_like(ez_t), error_release_scale[None, :])
    integral_error = xp.where(gate_confident, ez_t, xp.zeros_like(ez_t))
    du = (kp * (ez_t - ez_1) * derivative_scale + th['ki'] * integral_error) * polarity * release
    if u_prev is None:
        unwind_active = xp.zeros_like(gate_confident)
    else:
        fast_active = a > unwind_error_min
        unwind_active = gate_confident & fast_active & reverse_command
        unwind = xp.where(unwind_active, -unwind_gain * u_prev, xp.zeros_like(u_prev))
        du = du + unwind
    du = xp.where(gate_confident | unwind_active, du, xp.zeros_like(du))
    return np.clip(du, -lim, lim) if xp is np else xp.clamp(du, -lim, lim)


def teacher_fir(th, window, integral_active=True, integral_window=None, error_active=True,
                polarity=None, error_direction=None, active_error_direction=-1,
                error_release_scale=None, derivative_scale=None,
                recovery_channels=None):
    """Linearized FIR in input-feature units for the local small-error teacher branch."""
    kp0 = np.asarray(th['kp0'], dtype=float)
    ki = np.asarray(th['ki'], dtype=float)
    if kp0.ndim != 1 or ki.shape != kp0.shape:
        raise ValueError('teacher_fir ожидает одномерные gains одинаковой формы')
    integral_window = M_AVG if integral_window is None else int(integral_window)
    if window < M_AVG + 1 or not 1 <= integral_window <= window:
        raise ValueError('Некорректная длина окна FIR')
    polarity = np.ones(kp0.size) if polarity is None else np.asarray(polarity, dtype=float)
    if polarity.shape != kp0.shape or not np.isfinite(polarity).all():
        raise ValueError('polarity должна содержать конечный знак для каждого канала')
    if error_direction is None:
        error_direction = np.zeros(kp0.size)
    error_direction = np.asarray(error_direction, dtype=float)
    if (error_direction.shape != kp0.shape or not np.isfinite(error_direction).all()
            or np.any(~np.isin(error_direction, (-1.0, 0.0, 1.0)))):
        raise ValueError('error_direction должен содержать -1, 0 или 1 для каждого канала')
    if error_release_scale is None:
        error_release_scale = np.ones(kp0.size)
    error_release_scale = np.asarray(error_release_scale, dtype=float)
    if (error_release_scale.shape != kp0.shape or not np.isfinite(error_release_scale).all()
            or np.any((error_release_scale < 0.0) | (error_release_scale > 1.0))):
        raise ValueError('error_release_scale должен лежать в [0, 1] для каждого канала')
    if derivative_scale is None:
        derivative_scale = np.ones(kp0.size)
    derivative_scale = np.asarray(derivative_scale, dtype=float)
    if (derivative_scale.shape != kp0.shape or not np.isfinite(derivative_scale).all()
            or np.any((derivative_scale < 0.0) | (derivative_scale > 1.0))):
        raise ValueError('derivative_scale должен лежать в [0, 1] для каждого канала')
    taps = np.zeros((kp0.size, int(window)), dtype=float)
    branch_scale = np.where(error_direction == 0.0, 1.0,
                            np.where(error_direction == active_error_direction, 1.0,
                                     error_release_scale))
    if recovery_channels is not None:
        recovery_channels = np.asarray(recovery_channels, dtype=bool)
        if recovery_channels.shape != kp0.shape:
            raise ValueError('recovery_channels должен содержать один флаг на канал')
        branch_scale = np.where(recovery_channels, error_release_scale, branch_scale)
    if not error_active:
        return taps
    diff_scale = branch_scale * polarity * derivative_scale * kp0
    taps[:, -M_AVG:] += diff_scale[:, None] / (2.0 * M_AVG)
    taps[:, -M_AVG - 1:-1] -= diff_scale[:, None] / (2.0 * M_AVG)
    if integral_active:
        taps[:, -integral_window:] += (branch_scale * polarity * ki)[:, None] / (2.0 * integral_window)
    return taps
