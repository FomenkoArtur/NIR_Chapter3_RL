"""Shared wrapper for a bounded CNN residual around a PID baseline."""

import numpy as np

from config import N_PARAMS
from plant_batch import y_from_n


def zero_initialize_residual_head(network):
    """Zero both parallel output paths so a fresh residual initially returns zero."""
    import torch

    actor = getattr(network, 'actor', network)
    dense = getattr(actor, 'fc2', None)
    skip = getattr(actor, 'lin', None)
    if dense is None or skip is None or not hasattr(dense, 'weight') or not hasattr(skip, 'weight'):
        raise TypeError('residual network must expose fc2 and lin output layers')
    with torch.no_grad():
        dense.weight.zero_()
        if dense.bias is not None:
            dense.bias.zero_()
        skip.weight.zero_()
    return network


class PIDCNNResidual:
    """Apply a residual provider's correction through the PID anti-windup path.

    The provider owns residual scaling and bounds and implements
    ``reset(batch_size)`` and ``correction(N, t, u_prev)``.  The PID remains
    responsible for its ordinary amplitude/slew limits and anti-windup.
    """

    need_pid = False

    def __init__(self, pid, residual):
        if not callable(getattr(residual, 'correction', None)):
            raise TypeError('residual must provide correction(N, t, u_prev)')
        self.pid = pid
        self.residual = residual

    def reset(self, batch_size):
        self.pid.reset(batch_size)
        self.residual.reset(batch_size)

    def act(self, observations, t=0):
        measured = np.asarray(observations, dtype=float)
        if measured.ndim != 2 or measured.shape[1] != N_PARAMS:
            raise ValueError(f'N must have shape (batch, {N_PARAMS})')
        correction = np.asarray(self.residual.correction(measured, t, self.pid.u), dtype=float)
        if correction.shape != measured.shape or not np.isfinite(correction).all():
            raise ValueError('residual correction must be finite and match the observation batch shape')
        return self.pid.act(measured, t, additive=correction)


HybridPID = PIDCNNResidual


class RLSAdaptivePID:
    """PID with a bounded online RLS estimate of per-channel input effectiveness.

    ``reference_arx`` contains nominal ``[a, b]`` coefficients for the local
    model ``e[t] = a * e[t-1] + b * u[t-1]``. The controller estimates the same
    model online and scales all PID gains by the clipped ratio of nominal to
    estimated input coefficient. The actuator wrapper should call
    ``observe_applied`` so estimation uses the command actually applied after
    delay and slew limits.
    """

    need_pid = False

    def __init__(self, pid, reference_arx, forgetting_factor=0.99,
                 scale_bounds=(0.5, 2.0), adaptation_deadband=0.12,
                 excitation_min=0.02, initial_covariance=100.0):
        reference = np.asarray(reference_arx, dtype=float)
        lower, upper = (float(value) for value in scale_bounds)
        if (reference.shape != (N_PARAMS, 2) or not np.isfinite(reference).all()
                or np.any(np.abs(reference[:, 1]) <= 1e-12)):
            raise ValueError(f'reference_arx must be a finite ({N_PARAMS}, 2) array with nonzero input gains')
        if not 0.0 < forgetting_factor <= 1.0:
            raise ValueError('forgetting_factor must be in (0, 1]')
        if not 0.0 < lower <= 1.0 <= upper:
            raise ValueError('scale_bounds must contain 1 and have positive limits')
        if adaptation_deadband < 0.0 or excitation_min < 0.0 or initial_covariance <= 0.0:
            raise ValueError('deadband/excitation must be non-negative and covariance positive')
        self.pid = pid
        self.reference_arx = reference.copy()
        self.forgetting_factor = float(forgetting_factor)
        self.scale_bounds = (lower, upper)
        self.adaptation_deadband = float(adaptation_deadband)
        self.excitation_min = float(excitation_min)
        self.initial_covariance = float(initial_covariance)
        self.base_gains = {
            key: self._channel_gain(getattr(pid, key)) for key in ('kp', 'ki', 'kd')
        }

    @staticmethod
    def _channel_gain(value):
        gain = np.asarray(value, dtype=float)
        if gain.ndim == 0:
            gain = np.full(N_PARAMS, float(gain))
        try:
            gain = np.broadcast_to(gain, (N_PARAMS,)).copy()
        except ValueError as error:
            raise ValueError(f'PID gain must be scalar or have {N_PARAMS} channel values') from error
        if not np.isfinite(gain).all():
            raise ValueError('PID gains must be finite')
        return gain

    def reset(self, batch_size):
        if int(batch_size) < 1:
            raise ValueError('batch_size must be positive')
        self.batch_size = int(batch_size)
        self.pid.reset(self.batch_size)
        self.theta = np.broadcast_to(self.reference_arx, (self.batch_size, N_PARAMS, 2)).copy()
        self.covariance = np.broadcast_to(
            np.eye(2) * self.initial_covariance,
            (self.batch_size, N_PARAMS, 2, 2)).copy()
        self.previous_error = None
        self.applied = np.zeros((self.batch_size, N_PARAMS), dtype=float)
        self.gain_scale = np.ones((self.batch_size, N_PARAMS), dtype=float)

    def observe_applied(self, command):
        applied = np.asarray(command, dtype=float)
        if (applied.shape != (self.batch_size, N_PARAMS)
                or not np.isfinite(applied).all()):
            raise ValueError('applied command must be finite and match the reset batch shape')
        self.applied = applied.copy()

    def _update_model(self, error):
        if self.previous_error is None:
            return
        phi = np.stack((self.previous_error, self.applied), axis=2)
        eligible = ((np.maximum(np.abs(self.previous_error), np.abs(error))
                     >= self.adaptation_deadband)
                    & (np.abs(self.applied) >= self.excitation_min))
        p_phi = np.einsum('bcij,bcj->bci', self.covariance, phi)
        denominator = self.forgetting_factor + np.einsum('bci,bci->bc', phi, p_phi)
        gain = p_phi / np.maximum(denominator, 1e-12)[..., None]
        innovation = error - np.einsum('bci,bci->bc', self.theta, phi)
        updated_theta = self.theta + gain * innovation[..., None]
        phi_p = np.einsum('bci,bcij->bcj', phi, self.covariance)
        updated_covariance = (self.covariance
                              - gain[..., :, None] * phi_p[..., None, :]) / self.forgetting_factor
        updated_covariance = 0.5 * (updated_covariance + updated_covariance.swapaxes(-1, -2))
        self.theta = np.where(eligible[..., None], updated_theta, self.theta)
        self.covariance = np.where(eligible[..., None, None], updated_covariance, self.covariance)

        nominal_b = self.reference_arx[:, 1][None, :]
        estimated_b = self.theta[..., 1]
        valid = ((estimated_b * nominal_b > 0.0)
                 & (np.abs(estimated_b) >= 0.1 * np.abs(nominal_b)))
        candidate = np.abs(nominal_b / np.where(valid, estimated_b, nominal_b))
        candidate = np.clip(candidate, *self.scale_bounds)
        self.gain_scale = np.where(valid, candidate, self.gain_scale)

    def act(self, observations, t=0):
        measured = np.asarray(observations, dtype=float)
        if (measured.shape != (self.batch_size, N_PARAMS)
                or not np.isfinite(measured).all()):
            raise ValueError('N must be finite and match the reset batch shape')
        error = y_from_n(measured)
        self._update_model(error)
        for key, base in self.base_gains.items():
            setattr(self.pid, key, self.gain_scale * base[None, :])
        command = self.pid.act(measured, t)
        self.previous_error = error.copy()
        return command
