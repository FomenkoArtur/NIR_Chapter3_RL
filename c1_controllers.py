"""Classical and adaptive PID baselines for the C1 benchmark."""

from __future__ import annotations

import numpy as np

import plant_c1 as Plant


def _gain_vector(value, name):
    array = np.asarray(value, dtype=float)
    if array.ndim == 0:
        array = np.full(Plant.N_X, float(array))
    if (array.ndim not in (1, 2) or array.shape[-1] != Plant.N_X
            or not np.isfinite(array).all() or np.any(array < 0.0)):
        raise ValueError(f"{name} gains must be finite, nonnegative values with final dimension 8")
    return array.copy()


class C1IncrementalPID:
    """Incremental PID: actuator limits and lag remain owned by the environment."""

    def __init__(self, gains, name="c1_pid"):
        if not isinstance(gains, dict) or set(gains) != {"kp", "ki", "kd"}:
            raise ValueError("gains must contain exactly kp, ki, and kd")
        self.base = {key: _gain_vector(value, key) for key, value in gains.items()}
        self.name = str(name)

    def reset(self, batch_size):
        if int(batch_size) != batch_size or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.batch_size = int(batch_size)
        self.gains = {}
        for key, value in self.base.items():
            if value.ndim == 2 and value.shape[0] not in (1, self.batch_size):
                raise ValueError(f"{key} gains batch dimension must be 1 or {self.batch_size}")
            self.gains[key] = np.broadcast_to(value, (self.batch_size, Plant.N_X)).copy()
        self.previous_error = np.zeros((self.batch_size, Plant.N_X), dtype=float)
        self.previous_previous_error = np.zeros_like(self.previous_error)

    def act(self, measured, reference, applied, tick=0):
        expected = (self.batch_size, Plant.N_X)
        arrays = [np.asarray(value, dtype=float) for value in (measured, reference, applied)]
        if any(value.shape != expected or not np.isfinite(value).all() for value in arrays):
            raise ValueError(f"controller inputs must be finite arrays of shape {expected}")
        error = arrays[0] - arrays[1]
        delta = (self.gains["kp"] * (error - self.previous_error)
                 + self.gains["ki"] * error
                 + self.gains["kd"] * (error - 2.0 * self.previous_error
                                        + self.previous_previous_error))
        self.previous_previous_error = self.previous_error.copy()
        self.previous_error = error.copy()
        return arrays[2] + delta


class C1RLSGainPID:
    """RLS estimate of per-channel ARX gain with bounded PID gain scaling."""

    def __init__(self, base_gains, reference_arx, forgetting_factor=0.995,
                 initial_covariance=100.0, scale_bounds=(0.5, 2.0),
                 excitation_error=0.03, excitation_input=0.02):
        self.base_gains = {key: _gain_vector(value, key) for key, value in base_gains.items()}
        if set(self.base_gains) != {"kp", "ki", "kd"}:
            raise ValueError("base_gains must contain kp, ki, and kd")
        reference = np.asarray(reference_arx, dtype=float)
        if reference.shape != (Plant.N_X, 2) or not np.isfinite(reference).all():
            raise ValueError("reference_arx must be a finite (8, 2) matrix")
        if (not 0.0 < forgetting_factor <= 1.0 or initial_covariance <= 0.0
                or len(scale_bounds) != 2 or not 0.0 < scale_bounds[0] <= scale_bounds[1]):
            raise ValueError("invalid RLS forgetting/covariance/scale settings")
        if np.any(np.abs(reference[:, 1]) < 1e-8):
            raise ValueError("reference input gains must be nonzero")
        self.reference_arx = reference.copy()
        self.forgetting_factor = float(forgetting_factor)
        self.initial_covariance = float(initial_covariance)
        self.scale_bounds = tuple(float(value) for value in scale_bounds)
        self.excitation_error = float(excitation_error)
        self.excitation_input = float(excitation_input)

    def reset(self, batch_size):
        self.pid = C1IncrementalPID(self.base_gains, name="c1_rls_pid")
        self.pid.reset(batch_size)
        self.theta = np.broadcast_to(self.reference_arx, (int(batch_size), Plant.N_X, 2)).copy()
        self.covariance = np.broadcast_to(
            np.eye(2) * self.initial_covariance,
            (int(batch_size), Plant.N_X, 2, 2)).copy()
        self.previous_output = None
        self.gain_scale = np.ones((int(batch_size), Plant.N_X), dtype=float)

    def act(self, measured, reference, applied, tick=0):
        y, setpoint, u = (np.asarray(value, dtype=float) for value in (measured, reference, applied))
        expected = (self.pid.batch_size, Plant.N_X)
        if any(value.shape != expected or not np.isfinite(value).all() for value in (y, setpoint, u)):
            raise ValueError(f"controller inputs must be finite arrays of shape {expected}")
        error = y - setpoint
        if self.previous_output is not None:
            phi = np.stack((self.previous_output, u), axis=-1)
            p_phi = np.einsum("bcij,bcj->bci", self.covariance, phi)
            denominator = self.forgetting_factor + np.einsum("bci,bci->bc", phi, p_phi)
            gain = p_phi / np.maximum(denominator, 1e-12)[..., None]
            innovation = y - np.einsum("bci,bci->bc", self.theta, phi)
            candidate = self.theta + gain * innovation[..., None]
            phi_p = np.einsum("bci,bcij->bcj", phi, self.covariance)
            covariance = (self.covariance - gain[..., :, None] * phi_p[..., None, :]) / self.forgetting_factor
            covariance = 0.5 * (covariance + covariance.swapaxes(-1, -2))
            eligible = ((np.abs(error) >= self.excitation_error)
                        & (np.abs(u) >= self.excitation_input))
            self.theta = np.where(eligible[..., None], candidate, self.theta)
            self.covariance = np.where(eligible[..., None, None], covariance, self.covariance)
            nominal_b = self.reference_arx[:, 1][None, :]
            estimated_b = self.theta[..., 1]
            valid = ((estimated_b * nominal_b > 0.0)
                     & (np.abs(estimated_b) >= 0.1 * np.abs(nominal_b)))
            estimated_scale = np.abs(nominal_b / np.where(valid, estimated_b, nominal_b))
            self.gain_scale = np.where(valid, np.clip(estimated_scale, *self.scale_bounds), self.gain_scale)
        self.previous_output = y.copy()
        for key, base in self.base_gains.items():
            self.pid.gains[key] = self.gain_scale * base[None, :]
        return self.pid.act(y, setpoint, u, tick)


class C1ScheduledPID:
    """Profile-matched PID teacher with a privileged gain switch only on S5."""

    def __init__(self, initial_gains, switch_gains, profile_indices, scenarios):
        self.initial_gains = np.asarray(initial_gains, dtype=float)
        self.switch_gains = np.asarray(switch_gains, dtype=float)
        self.profile_indices = np.asarray(profile_indices, dtype=np.int64)
        self.scenarios = tuple(scenarios)
        if (self.initial_gains.ndim != 3 or self.initial_gains.shape[1:] != (3, Plant.N_X)
                or self.switch_gains.shape != self.initial_gains.shape
                or not np.isfinite(self.initial_gains).all()
                or not np.isfinite(self.switch_gains).all()):
            raise ValueError("initial and switch gains must be finite (profiles, 3, 8) arrays")
        if (self.profile_indices.ndim != 1 or len(self.profile_indices) != len(self.scenarios)
                or np.any((self.profile_indices < 0)
                          | (self.profile_indices >= self.initial_gains.shape[0]))):
            raise ValueError("profile_indices must map every episode to an available profile")
        if any(scenario not in {"S1", "S2", "S3", "S4", "S5"} for scenario in self.scenarios):
            raise ValueError("C1ScheduledPID received an unknown scenario")
        self.episode_initial = self.initial_gains[self.profile_indices]
        self.episode_switch = self.switch_gains[self.profile_indices]
        self.switch_mask = np.asarray([scenario == "S5" for scenario in self.scenarios])

    def reset(self, batch_size):
        if int(batch_size) != len(self.profile_indices):
            raise ValueError("batch size must match scheduled profile/scenario mapping")
        self.pid = C1IncrementalPID({name: self.episode_initial[:, index, :]
                                     for index, name in enumerate(("kp", "ki", "kd"))},
                                   name="c1_scheduled_profile_tuned_pid")
        self.pid.reset(int(batch_size))

    def act(self, measured, reference, applied, tick=0):
        if tick == 100 and self.switch_mask.any():
            for index, name in enumerate(("kp", "ki", "kd")):
                self.pid.gains[name][self.switch_mask] = self.episode_switch[self.switch_mask, index, :]
        return self.pid.act(measured, reference, applied, tick)
