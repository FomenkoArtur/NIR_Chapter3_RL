"""Deterministic, paired rollout environment for the C1 synthetic family."""

from __future__ import annotations

import numpy as np

import plant_c1 as Plant

HORIZON = 160
SCENARIOS = ("S1", "S2", "S3", "S4", "S5")
SWITCH_TICK = 100
WHITE_NOISE_STD = 0.01
AR_PHI = 0.70
AR_INNOVATION_STD = 0.01
QUANTIZATION_STEP = 0.002
FALSE_ACTION_LIMIT = 0.10
QUIET_ERROR_LIMIT = 0.03


def _validate_scenarios(scenarios, batch):
    values = tuple(scenarios)
    if len(values) != batch or any(value not in SCENARIOS for value in values):
        raise ValueError(f"scenarios must contain {batch} names from {SCENARIOS}")
    return values


def _stack_params(parts):
    if not parts:
        raise ValueError("at least one profile is required")
    return {key: np.concatenate([part[key] for part in parts], axis=0)
            for key in parts[0]}


class C1Environment:
    """B independent plants with explicit actuator, sensor, and profile switching."""

    def __init__(self, params, scenarios, noise_seeds, horizon=HORIZON, switch_params=None):
        Plant.validate_params(params)
        self.params = {key: np.asarray(value).copy() for key, value in params.items()}
        self.batch = self.params["K"].shape[0]
        if int(horizon) != horizon or horizon < 2:
            raise ValueError("horizon must be an integer >= 2")
        self.horizon = int(horizon)
        self.scenarios = _validate_scenarios(scenarios, self.batch)
        self.switch_mask = np.asarray([name == "S5" for name in self.scenarios], dtype=bool)
        if self.switch_mask.any():
            if switch_params is None:
                raise ValueError("S5 requires a separately sampled switch_params batch")
            Plant.validate_params(switch_params)
            if switch_params["K"].shape != self.params["K"].shape:
                raise ValueError("switch_params must match the initial profile batch shape")
            if not np.array_equal(switch_params["class_id"], self.params["class_id"]):
                raise ValueError("S5 profile changes must preserve each channel's dynamic class")
            self.switch_params = {key: np.asarray(value).copy() for key, value in switch_params.items()}
        else:
            self.switch_params = None
        seeds = np.asarray(noise_seeds)
        if (seeds.shape != (self.batch,) or not np.isfinite(seeds).all()
                or np.any(seeds != np.floor(seeds))):
            raise ValueError("noise_seeds must contain one integer seed per profile row")
        self.noise_seeds = seeds.astype(np.int64)
        self.reference = np.stack([Plant.setpoint_profile(self.horizon, name) for name in self.scenarios])
        self.disturbance = np.stack([Plant.disturbance_profile(name, self.horizon)
                                     for name in self.scenarios])
        self.state = Plant.initial_state(self.params)
        self.applied_input = np.zeros((self.batch, Plant.N_X), dtype=float)
        self.previous_request = np.zeros_like(self.applied_input)
        self.sensor_ar = np.zeros_like(self.applied_input)
        self.rngs = [np.random.default_rng(int(seed)) for seed in self.noise_seeds]
        self.tick = 0
        shape = (self.batch, self.horizon, Plant.N_X)
        self.measured = np.zeros(shape, dtype=float)
        self.true_output = np.zeros(shape, dtype=float)
        self.measured_error = np.zeros(shape, dtype=float)
        self.true_error = np.zeros(shape, dtype=float)
        self.requested = np.zeros(shape, dtype=float)
        self.applied = np.zeros(shape, dtype=float)
        self._observe()

    @classmethod
    def from_profiles(cls, profiles, scenarios, noise_seeds, horizon=HORIZON,
                      switch_profiles=None):
        switch_params = None if switch_profiles is None else _stack_params(switch_profiles)
        return cls(_stack_params(profiles), scenarios, noise_seeds, horizon, switch_params)

    def _switch_profile_if_due(self):
        if self.tick != SWITCH_TICK or self.switch_params is None or not self.switch_mask.any():
            return
        for key in self.params:
            replacement = self.switch_params[key]
            if self.params[key].ndim == 1:
                self.params[key] = np.where(self.switch_mask, replacement, self.params[key])
            else:
                mask = self.switch_mask.reshape((self.batch,) + (1,) * (self.params[key].ndim - 1))
                self.params[key] = np.where(mask, replacement, self.params[key])

    def _observe(self):
        tick = self.tick
        true_value = Plant.outputs(
            self.state, self.applied_input, self.disturbance[:, tick], tick, self.params)
        for row, rng in enumerate(self.rngs):
            innovation = rng.normal(0.0, AR_INNOVATION_STD, Plant.N_X)
            self.sensor_ar[row] = AR_PHI * self.sensor_ar[row] + innovation
            measured = (true_value[row]
                        + rng.normal(0.0, WHITE_NOISE_STD, Plant.N_X)
                        + self.sensor_ar[row])
            measured = np.round(measured / QUANTIZATION_STEP) * QUANTIZATION_STEP
            self.true_output[row, tick] = true_value[row]
            self.measured[row, tick] = measured
        self.true_error[:, tick] = self.true_output[:, tick] - self.reference[:, tick]
        self.measured_error[:, tick] = self.measured[:, tick] - self.reference[:, tick]

    def step(self, requested):
        """Apply one bounded request and advance the plant by one sample."""
        if self.tick >= self.horizon - 1:
            raise RuntimeError("episode is already at its final sample")
        requested = np.asarray(requested, dtype=float)
        expected = (self.batch, Plant.N_X)
        if requested.shape != expected or not np.isfinite(requested).all():
            raise ValueError(f"requested action must be finite with shape {expected}")
        tick = self.tick
        limited_request = Plant.apply_actuator(requested, self.previous_request)
        tau = self.params["actuator_tau"]
        alpha = np.where(tau > 0.0, np.exp(-1.0 / np.maximum(tau, 1e-12)), 0.0)
        lagged_target = alpha * self.applied_input + (1.0 - alpha) * limited_request
        actual_slew = np.clip(lagged_target - self.applied_input, -Plant.DU_MAX, Plant.DU_MAX)
        next_applied = np.clip(self.applied_input + actual_slew, -Plant.U_MAX, Plant.U_MAX)
        self.requested[:, tick] = limited_request
        self.applied[:, tick] = next_applied
        self.previous_request = limited_request
        self.state = Plant.advance(self.state, next_applied, self.disturbance[:, tick], tick, self.params)
        self.applied_input = next_applied
        self.tick += 1
        self._switch_profile_if_due()
        self._observe()
        return self.measured_error[:, self.tick].copy()


def profile_metrics(env):
    """Return scenario-level metrics; independent profile is the reporting unit."""
    results = []
    for row, scenario in enumerate(env.scenarios):
        e = env.true_error[row]
        measured_e = env.measured_error[row]
        u = env.applied[row, :env.horizon - 1]
        finite = (np.isfinite(e).all() and np.isfinite(u).all())
        divergence = (not finite or np.max(np.abs(e)) > 1e3 or np.max(np.abs(u)) > Plant.U_MAX + 1e-9)
        start = 40 if scenario != "S4" else 40
        tail = e[-20:]
        quiet = (np.abs(measured_e[start:env.horizon - 1]) <= QUIET_ERROR_LIMIT)
        false_action = ((np.abs(u[start:]) > FALSE_ACTION_LIMIT) & quiet).mean()
        result = {
            "scenario": scenario,
            "divergence": bool(divergence),
            "IAE": float(np.abs(e).sum()) if finite else float("inf"),
            "tail_bias": float(np.abs(np.mean(tail, axis=0)).mean()) if finite else float("inf"),
            "tail_mae": float(np.abs(tail).mean()) if finite else float("inf"),
            "FA": float(false_action),
            "max_abs_u": float(np.max(np.abs(u))) if finite else float("inf"),
            "max_abs_du": float(np.max(np.abs(np.diff(u, axis=0)))) if finite and len(u) > 1 else 0.0,
            "K_true": np.mean(np.abs(env.true_error[row]), axis=1).tolist(),
            "K_measured": np.mean(np.abs(env.measured_error[row]), axis=1).tolist(),
        }
        results.append(result)
    return results


def run_controller(env, controller):
    """Run a resettable controller on an already-created paired-seed environment."""
    if not hasattr(controller, "reset") or not hasattr(controller, "act"):
        raise TypeError("controller must implement reset(batch_size) and act(measured, reference, applied, tick)")
    controller.reset(env.batch)
    for tick in range(env.horizon - 1):
        request = controller.act(env.measured[:, tick], env.reference[:, tick],
                                 env.applied_input, tick)
        env.step(request)
    return profile_metrics(env)
