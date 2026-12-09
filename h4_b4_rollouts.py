"""Deterministic NumPy rollouts for the preregistered B4 reduced plants."""

from __future__ import annotations

import hashlib

import numpy as np

import plant_reduced_b4 as B4
from h4_b4_experts import FROZEN_RANGES

SCENARIOS = ("S1", "S2", "S3", "S4", "S5")
HORIZON = 140
SENSOR_AR = 0.35
IDLE_THRESHOLD = 0.10
ERROR_QUIET_BAND = 0.02
REFERENCE_SETTLE_TICKS = 10
DISTURBED_CHANNELS = {"S1": (0,), "S2": (5,), "S3": (7,), "S4": (), "S5": (6,)}


def _profile_hash(params, index):
    digest = hashlib.sha256()
    for key in sorted(params):
        value = np.ascontiguousarray(params[key][index])
        digest.update(key.encode("utf-8"))
        digest.update(value.dtype.str.encode("ascii"))
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(value.tobytes())
    return digest.hexdigest()


def sample_b4_profiles(seed, count, level=0):
    if int(seed) != seed or seed < 0:
        raise ValueError("profile seed must be a nonnegative integer")
    if int(count) != count or count < 1:
        raise ValueError("count must be a positive integer")
    profiles = [B4.sample_profile(np.random.default_rng(int(seed) + offset),
                                  level=level, ranges=FROZEN_RANGES)
                for offset in range(int(count))]
    return {key: np.concatenate([profile[key] for profile in profiles], axis=0)
            for key in profiles[0]}


def expand_profile_scenarios(params, scenario_names, sensor_seed_start):
    """Repeat base profiles over scenarios and assign distinct paired noise seeds."""
    scenario_names = tuple(scenario_names)
    if not scenario_names or any(name not in SCENARIOS for name in scenario_names):
        raise ValueError("scenario_names must be a nonempty subset of registered B4 scenarios")
    batch = params["K"].shape[0]
    expanded = {key: np.repeat(value, len(scenario_names), axis=0).copy()
                for key, value in params.items()}
    scenarios = [name for _ in range(batch) for name in scenario_names]
    sensor_seeds = [int(sensor_seed_start) + profile * len(scenario_names) + scenario_index
                    for profile in range(batch) for scenario_index in range(len(scenario_names))]
    base_profile_indices = np.repeat(np.arange(batch, dtype=np.int64), len(scenario_names))
    return expanded, scenarios, sensor_seeds, base_profile_indices


def _colored_noise(rng, horizon):
    white = rng.standard_normal((horizon, B4.N_X))
    result = np.empty_like(white)
    result[0] = white[0]
    scale = np.sqrt(1.0 - SENSOR_AR ** 2)
    for tick in range(1, horizon):
        result[tick] = SENSOR_AR * result[tick - 1] + scale * white[tick]
    return B4.SENSOR_STD * result


def _reference_stable_mask(reference):
    change_ticks = np.flatnonzero(np.any(np.abs(np.diff(reference, axis=0)) > 0.0, axis=1)) + 1
    stable = np.ones(reference.shape[0], dtype=bool)
    for tick in change_ticks:
        stable[tick:min(tick + REFERENCE_SETTLE_TICKS, len(stable))] = False
    return stable


class B4RolloutEnvironment:
    """Batched level-0/1 plant; no policy or controller receives hidden parameters."""

    def __init__(self, params, scenario_names, sensor_seeds, horizon=HORIZON,
                 split="development", candidate_frozen=False):
        if int(horizon) != horizon or horizon < 2:
            raise ValueError("horizon must be an integer of at least two ticks")
        if split not in ("design", "qualification", "development", "train", "validation",
                         "sanity", "control", "final", "transfer"):
            raise ValueError("unknown B4 data split")
        if split in ("control", "final", "transfer") and not candidate_frozen:
            raise ValueError(f"{split} data are sealed until a single candidate is frozen")
        B4.validate_params(params)
        batch = params["K"].shape[0]
        self.scenario_names = list(scenario_names)
        if len(self.scenario_names) != batch or any(name not in SCENARIOS for name in self.scenario_names):
            raise ValueError("scenario_names must provide one registered scenario per profile")
        if len(sensor_seeds) != batch or any(int(seed) != seed or seed < 0 for seed in sensor_seeds):
            raise ValueError("sensor_seeds must contain one nonnegative integer per profile")
        self.params = {key: np.asarray(value).copy() for key, value in params.items()}
        self.batch_size, self.horizon, self.split = batch, int(horizon), split
        self.sensor_seeds = [int(seed) for seed in sensor_seeds]
        self.profile_ids = [_profile_hash(self.params, index) for index in range(batch)]
        self.disturbances = np.stack([
            B4.scenario_profile(name, self.horizon, t0=min(40, self.horizon - 1))
            for name in self.scenario_names
        ])
        reference = B4.setpoint_profile(self.horizon)
        self.setpoint = np.broadcast_to(reference, (batch, self.horizon, B4.N_X)).copy()
        self.reference_stable = np.broadcast_to(_reference_stable_mask(reference),
                                                (batch, self.horizon)).copy()
        self.noise = np.stack([
            _colored_noise(np.random.default_rng(seed), self.horizon)
            for seed in self.sensor_seeds
        ])
        self.state = B4.initial_state(self.params)
        self.previous_applied = np.zeros((batch, B4.N_X), dtype=float)
        self.true_history = np.zeros((batch, self.horizon, B4.N_X), dtype=float)
        self.true_error_history = np.zeros_like(self.true_history)
        self.measured_history = np.zeros_like(self.true_history)
        self.error_history = np.zeros_like(self.true_history)
        self.applied_history = np.zeros_like(self.true_history)
        self.diverged = np.zeros(batch, dtype=bool)
        self.tick = 0
        self._observe()

    @property
    def measurement(self):
        return self.measured_history[:, self.tick]

    @property
    def true_output(self):
        return self.true_history[:, self.tick]

    @property
    def error(self):
        return self.error_history[:, self.tick]

    def _observe(self):
        truth = B4.outputs(self.state, self.previous_applied, self.disturbances[:, self.tick],
                           float(self.tick), self.params)
        measured = truth + self.noise[:, self.tick]
        self.true_history[:, self.tick] = truth
        self.true_error_history[:, self.tick] = truth - self.setpoint[:, self.tick]
        self.measured_history[:, self.tick] = measured
        self.error_history[:, self.tick] = measured - self.setpoint[:, self.tick]

    def step(self, requested):
        requested = np.asarray(requested, dtype=float)
        expected = (self.batch_size, B4.N_X)
        if requested.shape != expected or not np.isfinite(requested).all():
            raise ValueError(f"requested action must be finite with shape {expected}")
        if self.tick >= self.horizon - 1:
            raise RuntimeError("B4 rollout horizon is exhausted")
        safe_state = self.state.copy()
        already_diverged = self.diverged.copy()
        requested = np.where(already_diverged[:, None], self.previous_applied, requested)
        applied = B4.apply_actuator(requested, self.previous_applied,
                                    u_max=B4.U_MAX, du_max=B4.DU_MAX)
        proposed_state = B4.advance(self.state, applied, self.disturbances[:, self.tick],
                                   float(self.tick), self.params)
        finite_state = np.isfinite(proposed_state).all(axis=1)
        state_magnitude = np.max(np.nan_to_num(np.abs(proposed_state), nan=1e6, posinf=1e6), axis=1)
        self.diverged |= ~finite_state | (state_magnitude > 1e6)
        self.state = np.where(self.diverged[:, None], safe_state, proposed_state)
        applied[self.diverged] = 0.0
        self.applied_history[:, self.tick] = applied
        self.previous_applied = applied
        self.tick += 1
        self._observe()
        finite = (np.isfinite(self.true_output).all(axis=1)
                  & np.isfinite(self.measurement).all(axis=1)
                  & np.isfinite(self.error).all(axis=1))
        magnitude = np.maximum(np.abs(self.true_output).max(axis=1),
                                np.abs(self.measurement).max(axis=1))
        self.diverged |= ~finite | (magnitude > 1e6)
        self.true_history[:, self.tick] = np.nan_to_num(
            self.true_history[:, self.tick], nan=0.0, posinf=1e6, neginf=-1e6)
        self.measured_history[:, self.tick] = np.nan_to_num(
            self.measured_history[:, self.tick], nan=0.0, posinf=1e6, neginf=-1e6)
        self.error_history[:, self.tick] = np.nan_to_num(
            self.error_history[:, self.tick], nan=0.0, posinf=1e6, neginf=-1e6)
        self.previous_applied[self.diverged] = 0.0
        return self.measurement.copy(), self.true_output.copy(), applied.copy()

    def episode_rows(self, masked_channels=None):
        """Return profile-level diagnostics; disturbance channels are not counted as false actions."""
        rows = []
        for index, scenario in enumerate(self.scenario_names):
            disturbed = np.asarray(DISTURBED_CHANNELS[scenario], dtype=int)
            quiet = np.ones(B4.N_X, dtype=bool)
            quiet[disturbed] = False
            if masked_channels is not None:
                quiet &= np.asarray(masked_channels[index], dtype=bool)
            action_ticks = slice(0, self.horizon - 1)
            eligible = (self.reference_stable[index, action_ticks, None]
                        & (np.abs(self.true_error_history[index, action_ticks]) <= ERROR_QUIET_BAND))
            eligible &= quiet[None, :]
            applied = self.applied_history[index, action_ticks]
            false_action = ((np.abs(applied) > IDLE_THRESHOLD) & eligible)
            denominator = int(eligible.sum())
            applied_changes = np.diff(np.concatenate((np.zeros((1, B4.N_X)),
                                                      applied), axis=0), axis=0)
            rows.append({
                "profile_id": self.profile_ids[index],
                "scenario": scenario,
                "IAE": float(np.abs(self.error_history[index]).sum()),
                "static": float(np.abs(self.error_history[index, -20:]).mean()),
                "FA": float(false_action.sum() / denominator) if denominator else None,
                "FA_numerator": int(false_action.sum()),
                "FA_denominator": denominator,
                "max_abs_u": float(np.abs(applied).max()),
                "saturation_fraction": float(np.mean(np.abs(applied) >= B4.U_MAX - 1e-12)),
                "slew_limit_fraction": float(np.mean(np.abs(applied_changes) >= B4.DU_MAX - 1e-12)),
                "diverged": bool(self.diverged[index]),
            })
        return rows


__all__ = ["B4RolloutEnvironment", "DISTURBED_CHANNELS", "ERROR_QUIET_BAND", "HORIZON",
           "IDLE_THRESHOLD", "REFERENCE_SETTLE_TICKS", "SCENARIOS", "SENSOR_AR",
           "expand_profile_scenarios", "sample_b4_profiles"]