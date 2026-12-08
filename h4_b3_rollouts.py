"""Split-safe rollout environment for the separate B3 reduced-model study."""

from __future__ import annotations

import hashlib

import numpy as np

import plant_reduced as R
from h4_b3_experts import BASE_PRODUCT
from tools.qualify_b3_reduced_family import (
    DELAY_GRID_TICKS,
    FROZEN_FAMILY_K_EXPANSION_FACTOR,
    FROZEN_FAMILY_TAU_EXPANSION_FACTOR,
    FROZEN_FAMILY_THETA_EXPANSION_FACTOR,
    sample_identified_profiles,
)


SCENARIOS = ("S1", "S2", "S3", "S4", "S5")
ACTION_SLEW = 0.25
U_MAX = 1.0
SENSOR_AR_DEFAULT = 0.35


def _profile_hash(values):
    digest = hashlib.sha256()
    for key in sorted(values):
        value = np.ascontiguousarray(values[key])
        digest.update(key.encode("utf-8"))
        digest.update(value.dtype.str.encode("ascii"))
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(value.tobytes())
    return digest.hexdigest()


def _reduced_signature(params, identification):
    base = R.product_params(BASE_PRODUCT, 1, level=0, identification=identification, regime_tick=70)
    batch = params["K"].shape[0]
    base_k = np.broadcast_to(base["K"], (batch, R.N_X))
    base_t1 = np.broadcast_to(base["T1"], (batch, R.N_X))
    base_t2 = np.broadcast_to(base["T2"], (batch, R.N_X))
    coupling = params["coupling"] - np.eye(R.N_X, dtype=float)[None, :, :]
    coupling_size = np.sum(np.abs(coupling), axis=2) / max(R.MAX_COUPLING_ROW_SUM, 1e-8)
    sensor = (np.log(np.maximum(params["sensor_std"] / R.DEFAULT_SENSOR_STD, 1e-8))
              + (params["sensor_ar"] - SENSOR_AR_DEFAULT) / 0.65
              + params["sensor_bias"] / 0.02
              + params["sensor_quantization"] / 0.02) / 4.0
    blocks = (
        np.log(np.maximum(params["K"] / np.maximum(base_k, 1e-8), 1e-8)),
        np.log(np.maximum(params["T1"] / np.maximum(base_t1, 1e-8), 1e-8)),
        np.log(np.maximum(params["T2"] / np.maximum(base_t2, 1e-8), 1e-8)),
        params["theta"] / max(R.MAX_DELAY, 1),
        coupling_size + 0.5 * (params["control_polarity"] - 1.0),
        sensor,
    )
    return np.clip(np.concatenate(blocks, axis=1), -4.0, 4.0).astype(np.float32)


def _colored_noise(rng, batch, horizon, ar):
    white = rng.standard_normal((batch, horizon, R.N_X))
    result = np.empty_like(white)
    result[:, 0] = white[:, 0]
    scale = np.sqrt(np.maximum(1.0 - ar ** 2, 0.0))
    for tick in range(1, horizon):
        result[:, tick] = ar * result[:, tick - 1] + scale * white[:, tick]
    return result


class B3ReducedRolloutEnvironment:
    """Batched stable reduced plant with delayed measurements and actuator-only limits."""

    def __init__(self, level, batch_size, seed, adr_progress=0.0, horizon=140,
                 split="train", profile_seed=None, disturbance_seed=None,
                 sensor_seed=None, scenario_names=None, setpoint_excitation=False,
                 identification=None, identification_path=None, expansion_factor=2.0,
                 range_mode="legacy_pooled",
                 k_expansion_factor=FROZEN_FAMILY_K_EXPANSION_FACTOR,
                 tau_expansion_factor=FROZEN_FAMILY_TAU_EXPANSION_FACTOR,
                 theta_expansion_factor=FROZEN_FAMILY_THETA_EXPANSION_FACTOR,
                 theta_zero_floor_ticks=DELAY_GRID_TICKS):
        if level not in (0, 1):
            raise ValueError("B3 reduced rollout supports levels 0 and 1; full ODE is Level 2")
        if int(batch_size) != batch_size or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if int(horizon) != horizon or horizon < 2:
            raise ValueError("horizon must be an integer of at least two ticks")
        if not np.isfinite(adr_progress) or not 0.0 <= adr_progress <= 1.0:
            raise ValueError("adr_progress must be in [0, 1]")
        if split not in ("train", "validation", "development", "family_qualification"):
            raise ValueError("control/final splits are not available to the B3 rollout environment")
        if identification is None:
            if identification_path is None:
                raise ValueError("B3 rollouts require the frozen full-ODE identification report")
            identification = R.load_identification(identification_path)
        self.level, self.batch_size, self.horizon = int(level), int(batch_size), int(horizon)
        self.seed, self.adr_progress, self.split = int(seed), float(adr_progress), split
        self.identification = identification
        self.seeds = {
            "profile": self.seed if profile_seed is None else int(profile_seed),
            "disturbance": self.seed + 100_003 if disturbance_seed is None else int(disturbance_seed),
            "sensor": self.seed + 200_003 if sensor_seed is None else int(sensor_seed),
        }
        self.profile_rng = np.random.default_rng(self.seeds["profile"])
        self.disturbance_rng = np.random.default_rng(self.seeds["disturbance"])
        self.sensor_rng = np.random.default_rng(self.seeds["sensor"])
        if range_mode == "legacy_pooled":
            effective_expansion = 1.0 + float(adr_progress) * (float(expansion_factor) - 1.0)
            self.expansion_factor = effective_expansion
            self.expansion_factors = {"K": effective_expansion, "T1_T2": effective_expansion,
                                      "theta": effective_expansion}
            sample_options = {"expansion_factor": effective_expansion,
                              "range_mode": range_mode,
                              "theta_zero_floor_ticks": theta_zero_floor_ticks}
        elif range_mode == "source_relative":
            effective_factors = {
                "k_expansion_factor": 1.0 + float(adr_progress) * (float(k_expansion_factor) - 1.0),
                "tau_expansion_factor": 1.0 + float(adr_progress) * (float(tau_expansion_factor) - 1.0),
                "theta_expansion_factor": 1.0 + float(adr_progress) * (float(theta_expansion_factor) - 1.0),
                "range_mode": range_mode,
                "theta_zero_floor_ticks": theta_zero_floor_ticks,
            }
            self.expansion_factor = 1.0 + float(adr_progress) * (float(expansion_factor) - 1.0)
            self.expansion_factors = {
                "K": effective_factors["k_expansion_factor"],
                "T1_T2": effective_factors["tau_expansion_factor"],
                "theta": effective_factors["theta_expansion_factor"],
            }
            sample_options = {"expansion_factor": None, **effective_factors}
        else:
            raise ValueError("range_mode must be legacy_pooled or source_relative")
        self.params, provenance, self.parameter_bounds = sample_identified_profiles(
            identification, self.batch_size, self.seeds["profile"], self.level,
            **sample_options)
        if scenario_names is None:
            scenario_names = [SCENARIOS[index % len(SCENARIOS)]
                              for index in self.disturbance_rng.permutation(self.batch_size)]
        self.scenario_names = list(scenario_names)
        if len(self.scenario_names) != self.batch_size or any(name not in SCENARIOS for name in self.scenario_names):
            raise ValueError("scenario_names must contain one B3 scenario per profile")
        self.product_names = [row["source_product"] for row in provenance]
        self.disturbances = np.stack([
            R.scenario_profile(name, self.horizon, t0=min(40, self.horizon - 1))
            for name in self.scenario_names
        ])
        self.onset = np.full(self.batch_size, min(40, self.horizon - 1), dtype=np.int64)
        self.setpoint = np.zeros((self.batch_size, self.horizon, R.N_X), dtype=float)
        self.setpoint_excitation = bool(setpoint_excitation)
        if self.setpoint_excitation:
            signs = self.profile_rng.choice((-1.0, 1.0), size=(self.batch_size, R.N_X))
            if self.horizon >= 37:
                start, middle, end = 12, 24, 36
            else:
                start = max(1, self.horizon // 3)
                middle = max(start + 1, 2 * self.horizon // 3)
                end = self.horizon - 1
            active = np.asarray([name != "S4" for name in self.scenario_names])
            self.setpoint[:, start:middle] = 0.12 * signs[:, None, :] * active[:, None, None]
            self.setpoint[:, middle:end] = -0.12 * signs[:, None, :] * active[:, None, None]
            self.onset = np.where(active, np.minimum(self.onset, start), self.onset)
        self.x_star = R.nominal_program(
            self.params, self.horizon, reference_offsets=self.setpoint)
        self.state = R.initial_state(self.params)
        self.sensor_noise = _colored_noise(
            self.sensor_rng, self.batch_size, self.horizon, self.params["sensor_ar"])
        self.tick = 0
        self.previous_applied = np.zeros((self.batch_size, R.N_X), dtype=float)
        self.applied_history = np.zeros((self.batch_size, self.horizon, R.N_X), dtype=float)
        self.true_history = np.zeros_like(self.applied_history)
        self.measured_history = np.zeros_like(self.applied_history)
        self.diverged = np.zeros(self.batch_size, dtype=bool)
        self.privileged = _reduced_signature(self.params, identification)
        self.profile_hashes = []
        for index in range(self.batch_size):
            fingerprint = {key: value[index:index + 1] for key, value in self.params.items()}
            fingerprint["scenario"] = np.asarray([self.scenario_names[index]])
            fingerprint["setpoint"] = self.setpoint[index:index + 1]
            self.profile_hashes.append(_profile_hash(fingerprint))
        self._observe()

    @property
    def measurement(self):
        return self.measured_history[:, self.tick]

    @property
    def true_output(self):
        return self.true_history[:, self.tick]

    def _observe(self):
        truth = R.outputs(self.state, self.previous_applied, self.disturbances[:, self.tick],
                          float(self.tick), self.params) - self.x_star[:, self.tick]
        measured = (truth + self.params["sensor_bias"]
                    + self.params["sensor_std"] * self.sensor_noise[:, self.tick])
        quantization = self.params["sensor_quantization"]
        measured = np.where(quantization > 0.0,
                            np.round(measured / np.maximum(quantization, 1e-12)) * quantization,
                            measured)
        self.true_history[:, self.tick] = truth
        self.measured_history[:, self.tick] = measured

    def step(self, requested):
        requested = np.asarray(requested, dtype=float)
        expected = (self.batch_size, R.N_X)
        if requested.shape != expected or not np.isfinite(requested).all():
            raise ValueError(f"requested action must be finite with shape {expected}")
        if self.tick >= self.horizon - 1:
            raise RuntimeError("rollout horizon is exhausted")
        applied = R.apply_actuator(requested, self.previous_applied, u_max=U_MAX, du_max=ACTION_SLEW)
        self.applied_history[:, self.tick] = applied
        self.state = R.advance(
            self.state, applied, self.disturbances[:, self.tick], float(self.tick), self.params)
        self.previous_applied = applied
        self.tick += 1
        self._observe()
        finite = (np.isfinite(self.true_output).all(axis=1)
                  & np.isfinite(self.measurement).all(axis=1))
        magnitude = np.maximum(np.abs(self.true_output).max(axis=1),
                               np.abs(self.measurement).max(axis=1))
        self.diverged |= ~finite | (magnitude > 1e6)
        self.true_history[:, self.tick] = np.nan_to_num(
            self.true_history[:, self.tick], nan=0.0, posinf=1e6, neginf=-1e6)
        self.measured_history[:, self.tick] = np.nan_to_num(
            self.measured_history[:, self.tick], nan=0.0, posinf=1e6, neginf=-1e6)
        self.previous_applied[self.diverged] = 0.0
        return self.measurement.copy(), self.true_output.copy(), applied.copy()


__all__ = ["ACTION_SLEW", "B3ReducedRolloutEnvironment", "SCENARIOS", "U_MAX"]
