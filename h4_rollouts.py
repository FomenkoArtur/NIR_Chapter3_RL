"""Deterministic, split-safe H4 rollout collection for levels 0, 1, and 2.

The collector exposes only measured output history and actually applied commands
to the policy. Plant parameters and noiseless outputs are retained as training
labels/diagnostics and never passed through the policy inference call.
"""

from __future__ import annotations

import hashlib

import numpy as np
import torch

import ode_scenarios as Sc
import plant_batch as PB
import plant_equations as O
import plant_fopdt as F
from config import T_START, T_TOTAL
from h4_policy import H4CNN, fopdt_profile_signature, ode_profile_signature


SCENARIOS = ("S1", "S2", "S3", "S4")
DECISIONS = T_TOTAL - 1
ACTION_SLEW = 0.25


def _profile_hash(params):
    digest = hashlib.sha256()
    for key in sorted(params):
        value = np.ascontiguousarray(params[key])
        digest.update(key.encode("utf-8"))
        digest.update(value.dtype.str.encode("ascii"))
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(value.tobytes())
    return digest.hexdigest()


def _colored_noise(rng, batch, horizon, channels, rho):
    white = rng.standard_normal((batch, horizon, channels))
    result = np.empty_like(white)
    result[:, 0] = white[:, 0]
    scale = np.sqrt(np.maximum(1.0 - rho ** 2, 0.0))
    for tick in range(1, horizon):
        result[:, tick] = rho * result[:, tick - 1] + scale * white[:, tick]
    return result


def _scenario_batch(level, scenario_names, horizon):
    batch = len(scenario_names)
    disturbances = np.zeros((batch, horizon, F.N_X), dtype=float)
    onset = np.full(batch, T_START, dtype=np.int64)
    for index, name in enumerate(scenario_names):
        if level == 2:
            disturbances[index] = Sc.scenario(name, T=horizon)[0]
            if name != "S4":
                nonzero = np.flatnonzero(np.max(np.abs(disturbances[index]), axis=1) > 0.0)
                if nonzero.size:
                    onset[index] = nonzero[0]
            continue
        t0 = min(40, horizon - 1)
        onset[index] = t0
        channel = {"S1": 0, "S2": 5, "S3": 7}.get(name)
        if name == "S1":
            disturbances[index, :, channel] = F.disturbance_profile(
                "ramp", 0.5, t0, horizon, channel)[..., channel]
        elif name == "S2":
            disturbances[index, :, channel] = F.disturbance_profile(
                "pulse", 1.0, t0, horizon, channel)[..., channel]
        elif name == "S3":
            disturbances[index, :, channel] = F.disturbance_profile(
                "step", 0.5, t0, horizon, channel)[..., channel]
    return disturbances, onset


class H4RolloutEnvironment:
    """Batched NumPy simulator adapter for the preregistered H4 plant ladder."""

    def __init__(self, level, batch_size, seed, adr_progress=0.0, horizon=T_TOTAL,
                 split="train", profile_seed=None, disturbance_seed=None,
                 sensor_seed=None, scenario_names=None, setpoint_excitation=False):
        if level not in (0, 1, 2):
            raise ValueError("level must be 0, 1, or 2")
        if int(batch_size) != batch_size or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if int(horizon) != horizon or horizon < 2:
            raise ValueError("horizon must be an integer of at least two ticks")
        if split not in ("train", "validation", "development", "family_qualification"):
            raise ValueError("final/control splits are not available to the rollout collector")
        if not np.isfinite(adr_progress) or not 0.0 <= adr_progress <= 1.0:
            raise ValueError("adr_progress must be in [0, 1]")
        self.level, self.batch_size, self.horizon = int(level), int(batch_size), int(horizon)
        self.seed, self.adr_progress, self.split = int(seed), float(adr_progress), split
        self.seeds = {
            "profile": self.seed if profile_seed is None else int(profile_seed),
            "disturbance": self.seed + 100_003 if disturbance_seed is None else int(disturbance_seed),
            "sensor": self.seed + 200_003 if sensor_seed is None else int(sensor_seed),
        }
        self.profile_rng = np.random.default_rng(self.seeds["profile"])
        self.disturbance_rng = np.random.default_rng(self.seeds["disturbance"])
        self.sensor_rng = np.random.default_rng(self.seeds["sensor"])
        if scenario_names is None:
            self.scenario_names = [SCENARIOS[index % len(SCENARIOS)]
                                   for index in self.disturbance_rng.permutation(self.batch_size)]
        else:
            self.scenario_names = list(scenario_names)
            if len(self.scenario_names) != self.batch_size or any(
                    name not in SCENARIOS for name in self.scenario_names):
                raise ValueError("scenario_names must contain one declared scenario per profile")
        self.disturbances, self.onset = _scenario_batch(self.level, self.scenario_names, self.horizon)
        self.setpoint = np.zeros((self.batch_size, self.horizon, F.N_X), dtype=float)
        self.setpoint_excitation = bool(setpoint_excitation)
        if self.setpoint_excitation:
            if self.level not in (0, 1):
                raise ValueError("step-reference excitation is defined only for FOPDT levels 0 and 1")
            signs = self.profile_rng.choice((-1.0, 1.0), size=(self.batch_size, F.N_X))
            if self.horizon >= 37:
                start, middle, end = 12, 24, 36
            else:
                start = max(1, self.horizon // 3)
                middle = max(start + 1, 2 * self.horizon // 3)
                end = self.horizon - 1
            excited_profiles = np.asarray([name != "S4" for name in self.scenario_names])
            self.setpoint[:, start:middle] = (0.12 * signs[:, None, :]
                                               * excited_profiles[:, None, None])
            self.setpoint[:, middle:end] = (-0.12 * signs[:, None, :]
                                             * excited_profiles[:, None, None])
            self.onset = np.where(excited_profiles, np.minimum(self.onset, start), self.onset)
        self.tick = 0
        self.previous_applied = np.zeros((self.batch_size, F.N_X), dtype=float)
        self.applied_history = np.zeros((self.batch_size, self.horizon, F.N_X), dtype=float)
        self.true_history = np.zeros((self.batch_size, self.horizon, F.N_X), dtype=float)
        self.measured_history = np.zeros_like(self.true_history)
        self.diverged = np.zeros(self.batch_size, dtype=bool)

        if self.level in (0, 1):
            self.params = F.sample_params(self.profile_rng, self.batch_size, level=self.level,
                                          split=self.split, adr_progress=self.adr_progress)
            self.state = F.initial_state(self.params)
            self.sensor_noise = F.colored_sensor_noise(
                self.sensor_rng.standard_normal((self.batch_size, self.horizon, F.N_X)),
                self.params.get("sensor_ar", np.full((self.batch_size, F.N_X), 0.65)))
            self.sensor_bias = self.params.get("sensor_bias", np.zeros((self.batch_size, F.N_X)))
            self.sensor_multiplier = self.params.get("sensor_noise_multiplier", np.ones(self.batch_size))
            self.sensor_quantization = self.params.get("sensor_quantization", np.zeros((self.batch_size, F.N_X)))
            self.product_names = ["fopdt"] * self.batch_size
            self.privileged = fopdt_profile_signature(self.params)
            self.profile_hashes = []
            for index in range(self.batch_size):
                fingerprint = {key: value[index:index + 1] for key, value in self.params.items()}
                if self.setpoint_excitation:
                    fingerprint["setpoint_schedule"] = self.setpoint[index:index + 1]
                self.profile_hashes.append(_profile_hash(fingerprint))
            self._observe_fopdt()
        else:
            names = [name for name in O.PRODUCTS if name != O.NEW_PRODUCT]
            self.product_names = [names[index] for index in self.profile_rng.integers(0, len(names), self.batch_size)]
            base = [O.product_params(name, 1) for name in self.product_names]
            self.params = {key: np.concatenate([profile[key] for profile in base], axis=0)
                           for key in base[0]}
            if self.adr_progress:
                self.params = O.randomize(self.params, self.profile_rng, strength=self.adr_progress)
            self.delay = self.profile_rng.integers(0, min(3, 1 + int(np.ceil(2 * self.adr_progress))) + 1,
                                           size=(self.batch_size, F.N_X))
            lag_max = 0.5 + 1.0 * self.adr_progress
            self.actuator_tau = self.profile_rng.uniform(0.0, lag_max, (self.batch_size, F.N_X))
            self.actuator_state = np.zeros((self.batch_size, F.N_X), dtype=float)
            self.command_queue = np.zeros((self.batch_size, 3, F.N_X), dtype=float)
            self.sensor_bias = self.profile_rng.uniform(-0.02, 0.02, (self.batch_size, F.N_X))
            self.sensor_ar = self.profile_rng.uniform(0.55, 0.80, (self.batch_size, F.N_X))
            self.sensor_quantization = np.full((self.batch_size, F.N_X), 0.02)
            self.sensor_multiplier = self.profile_rng.uniform(0.5, 1.5, self.batch_size)
            raw_noise = _colored_noise(self.sensor_rng, self.batch_size, self.horizon, F.N_X, self.sensor_ar)
            self.plant = PB.PlantBatch(
                self.params, self.disturbances,
                raw_noise, self.sensor_multiplier, sensor_bias=self.sensor_bias,
                sensor_quantization=self.sensor_quantization)
            self.state = None
            mismatch = {"delay": self.delay, "actuator_tau": self.actuator_tau,
                        "sensor_bias": self.sensor_bias, "sensor_ar": self.sensor_ar,
                        "sensor_quantization": self.sensor_quantization,
                        "sensor_noise_multiplier": self.sensor_multiplier}
            self.privileged = ode_profile_signature(self.params, mismatch=mismatch)
            profile_fingerprint = dict(self.params)
            profile_fingerprint.update({f"mismatch_{key}": value for key, value in mismatch.items()})
            self.profile_hashes = [_profile_hash({key: value[index:index + 1]
                                                  for key, value in profile_fingerprint.items()})
                                   for index in range(self.batch_size)]
            self._observe_ode()

    def _observe_fopdt(self):
        true = F.outputs(self.state, self.previous_applied, self.disturbances[:, self.tick],
                         self.tick, self.params) - self.setpoint[:, self.tick]
        measured = true + self.sensor_bias + 0.04 * self.sensor_multiplier[:, None] * self.sensor_noise[:, self.tick]
        quant = self.sensor_quantization
        measured = np.where(quant > 0.0, np.round(measured / np.maximum(quant, 1e-12)) * quant, measured)
        self.true_history[:, self.tick] = true
        self.measured_history[:, self.tick] = measured

    def _observe_ode(self):
        self.true_history[:, self.tick] = self.plant.Y_TRUE[:, self.tick]
        self.measured_history[:, self.tick] = self.plant.Y[:, self.tick]

    @property
    def measurement(self):
        return self.measured_history[:, self.tick]

    @property
    def true_output(self):
        return self.true_history[:, self.tick]

    def step(self, requested):
        requested = np.asarray(requested, dtype=float)
        expected = (self.batch_size, F.N_X)
        if requested.shape != expected or not np.isfinite(requested).all():
            raise ValueError(f"requested action must be finite with shape {expected}")
        if self.tick >= self.horizon - 1:
            raise RuntimeError("rollout horizon is exhausted")
        bounded = np.clip(requested, -1.0, 1.0)
        applied_command = self.previous_applied + np.clip(
            bounded - self.previous_applied, -ACTION_SLEW, ACTION_SLEW)
        if self.level in (0, 1):
            self.state = F.advance(self.state, applied_command, self.disturbances[:, self.tick],
                                   self.tick, self.params)
            self.previous_applied = applied_command
            self.applied_history[:, self.tick] = applied_command
            self.tick += 1
            self._observe_fopdt()
        else:
            candidate = np.concatenate((applied_command[:, None, :], self.command_queue), axis=1)
            delayed = np.take_along_axis(candidate, self.delay[:, None, :], axis=1)[:, 0, :]
            self.command_queue = candidate[:, :3]
            fraction = np.where(self.actuator_tau > 0.0,
                                1.0 - np.exp(-1.0 / np.maximum(self.actuator_tau, 1e-12)), 1.0)
            self.actuator_state += fraction * (delayed - self.actuator_state)
            self.plant.step(self.actuator_state)
            self.previous_applied = applied_command
            self.applied_history[:, self.tick] = applied_command
            self.tick += 1
            self._observe_ode()
        finite = (np.isfinite(self.true_output).all(axis=1)
                  & np.isfinite(self.measurement).all(axis=1))
        magnitude = np.maximum(np.abs(self.true_output).max(axis=1),
                               np.abs(self.measurement).max(axis=1))
        self.diverged |= ~finite | (magnitude > 1e6)
        self.true_history[:, self.tick] = np.nan_to_num(
            self.true_history[:, self.tick], nan=0.0, posinf=1e6, neginf=-1e6)
        self.measured_history[:, self.tick] = np.nan_to_num(
            self.measured_history[:, self.tick], nan=0.0, posinf=1e6, neginf=-1e6)
        return self.measurement.copy(), self.true_output.copy(), applied_command.copy()


def _raw_expert_target(expert_command, previous_command, du_max, actuator_only=False):
    ratio = (np.asarray(expert_command, dtype=float) - np.asarray(previous_command, dtype=float)) / du_max
    return ratio if actuator_only else np.clip(ratio, -1.0, 1.0)


class H4RolloutCollector:
    """Collect PPO transitions and frozen expert labels from the same visited states."""

    def __init__(self, expert_factory, window=32, gamma=0.98, gae_lambda=0.95,
                 reward_tracking_weight=1.0, reward_effort_weight=0.02,
                 reward_slew_weight=0.10, environment_factory=None):
        if not callable(expert_factory):
            raise TypeError("expert_factory must return a frozen PID/MPC expert controller")
        if int(window) != window or window < 2:
            raise ValueError("window must be an integer of at least two")
        if not 0.0 < gamma <= 1.0 or not 0.0 < gae_lambda <= 1.0:
            raise ValueError("gamma and gae_lambda must be in (0, 1]")
        self.expert_factory = expert_factory
        self.environment_factory = environment_factory or H4RolloutEnvironment
        self.window, self.gamma, self.gae_lambda = int(window), float(gamma), float(gae_lambda)
        self.reward_tracking_weight = float(reward_tracking_weight)
        self.reward_effort_weight = float(reward_effort_weight)
        self.reward_slew_weight = float(reward_slew_weight)

    @torch.no_grad()
    def collect(self, model: H4CNN, level, batch_size, seed, adr_progress=0.0,
                phase="privileged", device="cpu", split="train", horizon=T_TOTAL,
                behavior="policy", seed_streams=None, scenario_names=None,
                setpoint_excitation=None, environment_kwargs=None):
        if phase not in ("privileged", "adaptation", "policy"):
            raise ValueError("phase must be privileged, adaptation, or policy")
        if behavior not in ("policy", "expert"):
            raise ValueError("behavior must be policy or expert")
        device = torch.device(device)
        streams = dict(seed_streams or {})
        unexpected = set(streams).difference({"profile_seed", "disturbance_seed", "sensor_seed"})
        if unexpected:
            raise ValueError(f"unknown environment seed streams: {sorted(unexpected)}")
        if setpoint_excitation is None:
            setpoint_excitation = split == "train" and level in (0, 1)
        env_options = dict(environment_kwargs or {})
        duplicate = set(env_options).intersection({"scenario_names", "setpoint_excitation"})
        if duplicate:
            raise ValueError(f"environment_kwargs cannot override rollout fields: {sorted(duplicate)}")
        env = self.environment_factory(level, batch_size, seed, adr_progress, horizon, split,
                                      scenario_names=scenario_names,
                                      setpoint_excitation=setpoint_excitation, **streams, **env_options)
        expert = self.expert_factory(env)
        if not hasattr(expert, "reset") or not hasattr(expert, "act"):
            raise TypeError("expert controller must implement reset(batch_size) and act(measurement, tick)")
        incremental_request = getattr(expert, "action_interface", None) == "incremental_request"
        if incremental_request and not model.actuator_only:
            raise ValueError("incremental PI experts require an actuator-only H4 action head")
        expert.reset(env.batch_size)
        model = model.to(device).eval()
        batch, channels = env.batch_size, F.N_X
        history = torch.zeros((batch, 2 * channels, self.window), dtype=torch.float32, device=device)
        privileged = torch.as_tensor(env.privileged, dtype=torch.float32, device=device)
        previous = torch.zeros((batch, channels), dtype=torch.float32, device=device)
        history_rows, latent_rows, expert_rows, raw_rows = [], [], [], []
        log_prob_rows, value_rows, reward_rows = [], [], []
        command_rows, true_rows, measured_rows, valid_rows, done_rows = [], [], [], [], []
        for tick in range(env.horizon - 1):
            valid_rows.append(torch.as_tensor(~env.diverged, dtype=torch.bool, device=device))
            measurement = torch.as_tensor(env.measurement, dtype=torch.float32, device=device)
            history = torch.roll(history, shifts=-1, dims=2)
            history[:, :channels, -1] = torch.clamp(measurement, -4.0, 4.0)
            history[:, channels:, -1] = previous
            privileged_arg = privileged if phase == "privileged" else None
            output = model(history, privileged_arg)
            distribution = model.distribution(output)
            already_done = torch.as_tensor(env.diverged, dtype=torch.bool, device=device)
            if incremental_request:
                expert_command = np.asarray(expert.act(
                    env.measurement, tick, previous_command=env.previous_applied), dtype=float)
            else:
                expert_command = np.asarray(expert.act(env.measurement, tick), dtype=float)
            if expert_command.shape != (batch, channels) or not np.isfinite(expert_command).all():
                raise ValueError("expert action must be finite with shape (batch, 8)")
            if not incremental_request:
                expert_command = env.previous_applied + np.clip(
                    np.clip(expert_command, -1.0, 1.0) - env.previous_applied,
                    -ACTION_SLEW, ACTION_SLEW)
            expert_raw = _raw_expert_target(expert_command, env.previous_applied, model.du_max,
                                             actuator_only=incremental_request)
            expert_raw_t = torch.as_tensor(expert_raw, dtype=torch.float32, device=device)
            raw = expert_raw_t if behavior == "expert" else distribution.sample()
            command = model.command(raw, previous)
            command = torch.where(already_done[:, None], previous, command)
            applied_request = command.detach().cpu().numpy()
            was_diverged = env.diverged.copy()
            next_measurement, next_true, applied = env.step(applied_request)
            just_diverged = env.diverged & ~was_diverged
            done_rows.append(torch.as_tensor(env.diverged, dtype=torch.bool, device=device))
            applied_t = torch.as_tensor(applied, dtype=torch.float32, device=device)
            true_t = torch.as_tensor(next_true, dtype=torch.float32, device=device)
            reward = (-self.reward_tracking_weight * true_t.abs().mean(dim=1)
                      -self.reward_effort_weight * applied_t.square().mean(dim=1)
                      -self.reward_slew_weight * (applied_t - previous).square().mean(dim=1))
            reward = torch.where(torch.as_tensor(just_diverged, device=device), reward - 100.0, reward)
            reward = torch.where(already_done, torch.zeros_like(reward), reward)
            history_rows.append(history.clone())
            latent_rows.append(privileged.clone())
            expert_rows.append(torch.as_tensor(expert_raw, dtype=torch.float32, device=device))
            raw_rows.append(raw)
            log_prob_rows.append(distribution.log_prob(raw).sum(dim=1))
            value_rows.append(output["value"])
            reward_rows.append(reward)
            command_rows.append(applied_t)
            true_rows.append(true_t)
            measured_rows.append(torch.as_tensor(next_measurement, dtype=torch.float32, device=device))
            previous = applied_t

        final_measurement = torch.as_tensor(env.measurement, dtype=torch.float32, device=device)
        history = torch.roll(history, shifts=-1, dims=2)
        history[:, :channels, -1] = torch.clamp(final_measurement, -4.0, 4.0)
        history[:, channels:, -1] = previous
        last_output = model(history, privileged if phase == "privileged" else None)
        values = torch.stack(value_rows)
        rewards = torch.stack(reward_rows)
        advantages = torch.zeros_like(rewards)
        gae = torch.zeros(batch, dtype=torch.float32, device=device)
        for tick in reversed(range(len(reward_rows))):
            next_value = (last_output["value"] if tick == len(reward_rows) - 1
                          else values[tick + 1])
            terminal = done_rows[tick].to(dtype=torch.float32)
            delta = rewards[tick] + self.gamma * next_value * (1.0 - terminal) - values[tick]
            gae = delta + self.gamma * self.gae_lambda * gae * (1.0 - terminal)
            advantages[tick] = gae
        returns = advantages + values
        valid = torch.stack(valid_rows).reshape(-1)
        flatten = lambda rows: torch.stack(rows).reshape((-1,) + rows[0].shape[1:])[valid]
        if not bool(valid.any()):
            raise RuntimeError("all profiles diverged before producing a trainable transition")
        training_batch = {
            "history": flatten(history_rows).detach().cpu(),
            "privileged_z": flatten(latent_rows).detach().cpu(),
            "expert_raw": flatten(expert_rows).detach().cpu(),
            "rollout_raw": flatten(raw_rows).detach().cpu(),
            "old_log_prob": torch.stack(log_prob_rows).reshape(-1)[valid].detach().cpu(),
            "advantages": advantages.reshape(-1)[valid].detach().cpu(),
            "returns": returns.reshape(-1)[valid].detach().cpu(),
        }
        true_values = np.stack([row.detach().cpu().numpy() for row in true_rows])
        measured_values = np.stack([row.detach().cpu().numpy() for row in measured_rows])
        commands = np.stack([row.detach().cpu().numpy() for row in command_rows])
        telemetry = {
            "level": int(level), "phase": phase, "seed": int(seed),
            "seed_block": 61_000_000 if split == "train" else (62_000_000 if split == "validation" else 63_000_000),
            "environment_seeds": dict(env.seeds),
            "profile_ids": list(env.profile_hashes), "scenarios": list(env.scenario_names),
            "onset": env.onset.tolist(), "decisions": int(len(reward_rows) * batch),
            "episodes": int(batch), "divergences": int(env.diverged.sum()),
            "mean_abs_true_error": float(np.abs(true_values).mean()),
            "mean_abs_measured_error": float(np.abs(measured_values).mean()),
            "max_abs_command": float(np.abs(commands).max()),
            "mean_abs_command_increment": float(np.abs(np.diff(commands, axis=0)).mean())
            if len(commands) > 1 else 0.0,
            "mean_return": float(rewards.sum(dim=0).mean().detach().cpu()),
            "expert_kind": getattr(expert, "name", type(expert).__name__),
            "expert_action_interface": getattr(expert, "action_interface", "bounded_command"),
            "behavior": behavior,
            "split": split,
            "setpoint_excitation": env.setpoint_excitation,
        }
        return training_batch, telemetry
