"""History-based autonomous CNN policy for the new H4 hypothesis."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

import plant_equations as O
import plant_fopdt as F


LATENT_DIM = 48
OBS_DIM = 8
ACTION_DIM = 8


def fopdt_profile_signature(params):
    """Normalized log/dynamic signature used as privileged phase-A target."""
    F.validate_params(params)
    row_sum = np.abs(params["coupling"]).sum(axis=2) - 1.0
    sensor = (
        params["sensor_bias"] / 0.02
        + (params["sensor_ar"] - 0.5) / 0.3
        + params["sensor_quantization"] / 0.02
        + np.log(np.maximum(params["sensor_noise_multiplier"][:, None], 1e-8))
    ) / 4.0
    blocks = (
        np.log(params["K"] / F.BASE_GAIN),
        np.log(params["tau"] / F.BASE_TAU),
        params["theta"] / max(F.MAX_DELAY, 1),
        params["actuator_tau"] / 1.5,
        row_sum / max(F.DEVELOPMENT_MAX_COUPLING_ROW_SUM, 1e-6),
        sensor,
    )
    signature = np.concatenate(blocks, axis=1)
    return np.clip(signature, -4.0, 4.0).astype(np.float32)


def ode_profile_signature(params, mismatch=None):
    """Common 48-value descriptor for the full ODE product family.

    Features summarize effective control authority, dominant time constants,
    delay/lag, known coupling mechanisms, and sensor-noise envelope. They are
    auxiliary identification labels only; deployment receives no hidden P.
    """
    B = np.asarray(params["kc"]).shape[0]
    base = O.product_params(O.BASE_PRODUCT, B)

    def log_ratio(key, index=None):
        actual = np.asarray(params[key], dtype=float)
        nominal = np.asarray(base[key], dtype=float)
        if index is not None:
            actual, nominal = actual[:, index], nominal[:, index]
        return np.log(np.maximum(actual / np.maximum(nominal, 1e-12), 1e-8))

    authority = np.stack((params["kx"][:, 0], params["kf"][:, 0], params["kv"][:, 0],
                          params["kx"][:, 1], params["kf"][:, 1], params["kv"][:, 1],
                          params["kh"], params["kag"]), axis=1)
    authority_base = np.stack((base["kx"][:, 0], base["kf"][:, 0], base["kv"][:, 0],
                               base["kx"][:, 1], base["kf"][:, 1], base["kv"][:, 1],
                               base["kh"], base["kag"]), axis=1)
    times = np.stack((params["Tth"][:, 0], params["TR"][:, 0], params["Tv"][:, 0],
                      params["Tth"][:, 1], params["TR"][:, 1], params["Tv"][:, 1],
                      params["Tpl"], params["Tag"]), axis=1)
    times_base = np.stack((base["Tth"][:, 0], base["TR"][:, 0], base["Tv"][:, 0],
                           base["Tth"][:, 1], base["TR"][:, 1], base["Tv"][:, 1],
                           base["Tpl"], base["Tag"]), axis=1)
    coupling = np.stack((log_ratio("kpw", 0), log_ratio("cw", 0), log_ratio("cv", 0),
                         log_ratio("cvz", 0), log_ratio("cb", 0), log_ratio("kpw", 1),
                         log_ratio("cw", 1), log_ratio("cv", 1)), axis=1)
    mismatch = mismatch or {}

    def mismatch_array(name, default):
        value = np.asarray(mismatch.get(name, default), dtype=float)
        if value.shape == (B,):
            value = value[:, None]
        return np.broadcast_to(value, (B, OBS_DIM))

    delay = mismatch_array("delay", np.zeros((B, OBS_DIM)))
    actuator_tau = mismatch_array("actuator_tau", np.zeros((B, OBS_DIM)))
    sensor_bias = mismatch_array("sensor_bias", np.zeros((B, OBS_DIM)))
    sensor_ar = mismatch_array("sensor_ar", np.full((B, OBS_DIM), 0.675))
    sensor_quantization = mismatch_array("sensor_quantization", np.zeros((B, OBS_DIM)))
    sensor_multiplier = mismatch_array("sensor_noise_multiplier", np.ones((B, OBS_DIM)))
    sensor = (sensor_bias / 0.02 + (sensor_ar - 0.675) / 0.125
              + sensor_quantization / 0.02
              + np.log(np.maximum(sensor_multiplier, 1e-8))) / 4.0

    blocks = (
        np.log(np.maximum(authority / authority_base, 1e-8)),
        np.log(np.maximum(times / times_base, 1e-8)),
        delay / max(F.MAX_DELAY, 1),
        np.log1p(np.maximum(actuator_tau, 0.0)) / np.log1p(1.5),
        coupling,
        sensor,
    )
    return np.clip(np.concatenate(blocks, axis=1), -4.0, 4.0).astype(np.float32)


class H4CNN(nn.Module):
    """Cross-channel temporal CNN with latent system identification and du head."""

    def __init__(self, window=32, latent_dim=LATENT_DIM, hidden=128, du_max=0.25,
                 pi_deadband=0.02, actuator_only=False):
        super().__init__()
        if (window < 2 or latent_dim < 1 or hidden < 8 or not 0.0 < du_max <= 1.0
                or not np.isfinite(pi_deadband) or pi_deadband < 0.0):
            raise ValueError("invalid H4 CNN dimensions or command increment limit")
        self.window, self.latent_dim, self.hidden = int(window), int(latent_dim), int(hidden)
        self.du_max = float(du_max)
        self.pi_deadband = float(pi_deadband)
        self.actuator_only = bool(actuator_only)
        self.conv1 = nn.Conv1d(2 * OBS_DIM, 48, kernel_size=5, padding=2)
        self.norm1 = nn.GroupNorm(4, 48)
        self.conv2 = nn.Conv1d(48, 64, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(8, 64)
        self.residual = nn.Conv1d(48, 64, kernel_size=1)
        self.pool_avg = nn.AdaptiveAvgPool1d(4)
        self.pool_max = nn.AdaptiveMaxPool1d(4)
        encoded = 2 * 64 * 4
        self.latent_head = nn.Sequential(nn.Linear(encoded, hidden), nn.GELU(),
                                         nn.Linear(hidden, latent_dim))
        policy_features_dim = 3 * OBS_DIM + 2 * latent_dim
        self.actor = nn.Sequential(nn.Linear(policy_features_dim, hidden), nn.GELU(),
                                   nn.Linear(hidden, hidden), nn.GELU(),
                                    nn.Linear(hidden, ACTION_DIM))
        self.critic = nn.Sequential(nn.Linear(policy_features_dim, hidden), nn.GELU(),
                                    nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.pi_linear = nn.Linear(2 * OBS_DIM, ACTION_DIM, bias=False)
        self.log_std = nn.Parameter(torch.full((ACTION_DIM,), -1.0))
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)
        nn.init.zeros_(self.pi_linear.weight)

    def forward(self, history, privileged_z=None):
        if history.ndim != 3 or history.shape[1] != 2 * OBS_DIM or history.shape[2] != self.window:
            raise ValueError(f"history must have shape (B, {2 * OBS_DIM}, {self.window})")
        features = torch.nn.functional.gelu(self.norm1(self.conv1(history)))
        hidden = torch.nn.functional.gelu(self.norm2(self.conv2(features) + self.residual(features)))
        encoded = torch.cat((self.pool_avg(hidden).flatten(1), self.pool_max(hidden).flatten(1)), dim=1)
        estimated_z = self.latent_head(encoded)
        current_y = history[:, :OBS_DIM, -1]
        previous_y = history[:, :OBS_DIM, -2]
        previous_u = history[:, OBS_DIM:, -1]
        privileged_context = torch.zeros_like(estimated_z)
        if privileged_z is not None:
            if privileged_z.shape != (history.shape[0], self.latent_dim):
                raise ValueError(f"privileged_z must have shape (B, {self.latent_dim})")
            privileged_context = privileged_z
        policy_features = torch.cat((current_y, previous_y, previous_u,
                                     estimated_z, privileged_context), dim=1)
        active_current = torch.where(current_y.abs() > self.pi_deadband, current_y,
                                     torch.zeros_like(current_y))
        active_previous = torch.where(previous_y.abs() > self.pi_deadband, previous_y,
                                      torch.zeros_like(previous_y))
        pi_features = torch.cat((active_current, active_previous), dim=1)
        mean = self.actor(policy_features) + self.pi_linear(pi_features)
        return {"mean": mean, "value": self.critic(policy_features).squeeze(1),
                "estimated_z": estimated_z}

    def distribution(self, output):
        return Normal(output["mean"], self.log_std.clamp(-5.0, 1.0).exp().expand_as(output["mean"]))

    def command(self, raw, previous_u):
        if self.actuator_only:
            return previous_u + self.du_max * raw
        delta = self.du_max * torch.clamp(raw, -1.0, 1.0)
        return torch.clamp(previous_u + delta, -1.0, 1.0)

    @torch.no_grad()
    def initialize_incremental_pi(self, kp, ki, sample_time=1.0):
        """Set a velocity-form PI mapping; actuator-only mode leaves all limits to the environment."""
        kp = torch.as_tensor(kp, dtype=self.pi_linear.weight.dtype,
                             device=self.pi_linear.weight.device)
        ki = torch.as_tensor(ki, dtype=self.pi_linear.weight.dtype,
                             device=self.pi_linear.weight.device)
        if kp.shape != (ACTION_DIM,) or ki.shape != (ACTION_DIM,):
            raise ValueError(f"PI gains must have shape ({ACTION_DIM},)")
        if not torch.isfinite(kp).all() or not torch.isfinite(ki).all():
            raise ValueError("PI gains must be finite")
        if not np.isfinite(sample_time) or sample_time <= 0.0:
            raise ValueError("sample_time must be finite and positive")
        self.actor[-1].weight.zero_()
        self.actor[-1].bias.zero_()
        self.pi_linear.weight.zero_()
        diagonal = torch.arange(ACTION_DIM, device=self.pi_linear.weight.device)
        if self.actuator_only:
            self.pi_linear.weight[diagonal, diagonal] = (kp + ki * sample_time) / self.du_max
            self.pi_linear.weight[diagonal, ACTION_DIM + diagonal] = -kp / self.du_max
        else:
            self.pi_linear.weight[diagonal, diagonal] = kp / self.du_max
            self.pi_linear.weight[diagonal, ACTION_DIM + diagonal] = (ki - kp) / self.du_max


class H4PolicyRunner:
    """Stateful NumPy inference adapter using measurements and applied commands only."""

    def __init__(self, model, device="cpu", deterministic=True):
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.deterministic = bool(deterministic)

    def reset(self, batch_size):
        if int(batch_size) != batch_size or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.history = torch.zeros((int(batch_size), 2 * OBS_DIM, self.model.window),
                                   device=self.device, dtype=torch.float32)
        self.previous_u = torch.zeros((int(batch_size), OBS_DIM),
                                      device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def act(self, measured, t=0, previous_applied=None):
        y = torch.as_tensor(np.asarray(measured), dtype=torch.float32, device=self.device)
        if y.ndim != 2 or y.shape[1] != OBS_DIM or y.shape[0] != self.previous_u.shape[0]:
            raise ValueError("measured values must have shape (batch, 8) after reset")
        if not torch.isfinite(y).all():
            raise ValueError("measurements must be finite")
        if self.model.actuator_only:
            if previous_applied is None:
                raise ValueError("actuator-only policy requires the environment's previous applied command")
            applied = torch.as_tensor(np.asarray(previous_applied), dtype=torch.float32,
                                      device=self.device)
            if applied.shape != self.previous_u.shape or not torch.isfinite(applied).all():
                raise ValueError("previous applied command must be finite with shape (batch, 8)")
            self.previous_u = applied
        self.history = torch.roll(self.history, shifts=-1, dims=2)
        self.history[:, :OBS_DIM, -1] = torch.clamp(y, -4.0, 4.0)
        self.history[:, OBS_DIM:, -1] = self.previous_u
        output = self.model(self.history)
        raw = output["mean"] if self.deterministic else self.model.distribution(output).sample()
        command = self.model.command(raw, self.previous_u)
        if not self.model.actuator_only:
            self.previous_u = command
        return command.cpu().numpy().astype(float)


def build_h4_runner(checkpoint, device="cpu", deterministic=True):
    """Load a state-dict checkpoint only; never deserialize arbitrary objects."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("schema") != "h4-autonomous-cnn-v2":
        raise ValueError("checkpoint is not a supported H4 state-dict file")
    model = H4CNN(**payload["model_config"])
    model.load_state_dict(payload["state_dict"], strict=True)
    return H4PolicyRunner(model, device=device, deterministic=deterministic)