"""History-only cross-channel CNN policy for the C1 synthetic benchmark."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

import plant_c1 as Plant

HISTORY = 64
INPUT_CHANNELS = 3 * Plant.N_X
HIDDEN = 64
LATENT = 16
AUX_PARAMETER_DIM = 6
N_CLASSES = 4


class C1CNN(nn.Module):
    """One-dimensional shared temporal encoder with a zero-initialized action head."""

    def __init__(self, history=HISTORY, hidden=HIDDEN, latent=LATENT):
        super().__init__()
        if int(history) != history or history < 2:
            raise ValueError("history must be an integer >= 2")
        if int(hidden) != hidden or hidden < 8 or int(latent) != latent or latent < 4:
            raise ValueError("hidden and latent dimensions are too small")
        self.history = int(history)
        self.conv1 = nn.Conv1d(INPUT_CHANNELS, int(hidden), kernel_size=7, padding=3)
        self.conv2 = nn.Conv1d(int(hidden), int(hidden), kernel_size=5, padding=2)
        self.residual = nn.Conv1d(int(hidden), int(hidden), kernel_size=1)
        self.conv3 = nn.Conv1d(int(hidden), int(latent), kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(1, int(hidden))
        self.norm2 = nn.GroupNorm(1, int(hidden))
        self.activation = nn.SiLU()
        self.pool = nn.AdaptiveAvgPool1d(4)
        self.max_pool = nn.AdaptiveMaxPool1d(4)
        self.trunk = nn.Sequential(
            nn.Linear(2 * int(latent) * 4, 128),
            nn.SiLU(),
            nn.Linear(128, int(latent)),
            nn.SiLU(),
        )
        self.action_head = nn.Linear(int(latent), Plant.N_X)
        self.parameter_head = nn.Linear(int(latent), Plant.N_X * AUX_PARAMETER_DIM)
        self.class_head = nn.Linear(int(latent), Plant.N_X * N_CLASSES)
        nn.init.zeros_(self.action_head.weight)
        nn.init.zeros_(self.action_head.bias)

    def _encode(self, history):
        if history.ndim != 3 or history.shape[1] != INPUT_CHANNELS:
            raise ValueError(f"history must have shape (B, {INPUT_CHANNELS}, T)")
        if history.shape[2] != self.history:
            raise ValueError(f"history length must be {self.history}")
        x = self.activation(self.norm1(self.conv1(history)))
        skip = x
        x = self.activation(self.norm2(self.conv2(x)) + self.residual(skip))
        x = self.activation(self.conv3(x))
        pooled = torch.cat((self.pool(x).flatten(1), self.max_pool(x).flatten(1)), dim=1)
        return self.trunk(pooled)

    def forward_all(self, history):
        """Return action plus training-only parameter and class predictions."""
        latent = self._encode(history)
        action = torch.tanh(self.action_head(latent))
        parameters = self.parameter_head(latent).reshape(-1, Plant.N_X, AUX_PARAMETER_DIM)
        class_logits = self.class_head(latent).reshape(-1, Plant.N_X, N_CLASSES)
        return action, parameters, class_logits

    def forward(self, history):
        return self.forward_all(history)[0]


class C1CNNController:
    """Deterministic rollout adapter; only measured output, error, and applied input are used."""

    def __init__(self, model, device=None, delta_limit=Plant.DU_MAX):
        if not isinstance(model, C1CNN):
            raise TypeError("model must be a C1CNN")
        if not np.isfinite(delta_limit) or not 0.0 < delta_limit <= Plant.DU_MAX:
            raise ValueError(f"delta_limit must be in (0, {Plant.DU_MAX}]")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device).eval()
        self.delta_limit = float(delta_limit)
        self.tick = 0

    def reset(self, batch_size):
        if int(batch_size) != batch_size or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.batch_size = int(batch_size)
        self.history = torch.zeros((self.batch_size, INPUT_CHANNELS, self.model.history),
                                   dtype=next(self.model.parameters()).dtype, device=self.device)
        self.tick = 0

    @torch.no_grad()
    def act(self, measured, reference, applied, tick=0):
        if int(tick) != tick or tick != self.tick:
            raise ValueError("controller ticks must be consecutive and start at zero")
        arrays = [np.asarray(value, dtype=float) for value in (measured, reference, applied)]
        expected = (self.batch_size, Plant.N_X)
        if any(value.shape != expected or not np.isfinite(value).all() for value in arrays):
            raise ValueError(f"measured, reference, and applied must be finite arrays of shape {expected}")
        y, setpoint, u_applied = arrays
        error = y - setpoint
        features = np.concatenate((y, error, u_applied), axis=1)
        current = torch.as_tensor(features, dtype=self.history.dtype, device=self.device)
        self.history = torch.roll(self.history, shifts=-1, dims=2)
        self.history[:, :, -1] = current
        delta = self.delta_limit * self.model(self.history).cpu().numpy()
        self.tick += 1
        return u_applied + delta
