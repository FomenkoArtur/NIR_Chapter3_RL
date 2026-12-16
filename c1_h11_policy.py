"""History-only CNN gain scheduler with an explicit incremental PID action law."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

import plant_c1 as Plant
from c1_h10_policy import C1H10CNN
from c1_policy import AUX_PARAMETER_DIM, N_CLASSES


class C1H11PIDPolicy(C1H10CNN):
    """Infer class/parameters from history, then synthesize a bounded incremental PID command."""

    def __init__(self, gain_base, gain_upper, history=64, hidden=64, latent=16):
        super().__init__(history=history, hidden=hidden, latent=latent)
        base = np.asarray(gain_base, dtype=np.float32)
        upper = np.asarray(gain_upper, dtype=np.float32)
        expected = (Plant.N_X, 3)
        if (base.shape != expected or upper.shape != expected
                or not np.isfinite(base).all() or not np.isfinite(upper).all()
                or np.any(base < 0.0) or np.any(upper <= 0.0)
                or np.any(base > upper)):
            raise ValueError(f"gain_base/gain_upper must be finite nonnegative arrays with shape {expected}")
        self.register_buffer("gain_base", torch.as_tensor(base).unsqueeze(0))
        self.register_buffer("gain_upper", torch.as_tensor(upper).unsqueeze(0))
        self.action_head = nn.Linear(self.action_head.in_features, Plant.N_X * 3)
        nn.init.zeros_(self.action_head.weight)
        nn.init.zeros_(self.action_head.bias)

    def freeze_representation_for_dagger(self):
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(name.startswith("action_head."))

    def forward_all(self, history):
        latent = self._encode(history)
        parameter_prediction = self.parameter_head(latent).reshape(
            -1, Plant.N_X, AUX_PARAMETER_DIM)
        class_logits = self.class_head(latent).reshape(-1, Plant.N_X, N_CLASSES)
        class_context = torch.softmax(class_logits, dim=-1).flatten(1)
        parameter_context = torch.tanh(parameter_prediction).flatten(1)
        context = torch.cat((latent, class_context, parameter_context), dim=1)
        gain_delta = torch.tanh(self.action_head(context).reshape(-1, Plant.N_X, 3))
        proposed_gains = torch.clamp(self.gain_base + self.gain_upper * gain_delta, min=0.0)
        gains = torch.minimum(proposed_gains, self.gain_upper)
        error_history = history[:, Plant.N_X:2 * Plant.N_X]
        e_t, e_1, e_2 = error_history[:, :, -1], error_history[:, :, -2], error_history[:, :, -3]
        du = (gains[:, :, 0] * (e_t - e_1) + gains[:, :, 1] * e_t
              + gains[:, :, 2] * (e_t - 2.0 * e_1 + e_2))
        action = torch.clamp(du / Plant.DU_MAX, -1.0, 1.0)
        return action, parameter_prediction, class_logits

    def forward(self, history):
        return self.forward_all(history)[0]
