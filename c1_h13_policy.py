"""History-only supervised PID-gain estimator with an analytic PID action law."""

from __future__ import annotations

import torch

import plant_c1 as Plant
from c1_h11_policy import C1H11PIDPolicy
from c1_policy import AUX_PARAMETER_DIM, N_CLASSES


class C1H13GainPolicy(C1H11PIDPolicy):
    """Predict bounded gains from history and expose them for the H13 gain-regression loss."""

    def forward_all(self, history):
        latent = self._encode(history)
        parameter_prediction = self.parameter_head(latent).reshape(
            -1, Plant.N_X, AUX_PARAMETER_DIM)
        class_logits = self.class_head(latent).reshape(-1, Plant.N_X, N_CLASSES)
        class_context = torch.softmax(class_logits, dim=-1).flatten(1)
        parameter_context = torch.tanh(parameter_prediction).flatten(1)
        context = torch.cat((latent, class_context, parameter_context), dim=1)
        gain_delta = torch.tanh(self.action_head(context).reshape(-1, Plant.N_X, 3))
        proposed = torch.clamp(self.gain_base + self.gain_upper * gain_delta, min=0.0)
        gains = torch.minimum(proposed, self.gain_upper)
        e_history = history[:, Plant.N_X:2 * Plant.N_X]
        e_t, e_1, e_2 = e_history[:, :, -1], e_history[:, :, -2], e_history[:, :, -3]
        du = (gains[:, :, 0] * (e_t - e_1) + gains[:, :, 1] * e_t
              + gains[:, :, 2] * (e_t - 2.0 * e_1 + e_2))
        action = torch.clamp(du / Plant.DU_MAX, -1.0, 1.0)
        return action, parameter_prediction, class_logits, gains

    def forward(self, history):
        return self.forward_all(history)[0]