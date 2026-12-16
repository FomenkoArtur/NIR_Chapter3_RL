"""History-only H16 activity-gated structured-PID CNN policy."""

from __future__ import annotations

import torch
from torch import nn

import plant_c1 as Plant
from c1_h12_policy import C1H12PIDPolicy
from c1_h16_protocol import QUIET_LOGIT_INITIAL_BIAS
from c1_policy import AUX_PARAMETER_DIM, N_CLASSES


class C1H16ActivityPIDPolicy(C1H12PIDPolicy):
    """Use a learned quiet-probability gate around the bounded incremental-PID action."""

    def __init__(self, gain_base, gain_upper, history=64, hidden=64, latent=16):
        super().__init__(gain_base, gain_upper, history=history, hidden=hidden, latent=latent)
        self.quiet_head = nn.Linear(int(latent), Plant.N_X)
        nn.init.zeros_(self.quiet_head.weight)
        nn.init.constant_(self.quiet_head.bias, float(QUIET_LOGIT_INITIAL_BIAS))

    def freeze_representation_for_dagger(self):
        trainable_prefixes = ("latent_adapter.", "action_head.", "quiet_head.")
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(name.startswith(trainable_prefixes))

    def forward_all(self, history):
        latent = self._encode(history)
        adapted_latent = latent + self.latent_adapter(latent)
        parameter_prediction = self.parameter_head(adapted_latent).reshape(
            -1, Plant.N_X, AUX_PARAMETER_DIM)
        class_logits = self.class_head(adapted_latent).reshape(-1, Plant.N_X, N_CLASSES)
        class_context = torch.softmax(class_logits, dim=-1).flatten(1)
        parameter_context = torch.tanh(parameter_prediction).flatten(1)
        context = torch.cat((adapted_latent, class_context, parameter_context), dim=1)
        gain_delta = torch.tanh(self.action_head(context).reshape(-1, Plant.N_X, 3))
        proposed = torch.clamp(self.gain_base + self.gain_upper * gain_delta, min=0.0)
        gains = torch.minimum(proposed, self.gain_upper)
        quiet_logits = self.quiet_head(adapted_latent)
        activity_gate = 1.0 - torch.sigmoid(quiet_logits)
        errors = history[:, Plant.N_X:2 * Plant.N_X]
        e_t, e_1, e_2 = errors[:, :, -1], errors[:, :, -2], errors[:, :, -3]
        du = (gains[:, :, 0] * (e_t - e_1) + gains[:, :, 1] * e_t
              + gains[:, :, 2] * (e_t - 2.0 * e_1 + e_2))
        action = torch.clamp(activity_gate * du / Plant.DU_MAX, -1.0, 1.0)
        return action, parameter_prediction, class_logits, gains, quiet_logits

    def forward(self, history):
        return self.forward_all(history)[0]