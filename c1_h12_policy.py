"""Adapter-based C1 structured-PID policy for the post-H11 H12 hypothesis."""

from __future__ import annotations

import torch
from torch import nn

import plant_c1 as Plant
from c1_h11_policy import C1H11PIDPolicy
from c1_h12_protocol import ADAPTER_BOTTLENECK
from c1_policy import AUX_PARAMETER_DIM, LATENT, N_CLASSES


class C1H12PIDPolicy(C1H11PIDPolicy):
    """Use a bounded residual adapter to adapt latent features during student DAgger."""

    def __init__(self, gain_base, gain_upper, history=64, hidden=64, latent=LATENT):
        super().__init__(gain_base, gain_upper, history=history, hidden=hidden, latent=latent)
        self.latent_adapter = nn.Sequential(
            nn.Linear(int(latent), ADAPTER_BOTTLENECK),
            nn.SiLU(),
            nn.Linear(ADAPTER_BOTTLENECK, int(latent)),
        )
        nn.init.zeros_(self.latent_adapter[-1].weight)
        nn.init.zeros_(self.latent_adapter[-1].bias)

    def freeze_base_encoder_for_dagger(self):
        trainable_prefixes = ("latent_adapter.", "parameter_head.", "class_head.", "action_head.")
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(name.startswith(trainable_prefixes))

    def freeze_base_encoder_for_dagger(self):
        trainable_prefixes = ("latent_adapter.", "parameter_head.", "class_head.", "action_head.")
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
