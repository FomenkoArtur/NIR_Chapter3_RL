"""History-only C1 policy that conditions action on its own inferred channel classes."""

from __future__ import annotations

import torch
from torch import nn

import plant_c1 as Plant
from c1_policy import AUX_PARAMETER_DIM, C1CNN, LATENT, N_CLASSES


class C1H9CNN(C1CNN):
    """Use predicted per-channel class probabilities as policy context, never true labels."""

    def __init__(self, history=64, hidden=64, latent=LATENT):
        super().__init__(history=history, hidden=hidden, latent=latent)
        context_width = Plant.N_X * N_CLASSES
        self.action_head = nn.Linear(int(latent) + context_width, Plant.N_X)
        nn.init.zeros_(self.action_head.weight)
        nn.init.zeros_(self.action_head.bias)

    def forward_all(self, history):
        latent = self._encode(history)
        parameter_prediction = self.parameter_head(latent).reshape(
            -1, Plant.N_X, AUX_PARAMETER_DIM)
        class_logits = self.class_head(latent).reshape(-1, Plant.N_X, N_CLASSES)
        inferred_class_context = torch.softmax(class_logits, dim=-1).flatten(1)
        action_context = torch.cat((latent, inferred_class_context), dim=1)
        action = torch.tanh(self.action_head(action_context))
        return action, parameter_prediction, class_logits

    def forward(self, history):
        return self.forward_all(history)[0]
