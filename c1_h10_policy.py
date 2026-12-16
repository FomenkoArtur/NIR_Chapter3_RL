"""History-only C1 policy conditioned on its own inferred class and parameters."""

from __future__ import annotations

import torch
from torch import nn

import plant_c1 as Plant
from c1_policy import AUX_PARAMETER_DIM, LATENT, N_CLASSES
from c1_h9_policy import C1H9CNN


class C1H10CNN(C1H9CNN):
    """Feed bounded history-inferred parameter estimates into the action head."""

    def __init__(self, history=64, hidden=64, latent=LATENT):
        super().__init__(history=history, hidden=hidden, latent=latent)
        context_width = Plant.N_X * (N_CLASSES + AUX_PARAMETER_DIM)
        self.action_head = nn.Linear(int(latent) + context_width, Plant.N_X)
        nn.init.zeros_(self.action_head.weight)
        nn.init.zeros_(self.action_head.bias)

    def forward_all(self, history):
        latent = self._encode(history)
        parameter_prediction = self.parameter_head(latent).reshape(
            -1, Plant.N_X, AUX_PARAMETER_DIM)
        class_logits = self.class_head(latent).reshape(-1, Plant.N_X, N_CLASSES)
        predicted_class = torch.softmax(class_logits, dim=-1).flatten(1)
        bounded_parameters = torch.tanh(parameter_prediction).flatten(1)
        action_context = torch.cat((latent, predicted_class, bounded_parameters), dim=1)
        action = torch.tanh(self.action_head(action_context))
        return action, parameter_prediction, class_logits

    def forward(self, history):
        return self.forward_all(history)[0]
