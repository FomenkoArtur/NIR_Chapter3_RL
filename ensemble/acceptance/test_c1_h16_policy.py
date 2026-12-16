import numpy as np
import pytest
import torch

import plant_c1 as Plant
from c1_controllers import C1IncrementalPID
from c1_h16_policy import C1H16ActivityPIDPolicy
from c1_h16_protocol import QUIET_LOGIT_INITIAL_BIAS
from c1_policy import INPUT_CHANNELS, HISTORY


def _gain_bounds():
    base = np.tile(np.asarray([0.24, 0.05, 0.015]), (Plant.N_X, 1)).astype(np.float32)
    return base, base * 2.0


def test_h16_quiet_gate_initializes_near_one_and_preserves_fixed_pid():
    base, upper = _gain_bounds()
    model = C1H16ActivityPIDPolicy(base, upper)
    pid = C1IncrementalPID({"kp": base[:, 0], "ki": base[:, 1], "kd": base[:, 2]})
    pid.reset(1)
    history = torch.zeros((1, INPUT_CHANNELS, HISTORY))
    applied = np.zeros((1, Plant.N_X), dtype=float)
    for error_value in (0.12, -0.07, 0.16):
        error = np.full((1, Plant.N_X), error_value)
        history = torch.roll(history, shifts=-1, dims=2)
        history[:, :Plant.N_X, -1] = torch.as_tensor(error, dtype=history.dtype)
        history[:, Plant.N_X:2 * Plant.N_X, -1] = torch.as_tensor(error, dtype=history.dtype)
        history[:, 2 * Plant.N_X:, -1] = torch.as_tensor(applied, dtype=history.dtype)
        request = pid.act(error, np.zeros_like(error), applied)
        expected = (request - applied) / Plant.DU_MAX
        actual = model(history).detach().numpy()
        np.testing.assert_allclose(actual, expected, atol=1e-3, rtol=0.0)
        applied = request
    _, _, _, _, quiet_logits = model.forward_all(history)
    assert torch.allclose(quiet_logits, torch.full_like(quiet_logits, QUIET_LOGIT_INITIAL_BIAS))


def test_h16_dagger_freezes_base_encoder_and_keeps_only_registered_heads_trainable():
    base, upper = _gain_bounds()
    model = C1H16ActivityPIDPolicy(base, upper)
    model.freeze_representation_for_dagger()
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert trainable
    assert all(name.startswith(("latent_adapter.", "action_head.", "quiet_head."))
               for name in trainable)
    assert not any(name.startswith(("conv1.", "conv2.", "conv3.", "residual.", "trunk.",
                                   "parameter_head.", "class_head.")) for name in trainable)
    model(torch.randn((2, INPUT_CHANNELS, HISTORY))).square().mean().backward()
    assert model.quiet_head.weight.grad is not None
    assert model.action_head.weight.grad is not None


def test_h16_actor_does_not_accept_privileged_quiet_mask():
    base, upper = _gain_bounds()
    model = C1H16ActivityPIDPolicy(base, upper)
    with pytest.raises(TypeError):
        model(torch.zeros((1, INPUT_CHANNELS, HISTORY)), quiet_mask=torch.ones((1, Plant.N_X)))