import numpy as np
import pytest
import torch

import plant_c1 as Plant
from c1_controllers import C1IncrementalPID
from c1_h12_policy import C1H12PIDPolicy
from c1_policy import INPUT_CHANNELS, HISTORY


def _gains():
    base = np.tile(np.asarray([0.24, 0.05, 0.015]), (Plant.N_X, 1))
    return base, base * 2.0


def test_h12_zero_adapter_and_gain_head_match_fixed_incremental_pid():
    base, upper = _gains()
    model = C1H12PIDPolicy(base, upper)
    pid = C1IncrementalPID({"kp": base[:, 0], "ki": base[:, 1], "kd": base[:, 2]})
    batch = 2
    pid.reset(batch)
    history = torch.zeros((batch, INPUT_CHANNELS, HISTORY))
    applied = np.zeros((batch, Plant.N_X), dtype=float)
    errors = [np.full((batch, Plant.N_X), value) for value in (0.12, -0.07, 0.16)]
    assert torch.count_nonzero(model.latent_adapter[-1].weight) == 0
    for error in errors:
        history = torch.roll(history, shifts=-1, dims=2)
        history[:, :Plant.N_X, -1] = torch.as_tensor(error, dtype=history.dtype)
        history[:, Plant.N_X:2 * Plant.N_X, -1] = torch.as_tensor(error, dtype=history.dtype)
        history[:, 2 * Plant.N_X:, -1] = torch.as_tensor(applied, dtype=history.dtype)
        requested = pid.act(error, np.zeros_like(error), applied)
        expected = (requested - applied) / Plant.DU_MAX
        np.testing.assert_allclose(model(history).detach().numpy(), expected, atol=1e-6, rtol=0.0)
        applied = requested


def test_h12_dagger_freezes_base_encoder_but_updates_adapter_and_identification_heads():
    base, upper = _gains()
    model = C1H12PIDPolicy(base, upper)
    model.freeze_base_encoder_for_dagger()
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert "latent_adapter.0.weight" in trainable
    assert "class_head.weight" in trainable
    assert "parameter_head.weight" in trainable
    assert "action_head.weight" in trainable
    assert not any(name.startswith(("conv1.", "conv2.", "conv3.", "residual.", "trunk."))
                   for name in trainable)
    history = torch.randn((4, INPUT_CHANNELS, HISTORY))
    model.zero_grad(set_to_none=True)
    model(history).square().mean().backward()
    assert model.latent_adapter[0].weight.grad is not None
    assert model.action_head.weight.grad is not None


def test_h12_actor_rejects_privileged_labels():
    base, upper = _gains()
    model = C1H12PIDPolicy(base, upper)
    with pytest.raises(TypeError):
        model(torch.zeros((1, INPUT_CHANNELS, HISTORY)), scenario_id=torch.tensor([3]))


def test_h12_zero_adapter_matches_fixed_incremental_pid_at_initialization():
    base, upper = _gains()
    model = C1H12PIDPolicy(base, upper)
    pid = C1IncrementalPID({"kp": base[:, 0], "ki": base[:, 1], "kd": base[:, 2]})
    pid.reset(1)
    history = torch.zeros((1, INPUT_CHANNELS, HISTORY))
    applied = np.zeros((1, Plant.N_X), dtype=float)
    for error_value in (0.1, -0.05, 0.12):
        error = np.full((1, Plant.N_X), error_value, dtype=float)
        history = torch.roll(history, shifts=-1, dims=2)
        history[:, :Plant.N_X, -1] = torch.as_tensor(error, dtype=history.dtype)
        history[:, Plant.N_X:2 * Plant.N_X, -1] = torch.as_tensor(error, dtype=history.dtype)
        history[:, 2 * Plant.N_X:, -1] = torch.as_tensor(applied, dtype=history.dtype)
        command = pid.act(error, np.zeros_like(error), applied)
        expected_du = (command - applied) / Plant.DU_MAX
        np.testing.assert_allclose(model(history).detach().numpy(), expected_du, atol=1e-6, rtol=0.0)
        applied = command


def test_h12_dagger_freezes_base_encoder_and_keeps_adapter_trainable():
    base, upper = _gains()
    model = C1H12PIDPolicy(base, upper)
    model.freeze_base_encoder_for_dagger()
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert trainable
    assert all(name.startswith(("latent_adapter.", "parameter_head.", "class_head.", "action_head."))
               for name in trainable)
    assert not any(name.startswith(("conv1.", "conv2.", "conv3.", "residual.", "trunk."))
                   for name in trainable)