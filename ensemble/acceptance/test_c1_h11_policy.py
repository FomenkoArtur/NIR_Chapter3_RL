import numpy as np
import torch

import plant_c1 as Plant
from c1_controllers import C1IncrementalPID
from c1_h11_policy import C1H11PIDPolicy
from c1_policy import INPUT_CHANNELS, HISTORY


def test_h11_zero_gain_residual_matches_frozen_incremental_pid():
    gain_base = np.tile(np.asarray([0.24, 0.05, 0.015]), (Plant.N_X, 1))
    gain_upper = gain_base * 2.0
    model = C1H11PIDPolicy(gain_base, gain_upper)
    pid = C1IncrementalPID({"kp": gain_base[:, 0], "ki": gain_base[:, 1], "kd": gain_base[:, 2]})
    batch = 2
    pid.reset(batch)
    history = torch.zeros((batch, INPUT_CHANNELS, HISTORY))
    applied = np.zeros((batch, Plant.N_X), dtype=float)
    error_steps = [
        np.linspace(-0.2, 0.2, Plant.N_X)[None, :].repeat(batch, axis=0),
        np.linspace(0.15, -0.1, Plant.N_X)[None, :].repeat(batch, axis=0),
        np.linspace(-0.05, 0.18, Plant.N_X)[None, :].repeat(batch, axis=0),
    ]
    for error in error_steps:
        history = torch.roll(history, shifts=-1, dims=2)
        history[:, :Plant.N_X, -1] = torch.as_tensor(error, dtype=history.dtype)
        history[:, Plant.N_X:2 * Plant.N_X, -1] = torch.as_tensor(error, dtype=history.dtype)
        history[:, 2 * Plant.N_X:, -1] = torch.as_tensor(applied, dtype=history.dtype)
        expected_command = pid.act(error, np.zeros_like(error), applied)
        expected_du = (expected_command - applied) / Plant.DU_MAX
        actual = model(history).detach().numpy()
        np.testing.assert_allclose(actual, expected_du, atol=1e-6, rtol=0.0)
        applied = expected_command


def test_h11_gain_bounds_and_dagger_representation_freeze():
    base = np.full((Plant.N_X, 3), 0.1, dtype=float)
    upper = np.full((Plant.N_X, 3), 0.3, dtype=float)
    model = C1H11PIDPolicy(base, upper)
    with torch.no_grad():
        model.action_head.weight.normal_(0.0, 20.0)
        model.action_head.bias.normal_(0.0, 20.0)
    history = torch.randn((4, INPUT_CHANNELS, HISTORY))
    action = model(history)
    assert torch.isfinite(action).all()
    assert torch.all(action.abs() <= 1.0)
    model.freeze_representation_for_dagger()
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert trainable
    assert all(name.startswith("action_head.") for name in trainable)
    assert all(not parameter.requires_grad for name, parameter in model.named_parameters()
               if not name.startswith("action_head."))


def test_h11_rejects_invalid_gain_bounds():
    base = np.full((Plant.N_X, 3), 0.2, dtype=float)
    invalid_upper = np.full((Plant.N_X, 3), 0.1, dtype=float)
    try:
        C1H11PIDPolicy(base, invalid_upper)
    except ValueError as error:
        assert "gain_base/gain_upper" in str(error)
    else:
        raise AssertionError("H11 must reject a gain envelope below its baseline gains")