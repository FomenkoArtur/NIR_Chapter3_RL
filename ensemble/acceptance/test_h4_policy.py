import numpy as np
import pytest
import torch

import plant_equations as O
import plant_fopdt as F
from h4_policy import H4CNN, H4PolicyRunner, fopdt_profile_signature, ode_profile_signature


def test_h4_cnn_shapes_privileged_latent_and_zero_initialized_action_head():
    model = H4CNN(window=16, latent_dim=48, hidden=32)
    history = torch.zeros((5, 16, 16), dtype=torch.float32)
    privileged = torch.randn((5, 48), dtype=torch.float32)

    output = model(history, privileged)

    assert output["mean"].shape == (5, 8)
    assert output["value"].shape == (5,)
    assert output["estimated_z"].shape == (5, 48)
    assert torch.equal(output["mean"], torch.zeros_like(output["mean"]))
    assert torch.isfinite(output["estimated_z"]).all()
    assert torch.allclose(model.command(output["mean"], torch.zeros((5, 8))), torch.zeros((5, 8)))


def test_h4_training_heads_and_encoder_receive_finite_gradients():
    model = H4CNN(window=12, latent_dim=48, hidden=32)
    history = torch.randn((4, 16, 12), dtype=torch.float32)
    privileged = torch.randn((4, 48), dtype=torch.float32)
    output = model(history, privileged)
    loss = output["mean"].square().mean() + output["value"].square().mean()
    loss = loss + torch.nn.functional.mse_loss(output["estimated_z"], privileged)
    loss.backward()

    for name in ("conv1.weight", "latent_head.2.weight", "actor.4.weight", "critic.4.weight"):
        gradient = dict(model.named_parameters())[name].grad
        assert gradient is not None, name
        assert torch.isfinite(gradient).all(), name


def test_h4_extreme_histories_stay_finite_and_actions_are_bounded():
    model = H4CNN(window=8, latent_dim=48, hidden=32)
    history = torch.tensor(np.tile(np.array([-4.0, 4.0], dtype=np.float32), 128).reshape(2, 16, 8))
    output = model(history)
    previous = torch.tensor([[0.99] * 8, [-0.99] * 8])
    command = model.command(torch.full((2, 8), 1e6), previous)

    assert torch.isfinite(output["mean"]).all()
    assert torch.isfinite(output["value"]).all()
    assert torch.isfinite(output["estimated_z"]).all()
    assert torch.all(command <= 1.0) and torch.all(command >= -1.0)
    assert torch.all(torch.abs(command - previous) <= model.du_max + 1e-6)


def test_h4_rejects_malformed_history_and_privileged_latent():
    model = H4CNN(window=8, latent_dim=48, hidden=32)
    with pytest.raises(ValueError, match="history must have shape"):
        model(torch.zeros((2, 8, 8)))
    with pytest.raises(ValueError, match="privileged_z must have shape"):
        model(torch.zeros((2, 16, 8)), torch.zeros((2, 47)))


def test_h4_numpy_runner_is_deterministic_and_uses_measurements_and_commands_only():
    torch.manual_seed(20261206)
    model = H4CNN(window=8, latent_dim=48, hidden=32)
    first = H4PolicyRunner(model, deterministic=True)
    second = H4PolicyRunner(H4CNN(window=8, latent_dim=48, hidden=32), deterministic=True)
    second.model.load_state_dict(model.state_dict())
    first.reset(2)
    second.reset(2)
    measurements = np.array([[0.2] * 8, [-0.3] * 8])

    actions_first = [first.act(measurements, tick) for tick in range(4)]
    actions_second = [second.act(measurements, tick) for tick in range(4)]

    for left, right in zip(actions_first, actions_second):
        assert left.shape == (2, 8)
        assert np.isfinite(left).all()
        assert np.all(np.abs(left) <= 1.0)
        assert np.array_equal(left, right)


def test_h4_privileged_signatures_have_expected_shared_latent_shape():
    fopdt = F.sample_params(np.random.default_rng(42), 3, level=1, split="train")
    ode = O.product_params(O.BASE_PRODUCT, B=3)
    mismatch = {
        "delay": np.full((3, 8), 3.0),
        "actuator_tau": np.full((3, 8), 1.5),
        "sensor_bias": np.full((3, 8), 0.02),
        "sensor_ar": np.full((3, 8), 0.8),
        "sensor_quantization": np.full((3, 8), 0.02),
        "sensor_noise_multiplier": np.full(3, 1.5),
    }

    fopdt_signature = fopdt_profile_signature(fopdt)
    ode_signature = ode_profile_signature(ode)
    mismatched_ode_signature = ode_profile_signature(ode, mismatch=mismatch)

    assert fopdt_signature.shape == (3, 48)
    assert ode_signature.shape == (3, 48)
    assert np.isfinite(fopdt_signature).all()
    assert np.isfinite(ode_signature).all()
    assert np.max(np.abs(fopdt_signature)) <= 4.0
    assert np.max(np.abs(ode_signature)) <= 4.0
    assert not np.array_equal(ode_signature, mismatched_ode_signature)
    assert np.max(np.abs(mismatched_ode_signature)) <= 4.0