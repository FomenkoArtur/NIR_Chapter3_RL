import numpy as np
import pytest
import torch

import plant_equations as O
import plant_fopdt as F
from h4_experts import IncrementalFOPDTSIMCExpert, FOPDTSIMCExpert, simc_pi_gains
from h4_policy import H4CNN, H4PolicyRunner, fopdt_profile_signature, ode_profile_signature
from h4_rollouts import H4RolloutEnvironment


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


def test_h4_linear_pi_interface_matches_unsaturated_simc_expert_exactly():
    params = F.product_params("nominal", B=1)
    kp, ki = simc_pi_gains(params)
    expert = FOPDTSIMCExpert(params, level=0)
    model = H4CNN(window=8, latent_dim=48, hidden=32, du_max=0.25)
    model.initialize_incremental_pi(kp[0], ki[0])
    runner = H4PolicyRunner(model, deterministic=True)
    expert.reset(1)
    runner.reset(1)
    errors = (0.0, 0.035, 0.055, 0.025, -0.035, -0.055, -0.025, 0.0)

    for tick, value in enumerate(errors):
        measured = np.full((1, 8), value, dtype=float)
        expected = expert.act(measured, tick)
        actual = runner.act(measured, tick)
        assert np.allclose(actual, expected, rtol=0.0, atol=1e-6)


def test_h4_constructed_pi_matches_expert_on_deterministic_fopdt_rollout():
    kwargs = dict(level=0, batch_size=1, seed=20261207, horizon=64, split="family_qualification",
                  scenario_names=["S4"], setpoint_excitation=False)
    expert_env = H4RolloutEnvironment(**kwargs)
    policy_env = H4RolloutEnvironment(**kwargs)
    for key in expert_env.params:
        assert np.array_equal(expert_env.params[key], policy_env.params[key])
    schedule = np.zeros((1, expert_env.horizon, 8), dtype=float)
    schedule[:, 10:28] = 0.03
    schedule[:, 28:46] = -0.03
    for env in (expert_env, policy_env):
        env.setpoint[:] = schedule
        env.sensor_noise[:] = 0.0
        env.sensor_bias[:] = 0.0
        env.sensor_quantization[:] = 0.0
        env._observe_fopdt()

    kp, ki = simc_pi_gains(expert_env.params)
    expert = FOPDTSIMCExpert(expert_env.params, level=0)
    expert.reset(1)
    model = H4CNN(window=8, latent_dim=48, hidden=32, du_max=0.25)
    model.initialize_incremental_pi(kp[0], ki[0])
    runner = H4PolicyRunner(model, deterministic=True)
    runner.reset(1)

    for tick in range(expert_env.horizon - 1):
        expert_command = expert.act(expert_env.measurement, tick)
        policy_command = runner.act(policy_env.measurement, tick)
        assert np.allclose(policy_command, expert_command, rtol=0.0, atol=1e-6)
        expert_env.step(expert_command)
        policy_env.step(policy_command)

    expert_iae = float(np.abs(expert_env.true_history).sum())
    policy_iae = float(np.abs(policy_env.true_history).sum())
    assert np.max(np.abs(expert_env.applied_history)) > 1e-3
    assert np.max(np.abs(expert_env.applied_history - policy_env.applied_history)) <= 1e-6
    assert np.max(np.abs(expert_env.true_history - policy_env.true_history)) <= 1e-6
    assert abs(expert_iae - policy_iae) <= 1e-6


def test_h4_b3_incremental_simc_matches_policy_on_closed_loop_rollout():
    kwargs = dict(level=0, batch_size=1, seed=20261207, horizon=64,
                  split="family_qualification", scenario_names=["S1"],
                  setpoint_excitation=False)
    expert_env = H4RolloutEnvironment(**kwargs)
    policy_env = H4RolloutEnvironment(**kwargs)
    for key in expert_env.params:
        assert np.array_equal(expert_env.params[key], policy_env.params[key])
    for env in (expert_env, policy_env):
        env.sensor_noise[:] = 0.0
        env.sensor_bias[:] = 0.0
        env.sensor_quantization[:] = 0.0
        env._observe_fopdt()

    expert = IncrementalFOPDTSIMCExpert(expert_env.params, level=0)
    kp, ki = expert.kp.copy(), expert.ki.copy()
    expert.reset(1)
    model = H4CNN(window=32, latent_dim=48, hidden=32, du_max=0.25,
                  pi_deadband=0.0, actuator_only=True)
    model.initialize_incremental_pi(kp[0], ki[0], sample_time=expert.sample_time)
    runner = H4PolicyRunner(model, deterministic=True)
    runner.reset(1)

    for tick in range(expert_env.horizon - 1):
        expected = expert.act(expert_env.measurement, tick,
                              previous_command=expert_env.previous_applied)
        requested = runner.act(policy_env.measurement, tick,
                               previous_applied=policy_env.previous_applied)
        assert np.allclose(requested, expected, rtol=0.0, atol=1e-6)
        _, expert_true, expert_applied = expert_env.step(expected)
        _, policy_true, policy_applied = policy_env.step(requested)
        assert np.allclose(policy_applied, expert_applied, rtol=0.0, atol=1e-6)
        assert np.allclose(policy_true, expert_true, rtol=0.0, atol=1e-6)

    expert_iae = float(np.abs(expert_env.true_history).sum())
    policy_iae = float(np.abs(policy_env.true_history).sum())
    assert abs(policy_iae - expert_iae) <= 1e-6
    assert np.max(np.abs(expert_env.applied_history)) <= 1.0


def test_h4_b3_incremental_policy_leaves_saturation_and_slew_to_environment():
    from h4_rollouts import ACTION_SLEW

    kwargs = dict(level=0, batch_size=1, seed=20261207, horizon=24,
                  split="family_qualification", scenario_names=["S4"],
                  setpoint_excitation=False)
    expert_env = H4RolloutEnvironment(**kwargs)
    policy_env = H4RolloutEnvironment(**kwargs)
    for env in (expert_env, policy_env):
        env.sensor_noise[:] = 0.0
        env.sensor_bias[:] = 0.0
        env.sensor_quantization[:] = 0.0
        env._observe_fopdt()

    fixed_gains = {"kp": np.full((1, 8), 2.0), "ki": np.full((1, 8), 4.0)}
    expert = IncrementalFOPDTSIMCExpert(expert_env.params, level=0,
                                         fixed_gains=fixed_gains)
    expert.reset(1)
    model = H4CNN(window=8, latent_dim=48, hidden=32, du_max=0.25,
                  pi_deadband=0.0, actuator_only=True)
    model.initialize_incremental_pi(fixed_gains["kp"][0], fixed_gains["ki"][0])
    runner = H4PolicyRunner(model, deterministic=True)
    runner.reset(1)
    errors = [0.0, 0.0, 0.4, 0.4, 0.4, 0.4, -0.5, -0.5, -0.5]
    requests, applied_commands = [], []

    for tick, error in enumerate(errors):
        measurement = np.full((1, 8), error, dtype=float)
        previous_expert = expert_env.previous_applied.copy()
        previous_policy = policy_env.previous_applied.copy()
        expected = expert.act(measurement, tick, previous_command=previous_expert)
        requested = runner.act(measurement, tick, previous_applied=previous_policy)
        assert np.allclose(requested, expected, rtol=0.0, atol=1e-6)
        _, _, expert_applied = expert_env.step(expected)
        _, _, policy_applied = policy_env.step(requested)
        assert np.allclose(policy_applied, expert_applied, rtol=0.0, atol=1e-6)
        requests.append(requested.copy())
        applied_commands.append(policy_applied.copy())

    requests = np.stack(requests)
    applied_commands = np.stack(applied_commands)
    assert np.any(np.abs(requests) > 1.0)
    assert np.max(np.abs(applied_commands)) <= 1.0
    assert np.max(np.abs(np.diff(applied_commands, axis=0))) <= ACTION_SLEW + 1e-7
    assert np.any(np.abs(requests - applied_commands) > 1e-6)


def test_h4_b2_pi_parity_diagnostic_localizes_stateful_antiwindup_mismatch():
    kwargs = dict(level=0, batch_size=1, seed=64750000, horizon=140, split="train",
                  adr_progress=1.0, scenario_names=["S1"], profile_seed=64750000,
                  disturbance_seed=64750101, sensor_seed=64750201, setpoint_excitation=True)
    expert_env = H4RolloutEnvironment(**kwargs)
    policy_env = H4RolloutEnvironment(**kwargs)
    for key in expert_env.params:
        assert np.array_equal(expert_env.params[key], policy_env.params[key])
    for env in (expert_env, policy_env):
        env.sensor_noise[:] = 0.0
        env.sensor_bias[:] = 0.0
        env.sensor_quantization[:] = 0.0
        env._observe_fopdt()

    kp, ki = simc_pi_gains(expert_env.params)
    expert = FOPDTSIMCExpert(expert_env.params, level=0)
    expert.reset(1)
    model = H4CNN(window=32, latent_dim=48, hidden=32, du_max=0.25)
    model.initialize_incremental_pi(kp[0], ki[0])
    runner = H4PolicyRunner(model, deterministic=True)
    runner.reset(1)

    first_mismatch = None
    previous_step_slew_limited = False
    for tick in range(expert_env.horizon - 1):
        prior_error = expert.previous_error.copy()
        prior_integral = expert.integral.copy()
        prior_command = expert.previous_command.copy()
        measurement = expert_env.measurement.copy()
        active = np.abs(measurement) > float(expert.config["deadband"])
        raw_pi = np.where(active, expert.kp * measurement, 0.0) + prior_integral
        bounded_pi = np.clip(raw_pi, -1.0, 1.0)
        expert_command = expert.act(expert_env.measurement, tick)
        policy_command = runner.act(policy_env.measurement, tick)
        if first_mismatch is None and not np.allclose(policy_command, expert_command, rtol=0.0, atol=1e-6):
            first_mismatch = {
                "tick": tick,
                "channels": np.flatnonzero(np.abs(policy_command[0] - expert_command[0]) > 1e-6).tolist(),
                "previous_step_slew_limited": previous_step_slew_limited,
                "prior_error": prior_error[0].copy(),
                "prior_integral": prior_integral[0].copy(),
                "prior_command": prior_command[0].copy(),
                "expert_command": expert_command[0].copy(),
                "policy_command": policy_command[0].copy(),
            }
        previous_step_slew_limited = bool(np.any(np.abs(bounded_pi - expert_command) > 1e-12))
        expert_env.step(expert_command)
        policy_env.step(policy_command)

    expert_iae = float(np.abs(expert_env.true_history).sum())
    policy_iae = float(np.abs(policy_env.true_history).sum())
    assert first_mismatch is not None
    assert first_mismatch["tick"] == 13
    assert first_mismatch["channels"] == [1, 4]
    assert first_mismatch["previous_step_slew_limited"]
    assert np.allclose(first_mismatch["prior_integral"][[1, 4]], 0.0, atol=1e-12)
    assert np.allclose(first_mismatch["prior_command"][[1, 4]], -0.25, atol=1e-12)
    assert abs(expert_iae - policy_iae) > 1e-6


def test_h4_pi_gain_initializer_rejects_bad_shapes_and_nonfinite_values():
    model = H4CNN(window=8, latent_dim=48, hidden=32)
    with pytest.raises(ValueError, match="shape"):
        model.initialize_incremental_pi(np.ones(7), np.ones(8))
    with pytest.raises(ValueError, match="finite"):
        model.initialize_incremental_pi(np.full(8, np.nan), np.ones(8))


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