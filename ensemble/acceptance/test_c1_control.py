import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import c1_rollouts as Rollouts
import c1_training as Training
import c1_tuning as Tuning
import plant_c1 as Plant
from c1_controllers import C1IncrementalPID, C1RLSGainPID, C1ScheduledPID
from c1_experts import class_rule_gain_initialization
from c1_policy import C1CNN, C1CNNController, INPUT_CHANNELS


def _profile(seed):
    return Plant.sample_profile(np.random.default_rng(seed))


def test_c1_profile_sampler_is_seeded_balanced_and_within_registered_ranges():
    first = Plant.sample_profiles(np.random.default_rng(20261210), 12)
    second = Plant.sample_profiles(np.random.default_rng(20261210), 12)
    assert first.keys() == second.keys()
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])
    assert Plant.validate_params(first)
    assert first["K"].shape == (12, Plant.N_X)
    assert first["actuator_tau"].shape == (12, Plant.N_X)
    assert all(np.array_equal(np.bincount(row, minlength=4), (2, 2, 2, 2))
               for row in first["class_id"])


def test_c1_sampler_rejects_unregistered_channel_class_balance():
    params = _profile(1)
    params["class_id"][0, 0] = params["class_id"][0, 1]
    with pytest.raises(ValueError, match="exactly two channels"):
        Plant.validate_params(params)


def test_c1_scenarios_have_registered_reference_disturbances_and_horizon():
    assert Plant.setpoint_profile(160, "S4").max() == 0.0
    reference = Plant.setpoint_profile(160, "S1")
    np.testing.assert_allclose(reference[19], 0.0)
    np.testing.assert_allclose(reference[20], 0.5)
    np.testing.assert_allclose(reference[55], -0.25)
    np.testing.assert_allclose(reference[90], 0.25)
    s1 = Plant.disturbance_profile("S1")
    assert np.all(s1[:40] == 0.0)
    assert np.all(s1[40:, 0] == 0.25)
    assert np.count_nonzero(Plant.disturbance_profile("S2")[:, 5]) == 1
    assert np.all(Plant.disturbance_profile("S5") == 0.0)


def test_c1_noise_is_reproducible_and_only_changes_measurement():
    params = _profile(2)
    first = Rollouts.C1Environment(params, ["S4"], [78123])
    second = Rollouts.C1Environment(params, ["S4"], [78123])
    for _ in range(30):
        first.step(np.zeros((1, Plant.N_X)))
        second.step(np.zeros((1, Plant.N_X)))
    np.testing.assert_array_equal(first.measured, second.measured)
    np.testing.assert_array_equal(first.true_output, second.true_output)
    assert np.max(np.abs(first.true_output)) == 0.0
    assert np.max(np.abs(first.measured)) > 0.0


def test_c1_common_random_numbers_allow_repeated_seed_for_paired_candidates():
    profile = _profile(20)
    params = {key: np.concatenate((value, value), axis=0) for key, value in profile.items()}
    env = Rollouts.C1Environment(params, ["S4", "S4"], [78130, 78130])
    np.testing.assert_array_equal(env.measured[0, 0], env.measured[1, 0])
    np.testing.assert_array_equal(env.measured_error[0], env.measured_error[1])


def test_c1_actuator_applies_magnitude_slew_and_lag_limits():
    params = _profile(3)
    params["actuator_tau"][:] = 2.0
    env = Rollouts.C1Environment(params, ["S4"], [78124])
    env.step(np.ones((1, Plant.N_X)))
    np.testing.assert_allclose(env.requested[0, 0], Plant.DU_MAX)
    expected = Plant.DU_MAX * (1.0 - np.exp(-0.5))
    np.testing.assert_allclose(env.applied[0, 0], expected)
    assert np.max(np.abs(env.applied[0])) <= Plant.U_MAX


def test_c1_balanced_dynamic_classes_remain_finite_under_bounded_open_loop_input():
    rng = np.random.default_rng(23)
    profiles = [Plant.sample_profile(rng) for _ in range(5)]
    switches = [Plant.sample_switch_profile(rng, profile) for profile in profiles]
    params = {key: np.concatenate([profile[key] for profile in profiles], axis=0)
              for key in profiles[0]}
    switch_params = {key: np.concatenate([profile[key] for profile in switches], axis=0)
                     for key in switches[0]}
    env = Rollouts.C1Environment(params, ["S1", "S2", "S3", "S4", "S5"],
                                 [78131, 78132, 78133, 78134, 78135],
                                 switch_params=switch_params)
    for tick in range(env.horizon - 1):
        request = np.full((env.batch, Plant.N_X), 0.08 * np.sin(tick / 9.0))
        env.step(request)
    assert np.isfinite(env.state).all()
    assert np.isfinite(env.true_output).all()
    assert np.max(np.abs(env.true_output)) < 1e3
    assert np.max(np.abs(env.applied)) <= Plant.U_MAX
    assert np.max(np.abs(np.diff(env.applied[:, :-1], axis=1))) <= Plant.DU_MAX + 1e-9


def test_c1_s5_switches_parameters_without_resetting_state_or_class_layout():
    rng = np.random.default_rng(4)
    params = _profile(4)
    switched = Plant.sample_switch_profile(rng, params)
    env = Rollouts.C1Environment(params, ["S5"], [78125], switch_params=switched)
    for _ in range(Rollouts.SWITCH_TICK - 1):
        env.step(np.zeros((1, Plant.N_X)))
    old_state = env.state.copy()
    expected_state = Plant.advance(old_state, env.applied_input, env.disturbance[:, 99], 99, params)
    env.step(np.zeros((1, Plant.N_X)))
    np.testing.assert_allclose(env.state, expected_state)
    np.testing.assert_array_equal(env.params["class_id"], switched["class_id"])
    assert not np.array_equal(env.params["K"], params["K"])
    assert env.tick == Rollouts.SWITCH_TICK


def test_incremental_pid_and_rls_pid_have_finite_actions_with_registered_shapes():
    gains = {key: np.full(Plant.N_X, value) for key, value in
             (("kp", 0.5), ("ki", 0.03), ("kd", 0.01))}
    pid = C1IncrementalPID(gains)
    pid.reset(1)
    measured = np.full((1, Plant.N_X), 0.1)
    reference = np.zeros_like(measured)
    applied = np.zeros_like(measured)
    action = pid.act(measured, reference, applied)
    assert action.shape == measured.shape and np.isfinite(action).all()
    arx = np.tile(np.array([[0.8, -0.1]]), (Plant.N_X, 1))
    rls = C1RLSGainPID(gains, arx)
    rls.reset(1)
    for tick in range(5):
        action = rls.act(measured, reference, applied, tick)
    assert action.shape == measured.shape and np.isfinite(action).all()
    assert np.all((rls.gain_scale >= 0.5) & (rls.gain_scale <= 2.0))


def test_scheduled_pid_switches_gains_only_for_s5_without_resetting_error_history():
    initial = np.full((1, 3, Plant.N_X), 0.05)
    target = np.full((1, 3, Plant.N_X), 0.25)
    controller = C1ScheduledPID(initial, target, np.array([0, 0]), ("S4", "S5"))
    controller.reset(2)
    measured = np.full((2, Plant.N_X), 0.2)
    reference = np.zeros_like(measured)
    applied = np.zeros_like(measured)
    controller.act(measured, reference, applied, 0)
    prior_error = controller.pid.previous_error.copy()
    controller.act(measured, reference, applied, Rollouts.SWITCH_TICK)
    np.testing.assert_array_equal(controller.pid.previous_error[0], prior_error[0])
    np.testing.assert_array_equal(controller.pid.gains["kp"][0], initial[0, 0])
    np.testing.assert_array_equal(controller.pid.gains["kp"][1], target[0, 0])


def test_c1_training_data_contains_normalized_actions_and_auxiliary_targets():
    rng = np.random.default_rng(24)
    profile = Plant.sample_profile(rng)
    switch = Plant.sample_switch_profile(rng, profile)
    gains = class_rule_gain_initialization(profile)
    switch_gains = class_rule_gain_initialization(switch)
    noise = np.arange(78160, 78165, dtype=np.int64)[None, :]
    data = Training.collect_expert_sequences(
        profile, switch, gains, noise, switch_gains=switch_gains,
        horizon=128, stride=8)
    assert data.validate()
    assert len(data) == 5 * 8
    assert np.all((data.parameter_mask >= 0.0) & (data.parameter_mask <= 1.0))
    assert np.all((data.class_target >= 0) & (data.class_target < 4))
    assert data.quiet_mask.shape == (len(data), Plant.N_X)
    assert np.any(data.quiet_mask)
    assert np.max(np.abs(data.action_target)) <= 1.0


def test_incremental_pid_interface_matches_direct_equation_through_s5_switch():
    rng = np.random.default_rng(25)
    profile = Plant.sample_profile(rng)
    switch = Plant.sample_switch_profile(rng, profile)
    gains = np.full((1, 3, Plant.N_X), 0.0)
    gains[:, 0, :] = 4.0
    gains[:, 1, :] = 0.25
    gains[:, 2, :] = 0.15
    switch_gains = gains.copy()
    switch_gains[:, 0, :] = 5.0
    result = Training.incremental_pid_parity(
        profile, switch, gains, switch_gains,
        np.arange(78170, 78175, dtype=np.int64)[None, :])
    assert result["status"] == "PASS"
    assert result["max_command_difference"] <= 1e-6
    assert result["iae_difference"] <= 1e-6


def test_s4_quiet_action_loss_penalizes_commands_over_registered_false_action_limit():
    model = C1CNN()
    with torch.no_grad():
        model.action_head.bias.fill_(1.0)
    history = torch.zeros((1, INPUT_CHANNELS, model.history))
    action_target = torch.zeros((1, Plant.N_X))
    parameter_target = torch.zeros((1, Plant.N_X, 6))
    parameter_mask = torch.zeros_like(parameter_target)
    class_target = torch.zeros((1, Plant.N_X), dtype=torch.long)
    quiet_mask = torch.ones((1, Plant.N_X))
    _, losses = Training.c1_multitask_loss(
        model, history, action_target, parameter_target, parameter_mask,
        class_target, quiet_mask)
    assert losses["false_action"].item() > 0.0
    _, no_quiet_loss = Training.c1_multitask_loss(
        model, history, action_target, parameter_target, parameter_mask,
        class_target, torch.zeros_like(quiet_mask))
    assert no_quiet_loss["false_action"].item() == 0.0


def test_c1_cnn_has_zero_initialized_residual_and_history_only_adapter():
    torch.manual_seed(7)
    model = C1CNN()
    sample = torch.zeros((2, INPUT_CHANNELS, model.history))
    action, parameter_prediction, class_logits = model.forward_all(sample)
    assert torch.count_nonzero(action) == 0
    assert parameter_prediction.shape == (2, Plant.N_X, 6)
    assert class_logits.shape == (2, Plant.N_X, 4)
    assert torch.isfinite(parameter_prediction).all()
    assert torch.isfinite(class_logits).all()
    (parameter_prediction.square().mean() + class_logits.square().mean()).backward()
    assert model.parameter_head.weight.grad is not None
    assert model.class_head.weight.grad is not None
    controller = C1CNNController(model, device="cpu")
    controller.reset(1)
    zero = np.zeros((1, Plant.N_X))
    action = controller.act(zero, zero, zero, 0)
    np.testing.assert_array_equal(action, zero)
    with pytest.raises(ValueError, match="consecutive"):
        controller.act(zero, zero, zero, 2)


def test_c1_profile_metrics_separate_true_quality_from_measured_noise():
    params = _profile(5)
    env = Rollouts.C1Environment(params, ["S4"], [78126])
    metrics = Rollouts.profile_metrics(env)[0]
    assert metrics["scenario"] == "S4"
    assert metrics["IAE"] == 0.0
    assert metrics["FA"] == 0.0
    assert len(metrics["K_true"]) == Rollouts.HORIZON
    assert len(metrics["K_measured"]) == Rollouts.HORIZON


def test_c1_cmaes_and_paired_evaluator_smoke_on_development_profiles():
    rng = np.random.default_rng(21)
    params = Plant.sample_profiles(rng, 2)
    switch_params = Plant.sample_profiles(rng, 2)
    switch_params["class_id"] = params["class_id"].copy()
    # Keep every switched profile valid while preserving channel-class assignment.
    switch_params = {
        key: np.concatenate([
            Plant.sample_switch_profile(np.random.default_rng(90_000 + row),
                                        {name: value[row:row + 1] for name, value in params.items()})[key]
            for row in range(2)
        ], axis=0)
        for key in params
    }
    noise = np.arange(2 * len(Rollouts.SCENARIOS), dtype=np.int64).reshape(2, -1) + 78140
    gains, metadata = Tuning.tune_pid(
        params, noise, optimizer_seed=33, robust=True, budget=Tuning.SMOKE_BUDGET,
        switch_params=switch_params, horizon=64, infrastructure_smoke=True)
    assert gains.shape == (3, Plant.N_X)
    assert metadata["objective_evaluations"] == Tuning.SMOKE_BUDGET
    assert metadata["rollouts_per_candidate"] == 2 * len(Rollouts.SCENARIOS)
    matched = class_rule_gain_initialization(params)
    rows = Tuning.evaluate_pid(params, matched, noise, switch_params=switch_params, horizon=64)
    assert len(rows) == 2 * len(Rollouts.SCENARIOS)
    assert all(np.isfinite(row["IAE"]) for row in rows)


def test_c1_tuner_rejects_unregistered_primary_budget():
    params = _profile(22)
    noise = np.arange(len(Rollouts.SCENARIOS), dtype=np.int64) + 78150
    with pytest.raises(ValueError, match="frozen at"):
        Tuning.tune_pid(params, noise[None, :], optimizer_seed=34, robust=False, budget=100)


def test_c1_runtime_profiler_cli_imports_from_project_root():
    root = Path(__file__).resolve().parents[2]
    script = root / "tools" / "profile_c1_tuning.py"
    result = subprocess.run([sys.executable, str(script), "--help"], cwd=root,
                            capture_output=True, text=True, check=True)
    assert "runtime profile" in result.stdout