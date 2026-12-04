import numpy as np
import pytest

from tools.lqi_failure_bisection import (DiagnosticLQI, _channel_diagnostics, _channel_tail_summary,
                                         _paired_difference, _product_key, _variant_specs)
from tools.nonlinear_lqi_benchmark import transform_state_space_coordinates


def _design():
    n_state, n_input, n_integral = 17, 8, 6
    gain = np.zeros((n_input, n_state + n_input + n_integral))
    gain[0, 0] = 100.0
    return [{
        "tick": 0,
        "A": np.eye(n_state),
        "B": np.zeros((n_state, n_input)),
        "C": np.zeros((8, n_state)),
        "observer_gain": np.zeros((n_state, 8)),
        "lqi_gain": gain,
        "state_scale": np.ones(n_state),
    }]


def test_oracle_feedback_does_not_depend_on_noisy_measurement():
    design = _design()
    left, right = DiagnosticLQI(design, "oracle"), DiagnosticLQI(design, "oracle")
    left.reset(1)
    right.reset(1)
    state = np.zeros((1, 17))
    state[0, 0] = 1.0

    command_left = left.act(np.zeros((1, 8)), 0, state)
    command_right = right.act(np.full((1, 8), 0.4), 0, state)

    np.testing.assert_array_equal(command_left, command_right)
    np.testing.assert_allclose(left.diagnostics[0]["state_estimation_error_norm"], 0.0)


def test_diagnostic_lqi_records_rate_limit_absolute_saturation_and_integrator_freeze():
    controller = DiagnosticLQI(_design(), "oracle")
    controller.reset(1)
    state = np.zeros((1, 17))
    state[0, 0] = 1.0

    commands = [controller.act(np.zeros((1, 8)), tick, state) for tick in range(40)]
    commands = np.stack(commands, axis=1)
    increments = np.diff(np.concatenate((np.zeros((1, 1, 8)), commands), axis=1), axis=1)

    assert np.max(np.abs(commands)) <= 1.0
    assert np.max(np.abs(increments)) <= controller.du_limit + 1e-12
    assert any(item["absolute_saturated"][0] for item in controller.diagnostics)
    assert any(item["integrator_frozen"][0] for item in controller.diagnostics)


def test_bisection_variants_separate_sensor_noise_schedule_and_vibration_penalty():
    specs = _variant_specs({
        "scheduled": ["scheduled"], "single_gain": ["single"], "per_tick": ["per_tick"],
        "constraint_0": ["no vibration penalty"], "constraint_100": ["stronger vibration penalty"],
    })

    assert specs["lqi_oracle_noiseless"][1:] == ("oracle", False, False)
    assert specs["lqi_oracle_sensor_noise_ignored"][1:] == ("oracle", True, True)
    assert specs["lqi_observer_noiseless"][1:] == ("true_output", False, False)
    assert specs["lqi_observer_noisy"][1:] == ("measured_output", True, False)
    assert specs["lqi_single_gain_noisy"][0] == ["single"]
    assert specs["lqi_per_tick_noisy"][0] == ["per_tick"]


def test_paired_difference_reports_candidate_minus_reference_with_ci():
    report = _paired_difference([3.0, 5.0, 7.0], [1.0, 2.0, 3.0])

    assert report["mean_candidate_minus_pid"] == pytest.approx(3.0)
    assert report["sd"] == pytest.approx(1.0)
    assert report["ci95"][0] < report["mean_candidate_minus_pid"] < report["ci95"][1]
    assert report["n"] == 3


def test_channel_tail_diagnostics_reports_all_eight_outputs_and_x3_bias():
    outputs = np.zeros((140, 8), dtype=float)
    outputs[-30:, 2] = -0.25
    outputs[-30:, 5] = 0.1

    report = _channel_diagnostics(outputs)

    assert tuple(report) == tuple(f"x{index}" for index in range(1, 9))
    assert report["x3"]["tail_signed_bias"] == pytest.approx(-0.25)
    assert report["x3"]["tail_mae"] == pytest.approx(0.25)
    assert report["x6"]["tail_signed_bias"] == pytest.approx(0.1)


def test_channel_tail_summary_keeps_pid_and_lqi_separate():
    episode_rows = [
        {"controller": "pid_matched", "channel_tail_residuals": _channel_diagnostics(np.ones((30, 8)))},
        {"controller": "lqi_observer_noisy", "channel_tail_residuals": _channel_diagnostics(np.full((30, 8), -0.5))},
    ]

    report = _channel_tail_summary(episode_rows)

    assert report["pid_matched"]["x3"]["tail_signed_bias"]["mean"] == pytest.approx(1.0)
    assert report["lqi_observer_noisy"]["x3"]["tail_signed_bias"]["mean"] == pytest.approx(-0.5)
    assert report["lqi_observer_noisy"]["x3"]["tail_mae"]["mean"] == pytest.approx(0.5)


def test_state_space_schedule_transform_preserves_physical_dynamics_and_outputs():
    A_physical = np.array([[0.8, 0.3], [-0.2, 0.9]])
    B_physical = np.array([[1.0], [0.4]])
    C_physical = np.array([[0.2, 1.5]])
    E_physical = np.array([[0.5], [-0.7]])
    local_scale = np.array([2.0, 3.0])
    common_scale = np.array([5.0, 7.0])

    A_local = A_physical * local_scale[None, :] / local_scale[:, None]
    B_local = B_physical / local_scale[:, None]
    C_local = C_physical * local_scale[None, :]
    E_local = E_physical / local_scale[:, None]
    A_common, B_common, C_common, E_common = transform_state_space_coordinates(
        A_local, B_local, C_local, E_local, local_scale, common_scale)

    state_common = np.array([0.3, -0.2])
    command = np.array([0.4])
    disturbance = np.array([-0.6])
    state_next_common = A_common @ state_common + B_common @ command + E_common @ disturbance
    output_common = C_common @ state_common
    state_physical = common_scale * state_common
    expected_next_physical = (A_physical @ state_physical + B_physical @ command
                              + E_physical @ disturbance)

    assert common_scale * state_next_common == pytest.approx(expected_next_physical)
    assert output_common == pytest.approx(C_physical @ state_physical)


def test_state_space_schedule_transform_rejects_nonpositive_scales():
    with pytest.raises(ValueError):
        transform_state_space_coordinates(
            np.eye(2), np.ones((2, 1)), np.ones((1, 2)), np.ones((2, 1)),
            np.array([1.0, 0.0]), np.ones(2))


def test_product_key_is_ascii_and_maps_known_nomenclature():
    assert _product_key("Вал Ø32, сталь 45") == "shaft"
