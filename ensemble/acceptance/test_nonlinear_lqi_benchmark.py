import numpy as np
import pytest

from config import T_TOTAL
from tools.nonlinear_lqi_benchmark import (
    DEFAULT_SCENARIOS,
    bounded_increment_command,
    episode_metrics,
    scenario_data,
    scenario_onset,
)


def test_benchmark_covers_all_requested_scenarios():
    assert DEFAULT_SCENARIOS == ("S1", "S2", "S3", "S4", *[f"T{i}" for i in range(1, 13)])
    for name in DEFAULT_SCENARIOS:
        disturbance, description = scenario_data(name)
        assert disturbance.shape == (1, T_TOTAL, 8)
        assert description
        assert scenario_onset(disturbance) >= 0


def test_s4_is_quiet_and_has_zero_disturbance_energy():
    disturbance, _ = scenario_data("S4")
    assert scenario_onset(disturbance) == 0
    assert not np.any(disturbance)


def test_bounded_increment_command_enforces_both_actuator_limits():
    command, increment = bounded_increment_command(
        np.array([0.95, -0.95]), np.array([0.7, -0.7]), du_limit=0.2, u_limit=1.0)

    np.testing.assert_allclose(command, [1.0, -1.0])
    np.testing.assert_allclose(increment, [0.05, -0.05])
    assert np.max(np.abs(increment)) <= 0.2


def test_episode_metrics_expose_static_settling_overshoot_and_fa_separately():
    y = np.zeros((T_TOTAL, 8))
    y[20:35, 0] = 0.2
    y[35:, 0] = 0.01
    y[20:25, 1] = -0.1
    y[25:, 1] = 0.005
    u = np.zeros((T_TOTAL, 8))
    u[-5:, 2] = 0.2
    disturbance = np.zeros((1, T_TOTAL, 8))
    disturbance[0, 20:, 0] = 1.0
    active = np.array([True, True, False, False, False, False, False, False])

    metrics = episode_metrics(y, u, disturbance, active, onset=20)

    assert metrics["static_bias_active_last_30"] == pytest.approx(0.0075)
    assert metrics["ts_first_10_consecutive_in_delta"] == 15.0
    assert metrics["overshoot_active_mean"] >= 0.0
    assert metrics["false_alarm_command_fraction_quiet_channels_last_60"] > 0.0
    assert metrics["realized_full_sequence_l2_ratio"] is not None


def test_episode_metrics_does_not_assign_disturbance_metrics_to_quiet_case():
    y = np.zeros((T_TOTAL, 8))
    u = np.zeros_like(y)
    disturbance = np.zeros((1, T_TOTAL, 8))

    metrics = episode_metrics(y, u, disturbance, np.zeros(8, dtype=bool), onset=0)

    assert metrics["static_bias_active_last_30"] is None
    assert metrics["ts_first_10_consecutive_in_delta"] is None
    assert metrics["overshoot_active_mean"] is None
    assert metrics["realized_full_sequence_l2_ratio"] is None
    assert metrics["false_alarm_command_fraction_quiet_channels_last_60"] == 0.0
