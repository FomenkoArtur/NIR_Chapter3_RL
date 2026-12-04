import numpy as np
import pytest

from tools.hard_product_benchmark import CommandDelay, _gain_shift, _paired_difference
from tools.scalability_profiles import HARD_PRODUCT_SPECS, hard_product_profiles


class _SequenceController:
    def reset(self, batch_size):
        self.batch_size = batch_size
        self.tick = 0

    def act(self, measured, tick=0):
        value = float(self.tick)
        self.tick += 1
        return np.full((self.batch_size, 8), value)


def test_command_delay_emits_zero_then_delays_requested_commands_by_ticks():
    controller = _SequenceController()
    actuator = CommandDelay(controller, delay_ticks=2)
    actuator.reset(1)

    outputs = [actuator.act(np.zeros((1, 8)), tick)[0, 0] for tick in range(5)]

    assert outputs == pytest.approx([0.0, 0.0, 0.0, 1.0, 1.0])


def test_zero_command_delay_is_identity():
    controller = _SequenceController()
    actuator = CommandDelay(controller, delay_ticks=0)
    actuator.reset(1)

    assert actuator.act(np.zeros((1, 8)))[0, 0] == pytest.approx(0.0)
    assert actuator.act(np.zeros((1, 8)))[0, 0] == pytest.approx(1.0)


def test_command_actuator_applies_common_slew_limit_before_delay():
    controller = _SequenceController()
    actuator = CommandDelay(controller, delay_ticks=1, du_limit=0.25)
    actuator.reset(1)

    outputs = [actuator.act(np.zeros((1, 8)), tick)[0, 0] for tick in range(5)]

    assert outputs == pytest.approx([0.0, 0.0, 0.25, 0.5, 0.75])
    assert max(np.abs(np.diff(outputs))) <= 0.25


def test_hard_product_profiles_predeclare_authority_coupling_and_deadtime_axes():
    profiles = hard_product_profiles()

    assert set(profiles) == set(HARD_PRODUCT_SPECS)
    assert profiles["authority_x2p5_delay_3"]["actuator_delay_ticks"] == 3
    assert all(profiles["authority_x2p5_delay_3"]["multipliers"][key] == 2.5
               for key in ("kx", "kf", "kv", "kh", "kag"))
    assert all(profiles["coupling_x4_slow_delay_2"]["multipliers"][key] == 4.0
               for key in ("cw", "cv", "cvz", "cb", "kpw"))
    assert all(profile["synthetic"] for profile in profiles.values())


def test_paired_difference_reports_candidate_minus_reference_and_interval():
    report = _paired_difference([3.0, 5.0, 7.0], [1.0, 2.0, 3.0])

    assert report["mean_difference"] == pytest.approx(3.0)
    assert report["n"] == 3
    assert report["ci95"][0] < 3.0 < report["ci95"][1]


def test_gain_shift_ignores_zeroed_derivative_gains():
    base = {"kp": np.ones(8), "ki": np.ones(8), "kd": np.zeros(8)}
    tuned = {"kp": np.full(8, 2.0), "ki": np.ones(8), "kd": np.zeros(8)}

    report = _gain_shift(base, tuned)

    assert report["median_fold_change"] == pytest.approx(np.sqrt(2.0))
