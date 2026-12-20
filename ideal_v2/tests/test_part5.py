import unittest
from types import SimpleNamespace

import numpy as np
import torch

from step5_adapt import HistoryEncoder

from ideal_v2.student_v2 import (
    DirectGainEncoder,
    StudentController,
    decode_signed_log_gains,
    detect_oscillation,
    encode_signed_log_gains,
    history_windows,
)
from ideal_v2.run_part5 import _probe_signal


class Part5StudentTests(unittest.TestCase):
    def test_signed_log_encoding_round_trips_signed_physical_gains(self):
        gains = np.asarray([[-4.5, -0.12, -0.01], [0.0, 0.1, 2.0]])

        restored = decode_signed_log_gains(encode_signed_log_gains(gains))

        np.testing.assert_allclose(restored, gains, rtol=1e-6, atol=1e-7)

    def test_network_is_same_size_as_current_history_encoder(self):
        current = HistoryEncoder(3)
        student = DirectGainEncoder()

        current_count = sum(parameter.numel() for parameter in current.parameters())
        student_count = sum(parameter.numel() for parameter in student.parameters())

        self.assertLessEqual(student_count, 2 * current_count)
        self.assertEqual(student_count, current_count)

    def test_windows_are_left_padded_and_exclude_end_sample(self):
        y = np.asarray([[1.0, 2.0, 99.0]], dtype=np.float32)
        u = np.asarray([[4.0, 5.0, 98.0]], dtype=np.float32)

        window = history_windows(y, u, end=2, width=4)

        np.testing.assert_array_equal(window[0, 0], [0.0, 0.0, 1.0, 2.0])
        np.testing.assert_array_equal(window[0, 1], [0.0, 0.0, 4.0, 5.0])

    def test_selected_probe_matches_part4c_candidate_21(self):
        signal = _probe_signal("stairs_a1_l20")

        self.assertEqual(signal.shape, (300,))
        self.assertEqual(np.count_nonzero(signal), 20)
        self.assertAlmostEqual(float(np.max(np.abs(signal))), 0.08)

    def test_oscillation_detector_uses_history_only(self):
        values = np.sin(np.linspace(0.0, 6.0 * np.pi, 300))[None, :]

        detected = detect_oscillation(values, tick=300)

        self.assertTrue(bool(detected[0]))
        self.assertFalse(bool(detect_oscillation(values, tick=10)[0]))

    def test_bumpless_switch_preserves_command(self):
        models = [DirectGainEncoder() for _ in range(3)]
        controller = StudentController(
            models, np.ones(2), np.zeros(3), np.ones(3),
            np.asarray([[-10.0] * 3, [10.0] * 3]), mode="adaptive",
            uncertainty_threshold=0.5)
        context = SimpleNamespace(
            indices=np.asarray([0]), previous_error=np.asarray([0.2]),
            derivative=np.asarray([-0.1]), activation_tick=300,
            y_history=np.zeros((1, 300)), u_history=np.zeros((1, 300)))
        controller.reset(context)
        controller.gains[:] = [[2.0, 0.5, 0.2]]
        controller.initialized[:] = True
        controller.integral[:] = 0.7
        error = np.asarray([0.4])
        before = controller._command(controller.gains, error,
                                     controller.integral, controller.derivative)
        proposed = np.asarray([[1.0, 0.25, 0.05]])

        controller._switch_bumpless(proposed, np.asarray([True]), error)
        after = controller._command(controller.gains, error,
                                    controller.integral, controller.derivative)

        np.testing.assert_allclose(after, before, atol=1e-10)

    def test_fallback_share_aggregates_repeated_profiles_by_object(self):
        controller = StudentController(
            [DirectGainEncoder() for _ in range(3)], np.ones(2), np.zeros(3),
            np.ones(3), np.asarray([[-10.0] * 3, [10.0] * 3]),
            mode="frozen", uncertainty_threshold=0.5)
        context = SimpleNamespace(
            indices=np.asarray([0]), previous_error=np.zeros(1),
            derivative=np.zeros(1), activation_tick=300,
            y_history=np.zeros((1, 300)), u_history=np.zeros((1, 300)))

        controller.reset(context)
        controller.fallback[0] = True
        controller.reset(context)
        controller.fallback[0] = False
        summary = controller.summary()

        np.testing.assert_allclose(
            summary["fallback_episode_fraction_by_object"], [0.5])

    def test_bumpless_switch_skips_unrepresentable_integrator_state(self):
        controller = StudentController(
            [DirectGainEncoder() for _ in range(3)], np.ones(2), np.zeros(3),
            np.ones(3), np.asarray([[-10.0] * 3, [10.0] * 3]),
            mode="adaptive", uncertainty_threshold=0.5)
        context = SimpleNamespace(
            indices=np.asarray([0]), previous_error=np.zeros(1),
            derivative=np.zeros(1), activation_tick=300,
            y_history=np.zeros((1, 300)), u_history=np.zeros((1, 300)))
        controller.reset(context)
        controller.gains[:] = [[1.0, 0.5, 0.0]]
        controller.initialized[:] = True
        controller.integral[:] = 1.0e6
        error = np.asarray([0.4])
        proposed = np.asarray([[1000.0, 1.0e-6, 0.0]])
        previous_gains = controller.gains.copy()

        transferred = controller._switch_bumpless(
            proposed, np.asarray([True]), error)

        np.testing.assert_array_equal(transferred, [False])
        np.testing.assert_array_equal(controller.gains, previous_gains)
        self.assertEqual(controller.skipped_updates, 1)
        self.assertEqual(controller.max_bumpless_residual, 0.0)


if __name__ == "__main__":
    unittest.main()