import unittest

import numpy as np

from ideal_v2.hybrid_v2 import (GAIN_SCALES, choose_scale_index,
                                gain_magnitude_limits, parameter_corner_batch,
                                project_gain_box, uncertainty_radius)


class Part6bHybridTests(unittest.TestCase):
    def test_uncertainty_maps_to_declared_plant_radius(self):
        self.assertAlmostEqual(uncertainty_radius(0.0), 0.20)
        self.assertAlmostEqual(uncertainty_radius(0.25), 0.30)
        self.assertAlmostEqual(uncertainty_radius(0.5), 0.40)
        self.assertAlmostEqual(uncertainty_radius(float("inf")), 0.40)
        self.assertAlmostEqual(uncertainty_radius(float("nan")), 0.40)

    def test_corner_count_and_delay_offsets_match_protocol(self):
        unstable = {
            "kind": np.asarray(["unstable"]),
            "K": np.asarray([1.0]), "T": np.asarray([2.0]),
            "omega_n": np.asarray([np.nan]), "zeta": np.asarray([np.nan]),
            "delay": np.asarray([10.4]),
        }
        corners, count = parameter_corner_batch(unstable, np.asarray([0.0]))
        self.assertEqual(count, 21)
        self.assertEqual(len(corners["kind"]), count)
        self.assertEqual(set(corners["delay"]), {8, 9, 10, 11, 12})
        self.assertIn(0.8, corners["K"])
        self.assertIn(1.2, corners["K"])

        oscillatory = {
            "kind": np.asarray(["oscillatory"]),
            "K": np.asarray([1.0]), "T": np.asarray([np.nan]),
            "omega_n": np.asarray([2.0]), "zeta": np.asarray([0.1]),
            "delay": np.asarray([5.0]),
        }
        _, oscillatory_count = parameter_corner_batch(
            oscillatory, np.asarray([float("inf")]))
        self.assertEqual(oscillatory_count, 41)

    def test_gain_box_caps_magnitudes_and_preserves_knn_signs(self):
        train = {
            "kind": np.asarray(["unstable", "unstable", "sign", "sign"]),
            "K": np.asarray([1.0, 2.0, 1.0, -1.0]),
        }
        labels = np.asarray([[1.0, 0.1, 0.0], [3.0, 0.3, 0.0],
                             [2.0, 0.2, 0.0], [-4.0, -0.4, 0.0]])
        limits = gain_magnitude_limits(train, labels)
        query = {"kind": np.asarray(["unstable", "sign"]),
                 "K": np.asarray([1.0, -2.0])}
        projected = project_gain_box(np.asarray([[10.0, 1.0, 2.0],
                                                 [-10.0, -1.0, -2.0]]),
                                     query, limits)
        self.assertTrue(np.all(projected[0] >= 0.0))
        self.assertTrue(np.all(projected[1] <= 0.0))
        self.assertTrue(np.all(np.abs(projected[0]) <= limits["unstable"]))
        self.assertTrue(np.all(np.abs(projected[1]) <= limits["sign"]))

    def test_scale_selector_prefers_largest_feasible_and_marks_none(self):
        feasible = np.zeros((len(GAIN_SCALES), 3), dtype=bool)
        feasible[1, 0] = True
        feasible[3, 0] = True
        feasible[2, 1] = True
        selected = choose_scale_index(feasible)
        self.assertEqual(selected.tolist(), [1, 2, 5])


if __name__ == "__main__":
    unittest.main()