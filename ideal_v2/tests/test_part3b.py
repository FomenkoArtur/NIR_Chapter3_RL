import unittest

import numpy as np

from ideal_v2.run_part3b import knn_predict, stratified_indices
from ideal_v2.robust_search import maximum_sensitivity, parameter_corners


def _objects():
    return {
        "kind": np.asarray(
            ["unstable"] * 5 + ["oscillatory"] * 5 + ["sign"] * 10),
        "K": np.asarray([1.0, 1.2, 1.4, 1.6, 1.8]
                        + [1.0] * 5
                        + [1.0, 1.1, 1.2, 1.3, 1.4,
                           -1.0, -1.1, -1.2, -1.3, -1.4]),
        "T": np.asarray([2.0] * 5 + [np.nan] * 5 + [2.0] * 10),
        "omega_n": np.asarray([np.nan] * 5 + [2.0, 2.2, 2.4, 2.6, 2.8]
                               + [np.nan] * 10),
        "zeta": np.asarray([np.nan] * 5 + [0.1, 0.12, 0.14, 0.16, 0.18]
                           + [np.nan] * 10),
        "delay": np.asarray([20] * 5 + [5] * 5 + [20] * 10),
    }


class RobustPart3bTests(unittest.TestCase):
    def test_stratified_selection_is_reproducible_and_disjoint(self):
        objects = _objects()
        counts = {"unstable": 2, "oscillatory": 2, "sign": 4}

        first = stratified_indices(objects, counts, seed=77)
        second = stratified_indices(objects, counts, seed=77)

        np.testing.assert_array_equal(first, second)
        self.assertEqual(len(np.unique(first)), sum(counts.values()))
        for kind, count in counts.items():
            self.assertEqual(np.count_nonzero(objects["kind"][first] == kind), count)

    def test_parameter_corners_include_nominal_and_all_delay_offsets(self):
        objects = _objects()
        unstable = parameter_corners(objects, 0)
        oscillatory = parameter_corners(objects, 5)
        sign = parameter_corners(objects, 10)

        self.assertEqual(len(unstable["kind"]), 21)
        self.assertEqual(len(oscillatory["kind"]), 41)
        self.assertEqual(len(sign["kind"]), 21)
        self.assertEqual(unstable["K"][0], objects["K"][0])
        self.assertEqual(oscillatory["omega_n"][0], objects["omega_n"][5])
        self.assertEqual(set(np.unique(unstable["delay"])), {18, 19, 20, 21, 22})

    def test_maximum_sensitivity_is_finite_for_nominal_pid(self):
        objects = _objects()
        row = {name: values[:1].copy() for name, values in objects.items()}
        ms = maximum_sensitivity(row, np.asarray([[1.0, 0.1, 0.01]]),
                                 frequency_count=64)

        self.assertEqual(ms.shape, (1,))
        self.assertTrue(np.isfinite(ms[0]))
        self.assertGreater(ms[0], 0.0)

    def test_knn_preserves_sign_and_returns_exact_neighbour_label(self):
        objects = _objects()
        gains = np.column_stack((np.sign(objects["K"]) * (1.0 + np.arange(20)),
                                 np.sign(objects["K"]) * 0.2,
                                 np.sign(objects["K"]) * 0.03))
        query = {name: values[[0, 5, 15]].copy()
                 for name, values in objects.items()}
        predicted = knn_predict(objects, gains, query, k=1)

        np.testing.assert_allclose(predicted, gains[[0, 5, 15]], rtol=1e-8)
        self.assertEqual(np.sign(predicted[2, 0]), -1.0)


if __name__ == "__main__":
    unittest.main()