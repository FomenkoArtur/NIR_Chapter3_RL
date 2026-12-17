import unittest

import numpy as np

from ideal_v2.run_part3c import (
    _interpolated_sigma_limit,
    _most_sensitive_parameter,
    _perturb_estimate,
)


def _objects(kind="unstable"):
    if kind == "oscillatory":
        return {
            "kind": np.asarray([kind] * 4),
            "K": np.ones(4),
            "T": np.full(4, np.nan),
            "omega_n": np.full(4, 2.0),
            "zeta": np.full(4, 0.1),
            "delay": np.full(4, 5, dtype=np.int64),
        }
    return {
        "kind": np.asarray([kind] * 4),
        "K": np.asarray([1.0, -1.0, 1.0, -1.0]),
        "T": np.full(4, 2.0),
        "omega_n": np.full(4, np.nan),
        "zeta": np.full(4, np.nan),
        "delay": np.full(4, 20, dtype=np.int64),
    }


class Part3cTests(unittest.TestCase):
    def test_sigma_limit_interpolates_first_downward_crossing(self):
        sigmas = np.asarray([0.02, 0.05, 0.1, 0.2])
        value, censoring = _interpolated_sigma_limit(
            sigmas, np.asarray([1.0, 0.9, 0.8, 0.5]), 0.85)

        self.assertAlmostEqual(value, 0.075)
        self.assertEqual(censoring, "crossing")

    def test_sigma_limit_marks_censored_edges(self):
        sigmas = np.asarray([0.02, 0.05, 0.1, 0.2])

        left, left_censor = _interpolated_sigma_limit(
            sigmas, np.asarray([0.9, 0.8, 0.7, 0.6]), 0.95)
        right, right_censor = _interpolated_sigma_limit(
            sigmas, np.asarray([1.0, 1.0, 0.99, 0.98]), 0.95)

        self.assertEqual(left, 0.02)
        self.assertEqual(left_censor, "below_tested_range")
        self.assertEqual(right, 0.2)
        self.assertEqual(right_censor, "above_tested_range")

    def test_sensitivity_summary_reports_censored_ties(self):
        candidates = {
            "K": {"estimate": 0.02, "censoring": "below_tested_range",
                  "ci95": [0.02, 0.02]},
            "omega_n": {"estimate": 0.02, "censoring": "below_tested_range",
                        "ci95": [0.02, 0.02]},
            "zeta": {"estimate": 0.10, "censoring": "crossing",
                     "ci95": [0.08, 0.12]},
        }

        label, censoring, ci = _most_sensitive_parameter(candidates)

        self.assertEqual(label, "K, omega_n")
        self.assertEqual(censoring, "below_tested_range")
        self.assertEqual(ci, [0.02, 0.02])

    def test_parameter_perturbation_is_seeded_and_does_not_mutate_source(self):
        source = _objects()
        first = _perturb_estimate(source, "all", 0.1, seed=91)
        second = _perturb_estimate(source, "all", 0.1, seed=91)

        np.testing.assert_array_equal(first["K"], second["K"])
        np.testing.assert_array_equal(first["T"], second["T"])
        np.testing.assert_array_equal(first["delay"], second["delay"])
        np.testing.assert_array_equal(source["K"], [1.0, -1.0, 1.0, -1.0])
        self.assertTrue(np.all(first["K"] * source["K"] > 0.0))

    def test_parameter_error_sweep_uses_common_random_numbers(self):
        source = _objects()
        low = _perturb_estimate(source, "all", 0.02, seed=91)
        high = _perturb_estimate(source, "all", 0.10, seed=91)

        np.testing.assert_allclose(
            np.log(np.abs(low["K"] / source["K"])) / 0.02,
            np.log(np.abs(high["K"] / source["K"])) / 0.10)

    def test_theta_error_is_an_integer_tick_delay(self):
        estimate = _perturb_estimate(_objects(), "theta", 0.2, seed=17)

        self.assertTrue(np.issubdtype(estimate["delay"].dtype, np.integer))
        self.assertTrue(np.all(estimate["delay"] >= 0))

    def test_oscillatory_joint_error_preserves_unused_parameters(self):
        source = _objects("oscillatory")
        estimate = _perturb_estimate(source, "all", 0.1, seed=22)

        np.testing.assert_array_equal(estimate["T"], source["T"])
        self.assertTrue(np.isfinite(estimate["omega_n"]).all())
        self.assertTrue(np.isfinite(estimate["zeta"]).all())


if __name__ == "__main__":
    unittest.main()