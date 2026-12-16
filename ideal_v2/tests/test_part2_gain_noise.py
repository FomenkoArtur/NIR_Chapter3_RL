import unittest

import numpy as np

from ideal_v2.run_part2_gain_noise import (_gain_margin_for_loop,
                                           frequency_margins)


class GainMarginTests(unittest.TestCase):
    def test_gain_margin_interpolates_odd_pi_phase_crossing(self):
        phase = np.asarray([-0.5, -0.75, -1.0, -1.25, -1.5]) * np.pi
        magnitude = np.asarray([1.0, 1.5, 2.0, 2.5, 3.0])
        loop = (magnitude * np.exp(1j * phase))[None, :]

        margin = _gain_margin_for_loop(loop, np.arange(loop.shape[1]))

        self.assertAlmostEqual(margin[0], 0.5, places=12)

    def test_zero_loop_has_unit_sensitivity_and_no_phase_crossover(self):
        objects = {
            "kind": np.asarray(["unstable"]),
            "K": np.asarray([1.0]),
            "T": np.asarray([1.0]),
            "delay": np.asarray([0]),
            "omega_n": np.asarray([np.nan]),
            "zeta": np.asarray([np.nan]),
        }

        result = frequency_margins(objects, np.zeros((1, 3)), points=33)

        self.assertEqual(result["ms"][0], 1.0)
        self.assertTrue(np.isinf(result["gain_margin_factor"][0]))


if __name__ == "__main__":
    unittest.main()