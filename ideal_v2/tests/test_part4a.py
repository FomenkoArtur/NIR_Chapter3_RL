import unittest

import numpy as np

from plants import PlantBatch

from ideal_v2.run_part4a import (
    _delayed_input,
    _prior_start,
    _select_candidate,
    _simulate_zoh_window,
    _unique_parameter_rows,
)


def _objects(kind, count):
    if kind == "oscillatory":
        return {
            "kind": np.asarray([kind] * count),
            "K": np.ones(count),
            "T": np.full(count, np.nan),
            "omega_n": np.full(count, 2.0),
            "zeta": np.full(count, 0.1),
            "delay": np.full(count, 5, dtype=np.int64),
        }
    return {
        "kind": np.asarray([kind] * count),
        "K": np.ones(count),
        "T": np.full(count, 2.0),
        "omega_n": np.full(count, np.nan),
        "zeta": np.full(count, np.nan),
        "delay": np.full(count, 20, dtype=np.int64),
    }


class Part4aTests(unittest.TestCase):
    def test_integer_delay_input_matches_plant_batch(self):
        command = np.zeros(80)
        command[2:10] = 0.08
        for kind in ("unstable", "oscillatory"):
            if kind == "unstable":
                values = np.asarray([np.log(1.3), np.log(2.4), 3.0])
                plant = PlantBatch(kind, K=1.3, dt=0.02, delay=3, T=2.4)
            else:
                values = np.asarray([0.0, np.log(2.0), np.log(0.1), 3.0])
                plant = PlantBatch(kind, K=1.0, dt=0.02, delay=3,
                                   omega_n=2.0, zeta=0.1)
            expected = np.empty(len(command))
            for tick, action in enumerate(command):
                expected[tick] = plant.output()[0]
                plant.step(action)
            actual = _simulate_zoh_window(
                kind, values, 1.0, command, np.zeros(1 if kind == "unstable" else 2))
            np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=1e-8)

    def test_fractional_delay_interpolates_neighboring_commands(self):
        command = np.asarray([1.0, 0.0, 0.0, 0.0])

        actual = _delayed_input(command, 1.5)
        no_delay = _delayed_input(command, 0.0)

        np.testing.assert_allclose(actual, [0.0, 0.5, 0.5, 0.0])
        np.testing.assert_allclose(no_delay, command)

    def test_unique_object_rows_remove_repeated_sign_family_parameters(self):
        objects = _objects("sign", 5)
        objects["K"] = np.asarray([1.0, -1.0, 1.0, -1.0, 1.0])

        rows = _unique_parameter_rows(objects, np.arange(5))

        self.assertEqual(len(rows), 2)
        self.assertEqual(set(np.sign(objects["K"][rows])), {-1.0, 1.0})

    def test_sign_fit_prior_does_not_encode_true_family_parameters(self):
        prior = _prior_start("sign")

        self.assertNotAlmostEqual(prior[1], np.log(2.0))
        self.assertNotEqual(prior[2], 20.0)

    def test_selector_prefers_passed_stabilization_candidate(self):
        def candidate(minimum_rate, ratio):
            return {
                split: {
                    "stabilization": [
                        {"kind": kind, "estimate": minimum_rate, "ci95": [0.0, 1.0]}
                        for kind in ("unstable", "oscillatory", "sign")
                    ],
                    "iae_ratio_cells": [
                        {"estimate": ratio, "ci95": [ratio - 0.1, ratio + 0.1]}
                        for _ in range(9)
                    ],
                }
                for split in ("v2_val", "v2_valb")
            }

        result = _select_candidate({
            "low_iae_but_fails": candidate(0.94, 0.8),
            "passes_stability": candidate(0.96, 1.2),
        })

        self.assertEqual(result["selected"], "passes_stability")
        self.assertTrue(result["scores"]["passes_stability"]["all_cells_stabilize_95"])


if __name__ == "__main__":
    unittest.main()