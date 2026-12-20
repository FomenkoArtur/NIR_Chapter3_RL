import unittest

import numpy as np

from ideal_v2.run_part4b import (
    _StackedRegulator,
    _cluster_matrix,
    _cluster_median_ratio,
    _estimate_to_object,
    _fit_nls_with_covariance,
    _p3_requirement,
    _physical_groups,
    _project_query_to_train,
    _select_pi_candidate,
    _simulate_zoh_window,
    _teacher_tables,
    _threshold_token,
)
from ideal_v2.evalkit import ControllerContext, PIDRegulator


class Part4bTests(unittest.TestCase):
    @staticmethod
    def _sign_objects():
        return {
            "kind": np.asarray(["sign"] * 6),
            "K": np.asarray([1.0, 1.0, 1.0, -1.0, -1.0, -1.0]),
            "T": np.full(6, 2.0),
            "omega_n": np.full(6, np.nan),
            "zeta": np.full(6, np.nan),
            "delay": np.full(6, 20, dtype=np.int64),
        }

    def test_sign_repeats_are_bootstrapped_as_two_physical_clusters(self):
        objects = self._sign_objects()

        groups = _physical_groups(objects)
        clustered = _cluster_matrix(np.arange(6.0), objects)

        self.assertEqual(len(groups), 2)
        np.testing.assert_allclose(clustered[:, 0], [1.0, 4.0])

    def test_p2_ratio_subset_uses_global_cluster_indices(self):
        objects = self._sign_objects()

        ratio = _cluster_median_ratio(
            np.full(6, 2.0), np.ones(6), np.ones(6, dtype=bool), objects,
            seed=123, rows=np.asarray([0, 1, 2]))

        self.assertEqual(ratio["n_common_stabilized"], 3)
        self.assertEqual(ratio["estimate"], 2.0)

    def test_p3_required_oscillatory_rate_uses_family_weights(self):
        required = _p3_requirement(0.99, 0.98, 0.90)

        self.assertAlmostEqual(required, 0.77)
        self.assertGreater(_p3_requirement(0.5, 0.5, 0.95), 1.0)

    def test_estimated_theta_is_converted_to_delay_ticks_for_knn(self):
        source = {
            "kind": np.asarray(["oscillatory"]),
            "K": np.ones(1), "T": np.full(1, np.nan),
            "omega_n": np.full(1, 2.0), "zeta": np.full(1, 0.1),
            "delay": np.asarray([5]),
        }
        estimates = np.asarray([[1.0, np.nan, 2.2, 0.12, 0.10]])

        query = _estimate_to_object(source, estimates)

        self.assertAlmostEqual(query["delay"][0], 5.0)
        self.assertAlmostEqual(query["omega_n"][0], 2.2)

    def test_invalid_cnn_physical_parameters_are_projected_to_train_support(self):
        train = {
            "kind": np.asarray(["oscillatory", "oscillatory"]),
            "K": np.ones(2), "T": np.full(2, np.nan),
            "omega_n": np.asarray([0.5, 8.0]),
            "zeta": np.asarray([0.05, 0.20]),
            "delay": np.asarray([5, 5]),
        }
        query = {
            "kind": np.asarray(["oscillatory"]), "K": np.asarray([3.0]),
            "T": np.full(1, np.nan), "omega_n": np.asarray([20.0]),
            "zeta": np.asarray([-0.1]), "delay": np.asarray([100.0]),
        }

        projected, counts = _project_query_to_train(train, query)

        np.testing.assert_allclose(projected["omega_n"], [8.0])
        np.testing.assert_allclose(projected["zeta"], [0.05])
        np.testing.assert_allclose(projected["delay"], [5.0])
        self.assertEqual(counts["oscillatory"]["zeta"], 1)
        self.assertTrue(np.all(np.isfinite(np.log(projected["zeta"]))))

    def test_nls_returns_finite_covariance_for_synthetic_unstable_plant(self):
        dt = 0.02
        delay_ticks = 3
        command = np.zeros(300)
        command[:6] = 0.08
        true_values = np.asarray([np.log(1.3), np.log(2.4), delay_ticks], dtype=float)
        measured_y = _simulate_zoh_window(
            "unstable", true_values, 1.0, command, np.zeros(1))
        cnn_start = np.zeros(9)
        cnn_start[3] = 1.0
        cnn_start[4] = true_values[0]
        cnn_start[5] = true_values[1]
        cnn_start[8] = delay_ticks * dt

        fitted = _fit_nls_with_covariance("unstable", command, measured_y, cnn_start)

        self.assertTrue(fitted["success"])
        self.assertAlmostEqual(fitted["parameters"]["K"], 1.3, places=3)
        self.assertAlmostEqual(fitted["parameters"]["T"], 2.4, places=3)
        self.assertIn("theta", fitted["standard_errors"])
        self.assertTrue(np.isfinite(fitted["jacobian_condition"]))

    def test_pi_selection_uses_stabilization_then_iae_then_smallest_gains(self):
        candidates = [
            {"Kp": 0.1, "Ki": 0.05, "minimum_stabilization": 0.9,
             "mean_stable_iae": 3.0},
            {"Kp": 0.0, "Ki": 0.01, "minimum_stabilization": 0.9,
             "mean_stable_iae": 2.0},
            {"Kp": 0.02, "Ki": 0.01, "minimum_stabilization": 0.9,
             "mean_stable_iae": 2.0},
        ]

        selected = _select_pi_candidate(candidates)

        self.assertEqual(selected["Kp"], 0.0)
        self.assertEqual(selected["Ki"], 0.01)

    def test_infinite_threshold_has_stable_cache_name(self):
        self.assertEqual(_threshold_token(float("inf")), "inf")
        self.assertEqual(_threshold_token(0.2), "0p20")

    def test_stacked_regulator_routes_local_batches_to_each_controller(self):
        context = ControllerContext(
            kind="unstable", indices=np.arange(4),
            objects={"K": np.ones(4)},
            y_history=np.zeros((4, 3000)), u_history=np.zeros((4, 3000)),
            previous_error=np.zeros(4), derivative=np.zeros(4),
            activation_tick=300, initial_plant_state=np.zeros((4, 1)),
            initial_delay_state=np.zeros((4, 1)))
        first = PIDRegulator(np.tile([2.0, 0.5, 0.0], (2, 1)))
        second = PIDRegulator(np.tile([3.0, 0.0, 0.0], (2, 1)))
        stacked = _StackedRegulator([first, second], block_size=2)

        stacked.reset(context)
        command = stacked.step(np.zeros(4), 1.0, 300)

        np.testing.assert_allclose(command, [2.01, 2.01, 3.0, 3.0])

    def test_part4a_tables_cover_all_teachers_and_mark_measured_p3_cells(self):
        tables = _teacher_tables()

        self.assertEqual(len(tables["candidates"]), 4)
        self.assertEqual(len(tables["p1_rows"]), 32)
        self.assertEqual(len(tables["p2_rows"]), 72)
        self.assertTrue(any(row["threshold"] is None for row in tables["p3_rows"]))
        self.assertTrue(any(row["threshold"] is not None for row in tables["p3_rows"]))


if __name__ == "__main__":
    unittest.main()