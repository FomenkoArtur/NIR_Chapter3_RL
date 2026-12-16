import json
import unittest
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from ideal_v2.run_part2_diagnostics import (
    _cluster_pooled_quantile_ci,
    _paired_iae_ratio,
    _perturb_parameter_estimate,
)
from ideal_v2.evalkit import PIDRegulator, evaluate_profile


class Part2DiagnosticTests(unittest.TestCase):
    def test_pooled_bootstrap_accepts_object_by_profile_values(self):
        values = np.asarray([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        eligible = np.asarray([[True, True], [True, False], [False, False]])

        interval = _cluster_pooled_quantile_ci(
            values, 0.5, seed=17, eligible=eligible)

        self.assertEqual(len(interval), 2)
        self.assertLessEqual(interval[0], interval[1])
        self.assertGreaterEqual(interval[0], 1.0)
        self.assertLessEqual(interval[1], 3.0)

    def test_parameter_error_changes_estimate_not_physical_object(self):
        objects = {
            "kind": np.asarray(["unstable", "unstable"]),
            "K": np.asarray([0.8, 1.4]),
            "T": np.asarray([1.2, 2.0]),
            "omega_n": np.asarray([np.nan, np.nan]),
            "zeta": np.asarray([np.nan, np.nan]),
            "delay": np.asarray([8, 16]),
        }
        before = {key: value.copy() for key, value in objects.items()}

        physical, estimate, factors = _perturb_parameter_estimate(
            objects, "K", "unstable", 0.2, seed=41)

        for key in objects:
            np.testing.assert_array_equal(objects[key], before[key])
            np.testing.assert_array_equal(physical[key], before[key])
        np.testing.assert_allclose(estimate["K"], before["K"] * factors)
        self.assertFalse(np.array_equal(estimate["K"], physical["K"]))

    def test_controller_estimate_can_differ_from_simulated_plant(self):
        physical = {
            "kind": np.asarray(["unstable"]),
            "K": np.asarray([0.8]),
            "T": np.asarray([1.2]),
            "delay": np.asarray([8]),
        }
        estimate = {key: value.copy() for key, value in physical.items()}
        estimate["K"] *= 2.0
        estimate["T"] *= 1.5

        direct = evaluate_profile(
            PIDRegulator(np.zeros((1, 3))), physical, "setpoint_step", seed=12)
        separated = evaluate_profile(
            PIDRegulator(np.zeros((1, 3))), estimate, "setpoint_step", seed=12,
            plant_objects=physical)

        self.assertEqual(direct["common_start_signature_by_kind"],
                         separated["common_start_signature_by_kind"])
        np.testing.assert_array_equal(direct["settled"], separated["settled"])
        np.testing.assert_allclose(direct["peak_y"], separated["peak_y"])

    def test_paired_iae_ratio_uses_only_common_stable_episodes(self):
        objects = {"kind": np.asarray(["unstable", "unstable"])}
        teacher = {
            "setpoint_step": {"settled": np.asarray([True, False]),
                              "iae": np.asarray([2.0, 3.0])},
            "input_disturbance": {"settled": np.asarray([True, True]),
                                  "iae": np.asarray([4.0, 5.0])},
            "linear_trend": {"settled": np.asarray([False, True]),
                             "iae": np.asarray([6.0, 7.0])},
        }
        individual = {
            "setpoint_step": {"settled": np.asarray([True, True]),
                              "iae": np.asarray([1.0, 2.0])},
            "input_disturbance": {"settled": np.asarray([True, False]),
                                  "iae": np.asarray([2.0, 3.0])},
            "linear_trend": {"settled": np.asarray([True, True]),
                             "iae": np.asarray([3.0, 4.0])},
        }

        ratio = _paired_iae_ratio(objects, teacher, individual, seed=29)

        self.assertEqual(ratio["overall"]["common_stabilized_episodes"], 3)
        self.assertEqual(ratio["overall"]["median_iae_ratio"], 2.0)
        self.assertEqual(len(ratio["overall"]["ci95"]), 2)
        self.assertEqual(ratio["by_kind"]["unstable"]["common_stabilized_episodes"], 3)


class Part2DiagnosticArtifactTests(unittest.TestCase):
    def test_completed_validation_artifacts_are_consistent(self):
        root = Path(__file__).resolve().parents[1]
        result = json.loads(
            (root / "results" / "part_2_diagnostics.json").read_text(
                encoding="utf-8"))

        self.assertFalse(result["v2_test_opened"])
        self.assertEqual(set(result["validation_splits_only"]),
                         {"v2_val", "v2_valb"})
        for split in ("v2_val", "v2_valb"):
            self.assertIn("iae_ratio_vs_individual",
                          result["teacher_ceiling"][split])
        ET.parse(root / "reports" / "part_2_pid_cnn_gain_scale.svg")
        self.assertFalse((root / "results" / "v2_test.lock").exists())


if __name__ == "__main__":
    unittest.main()