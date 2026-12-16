import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import step9_baselines_ci as report


class ValidationFallbackTests(unittest.TestCase):
    def test_all_zero_validation_restores_v1_sign_negative(self):
        objects = {
            "kind": np.asarray(["unstable", "oscillatory", "sign", "sign"]),
            "K": np.asarray([1.0, 1.0, 1.0, -1.0]),
        }
        controller_names = (
            "fixed_pid", "pid_a_all_train", "pid_a_n200",
            "pid_b_all_train", "pid_b_n200", "pid_b_v1_sign_negative")
        outcomes = {
            name: {
                scenario: {"settled": np.zeros(4, dtype=bool)}
                for scenario in report.SCENARIOS
            }
            for name in controller_names
        }

        choices, diagnostics = report._select_validation_components(
            objects, outcomes)

        self.assertEqual(
            choices["pid_b"]["sign_negative"], "version1_reference")
        self.assertEqual(len(diagnostics["rollback_events"]), 1)
        self.assertEqual(
            diagnostics["rollback_events"][0]["restored_candidate"],
            "version1_reference")
        with self.assertRaises(RuntimeError):
            report._enforce_negative_sign_criterion(
                objects, outcomes, objects, outcomes, choices, diagnostics)
        self.assertFalse(diagnostics["negative_sign_criterion"]["passed"])


if __name__ == "__main__":
    unittest.main()