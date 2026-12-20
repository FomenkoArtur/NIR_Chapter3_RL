import unittest

import numpy as np

from ideal_v2.part4c_core import (
    bootstrap_summary,
    fisher_crlb,
    probe_candidates,
    relative_parameter_error,
)
from ideal_v2.run_part4c import _existing_rates, _noise_crossings
from ideal_v2.run_part4c import _select_probe_top3


class Part4cCoreTests(unittest.TestCase):
    @staticmethod
    def _objects():
        return {
            "kind": np.asarray(["sign", "sign", "sign", "sign"]),
            "K": np.asarray([1.0, 1.0, -1.0, -1.0]),
            "T": np.full(4, 2.0),
            "omega_n": np.full(4, np.nan),
            "zeta": np.full(4, np.nan),
            "delay": np.full(4, 20, dtype=np.int64),
        }

    def test_candidate_set_is_fixed_and_respects_amplitude_horizon(self):
        candidates = probe_candidates()

        self.assertEqual(len(candidates), 30)
        self.assertEqual(sum(row["family"] == "pulse" for row in candidates), 12)
        self.assertEqual(sum(row["family"] == "prbs" for row in candidates), 9)
        self.assertEqual(sum(row["family"] == "stairs" for row in candidates), 9)
        self.assertTrue(all(row["signal"].shape == (300,) for row in candidates))
        self.assertLessEqual(max(np.max(np.abs(row["signal"])) for row in candidates), 0.4)

    def test_bootstrap_groups_duplicate_sign_objects(self):
        objects = self._objects()
        result = bootstrap_summary(
            np.asarray([1.0, 1.0, 0.0, 0.0]), objects,
            statistic="fraction", seed=11, repeats=200)

        self.assertEqual(result["n_clusters"], 2)
        self.assertAlmostEqual(result["estimate"], 0.5)

    def test_signed_gain_error_does_not_hide_wrong_sign(self):
        self.assertEqual(relative_parameter_error("sign", "K", 1.0, -1.0), 2.0)

    def test_existing_part4b_rates_are_normalized_and_crossing_interpolates(self):
        source = {"summaries": {"aggregates": [
            {"split": "v2_val", "noise_std": 0.0,
             "strategy": "canonical_cnn", "kind": "overall",
             "stabilized_fraction": 1.0, "ci95": [0.9, 1.0]},
            {"split": "v2_val", "noise_std": 0.01,
             "strategy": "canonical_cnn", "kind": "overall",
             "stabilized_fraction": 0.8, "ci95": [0.7, 0.9]},
        ]}}

        rates = _existing_rates(source)
        crossings = _noise_crossings(rates)

        self.assertEqual(rates[0]["estimate"], 1.0)
        self.assertAlmostEqual(crossings[0]["noise_std"], 0.005)

    def test_part3c_tolerances_are_available_without_validation_refit(self):
        from ideal_v2.run_part4c import _load_sigma_star

        tolerances = _load_sigma_star()

        self.assertIn(("v2_val", "unstable", "K"), tolerances)
        self.assertGreater(tolerances[("v2_val", "unstable", "K")]["estimate"], 0.0)

    def test_probe_ranking_uses_the_predeclared_worst_crlb_tie_breaker(self):
        candidate_results = {
            "0": {"by_split": {"v2_val": {
                "name": "a", "admissible": True, "signal_energy": 1.0,
                "primary_score": {
                    "unstable_K_theta_joint_min_fraction": 0.8,
                    "oscillatory_omega_min_fraction": 0.7,
                    "worst_primary_crlb_over_tolerance": 1.5,
                }}}},
            "1": {"by_split": {"v2_val": {
                "name": "b", "admissible": True, "signal_energy": 1.0,
                "primary_score": {
                    "unstable_K_theta_joint_min_fraction": 0.8,
                    "oscillatory_omega_min_fraction": 0.7,
                    "worst_primary_crlb_over_tolerance": 0.9,
                }}}},
        }

        selection = _select_probe_top3(candidate_results)

        self.assertEqual(selection["ranked_v2_val"][0]["index"], 1)

    def test_fisher_crlb_is_finite_for_identifiable_unstable_probe(self):
        objects = {
            "kind": np.asarray(["unstable"]),
            "K": np.asarray([1.3]), "T": np.asarray([2.4]),
            "omega_n": np.asarray([np.nan]), "zeta": np.asarray([np.nan]),
            "delay": np.asarray([3]),
        }
        command = np.zeros(300)
        command[:100] = 0.2

        result = fisher_crlb("unstable", objects, 0, command, 0.005)

        self.assertEqual(result["rank"], 3)
        self.assertTrue(np.all(np.isfinite(list(result["standard_error"].values()))))
        self.assertTrue(all(value >= 0.0 for value in result["standard_error"].values()))


if __name__ == "__main__":
    unittest.main()