"""Проверки критериев, seed и одноразового замка тестовой оценки."""

from __future__ import annotations

import tempfile
from pathlib import Path
import unittest

import numpy as np

from step2_family import sample_family

from ideal_v2.baselines import (load_baseline_fit, load_report_selected_cnn,
                                load_step5c_selected_cnn, save_baseline_fit)
from ideal_v2.evalkit import (evaluate_profile, stabilization_mask,
                              summarize_outcomes)
from ideal_v2.final_eval import (acquire_final_test_lock,
                                mark_final_test_lock)


class ProtocolTests(unittest.TestCase):
    def test_stabilization_thresholds_are_strict(self):
        settled = stabilization_mask(
            np.asarray([0.049, 0.05, 0.049]),
            np.asarray([19.99, 19.0, 20.0]),
        )
        np.testing.assert_array_equal(settled, [True, False, False])

    def test_seed_reproduces_family(self):
        first = sample_family(np.random.default_rng(412002), 500)
        second = sample_family(np.random.default_rng(412002), 500)
        for key in first:
            np.testing.assert_array_equal(first[key], second[key])
        self.assertEqual(int(np.sum(first["kind"] == "unstable")), 200)
        self.assertEqual(int(np.sum(first["kind"] == "oscillatory")), 200)
        self.assertEqual(int(np.sum(first["kind"] == "sign")), 100)

    def test_final_lock_rejects_second_run(self):
        tests_dir = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory(dir=tests_dir) as temporary_dir:
            lock_path = Path(temporary_dir) / "v2_test.lock"
            acquire_final_test_lock(lock_path)
            self.assertTrue(lock_path.exists())
            with self.assertRaises(RuntimeError):
                acquire_final_test_lock(lock_path)

    def test_final_lock_resume_requires_identical_hashes(self):
        tests_dir = Path(__file__).resolve().parent
        identity = {"code": "abc", "config": "def"}
        with tempfile.TemporaryDirectory(dir=tests_dir) as temporary_dir:
            lock_path = Path(temporary_dir) / "v2_test.lock"
            acquire_final_test_lock(lock_path, identity=identity)
            self.assertEqual(acquire_final_test_lock(
                lock_path, identity=identity, resume=True), "resumed")
            with self.assertRaises(RuntimeError):
                acquire_final_test_lock(
                    lock_path, identity={"code": "changed"}, resume=True)
            mark_final_test_lock(lock_path, identity, "completed")
            with self.assertRaises(RuntimeError):
                acquire_final_test_lock(lock_path, identity=identity, resume=True)

    def test_report_fallback_checkpoint_loads(self):
        data_dir = Path(__file__).resolve().parents[2] / "ideal" / "data"
        regulator, details = load_report_selected_cnn(data_dir)
        self.assertIsNotNone(regulator)
        self.assertEqual(details["selected_architecture"], "baseline_fallback")
        self.assertEqual(details["gain_scale"], 1.0)

    def test_saved_step5c_selection_checkpoint_loads(self):
        data_dir = Path(__file__).resolve().parents[2] / "ideal" / "data"
        regulator, details = load_step5c_selected_cnn(data_dir)
        self.assertIsNotNone(regulator)
        self.assertEqual(Path(details["checkpoint"]).name, "adapt_encoder.npz")

    def test_summary_has_cluster_intervals_for_iae_and_actuator(self):
        objects = {
            "kind": np.asarray(["unstable", "oscillatory", "sign"]),
            "K": np.asarray([1.0, 1.0, -1.0]),
        }
        outcomes = {}
        for profile in ("setpoint_step", "input_disturbance", "linear_trend"):
            outcomes[profile] = {
                "settled": np.asarray([True, False, True]),
                "iae": np.asarray([1.0, 2.0, 3.0]),
                "cold_peak": np.asarray([0.1, 0.2, 0.3]),
                "max_abs_u": np.asarray([0.4, 0.5, 0.6]),
                "max_delta_u": np.asarray([0.01, 0.02, 0.03]),
                "saturated_ticks": np.zeros(3, dtype=np.int32),
                "rate_limited_ticks": np.zeros(3, dtype=np.int32),
            }
        summary = summarize_outcomes(objects, outcomes)
        row = summary["stabilization"]["by_profile"]["setpoint_step"]
        self.assertIsNotNone(row["median_iae_stabilized"]["ci95"])
        self.assertIsNotNone(summary["additional"]["saturated_tick_fraction_ci95"])

    def test_baseline_checkpoint_round_trip(self):
        fitted = {
            "fixed_pid": np.asarray([1.0, 0.1, 0.01]),
            "pid_a": np.ones((2, 3)),
            "pid_b": np.ones((2, 3)) * 2,
            "pid_a_by_kind": {
                "unstable": np.asarray([1.0, 0.1, 0.01]),
                "oscillatory": np.asarray([2.0, 0.2, 0.02]),
                "sign": np.asarray([3.0, 0.3, 0.03]),
            },
            "pid_b_by_kind": {
                "unstable": np.asarray([1.1, 0.1, 0.01]),
                "oscillatory": np.asarray([2.1, 0.2, 0.02]),
                "sign_positive": np.asarray([3.1, 0.3, 0.03]),
                "sign_negative": np.asarray([-3.1, -0.3, -0.03]),
            },
        }
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as temporary_dir:
            path = Path(temporary_dir) / "fit.npz"
            save_baseline_fit(path, fitted, {"seed": 269614})
            loaded, details = load_baseline_fit(path)
        np.testing.assert_array_equal(loaded["pid_b_by_kind"]["sign_negative"],
                                      fitted["pid_b_by_kind"]["sign_negative"])
        self.assertEqual(details, {"seed": 269614})

    def test_slew_limit_reports_applied_delta(self):
        class ConstantRegulator:
            def reset(self, context):
                pass

            def step(self, measurement, reference, tick):
                return 1.0

        objects = sample_family(np.random.default_rng(412020), 1)
        outcome = evaluate_profile(
            ConstantRegulator(), objects, "setpoint_step", slew_limit=0.1)
        self.assertLessEqual(float(outcome["max_delta_u"].max()), 0.1 + 1e-12)
        self.assertGreater(int(outcome["rate_limited_ticks"].sum()), 0)

    def test_object_switch_preserves_state_and_expands_delay_history(self):
        class ConstantRegulator:
            def reset(self, context):
                pass

            def step(self, measurement, reference, tick):
                return 0.5

        objects = {
            "kind": np.asarray(["unstable"]),
            "K": np.asarray([1.0]),
            "T": np.asarray([2.0]),
            "omega_n": np.asarray([np.nan]),
            "zeta": np.asarray([np.nan]),
            "delay": np.asarray([0]),
        }
        switched = {name: values.copy() for name, values in objects.items()}
        switched["K"][:] = 0.5
        switched["delay"][:] = 4
        regular = evaluate_profile(
            ConstantRegulator(), objects, "setpoint_step", record_indices=(0,))
        changed = evaluate_profile(
            ConstantRegulator(), objects, "setpoint_step", record_indices=(0,),
            switch_objects=switched, switch_tick=1500)
        np.testing.assert_array_equal(regular["traces"][0]["y"][:1501],
                                      changed["traces"][0]["y"][:1501])
        self.assertGreater(
            float(np.max(np.abs(regular["traces"][0]["y"][1502:]
                                - changed["traces"][0]["y"][1502:]))),
            1.0e-6)


if __name__ == "__main__":
    unittest.main()