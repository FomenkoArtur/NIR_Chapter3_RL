"""Synthetic regression test for the Part 7b report adapter."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np

from ideal_v2 import run_final_eval2
from tools_post.resume_final2 import (
    _render_payload_with_lock, adapt_report_payload,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _synthetic_inputs():
    rng = np.random.default_rng(7_020_005)
    config = json.loads(run_final_eval2.CONFIG_PATH.read_text(encoding="utf-8"))
    kinds = np.asarray([
        "unstable", "unstable", "oscillatory", "oscillatory", "sign", "sign",
    ])
    count = len(kinds)
    objects = {
        "kind": kinds,
        "K": np.asarray([0.8, 1.4, 1.0, 1.0, -1.0, 1.0]),
        "T": np.asarray([1.0, 2.0, 2.0, 2.0, 2.0, 2.0]),
        "omega_n": np.asarray([1.0, 1.0, 1.2, 3.0, 1.0, 1.0]),
        "zeta": np.asarray([0.1, 0.1, 0.1, 0.2, 0.1, 0.1]),
        "delay": np.asarray([0.1, 0.3, 0.1, 0.1, 0.4, 0.4]),
    }
    evaluated_systems = tuple(run_final_eval2.SYSTEMS) + (
        "individual_pid_reference_current_probe",
        "individual_pid_reference_stairs_a1_l20",
    )
    outcomes = {}
    diagnostics = {}

    def make_outcome():
        return {
            "settled": rng.integers(0, 2, size=count).astype(bool),
            "iae": rng.uniform(0.1, 20.0, size=count),
            "peak_y": rng.uniform(0.1, 5.0, size=count),
            "cold_peak": rng.uniform(0.1, 3.0, size=count),
            "max_abs_u": rng.uniform(0.1, 4.0, size=count),
            "max_delta_u": rng.uniform(0.0, 1.0, size=count),
            "saturated_ticks": rng.integers(0, 100, size=count),
            "rate_limited_ticks": rng.integers(0, 100, size=count),
        }

    def add_condition(category, noise_index, profile, systems):
        for system in systems:
            outcomes[(category, noise_index, profile, system)] = make_outcome()
            if system in run_final_eval2.SYSTEMS:
                diagnostics[(category, noise_index, profile, system)] = {
                    "reserve_activated": rng.integers(0, 2, size=count).astype(bool),
                    "robust_feasible": rng.integers(0, 2, size=count).astype(bool),
                }

    for noise_index in range(len(config["noise_std"])):
        for profile in config["profiles"]:
            add_condition("main", noise_index, profile, evaluated_systems)
    for limiter in config["supplementary_actuator_conditions"]:
        for profile in config["profiles"]:
            add_condition(limiter["name"], 0, profile, run_final_eval2.SYSTEMS)
    add_condition("plant_switch", 0, config["plant_switch"]["profile"],
                  run_final_eval2.SYSTEMS)

    switch_details = {"distinct_objects_by_kind": {
        kind: 2 for kind in ("unstable", "oscillatory", "sign")}}
    aggregate = run_final_eval2._aggregate(
        outcomes, diagnostics, objects, config, switch_details)
    identity = {
        "branch": "synthetic",
        "commit": "synthetic",
        "source_tree_sha256": "synthetic",
        "config_sha256": "synthetic",
        "artifacts": {
            name: {"sha256": "synthetic"} for name in (
                "v2_test2", "canonical_encoder", "canonical_policy",
                "student_current_probe", "student_stairs_a1_l20")
        },
    }
    result = {
        "identity": identity,
        "lock_state": "completed",
        "test_archive_load_count": 0,
        "physical_clusters_by_kind": switch_details["distinct_objects_by_kind"],
        "completed_conditions": 1,
        "total_conditions": 1,
        "elapsed_seconds": 0.0,
        "summaries": aggregate,
    }
    return result, config, switch_details


class ResumeFinal2AdapterTests(unittest.TestCase):
    def test_synthetic_aggregate_renders_after_adapter(self):
        result, config, switch_details = _synthetic_inputs()
        self.assertIn("p1_without_sign", result["summaries"])
        self.assertNotIn("p1_without_sign", result)
        with self.assertRaises(KeyError):
            run_final_eval2._render_report(result, config, switch_details)

        adapted = adapt_report_payload(result)
        self.assertIs(adapted["p1_without_sign"],
                      result["summaries"]["p1_without_sign"])
        report = _render_payload_with_lock(
            result, config, switch_details,
            {"state": "in_progress", "test_archive_load_count": 0})
        self.assertIn("P1 без `sign`", report)
        self.assertIn("Сбой отчёта и возобновление", report)
        self.assertIn("Точный teacher (oracle)", report)

    def test_hash_covered_source_matches_resume_lock(self):
        lock_path = PROJECT_ROOT / "ideal_v2" / "results" / "v2_test2.lock"
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        self.assertEqual(run_final_eval2._source_tree_sha256(),
                         lock["identity"]["source_tree_sha256"])
        self.assertEqual(run_final_eval2._sha256(run_final_eval2.CONFIG_PATH),
                         lock["identity"]["config_sha256"])


if __name__ == "__main__":
    unittest.main()