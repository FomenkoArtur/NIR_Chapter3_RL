import json
import unittest
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from ideal_v2.run_part3_pretest import (
    DERIVATIVE_ALPHA,
    DT,
    FREQUENCY_GRID,
    _maximum_sensitivity,
)
from plants import PlantBatch
from step5_adapt import _kwargs_for_kind


class MaximumSensitivityTests(unittest.TestCase):
    def _check_against_direct_response(self, objects, gains):
        measured = _maximum_sensitivity(objects, gains)[0]
        kind = str(objects["kind"][0])
        values = {key: value for key, value in objects.items() if key != "kind"}
        plant = PlantBatch(**_kwargs_for_kind(kind, values))
        z = np.exp(1j * FREQUENCY_GRID)
        if plant.order == 1:
            state = (plant._Bd[0, 0] / (z - plant._Ad[0, 0, 0]))
        else:
            identity = np.eye(2, dtype=complex)
            state = np.linalg.solve(
                z[:, None, None] * identity - plant._Ad[0],
                np.broadcast_to(plant._Bd[0], (len(z), 2))[:, :, None],
            )[:, :, 0]
            state = state[:, 0]
        state *= np.exp(-1j * FREQUENCY_GRID * objects["delay"][0])
        z_inv = 1.0 / z
        controller = (
            gains[0, 0]
            + gains[0, 1] * DT / (1.0 - z_inv)
            + gains[0, 2] * ((1.0 - DERIVATIVE_ALPHA) / DT)
            * (1.0 - z_inv) / (1.0 - DERIVATIVE_ALPHA * z_inv)
        )
        expected = np.max(np.abs(1.0 / (1.0 + state * controller)))
        self.assertAlmostEqual(measured, expected, places=10)

    def test_first_order_zoh_and_integer_delay(self):
        objects = {
            "kind": np.asarray(["unstable"]),
            "K": np.asarray([0.8]),
            "T": np.asarray([1.7]),
            "delay": np.asarray([7]),
        }
        gains = np.asarray([[1.1, 0.08, 0.03]])
        self._check_against_direct_response(objects, gains)

    def test_second_order_zoh_and_integer_delay(self):
        objects = {
            "kind": np.asarray(["oscillatory"]),
            "K": np.asarray([1.0]),
            "omega_n": np.asarray([2.4]),
            "zeta": np.asarray([0.12]),
            "delay": np.asarray([5]),
        }
        gains = np.asarray([[0.7, 0.05, 0.02]])
        self._check_against_direct_response(objects, gains)


class Part3PretestArtifactTests(unittest.TestCase):
    def test_validation_artifacts_capture_stop_gate_without_opening_test(self):
        root = Path(__file__).resolve().parents[1]
        result = json.loads(
            (root / "results" / "part_3_pretest.json").read_text(encoding="utf-8"))
        report = (root / "reports" / "part_3_pretest.md").read_text(encoding="utf-8")

        self.assertFalse(result["v2_test_opened"])
        self.assertTrue(result["stop_gate"]["stop_and_request_human_decision"])
        self.assertEqual(
            result["stop_gate"]["noticeable_over_threshold_cells_by_split"],
            {"v2_val": 9, "v2_valb": 9},
        )
        self.assertIn("Стабилизация [95% ДИ]", report)
        self.assertIn("1.843 [1.543; 2.282]", report)
        ET.parse(root / "reports" / "part_3_ms_iae_tradeoff.svg")

if __name__ == "__main__":
    unittest.main()