import json
import unittest
from pathlib import Path

import numpy as np

from ideal_v2.run_part3_parameter_error import (
    _amendment_draft,
    _best_p2_cells,
    _clustered_variant_summary,
)


class ParameterErrorSummaryTests(unittest.TestCase):
    def test_cluster_summary_keeps_variants_inside_object(self):
        values = np.asarray([[1, 0], [1, 1], [0, 0]], dtype=float)
        summary = _clustered_variant_summary(values, seed=123)

        self.assertAlmostEqual(summary["estimate"], 0.5)
        self.assertEqual(summary["objects"], 3)
        self.assertEqual(summary["parameter_variants"], 2)
        self.assertEqual(len(summary["ci95"]), 2)
        self.assertLessEqual(summary["ci95"][0], summary["estimate"])
        self.assertGreaterEqual(summary["ci95"][1], summary["estimate"])

    def test_best_candidate_table_covers_both_validation_splits(self):
        rows = _best_p2_cells()

        self.assertEqual(len(rows), 18)
        self.assertEqual(
            {split: sum(row["split"] == split for row in rows)
             for split in ("v2_val", "v2_valb")},
            {"v2_val": 9, "v2_valb": 9},
        )
        self.assertTrue(all(row["estimate"] > 1.30 for row in rows))
        self.assertTrue(all(row["ci95"] is not None for row in rows))

    def test_amendment_preserves_original_p2_and_requires_approval(self):
        draft = _amendment_draft()

        self.assertIn("**не изменяется**", draft)
        self.assertIn("P2′", draft)
        self.assertIn("не применён", draft)
        self.assertIn("до открытия `v2_test`", draft)

    def test_prereg_and_test_lock_are_not_modified_or_created(self):
        root = Path(__file__).resolve().parents[1]
        prereg = (root / "PREREG.md").read_text(encoding="utf-8")
        pretest = json.loads(
            (root / "results" / "part_3_pretest.json").read_text(encoding="utf-8"))

        self.assertIn("**P2:**", prereg)
        self.assertFalse(pretest["v2_test_opened"])
        self.assertFalse((root / "results" / "v2_test.lock").exists())


if __name__ == "__main__":
    unittest.main()