import numpy as np
import pytest
import subprocess
import sys
from pathlib import Path

import c1_h6_eval_protocol as Eval


def test_h6_recovery_evaluation_blocks_are_fresh_and_disjoint():
    Eval.validate_seed_blocks()
    assert Eval.EVALUATION_SEEDS == (184_000_000, 184_000_159)
    assert Eval.BOOTSTRAP_SEEDS == (184_001_000, 184_010_999)
    assert Eval.evaluation_noise().shape == (8, 5, 4)
    assert np.unique(Eval.evaluation_noise()).size == 160


def test_h6_profile_cluster_bootstrap_is_reproducible():
    reference = [{"primary_iae": 30.0 + index} for index in range(8)]
    candidate = [{"primary_iae": 27.0 + index} for index in range(8)]
    first = Eval.paired_iae_improvement(reference, candidate)
    second = Eval.paired_iae_improvement(reference, candidate)
    assert first == second
    assert first["status"] == "DEFINED"
    assert first["mean_improvement"] == pytest.approx(3.0)
    assert first["lcb95"] == pytest.approx(3.0)


def test_h6_evaluation_freeze_and_runner_cli_import_without_running_metrics():
    root = Path(__file__).resolve().parents[2]
    for relative in ("tools/freeze_c1_h6_eval.py", "tools/evaluate_c1_h6_candidate.py",
                     "tools/summarize_c1_h6_eval.py"):
        result = subprocess.run([sys.executable, str(root / relative), "--help"],
                                cwd=root, capture_output=True, text=True, check=True)
        assert "usage:" in result.stdout.lower()