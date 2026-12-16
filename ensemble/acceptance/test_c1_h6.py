import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import c1_h6_protocol as H6


def test_h6_seed_blocks_are_disjoint_and_holdouts_stay_sealed():
    assert H6.validate_seed_blocks()
    assert H6.RUN_SEEDS == (182_000_000, 182_000_003)
    assert H6.DAGGER_UPDATE_SEEDS == (182_000_001, 182_000_002, 182_000_003)
    assert H6.BC_DEMO_SEEDS == (181_000_000, 181_000_159)
    assert H6.DAGGER_ROLLOUT_SEEDS == (181_001_000, 181_001_479)
    assert H6.EVALUATION_SEEDS == (181_002_000, 181_002_159)
    assert H6.BOOTSTRAP_SEEDS == (183_000_000, 183_009_999)
    assert H6.EVALUATION_SEEDS[1] < H6.BOOTSTRAP_SEEDS[0]
    assert H6.SEED_BLOCKS["c1_validation_profiles_sealed"] == [153_000_000, 153_000_099]
    assert H6.SEED_BLOCKS["c1_independent_test_profiles_sealed"] == [154_000_000, 154_000_299]


def test_h6_noise_matrices_are_reproducible_and_disjoint():
    bc = H6.family_bc_noise()
    dagger = [H6.dagger_noise(index) for index in range(H6.DAGGER_ROUNDS)]
    evaluation = H6.evaluation_noise()
    assert bc.shape == evaluation.shape == (8, 5, 4)
    assert all(value.shape == (8, 5, 4) for value in dagger)
    flat = [set(bc.reshape(-1)), *(set(value.reshape(-1)) for value in dagger),
            set(evaluation.reshape(-1))]
    for left_index, left in enumerate(flat):
        for right in flat[left_index + 1:]:
            assert not left & right
    np.testing.assert_array_equal(evaluation, H6.evaluation_noise())


def test_h6_profile_cluster_bootstrap_and_fail_closed_gates():
    run2 = [{"primary_iae": 12.0 + index} for index in range(8)]
    candidate = [{"primary_iae": 10.0 + index} for index in range(8)]
    improvement = H6.paired_iae_improvement(run2, candidate)
    assert improvement["status"] == "DEFINED"
    assert improvement["mean_improvement"] == pytest.approx(2.0)
    overfit = {"status": "DEFINED", "closure_ratio_of_means": 0.95}
    family = {"status": "DEFINED", "closure_ratio_of_means": 0.75}
    assert H6.h6_gate_status(overfit, family, False, 0.01, improvement) == "PASS"
    assert H6.h6_gate_status(overfit, family, True, 0.01, improvement) == "FAIL"
    assert H6.h6_gate_status(overfit, family, False, 0.03, improvement) == "FAIL"
    assert H6.h6_gate_status({"status": "UNDEFINED"}, family, False, 0.01,
                             {"status": "UNDEFINED"}) == "UNDEFINED"


def test_h6_freeze_and_runner_cli_import_without_training():
    root = Path(__file__).resolve().parents[2]
    for relative in ("tools/freeze_c1_h6.py", "tools/freeze_c1_h6_resume.py",
                     "tools/run_c1_h6.py"):
        result = subprocess.run([sys.executable, str(root / relative), "--help"],
                                cwd=root, capture_output=True, text=True, check=True)
        assert "usage:" in result.stdout.lower()