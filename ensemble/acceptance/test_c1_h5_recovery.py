import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import c1_h5_protocol as H5


def test_h5_recovery_seed_is_unique_and_holdout_blocks_stay_sealed():
    H5.validate_seed_blocks()
    assert H5.DAGGER_RECOVERY_SEED == 178_000_004
    assert H5.SEED_BLOCKS["h5_paired_evaluation_noise"] == [176_000_000, 176_000_159]
    assert H5.SEED_BLOCKS["g1_validation_profiles_sealed"] == [153_000_000, 153_000_099]
    assert H5.SEED_BLOCKS["g1_independent_test_profiles_sealed"] == [154_000_000, 154_000_299]
    assert H5.SEED_BLOCKS["h5_paired_evaluation_noise"][1] < H5.SEED_BLOCKS["h5_bootstrap"][0]


def test_h5_cluster_bootstrap_reports_paired_mean_improvement():
    run2 = [{"primary_iae": float(50 + index)} for index in range(H5.PROFILE_COUNT)]
    recovery = [{"primary_iae": float(45 + index)} for index in range(H5.PROFILE_COUNT)]
    first = H5.paired_iae_improvement(run2, recovery)
    second = H5.paired_iae_improvement(run2, recovery)
    assert first == second
    assert first["status"] == "DEFINED"
    assert first["mean_improvement"] == pytest.approx(5.0)
    assert first["lcb95"] == pytest.approx(5.0)


def test_h5_recovery_gate_uses_all_registered_safety_conditions():
    overfit = {"status": "DEFINED", "closure_ratio_of_means": 0.95}
    family = {"status": "DEFINED", "closure_ratio_of_means": 0.75}
    improvement = {"status": "DEFINED", "lcb95": 0.1}
    assert H5.h5_gate_status(overfit, family, False, 0.01, improvement) == "PASS"
    assert H5.h5_gate_status(overfit, family, False, 0.03, improvement) == "FAIL"
    assert H5.h5_gate_status(overfit, family, True, 0.01, improvement) == "FAIL"
    assert H5.h5_gate_status(overfit, family, False, None,
                             {"status": "UNDEFINED", "lcb95": None}) == "UNDEFINED"


def test_h5_evaluation_and_rollout_seed_blocks_are_disjoint_from_new_recovery_seed():
    assert H5.DAGGER_ROLLOUT_SEEDS == (175_000_000, 175_000_479)
    assert H5.EVALUATION_SEEDS == (176_000_000, 176_000_159)
    assert H5.BOOTSTRAP_SEEDS == (177_000_000, 177_009_999)
    assert H5.DAGGER_UPDATE_SEEDS == (178_000_000, 178_000_002)
    assert H5.DAGGER_RECOVERY_SEED == 178_000_004
    assert len({H5.DAGGER_UPDATE_SEEDS[1], H5.DAGGER_RECOVERY_SEED}) == 2
    assert np.unique(H5.evaluation_noise()).size == 160


def test_h5_recovery_cli_imports_without_running_recovery():
    root = Path(__file__).resolve().parents[2]
    for relative in ("tools/freeze_c1_h5_recovery.py", "tools/recover_c1_h5_dagger.py"):
        result = subprocess.run([sys.executable, str(root / relative), "--help"],
                                cwd=root, capture_output=True, text=True, check=True)
        assert "usage:" in result.stdout.lower()