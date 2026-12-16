import numpy as np
import pytest

import c1_h5_protocol as H5


def test_h5_seed_ledger_is_disjoint_and_keeps_validation_test_sealed():
    assert H5.validate_seed_blocks()
    assert H5.DAGGER_ROLLOUT_SEEDS == (175_000_000, 175_000_479)
    assert H5.EVALUATION_SEEDS == (176_000_000, 176_000_159)
    assert H5.BOOTSTRAP_SEEDS == (177_000_000, 177_009_999)
    assert H5.RUN_ID_SEED == (165_003_002, 165_003_002)
    assert H5.DAGGER_UPDATE_SEEDS == (178_000_000, 178_000_002)
    assert H5.DAGGER_ROLLOUT_SEEDS[1] < H5.EVALUATION_SEEDS[0]
    assert H5.EVALUATION_SEEDS[1] < H5.BOOTSTRAP_SEEDS[0]
    assert H5.SEED_BLOCKS["g1_validation_profiles_sealed"] == [153_000_000, 153_000_099]
    assert H5.SEED_BLOCKS["g1_independent_test_profiles_sealed"] == [154_000_000, 154_000_299]


def test_h5_dagger_round_noise_is_reproducible_and_disjoint():
    rounds = [H5.dagger_noise(index) for index in range(H5.DAGGER_ROUNDS)]
    assert all(value.shape == (8, 5, 4) for value in rounds)
    flattened = [set(value.reshape(-1).tolist()) for value in rounds]
    assert len(set.union(*flattened)) == 480
    assert not (flattened[0] & flattened[1] or flattened[0] & flattened[2]
                or flattened[1] & flattened[2])
    np.testing.assert_array_equal(rounds[0], H5.dagger_noise(0))


def test_h5_profile_cluster_bootstrap_is_paired_and_seeded():
    run2 = [{"primary_iae": 10.0 + index} for index in range(8)]
    dagger = [{"primary_iae": 9.0 + index} for index in range(8)]
    first = H5.paired_iae_improvement(run2, dagger)
    second = H5.paired_iae_improvement(run2, dagger)
    assert first == second
    assert first["status"] == "DEFINED"
    assert first["mean_improvement"] == pytest.approx(1.0)
    assert first["lcb95"] == pytest.approx(1.0)
    assert first["profile_cluster_count"] == 8


def test_h5_gates_are_fail_closed():
    overfit = {"status": "DEFINED", "closure_ratio_of_means": 0.95}
    family = {"status": "DEFINED", "closure_ratio_of_means": 0.75}
    improvement = {"status": "DEFINED", "lcb95": 0.1}
    assert H5.h5_gate_status(overfit, family, False, 0.01, improvement) == "PASS"
    assert H5.h5_gate_status(overfit, family, True, 0.01, improvement) == "FAIL"
    assert H5.h5_gate_status(overfit, family, False, 0.03, improvement) == "FAIL"
    assert H5.h5_gate_status(overfit, family, False, 0.01,
                             {"status": "UNDEFINED", "lcb95": None}) == "UNDEFINED"