import numpy as np
import pytest

import plant_reduced_b4 as B4
from tools.audit_b4_cross_tuning import _rankdata, audit as audit_historical_cross_tuning, spearman_r
from h4_b4_structural_design import (
    DESIGN_ITERATIONS,
    _ratio_bootstrap,
    design_seed_blocks,
    sample_structural_profile,
)


@pytest.mark.parametrize("iteration", [1, 2, 3])
def test_structural_design_profiles_meet_nonoverlapping_class_definitions(iteration):
    profile = sample_structural_profile(88_000_123 + iteration, iteration)
    B4.validate_params(profile)
    ids = profile["class_id"][0]
    assert np.bincount(ids, minlength=4).tolist() == [2, 2, 2, 2]
    for channel, class_id in enumerate(ids):
        if class_id == 0:
            assert profile["theta"][0, channel] / profile["T"][0, channel] <= 0.1
        elif class_id == 1:
            assert profile["theta"][0, channel] / profile["T"][0, channel] >= 1.5
            assert 2.0 <= profile["theta"][0, channel] <= 6.0
        elif class_id == 2:
            ratio = profile["T2"][0, channel] / profile["T1"][0, channel]
            delay_ratio = profile["theta"][0, channel] / profile["T1"][0, channel]
            assert DESIGN_ITERATIONS[iteration]["C_T2_over_T1"][0] <= ratio <= 10.0
            assert delay_ratio <= 0.2
        else:
            assert profile["zeta"][0, channel] <= 0.4


def test_design_profile_generation_is_seed_deterministic():
    left = sample_structural_profile(88_000_456, 2)
    right = sample_structural_profile(88_000_456, 2)
    for key in left:
        np.testing.assert_array_equal(left[key], right[key])


def test_structural_design_bounds_hold_over_many_seeded_profiles():
    for iteration in (1, 2, 3):
        for seed in range(500):
            profile = sample_structural_profile(1_000_000 + iteration * 1_000 + seed, iteration)
            ids = profile["class_id"][0]
            for channel, class_id in enumerate(ids):
                theta = profile["theta"][0, channel]
                if class_id == 0:
                    ratio = theta / profile["T"][0, channel]
                    assert 0.5 <= theta <= 2.0
                    assert DESIGN_ITERATIONS[iteration]["A_theta_over_T"][0] <= ratio
                    assert ratio <= DESIGN_ITERATIONS[iteration]["A_theta_over_T"][1]
                elif class_id == 1:
                    ratio = theta / profile["T"][0, channel]
                    assert 2.0 <= theta <= 6.0
                    assert DESIGN_ITERATIONS[iteration]["B_theta_over_T"][0] <= ratio
                    assert ratio <= DESIGN_ITERATIONS[iteration]["B_theta_over_T"][1]
                elif class_id == 2:
                    ratio = profile["T2"][0, channel] / profile["T1"][0, channel]
                    delay_ratio = theta / profile["T1"][0, channel]
                    assert DESIGN_ITERATIONS[iteration]["C_T2_over_T1"][0] <= ratio
                    assert ratio <= DESIGN_ITERATIONS[iteration]["C_T2_over_T1"][1]
                    assert DESIGN_ITERATIONS[iteration]["C_theta_over_T1"][0] <= delay_ratio
                    assert delay_ratio <= DESIGN_ITERATIONS[iteration]["C_theta_over_T1"][1]
                    assert 0.25 <= theta <= 1.5
                else:
                    assert 0.15 <= profile["zeta"][0, channel]
                    assert profile["zeta"][0, channel] <= DESIGN_ITERATIONS[iteration]["D_zeta"][1]


def test_design_seed_role_blocks_do_not_overlap_between_iterations():
    blocks = [design_seed_blocks(iteration) for iteration in (1, 2, 3)]
    for item in blocks:
        starts = sorted(item.values())
        assert starts[1] - starts[0] == 100_000
        assert starts[2] - starts[1] == 100_000
    assert blocks[1]["profile_start"] > blocks[0]["bootstrap_start"] + 15
    assert blocks[2]["profile_start"] > blocks[1]["bootstrap_start"] + 15


def test_profile_cluster_ratio_bootstrap_and_undefined_denominator():
    result = _ratio_bootstrap([2.0, 4.0, 6.0], [1.0, 2.0, 3.0], seed=77, replicates=500)
    assert result["status"] == "ESTIMATED"
    assert result["mean_ratio"] == 2.0
    assert result["lower_one_sided_95"] == pytest.approx(2.0)
    undefined = _ratio_bootstrap([1.0, 2.0], [0.0, 0.0], seed=77, replicates=20)
    assert undefined["status"] == "UNDEFINED"


def test_historical_cross_tuning_audit_reconstructs_used_profile_block():
    result = audit_historical_cross_tuning()
    assert result["profile_fingerprints_reconstructed_exactly"] is True
    failed = {f"{source}->{target}"
              for target, row in result["matrix"].items()
              for source, cell in row.items() if cell["status"] == "FAIL"}
    assert failed == {"D_oscillatory->A_lag", "B_delay->C_two_lag",
                      "B_delay->D_oscillatory", "C_two_lag->D_oscillatory"}
    assert spearman_r([1, 2, 3, 4], [3, 1, 4, 2]) == 0.0
    np.testing.assert_array_equal(_rankdata([10, 20, 20, 40]), [1.0, 2.5, 2.5, 4.0])