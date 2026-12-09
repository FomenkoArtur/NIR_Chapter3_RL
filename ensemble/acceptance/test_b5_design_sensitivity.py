import numpy as np
import plant_reduced_b4 as B4
from tools.analyze_b4_path2_design_sensitivity import (
    _ratio_distribution,
    robust_design_profiles,
    scale_profile_params,
)


def test_robust_pid_design_profiles_reconstruct_only_24_registered_profiles():
    profiles = robust_design_profiles()
    assert profiles["class_id"].shape == (24, B4.N_X)
    for profile in profiles["class_id"]:
        np.testing.assert_array_equal(np.bincount(profile, minlength=4), [2, 2, 2, 2])


def test_time_scale_sensitivity_preserves_dimensionless_delays_and_scales_all_classes():
    profiles = robust_design_profiles()
    scaled = scale_profile_params(profiles, "time_scale", 3.0)

    np.testing.assert_allclose(scaled["theta"], profiles["theta"])
    np.testing.assert_allclose(scaled["T"][np.isin(profiles["class_id"], [0, 1])],
                               profiles["T"][np.isin(profiles["class_id"], [0, 1])] * 3.0)
    np.testing.assert_allclose(scaled["T1"][profiles["class_id"] == 2],
                               profiles["T1"][profiles["class_id"] == 2] * 3.0)
    np.testing.assert_allclose(scaled["T2"][profiles["class_id"] == 2],
                               profiles["T2"][profiles["class_id"] == 2] * 3.0)
    np.testing.assert_allclose(scaled["wn"][profiles["class_id"] == 3],
                               profiles["wn"][profiles["class_id"] == 3] / 3.0)


def test_theta_sensitivity_x10_is_representable_without_clipping():
    profiles = robust_design_profiles()
    scaled = scale_profile_params(profiles, "theta", 10.0)

    np.testing.assert_allclose(scaled["theta"], profiles["theta"] * 10.0)
    assert float(scaled["theta"].max()) <= B4.MAX_DELAY


def test_ratio_distribution_reports_descriptive_values_without_claiming_ci():
    result = _ratio_distribution([2.0, 4.0, 6.0], [1.0, 2.0, 3.0], [False, False, True])

    assert result["status"] == "DESCRIPTIVE_ONLY"
    assert result["ratio_of_means"] == 2.0
    assert result["fraction_profile_ratio_gt_1_5"] == 1.0
    assert result["controller_divergent_profiles"] == 1
    assert "No inferential interval" in result["uncertainty"]
