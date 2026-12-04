import numpy as np
import pytest

from tools.compare_stage3_criteria import complex_stability_radius, finite_horizon_induced_gain


def test_complex_stability_radius_matches_scalar_distance_to_unit_circle():
    report = complex_stability_radius(np.array([[0.5]]))

    assert report["strictly_stable"]
    assert report["radius"] == pytest.approx(0.5, abs=1e-8)
    assert report["peak_resolvent"] == pytest.approx(2.0, abs=1e-7)


@pytest.mark.parametrize("pole", [1.0, 1.01])
def test_complex_stability_radius_is_zero_for_marginal_or_unstable_system(pole):
    report = complex_stability_radius(np.array([[pole]]))

    assert not report["strictly_stable"]
    assert report["radius"] == 0.0
    assert report["peak_resolvent"] is None


def test_finite_horizon_induced_gain_matches_static_direct_feedthrough():
    report = finite_horizon_induced_gain(
        F=np.array([[0.5]]), G=np.array([[0.0]]), H=np.array([[0.0]]), J=np.array([[2.0]]), horizon=4)

    assert report["converged"]
    assert report["induced_l2_gain"] == pytest.approx(2.0, abs=1e-8)


def test_finite_horizon_induced_gain_matches_one_step_state_transfer():
    report = finite_horizon_induced_gain(
        F=np.array([[0.7]]), G=np.array([[3.0]]), H=np.array([[2.0]]), J=np.array([[0.0]]), horizon=2)

    assert report["converged"]
    assert report["induced_l2_gain"] == pytest.approx(6.0, abs=1e-8)


def test_finite_horizon_induced_gain_matches_explicit_toeplitz_operator():
    report = finite_horizon_induced_gain(
        F=np.array([[0.5]]), G=np.array([[1.0]]), H=np.array([[1.0]]), J=np.array([[0.0]]), horizon=3)
    toeplitz = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0]])
    expected = np.linalg.svd(toeplitz, compute_uv=False)[0]

    assert report["converged"]
    assert report["induced_l2_gain"] == pytest.approx(expected, rel=1e-8)


def test_finite_horizon_induced_gain_rejects_incompatible_state_space():
    with pytest.raises(ValueError):
        finite_horizon_induced_gain(
            F=np.eye(2), G=np.ones((1, 1)), H=np.ones((1, 2)), J=np.zeros((1, 1)), horizon=3)