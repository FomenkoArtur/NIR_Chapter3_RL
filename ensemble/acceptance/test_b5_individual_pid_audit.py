import numpy as np
import pytest

import plant_reduced_b4 as B4
from h4_b4_structural_design import sample_structural_profile
from tools.audit_h4_individual_pid import (
    _bootstrap_ratio,
    _simulate_gain_population,
    _validate_population,
)


def test_individual_pid_population_objective_is_paired_and_finite():
    profile = sample_structural_profile(93_900_001, 3)
    population = np.log(np.full((2, 3 * B4.N_X), 0.05))
    scores, detail = _simulate_gain_population(population, profile, 93_910_000)
    assert scores.shape == (2,)
    assert detail["episode_iae"].shape == (2, 5)
    assert detail["episode_diverged"].shape == (2, 5)
    assert np.isfinite(scores).all()


def test_individual_pid_population_validates_shape_and_bounds():
    with pytest.raises(ValueError, match="shape"):
        _validate_population(np.zeros((2, 3)))
    with pytest.raises(ValueError, match="bounds"):
        _validate_population(np.full((1, 3 * B4.N_X), 100.0))


def test_profile_cluster_ratio_bootstrap_is_reproducible_and_paired():
    numerator = np.asarray([3.0, 4.0, 5.0, 6.0])
    denominator = np.asarray([1.0, 2.0, 3.0, 4.0])
    first = _bootstrap_ratio(numerator, denominator, seed=93_920_000, replicates=500)
    second = _bootstrap_ratio(numerator, denominator, seed=93_920_000, replicates=500)
    assert first == second
    assert first["ratio_of_profile_means"] == pytest.approx(numerator.mean() / denominator.mean())


def test_profile_cluster_ratio_bootstrap_rejects_nonpositive_denominator():
    with pytest.raises(ValueError, match="positive"):
        _bootstrap_ratio(np.asarray([1.0, 2.0]), np.asarray([0.0, 0.0]),
                         seed=93_920_001, replicates=10)


def test_profile_cluster_ratio_bootstrap_rejects_mismatched_clusters():
    with pytest.raises(ValueError, match="one-dimensional"):
        _bootstrap_ratio(np.asarray([1.0, 2.0]), np.asarray([1.0]),
                         seed=93_920_002, replicates=10)
