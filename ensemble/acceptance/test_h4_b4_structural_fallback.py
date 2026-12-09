import numpy as np
import pytest

import plant_reduced_b4 as B4
from h4_b4_rollouts import SCENARIOS, expand_profile_scenarios
from h4_b4_structural_design import sample_structural_profile
from h4_b4_structural_fallback import (
    ROBUST_POPULATION,
    _population_objective,
    _profile_metrics,
)


def test_fallback_profile_metric_smoke_uses_paired_scenarios_and_profile_cluster():
    params = sample_structural_profile(1_200_001, 3)
    gains = {"kp": np.full((1, B4.N_X), 0.6),
             "ki": np.full((1, B4.N_X), 0.05),
             "kd": np.full((1, B4.N_X), 0.05)}
    iae, diverged = _profile_metrics(params, 1_210_000, gains)
    assert iae.shape == (1, B4.N_X)
    assert diverged.shape == (1,)
    assert np.isfinite(iae).all()


def test_cma_population_objective_returns_one_finite_score_per_candidate():
    params = sample_structural_profile(1_220_001, 3)
    expanded, scenarios, sensor_seeds, _ = expand_profile_scenarios(params, SCENARIOS, 1_230_000)
    population = np.log(np.asarray([[0.6, 0.05, 0.05], [0.8, 0.03, 0.08]]))
    scores, detail = _population_objective(population, expanded, scenarios, sensor_seeds)
    assert scores.shape == (2,)
    assert detail["episode_iae"].shape == (2, len(scenarios))
    assert detail["episode_diverged"].shape == (2, len(scenarios))
    assert np.isfinite(scores).all()
    assert ROBUST_POPULATION == 10


def test_fallback_profile_metrics_rejects_empty_or_invalid_class_mask():
    params = sample_structural_profile(1_240_001, 3)
    with pytest.raises(RuntimeError, match="two target-class channels"):
        _profile_metrics(params, 1_250_000, {"kp": 0.6, "ki": 0.05, "kd": 0.05}, target_class=4)