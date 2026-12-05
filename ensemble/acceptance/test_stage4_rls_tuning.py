import numpy as np

import plant_equations as O
from config_rl import RL
from rl_env import make_params
from tools.scalability_profiles import stage4_profile_registry
from tools.tune_stage4_rls import (
    DEVELOPMENT_PROFILE_NAMES,
    FROZEN_DEVELOPMENT_CONFIG,
    NETWORK_RUN_TRANSITIONS,
    RLS_CONFIGS,
    RLS_TRANSITIONS,
    run_rls_development_tuning,
)
from tools.stage4_hybrid_benchmark import (
    RLS_ADAPTATION_DEADBAND,
    RLS_EXCITATION_MIN,
    RLS_FORGETTING_FACTOR,
    RLS_GAIN_SCALE_BOUNDS,
    RLS_INITIAL_COVARIANCE,
    profile_fingerprint,
)


def test_rls_search_grid_is_development_only_and_matches_network_budget():
    registry = stage4_profile_registry()
    assert len(RLS_CONFIGS) == 27
    assert set(DEVELOPMENT_PROFILE_NAMES).issubset(registry['development'])
    assert not set(DEVELOPMENT_PROFILE_NAMES).intersection(registry['final'])
    assert RLS_TRANSITIONS == 540_432
    assert abs(RLS_TRANSITIONS / (3 * NETWORK_RUN_TRANSITIONS) - 1.0) < 0.02
    assert FROZEN_DEVELOPMENT_CONFIG in RLS_CONFIGS


def test_training_domain_randomization_covers_the_preregistered_full_parameter_set():
    ranges = RL['DR']['RANGES']
    assert set(ranges) == set(O.RANDOMIZED)
    assert all(bounds == (0.4, 1.8) for bounds in ranges.values())
    params = make_params(np.random.RandomState(82), 128, 1.0, products=[O.BASE_PRODUCT])
    for key in O.RANDOMIZED:
        ratio = params[key] / O.product_params(O.BASE_PRODUCT, 128)[key]
        assert np.all(ratio >= 0.4)
        assert np.all(ratio <= 1.8)


def test_frozen_rls_config_matches_benchmark_runtime_defaults():
    assert FROZEN_DEVELOPMENT_CONFIG == {
        'forgetting_factor': RLS_FORGETTING_FACTOR,
        'adaptation_deadband': RLS_ADAPTATION_DEADBAND,
        'excitation_min': RLS_EXCITATION_MIN,
        'scale_bounds': RLS_GAIN_SCALE_BOUNDS,
        'initial_covariance': RLS_INITIAL_COVARIANCE,
    }


def test_rls_tuning_smoke_uses_only_development_and_returns_finite_metrics():
    result = run_rls_development_tuning(
        candidate_configs=RLS_CONFIGS[:1],
        profile_names=DEVELOPMENT_PROFILE_NAMES[:1],
        replicates=2,
    )

    assert result['split'] == 'development'
    assert result['cnn_weights_loaded'] is False
    assert result['cnn_outcomes_evaluated'] is False
    assert result['candidate_count'] == 1
    assert result['total_RLS_environment_transitions'] == 4 * 2 * 139
    assert result['selected_configuration']['forgetting_factor'] == RLS_CONFIGS[0]['forgetting_factor']
    assert result['selected_development_metrics']['development_selection_objective'] == \
        result['candidate_results'][0]['development_selection_objective']
    profile = stage4_profile_registry()['development'][DEVELOPMENT_PROFILE_NAMES[0]]
    assert result['profile_fingerprints'][profile['name']] == profile_fingerprint(profile)