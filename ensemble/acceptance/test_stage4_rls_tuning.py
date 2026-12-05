from tools.scalability_profiles import stage4_profile_registry
from tools.tune_stage4_rls import (
    DEVELOPMENT_PROFILE_NAMES,
    NETWORK_RUN_TRANSITIONS,
    RLS_CONFIGS,
    RLS_TRANSITIONS,
    run_rls_development_tuning,
)
from tools.stage4_hybrid_benchmark import profile_fingerprint


def test_rls_search_grid_is_development_only_and_matches_network_budget():
    registry = stage4_profile_registry()
    assert len(RLS_CONFIGS) == 27
    assert set(DEVELOPMENT_PROFILE_NAMES).issubset(registry['development'])
    assert not set(DEVELOPMENT_PROFILE_NAMES).intersection(registry['final'])
    assert RLS_TRANSITIONS == 540_432
    assert abs(RLS_TRANSITIONS / (3 * NETWORK_RUN_TRANSITIONS) - 1.0) < 0.02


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
    assert result['selected_configuration'] == {
        'forgetting_factor': 0.98,
        'adaptation_deadband': 0.08,
        'excitation_min': 0.01,
        'scale_bounds': [0.5, 2.0],
        'initial_covariance': 100.0,
    }
    assert result['selected_development_metrics']['development_selection_objective'] == \
        result['candidate_results'][0]['development_selection_objective']
    profile = stage4_profile_registry()['development'][DEVELOPMENT_PROFILE_NAMES[0]]
    assert result['profile_fingerprints'][profile['name']] == profile_fingerprint(profile)