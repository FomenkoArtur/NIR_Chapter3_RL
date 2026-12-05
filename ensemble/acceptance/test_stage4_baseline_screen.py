import numpy as np
import pytest

import closed_loop as CL
import ode_scenarios as Sc
import plant_equations as O
import tools.validate_graphs as VG
from config import N_PARAMS, T_TOTAL
from tools.scalability_profiles import stage4_profile_registry
from tools.screen_stage4_baselines import (
    _baseline_gap,
    compact_pid_only_screen_report,
    _metrics_batch,
    _paired_screen_interval,
    _response_mask,
    reclassify_pid_only_screen,
    run_pid_only_screen,
)
from tools.stage4_hybrid_benchmark import DelayedActuator, _pid


def test_baseline_screen_metrics_match_official_metric_implementation():
    profile = stage4_profile_registry()['validation']['validation_control_00']
    disturbance = Sc.scenario('S1')
    noise = np.random.default_rng(42).standard_normal((1, T_TOTAL, N_PARAMS))
    controller = DelayedActuator(_pid({
        'kp': np.full(N_PARAMS, 0.7), 'ki': np.full(N_PARAMS, 0.04),
        'kd': np.full(N_PARAMS, 0.01),
    }), profile['actuator_delay_ticks'])
    env = CL.simulate_batch(O.BASE_PRODUCT, disturbance, noise, controller, P=profile['P'])

    calculated = _metrics_batch(profile, 'S1', env, _response_mask(profile, disturbance))
    official = VG.metrics(
        type('Episode', (), {'N': env.N[0], 'u': env.U[0], 'Y_TRUE': env.Y_TRUE[0]})(),
        disturbance, O.BASE_PRODUCT, P=profile['P'])

    for metric in ('static', 'Ts', 'OS', 'FA', 'max_u'):
        assert calculated[metric][0] == pytest.approx(official[metric], abs=1e-12), metric
    assert calculated['IAE'][0] == pytest.approx(np.abs(env.Y_TRUE[0, 40:]).sum())


def test_pid_only_paired_screen_reports_ratio_and_positive_baseline_gap():
    comparison = _paired_screen_interval(
        np.array([2.0, 3.0, 4.0, 5.0]), np.array([1.0, 1.5, 2.0, 2.5]),
        bootstrap_replicates=500, seed=7)
    assert comparison['ratio_fixed_over_retuned']['estimate'] == pytest.approx(2.0)
    assert comparison['difference_fixed_minus_retuned']['estimate'] == pytest.approx(1.75)

    gap = _baseline_gap(np.full(20, 10.0), np.full(20, 7.0), 500, 8)
    assert gap['relative_baseline_gap'] == pytest.approx(0.30)
    assert gap['eligible_by_pid_only_rule']


def test_control_reclassification_uses_only_pid_iae_and_static_screen():
    profile = {
        'profile': 'control_mock',
        'split': 'control',
        'per_scenario': {
            scenario: {'pid_only_relative_status': {
                'IAE': 'NONINFERIOR' if scenario != 'S4' else 'NOT_APPLICABLE_S4',
                'static': 'NONINFERIOR' if scenario != 'S4' else 'NOT_APPLICABLE_S4',
                'FA': 'INFERIOR',
            }}
            for scenario in ('S1', 'S2', 'S3', 'S4')
        },
    }
    report = {'cnn_weights_loaded': False, 'cnn_outcomes_evaluated': False, 'profiles': [profile]}

    result = reclassify_pid_only_screen(report)

    assert result['control_pid_only_eligible_profiles'] == 1
    assert result['control_minimum_met'] is False
    assert profile['control_pid_only_eligibility'] is True
    assert profile['control_screen_components']['FA_is_not_used_for_profile_selection'] is True


def test_compact_pid_report_preserves_profile_summaries_and_omits_raw_rows():
    report = {
        'profiles': [{'profile': 'control_a', 'profile_sha256': 'abc',
                      'episode_records': [{'seed': 1}], 'per_scenario': {'S1': {'IAE': 1.0}}}],
        'h1_precision_proxy_clustered': {'half_width': 0.02},
    }
    compact = compact_pid_only_screen_report(report)
    assert compact['profiles'] == [{'profile': 'control_a', 'profile_sha256': 'abc',
                                    'per_scenario': {'S1': {'IAE': 1.0}}}]
    assert compact['raw_episode_rows_retained'] is False
    assert compact['h1_precision_proxy_clustered'] == {'half_width': 0.02}


def test_pid_only_screen_is_deterministic_and_does_not_evaluate_cnn():
    selected_profiles = ('validation_control_00', 'validation_control_01')
    first = run_pid_only_screen(
        splits=('validation',), replicates=2, pid_candidates=2, profile_names=selected_profiles,
        bootstrap_replicates=200, seed=9_500_000)
    second = run_pid_only_screen(
        splits=('validation',), replicates=2, pid_candidates=2, profile_names=selected_profiles,
        bootstrap_replicates=200, seed=9_500_000)

    assert first['cnn_weights_loaded'] is False
    assert first['cnn_outcomes_evaluated'] is False
    assert len(first['profiles']) == len(selected_profiles)
    assert [row['profile_sha256'] for row in first['profiles']] == [
        row['profile_sha256'] for row in second['profiles']]
    assert [row['per_scenario']['S1']['fixed_pid_means'] for row in first['profiles']] == [
        row['per_scenario']['S1']['fixed_pid_means'] for row in second['profiles']]