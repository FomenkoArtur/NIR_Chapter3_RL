import numpy as np

from tools.scalability_profiles import stage4_profile_registry
from tools.stage4_hybrid_benchmark import _load_base_pid, profile_fingerprint
from tools.tune_stage4_rls import FROZEN_DEVELOPMENT_CONFIG
from tools.evaluate_stage4_mismatch_baselines import run_mismatch_baselines, summarize_mismatch_baselines


def test_mismatch_baseline_runner_is_paired_and_cnn_outcomes_remain_locked():
    registry = stage4_profile_registry()
    fixed_gains, _ = _load_base_pid()
    gains = {key: np.asarray(value).tolist() for key, value in fixed_gains.items()}
    selected_control = list(registry['control'].values())[:8]
    screen_profiles = [*registry['final'].values(), *selected_control]
    screen = {
        'final_minimum_met': True,
        'control_minimum_met': True,
        'profiles': [
            {'profile': profile['name'], 'profile_sha256': profile_fingerprint(profile),
             'split': profile['split'], 'control_pid_only_eligibility': profile['split'] == 'control',
             'retuned_pid_gains': gains}
            for profile in screen_profiles
        ],
    }
    tuning = {'selected_configuration': {
        **FROZEN_DEVELOPMENT_CONFIG,
        'scale_bounds': list(FROZEN_DEVELOPMENT_CONFIG['scale_bounds']),
    }}

    result = run_mismatch_baselines(
        splits=('final', 'control'), replicates=1, selected_scenarios=('S4',),
        screen_report=screen, rls_report=tuning,
        profile_names=('final_actuator_deadtime_00',), seed=40_500_000)

    assert result['cnn_weights_loaded'] is False
    assert result['cnn_outcomes_evaluated'] is False
    assert result['controller_names'] == [
        'pid_shaft_fixed', 'pid_profile_retuned', 'mpc_shaft_fixed',
        'mpc_profile_matched', 'pid_shaft_rls_adaptive']
    profile = result['profiles'][0]
    assert profile['actuator_delay_ticks'] in (1, 2, 3)
    assert profile['actuator_lag_ticks'] > 0.0
    assert set(profile['scenario_results']['S4']['controllers']) == set(result['controller_names'])


def test_mismatch_summary_bootstraps_profiles_as_independent_clusters():
    controllers = {
        name: {'IAE': float(index + 1), 'static': 0.01 * index, 'Ts': 10.0,
               'OS': 0.02, 'FA': 0.01, 'max_u': 0.1}
        for index, name in enumerate((
            'pid_shaft_fixed', 'pid_profile_retuned', 'mpc_shaft_fixed',
            'mpc_profile_matched', 'pid_shaft_rls_adaptive'))
    }
    baseline = {'cnn_weights_loaded': False, 'cnn_outcomes_evaluated': False,
                'evaluation_seed_block': 40_000_000,
                'profiles': [{'split': 'final', 'profile': 'p0',
                              'scenario_results': {'S1': {'controllers': controllers}}},
                             {'split': 'final', 'profile': 'p1',
                              'scenario_results': {'S1': {'controllers': controllers}}}]}

    result = summarize_mismatch_baselines(baseline, bootstrap_replicates=200, seed=4)

    assert result['groups'][0]['profile_clusters'] == 2
    assert result['groups'][0]['paired_vs_fixed_pid']['pid_profile_retuned'][
        'IAE_ratio_candidate_over_fixed']['estimate'] == 2.0