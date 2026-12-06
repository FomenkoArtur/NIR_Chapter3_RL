import numpy as np
import pytest

from config import N_PARAMS
from tools.evaluate_h3_nonlinear import (
    GainRampPID,
    _nested_profile_bootstrap,
    _rls_gain_scale_summary,
    _summarize,
    interpolate_gains,
)
from tools.evaluate_h3_dev_corners import _make_corner_grid


def _gains(kp, ki, kd):
    return {'kp': np.full(N_PARAMS, kp, dtype=float),
            'ki': np.full(N_PARAMS, ki, dtype=float),
            'kd': np.full(N_PARAMS, kd, dtype=float)}


def test_h3_mapping_interpolates_only_proportional_and_integral_gains():
    fixed, retuned = _gains(1.0, 0.1, 0.02), _gains(2.0, 0.3, 0.08)

    gains = interpolate_gains(fixed, retuned, 0.5, h3_mapping=True)

    np.testing.assert_allclose(gains['kp'], 1.5)
    np.testing.assert_allclose(gains['ki'], 0.2)
    np.testing.assert_allclose(gains['kd'], 0.02)
    with pytest.raises(ValueError):
        interpolate_gains(fixed, retuned, 1.1)


def test_ideal_gain_ramp_is_rate_limited_and_reaches_declared_endpoint():
    fixed, retuned = _gains(1.0, 0.1, 0.02), _gains(2.0, 0.3, 0.08)
    controller = GainRampPID(fixed, retuned, ramp_ticks=4, h3_mapping=True)
    controller.reset(1)
    observation = np.full((1, N_PARAMS), 0.5)

    for tick in range(4):
        command = controller.act(observation, tick)
        assert np.isfinite(command).all()

    history = controller.gain_history
    for key in ('kp', 'ki'):
        values = np.stack([history[tick][key] for tick in range(4)])
        assert np.max(np.abs(np.diff(values, axis=0))) <= np.max(np.abs(retuned[key] - fixed[key]) / 4) + 1e-12
        np.testing.assert_allclose(values[-1], retuned[key])
    np.testing.assert_allclose(history[3]['kd'], fixed['kd'])


def test_gap_closure_uses_ratio_of_means_and_shared_iae_eligible_profiles():
    clusters = {}
    for index in range(3):
        clusters[f'profile-{index}'] = {
            'pid_shaft_fixed': {'IAE': [10.0, 10.0], 'K': [8.0, 8.0]},
            'pid_profile_retuned': {'IAE': [5.0, 5.0], 'K': [7.9, 7.9]},
            'candidate': {'IAE': [7.0, 7.0], 'K': [7.1, 7.1]},
        }

    iae = _nested_profile_bootstrap(clusters, 'IAE', ['candidate'],
                                    eligible_profiles=list(clusters), replicates=100, seed=3)
    k = _nested_profile_bootstrap(clusters, 'K', ['candidate'],
                                  eligible_profiles=iae['eligible_profiles'],
                                  replicates=100, seed=4)

    assert iae['controllers']['candidate']['gap_closure_ratio_of_means'] == pytest.approx(0.6)
    assert k['eligible_profiles'] == iae['eligible_profiles']
    assert k['controllers']['candidate']['gap_closure_ratio_of_means'] == pytest.approx(9.0)
    assert k['controllers']['candidate']['profile_and_seed_paired_bootstrap_ci95'] == pytest.approx([9.0, 9.0])


def test_s4_is_a_quiet_reference_and_never_used_for_gap_closure():
    names = ('pid_shaft_fixed', 'pid_profile_retuned', 'candidate')
    rows = []
    for profile in ('p0', 'p1'):
        for controller, iae in zip(names, (10.0, 5.0, 4.0)):
            rows.append({'scenario': 'S4', 'profile': profile, 'controller': controller,
                         'replicate': 0, 'IAE': iae, 'K_IAE_true': iae,
                         'K_IAE_measured': iae, 'FA': 0.0, 'static': 0.0,
                         'Ts': 0.0, 'OS': 0.0, 'max_u': 0.0, 'max_du': 0.0,
                         'raw_K_any_outside_band': 0.0, 'diverged': 0.0})

    summary = _summarize(rows, names)['S4']

    assert summary['baseline_only_eligible_profiles'] == []
    assert summary['IAE_gap_closure']['status'] == 'NOT_APPLICABLE_QUIET_REFERENCE'
    assert summary['true_K_IAE_gap_closure']['status'] == 'NOT_APPLICABLE_QUIET_REFERENCE'


def test_rls_gain_scale_summary_reports_paired_channel_multipliers():
    first = np.ones((2, N_PARAMS))
    second = np.full((2, N_PARAMS), 1.5)
    traces = {('p0', 'pid_shaft_rls_adaptive', 0): [first, second]}

    summary = _rls_gain_scale_summary(traces)

    assert summary['all_validation_profiles']['pooled']['median'] == pytest.approx(1.25)
    assert len(summary['all_validation_profiles']['by_channel']) == N_PARAMS
    assert summary['by_profile']['p0']['sample_count_per_channel'] == 4


def test_development_corner_grid_contains_all_global_and_one_axis_endpoints():
    bounds = {'kp_low': [0.5] * N_PARAMS, 'kp_high': [2.0] * N_PARAMS,
              'ki_low': [0.25] * N_PARAMS, 'ki_high': [4.0] * N_PARAMS}

    corners = _make_corner_grid(bounds)

    assert len(corners) == 2 + 3 * N_PARAMS * 2
    assert corners[0]['name'] == 'all_low'
    assert corners[1]['name'] == 'all_high'
    assert corners[0]['m0'] == pytest.approx(np.full(N_PARAMS, 0.5))
    assert corners[1]['mi'] == pytest.approx(np.full(N_PARAMS, 4.0))
    assert corners[2]['m0'][0] == pytest.approx(0.5)
    assert corners[2]['m0'][1] == pytest.approx(1.0)