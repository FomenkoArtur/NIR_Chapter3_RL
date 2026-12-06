import numpy as np
import pytest

from config import N_PARAMS
from tools.audit_h3_real_gain_targets import (
    build_gain_strategies,
    summarize_gate_cells,
    validate_target_metadata,
)


def test_target_gain_strategy_contains_exact_retargets_and_convex_blends():
    fixed = {
        'kp': np.full(N_PARAMS, 2.0),
        'ki': np.full(N_PARAMS, 0.4),
        'kd': np.full(N_PARAMS, 0.1),
    }
    row = {
        'kp_ratio': np.full(N_PARAMS, 2.0),
        'ki_ratio': np.full(N_PARAMS, 0.5),
        'retuned_kd': np.full(N_PARAMS, 0.8),
    }

    strategies = build_gain_strategies(fixed, row)

    np.testing.assert_array_equal(strategies['matched_retuned_pid']['gains']['kp'], np.full(N_PARAMS, 4.0))
    np.testing.assert_array_equal(strategies['matched_retuned_pid']['gains']['kd'], np.full(N_PARAMS, 0.8))
    np.testing.assert_array_equal(strategies['h3_target_direct']['gains']['kd'], fixed['kd'])
    np.testing.assert_allclose(strategies['h3_blend_0.25']['gains']['kp'], 2.5)
    np.testing.assert_allclose(strategies['h3_blend_0.50']['gains']['ki'], 0.3)
    np.testing.assert_allclose(strategies['full_pid_blend_0.75']['gains']['kd'], 0.625)
    assert strategies['h3_target_rate_limited']['mode'] == 'rate_limited'


def test_gain_target_metadata_rejects_non_development_or_holdout_results():
    report = {'design': {'split': 'development'}, 'cnn_weights_loaded': False,
              'control_final_opened': False,
              'profiles': [{'name': 'dev-a', 'split': 'development'}]}
    assert validate_target_metadata(report) == report['profiles']

    final_report = {**report, 'profiles': [{'name': 'final-a', 'split': 'final'}]}
    with pytest.raises(ValueError, match='explicitly development-only'):
        validate_target_metadata(final_report)

    cnn_report = {**report, 'cnn_weights_loaded': True}
    with pytest.raises(ValueError, match='CNN weights'):
        validate_target_metadata(cnn_report)


def test_safety_gate_summary_keeps_profile_scenario_failures_visible():
    cells = [
        {'profile': 'p1', 'scenario': 'S1', 'iae_ratio_vs_fixed': 1.2,
         'fa_delta_vs_fixed': 0.0, 'diverged_fraction': 0.0},
        {'profile': 'p2', 'scenario': 'S2', 'iae_ratio_vs_fixed': 1.6,
         'fa_delta_vs_fixed': 0.02, 'diverged_fraction': 0.5},
    ]

    summary = summarize_gate_cells(cells)

    assert summary['iae_gate']['failed_cells'] == 1
    assert summary['iae_gate']['worst_case']['profile'] == 'p2'
    assert summary['fa_gate']['failed_cells'] == 1
    assert summary['divergence_gate']['divergent_cells'] == 1
    assert summary['combined_point_gate'] is False


def test_zero_baseline_iae_is_reported_as_degradation_if_target_moves_process():
    from tools.audit_h3_real_gain_targets import _cell_metrics

    metrics = {
        'IAE': np.array([0.0, 0.1]), 'FA': np.zeros(2),
        'diverged': np.zeros(2), 'max_u': np.zeros(2), 'max_du': np.zeros(2),
        'K_IAE_true': np.zeros(2),
    }
    cell = _cell_metrics(metrics, 0, 2, 0.0, 0.0, 'p1', 'S4')

    assert cell['iae_ratio_vs_fixed'] is None
    assert cell['iae_zero_baseline_degradation'] is True
    summary = summarize_gate_cells([cell])
    assert summary['iae_gate']['pass'] is False
    assert summary['iae_gate']['zero_baseline_degradation_cells'] == 1
