import numpy as np
import pytest
import torch

from config import N_PARAMS
from tools.sweep_stage4_oracle_caps import (
    _cluster_bootstrap,
    _effective_oracle_gains,
    _pid_closed_loop_matrix,
    _radii,
    _small_gain_product,
    _select_limit,
)
from rl_core_ode import hybrid_local_gain_scale


def _gains(value):
    return {key: np.full(N_PARAMS, value, dtype=float) for key in ('kp', 'ki', 'kd')}


def test_hybrid_rollout_limiter_scales_the_actor_jacobian_to_the_configured_cap():
    class LinearActor:
        use_u_prev = False

        def __call__(self, features, extra, u_prev=None):
            return 10.0 * features[:, :, -1]

    actor = LinearActor()
    features = torch.zeros((3, N_PARAMS, 32))
    scale, norm, residual = hybrid_local_gain_scale(
        actor, features, local_gain_limit=0.5, residual_max=0.4)
    assert residual.shape == (3, N_PARAMS)
    assert torch.all(scale < 1.0)
    assert torch.all(norm * scale <= 0.5 + 1e-6)


def test_effective_oracle_gains_respect_local_gain_projection():
    fixed, retuned = _gains(0.0), _gains(1.0)
    effective, scale, raw_gain = _effective_oracle_gains(fixed, retuned, local_gain_limit=100.0)
    assert scale == 1.0
    assert raw_gain > 0.0
    assert np.allclose(effective['kp'], 1.0)

    effective, scale, _ = _effective_oracle_gains(fixed, retuned, local_gain_limit=0.1)
    assert 0.0 < scale < 1.0
    assert np.allclose(effective['ki'], scale)


def test_active_pid_matrix_contains_expected_integral_hold_mode():
    A = np.array([[0.8]])
    B = np.zeros((1, N_PARAMS))
    C = np.zeros((N_PARAMS, 1))
    matrix = _pid_closed_loop_matrix(A, B, C, _gains(0.0))
    assert matrix.shape == (1 + 2 * N_PARAMS, 1 + 2 * N_PARAMS)
    assert np.max(np.abs(np.linalg.eigvals(matrix))) == 1.0


def test_output_radius_reports_hidden_unstable_internal_mode_separately():
    A = np.array([[1.1]])
    B = np.zeros((1, N_PARAMS))
    C = np.zeros((N_PARAMS, 1))
    radii = _radii(A, B, C, _gains(0.0))
    assert radii['output'] == 0.0
    assert radii['internal'] == pytest.approx(1.1)
    assert radii['internal_status'] == 'unstable'


def test_small_gain_product_scales_with_projected_oracle_difference():
    A = np.array([[0.5]])
    B = np.zeros((1, N_PARAMS))
    C = np.zeros((N_PARAMS, 1))
    B[0, 0] = 1.0
    C[0, 0] = 1.0
    fixed, retuned = _gains(0.0), _gains(0.1)
    full = _small_gain_product(A, B, C, fixed, retuned, projection_scale=1.0)
    half = _small_gain_product(A, B, C, fixed, retuned, projection_scale=0.5)
    assert np.isfinite(full[2]) and full[2] > 0.0
    assert half[2] == pytest.approx(full[2] * 0.5)


def test_cluster_bootstrap_is_paired_clustered_and_reproducible():
    groups = {
        f'profile-{index}': {
            'fixed': np.array([10.0 + index, 12.0 + index]),
            'retuned': np.array([5.0 + index, 6.0 + index]),
            'oracle': np.array([7.0 + index, 8.0 + index]),
        }
        for index in range(8)
    }
    first = _cluster_bootstrap(groups, seed=17, replicates=500)
    second = _cluster_bootstrap(groups, seed=17, replicates=500)
    assert first['closure'] == second['closure']
    assert first['ci95'] == second['ci95']
    assert first['eligible_profile_count'] == 8
    assert first['ci95'][0] <= first['closure'] <= first['ci95'][1]
    assert first['valid_bootstrap_fraction'] == 1.0


def test_maximum_rho_qualified_cap_is_selected_without_cnn_metrics():
    rows = [
        {'cap_multiplier': 0.5, 'rho_pass': True, 'small_gain_reference_pass': True, 'rho_increase': 0.001,
         'small_gain_product': 0.2},
        {'cap_multiplier': 1.0, 'rho_pass': True, 'small_gain_reference_pass': True, 'rho_increase': 0.003,
         'small_gain_product': 0.3},
        {'cap_multiplier': 2.0, 'rho_pass': True, 'small_gain_reference_pass': True, 'rho_increase': 0.004,
         'small_gain_product': 0.5},
        {'cap_multiplier': 4.0, 'rho_pass': True, 'small_gain_reference_pass': False, 'rho_increase': 0.004,
         'small_gain_product': 0.7},
    ]
    summary, selected = _select_limit(rows)
    assert selected == 4.0
    assert [row['rho_margin_pass'] for row in summary] == [True, True, True, True]
    assert [row['rho_selection_pass'] for row in summary] == [True, True, True, True]
    assert [row['small_gain_reference_pass'] for row in summary] == [True, True, True, False]