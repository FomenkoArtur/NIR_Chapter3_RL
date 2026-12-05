import pytest

import numpy as np
import torch

import plant_equations as O
from config import N_PARAMS
from config_rl import RL
from rl_core_ode import ActorCritic, PPO
from tools.stage4_hybrid_stability import (
    _mode_radii,
    _small_gain_product,
    analyze_hybrid_stability,
    hybrid_closed_loop_matrix,
)
from tools.collect_stage4_training import _channel_run_summaries
from tools.screen_stage4_baselines import _load_base_pid


ARCHITECTURES = (
    {'variant': 'channel_cnn', 'c1': 8, 'c2': 8, 'c3': 8,
     'k1': 3, 'k2': 3, 'k3': 3, 'norm': 'none', 'pool': 4, 'skip': 4, 'fc': 32,
     'head': 'residual', 'use_u_prev': False},
    {'variant': 'shared_mlp', 'hidden': 32, 'skip': 4, 'head': 'residual', 'use_u_prev': False},
    {'variant': 'light_residual_cnn', 'channels': 8, 'kernel': 3, 'hidden': 32,
     'skip': 4, 'head': 'residual', 'use_u_prev': False},
)


@pytest.mark.parametrize('arch', ARCHITECTURES)
def test_residual_ppo_smoke_runs_one_fixed_budget_update_without_legacy_weights(arch):
    old_n_envs = RL['PPO']['N_ENVS']
    old_epochs = RL['PPO']['EPOCHS']
    old_cuda_graph = RL['PPO']['CUDA_GRAPH']
    old_local_gain = RL['HYBRID']['LOCAL_GAIN_LIMIT']
    old_apply_local_gain = RL['HYBRID']['APPLY_LOCAL_GAIN_LIMIT']
    RL['PPO']['N_ENVS'] = {'cpu': 2, 'cuda': 2, 'xpu': 2}
    RL['PPO']['EPOCHS'] = 1
    RL['PPO']['CUDA_GRAPH'] = False
    RL['HYBRID']['LOCAL_GAIN_LIMIT'] = 0.25
    RL['HYBRID']['APPLY_LOCAL_GAIN_LIMIT'] = True
    try:
        trainer = PPO(
            arch, {'LR': 3e-4, 'WEIGHT_DECAY': 1e-8, 'BATCH_SIZE': 256},
            torch.device('cpu'), 9_100_001, hybrid=True, log=lambda _: None)
        result = trainer.iterate()
        assert trainer.hybrid
        assert trainer.n_env == 2
        assert set(result) == {'ret', 'kl'}
        assert torch.isfinite(torch.tensor(result['ret']))
        assert torch.isfinite(torch.tensor(result['kl']))
        assert trainer.ac.hybrid
        assert trainer.ac.actor.fc2.weight.requires_grad
        assert trainer.env.base_pid is not None
        assert trainer.env.t == trainer.env.pb.T - 1
    finally:
        RL['PPO']['N_ENVS'] = old_n_envs
        RL['PPO']['EPOCHS'] = old_epochs
        RL['PPO']['CUDA_GRAPH'] = old_cuda_graph
        RL['HYBRID']['LOCAL_GAIN_LIMIT'] = old_local_gain
        RL['HYBRID']['APPLY_LOCAL_GAIN_LIMIT'] = old_apply_local_gain


def test_zero_residual_hybrid_stability_matches_pid_and_has_zero_small_gain():
    n = N_PARAMS
    A = np.eye(n) * 0.9
    B = np.zeros((n, N_PARAMS))
    C = np.zeros((N_PARAMS, n))
    B[:, :] = np.eye(N_PARAMS) * 0.1
    C[:, :] = np.eye(N_PARAMS)
    taps = np.zeros((N_PARAMS, 32))
    kp, ki, kd = np.full(N_PARAMS, 0.5), np.full(N_PARAMS, 0.02), np.full(N_PARAMS, 0.01)

    pid = hybrid_closed_loop_matrix(A, B, C, taps, kp, ki, kd, 0.025, active_pid=True)
    zero_residual = hybrid_closed_loop_matrix(A, B, C, taps, kp, ki, kd, 0.025, active_pid=True)
    np.testing.assert_array_equal(np.linalg.eigvals(pid), np.linalg.eigvals(zero_residual))
    sensitivity, residual_norm, product = _small_gain_product(A, B, C, taps, kp, ki, kd, 0.025)
    assert sensitivity > 0.0
    assert residual_norm == 0.0
    assert product == 0.0


def test_zero_initialized_actor_meets_relative_frozen_time_stability_gate():
    old_apply_local_gain = RL['HYBRID']['APPLY_LOCAL_GAIN_LIMIT']
    RL['HYBRID']['APPLY_LOCAL_GAIN_LIMIT'] = True
    actor = ActorCritic(
        {'variant': 'shared_mlp', 'hidden': 32, 'skip': 4, 'head': 'residual'},
        hybrid=True)
    fixed_pid, _ = _load_base_pid()
    try:
        result = analyze_hybrid_stability(actor, fixed_pid, products=(O.BASE_PRODUCT,), ticks=(40,))
    finally:
        RL['HYBRID']['APPLY_LOCAL_GAIN_LIMIT'] = old_apply_local_gain

    assert result['case_count'] == 2
    assert result['combined_pass']
    assert result['maximum_rho_increase'] == pytest.approx(0.0, abs=1e-12)
    assert result['maximum_small_gain_product'] == 0.0
    assert all(case['rho_hybrid_internal_status'] != 'unstable'
               for case in result['cases'])


def test_hybrid_stability_separates_hidden_internal_instability_from_output_radius():
    state = np.diag([0.8, 1.1])
    output = np.array([[1.0, 0.0]])
    radii = _mode_radii(state, output)
    assert radii['output'] == pytest.approx(0.8)
    assert radii['internal'] == pytest.approx(1.1)
    assert radii['internal_status'] == 'unstable'


def test_training_collector_marks_partial_seed_incomplete(tmp_path):
    validation = {
        'stability_gate_pass': True, 'control_point_noninferior': True,
        'median_gap_closure': 0.1, 'control_margin_excess': 0.0,
        'stability_margin_excess': 0.0,
    }
    for seed, updates in ((9_100_001, (5, 20)), (9_100_002, (5,))):
        for update in updates:
            path = tmp_path / f'channel_cnn_seed{seed}_update{update}.pt'
            torch.save({
                'architecture': {'variant': 'channel_cnn'}, 'hybrid': True,
                'seed': seed, 'updates': update, 'validation': validation,
                'git_commit': 'test', 'config_sha256': 'config-test',
            }, path)

    candidates, incomplete, history = _channel_run_summaries(str(tmp_path))

    assert len(candidates) == 1
    assert candidates[0]['seed'] == 9_100_001
    assert candidates[0]['updates'] == 20
    assert len(incomplete) == 1
    assert incomplete[0]['seed'] == 9_100_002
    assert len(history) == 3
    assert sum(row['run_complete'] for row in history) == 2