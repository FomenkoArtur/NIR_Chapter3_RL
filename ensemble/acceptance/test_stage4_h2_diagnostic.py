import numpy as np
import os
import pytest
import torch
from torch import nn

from tools.diagnose_stage4_h2 import (
    DEFAULT_AGGREGATE,
    ROOT,
    _checkpoint_history,
    _load_actor,
    _read_json,
    _summarize_residual_samples,
    _training_curve_rows,
    _training_trace_availability,
    _training_traces,
    _allowed_profiles,
    gap_closure,
    project_command_difference,
)
from tools.stage4_hybrid_benchmark import CNNResidual
from tools.train_stage4_residual_a1 import (
    A1_IMITATION_BATCH,
    A1_IMITATION_EPOCHS,
    A1_SEED,
    DEFAULT_SCREEN,
    _distill_actor,
    _screen_extrapolation_profiles,
    _train_imitation_dataset,
    _validation_extrapolation_suite,
    residual_imitation_targets,
    run_a1,
)
from config import N_PARAMS


def test_difference_oracle_respects_effective_gain_and_amplitude_caps():
    difference = np.array([[0.5, -0.5], [0.05, -0.05]])
    norm = np.array([0.5, 0.5])
    applied, scale, before_amplitude, command_correction = project_command_difference(
        difference, norm, alpha=0.25, local_gain_limit=0.25, amplitude_limit=0.10)

    assert np.allclose(scale, [0.5, 0.5])
    assert np.max(np.abs(applied)) <= 0.10
    assert np.allclose(applied, [[0.10, -0.10], [0.10, -0.10]])
    assert np.allclose(before_amplitude, [[1.0, -1.0], [0.1, -0.1]])
    assert np.allclose(command_correction, [[0.025, -0.025], [0.025, -0.025]])


def test_gap_closure_uses_ratio_of_means_and_handles_missing_reference_gap():
    result = gap_closure([10.0, 100.0], [5.0, 90.0], [7.0, 95.0])
    assert result['closure'] == pytest.approx((55.0 - 51.0) / (55.0 - 47.5))
    assert result['eligible_reference_gap']

    no_gap = gap_closure([10.0, 10.0], [11.0, 9.0], [10.0, 10.0])
    assert no_gap['closure'] is None
    assert not no_gap['eligible_reference_gap']


def test_diagnostic_profile_selection_excludes_control_and_final():
    registry = {
        'train': {'train_00': {'name': 'train_00', 'split': 'train'}},
        'validation': {
            'validation_extrapolation_00': {
                'name': 'validation_extrapolation_00', 'split': 'validation'},
            'validation_control_00': {
                'name': 'validation_control_00', 'split': 'validation',
                'control_screening_required': True, 'validation_role': 'control_candidate'},
        },
        'final': {'final_00': {'name': 'final_00', 'split': 'final'}},
    }
    train, validation = _allowed_profiles(registry)

    assert [profile['name'] for profile in train] == ['train_00']
    assert [profile['name'] for profile in validation] == ['validation_extrapolation_00']


def test_checkpoint_history_only_keeps_validation_gap_curves():
    report = {'validation_checkpoint_history': [
        {'architecture': 'cnn', 'validation': {'gap_closure_by_family': {'S1': 0.1}}},
        {'architecture': 'cnn', 'validation': {'control_point_margins': {'IAE_ratio': 1.0}}},
    ]}
    assert len(_checkpoint_history(report)) == 1


def test_training_curve_reader_keeps_training_trace_but_skips_control_subtree():
    report = {'validation_checkpoint_history': [{
        'architecture': 'channel_cnn', 'seed': 7,
        'training_trace': [{'update': 1, 'return': -3.0, 'kl': 0.01}],
        'validation': {'gap_closure_by_family': {'S1': 0.0},
                       'control_outcome': {'training_trace': [{'update': 999, 'return': 0, 'kl': 0}]}},
    }]}
    rows = _training_curve_rows(report)
    assert len(rows) == 1
    assert rows[0]['architecture'] == 'channel_cnn'
    assert rows[0]['update'] == 1


def test_missing_cnn_reward_history_is_reported_as_unavailable():
    curves = [{'architecture': 'shared_mlp', 'seed': 1, 'update': 1,
               'training_return': -2.0, 'kl': 0.01}]
    history = [{'architecture': 'channel_cnn', 'seed': 9_100_001}]
    availability = _training_trace_availability(curves, history)
    assert not availability['channel_cnn']['training_return_trace_available']
    assert availability['channel_cnn']['validation_checkpoint_seeds'] == [9_100_001]
    assert 'not persisted' in availability['channel_cnn']['note']


def test_a1_imitation_target_uses_alpha_and_residual_cap():
    fixed = np.array([[0.0, 0.1], [0.2, 0.2]])
    retuned = np.array([[0.05, 0.05], [0.21, 0.19]])
    target, clipped = residual_imitation_targets(fixed, retuned, alpha=0.25, residual_limit=0.10)
    assert np.allclose(target, [[0.10, -0.10], [0.04, -0.04]])
    assert clipped == pytest.approx(0.5)


def test_a1_validation_screen_excludes_control_and_final_profiles():
    report = {
        'cnn_weights_loaded': False, 'cnn_outcomes_evaluated': False,
        'replicates_per_profile_scenario': 9,
        'profiles': [
            {'profile': 'validation_extrapolation_00'},
            {'profile': 'validation_control_00', 'control_screening_required': True,
             'episode_records': [{'secret_control_metric': 1.0}]},
            {'profile': 'final_00', 'episode_records': [{'secret_final_metric': 1.0}]},
        ],
    }
    selected = _screen_extrapolation_profiles(report)
    assert list(selected) == ['validation_extrapolation_00']


def test_a1_requires_frozen_protocol_hash_before_any_output():
    output = 'a1-candidate-must-not-be-created'
    report = 'a1-report-must-not-be-created'
    with pytest.raises(ValueError, match='SHA-256'):
        run_a1({}, 'cpu', 'not-a-hash', output_dir=output, report_path=report)


def test_a1_imitation_dataset_smoke_uses_one_train_profile_only():
    import json

    from tools.scalability_profiles import stage4_profile_registry
    from tools.screen_stage4_baselines import _load_base_pid

    train_profile = next(iter(stage4_profile_registry()['train'].values()))
    fixed_gains, _ = _load_base_pid()
    features, targets, metadata = _train_imitation_dataset([train_profile], fixed_gains, log=lambda _: None)

    assert metadata['training_split_only']
    assert metadata['profiles'] == [train_profile['name']]
    assert features.shape[0] == targets.shape[0] > 0
    assert np.isfinite(features).all() and np.isfinite(targets).all()
    assert np.max(np.abs(targets)) <= 0.1


def test_a1_supervised_optimizer_smoke_updates_actor_on_small_synthetic_batch(monkeypatch):
    class TinyActor(nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = nn.Parameter(torch.tensor(0.0))

        def forward(self, features, extra, u_prev=None):
            return self.bias.expand(features.shape[0], N_PARAMS)

    monkeypatch.setattr('tools.train_stage4_residual_a1.A1_IMITATION_EPOCHS', 2)
    monkeypatch.setattr('tools.train_stage4_residual_a1.A1_IMITATION_BATCH', 4)
    x = np.zeros((8, N_PARAMS, 32), dtype=np.float32)
    y = np.full((8, N_PARAMS), 0.05, dtype=np.float32)
    actor = TinyActor()
    trace = _distill_actor(actor, x, y, torch.device('cpu'), log=lambda _: None)

    assert len(trace) == 2
    assert trace[-1]['mean_loss'] < trace[0]['mean_loss']
    assert float(actor.bias.detach()) > 0.0


def test_a1_validation_suite_contains_only_registered_extrapolation_profiles():
    report = _read_json(DEFAULT_SCREEN)
    rows = _screen_extrapolation_profiles(report)
    episode, groups, baseline, profiles = _validation_extrapolation_suite(rows)

    assert profiles
    assert all(profile['name'].startswith('validation_extrapolation_') for profile in profiles)
    assert all(group['profile']['name'].startswith('validation_extrapolation_') for group in groups)
    assert episode['D'].shape[0] == len(groups) * 9
    assert all(row[0].startswith('validation_extrapolation_') for row in baseline)


def test_residual_summary_accepts_cnn_and_oracle_telemetry_names():
    row = {
        'requested': np.array([[0.2, -0.2]]),
        'after_local_gain': np.array([[0.05, -0.05]]),
        'applied': np.array([[0.05, -0.05]]),
        'local_gain_raw': np.array([0.3]),
        'local_gain_scale': np.array([0.5]),
    }
    result = _summarize_residual_samples([row])
    assert result['sample_count'] == 2
    assert result['local_gain_attenuation_fraction'] == 1.0
    assert result['applied_abs_quantiles']['1.0'] == pytest.approx(0.05)


def test_external_residual_wrapper_matches_trained_hybrid_action_scale():
    class ConstantResidualActor(nn.Module):
        def __init__(self):
            super().__init__()
            self.raw = nn.Parameter(torch.tensor(float(np.arctanh(0.5))))

        def forward(self, features, extra, u_prev=None):
            return self.raw.expand(features.shape[0], N_PARAMS)

    residual = CNNResidual(
        ConstantResidualActor(), alpha=0.25, amplitude_limit=0.10,
        local_gain_limit=0.25, collect_diagnostics=True)
    residual.reset(1)
    command_correction = residual.correction(
        np.full((1, N_PARAMS), 0.5), 0, np.zeros((1, N_PARAMS)))
    sample = residual.diagnostic_samples[0]

    assert np.allclose(sample['requested'], 0.05)
    assert np.allclose(sample['applied'], 0.05)
    assert np.allclose(sample['command_correction'], 0.0125)
    assert np.allclose(command_correction, 0.0125)


def test_registered_checkpoint_hash_and_safe_state_dict_load():
    report = _read_json(DEFAULT_AGGREGATE)
    history = _checkpoint_history(report)
    assert history
    stored_traces = [(row.get('architecture'), row.get('seed'), len(row['training_trace']))
                     for row in history if isinstance(row.get('training_trace'), list)]
    assert stored_traces, f'no run traces attached to eligible checkpoint rows: {len(history)} rows'
    checkpoint_path = history[0]['checkpoint_path']
    if not os.path.isfile(os.path.join(ROOT, checkpoint_path)):
        pytest.skip('checkpoint path is unavailable')

    actor = _load_actor(history[0])
    assert actor.actor is not None
    traces = list(_training_traces(report))
    assert traces
    assert all(point['update'] > 0 for trace in traces for point in trace['trace'])
    curve_rows = _training_curve_rows(report)
    curve_architectures = {row['architecture'] for row in curve_rows}
    assert curve_architectures == {'shared_mlp', 'light_residual_cnn'}
    assert not any(row['architecture'] == 'channel_cnn' for row in curve_rows)