import json

import numpy as np
import pytest
import torch

import tools.train_stage4_residual_a3 as a3


def test_a3_attempt_seeds_are_fresh_and_budget_is_two():
    assert a3.A3_SEEDS == (9_200_003, 9_200_004)
    assert len(set(a3.A3_SEEDS)) == 2
    assert not set(a3.A3_SEEDS) & {9_200_001, 9_200_002}


def test_frozen_protocol_documents_exact_runner_and_validation_hashes():
    with open(a3.A3_PROTOCOL, encoding='utf-8') as stream:
        protocol = stream.read()

    assert f'**A3_RUNNER_SHA256:** {a3.sha256_file(a3.A3_SOURCE)}' in protocol
    assert f'**A2_VALIDATION_SCREEN_SHA256:** {a3.sha256_file(a3.a2.A2_VALIDATION_SCREEN)}' in protocol


def test_runtime_memory_telemetry_has_current_and_peak_rss():
    memory = a3._memory_bytes()

    assert memory['rss_bytes'] > 0
    assert memory['peak_rss_bytes'] >= memory['rss_bytes']
    assert memory['source'] != 'unavailable'


def test_atomic_json_write_replaces_complete_file(tmp_path):
    path = tmp_path / 'progress.json'
    a3.atomic_write_json(path, {'epoch': np.int64(1), 'ok': np.bool_(True)})
    a3.atomic_write_json(path, {'epoch': 2, 'values': np.array([1.0, 2.0])})

    assert json.loads(path.read_text(encoding='utf-8')) == {'epoch': 2, 'values': [1.0, 2.0]}
    assert list(tmp_path.iterdir()) == [path]


def test_atomic_torch_save_preserves_previous_checkpoint_on_replace_error(tmp_path, monkeypatch):
    path = tmp_path / 'resume.pt'
    path.write_bytes(b'previous-good-checkpoint')

    def fail_replace(*_args, **_kwargs):
        raise OSError('simulated interrupted replace')

    monkeypatch.setattr(a3.os, 'replace', fail_replace)
    with pytest.raises(OSError, match='simulated interrupted replace'):
        a3.atomic_torch_save(path, {'epoch': 2})

    assert path.read_bytes() == b'previous-good-checkpoint'
    assert list(tmp_path.iterdir()) == [path]


def test_resume_round_trip_restores_model_optimizer_and_update(tmp_path):
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss = model(torch.ones((2, 2))).sum()
    loss.backward()
    optimizer.step()
    protocol = {
        'protocol_commit': 'a' * 40,
        'protocol_sha256': 'b' * 64,
        'runner_sha256': 'c' * 64,
        'validation_screen_sha256': 'd' * 64,
    }
    path = tmp_path / 'resume.pt'
    a3._save_resume(path, model, optimizer, 9_200_003, 1, 1, [{'epoch': 1}],
                    2.5, protocol, 'e' * 64, {'smoke_only': True}, None)

    resumed = torch.nn.Linear(2, 1)
    resumed_optimizer = torch.optim.Adam(resumed.parameters(), lr=1e-3)
    checkpoint = a3._load_resume(path, resumed, resumed_optimizer, 9_200_003, 1,
                                 protocol, 'e' * 64)

    assert checkpoint['completed_epoch'] == 1
    assert checkpoint['history'] == [{'epoch': 1}]
    assert all(torch.equal(model.state_dict()[key], resumed.state_dict()[key])
               for key in model.state_dict())
    assert resumed_optimizer.state_dict()['state']


def test_best_validation_checkpoint_uses_only_qualified_maximum(tmp_path):
    model = torch.nn.Linear(2, 1)
    protocol = {
        'protocol_commit': 'a' * 40,
        'protocol_sha256': 'b' * 64,
        'runner_sha256': 'c' * 64,
        'validation_screen_sha256': 'd' * 64,
    }
    path = tmp_path / 'best.pt'
    passed = {'combined_validation_pass': True,
              'h2': {'median_gap_closure_S1_S3': 0.4}}
    first = a3._update_best_candidate(path, model, passed, 9_200_003, 1, 3, protocol)
    lower = {'combined_validation_pass': True,
             'h2': {'median_gap_closure_S1_S3': 0.3}}
    retained = a3._update_best_candidate(path, model, lower, 9_200_003, 1, 4, protocol)
    rejected = a3._update_best_candidate(
        path, model, {'combined_validation_pass': False,
                      'h2': {'median_gap_closure_S1_S3': 0.9}},
        9_200_003, 1, 5, protocol)

    assert first['epoch'] == retained['epoch'] == 3
    assert first['selection_score'] == retained['selection_score'] == 0.4
    assert rejected is None
    assert torch.load(path, map_location='cpu', weights_only=True)['epoch'] == 3


def test_holdout_opening_rejects_candidate_without_validation_pass(tmp_path, monkeypatch):
    candidate_path = tmp_path / 'candidate.pt'
    marker_path = tmp_path / 'opened.json'
    report_path = tmp_path / 'report.json'
    torch.save({'protocol_sha256': 'f' * 64,
                'validation': {'combined_validation_pass': False}}, candidate_path)
    monkeypatch.setattr(a3, 'A3_CANDIDATE', str(candidate_path))
    monkeypatch.setattr(a3, 'A3_HOLDOUT_MARKER', str(marker_path))
    monkeypatch.setattr(a3, 'A3_HOLDOUT_REPORT', str(report_path))

    with pytest.raises(ValueError, match='passing validation and stability'):
        a3._open_holdouts_once({'sha256': a3.sha256_file(candidate_path)},
                               {'protocol_sha256': 'f' * 64})

    assert not marker_path.exists()
    assert not report_path.exists()