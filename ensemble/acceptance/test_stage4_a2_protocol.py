import numpy as np
import pytest
import subprocess

import tools.train_stage4_residual_a2 as a2


def _validation_fixture(profile_count=8):
    groups, baseline, evaluations = [], {}, {}
    for profile_index in range(profile_count):
        profile = {'name': f'validation-{profile_index}'}
        for scenario in a2.ACTIVE_SCENARIOS:
            seeds = [1000 + profile_index * 10, 1001 + profile_index * 10]
            groups.append({'profile': profile, 'scenario': scenario, 'seeds': seeds})
            evaluations[(profile['name'], scenario)] = {'IAE': np.array([7.0, 7.0])}
            for replicate, seed in enumerate(seeds):
                baseline[(profile['name'], scenario, replicate, seed, 'pid_shaft_fixed')] = {'IAE': 10.0}
                baseline[(profile['name'], scenario, replicate, seed, 'pid_profile_retuned')] = {'IAE': 5.0}
    return evaluations, groups, baseline


def test_a2_h2_uses_cluster_bootstrap_ratio_of_means_and_requires_profile_support(monkeypatch):
    monkeypatch.setattr(a2, 'BOOTSTRAP_REPLICATES', 250)
    evaluations, groups, baseline = _validation_fixture()
    result = a2._h2_metrics(evaluations, groups, baseline, seed=123)
    assert result['H2_pass']
    assert result['median_gap_closure_S1_S3'] == pytest.approx(0.6)
    assert result['enough_eligible_profiles_per_family']
    assert all(result['by_scenario'][scenario]['eligible_profile_count'] == 8
               for scenario in a2.ACTIVE_SCENARIOS)
    assert result['median_gap_closure_ci95_family_stratified'] == pytest.approx([0.6, 0.6])


def test_a2_h2_rejects_insufficient_pid_only_eligible_profile_clusters(monkeypatch):
    monkeypatch.setattr(a2, 'BOOTSTRAP_REPLICATES', 100)
    evaluations, groups, baseline = _validation_fixture(profile_count=7)
    result = a2._h2_metrics(evaluations, groups, baseline, seed=456)
    assert not result['H2_pass']
    assert not result['enough_eligible_profiles_per_family']


def test_a2_seed_blocks_are_disjoint_and_train_budget_is_predeclared():
    from tools.prepare_stage4_a2_validation import A2_RETUNE_SEED, A2_SCREEN_SEED
    from tools.scalability_profiles import A2_VALIDATION_PROFILE_SEED

    assert len(set(a2.A2_CONSUMED_RUN_SEEDS + a2.A2_RUN_SEEDS)) == 2
    assert a2.A2_CONSUMED_RUN_SEEDS == (9_200_001,)
    assert a2.A2_RUN_SEEDS == (9_200_002,)
    assert a2.RUNS_MAX == 1
    seed_blocks = (A2_RETUNE_SEED, A2_SCREEN_SEED, a2.A2_TRAIN_NOISE_SEED,
                   A2_VALIDATION_PROFILE_SEED)
    assert len(set(seed_blocks)) == len(seed_blocks)
    assert not set(a2.A2_RUN_SEEDS) & set(seed_blocks)
    assert a2.A2_PPO_UPDATES == 20
    assert a2.A2_EVALUATION_EVERY == 5
    assert a2.A2_IMITATION_EPOCHS == 20
    assert a2.A2_VALIDATION_REPLICATES == 40


def test_protocol_code_commit_field_is_machine_readable_and_exact():
    code = '7e0400cc15dad27efb9263f8183447dd2175cd45'
    assert a2._protocol_code_commit(f'CODE_COMMIT: {code}') == code
    with pytest.raises(RuntimeError, match='CODE_COMMIT'):
        a2._protocol_code_commit(f'**CODE_COMMIT:** {code}')


def test_frozen_a2_protocol_is_bound_to_tagged_code_and_pid_screen():
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=a2.ROOT, text=True).strip()
    tag_target = subprocess.check_output(['git', 'rev-parse', 'prereg-A2'], cwd=a2.ROOT, text=True).strip()
    if head != tag_target:
        with pytest.raises(RuntimeError, match='prereg-A2 tag'):
            a2._load_frozen_protocol(head)
        return

    protocol, screen, code_commit, actual_protocol_commit = a2._load_frozen_protocol(head)
    assert actual_protocol_commit == head
    assert code_commit in protocol
    assert screen['cnn_weights_loaded'] is False
    assert screen['cnn_outcomes_evaluated'] is False
    assert 'VALIDATION_SCREEN_SHA256:' in protocol