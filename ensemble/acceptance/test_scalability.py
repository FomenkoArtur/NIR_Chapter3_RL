import numpy as np


def test_scalability_profiles_are_strictly_outside_training_envelope():
    import tools.evaluate_scalability as study
    from tools.scalability_profiles import stress_profiles, transfer_validation_profile

    profiles = study.evaluation_profiles()
    envelope = study.training_envelope()

    assert len(study.TRAIN_PRODUCTS) >= 2
    assert set(profiles) == {
        'base', 'product_flange', 'product_housing', 'product_axis', 'product_new',
        'ood_stiffness', 'ood_joint', 'stress_strong_slow',
    }
    for profile_name, keys in study.OOD_PROFILE_KEYS.items():
        profile = profiles[profile_name]
        for key in keys:
            low, high = envelope[key]
            values = np.asarray(profile[key])[0]
            assert np.all((values < low) | (values > high))

    challenge = profiles['stress_strong_slow']
    expected = stress_profiles()['strong_slow_actuators']
    assert all(np.array_equal(challenge[key], expected[key]) for key in challenge)
    for key in ('kx', 'kf', 'kv', 'kh', 'kag', 'Tth', 'Tf', 'TR', 'Tv', 'Tpl', 'Tag'):
        low, high = envelope[key]
        value = np.asarray(challenge[key])[0]
        assert np.all((value < low) | (value > high))

    validation = transfer_validation_profile()
    for key in ('kx', 'kf', 'kv', 'kh', 'kag', 'Tth', 'Tf', 'TR', 'Tv', 'Tpl', 'Tag'):
        low, high = envelope[key]
        value = np.asarray(validation[key])[0]
        assert np.all((value >= low) & (value <= high))


def test_pid_can_be_tuned_directly_for_an_arbitrary_product_parameter_set():
    import plant_equations as O
    from ode_regulators import tune_pid_for_params

    params = O.product_params(O.BASE_PRODUCT, 1)
    params['j'] *= 1.8
    first = tune_pid_for_params(params, n_cand=4, seed=123)
    second = tune_pid_for_params(params, n_cand=4, seed=123)

    assert first.kp.shape == first.ki.shape == first.kd.shape == (O.N_X,)
    assert np.isfinite(first.kp).all() and np.isfinite(first.ki).all() and np.isfinite(first.kd).all()
    assert np.array_equal(first.kp, second.kp)
    assert np.array_equal(first.ki, second.ki)
    assert np.array_equal(first.kd, second.kd)


def test_acceptance_response_mask_uses_the_held_out_parameters(monkeypatch):
    from types import SimpleNamespace

    import tools.validate_graphs as validator
    import plant_equations as O
    from config import N_PARAMS, T_TOTAL

    params = O.product_params(O.BASE_PRODUCT, 1)
    disturbance = np.zeros((1, T_TOTAL, N_PARAMS))
    captured = {}

    def fake_simulate(product, values, noise, P=None):
        captured['P'] = P
        return SimpleNamespace(Y_TRUE=np.zeros((1, T_TOTAL, N_PARAMS)))

    monkeypatch.setattr(validator.CL, 'simulate_batch', fake_simulate)
    mask, deviation = validator.respond_mask(disturbance, 'synthetic-ood', P=params)

    assert captured['P'] is params
    assert mask.shape == deviation.shape == (N_PARAMS,)


def test_scalability_iae_summary_excludes_quiet_s4():
    import tools.evaluate_scalability as study

    metrics = {'static': 0.0, 'Ts': 0.0, 'OS': 0.0, 'FA': 0.0, 'max_u': 0.0}
    rows = [
        {'profile': 'base', 'policy': 'pid_base', 'scenario': 'S1',
         'iae_true_normalized': 3.0, 'metrics': metrics, 'gate_passed': True,
         'saturation_fraction': 0.0},
        {'profile': 'base', 'policy': 'pid_base', 'scenario': 'S2',
         'iae_true_normalized': 6.0, 'metrics': metrics, 'gate_passed': True,
         'saturation_fraction': 0.0},
        {'profile': 'base', 'policy': 'pid_base', 'scenario': 'S4',
         'iae_true_normalized': 0.0, 'metrics': metrics, 'gate_passed': True,
         'saturation_fraction': 0.0},
    ]

    summary = study._summary(rows)

    pid_base = next(row for row in summary if row['policy'] == 'pid_base')
    assert pid_base['disturbed_iae_true_normalized_mean'] == 4.5


def test_scalability_summary_includes_all_common_baselines():
    import tools.evaluate_scalability as study

    policies = ('teacher', 'pid_base', 'pid_retuned', 'mpc_known_model', 'cnn_rl_zero_shot')
    metrics = {'static': 0.0, 'Ts': 0.0, 'OS': 0.0, 'FA': 0.0, 'max_u': 0.0}
    rows = [
        {'profile': 'base', 'policy': policy, 'scenario': 'S1',
         'iae_true_normalized': 1.0, 'metrics': metrics, 'gate_passed': True,
         'saturation_fraction': 0.0}
        for policy in policies
    ]

    summary = study._summary(rows)

    assert [row['policy'] for row in summary] == list(policies)


def test_scalability_pairing_rejects_mismatched_noise_or_missing_controller():
    import pytest

    import tools.evaluate_scalability as study

    rows = [
        {'profile': 'base', 'scenario': 'S1', 'seed': 7, 'policy': policy,
         'noise_sha256': 'shared'}
        for policy in study.POLICY_ORDER
    ]
    pairing = study._validate_pairing(rows)

    assert pairing == {'verified': True, 'paired_groups': 1,
                       'policies_per_group': len(study.POLICY_ORDER)}
    with pytest.raises(ValueError, match='Нарушена парность'):
        study._validate_pairing(rows[:-1])
    rows[-1]['noise_sha256'] = 'different'
    with pytest.raises(ValueError, match='Нарушена парность'):
        study._validate_pairing(rows)


def test_t_scenarios_are_descriptive_and_do_not_get_invented_acceptance_gates():
    import tools.evaluate_scalability as study
    import ode_scenarios as Sc
    import plant_equations as O
    from config import N_PARAMS, T_TOTAL

    disturbance = Sc.TESTS['T6'][1]
    noise = np.zeros((1, T_TOTAL, N_PARAMS))
    row = study._run_case(O.product_params(O.BASE_PRODUCT, 1), disturbance, noise,
                          None, 'base', 'T6', seed=9)

    assert set(study.TEST_SCENARIOS) == set(Sc.TESTS)
    assert row['scenario'] == 'T6'
    assert row['event_start_tick'] == 41
    assert row['gate_type'] == 'descriptive_only_no_official_threshold'
    assert row['gate_passed'] is None
    assert row['gate_checks'] == []


def test_scalability_teacher_uses_finite_sensor_only_commands():
    from config import N_PARAMS
    from tools.evaluate_scalability import TeacherRegulator

    teacher = TeacherRegulator()
    teacher.reset(1)
    commands = [teacher.act(np.full((1, N_PARAMS), 0.6), tick) for tick in range(4)]

    assert all(command.shape == (1, N_PARAMS) and np.isfinite(command).all() for command in commands)
    assert all(np.max(np.abs(command)) <= 1.0 for command in commands)


def test_scalability_report_extracts_validation_provenance_without_weights(monkeypatch):
    import tools.evaluate_scalability as study

    checkpoint = {
        'training_provenance': {'partition': 'train', 'data_sha256': 'train-hash'},
        'validation_provenance': {'partition': 'validation', 'data_sha256': 'val-hash'},
        'validation_selection': {'selected_epoch': 4, 'best_validation_loss': 0.02},
        'test_profiles_used_for_training_or_selection': False,
        'state_dict': {'must_not_be_returned': True},
    }
    monkeypatch.setattr(study.os.path, 'isfile', lambda _: True)
    monkeypatch.setattr(study.torch, 'load', lambda *args, **kwargs: checkpoint)

    provenance = study._checkpoint_provenance('candidate.pt')

    assert provenance['metadata_embedded']
    assert provenance['training_provenance']['partition'] == 'train'
    assert provenance['validation_provenance']['partition'] == 'validation'
    assert provenance['test_profiles_used_for_training_or_selection'] is False
    assert 'state_dict' not in provenance


def test_mpc_can_be_built_from_explicit_held_out_parameters():
    import plant_equations as O
    from ode_regulators import MPC

    params = O.product_params(O.BASE_PRODUCT, 1)
    params['j'] *= 1.4
    mpc = MPC(O.BASE_PRODUCT, Np=3, M=2, P=params)
    mpc.reset(1)
    command = mpc.act(np.full((1, O.N_X), 0.6), 0)

    assert command.shape == (1, O.N_X)
    assert np.isfinite(command).all()
    assert np.max(np.abs(command)) <= 1.0


def test_pid_stress_profiles_are_finite_positive_and_declared_without_cnn():
    import plant_equations as O
    from tools.scalability_profiles import STRESS_FACTORS, stress_profiles

    profiles = stress_profiles()

    assert set(profiles) == {'base', *STRESS_FACTORS}
    for name, params in profiles.items():
        assert all(np.isfinite(value).all() and (value > 0.0).all() for value in params.values())
        assert params['kc'].shape == O.product_params(O.BASE_PRODUCT, 1)['kc'].shape
    for name, factors in STRESS_FACTORS.items():
        profile = profiles[name]
        base = O.product_params(O.BASE_PRODUCT, 1)
        for key, factor in factors.items():
            assert np.allclose(profile[key], base[key] * factor)


def test_domain_randomization_accepts_parameter_specific_ranges():
    import plant_equations as O

    base = O.product_params(O.BASE_PRODUCT, 64)
    ranges = {'kx': (0.4, 1.8), 'Tth': (0.5, 1.7)}
    randomized = O.randomize(base, np.random.default_rng(20261210), ranges=ranges)

    for key, (low, high) in ranges.items():
        factor = randomized[key] / base[key]
        assert np.all(factor >= low)
        assert np.all(factor <= high)


def test_exact_acceptance_episodes_include_training_profile_variation(monkeypatch):
    import rl_env
    from config_rl import RL

    monkeypatch.setitem(RL['PPO'], 'ACCEPTANCE_FRACTION', 1.0)
    episodes = rl_env.sample_training_episodes(np.random.RandomState(20261211), 24)

    assert np.any(np.std(episodes['P']['kx'], axis=0) > 0.05)
    assert np.any(np.std(episodes['P']['Tth'], axis=0) > 0.05)


def test_one_ppo_iteration_smoke_uses_the_transfer_training_distribution(monkeypatch):
    import hw
    import rl_trainer
    from config_rl import RL

    monkeypatch.setattr(hw, 'envs_for', lambda device_type: 2 if device_type == 'cpu' else None)
    monkeypatch.setitem(RL['IMIT'], 'ENABLED', False)
    monkeypatch.setitem(RL['PPO'], 'EPOCHS', 1)
    model = rl_trainer.train_rl(
        train_hp={'LR': 1e-4, 'WEIGHT_DECAY': 1e-8, 'BATCH_SIZE': 32},
        seed=421, iters=1, validate=False, log=lambda _: None,
    )

    assert model is not None
    assert model.hp['use_u_prev'] is True


def test_pid_family_distillation_dataset_and_cnn_smoke():
    import tools.distill_pid_family as distillation

    x, u_prev, target, provenance = distillation.build_dataset(
        profile_count=1, candidates=4, seed=20261212)
    validation = distillation.build_dataset(
        profile_count=1, candidates=4, seed=40261212, split='validation')
    actor = distillation.train_actor(x, u_prev, target, epochs=1, batch_size=256,
                                    seed=20261213, log=lambda _: None)

    assert x.shape == ((3 + distillation.QUIET_REPLICATES) * (distillation.T_TOTAL - 1),
                       distillation.N_PARAMS,
                       distillation.WINDOW)
    assert u_prev.shape == target.shape == (len(x), distillation.N_PARAMS)
    assert np.isfinite(x).all() and np.isfinite(u_prev).all() and np.isfinite(target).all()
    assert provenance['stress_test_profile_used_for_training'] is False
    assert provenance['partition'] == 'train'
    assert provenance['profile_seed'] != validation[3]['profile_seed']
    assert provenance['parameter_sha256'] != validation[3]['parameter_sha256']
    assert provenance['data_sha256'] != validation[3]['data_sha256']
    assert validation[3]['partition'] == 'validation'
    assert validation[3]['test_profiles_used'] is False
    assert actor.hp['use_u_prev'] is True
    assert np.allclose(target[-(distillation.T_TOTAL - 1):], 0.0)


def test_pid_family_distillation_selects_epoch_by_validation_only():
    import tools.distill_pid_family as distillation

    rng = np.random.default_rng(20261213)
    x = rng.normal(0.0, 0.1, (16, distillation.N_PARAMS, distillation.WINDOW)).astype(np.float32)
    u_prev = np.zeros((16, distillation.N_PARAMS), dtype=np.float32)
    target = np.full((16, distillation.N_PARAMS), 0.001, dtype=np.float32)

    actor, selection = distillation.train_actor(
        x, u_prev, target, epochs=2, batch_size=8, seed=20261214,
        log=lambda _: None, validation_data=(x, u_prev, target), patience=2,
        return_report=True)

    assert actor.hp['use_u_prev'] is True
    assert selection['selection_split'] == 'validation'
    assert 1 <= selection['selected_epoch'] <= selection['epochs_run'] <= 2
    assert np.isfinite(selection['best_validation_loss'])
    assert selection['acceptance_or_test_metrics_used_for_selection'] is False


def test_pid_family_distillation_keeps_gradient_for_small_du():
    import torch

    import rl_core as R
    from config import N_PARAMS, WINDOW
    from config_rl import RL_ARCH
    from tools.distill_pid_family import predicted_increment

    actor = R.ActorCritic(RL_ARCH).actor
    features = torch.zeros((1, N_PARAMS, WINDOW), dtype=torch.float32)
    previous = torch.zeros((1, N_PARAMS), dtype=torch.float32)
    prediction = predicted_increment(actor, features, previous)
    target = torch.full_like(prediction, 0.002)
    loss = ((prediction - target) / 0.02).square().mean()
    loss.backward()

    total_gradient = sum(parameter.grad.abs().sum().item() for parameter in actor.parameters()
                         if parameter.grad is not None)
    assert np.isfinite(total_gradient)
    assert total_gradient > 0.0


