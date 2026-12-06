import numpy as np
import pytest

import h4_baselines as B
import plant_fopdt as F


def test_fopdt_pid_respects_amplitude_slew_and_anti_windup():
    pid = B.FOPDTPID(kp=5.0, ki=1.0, kd=0.0, du_limit=0.1)
    pid.reset(2)
    y = np.ones((2, F.N_X))
    first = pid.act(y)
    second = pid.act(y)
    assert np.all(np.abs(first) <= 0.1)
    assert np.all(np.abs(second - first) <= 0.1)
    assert np.all(np.abs(second) <= 1.0)
    assert np.all(np.abs(pid.integral) <= pid.integral_limit)


def test_rls_pid_keeps_adaptation_bounded_and_is_deterministic():
    controller = B.FOPDTRLSAdaptivePID(scale_bounds=(0.5, 1.5))
    controller.reset(1)
    actions = []
    for tick in range(20):
        y = np.full((1, F.N_X), 0.2 if tick % 2 else 0.4)
        actions.append(controller.act(y, tick))
    assert np.isfinite(np.asarray(actions)).all()
    assert np.all((controller.gain_scale >= 0.5) & (controller.gain_scale <= 1.5))
    assert np.max(np.abs(np.diff(np.asarray(actions), axis=0))) <= 0.25 + 1e-12


def test_robust_mpc_uses_predeclared_ensemble_and_respects_command_limits():
    profiles = [F.sample_params(np.random.default_rng(seed), 1, level=0, split='development')
                for seed in (2, 3)]
    mpc = B.FOPDTRobustMPC(profiles, horizon=4, iterations=12, du_limit=0.15)
    mpc.reset(1)
    action = mpc.act(np.full((1, F.N_X), 0.5), 0)
    assert action.shape == (1, F.N_X)
    assert np.isfinite(action).all()
    assert np.all(np.abs(action) <= 0.15 + 1e-12)
    assert np.all(action > 0.0)


def test_cmaes_family_pid_tuning_is_reproducible_and_returns_bounded_gains():
    pytest.importorskip('cma')
    rng = np.random.default_rng(77)
    params = F.sample_params(rng, 2, level=0, split='train', adr_progress=0.2)
    disturbances = np.zeros((2, 12, F.N_X))
    disturbances[:, 4:, 0] = 0.3
    noise = np.zeros_like(disturbances)
    kwargs = {'seed': 55, 'max_iterations': 1, 'population_size': 4}
    first = B.tune_pid_cmaes(params, disturbances, noise, **kwargs)
    second = B.tune_pid_cmaes(params, disturbances, noise, **kwargs)
    for name in ('kp', 'ki', 'kd'):
        assert np.array_equal(getattr(first, name), getattr(second, name))
        assert np.isfinite(getattr(first, name)).all()
    assert first.evaluations == second.evaluations == 4
    assert np.isfinite(first.objective)


def test_unified_ode_pid_cmaes_has_a_short_cpu_smoke_path():
    pytest.importorskip('cma')
    import plant_equations as O

    result = B.tune_unified_ode_pid_cmaes(
        products=[O.BASE_PRODUCT], scenarios=('S4',), horizon=8,
        seed=9, max_iterations=1, population_size=4,
    )
    assert result.evaluations == 4
    assert np.isfinite(result.objective)
    assert all(np.isfinite(getattr(result, name)).all() for name in ('kp', 'ki', 'kd'))


def test_full_ode_h4_validation_uses_paired_seeds_and_no_holdout():
    pytest.importorskip('cma')
    from tools.benchmark_h4_ode_baselines import run_benchmark, sample_profiles

    first = sample_profiles(2, seed=811, strength=0.4)
    repeated = sample_profiles(2, seed=811, strength=0.4)
    assert [item['sha256'] for item in first] == [item['sha256'] for item in repeated]
    assert first[0]['sha256'] != sample_profiles(1, seed=812, strength=0.4)[0]['sha256']

    report = run_benchmark(
        n_development=1, n_validation=1, replicates=1, seed=813,
        cma_iterations=1, cma_population=4, pid_candidates=4,
        include_mpc=False, scenarios=('S4',))
    assert report['level'] == 2
    assert report['seed_blocks'] == {
        'development_profiles': 813,
        'expert_design': 64_000_000,
        'validation_profiles': 62_000_000,
        'validation_rollout_noise': 62_100_000,
    }
    assert len(report['development_profiles']) == len(report['validation_profiles']) == 1
    assert report['development_profiles'][0]['sha256'] != report['validation_profiles'][0]['sha256']
    assert {row['controller'] for row in report['rows']} == {
        'pid_shaft_fixed', 'pid_unified_cmaes', 'pid_retuned_matched', 'rls_pid'}
    assert len({row['seed'] for row in report['rows']}) == 1
    assert all(np.isfinite(row['IAE']) and np.isfinite(row['static']) for row in report['rows'])
    assert all('K_measured_raw_exit' in row and 'K_true_raw_exit' in row for row in report['rows'])
    assert any('no final/holdout API' in item for item in report['split_policy'].split('; '))


def test_full_ode_benchmark_runs_shaft_and_matched_mpc_references():
    pytest.importorskip('cma')
    from tools.benchmark_h4_ode_baselines import run_benchmark

    report = run_benchmark(
        n_development=1, n_validation=1, replicates=1, seed=820,
        cma_iterations=1, cma_population=4, pid_candidates=4,
        include_mpc=True, mpc_horizon=3, mpc_moves=2, scenarios=('S4',))
    assert report['level'] == 2
    assert {row['controller'] for row in report['rows']} == {
        'pid_shaft_fixed', 'pid_unified_cmaes', 'pid_retuned_matched', 'rls_pid',
        'mpc_robust_ensemble', 'mpc_matched_model'}
    assert len({row['seed'] for row in report['rows']}) == 1
    assert all(np.isfinite(row['IAE']) and np.isfinite(row['FA']) for row in report['rows'])
    assert all(row['max_abs_u'] <= 1.0 + 1e-12 for row in report['rows'])
    assert all(row['max_abs_du'] <= 0.25 + 1e-12 for row in report['rows'])
    assert report['tuning']['pid_unified_cmaes']['evaluations'] > 0


def test_h4_statistical_certificate_uses_profile_clusters_and_exact_bound():
    from tools.certify_statistical import certify_profile_records, clopper_pearson

    result = clopper_pearson(0, 300)
    assert result['one_sided_upper_bound'] == pytest.approx(1.0 - 0.05 ** (1.0 / 300), abs=1e-12)
    assert result['epsilon_upper'] == pytest.approx(0.009936, abs=1e-5)
    clustered = certify_profile_records([
        {'profile_id': 'a', 'failed': False},
        {'profile_id': 'a', 'failed': True},
        {'profile_id': 'b', 'failed': False},
        {'profile_id': 'excluded', 'failed': True, 'eligible': False},
    ])
    assert clustered['profiles'] == 2
    assert clustered['failures'] == 1
    with pytest.raises(ValueError):
        clopper_pearson(4, 3)


def test_h4_worst_case_search_is_bounded_to_development_family():
    pytest.importorskip('cma')
    from tools.worst_case_search import search_worst_case

    result = search_worst_case(level=0, seed=814, max_evaluations=4,
                               population_size=4, horizon=40)
    assert result['evaluations'] == result['evaluation_budget'] == 4
    assert result['protocol_status'].startswith('development-only')
    assert all(np.isfinite(row['score']) for row in result['history'])
    assert result['best']['score'] == max(row['score'] for row in result['history'])


def test_h4_autonomous_cnn_uses_measurements_history_and_bounded_increment():
    import torch

    from h4_policy import H4CNN, H4PolicyRunner

    torch.manual_seed(815)
    model = H4CNN(window=8, latent_dim=12, hidden=32, du_max=0.1)
    history = torch.zeros((3, 16, 8))
    privileged = torch.zeros((3, 12))
    output = model(history, privileged)
    assert output['mean'].shape == (3, 8)
    assert output['value'].shape == (3,)
    assert output['estimated_z'].shape == (3, 12)
    command = model.command(torch.ones((3, 8)), torch.zeros((3, 8)))
    assert torch.all(torch.abs(command) <= 0.1 + 1e-7)

    runner = H4PolicyRunner(model, device='cpu')
    runner.reset(2)
    first = runner.act(np.full((2, 8), 0.25), 0)
    second = runner.act(np.full((2, 8), 0.25), 1)
    assert first.shape == second.shape == (2, 8)
    assert np.isfinite(first).all() and np.isfinite(second).all()
    assert np.max(np.abs(second - first)) <= 0.1 + 1e-7


def test_h4_profile_signatures_are_finite_48_value_descriptors():
    import plant_equations as O
    from h4_policy import fopdt_profile_signature, ode_profile_signature

    fopdt = F.sample_params(np.random.default_rng(816), 3, level=1, split='development')
    physical = O.product_params(O.BASE_PRODUCT, 3)
    assert fopdt_profile_signature(fopdt).shape == (3, 48)
    assert ode_profile_signature(physical).shape == (3, 48)
    assert np.isfinite(fopdt_profile_signature(fopdt)).all()
    assert np.isfinite(ode_profile_signature(physical)).all()


def test_h4_three_phase_optimizer_freezes_expected_modules_and_roundtrips(tmp_path):
    import torch

    from h4_policy import H4CNN, build_h4_runner
    from h4_training import H4ThreePhaseTrainer

    torch.manual_seed(817)
    model = H4CNN(window=8, latent_dim=12, hidden=32, du_max=0.1)
    trainer = H4ThreePhaseTrainer(model, learning_rate=1e-3)
    history = torch.randn(6, 16, 8) * 0.05
    latent = torch.randn(6, 12) * 0.1
    with torch.no_grad():
        initial = model(history, latent)
        raw = torch.randn(6, 8) * 0.05
        old_log_prob = model.distribution(initial).log_prob(raw).sum(dim=1)
    batch = {
        'history': history,
        'privileged_z': latent,
        'expert_raw': torch.zeros(6, 8),
        'rollout_raw': raw,
        'old_log_prob': old_log_prob,
        'advantages': torch.linspace(-1.0, 1.0, 6),
        'returns': torch.zeros(6),
        'profile_ids': ['dev-a'] * 6,
    }

    phase_a = trainer.privileged_update(batch)
    assert np.isfinite(list(phase_a.values())).all()
    actor_before_dagger = model.actor[-1].weight.detach().clone()
    phase_b = trainer.adaptation_update(batch)
    assert np.isfinite(list(phase_b.values())).all()
    assert torch.equal(actor_before_dagger, model.actor[-1].weight)
    encoder_before_ppo = model.conv1.weight.detach().clone()
    phase_c = trainer.policy_update(batch)
    assert np.isfinite(list(phase_c.values())).all()
    assert torch.equal(encoder_before_ppo, model.conv1.weight)

    checkpoint = trainer.save_checkpoint(tmp_path / 'h4_candidate.pt', {'seed': 817, 'split': 'development-smoke'})
    runner = build_h4_runner(checkpoint, device='cpu')
    runner.reset(1)
    command = runner.act(np.zeros((1, 8)), 0)
    assert command.shape == (1, 8)
    assert np.isfinite(command).all()


def test_h4_adr_expands_only_after_three_successful_checks_per_level():
    from h4_curriculum import H4Curriculum

    curriculum = H4Curriculum()
    assert curriculum.sample_fopdt(np.random.default_rng(818), 2)['K'].shape == (2, 8)
    for _ in range(2):
        assert not curriculum.observe_validation(0.99, 1.0)['expanded']
    failed = curriculum.observe_validation(0.94, 1.0)
    assert not failed['expanded'] and failed['consecutive_successes'] == 0
    for _ in range(30):
        for _ in range(3):
            state = curriculum.observe_validation(0.99, 1.0)
        assert state['expanded']
    assert curriculum.state.adr_progress == 1.0
    assert curriculum.advance_level() == 1
    assert curriculum.state.adr_progress == 0.0
    with pytest.raises(RuntimeError):
        curriculum.advance_level()

    level_two = H4Curriculum(initial_level=2)
    params, names = level_two.sample_ode(np.random.default_rng(819), 3)
    assert len(names) == 3 and params['kc'].shape == (3, 2)
