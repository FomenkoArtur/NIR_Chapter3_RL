import numpy as np
import pytest

import closed_loop as CL
import ode_scenarios as Sc
import plant_equations as O
from config import N_PARAMS, T_TOTAL
from hybrid_controller import PIDCNNResidual, RLSAdaptivePID, zero_initialize_residual_head
from ode_regulators import DB, PID
from plant_batch import y_from_n
from rl_core_ode import ActorCritic, ChannelNet, LightweightResidualCNN, SharedWindowMLP
from tools.checkpoint_provenance import build_manifest, write_manifest
from tools.scalability_profiles import stage4_profile_registry
from tools.stage4_hybrid_benchmark import (
    CALIBRATION_SEED,
    CNNResidual,
    DEFAULT_EVALUATION_REPLICATES,
    DESIGN_SEED,
    EVALUATION_SEED,
    DelayedActuator,
    HybridPID,
    _open_loop_k,
    _load_base_pid,
    _pid,
    aggregate_records,
    apply_amplitude_and_slew,
    calibrate_spc_reference,
    clustered_paired_comparisons,
    make_fresh_residual_actor,
    nominal_rls_reference,
    paired_comparisons,
    profile_fingerprint,
    run_benchmark,
)


class ZeroResidual:
    def reset(self, batch_size):
        self.batch_size = batch_size

    def correction(self, N, t, u_prev):
        return np.zeros_like(u_prev)


class LinearActor:
    """Small deterministic actor-shaped test double for the residual limiter."""

    def __init__(self, slope):
        self.slope = slope
        self.hp = {'window': 8}
        self.use_u_prev = False

    def cpu(self):
        return self

    def float(self):
        return self

    def eval(self):
        return self

    def actor(self, features, extra, previous=None):
        return self.slope * features[:, :, -1]


class ConstantController:
    def __init__(self, value):
        self.value = value

    def reset(self, batch_size):
        self.batch_size = batch_size

    def act(self, N, t=0):
        return np.full((len(N), N_PARAMS), self.value, dtype=float)


class AppliedRecorder(ConstantController):
    def reset(self, batch_size):
        super().reset(batch_size)
        self.observed_applied = []

    def observe_applied(self, command):
        self.observed_applied.append(np.asarray(command).copy())


def test_zero_residual_hybrid_is_bitwise_identical_to_pid():
    gains = {key: np.full(N_PARAMS, value) for key, value in
             (('kp', 0.7), ('ki', 0.04), ('kd', 0.01))}
    plain = PID(**gains, du_limit=0.25)
    hybrid = HybridPID(PID(**gains, du_limit=0.25), ZeroResidual())
    plain.reset(1)
    hybrid.reset(1)

    for tick in range(12):
        observation = np.full((1, N_PARAMS), 0.5 + 0.08 * np.sin(tick))
        np.testing.assert_array_equal(hybrid.act(observation, tick), plain.act(observation, tick))
    assert isinstance(hybrid, PIDCNNResidual)


def test_zero_and_retuned_oracle_residual_reproduce_their_pid_references():
    class RetunedPIDOracle:
        def __init__(self, base_pid, reference_pid):
            self.base_pid = base_pid
            self.reference_pid = reference_pid

        def reset(self, batch_size):
            self.reference_pid.reset(batch_size)

        def correction(self, observations, tick, previous):
            error = y_from_n(observations)
            active = np.abs(error) > DB
            proportional = np.where(
                active, self.base_pid.kp * error + self.base_pid.kd * (error - self.base_pid.e_prev), 0.0)
            base_request = np.clip(proportional + self.base_pid.I, -1.0, 1.0)
            reference_request = self.reference_pid.act(observations, tick)
            return reference_request - base_request

    profile = stage4_profile_registry()['development']['deadtime_only_final_2']
    disturbance = Sc.scenario('S1')
    noise = np.random.default_rng(8091).standard_normal((1, T_TOTAL, N_PARAMS))
    base_gains, _ = _load_base_pid()
    retuned_gains = {key: value * 1.15 for key, value in base_gains.items()}

    fixed_pid = _pid(base_gains)
    retuned_pid = _pid(retuned_gains)
    zero_hybrid = PIDCNNResidual(_pid(base_gains), ZeroResidual())
    oracle_base = _pid(base_gains)
    oracle_hybrid = PIDCNNResidual(oracle_base,
                                   RetunedPIDOracle(oracle_base, _pid(retuned_gains)))
    fixed_env = CL.simulate_batch(
        O.BASE_PRODUCT, disturbance, noise, DelayedActuator(fixed_pid, 2), P=profile['P'])
    zero_env = CL.simulate_batch(
        O.BASE_PRODUCT, disturbance, noise, DelayedActuator(zero_hybrid, 2), P=profile['P'])
    retuned_env = CL.simulate_batch(
        O.BASE_PRODUCT, disturbance, noise, DelayedActuator(retuned_pid, 2), P=profile['P'])
    oracle_env = CL.simulate_batch(
        O.BASE_PRODUCT, disturbance, noise, DelayedActuator(oracle_hybrid, 2), P=profile['P'])

    np.testing.assert_array_equal(zero_env.U, fixed_env.U)
    np.testing.assert_allclose(oracle_env.U, retuned_env.U, rtol=1e-14, atol=1e-14)
    fixed_iae = np.abs(fixed_env.Y_TRUE[:, 40:]).sum()
    retuned_iae = np.abs(retuned_env.Y_TRUE[:, 40:]).sum()
    oracle_iae = np.abs(oracle_env.Y_TRUE[:, 40:]).sum()
    assert abs(fixed_iae - retuned_iae) > 1e-8
    assert (fixed_iae - oracle_iae) / (fixed_iae - retuned_iae) == pytest.approx(1.0)


@pytest.mark.parametrize('arch, expected_type', [
    ({'variant': 'channel_cnn', 'c1': 16, 'c2': 16, 'c3': 16,
      'k1': 3, 'k2': 3, 'k3': 3, 'norm': 'none', 'pool': 4, 'skip': 4, 'fc': 32,
      'head': 'residual', 'use_u_prev': False}, ChannelNet),
    ({'variant': 'shared_mlp', 'hidden': 32, 'skip': 4, 'head': 'residual'}, SharedWindowMLP),
    ({'variant': 'light_residual_cnn', 'channels': 8, 'kernel': 3, 'hidden': 32,
      'skip': 4, 'head': 'residual'}, LightweightResidualCNN),
])
def test_all_residual_architectures_have_zero_output_at_initialization(arch, expected_type):
    import torch

    actor_critic = ActorCritic(arch, hybrid=True)
    assert isinstance(actor_critic.actor, expected_type)
    zero_initialize_residual_head(actor_critic.actor)
    x = torch.randn(4, N_PARAMS, 32)
    extra = torch.zeros(4, 0)
    out = actor_critic.actor(x, extra)
    assert torch.count_nonzero(out) == 0
    assert actor_critic.hybrid


def test_zero_residual_rlenv_matches_fixed_pid_after_same_slew_limiter():
    import torch

    import rl_env as E

    P = O.product_params(O.BASE_PRODUCT, 1)
    D = np.zeros((1, T_TOTAL, N_PARAMS))
    noise = np.random.default_rng(5501).standard_normal((1, T_TOTAL, N_PARAMS))
    episode = E.to_device(E._episode(P, D, np.zeros((1, N_PARAMS), bool), noise,
                                    np.ones(1), ['quiet']), torch.device('cpu'))
    hybrid_env = E.RLEnv(torch.device('cpu'), reward=False, hybrid=True)
    fixed_env = E.RLEnv(torch.device('cpu'), reward=False, hybrid=False)
    hybrid_env.reset(episode)
    fixed_env.reset(episode)
    fixed_pid = E.PIDBaseline()
    fixed_pid.reset(fixed_env)

    for tick in range(24):
        residual = torch.zeros((1, N_PARAMS), dtype=hybrid_env.dt)
        hybrid_env.step(residual)
        target = fixed_pid.act(fixed_env)
        previous = fixed_env.u_last
        applied = torch.clamp(previous + torch.clamp(target - previous, -1.0, 1.0), -1.0, 1.0)
        fixed_env.step(applied)
        torch.testing.assert_close(hybrid_env.u_last, fixed_env.u_last, rtol=0.0, atol=1e-12)
        torch.testing.assert_close(hybrid_env.N[:, tick + 1], fixed_env.N[:, tick + 1],
                                   rtol=0.0, atol=1e-12)


def test_cnn_residual_enforces_local_jacobian_and_amplitude_bounds():
    residual = CNNResidual(LinearActor(50.0), alpha=0.4,
                           amplitude_limit=0.02, local_gain_limit=0.25)
    residual.reset(2)

    correction = residual.correction(np.full((2, N_PARAMS), 0.51), 0, np.zeros((2, N_PARAMS)))

    assert np.max(np.abs(correction)) <= 0.02 + 1e-12
    assert np.all(residual.last_limited_local_gain <= 0.25 + 1e-6)
    assert np.all(residual.last_limited_local_gain > 0.24)


def test_fresh_residual_head_is_zero_and_hybrid_starts_exactly_at_pid():
    import torch
    import torch.nn as nn

    class TinyResidualActor(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc2 = nn.Linear(1, 1)
            self.lin = nn.Linear(1, 1, bias=False)
            self.use_u_prev = False
            self.hp = {'window': 8}

        def forward(self, features, extra, previous=None):
            b = features.shape[0]
            values = features[:, :, -1].reshape(-1, 1)
            return (self.fc2(values) + self.lin(values)).reshape(b, N_PARAMS)

    actor = TinyResidualActor()
    residual = CNNResidual(actor, initialize_output=True)
    gains = {key: np.full(N_PARAMS, value) for key, value in
             (('kp', 0.8), ('ki', 0.03), ('kd', 0.01))}
    plain = PID(**gains, du_limit=0.2)
    hybrid = HybridPID(PID(**gains, du_limit=0.2), residual)
    plain.reset(1)
    hybrid.reset(1)

    for tick in range(10):
        observation = np.full((1, N_PARAMS), 0.5 + 0.05 * np.sin(tick))
        np.testing.assert_array_equal(hybrid.act(observation, tick), plain.act(observation, tick))
    assert torch.count_nonzero(actor.fc2.weight) == 0
    assert torch.count_nonzero(actor.fc2.bias) == 0
    assert torch.count_nonzero(actor.lin.weight) == 0


def test_fresh_factory_zeros_the_production_actor_output_paths():
    import torch

    actor = make_fresh_residual_actor()
    features = torch.randn(2, N_PARAMS, 32)
    extra = torch.zeros((2, 0))

    assert torch.count_nonzero(actor.fc2.weight) == 0
    assert torch.count_nonzero(actor.fc2.bias) == 0
    assert torch.count_nonzero(actor.lin.weight) == 0
    with torch.no_grad():
        previous = torch.zeros((2, N_PARAMS))
        torch.testing.assert_close(actor(features, extra, previous),
                                    torch.zeros((2, N_PARAMS)), rtol=0.0, atol=0.0)


def test_hybrid_residual_rollout_is_seed_deterministic_and_actuator_bounded():
    gains = {key: np.full(N_PARAMS, value) for key, value in
             (('kp', 1.2), ('ki', 0.08), ('kd', 0.02))}

    def run():
        residual = CNNResidual(LinearActor(12.0), alpha=0.25,
                               amplitude_limit=0.1, local_gain_limit=0.25)
        hybrid = HybridPID(PID(**gains, du_limit=0.2), residual)
        actuator = DelayedActuator(hybrid, delay_ticks=2, amplitude_limit=0.8, du_limit=0.1)
        actuator.reset(1)
        rng = np.random.default_rng(8341)
        observations = np.clip(0.5 + 0.12 * rng.standard_normal((10, 1, N_PARAMS)), 1e-4, 1 - 1e-4)
        output = np.stack([actuator.act(observations[tick], tick) for tick in range(len(observations))])
        return output, residual.last_limited_local_gain.copy()

    first, first_gain = run()
    second, second_gain = run()

    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first_gain, second_gain)
    assert np.max(np.abs(first)) <= 0.8
    assert np.max(np.abs(np.diff(first, axis=0))) <= 0.1 + 1e-12
    assert np.max(first_gain) <= 0.25 + 1e-6


def test_pid_adapter_accepts_tuner_pid_instance_and_gain_mapping():
    gains = {key: np.full(N_PARAMS, value) for key, value in
             (('kp', 0.7), ('ki', 0.04), ('kd', 0.01))}

    from_mapping = _pid(gains)
    from_pid = _pid(PID(**gains))

    for key in gains:
        np.testing.assert_array_equal(getattr(from_mapping, key), getattr(from_pid, key))
    assert from_pid.du_limit == from_mapping.du_limit


def test_common_actuator_enforces_amplitude_and_slew_limits():
    previous = np.zeros((2, N_PARAMS))
    requested = np.full_like(previous, 3.0)
    applied = apply_amplitude_and_slew(requested, previous, amplitude_limit=0.8, du_limit=0.2)

    assert np.max(np.abs(applied)) <= 0.8
    assert np.max(np.abs(applied - previous)) <= 0.2
    np.testing.assert_allclose(applied, 0.2)


def test_delayed_actuator_is_deterministic_and_respects_limits():
    def run():
        actuator = DelayedActuator(ConstantController(4.0), delay_ticks=2,
                                   amplitude_limit=0.75, du_limit=0.15)
        actuator.reset(1)
        commands = [actuator.act(np.full((1, N_PARAMS), 0.5), tick)
                    for tick in range(6)]
        return np.stack(commands)

    first, second = run(), run()
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first[:2], np.zeros((2, 1, N_PARAMS)))
    assert np.max(np.abs(first)) <= 0.75
    assert np.max(np.abs(np.diff(first, axis=0))) <= 0.15 + 1e-12


def test_stage4_registry_keeps_train_validation_final_and_control_disjoint():
    registry = stage4_profile_registry()
    assert set(registry) == {'train', 'validation', 'development', 'final', 'control'}
    names = [{profile['name'] for profile in registry[split].values()} for split in registry]
    assert all(not names[left].intersection(names[right])
               for left in range(len(names)) for right in range(left + 1, len(names)))
    assert 'deadtime_only_final_2' in registry['development']
    assert registry['development']['deadtime_only_final_2']['actuator_delay_ticks'] == 2
    assert all(profile['synthetic'] for profile in registry['final'].values())
    assert len(registry['train']) == 8
    assert len(registry['validation']) == 72
    validation_control = [profile for profile in registry['validation'].values()
                          if profile.get('validation_role') == 'control_candidate']
    validation_extrapolation = [profile for profile in registry['validation'].values()
                                if profile.get('validation_role') is None]
    assert len(validation_control) == 64
    assert len(validation_extrapolation) == 8
    assert len(registry['final']) == 24
    assert len(registry['control']) == 133
    assert {profile['mechanism'] for profile in registry['final'].values()} == {
        'actuator_deadtime', 'strong_cross_coupling', 'high_actuator_authority'}
    fingerprints = [profile_fingerprint(profile) for profile in registry['final'].values()]
    assert len(fingerprints) == len(set(fingerprints))
    assert all(profile.get('control_screening_required') for profile in registry['control'].values())
    development_fingerprints = {profile_fingerprint(profile)
                                for profile in registry['development'].values()}
    assert not set(fingerprints).intersection(development_fingerprints)
    train_factors = [np.asarray(value) for item in registry['train'].values()
                     for value in item['multipliers'].values()]
    validation_factors = [np.asarray(value) for item in validation_extrapolation
                          for value in item['multipliers'].values()]
    control_validation_factors = [np.asarray(value) for item in validation_control
                                  for value in item['multipliers'].values()]
    assert all(np.all((value >= 0.4) & (value <= 1.8)) for value in train_factors)
    assert all(np.all((value >= 1.8) & (value <= 2.2)) for value in validation_factors)
    assert all(np.all((value >= 0.9) & (value <= 1.1)) for value in control_validation_factors)


def test_profile_fingerprint_changes_with_delay_and_is_repeatable():
    profile = stage4_profile_registry()['development']['deadtime_only_final_2']
    fingerprint = profile_fingerprint(profile)
    assert fingerprint == profile_fingerprint(profile)
    changed = dict(profile, actuator_delay_ticks=profile['actuator_delay_ticks'] + 1)
    assert fingerprint != profile_fingerprint(changed)


def test_spc_calibration_uses_disjoint_seed_blocks_and_calibrates_lambda():
    profile = stage4_profile_registry()['control']['control_Вал Ø32, сталь 45']
    reference = calibrate_spc_reference(profile, episodes=100, seed=CALIBRATION_SEED,
                                        design_episodes=2, design_seed=DESIGN_SEED)
    summary = reference.calibration

    assert reference.lam in (0.05, 0.1, 0.2, 0.3)
    assert summary['mean_sigma_reference_seed'] != summary['limit_calibration_seed']
    assert summary['lambda_design_seed'] == DESIGN_SEED
    assert summary['wilson_ucb95'] <= summary['target_event_fraction']
    assert T_TOTAL == len(reference.mean) == len(reference.sigma)


def test_summary_aggregates_raw_k_and_ewma_at_episode_level():
    rows = []
    for replicate, excursion in enumerate((True, False, True)):
        rows.append({
            'status': 'evaluated', 'split': 'final', 'profile': 'delay', 'profile_sha256': 'abc',
            'scenario': 'S4', 'controller': 'pid', 'replicate': replicate,
            **{metric: 1.0 for metric in ('IAE', 'static', 'static_K', 'static_ch', 'Ts', 'OS', 'FA', 'max_u',
                                          'true_K_max_abs_error', 'measured_K_max_abs_error')},
            'official_absolute_gate': True,
            'SPC': {'raw_k_any_outside_band': excursion, 'ewma_signal': False,
                    'ewma_recovered_and_stayed_in_control': False},
        })

    summary, = aggregate_records(rows)
    assert summary['raw_k_excursion_episodes'] == 2
    assert summary['raw_k_excursion_fraction'] == pytest.approx(2 / 3)
    assert 0.0 < summary['raw_k_wilson_ucb95'] <= 1.0
    assert summary['official_absolute_gate_pass_fraction'] == 1.0


def test_paired_statistics_report_ci_gap_closure_and_unapproved_noninferiority():
    records = []
    for replicate in range(DEFAULT_EVALUATION_REPLICATES):
        fixed_iae = 10.0 + replicate * 0.1
        retuned_iae = 5.0 + replicate * 0.05
        hybrid_iae = 9.0 + replicate * 0.09
        for controller, iae in (('pid_shaft_fixed', fixed_iae),
                                ('pid_profile_retuned', retuned_iae),
                                ('pid_shaft_cnn_residual', hybrid_iae)):
            records.append({
                'split': 'control', 'profile': 'control_shaft', 'profile_sha256': 'fingerprint',
                'scenario': 'S1', 'replicate': replicate, 'seed': 8300000 + replicate,
                'controller': controller, 'status': 'evaluated', 'IAE': iae,
                'static': iae / 100.0, 'Ts': iae, 'OS': iae / 10.0, 'FA': iae / 1000.0,
            })

    comparison, = paired_comparisons(records)

    assert comparison['paired_replicates'] == 40
    assert comparison['inference_sample_adequate']
    difference = comparison['paired_differences_hybrid_minus_fixed_pid']['IAE']
    assert difference['n'] == 40
    assert difference['mean'] == pytest.approx(-1.195)
    assert difference['ci95'][0] < difference['mean'] < difference['ci95'][1]
    gap = comparison['gap_closure_hybrid_vs_retuned_pid']
    assert gap['eligible_baseline_gap_profile']
    assert gap['estimate'] == pytest.approx(0.2)
    assert gap['ci95'] == [None, None]
    assert comparison['control_noninferiority']['status'] == 'DESCRIPTIVE_ONLY_USE_CLUSTERED_BOOTSTRAP_FOR_H1'


def test_paired_statistics_require_matching_seed_and_mark_small_sample():
    records = []
    for replicate in range(5):
        for controller, seed in (('pid_shaft_fixed', 100 + replicate),
                                 ('pid_shaft_cnn_residual', 200 + replicate)):
            records.append({
                'split': 'final', 'profile': 'delay', 'profile_sha256': 'fp', 'scenario': 'S1',
                'replicate': replicate, 'seed': seed, 'controller': controller, 'status': 'evaluated',
                **{metric: 1.0 for metric in ('IAE', 'static', 'Ts', 'OS', 'FA')},
            })

    comparison, = paired_comparisons(records)

    assert comparison['paired_replicates'] == 0
    assert not comparison['inference_sample_adequate']
    assert comparison['gap_closure_hybrid_vs_retuned_pid']['estimate'] is None


def test_cluster_bootstrap_counts_profiles_as_independent_units_and_compares_rls_pid():
    records = []
    for profile_index in range(8):
        profile_scale = 1.0 + profile_index * 0.05
        for replicate in range(40):
            fixed_iae = 10.0 * profile_scale + replicate * 0.01
            for controller, iae in (
                    ('pid_shaft_fixed', fixed_iae),
                    ('pid_profile_retuned', fixed_iae * 0.5),
                    ('pid_shaft_rls_adaptive', fixed_iae * 0.9),
                    ('pid_shaft_cnn_residual', fixed_iae * 0.8)):
                records.append({
                    'split': 'control', 'profile': f'control_{profile_index}',
                    'profile_sha256': f'fp_{profile_index}', 'scenario': 'S1',
                    'replicate': replicate, 'seed': 900_000 + profile_index * 100 + replicate,
                    'controller': controller, 'status': 'evaluated', 'IAE': iae,
                    'static': iae / 100.0, 'Ts': iae, 'OS': iae / 10.0, 'FA': iae / 1000.0,
                })

    result = clustered_paired_comparisons(records, bootstrap_replicates=200, seed=17)
    assert len(result) == 2
    rls = next(row for row in result if row['candidate_controller'] == 'pid_shaft_rls_adaptive')
    cnn = next(row for row in result if row['candidate_controller'] == 'pid_shaft_cnn_residual')
    assert rls['profile_clusters'] == 8 and rls['cluster_inference_adequate']
    assert rls['IAE_ratio_candidate_over_fixed_pid']['estimate'] == pytest.approx(0.9)
    assert cnn['IAE_ratio_candidate_over_fixed_pid']['estimate'] == pytest.approx(0.8)
    assert cnn['gap_closure_candidate_vs_retuned_pid']['estimate'] == pytest.approx(0.4, rel=1e-3)
    assert cnn['gap_closure_candidate_vs_retuned_pid']['baseline_eligible_profiles'] == 8
    assert cnn['control_noninferiority']['status'] == 'NONINFERIOR'
    assert cnn['control_noninferiority']['confirmation_status'].endswith('PENDING')


def test_rls_pid_starts_at_base_and_learns_bounded_effectiveness_scale():
    reference = np.tile(np.array([[0.8, -0.1]]), (N_PARAMS, 1))
    pid = PID(kp=np.full(N_PARAMS, 0.4), ki=np.full(N_PARAMS, 0.01), kd=np.zeros(N_PARAMS))
    adaptive = RLSAdaptivePID(pid, reference, forgetting_factor=0.99,
                              scale_bounds=(0.5, 2.0), adaptation_deadband=0.05,
                              excitation_min=0.02)
    adaptive.reset(1)
    assert np.all(adaptive.gain_scale == 1.0)
    error = np.full((1, N_PARAMS), 0.4)
    rng = np.random.default_rng(42)
    applied = np.zeros((1, N_PARAMS))
    for _ in range(240):
        applied = rng.choice((-0.3, 0.3), size=(1, N_PARAMS))
        next_error = 0.8 * error - 0.2 * applied
        adaptive.previous_error = error.copy()
        adaptive.applied = applied.copy()
        adaptive._update_model(next_error)
        error = next_error
    np.testing.assert_allclose(adaptive.theta[0, :, 1], -0.2, atol=0.015)
    assert np.all(adaptive.gain_scale >= 0.5)
    assert np.all(adaptive.gain_scale <= 2.0)
    assert np.allclose(adaptive.gain_scale, 0.5, atol=0.05)


def test_rls_reference_is_repeatable_and_final_split_is_locked():
    import plant_equations as O

    params = O.product_params(O.BASE_PRODUCT, 1)
    first = nominal_rls_reference(params, seed=123, samples=64)
    second = nominal_rls_reference(params, seed=123, samples=64)
    np.testing.assert_array_equal(first, second)
    assert first.shape == (N_PARAMS, 2)
    assert np.isfinite(first).all()
    assert np.all(np.abs(first[:, 1]) > 1e-12)
    with pytest.raises(ValueError, match='final holdout is locked'):
        run_benchmark(splits=('final',))
    with pytest.raises(ValueError, match='frozen, provenance-tracked residual actor'):
        run_benchmark(splits=('final',), allow_final=True)
    with pytest.raises(ValueError, match='control outcome set is locked'):
        run_benchmark(splits=('control',), weights_path='checkpoint.pt')


def test_delayed_actuator_reports_command_after_delay_and_slew_to_rls_controller():
    controller = AppliedRecorder(5.0)
    actuator = DelayedActuator(controller, delay_ticks=1, amplitude_limit=0.8, du_limit=0.2)
    actuator.reset(1)
    outputs = [actuator.act(np.full((1, N_PARAMS), 0.5), tick) for tick in range(4)]
    assert len(controller.observed_applied) == 4
    np.testing.assert_array_equal(controller.observed_applied[-1], outputs[-1])
    assert np.max(np.abs(np.diff(np.stack(outputs), axis=0))) <= 0.2 + 1e-12


def test_checkpoint_inventory_hashes_without_claiming_unknown_provenance(tmp_path):
    import hashlib
    import json

    (tmp_path / 'controller_rl.pt').write_bytes(b'legacy-checkpoint')
    (tmp_path / 'tuned').mkdir()
    (tmp_path / 'tuned' / 'controller_rl.pt').write_bytes(b'tuned-checkpoint')
    (tmp_path / '.git').mkdir()
    (tmp_path / '.git' / 'ignored.pt').write_bytes(b'not-a-project-checkpoint')
    (tmp_path / 'config_rl_ode.py').write_text('RL = {}\n', encoding='utf-8')

    manifest = build_manifest(tmp_path)
    output, written = write_manifest(tmp_path, 'diagnostics/checkpoint_provenance.json')
    rows = {row['path']: row for row in manifest['checkpoints']}

    assert manifest['checkpoint_count'] == 2
    assert set(rows) == {'controller_rl.pt', 'tuned/controller_rl.pt'}
    assert rows['controller_rl.pt']['sha256'] == hashlib.sha256(b'legacy-checkpoint').hexdigest()
    assert rows['controller_rl.pt']['training_configuration'] is None
    assert rows['controller_rl.pt']['random_seeds'] is None
    assert rows['controller_rl.pt']['provenance_status'] == 'UNVERIFIED_LEGACY_ARTIFACT'
    assert not manifest['deserialization_performed']
    assert written['checkpoint_count'] == 2
    assert json.loads(output.read_text(encoding='utf-8'))['checkpoint_count'] == 2


def test_open_loop_spc_input_advances_the_physical_plant():
    profile = stage4_profile_registry()['control']['control_Вал Ø32, сталь 45']
    quiet = _open_loop_k(profile, 'S4', episodes=2, seed=EVALUATION_SEED)
    disturbed = _open_loop_k(profile, 'S1', episodes=2, seed=EVALUATION_SEED)

    assert quiet.shape == disturbed.shape == (2, T_TOTAL)
    assert np.isfinite(quiet).all() and np.isfinite(disturbed).all()
    assert not np.array_equal(quiet, disturbed)
