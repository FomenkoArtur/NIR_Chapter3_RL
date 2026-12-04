import numpy as np
import pytest

from config import N_PARAMS, T_TOTAL
from hybrid_controller import PIDCNNResidual
from ode_regulators import PID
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
    _pid,
    aggregate_records,
    apply_amplitude_and_slew,
    calibrate_spc_reference,
    make_fresh_residual_actor,
    paired_comparisons,
    profile_fingerprint,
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
    assert set(registry) == {'train', 'validation', 'final', 'control'}
    names = [{profile['name'] for profile in registry[split].values()} for split in registry]
    assert all(not names[left].intersection(names[right])
               for left in range(len(names)) for right in range(left + 1, len(names)))
    assert 'deadtime_only_final_2' in registry['final']
    assert registry['final']['deadtime_only_final_2']['actuator_delay_ticks'] == 2
    assert all(profile['synthetic'] for profile in registry['final'].values())


def test_profile_fingerprint_changes_with_delay_and_is_repeatable():
    profile = stage4_profile_registry()['final']['deadtime_only_final_2']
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
    assert gap['eligible_positive_baseline_gap_pairs'] == 40
    assert gap['mean'] == pytest.approx(0.2)
    assert gap['ci95'][0] < gap['mean'] < gap['ci95'][1]
    assert comparison['control_noninferiority']['IAE']['margin'] is None
    assert comparison['control_noninferiority']['IAE']['status'].startswith('NOT_EVALUATED')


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
    assert comparison['gap_closure_hybrid_vs_retuned_pid']['mean'] is None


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
