#!/usr/bin/env python3
"""Reproducibly compare zero-shot CNN/RL transfer with frozen and retuned PID."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import torch

import closed_loop as CL
import ode_regulators as Regulators
import ode_scenarios as Sc
import plant_equations as O
import teacher as Teacher
from config import N_PARAMS, T_START, T_TOTAL, WINDOW
from plant_batch import S_MIN
from config_rl import RL as RL_CONFIG
from tools.scalability_profiles import stress_profiles
from tools import validate_graphs as Validator

TRAIN_PRODUCTS = tuple(name for name in O.PRODUCTS if name != O.NEW_PRODUCT)
OOD_PROFILE_KEYS = {
    'ood_stiffness': ('j',),
    'ood_joint': ('kc', 'j', 'kw', 'kx', 'Cp', 'Tth'),
}
EVAL_SCENARIOS = ('S1', 'S2', 'S3', 'S4')
TEST_SCENARIOS = tuple(Sc.test_names())
DEFAULT_SEEDS = (20261206, 20261207, 20261208)
DEFAULT_OUTPUT = os.path.join(ROOT, 'diagnostics', 'scalability_results.json')
POLICY_ORDER = ('teacher', 'pid_base', 'pid_retuned', 'mpc_known_model', 'cnn_rl_zero_shot')
PRODUCT_PROFILE_NAMES = {
    'Фланец Ø80, сталь 40Х': 'product_flange',
    'Корпус, сталь 20': 'product_housing',
    'Ось Ø60, сталь 45': 'product_axis',
    'Вал Ø40, сталь 40Х (новая)': 'product_new',
}


class TeacherRegulator:
    """Fixed configured teacher, evaluated through the same sensor-only interface as the CNN."""

    need_pid = False

    def __init__(self):
        cfg = RL_CONFIG['TEACHER']
        self.gains = {key: np.asarray(cfg[key], dtype=float) for key in ('kp0', 'kp1', 'ki')}
        self.cfg = cfg
        self.deadzone = float(RL_CONFIG['HEAD']['DEADZONE_DU'])

    def reset(self, B):
        self.hist = np.zeros((B, T_TOTAL, N_PARAMS), dtype=np.float32)
        self.u = np.zeros((B, N_PARAMS), dtype=float)

    def act(self, N, t=0):
        self.hist[:, t] = N
        idx = np.maximum(np.arange(t - WINDOW + 1, t + 1), 0)
        w = (self.hist[:, idx].transpose(0, 2, 1) - 0.5) * 2.0
        cfg = self.cfg
        du = Teacher.teacher_du(
            w, self.gains, 0.9 * RL_CONFIG['HEAD']['DU_MAX'], u_prev=self.u,
            error_deadband=cfg['E_DEADBAND'], error_window=cfg['E_DEADBAND_WINDOW'],
            unwind_gain=cfg['UNWIND_GAIN'], unwind_error_min=cfg['UNWIND_ERROR_MIN'],
            polarity=cfg['POLARITY'], error_direction=cfg['ERROR_DIRECTION'],
            error_release_scale=cfg['ERROR_RELEASE_SCALE'],
            persistence_window=cfg['PERSISTENCE_WINDOW'],
            derivative_scale=cfg['DERIVATIVE_SCALE'],
            release_persistence_window=cfg['RELEASE_PERSISTENCE_WINDOW'],
            release_deadband=cfg['RELEASE_DEADBAND'],
            fast_persistence_window=cfg['FAST_PERSISTENCE_WINDOW'],
            fast_error_threshold=cfg['FAST_ERROR_THRESHOLD'],
            fast_trend_window=cfg['FAST_TREND_WINDOW'],
            fast_trend_threshold=cfg['FAST_TREND_THRESHOLD'],
            fast_gate_channels=cfg['FAST_GATE_CHANNELS'])
        du = np.sign(du) * np.maximum(np.abs(du) - self.deadzone, 0.0)
        self.u = np.clip(self.u + du, -1.0, 1.0)
        return self.u.copy()


def _range_for(key):
    override = RL_CONFIG['DR'].get('RANGES', {}).get(key)
    if override is not None:
        return tuple(override)
    if key in O.AUTH:
        return O.DR_RANGE['authority']
    if key == 'j':
        return O.DR_RANGE['j']
    return O.DR_RANGE['default']


def training_envelope(products=TRAIN_PRODUCTS):
    """Return the global marginal DR envelope across every configured training product."""
    if not products:
        raise ValueError('Для вычисления train envelope нужно хотя бы одно обучающее изделие')
    envelope = {}
    for key in O.RANDOMIZED:
        lo, hi = _range_for(key)
        lower, upper = [], []
        for product in products:
            value = np.asarray(O.product_params(product, 1)[key][0], dtype=float)
            lower.append(value * lo)
            upper.append(value * hi)
        envelope[key] = (np.min(np.stack(lower), axis=0), np.max(np.stack(upper), axis=0))
    return envelope


def evaluation_profiles():
    """Build product, strict-OOD, and held-out synthetic challenge profiles."""
    envelope = training_envelope()
    profiles = {'base': O.product_params(O.BASE_PRODUCT, 1)}
    for product, profile_name in PRODUCT_PROFILE_NAMES.items():
        profiles[profile_name] = O.product_params(product, 1)
    for profile_name, keys in OOD_PROFILE_KEYS.items():
        profile = O.product_params(O.BASE_PRODUCT, 1)
        for key in keys:
            profile[key][0] = np.asarray(envelope[key][1]) * 1.05
        profiles[profile_name] = profile
    profiles['stress_strong_slow'] = stress_profiles()['strong_slow_actuators']
    return profiles


def profile_ood_check(profile, envelope, keys):
    """Report strict marginal support violations for the named randomized parameters."""
    checks = {}
    for key in keys:
        values = np.asarray(profile[key])[0]
        low, high = envelope[key]
        checks[key] = {
            'values': values.tolist() if values.ndim else float(values),
            'train_low': np.asarray(low).tolist() if np.asarray(low).ndim else float(low),
            'train_high': np.asarray(high).tolist() if np.asarray(high).ndim else float(high),
            'strictly_outside': bool(np.all((values < low) | (values > high))),
        }
    return checks


def _clone_pid(pid):
    return Regulators.PID(pid.kp.copy(), pid.ki.copy(), pid.kd.copy(), pid.imax)


def _base_pid():
    """Read the saved base-product tuning without writing or mutating the profile cache."""
    path = os.path.join(ROOT, 'tuned', 'pid_ode.json')
    if os.path.isfile(path):
        try:
            with open(path, encoding='utf-8') as stream:
                gains = json.load(stream)
            values = [np.asarray(gains[key], dtype=float) for key in ('kp', 'ki', 'kd')]
            if all(value.shape == (N_PARAMS,) and np.isfinite(value).all() for value in values):
                return Regulators.PID(*values), 'tuned/pid_ode.json', 0.0
        except (OSError, ValueError, KeyError, TypeError):
            pass
    started = time.perf_counter()
    pid = Regulators.tune_pid(O.BASE_PRODUCT)
    return pid, 'fallback-tuned-on-base', time.perf_counter() - started


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _checkpoint_provenance(path):
    """Expose stored training/validation metadata without returning serialized weights."""
    if not os.path.isfile(path):
        return {'metadata_embedded': False, 'reason': 'checkpoint file unavailable'}
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    fields = ('training_provenance', 'validation_provenance', 'validation_selection',
              'test_profiles_used_for_training_or_selection')
    result = {key: checkpoint[key] for key in fields if key in checkpoint}
    result['metadata_embedded'] = bool(result)
    return result


def _run_case(P, disturbance, noise, regulator, profile_name, scenario, seed):
    started = time.perf_counter()
    env = CL.simulate_batch(O.BASE_PRODUCT, disturbance, noise.copy(), regulator, P=P)
    elapsed = time.perf_counter() - started
    result = SimpleNamespace(N=env.N[0], u=env.U[0], Y_TRUE=env.Y_TRUE[0])
    metrics = Validator.metrics(result, disturbance, profile_name, P=P)
    checks = Validator.gate(scenario, metrics) if scenario in Validator.THRESH else []
    error = 0.5 * np.tanh(env.Y_TRUE[0] / (2.0 * S_MIN))
    responding = np.asarray(metrics['respond'], dtype=bool)
    active_ticks = np.flatnonzero(np.max(np.abs(disturbance[0]), axis=1) > 0.0)
    event_start = int(active_ticks[0]) if active_ticks.size else T_START
    if responding.any():
        iae = float(np.abs(error[event_start:T_TOTAL, responding]).sum())
    else:
        iae = 0.0
    saturation = np.abs(env.U[0, T_START:]) >= 0.999
    return {
        'profile': profile_name,
        'scenario': scenario,
        'seed': int(seed),
        'noise_sha256': hashlib.sha256(noise.tobytes()).hexdigest(),
        'metrics': {key: value for key, value in metrics.items() if key != 'respond'},
        'iae_true_normalized': iae,
        'event_start_tick': event_start,
        'peak_abs_true_error': float(np.abs(error[event_start:]).max()),
        'saturation_fraction': float(saturation.mean()),
        'simulation_seconds': elapsed,
        'gate_checks': [
            {'name': name, 'value': value, 'limit': limit, 'passed': passed}
            for name, value, limit, passed in checks
        ],
        'gate_passed': bool(all(row[3] for row in checks)) if checks else None,
        'gate_type': 'official' if checks else 'descriptive_only_no_official_threshold',
    }


def _frequency_report(actor, profiles, ticks=None):
    """Evaluate the zero-shot actor's local output poles on each exact plant profile."""
    import freq_analysis as FA
    from tools.linearize_network import linearize as linearize_actor

    active_fir, _, _, _, point_fir, active_u_prev, point_u_prev = linearize_actor(actor, WINDOW)
    ticks = tuple(int(tick) for tick in
                  (ticks or sorted({T_START, *O.T_SWITCH, min(T_TOTAL - 2, 100)})))
    reports = []
    for profile_name, P in profiles.items():
        x_star, states = O.nominal_program(P, T_TOTAL, states=True)
        bands = O.band(x_star)
        for tick in ticks:
            A, B, C = O.linearize(P, tick, states[0, tick], bands[0, tick])
            for branch, taps, u_prev in (
                    ('point', point_fir, point_u_prev),
                    ('active', active_fir, active_u_prev)):
                matrix = FA.closed_loop_matrix(A, B, C, taps, u_prev_jac=u_prev)
                output = np.zeros((N_PARAMS, matrix.shape[0]), dtype=float)
                output[:, :O.N_S] = C
                modes = FA.classify_state_modes(matrix, output)
                mikhailov = _mikhailov_frequency_summary(modes['full_poles'])
                reports.append({
                    'profile': profile_name,
                    'tick': int(tick),
                    'branch': branch,
                    'output_status': modes['output_status'],
                    'output_radius': modes['output_radius'],
                    'internal_status': modes['internal_status'],
                    'internal_radius': modes['internal_radius'],
                    'accepted': bool(modes['accepted']),
                    'mikhailov': mikhailov,
                })
    return reports


def _mikhailov_frequency_summary(poles):
    """Return JSON-safe Mikhailov diagnostics for the full local closed-loop spectrum."""
    import freq_analysis as FA

    report = FA.discrete_mikhailov_from_poles(poles)
    return {
        'status': report['status'],
        'spectral_radius': report['spectral_radius'],
        'characteristic_degree': report['characteristic_degree'],
        'boundary_roots': report['boundary_roots'],
        'minus_one_roots': report['minus_one_roots'],
        'stable_transformed_roots': report['stable_transformed_roots'],
        'unstable_transformed_roots': report['unstable_transformed_roots'],
        'phase_change_rad': report['phase_change_rad'],
        'expected_phase_change_rad': report['expected_phase_change_rad'],
        'phase_error_rad': report['phase_error_rad'],
        'phase_consistent': report['phase_consistent'],
    }


def _summary(rows):
    out = []
    profiles = list(dict.fromkeys(row['profile'] for row in rows))
    for profile in profiles:
        for policy in POLICY_ORDER:
            policy_rows = [row for row in rows if row['profile'] == profile and row['policy'] == policy]
            scenario_rows = []
            for scenario in EVAL_SCENARIOS:
                selected = [row for row in policy_rows if row['scenario'] == scenario]
                if not selected:
                    continue
                metric_names = ('static', 'Ts', 'OS', 'FA', 'max_u')
                scenario_rows.append({
                    'scenario': scenario,
                    'runs': len(selected),
                    'gate_pass_rate': float(np.mean([row['gate_passed'] for row in selected])),
                    'metrics_mean': {
                        name: float(np.mean([row['metrics'][name] for row in selected]))
                        for name in metric_names
                    },
                    'iae_true_normalized_mean': float(np.mean(
                        [row['iae_true_normalized'] for row in selected])),
                    'saturation_fraction_mean': float(np.mean(
                        [row['saturation_fraction'] for row in selected])),
                })
            out.append({
                'profile': profile,
                'policy': policy,
                'runs': len(policy_rows),
                'official_gate_runs': sum(row['gate_passed'] is not None for row in policy_rows),
                'descriptive_only_runs': sum(row['gate_passed'] is None for row in policy_rows),
                'all_gates_passed': bool(
                    any(row['gate_passed'] is not None for row in policy_rows)
                    and all(row['gate_passed'] for row in policy_rows if row['gate_passed'] is not None)),
                'disturbed_iae_true_normalized_mean': float(np.mean([
                    row['iae_true_normalized'] for row in policy_rows
                    if row['scenario'] in ('S1', 'S2', 'S3')
                ])) if any(row['scenario'] in ('S1', 'S2', 'S3') for row in policy_rows) else 0.0,
                'scenario_summary': scenario_rows,
            })
    return out


def _descriptive_test_summary(rows):
    """Summarize T1-T12 without inventing official acceptance thresholds."""
    summary = []
    for profile in dict.fromkeys(row['profile'] for row in rows):
        for policy in POLICY_ORDER:
            for scenario in TEST_SCENARIOS:
                selected = [row for row in rows if row['profile'] == profile
                            and row['policy'] == policy and row['scenario'] == scenario]
                if not selected:
                    continue
                summary.append({
                    'profile': profile,
                    'policy': policy,
                    'scenario': scenario,
                    'official_gate': None,
                    'runs': len(selected),
                    'iae_true_normalized_mean': float(np.mean(
                        [row['iae_true_normalized'] for row in selected])),
                    'peak_abs_true_error_mean': float(np.mean(
                        [row['peak_abs_true_error'] for row in selected])),
                    'max_u_mean': float(np.mean([row['metrics']['max_u'] for row in selected])),
                    'saturation_fraction_mean': float(np.mean(
                        [row['saturation_fraction'] for row in selected])),
                })
    return summary


def _validate_pairing(rows):
    """Require every controller to see the same noise realization per case and seed."""
    groups = {}
    for row in rows:
        key = (row['profile'], row['scenario'], row['seed'])
        group = groups.setdefault(key, {})
        policy = row['policy']
        if policy in group:
            raise ValueError(f'Повторный прогон {policy} для общей группы {key}')
        group[policy] = row['noise_sha256']
    expected = set(POLICY_ORDER)
    for key, group in groups.items():
        if set(group) != expected or len(set(group.values())) != 1:
            raise ValueError(f'Нарушена парность стратегий или шума для {key}: {group}')
    return {'verified': bool(groups), 'paired_groups': len(groups),
            'policies_per_group': len(POLICY_ORDER)}


def run_study(weights=None, seeds=DEFAULT_SEEDS, candidates=384, tuning_seed=72000,
              include_frequency=True, deadzone_du=None):
    if candidates < 1:
        raise ValueError('candidates должен быть положительным')
    if not seeds:
        raise ValueError('Нужно задать хотя бы одно evaluation seed')
    if deadzone_du is not None:
        if not np.isfinite(deadzone_du) or not 0.0 <= deadzone_du < 1.0:
            raise ValueError('deadzone_du должен быть конечным значением в [0, 1)')
        RL_CONFIG['HEAD']['DEADZONE_DU'] = float(deadzone_du)

    profiles = evaluation_profiles()
    envelope = training_envelope()
    ood = {
        profile_name: profile_ood_check(profiles[profile_name], envelope, keys)
        for profile_name, keys in OOD_PROFILE_KEYS.items()
    }
    for profile_name, checks in ood.items():
        if not all(check['strictly_outside'] for check in checks.values()):
            raise RuntimeError(f'{profile_name} не оказался строго вне train envelope')

    from rl_control import load_controller
    from rl_trainer import COLAB_FILE, OUT_FILE, get_device

    started = time.perf_counter()
    controller = load_controller(weights)
    rl_load_seconds = time.perf_counter() - started
    checkpoint_path = os.path.abspath(
        weights or (OUT_FILE if os.path.exists(OUT_FILE) else COLAB_FILE))

    started = time.perf_counter()
    base_pid, base_pid_source, base_pid_setup_seconds = _base_pid()
    base_pid_access_seconds = time.perf_counter() - started

    tuned_pids, tuning_times = {}, {}
    mpc_controllers, mpc_setup_times = {}, {}
    for index, (profile_name, P) in enumerate(profiles.items()):
        started = time.perf_counter()
        tuned_pids[profile_name] = Regulators.tune_pid_for_params(
            P, n_cand=candidates, seed=tuning_seed + index)
        tuning_times[profile_name] = time.perf_counter() - started
        started = time.perf_counter()
        mpc_controllers[profile_name] = Regulators.MPC(O.BASE_PRODUCT, P=P)
        mpc_setup_times[profile_name] = time.perf_counter() - started

    rows = []
    scenarios = [(name, Sc.scenario(name)) for name in EVAL_SCENARIOS]
    scenarios.extend((name, values[1]) for name, values in Sc.TESTS.items())
    for profile_name, P in profiles.items():
        for scenario, disturbance in scenarios:
            for seed in seeds:
                noise = np.random.default_rng(seed).standard_normal((1, T_TOTAL, N_PARAMS))
                for policy_name, factory in (
                        ('teacher', TeacherRegulator),
                        ('pid_base', lambda: _clone_pid(base_pid)),
                        ('pid_retuned', lambda name=profile_name: _clone_pid(tuned_pids[name])),
                        ('mpc_known_model', lambda name=profile_name: mpc_controllers[name]),
                        ('cnn_rl_zero_shot', controller.regulator)):
                    result = _run_case(P, disturbance, noise, factory(), profile_name, scenario, seed)
                    result['policy'] = policy_name
                    rows.append(result)

    frequency = _frequency_report(controller.ac, profiles) if include_frequency else []
    pairing = _validate_pairing(rows)
    stress_profile = profiles['stress_strong_slow']
    stress_keys = tuple(O.AUTH) + tuple(O.TIMES)
    stress_ood = profile_ood_check(stress_profile, envelope, stress_keys)
    if not all(row['strictly_outside'] for row in stress_ood.values()):
        raise RuntimeError('stress_strong_slow должна оставаться вне обучающего диапазона')
    training = {
        'products_used_by_current_training_code': list(TRAIN_PRODUCTS),
        'domain_randomization_ranges': {
            'default_groups': {key: list(value) for key, value in O.DR_RANGE.items()},
            'per_parameter_overrides': {key: list(value)
                                        for key, value in RL_CONFIG['DR'].get('RANGES', {}).items()},
        },
        'randomized_parameters': list(O.RANDOMIZED),
        'checkpoint_embeds_training_product_provenance': False,
        'provenance_note': (
            'The configured trainer samples these products; the loaded checkpoint stores no product list, '
            'training seeds, or complete run log, so its historical exposure cannot be independently certified.'),
        'strict_ood_profiles': ood,
        'pid_stress_profile': {
            'name': 'stress_strong_slow',
            'factors': {'all_actuator_authorities': 2.5, 'all_process_time_constants': 2.5},
            'design_seed_set': [20261203, 20261204, 20261205],
            'evaluation_seed_set': [int(seed) for seed in seeds],
            'strictly_outside_training_envelope': stress_ood,
            'design_report': 'diagnostics/scalability_profile_design.json',
            'pid_tuning_candidates_in_design': 3000,
            'profile_selected_without_using_cnn_results': True,
            'retuned_pid_passed_all_official_gates': False,
            'interpretation': 'stress-challenge candidate only; not yet a demonstrated attainable product regime',
        },
        'strict_ood_definition': (
            'Each listed randomized parameter is more than 5% above the global marginal upper bound '
            'across every configured training product and its configured domain-randomization range.'),
        'synthetic_profiles_are_real_products': False,
    }
    return {
        'study': 'zero-shot transfer across digital plant parameter profiles',
        'weights': checkpoint_path,
        'checkpoint_sha256': _file_sha256(checkpoint_path),
        'checkpoint_provenance': _checkpoint_provenance(checkpoint_path),
        'environment': {
            'python': platform.python_version(),
            'numpy': np.__version__,
            'torch': torch.__version__,
            'device': str(get_device()),
            'cuda_available': bool(torch.cuda.is_available()),
        },
        'seeds': [int(seed) for seed in seeds],
        'scenarios': list(EVAL_SCENARIOS),
        'descriptive_test_scenarios': list(TEST_SCENARIOS),
        'pairing': pairing,
        'policy_definitions': {
            'teacher': 'fixed configured teacher gains, no product-specific retuning',
            'pid_base': 'fixed PID gains loaded for the base product, no retuning',
            'pid_retuned': 'offline PID search using the evaluated profile',
            'mpc_known_model': 'MPC rebuilt from the exact evaluated digital-twin parameter profile',
            'cnn_rl_zero_shot': 'unchanged loaded checkpoint; no adaptation or fine-tuning',
        },
        'product_profiles': {name: product for product, name in PRODUCT_PROFILE_NAMES.items()},
        'pid_tuning_candidates': int(candidates),
        'tuning_seed': int(tuning_seed),
        'controller_deadzone_du': RL_CONFIG['HEAD']['DEADZONE_DU'],
        'training': training,
        'preparation_seconds': {
            'cnn_rl_checkpoint_load': rl_load_seconds,
            'cnn_rl_adaptation': 0.0,
            'cnn_rl_full_training_cost': None,
            'base_pid_profile_access': base_pid_access_seconds,
            'base_pid_profile_source': base_pid_source,
            'base_pid_fallback_tuning': base_pid_setup_seconds,
            'pid_retuned_by_profile': tuning_times,
            'mpc_model_setup_by_profile': mpc_setup_times,
            'teacher_adaptation': 0.0,
            'note': 'RL is zero-shot here; full historical training wall time is not stored in the checkpoint.',
        },
        'results': rows,
        'summary': _summary(rows),
        'descriptive_test_summary': _descriptive_test_summary(rows),
        'rl_frozen_time_frequency': frequency,
        'limits': {
            'acceptance_thresholds': Validator.THRESH,
            'model_is_uncalibrated_digital_twin': True,
            'real_calibration_data_sources': [],
            'physical_validation_status': 'not validated against equipment measurements or passport data',
            'zero_shot_checkpoint_may_have_unknown_training_provenance': True,
            'short_finetuning_was_not_run': True,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', default=None, help='CNN/RL checkpoint; default uses rl_trainer resolution')
    parser.add_argument('--seeds', default=','.join(map(str, DEFAULT_SEEDS)),
                        help='comma-separated common evaluation seeds')
    parser.add_argument('--candidates', type=int, default=384,
                        help='random-search candidates for each product-specific PID tune')
    parser.add_argument('--tuning-seed', type=int, default=72000)
    parser.add_argument('--output', default=DEFAULT_OUTPUT, help='JSON report output path')
    parser.add_argument('--no-frequency', action='store_true', help='skip the additional frozen-time RL pole analysis')
    parser.add_argument('--deadzone-du', type=float, default=None,
                        help='temporary CNN action deadzone override for a sensitivity experiment')
    args = parser.parse_args()
    try:
        seeds = tuple(int(value.strip()) for value in args.seeds.split(',') if value.strip())
        report = run_study(args.weights, seeds, args.candidates, args.tuning_seed,
                           include_frequency=not args.no_frequency, deadzone_du=args.deadzone_du)
    except Exception as exc:
        parser.exit(2, f'Не удалось выполнить исследование переносимости: {exc}\n')

    output = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, 'w', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)

    print('Профиль / регулятор / gates / IAE_true(S1-S3) / время PID tuning')
    for summary in report['summary']:
        profile = summary['profile']
        policy = summary['policy']
        iae = summary['disturbed_iae_true_normalized_mean']
        tune_time = report['preparation_seconds']['pid_retuned_by_profile'][profile]
        print(f"{profile:16s} {policy:18s} gates={'PASS' if summary['all_gates_passed'] else 'FAIL':4s} "
              f"IAE_true(S1-S3)={iae:.4f} PID_tune={tune_time:.2f}s")
    print(f'Отчёт: {output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())