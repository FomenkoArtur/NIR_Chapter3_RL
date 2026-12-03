#!/usr/bin/env python3
"""Reproducibly compare zero-shot CNN/RL transfer with frozen and retuned PID."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np

import closed_loop as CL
import ode_regulators as Regulators
import ode_scenarios as Sc
import plant_equations as O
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
DEFAULT_SEEDS = (20261206, 20261207, 20261208)
DEFAULT_OUTPUT = os.path.join(ROOT, 'diagnostics', 'scalability_results.json')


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
    """Build nominal, strict-OOD, and held-out synthetic challenge profiles."""
    envelope = training_envelope()
    profiles = {'base': O.product_params(O.BASE_PRODUCT, 1)}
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


def _run_case(P, disturbance, noise, regulator, profile_name, scenario, seed):
    started = time.perf_counter()
    env = CL.simulate_batch(O.BASE_PRODUCT, disturbance, noise.copy(), regulator, P=P)
    elapsed = time.perf_counter() - started
    result = SimpleNamespace(N=env.N[0], u=env.U[0], Y_TRUE=env.Y_TRUE[0])
    metrics = Validator.metrics(result, disturbance, profile_name, P=P)
    checks = Validator.gate(scenario, metrics)
    error = 0.5 * np.tanh(env.Y_TRUE[0] / (2.0 * S_MIN))
    responding = np.asarray(metrics['respond'], dtype=bool)
    if responding.any():
        iae = float(np.abs(error[T_START:T_TOTAL, responding]).sum())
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
        'saturation_fraction': float(saturation.mean()),
        'simulation_seconds': elapsed,
        'gate_checks': [
            {'name': name, 'value': value, 'limit': limit, 'passed': passed}
            for name, value, limit, passed in checks
        ],
        'gate_passed': bool(all(row[3] for row in checks)),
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
                reports.append({
                    'profile': profile_name,
                    'tick': int(tick),
                    'branch': branch,
                    'output_status': modes['output_status'],
                    'output_radius': modes['output_radius'],
                    'internal_status': modes['internal_status'],
                    'internal_radius': modes['internal_radius'],
                    'accepted': bool(modes['accepted']),
                })
    return reports


def _summary(rows):
    out = []
    profiles = list(dict.fromkeys(row['profile'] for row in rows))
    for profile in profiles:
        for policy in ('pid_base', 'pid_retuned', 'cnn_rl_zero_shot'):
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
                'all_gates_passed': bool(policy_rows and all(row['gate_passed'] for row in policy_rows)),
                'disturbed_iae_true_normalized_mean': float(np.mean([
                    row['iae_true_normalized'] for row in policy_rows if row['scenario'] != 'S4'
                ])) if any(row['scenario'] != 'S4' for row in policy_rows) else 0.0,
                'scenario_summary': scenario_rows,
            })
    return out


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

    started = time.perf_counter()
    controller = load_controller(weights)
    rl_load_seconds = time.perf_counter() - started

    started = time.perf_counter()
    base_pid, base_pid_source, base_pid_setup_seconds = _base_pid()
    base_pid_access_seconds = time.perf_counter() - started

    tuned_pids, tuning_times = {}, {}
    for index, (profile_name, P) in enumerate(profiles.items()):
        started = time.perf_counter()
        tuned_pids[profile_name] = Regulators.tune_pid_for_params(
            P, n_cand=candidates, seed=tuning_seed + index)
        tuning_times[profile_name] = time.perf_counter() - started

    rows = []
    for profile_name, P in profiles.items():
        for scenario in EVAL_SCENARIOS:
            disturbance = Sc.scenario(scenario)
            for seed in seeds:
                noise = np.random.default_rng(seed).standard_normal((1, T_TOTAL, N_PARAMS))
                for policy_name, factory in (
                        ('pid_base', lambda: _clone_pid(base_pid)),
                        ('pid_retuned', lambda name=profile_name: _clone_pid(tuned_pids[name])),
                        ('cnn_rl_zero_shot', controller.regulator)):
                    result = _run_case(P, disturbance, noise, factory(), profile_name, scenario, seed)
                    result['policy'] = policy_name
                    rows.append(result)

    frequency = _frequency_report(controller.ac, profiles) if include_frequency else []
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
        'weights': os.path.abspath(weights) if weights else 'default checkpoint resolution via rl_trainer.load',
        'seeds': [int(seed) for seed in seeds],
        'scenarios': list(EVAL_SCENARIOS),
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
            'note': 'RL is zero-shot here; full historical training wall time is not stored in the checkpoint.',
        },
        'results': rows,
        'summary': _summary(rows),
        'rl_frozen_time_frequency': frequency,
        'limits': {
            'acceptance_thresholds': Validator.THRESH,
            'model_is_uncalibrated_digital_twin': True,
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