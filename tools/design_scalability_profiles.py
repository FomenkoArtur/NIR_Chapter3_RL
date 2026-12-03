#!/usr/bin/env python3
"""Find digital-twin stress profiles that need PID retuning, without looking at CNN results."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np

import closed_loop as CL
import ode_regulators as Regulators
import ode_scenarios as Sc
import plant_equations as O
from config import N_PARAMS, T_START, T_TOTAL
from plant_batch import S_MIN
from tools import evaluate_scalability as Study
from tools.scalability_profiles import STRESS_FACTORS, stress_profiles
from tools import validate_graphs as Validator

SCENARIOS = ('S1', 'S2', 'S3')
DESIGN_SEEDS = (20261203, 20261204, 20261205)
DEFAULT_OUTPUT = os.path.join(ROOT, 'diagnostics', 'scalability_profile_design.json')

MIN_IAE_DEGRADATION = 1.25
MIN_MEDIAN_GAIN_SHIFT = 0.50


def _gain_shift(base, tuned):
    """Median per-channel relative L2 distance between old and retuned PID gains."""
    old = np.stack((base.kp, base.ki, base.kd), axis=1)
    new = np.stack((tuned.kp, tuned.ki, tuned.kd), axis=1)
    scale = np.maximum(np.linalg.norm(old, axis=1), 1e-8)
    return float(np.median(np.linalg.norm(new - old, axis=1) / scale))


def _evaluate(P, pid, scenario, seed, candidates_name):
    disturbance = Sc.scenario(scenario)
    noise = np.random.default_rng(seed).standard_normal((1, T_TOTAL, N_PARAMS))
    env = CL.simulate_batch(O.BASE_PRODUCT, disturbance, noise, pid, P=P)
    result = type('RunResult', (), {
        'N': env.N[0], 'u': env.U[0], 'Y_TRUE': env.Y_TRUE[0],
    })
    metrics = Validator.metrics(result, disturbance, candidates_name, P=P)
    checks = Validator.gate(scenario, metrics)
    error = 0.5 * np.tanh(env.Y_TRUE[0] / (2.0 * S_MIN))
    responding = np.asarray(metrics['respond'], dtype=bool)
    iae = float(np.abs(error[T_START:, responding]).sum()) if responding.any() else 0.0
    return {
        'scenario': scenario,
        'seed': int(seed),
        'iae_true_normalized': iae,
        'metrics': {key: value for key, value in metrics.items() if key != 'respond'},
        'gate_passed': bool(all(row[3] for row in checks)),
        'gate_checks': [
            {'name': name, 'value': value, 'limit': limit, 'passed': passed}
            for name, value, limit, passed in checks
        ],
    }


def _profile_result(name, params, base_pid, candidates, tuning_seed, seeds):
    started = time.perf_counter()
    retuned = Regulators.tune_pid_for_params(params, n_cand=candidates, seed=tuning_seed)
    tuning_seconds = time.perf_counter() - started
    rows = []
    for scenario in SCENARIOS:
        for seed in seeds:
            for policy, pid in (('pid_base', base_pid), ('pid_retuned', retuned)):
                row = _evaluate(params, pid, scenario, seed, name)
                row.update({'profile': name, 'policy': policy})
                rows.append(row)

    base_rows = [row for row in rows if row['policy'] == 'pid_base']
    tuned_rows = [row for row in rows if row['policy'] == 'pid_retuned']
    base_iae = float(np.mean([row['iae_true_normalized'] for row in base_rows]))
    tuned_iae = float(np.mean([row['iae_true_normalized'] for row in tuned_rows]))
    degradation = base_iae / max(tuned_iae, 1e-12)
    shift = _gain_shift(base_pid, retuned)
    return {
        'profile': name,
        'synthetic_what_if': name != 'base',
        'parameter_factors': STRESS_FACTORS.get(name, {}),
        'pid_base_iae_mean': base_iae,
        'pid_retuned_iae_mean': tuned_iae,
        'base_to_retuned_iae_ratio': degradation,
        'median_relative_gain_shift': shift,
        'pid_base_gate_pass_rate': float(np.mean([row['gate_passed'] for row in base_rows])),
        'pid_retuned_gate_pass_rate': float(np.mean([row['gate_passed'] for row in tuned_rows])),
        'significant_retuning_demonstrated': bool(
            degradation >= MIN_IAE_DEGRADATION and shift >= MIN_MEDIAN_GAIN_SHIFT),
        'retuned_pid_meets_all_official_gates': bool(all(row['gate_passed'] for row in tuned_rows)),
        'pid_tuning_seconds': tuning_seconds,
        'results': rows,
    }


def design_profiles(candidates=384, tuning_seed=72000, seeds=DESIGN_SEEDS):
    if candidates < 1:
        raise ValueError('candidates должен быть положительным')
    if not seeds:
        raise ValueError('Нужно задать хотя бы один design seed')
    base_pid, base_source, _ = Study._base_pid()
    reports = [
        _profile_result(name, params, base_pid, candidates, tuning_seed + index, seeds)
        for index, (name, params) in enumerate(stress_profiles().items())
    ]
    # No RL checkpoint is loaded here: challenge selection is based only on
    # predeclared profiles, the frozen base PID and product-specific PID retuning.
    challenges = [row for row in reports if row['significant_retuning_demonstrated']]
    selected = max(challenges, key=lambda row: row['base_to_retuned_iae_ratio']) if challenges else None
    recoverable = [row for row in challenges if row['retuned_pid_meets_all_official_gates']]
    best_recoverable = max(recoverable, key=lambda row: row['base_to_retuned_iae_ratio']) if recoverable else None
    return {
        'study': 'PID-only stress profile design; CNN outcomes are not used for profile selection',
        'seeds': [int(seed) for seed in seeds],
        'scenarios': list(SCENARIOS),
        'pid_tuning_candidates': int(candidates),
        'tuning_seed': int(tuning_seed),
        'base_pid_source': base_source,
        'selection_criteria': {
            'minimum_base_to_retuned_iae_ratio': MIN_IAE_DEGRADATION,
            'minimum_median_relative_gain_shift': MIN_MEDIAN_GAIN_SHIFT,
            'cnn_results_used_for_selection': False,
            'gate_thresholds_unchanged': Validator.THRESH,
        },
        'selected_challenge_profile': selected['profile'] if selected else None,
        'selected_challenge_profile_retuned_pid_passes_all_official_gates': (
            selected['retuned_pid_meets_all_official_gates'] if selected else False),
        'best_profile_with_retuned_pid_passing_all_official_gates': (
            best_recoverable['profile'] if best_recoverable else None),
        'profiles': reports,
        'interpretation': (
            'A selected challenge profile demonstrates a meaningful baseline-PID penalty and changed tuned gains. '
            'The tuned PID gate result is reported separately: if it fails, do not claim that the stress case is '
            'already known to be controllable or that CNN scalability has been demonstrated.'),
        'limits': {
            'profiles_are_calibrated_real_products': False,
            'digital_twin_parameters_are_experimentally_calibrated': False,
            'cnn_was_used_for_profile_selection': False,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', type=int, default=384)
    parser.add_argument('--tuning-seed', type=int, default=72000)
    parser.add_argument('--seeds', default=','.join(map(str, DESIGN_SEEDS)))
    parser.add_argument('--output', default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        seeds = tuple(int(value.strip()) for value in args.seeds.split(',') if value.strip())
        report = design_profiles(args.candidates, args.tuning_seed, seeds)
    except Exception as exc:
        parser.exit(2, f'Не удалось спроектировать benchmark переносимости: {exc}\n')
    output = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, 'w', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    for row in report['profiles']:
        print(f"{row['profile']:24s} IAE PID base/retuned={row['pid_base_iae_mean']:.4f}/"
              f"{row['pid_retuned_iae_mean']:.4f} ratio={row['base_to_retuned_iae_ratio']:.3f} "
              f"gain_shift={row['median_relative_gain_shift']:.3f} gates(base/retuned)="
              f"{row['pid_base_gate_pass_rate']:.2f}/{row['pid_retuned_gate_pass_rate']:.2f} "
              f"challenge={'YES' if row['significant_retuning_demonstrated'] else 'NO'}")
    print(f"Профиль challenge: {report['selected_challenge_profile'] or 'не найден'}; "
          f"retuned PID gates={'PASS' if report['selected_challenge_profile_retuned_pid_passes_all_official_gates'] else 'FAIL'}")
    print(f'Отчёт: {output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())