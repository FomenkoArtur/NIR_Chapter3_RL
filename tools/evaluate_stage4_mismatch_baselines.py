"""Paired baseline comparison for the held-out model-mismatch profiles; no CNN is loaded."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np

import closed_loop as CL
import ode_regulators as R
import ode_scenarios as Sc
import plant_equations as O
from config import N_PARAMS, T_TOTAL
from hybrid_controller import RLSAdaptivePID
from tools.scalability_profiles import measurement_noise, sensor_arguments, stage4_profile_registry
from tools.screen_stage4_baselines import (
    _batch_params,
    _load_base_pid,
    _metrics_batch,
    _pid,
    _response_mask,
)
from tools.stage4_hybrid_benchmark import DelayedActuator, nominal_rls_reference, profile_fingerprint

SCENARIOS = ('S1', 'S2', 'S3', 'S4')
CONTROLLERS = ('pid_shaft_fixed', 'pid_profile_retuned', 'mpc_shaft_fixed',
               'mpc_profile_matched', 'pid_shaft_rls_adaptive')
MODEL_MISMATCH_EVALUATION_SEED = 40_000_000
RLS_TUNING_REPORT = os.path.join(ROOT, 'diagnostics', 'stage4_rls_development_tuning_final.json')
PID_SCREEN_REPORT = os.path.join(ROOT, 'diagnostics', 'stage4_pid_only_screen_summary.json')
DEFAULT_OUTPUT = os.path.join(ROOT, 'diagnostics', 'stage4_model_mismatch_baselines.json')
SUMMARY_OUTPUT = os.path.join(ROOT, 'diagnostics', 'stage4_model_mismatch_summary.json')


def _read_json(path):
    with open(path, encoding='utf-8') as stream:
        return json.load(stream)


def _evaluation_profiles(registry, screen_report):
    summaries = {item['profile']: item for item in screen_report.get('profiles', [])}
    final_names = list(registry['final'])
    control_names = [name for name, profile in registry['control'].items()
                     if summaries.get(name, {}).get('control_pid_only_eligibility')]
    if not screen_report.get('final_minimum_met'):
        raise ValueError('final PID-only baseline gap screen is below its preregistered minimum')
    if not screen_report.get('control_minimum_met'):
        raise ValueError('control PID-only screen is below its preregistered minimum')
    if len(control_names) < 8:
        raise ValueError('fewer than eight independent control profiles passed PID-only screening')
    selected = [('final', name) for name in final_names] + [('control', name) for name in control_names]
    for split, name in selected:
        expected = profile_fingerprint(registry[split][name])
        actual = summaries.get(name, {}).get('profile_sha256')
        if actual != expected:
            raise ValueError(f'PID-only screen profile fingerprint mismatch for {name}')
    return selected, summaries


def _controller_set(profile, fixed_gains, retuned_gains, rls_reference, rls_config, shaft_params):
    delay, lag = profile['actuator_delay_ticks'], profile.get('actuator_lag_ticks', 0.0)
    base = _pid(fixed_gains)
    retuned = _pid(retuned_gains)
    rls = RLSAdaptivePID(
        _pid(fixed_gains), rls_reference,
        forgetting_factor=rls_config['forgetting_factor'],
        scale_bounds=rls_config['scale_bounds'],
        adaptation_deadband=rls_config['adaptation_deadband'],
        excitation_min=rls_config['excitation_min'],
        initial_covariance=rls_config['initial_covariance'])
    return {
        'pid_shaft_fixed': DelayedActuator(base, delay, lag_ticks=lag),
        'pid_profile_retuned': DelayedActuator(retuned, delay, lag_ticks=lag),
        'mpc_shaft_fixed': DelayedActuator(R.MPC(O.BASE_PRODUCT, P=shaft_params), delay, lag_ticks=lag),
        'mpc_profile_matched': DelayedActuator(R.MPC(O.BASE_PRODUCT, P=profile['P']), delay, lag_ticks=lag),
        'pid_shaft_rls_adaptive': DelayedActuator(rls, delay, lag_ticks=lag),
    }


def _evaluate_profile_task(task):
    (split, name, profile, baseline, profile_index, fixed_gains, rls_reference,
     rls_config, shaft_params, selected_scenarios, replicates, seed) = task
    retuned_gains = baseline['retuned_pid_gains']
    controllers = _controller_set(profile, fixed_gains, retuned_gains,
                                  rls_reference, rls_config, shaft_params)
    scenario_summaries = {}
    for scenario_index, scenario in enumerate(selected_scenarios):
        disturbance_one = Sc.scenario(scenario)
        disturbance = np.repeat(disturbance_one, replicates, axis=0)
        response = _response_mask(profile, disturbance_one)
        seeds = [seed + profile_index * 100_000 + scenario_index * 1_000 + repeat
                 for repeat in range(replicates)]
        noise = measurement_noise(profile, seeds, T_TOTAL, N_PARAMS)
        params = _batch_params(profile['P'], replicates)
        metrics = {}
        for label, controller in controllers.items():
            env = CL.simulate_batch(O.BASE_PRODUCT, disturbance, noise, controller,
                                    P=params, **sensor_arguments(profile))
            metrics[label] = _metrics_batch(profile, scenario, env, response)
        means = {label: {metric: float(values.mean()) for metric, values in values_by_metric.items()}
                 for label, values_by_metric in metrics.items()}
        base_iae = means['pid_shaft_fixed']['IAE']
        scenario_summaries[scenario] = {
            'seeds': seeds,
            'controllers': means,
            'IAE_ratio_over_fixed_pid': {
                label: values['IAE'] / max(base_iae, 1e-12)
                for label, values in means.items() if label != 'pid_shaft_fixed'
            },
        }
    return {
        'split': split, 'profile': name, 'profile_sha256': profile_fingerprint(profile),
        'mechanism': profile.get('mechanism'),
        'actuator_delay_ticks': profile['actuator_delay_ticks'],
        'actuator_lag_ticks': profile.get('actuator_lag_ticks', 0.0),
        'sensor_model': profile.get('sensor_model'),
        'pid_only_control_eligible': bool(baseline['control_pid_only_eligibility'])
        if split == 'control' else None,
        'pid_retuned_design_seed': baseline.get('retune_seed'),
        'scenario_results': scenario_summaries,
    }


def run_mismatch_baselines(splits=('final', 'control'), replicates=40,
                           selected_scenarios=SCENARIOS, screen_report=None, rls_report=None,
                           profile_names=None, seed=MODEL_MISMATCH_EVALUATION_SEED, workers=1):
    if not splits or any(split not in ('final', 'control') for split in splits):
        raise ValueError('mismatch baseline comparison supports only final/control profiles')
    if replicates < 1 or workers < 1 or any(scenario not in SCENARIOS for scenario in selected_scenarios):
        raise ValueError('replicates must be positive and scenarios must be S1-S4')
    registry = stage4_profile_registry()
    screen = screen_report or _read_json(PID_SCREEN_REPORT)
    tuning = rls_report or _read_json(RLS_TUNING_REPORT)
    profiles, baseline_rows = _evaluation_profiles(registry, screen)
    if profile_names is not None:
        requested = set(profile_names)
        profiles = [item for item in profiles if item[1] in requested]
        missing = requested - {name for _, name in profiles}
        if missing:
            raise ValueError(f'profile names not selected by PID-only screen: {sorted(missing)}')
    rls_config = tuning['selected_configuration']
    fixed_gains, fixed_path = _load_base_pid()
    shaft_params = O.product_params(O.BASE_PRODUCT, 1)
    rls_reference = nominal_rls_reference(shaft_params)
    tasks = []
    for profile_index, (split, name) in enumerate(profiles):
        profile = registry[split][name]
        baseline = baseline_rows[name]
        if baseline['profile_sha256'] != profile_fingerprint(profile):
            raise ValueError(f'profile hash mismatch for {name}')
        tasks.append((split, name, profile, baseline, profile_index, fixed_gains,
                      rls_reference, rls_config, shaft_params, tuple(selected_scenarios),
                      replicates, seed))
    if workers == 1:
        summaries = [_evaluate_profile_task(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            summaries = list(executor.map(_evaluate_profile_task, tasks))

    return {
        'study': 'PID-only model-mismatch baselines; no CNN/checkpoint evaluation',
        'protocol_version': 1,
        'cnn_weights_loaded': False, 'cnn_outcomes_evaluated': False,
        'splits': list(splits), 'profile_names': [name for _, name in profiles],
        'scenarios': list(selected_scenarios), 'replicates_per_profile_scenario': replicates,
        'evaluation_seed_block': seed, 'workers': workers,
        'fixed_pid_source': os.path.relpath(fixed_path, ROOT),
        'retuned_pid_source': 'profile-specific retuned gains frozen from the PID-only baseline screen',
        'rls_configuration': rls_config,
        'controller_names': list(CONTROLLERS),
        'cnn_and_hybrid_status': 'LOCKED_NOT_EVALUATED_BEFORE_TRAINING_AND_AUTHORIZATION',
        'profiles': summaries,
    }


def summarize_mismatch_baselines(result, bootstrap_replicates=5000, seed=40_100_000):
    """Aggregate profile-level metrics and paired profile-cluster bootstrap intervals."""
    if result.get('cnn_weights_loaded') or result.get('cnn_outcomes_evaluated'):
        raise ValueError('baseline summary accepts PID/MPC/RLS-only output; CNN outcomes are locked')
    if bootstrap_replicates < 200:
        raise ValueError('profile-cluster summary requires at least 200 bootstrap draws')
    grouped = {}
    for profile in result.get('profiles', []):
        for scenario, scenario_result in profile.get('scenario_results', {}).items():
            grouped.setdefault((profile['split'], scenario), []).append(scenario_result['controllers'])
    summaries = []
    rng = np.random.default_rng(seed)
    for (split, scenario), profile_rows in sorted(grouped.items()):
        fixed = [row['pid_shaft_fixed'] for row in profile_rows]
        row = {'split': split, 'scenario': scenario, 'profile_clusters': len(profile_rows),
               'controller_means': {}}
        for controller in CONTROLLERS:
            row['controller_means'][controller] = {
                metric: float(np.mean([item[controller][metric] for item in profile_rows]))
                for metric in ('IAE', 'static', 'Ts', 'OS', 'FA', 'max_u')
            }
        row['paired_vs_fixed_pid'] = {}
        for controller in CONTROLLERS:
            if controller == 'pid_shaft_fixed':
                continue
            ratios, differences = [], {metric: [] for metric in ('static', 'Ts', 'OS', 'FA', 'max_u')}
            for profile_row in profile_rows:
                base, candidate = profile_row['pid_shaft_fixed'], profile_row[controller]
                ratios.append((base['IAE'], candidate['IAE']))
                for metric in differences:
                    differences[metric].append(candidate[metric] - base[metric])
            base_iae = np.asarray([pair[0] for pair in ratios], dtype=float)
            candidate_iae = np.asarray([pair[1] for pair in ratios], dtype=float)
            point_ratio = float(candidate_iae.mean() / max(base_iae.mean(), 1e-12))
            boot_ratio = np.empty(bootstrap_replicates)
            for draw in range(bootstrap_replicates):
                indices = rng.integers(0, len(profile_rows), size=len(profile_rows))
                boot_ratio[draw] = candidate_iae[indices].mean() / max(base_iae[indices].mean(), 1e-12)
            interval = [float(value) for value in np.quantile(boot_ratio, (0.025, 0.975))]
            row['paired_vs_fixed_pid'][controller] = {
                'IAE_ratio_candidate_over_fixed': {'estimate': point_ratio, 'profile_cluster_ci95': interval},
                'mean_differences_candidate_minus_fixed': {
                    metric: float(np.mean(values)) for metric, values in differences.items()},
            }
        summaries.append(row)
    return {
        'study': 'profile-cluster summary of paired model-mismatch baselines; no CNN outcomes',
        'source_seed_block': result.get('evaluation_seed_block'),
        'source_profiles': len(result.get('profiles', [])),
        'bootstrap_replicates': bootstrap_replicates,
        'controller_names': list(CONTROLLERS),
        'cnn_weights_loaded': False, 'cnn_outcomes_evaluated': False,
        'groups': summaries,
    }


def main():
    parser = argparse.ArgumentParser(description='Paired final/control baseline comparison with model mismatch; no CNN')
    parser.add_argument('--summarize-only', action='store_true',
                        help='aggregate an existing baseline JSON without running simulations')
    parser.add_argument('--input', default=DEFAULT_OUTPUT, help='input baseline JSON for --summarize-only')
    parser.add_argument('--splits', default='final,control')
    parser.add_argument('--replicates', type=int, default=40)
    parser.add_argument('--scenarios', default='S1,S2,S3,S4')
    parser.add_argument('--profiles', help='optional comma-separated selected profile names')
    parser.add_argument('--seed', type=int, default=MODEL_MISMATCH_EVALUATION_SEED)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--output', default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.summarize_only:
        result = summarize_mismatch_baselines(_read_json(args.input))
        output = args.output if args.output != DEFAULT_OUTPUT else SUMMARY_OUTPUT
        os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
        with open(output, 'w', encoding='utf-8') as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2)
        print(f"groups={len(result['groups'])}; profiles={result['source_profiles']}; saved={output}")
        return 0
    result = run_mismatch_baselines(
        tuple(value.strip() for value in args.splits.split(',') if value.strip()),
        args.replicates,
        tuple(value.strip() for value in args.scenarios.split(',') if value.strip()),
        profile_names=tuple(value.strip() for value in args.profiles.split(',') if value.strip())
        if args.profiles else None,
        seed=args.seed, workers=args.workers)
    try:
        result['git_commit'] = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        result['git_commit'] = None
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(f"profiles={len(result['profiles'])}; controllers={len(CONTROLLERS)}; "
          f"episodes={len(result['profiles']) * len(result['scenarios']) * result['replicates_per_profile_scenario']}; "
          f"cnn_evaluated={result['cnn_outcomes_evaluated']}; saved={args.output}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())