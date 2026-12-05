"""Development-only RLS-PID hyperparameter freeze with a CNN-matched step budget."""
from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np

import closed_loop as CL
import ode_scenarios as Sc
import plant_equations as O
from config import N_PARAMS, T_TOTAL
from tools.scalability_profiles import stage4_profile_registry
from tools.screen_stage4_baselines import (
    _batch_params,
    _metrics_batch,
    _response_mask,
)
from tools.stage4_hybrid_benchmark import (
    DelayedActuator,
    _load_base_pid,
    _pid,
    nominal_rls_reference,
    profile_fingerprint,
)
from hybrid_controller import RLSAdaptivePID

SCENARIOS = ('S1', 'S2', 'S3', 'S4')
DISTURBANCE_SCENARIOS = ('S1', 'S2', 'S3')
DEVELOPMENT_PROFILE_NAMES = (
    'authority_x2p5_delay_3',
    'coupling_x4_slow_delay_2',
    'combined_authority_coupling_delay_3',
    'deadtime_only_final_2',
)
FORGETTING_FACTORS = (0.98, 0.99, 0.995)
ADAPTATION_DEADBANDS = (0.08, 0.12, 0.16)
EXCITATION_THRESHOLDS = (0.01, 0.02, 0.05)
GAIN_SCALE_BOUNDS = (0.5, 2.0)
INITIAL_COVARIANCE = 100.0
REFERENCE_SEED = 8_250_000
DEVELOPMENT_SEED = 9_700_000
REPLICATES_PER_PROFILE_SCENARIO = 9
ENVIRONMENTS_PER_UPDATE = 64
DECISIONS_PER_EPISODE = T_TOTAL - 1
NETWORK_RUN_TRANSITIONS = 20 * ENVIRONMENTS_PER_UPDATE * DECISIONS_PER_EPISODE
RLS_CONFIGS = tuple(
    {'forgetting_factor': ff, 'adaptation_deadband': deadband,
     'excitation_min': excitation, 'scale_bounds': GAIN_SCALE_BOUNDS,
     'initial_covariance': INITIAL_COVARIANCE}
    for ff, deadband, excitation in itertools.product(
        FORGETTING_FACTORS, ADAPTATION_DEADBANDS, EXCITATION_THRESHOLDS))
FROZEN_DEVELOPMENT_CONFIG = {
    'forgetting_factor': 0.99,
    'adaptation_deadband': 0.12,
    'excitation_min': 0.02,
    'scale_bounds': GAIN_SCALE_BOUNDS,
    'initial_covariance': INITIAL_COVARIANCE,
}
RLS_TRANSITIONS = (len(RLS_CONFIGS) * len(DEVELOPMENT_PROFILE_NAMES) * len(SCENARIOS)
                   * REPLICATES_PER_PROFILE_SCENARIO * DECISIONS_PER_EPISODE)
DEFAULT_OUTPUT = os.path.join(ROOT, 'diagnostics', 'stage4_rls_development_tuning.json')


def _episode_seeds(profile_index, scenario_index, replicates):
    return [DEVELOPMENT_SEED + profile_index * 100_000 + scenario_index * 1_000 + repeat
            for repeat in range(replicates)]


def _evaluate_config(config, profiles, fixed_gains, reference, replicates):
    rows = []
    for profile_index, profile in enumerate(profiles):
        for scenario_index, scenario in enumerate(SCENARIOS):
            disturbance_one = Sc.scenario(scenario)
            disturbance = np.repeat(disturbance_one, replicates, axis=0)
            response = _response_mask(profile, disturbance_one)
            seeds = _episode_seeds(profile_index, scenario_index, replicates)
            noise = np.stack([
                np.random.default_rng(seed).standard_normal((T_TOTAL, N_PARAMS))
                for seed in seeds
            ])
            params = _batch_params(profile['P'], replicates)
            controllers = {
                'pid_shaft_fixed': DelayedActuator(
                    _pid(fixed_gains), profile['actuator_delay_ticks']),
                'pid_shaft_rls_adaptive': DelayedActuator(
                    RLSAdaptivePID(
                        _pid(fixed_gains), reference,
                        forgetting_factor=config['forgetting_factor'],
                        scale_bounds=config['scale_bounds'],
                        adaptation_deadband=config['adaptation_deadband'],
                        excitation_min=config['excitation_min'],
                        initial_covariance=config['initial_covariance']),
                    profile['actuator_delay_ticks']),
            }
            metrics = {}
            for label, controller in controllers.items():
                env = CL.simulate_batch(O.BASE_PRODUCT, disturbance, noise, controller, P=params)
                metrics[label] = _metrics_batch(profile, scenario, env, response)
            for repeat, seed in enumerate(seeds):
                rows.append({
                    'profile': profile['name'], 'profile_sha256': profile_fingerprint(profile),
                    'mechanism': profile.get('mechanism'), 'scenario': scenario,
                    'replicate': repeat, 'seed': seed,
                    **{label: {metric: float(values[repeat]) for metric, values in data.items()}
                       for label, data in metrics.items()},
                })

    active_rows = [row for row in rows if row['scenario'] in DISTURBANCE_SCENARIOS]
    quiet_rows = [row for row in rows if row['scenario'] == 'S4']
    ratios = [row['pid_shaft_rls_adaptive']['IAE'] / max(row['pid_shaft_fixed']['IAE'], 1e-12)
              for row in active_rows]
    fa_differences = [row['pid_shaft_rls_adaptive']['FA'] - row['pid_shaft_fixed']['FA']
                      for row in quiet_rows]
    static_differences = [row['pid_shaft_rls_adaptive']['static'] - row['pid_shaft_fixed']['static']
                          for row in active_rows]
    log_iae_ratio = float(np.log(np.maximum(ratios, 1e-12)).mean())
    fa_difference = float(np.mean(fa_differences))
    objective = log_iae_ratio + fa_difference
    return {
        'configuration': {**config, 'scale_bounds': list(config['scale_bounds'])},
        'log_mean_IAE_ratio_RLS_over_fixed_PID_S1_S3': log_iae_ratio,
        'geometric_mean_IAE_ratio_RLS_over_fixed_PID_S1_S3': float(np.exp(log_iae_ratio)),
        'mean_FA_difference_RLS_minus_fixed_PID_S4': fa_difference,
        'mean_static_difference_RLS_minus_fixed_PID_S1_S3': float(np.mean(static_differences)),
        'development_selection_objective': objective,
        'episodes': len(rows), 'environment_transitions_RLS': len(rows) * DECISIONS_PER_EPISODE,
        'records': rows,
    }


def run_rls_development_tuning(candidate_configs=RLS_CONFIGS, profile_names=DEVELOPMENT_PROFILE_NAMES,
                               replicates=REPLICATES_PER_PROFILE_SCENARIO):
    registry = stage4_profile_registry()
    development = registry['development']
    missing = sorted(set(profile_names) - set(development))
    if missing:
        raise ValueError(f'RLS tuning profiles must be predeclared development profiles: {missing}')
    if not candidate_configs or replicates < 1:
        raise ValueError('candidate_configs and replicates must be non-empty/positive')
    profiles = [development[name] for name in profile_names]
    fixed_gains, fixed_path = _load_base_pid()
    reference = nominal_rls_reference(O.product_params(O.BASE_PRODUCT, 1), seed=REFERENCE_SEED)
    results = [_evaluate_config(config, profiles, fixed_gains, reference, replicates)
               for config in candidate_configs]
    selected_index = min(range(len(results)), key=lambda index: (
        results[index]['development_selection_objective'],
        results[index]['mean_FA_difference_RLS_minus_fixed_PID_S4'],
        index))
    selected = results[selected_index]
    transitions = len(candidate_configs) * len(profiles) * len(SCENARIOS) * replicates * DECISIONS_PER_EPISODE
    return {
        'study': 'RLS-PID hyperparameter selection on development profiles only; no CNN/checkpoint access',
        'protocol_version': 1,
        'cnn_weights_loaded': False, 'cnn_outcomes_evaluated': False,
        'split': 'development', 'profile_names': list(profile_names),
        'profile_fingerprints': {profile['name']: profile_fingerprint(profile) for profile in profiles},
        'scenarios': list(SCENARIOS), 'replicates_per_profile_scenario': replicates,
        'candidate_grid': {'forgetting_factor': FORGETTING_FACTORS,
                           'adaptation_deadband': ADAPTATION_DEADBANDS,
                           'excitation_min': EXCITATION_THRESHOLDS,
                           'gain_scale_bounds': list(GAIN_SCALE_BOUNDS),
                           'initial_covariance': INITIAL_COVARIANCE},
        'reference_model': {'seed': REFERENCE_SEED,
                            'source': 'frozen tick-40 linearization of base shaft with deterministic PRBS'},
        'fixed_pid_source': os.path.relpath(fixed_path, ROOT),
        'candidate_count': len(candidate_configs),
        'transitions_per_candidate': len(profiles) * len(SCENARIOS) * replicates * DECISIONS_PER_EPISODE,
        'total_RLS_environment_transitions': transitions,
        'three_run_CNN_environment_transition_budget': 3 * NETWORK_RUN_TRANSITIONS,
        'budget_ratio_RLS_over_three_runs_CNN': transitions / (3 * NETWORK_RUN_TRANSITIONS),
        'selection_rule': 'minimize mean log IAE ratio on S1-S3 plus mean FA difference on S4; tie-break by lower FA, then grid order',
        'selected_candidate_index': selected_index,
        'selected_configuration': selected['configuration'],
        'selected_development_metrics': {key: value for key, value in selected.items()
                                         if key not in ('records', 'configuration')},
        'candidate_results': [{key: value for key, value in row.items() if key != 'records'}
                              for row in results],
    }


def main():
    parser = argparse.ArgumentParser(description='Freeze RLS-PID parameters on development data only')
    parser.add_argument('--replicates', type=int, default=REPLICATES_PER_PROFILE_SCENARIO)
    parser.add_argument('--output', default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = run_rls_development_tuning(replicates=args.replicates)
    try:
        result['git_commit'] = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        result['git_commit'] = None
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(f"candidates={result['candidate_count']}; transitions={result['total_RLS_environment_transitions']}; "
          f"network_3run_budget={result['three_run_CNN_environment_transition_budget']}; "
          f"selected={result['selected_configuration']}; score="
          f"{result['selected_development_metrics']['development_selection_objective']:.6f}")
    print(f"saved: {args.output}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())