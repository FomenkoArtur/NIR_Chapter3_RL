"""PID-only screening for predeclared Stage-4 profiles; never loads CNN weights."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np

import closed_loop as CL
import ode_regulators as R
import ode_scenarios as Sc
import plant_equations as O
from config import DELTA, G, N_CONS, N_PARAMS, T_OBS, T_START, T_TOTAL
from gui.ahp_weights import weighted_k
from plant_batch import S_MIN
from tools.scalability_profiles import (measurement_noise, sensor_arguments,
                                        stage4_profile_registry)
from tools.stage4_hybrid_benchmark import (DelayedActuator, _load_base_pid, _pid,
                                           profile_fingerprint)
from tools.validate_graphs import gate as official_gate
from tools import validate_graphs as VG

SCENARIOS = ('S1', 'S2', 'S3', 'S4')
DISTURBANCE_SCENARIOS = ('S1', 'S2', 'S3')
CONTROL_SELECTION_SCENARIOS = ('S1', 'S3')
MIN_PROFILE_CLUSTERS = 8
DEFAULT_REPLICATES = 40
DEFAULT_BOOTSTRAP_REPLICATES = 5000
SCREEN_SEED = 10_500_000
RETUNE_SEED = 30_000_000
RETUNE_CANDIDATES = 128


def _batch_params(params, count):
    return {key: np.broadcast_to(value, (count,) + value.shape[1:]).copy()
            for key, value in params.items()}


def _response_mask(profile, disturbance):
    zero = np.zeros_like(disturbance)
    env = CL.simulate_batch(O.BASE_PRODUCT, disturbance, zero, P=profile['P'])
    active = np.flatnonzero(np.max(np.abs(disturbance[0]), axis=1) > 0.0)
    onset = int(active[0]) if active.size else T_START
    effect = np.max(np.abs(env.Y_TRUE[0, onset:]), axis=0)
    return effect > VG.RESP_EPS


def _metrics_batch(profile, scenario, env, response):
    error = 0.5 * np.tanh(env.Y_TRUE / (2.0 * S_MIN))
    k_error = weighted_k(error)
    tail = slice(T_TOTAL - VG.TAIL_STATIC, T_TOTAL)
    static_k = np.abs(k_error[:, tail].mean(axis=1))
    static_channel = (np.abs(error[:, tail][:, :, response].mean(axis=1)).max(axis=1)
                      if response.any() else np.zeros(env.B))
    static = np.maximum(static_k, static_channel)

    observed = np.abs(error[:, T_START:T_START + T_OBS][:, :, response])
    ts = np.full(env.B, float(T_OBS))
    if response.any() and observed.shape[1] >= N_CONS:
        for index in range(env.B):
            in_band = (observed[index] <= DELTA).all(axis=1)
            settled = np.lib.stride_tricks.sliding_window_view(in_band, N_CONS).all(axis=1)
            if settled.any():
                ts[index] = float(settled.argmax())

    segment = k_error[:, T_START:T_START + T_OBS]
    sign = np.sign(segment[:, :5].mean(axis=1))
    peak = np.abs(segment[:, :max(5, min(T_OBS, 20))]).max(axis=1)
    peak = np.where(peak > 0.0, peak, 1.0)
    os_value = np.maximum(0.0, (-sign[:, None] * segment).max(axis=1)) / peak
    os_value = np.where(sign != 0.0, os_value, 0.0)

    quiet = ~response
    if quiet.any():
        quiet_actions = np.abs(env.U[:, T_TOTAL - VG.TAIL_FA:, :][:, :, quiet])
        fa = (quiet_actions > VG.U_FA).any(axis=2).mean(axis=1)
    else:
        fa = np.zeros(env.B)
    max_u = np.abs(env.U[:, T_TOTAL - VG.TAIL_FA:]).max(axis=(1, 2))
    return {
        'IAE': np.abs(env.Y_TRUE[:, T_START:]).sum(axis=(1, 2)),
        'static': static, 'Ts': ts, 'OS': os_value, 'FA': fa, 'max_u': max_u,
    }


def _paired_screen_interval(fixed, retuned, bootstrap_replicates, seed):
    fixed, retuned = np.asarray(fixed, dtype=float), np.asarray(retuned, dtype=float)
    if fixed.shape != retuned.shape or fixed.ndim != 1 or fixed.size < 2:
        raise ValueError('paired screening data must be equal-length vectors with at least two pairs')
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, fixed.size, size=(bootstrap_replicates, fixed.size))

    def interval(samples):
        return [float(value) for value in np.quantile(samples, (0.025, 0.975))]

    if np.any(fixed <= 0.0) or np.any(retuned <= 0.0):
        ratio = {'estimate': None, 'ci95': [None, None],
                 'one_sided_95': {'lower': None, 'upper': None}, 'half_width': None,
                 'status': 'UNDEFINED_NONPOSITIVE_IAE'}
    else:
        log_ratio_samples = np.log(fixed / retuned)
        estimate = float(np.exp(log_ratio_samples.mean()))
        ratio_boot = np.exp(log_ratio_samples[indices].mean(axis=1))
        bounds = interval(ratio_boot)
        ratio = {'estimate': estimate, 'ci95': bounds,
                 'one_sided_95': {'lower': float(np.quantile(ratio_boot, 0.05)),
                                  'upper': float(np.quantile(ratio_boot, 0.95))},
                 'half_width': float(max(estimate - bounds[0], bounds[1] - estimate)),
                 'status': 'ESTIMATED'}

    difference = fixed - retuned
    difference_boot = difference[indices].mean(axis=1)
    diff_bounds = interval(difference_boot)
    diff = {'estimate': float(difference.mean()), 'ci95': diff_bounds,
            'one_sided_95': {'lower': float(np.quantile(difference_boot, 0.05)),
                             'upper': float(np.quantile(difference_boot, 0.95))}}
    return {'ratio_fixed_over_retuned': ratio, 'difference_fixed_minus_retuned': diff}


def _noninferiority_status(bounds, margin):
    lower, upper = bounds['lower'], bounds['upper']
    if lower is None or upper is None:
        return 'INCONCLUSIVE'
    if upper <= margin:
        return 'NONINFERIOR'
    if lower > margin:
        return 'INFERIOR'
    return 'INCONCLUSIVE'


def _control_selection_status(per_scenario):
    return {
        scenario: {metric: per_scenario[scenario]['pid_only_relative_status'][metric]
                   for metric in ('IAE', 'static')}
        for scenario in CONTROL_SELECTION_SCENARIOS
    }


def _control_selection_pass(selection_status):
    return all(status == 'NONINFERIOR'
               for scenario_metrics in selection_status.values()
               for status in scenario_metrics.values())


def _baseline_gap(fixed, retuned, bootstrap_replicates, seed):
    fixed, retuned = np.asarray(fixed, dtype=float), np.asarray(retuned, dtype=float)
    fixed_mean, retuned_mean = float(fixed.mean()), float(retuned.mean())
    gap = fixed_mean - retuned_mean
    eligible = fixed_mean > 0.0 and gap >= 0.10 * fixed_mean
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, fixed.size, size=(bootstrap_replicates, fixed.size))
    gap_difference = (fixed - retuned)[indices].mean(axis=1)
    lower = float(np.quantile(gap_difference, 0.05))
    return {
        'fixed_mean_IAE': fixed_mean, 'retuned_mean_IAE': retuned_mean,
        'fixed_minus_retuned_IAE': gap,
        'relative_baseline_gap': gap / fixed_mean if fixed_mean > 0.0 else None,
        'paired_gap_lower_one_sided_95': lower,
        'eligible_by_pid_only_rule': bool(eligible and lower > 0.0),
    }


def _evaluate_profile(profile, profile_index, fixed_gains, replicates,
                      pid_candidates, bootstrap_replicates, seed, retune_seed_base):
    name = profile['name']
    fingerprint = profile_fingerprint(profile)
    retuned_seed = int(retune_seed_base + profile_index)
    retuned_pid = R.tune_pid_for_params(
        profile['P'], n_cand=pid_candidates, seed=retuned_seed,
        actuator_delay=profile['actuator_delay_ticks'],
        actuator_lag_ticks=profile.get('actuator_lag_ticks', 0.0),
        sensor_bias=(profile.get('sensor_model') or {}).get('bias'),
        sensor_quantization=(profile.get('sensor_model') or {}).get('quantization_step'),
        noise_rho=(profile.get('sensor_model') or {}).get('colored_noise_rho', 0.0))
    per_scenario = {}
    records = []
    scenario_metrics = {'pid_shaft_fixed': {}, 'pid_profile_retuned': {}}

    for scenario_index, scenario in enumerate(SCENARIOS):
        disturbance_one = Sc.scenario(scenario)
        disturbance = np.repeat(disturbance_one, replicates, axis=0)
        response = _response_mask(profile, disturbance_one)
        seeds = np.asarray([seed + profile_index * 100_000 + scenario_index * 1_000 + rep
                            for rep in range(replicates)], dtype=np.int64)
        noise = measurement_noise(profile, seeds, T_TOTAL, N_PARAMS)
        batch_p = _batch_params(profile['P'], replicates)
        by_controller = {}
        for controller_name, gains in (('pid_shaft_fixed', fixed_gains),
                                       ('pid_profile_retuned', retuned_pid)):
            controller = DelayedActuator(
                _pid(gains), profile['actuator_delay_ticks'],
                lag_ticks=profile.get('actuator_lag_ticks', 0.0))
            env = CL.simulate_batch(O.BASE_PRODUCT, disturbance, noise, controller,
                                    P=batch_p, **sensor_arguments(profile))
            metrics = _metrics_batch(profile, scenario, env, response)
            by_controller[controller_name] = metrics
            scenario_metrics[controller_name][scenario] = metrics
            for replicate, value in enumerate(seeds):
                row = {metric: float(values[replicate]) for metric, values in metrics.items()}
                row.update({
                    'split': profile['split'], 'profile': name, 'profile_sha256': fingerprint,
                    'mechanism': profile.get('mechanism'), 'scenario': scenario,
                    'replicate': replicate, 'seed': int(value), 'controller': controller_name,
                    'status': 'evaluated',
                })
                records.append(row)

        fixed_mean = {key: float(values.mean()) for key, values in by_controller['pid_shaft_fixed'].items()}
        retuned_mean = {key: float(values.mean()) for key, values in by_controller['pid_profile_retuned'].items()}
        fixed_checks = official_gate(scenario, fixed_mean)
        comparison = _paired_screen_interval(
            by_controller['pid_shaft_fixed']['IAE'],
            by_controller['pid_profile_retuned']['IAE'],
            bootstrap_replicates, seed + profile_index * 1000 + scenario_index)
        fa_comparison = _paired_screen_interval(
            by_controller['pid_shaft_fixed']['FA'], by_controller['pid_profile_retuned']['FA'],
            bootstrap_replicates, seed + profile_index * 1000 + scenario_index + 100_000)
        static_comparison = _paired_screen_interval(
            by_controller['pid_shaft_fixed']['static'], by_controller['pid_profile_retuned']['static'],
            bootstrap_replicates, seed + profile_index * 1000 + scenario_index + 200_000)
        per_scenario[scenario] = {
            'fixed_pid_means': fixed_mean, 'retuned_pid_means': retuned_mean,
            'fixed_pid_absolute_gates': [
                {'metric': check[0], 'value': check[1], 'limit': check[2], 'pass': check[3]}
                for check in fixed_checks],
            'fixed_pid_absolute_pass': bool(all(check[3] for check in fixed_checks)),
            'fixed_vs_retuned_IAE': comparison['ratio_fixed_over_retuned'],
            'fixed_minus_retuned_FA': fa_comparison['difference_fixed_minus_retuned'],
            'fixed_minus_retuned_static': static_comparison['difference_fixed_minus_retuned'],
            'pid_only_relative_status': {
                'IAE': (_noninferiority_status(comparison['ratio_fixed_over_retuned']['one_sided_95'], 1.05)
                        if scenario in DISTURBANCE_SCENARIOS else 'NOT_APPLICABLE_S4'),
                'FA': _noninferiority_status(fa_comparison['difference_fixed_minus_retuned']['one_sided_95'], 0.01),
                'static': (_noninferiority_status(static_comparison['difference_fixed_minus_retuned']['one_sided_95'], 0.005)
                           if scenario in DISTURBANCE_SCENARIOS else 'NOT_APPLICABLE_S4'),
            },
        }
        if scenario in DISTURBANCE_SCENARIOS:
            per_scenario[scenario]['h2_baseline_gap'] = _baseline_gap(
                by_controller['pid_shaft_fixed']['IAE'],
                by_controller['pid_profile_retuned']['IAE'], bootstrap_replicates,
                seed + profile_index * 1000 + scenario_index + 300_000)

    aggregate_fixed_iae = np.mean(np.stack([
        scenario_metrics['pid_shaft_fixed'][scenario]['IAE'] for scenario in DISTURBANCE_SCENARIOS]), axis=0)
    aggregate_retuned_iae = np.mean(np.stack([
        scenario_metrics['pid_profile_retuned'][scenario]['IAE'] for scenario in DISTURBANCE_SCENARIOS]), axis=0)
    aggregate_fixed_static = np.mean(np.stack([
        scenario_metrics['pid_shaft_fixed'][scenario]['static'] for scenario in DISTURBANCE_SCENARIOS]), axis=0)
    aggregate_retuned_static = np.mean(np.stack([
        scenario_metrics['pid_profile_retuned'][scenario]['static'] for scenario in DISTURBANCE_SCENARIOS]), axis=0)
    aggregate_fixed_fa = np.mean(np.stack([
        scenario_metrics['pid_shaft_fixed'][scenario]['FA'] for scenario in SCENARIOS]), axis=0)
    aggregate_retuned_fa = np.mean(np.stack([
        scenario_metrics['pid_profile_retuned'][scenario]['FA'] for scenario in SCENARIOS]), axis=0)
    aggregate_iae = _paired_screen_interval(aggregate_fixed_iae, aggregate_retuned_iae,
                                            bootstrap_replicates, seed + profile_index + 400_000)
    aggregate_static = _paired_screen_interval(aggregate_fixed_static, aggregate_retuned_static,
                                               bootstrap_replicates, seed + profile_index + 500_000)
    aggregate_fa = _paired_screen_interval(aggregate_fixed_fa, aggregate_retuned_fa,
                                           bootstrap_replicates, seed + profile_index + 600_000)
    absolute_gates_pass = all(item['fixed_pid_absolute_pass'] for item in per_scenario.values())
    h1_screen_status = {
        scenario: per_scenario[scenario]['pid_only_relative_status'] for scenario in SCENARIOS
    }
    relative_h1_screen_pass = all(
        status == 'NONINFERIOR'
        for scenario, metrics in h1_screen_status.items()
        for metric, status in metrics.items()
        if not (scenario == 'S4' and metric != 'FA'))
    control_selection_status = _control_selection_status(per_scenario)
    control_selected_by_scenario = {
        scenario: all(status == 'NONINFERIOR' for status in control_selection_status[scenario].values())
        for scenario in CONTROL_SELECTION_SCENARIOS
    }
    control_selection_pass = any(control_selected_by_scenario.values())
    control_profile_selected = bool(profile.get('control_screening_required')
                                    and control_selection_pass)
    for row in records:
        row['control_profile_selected'] = control_profile_selected
        row['control_case_eligible'] = bool(profile.get('control_screening_required')
                                            and control_selected_by_scenario.get(row['scenario'], False))
    return {
        'profile': name, 'split': profile['split'], 'profile_sha256': fingerprint,
        'mechanism': profile.get('mechanism'), 'actuator_delay_ticks': int(profile['actuator_delay_ticks']),
        'actuator_lag_ticks': float(profile.get('actuator_lag_ticks', 0.0)),
        'sensor_model': profile.get('sensor_model'),
        'control_screening_required': bool(profile.get('control_screening_required', False)),
        'validation_role': profile.get('validation_role'),
        'replicates': replicates, 'retune_seed': retuned_seed,
        'retuned_pid_candidates': pid_candidates,
        'retuned_pid_gains': {key: np.asarray(getattr(retuned_pid, key)).tolist()
                              for key in ('kp', 'ki', 'kd')},
        'per_scenario': per_scenario,
        'control_pid_only_eligibility': bool(profile['split'] in ('control', 'validation')
                                             and profile.get('control_screening_required')
                                             and control_selection_pass),
        'control_screen_components': {
            'fixed_pid_absolute_gates_pass_reference_only': absolute_gates_pass,
            'fixed_vs_retuned_IAE': aggregate_iae['ratio_fixed_over_retuned'],
            'fixed_minus_retuned_static': aggregate_static['difference_fixed_minus_retuned'],
            'fixed_minus_retuned_FA': aggregate_fa['difference_fixed_minus_retuned'],
            'relative_control_selection_pass': bool(control_selection_pass),
            'relative_control_selection_by_scenario': control_selection_status,
            'selected_by_scenario': control_selected_by_scenario,
            'relative_all_H1_margins_pass_including_FA': bool(relative_h1_screen_pass),
            'relative_noninferiority_by_scenario': h1_screen_status,
        },
        'h1_precision_proxy': {
            'fixed_vs_retuned_IAE_ratio_ci_half_width': aggregate_iae['ratio_fixed_over_retuned']['half_width'],
            'target_half_width': 0.03,
            'precision_target_met': bool(aggregate_iae['ratio_fixed_over_retuned']['half_width'] <= 0.03),
            'interpretation': 'baseline-only precision proxy; not a power guarantee for an unobserved CNN effect',
        },
        'episode_records': records,
    }


def _evaluate_profile_task(task):
    return _evaluate_profile(*task)


def run_pid_only_screen(splits=('final', 'control'), replicates=DEFAULT_REPLICATES,
                        pid_candidates=RETUNE_CANDIDATES,
                        bootstrap_replicates=DEFAULT_BOOTSTRAP_REPLICATES,
                        seed=SCREEN_SEED, workers=1, profile_names=None,
                        profile_index_offset=0, retune_seed_base=RETUNE_SEED,
                        include_validation_extrapolation=False, extra_profiles=None):
    """Evaluate fixed/retuned PID only; this function accepts no actor or checkpoint."""
    allowed = {'validation', 'final', 'control'}
    if not splits or any(split not in allowed for split in splits):
        raise ValueError(f'PID-only screen supports only {sorted(allowed)}')
    if replicates < 2 or pid_candidates < 1 or bootstrap_replicates < 200 or workers < 1:
        raise ValueError('need >=2 paired seeds, positive PID candidates and >=200 bootstrap draws')
    registry = stage4_profile_registry()
    fixed_gains, fixed_path = _load_base_pid()
    tasks = []
    requested_names = None if profile_names is None else set(profile_names)
    found_names = set()
    index = 0
    for split in splits:
        split_profiles = list(registry[split].values())
        if split == 'validation':
            split_profiles.extend(extra_profiles or ())
        for profile in split_profiles:
            if profile.get('split') != split:
                continue
            profile_index = profile_index_offset + index
            index += 1
            if requested_names is not None and profile['name'] not in requested_names:
                continue
            if (split == 'validation' and not include_validation_extrapolation
                    and not profile.get('control_screening_required')):
                continue
            found_names.add(profile['name'])
            tasks.append((profile, profile_index, fixed_gains, replicates, pid_candidates,
                          bootstrap_replicates, seed, retune_seed_base))
    if requested_names is not None and found_names != requested_names:
        missing = sorted(requested_names - found_names)
        raise ValueError(f'profile names not found in selected splits: {missing}')
    if workers == 1:
        summaries = [_evaluate_profile_task(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            summaries = list(executor.map(_evaluate_profile_task, tasks))

    final_gap_counts = {scenario: 0 for scenario in DISTURBANCE_SCENARIOS}
    control_candidates, control_eligible = 0, 0
    control_eligible_by_scenario = {scenario: 0 for scenario in CONTROL_SELECTION_SCENARIOS}
    by_mechanism = {}
    for row in summaries:
        if row['split'] == 'final':
            mechanism = row['mechanism'] or 'unlabelled'
            by_mechanism.setdefault(mechanism, {'profiles': 0, 'eligible_by_scenario': {}}
                                    )['profiles'] += 1
            for scenario in DISTURBANCE_SCENARIOS:
                eligible = row['per_scenario'][scenario]['h2_baseline_gap']['eligible_by_pid_only_rule']
                by_mechanism[mechanism]['eligible_by_scenario'][scenario] = (
                    by_mechanism[mechanism]['eligible_by_scenario'].get(scenario, 0) + int(eligible))
                final_gap_counts[scenario] += int(eligible)
        if row['split'] == 'control' and row.get('control_screen_components'):
            control_candidates += 1
            control_eligible += int(row['control_pid_only_eligibility'])
            for scenario, is_eligible in row['control_screen_components']['selected_by_scenario'].items():
                control_eligible_by_scenario[scenario] += int(is_eligible)

    return {
        'study': 'Stage 4 PID-only baseline screening; no CNN/checkpoint imported or evaluated',
        'protocol_version': 1, 'splits': list(splits), 'scenarios': list(SCENARIOS),
        'cnn_weights_loaded': False, 'cnn_outcomes_evaluated': False,
        'fixed_pid_source': os.path.relpath(fixed_path, ROOT),
        'replicates_per_profile_scenario': replicates,
        'evaluation_class': ('PREREGISTERED_BASELINE_SCREEN' if replicates >= 40 else 'EXECUTION_SMOKE_ONLY'),
        'preregistered_replicate_minimum_met': replicates >= 40,
        'retuned_pid_candidates': pid_candidates,
        'workers': workers,
        'retune_seed_base': retune_seed_base,
        'include_validation_extrapolation': bool(include_validation_extrapolation),
        'profile_index_offset': int(profile_index_offset),
        'selected_profile_names': [task[0]['name'] for task in tasks],
        'bootstrap_replicates': bootstrap_replicates, 'seed_block': seed,
        'minimum_profile_clusters': MIN_PROFILE_CLUSTERS,
        'final_h2_eligible_profiles_by_scenario': final_gap_counts,
        'final_minimum_met': all(value >= MIN_PROFILE_CLUSTERS for value in final_gap_counts.values()),
        'control_candidate_profiles': control_candidates,
        'control_pid_only_eligible_profiles': control_eligible,
        'control_eligible_profiles_by_scenario': control_eligible_by_scenario,
        'control_minimum_met': control_eligible >= MIN_PROFILE_CLUSTERS,
        'final_profiles_by_mechanism': by_mechanism,
        'profiles': summaries,
    }


def merge_pid_only_screen_reports(existing, addition):
    """Merge disjoint PID-only profile runs and recompute pre-CNN eligibility."""
    if any(item.get('cnn_weights_loaded') or item.get('cnn_outcomes_evaluated')
           for item in (existing, addition)):
        raise ValueError('only PID-only reports can be merged for baseline screening')
    profiles = list(existing.get('profiles', []))
    fingerprints = {profile['profile_sha256'] for profile in profiles}
    for profile in addition.get('profiles', []):
        if profile['profile_sha256'] in fingerprints:
            raise ValueError(f"duplicate profile fingerprint in PID-only reports: {profile['profile']}")
        fingerprints.add(profile['profile_sha256'])
        profiles.append(profile)
    merged = dict(existing)
    merged['profiles'] = profiles
    merged['splits'] = sorted({row['split'] for row in profiles})
    merged['merged_source_commits'] = list(dict.fromkeys(
        value for value in (existing.get('git_commit'), addition.get('git_commit')) if value))
    final_gap_counts = {scenario: 0 for scenario in DISTURBANCE_SCENARIOS}
    for profile in profiles:
        if profile['split'] != 'final':
            continue
        for scenario in DISTURBANCE_SCENARIOS:
            final_gap_counts[scenario] += int(
                profile['per_scenario'][scenario]['h2_baseline_gap']['eligible_by_pid_only_rule'])
    merged['final_h2_eligible_profiles_by_scenario'] = final_gap_counts
    merged['final_minimum_met'] = all(value >= MIN_PROFILE_CLUSTERS for value in final_gap_counts.values())
    merged['replicates_per_profile_scenario'] = min(
        profile['replicates'] for profile in profiles) if profiles else 0
    return reclassify_pid_only_screen(merged)


def reclassify_pid_only_screen(result):
    """Apply the locked IAE/static-only PID profile eligibility rule to recorded PID rows."""
    if result.get('cnn_weights_loaded') or result.get('cnn_outcomes_evaluated'):
        raise ValueError('reclassification accepts PID-only reports only')
    eligible_control = 0
    control_candidates = 0
    eligible_by_scenario = {scenario: 0 for scenario in CONTROL_SELECTION_SCENARIOS}
    validation_control_candidates = 0
    validation_control_eligible = 0
    validation_control_by_scenario = {scenario: 0 for scenario in CONTROL_SELECTION_SCENARIOS}
    selected_for_fa = set()
    for profile in result.get('profiles', []):
        profile['control_selection_applied'] = False
        if profile.get('split') == 'control' or profile.get('control_screening_required'):
            is_control = profile.get('split') == 'control'
            is_validation_control = (profile.get('split') == 'validation'
                                     and profile.get('control_screening_required'))
            control_candidates += int(is_control)
            validation_control_candidates += int(is_validation_control)
            selection_status = _control_selection_status(profile['per_scenario'])
            selected_by_scenario = {
                scenario: all(status == 'NONINFERIOR' for status in selection_status[scenario].values())
                for scenario in CONTROL_SELECTION_SCENARIOS
            }
            selected = any(selected_by_scenario.values())
            profile['control_pid_only_eligibility'] = bool(selected)
            profile['control_pid_only_eligible_by_scenario'] = selected_by_scenario
            profile['control_screening_required'] = True
            profile['control_selection_applied'] = True
            profile['control_screen_components'] = {
                'selection_metrics': ['IAE ratio fixed/retuned ≤ 1.05',
                                      'static difference fixed-retuned ≤ 0.005'],
                'selection_scenarios': list(DISTURBANCE_SCENARIOS),
                'relative_control_selection_pass': bool(selected),
                'relative_control_selection_by_scenario': selection_status,
                'selected_by_scenario': selected_by_scenario,
                'absolute_gates_are_reference_only': True,
                'FA_is_not_used_for_profile_selection': True,
                'relative_all_H1_margins_pass_including_FA': all(
                    status == 'NONINFERIOR'
                    for metrics in profile['per_scenario'].values()
                    for status in metrics['pid_only_relative_status'].values()
                    if status != 'NOT_APPLICABLE_S4'),
            }
            if is_control:
                eligible_control += int(selected)
                selected_for_fa.add(profile['profile']) if selected else None
                for scenario, is_eligible in selected_by_scenario.items():
                    eligible_by_scenario[scenario] += int(is_eligible)
            if is_validation_control:
                validation_control_eligible += int(selected)
                for scenario, is_eligible in selected_by_scenario.items():
                    validation_control_by_scenario[scenario] += int(is_eligible)
    result['control_candidate_profiles'] = control_candidates
    result['control_pid_only_eligible_profiles'] = eligible_control
    result['control_eligible_profiles_by_scenario'] = eligible_by_scenario
    result['control_minimum_met'] = len(selected_for_fa) >= MIN_PROFILE_CLUSTERS
    result['validation_control_candidate_profiles'] = validation_control_candidates
    result['validation_control_pid_only_eligible_profiles'] = validation_control_eligible
    result['validation_control_eligible_by_scenario'] = validation_control_by_scenario
    result['validation_control_minimum_met'] = validation_control_eligible >= MIN_PROFILE_CLUSTERS
    final_by_mechanism = {}
    for profile in result.get('profiles', []):
        if profile.get('split') != 'final':
            continue
        mechanism = profile.get('mechanism') or 'unlabelled'
        item = final_by_mechanism.setdefault(
            mechanism, {'profiles': 0, 'eligible_profile_union': 0,
                        'eligible_by_scenario': {scenario: 0 for scenario in DISTURBANCE_SCENARIOS}})
        item['profiles'] += 1
        eligible_by_scenario = {
            scenario: bool(profile['per_scenario'][scenario]['h2_baseline_gap']['eligible_by_pid_only_rule'])
            for scenario in DISTURBANCE_SCENARIOS
        }
        item['eligible_profile_union'] += int(any(eligible_by_scenario.values()))
        for scenario, eligible in eligible_by_scenario.items():
            item['eligible_by_scenario'][scenario] += int(eligible)
    result['final_profiles_by_mechanism'] = final_by_mechanism
    result['final_minimum_met'] = all(
        value['profiles'] >= 8 and value['eligible_profile_union'] >= 8
        for value in final_by_mechanism.values()) and len(final_by_mechanism) == 3
    has_episode_rows = any(profile.get('episode_records') for profile in result.get('profiles', []))
    if has_episode_rows:
        result['h1_precision_proxy_clustered'] = _control_precision_proxy(
            [profile for profile in result.get('profiles', []) if profile.get('split') == 'control'
             and profile.get('control_pid_only_eligibility')],
            bootstrap_replicates=int(result.get('bootstrap_replicates', DEFAULT_BOOTSTRAP_REPLICATES)),
            seed=9_600_000)
    result['selection_rule_applied'] = (
        'PID-only: per-scenario upper one-sided 95% paired bounds for IAE fixed/retuned <= 1.05 '
        'and static fixed-retuned <= 0.005 on S1/S3; select the union of eligible profile clusters; '
        'FA and absolute gates are report-only for selection')
    result['selection_rule_status'] = 'AUTHOR_PREREGISTERED_SUPERVISOR_CONFIRMATION_PENDING'
    return result


def compact_pid_only_screen_report(result):
    """Keep profile-level metrics/provenance while omitting reproducible episode rows."""
    compact = dict(result)
    compact['profiles'] = [
        {key: value for key, value in profile.items() if key != 'episode_records'}
        for profile in result.get('profiles', [])
    ]
    compact['raw_episode_rows_retained'] = False
    compact['raw_episode_rows_note'] = (
        'Per-episode raw rows omitted from this compact artifact; deterministic PID-only runs can be '
        'reproduced from profile fingerprints, seed blocks, and tools/screen_stage4_baselines.py.')
    return compact


def _control_precision_proxy(profiles, bootstrap_replicates, seed):
    """Estimate baseline IAE-ratio precision by profile-cluster then seed bootstrap."""
    clusters = []
    for profile in profiles:
        selected = profile.get('control_pid_only_eligible_by_scenario', {})
        by_scenario = {}
        for scenario in CONTROL_SELECTION_SCENARIOS:
            if not selected.get(scenario):
                continue
            by_controller = {'pid_shaft_fixed': {}, 'pid_profile_retuned': {}}
            for row in profile.get('episode_records', []):
                if row.get('scenario') == scenario and row.get('controller') in by_controller:
                    by_controller[row['controller']][(row['replicate'], row['seed'])] = float(row['IAE'])
            keys = sorted(set(by_controller['pid_shaft_fixed']).intersection(
                by_controller['pid_profile_retuned']))
            fixed = np.asarray([by_controller['pid_shaft_fixed'][key] for key in keys], dtype=float)
            retuned = np.asarray([by_controller['pid_profile_retuned'][key] for key in keys], dtype=float)
            if fixed.size >= 2 and np.all(fixed > 0.0) and np.all(retuned > 0.0):
                by_scenario[scenario] = np.log(fixed / retuned)
        if by_scenario:
            clusters.append(by_scenario)
    if not clusters:
        return {'profile_clusters': 0, 'estimate': None, 'ci95': [None, None],
                'half_width': None, 'target_half_width': 0.03,
                'precision_target_met': False, 'status': 'NO_PID_ONLY_ELIGIBLE_CONTROL_PROFILES'}

    cluster_means = [float(np.mean(np.concatenate(list(cluster.values())))) for cluster in clusters]
    estimate = float(np.exp(np.mean(cluster_means)))
    rng = np.random.default_rng(seed)
    bootstrap = np.empty(bootstrap_replicates, dtype=float)
    for draw in range(bootstrap_replicates):
        selected_clusters = rng.integers(0, len(clusters), size=len(clusters))
        draw_means = []
        for cluster_index in selected_clusters:
            cluster = clusters[int(cluster_index)]
            scenario_means = []
            for values in cluster.values():
                seed_indices = rng.integers(0, len(values), size=len(values))
                scenario_means.append(float(values[seed_indices].mean()))
            draw_means.append(float(np.mean(scenario_means)))
        bootstrap[draw] = np.exp(np.mean(draw_means))
    bounds = [float(value) for value in np.quantile(bootstrap, (0.025, 0.975))]
    half_width = float(max(estimate - bounds[0], bounds[1] - estimate))
    enough_clusters = len(clusters) >= MIN_PROFILE_CLUSTERS
    return {
        'profile_clusters': len(clusters), 'estimate': estimate, 'ci95': bounds,
        'half_width': half_width, 'target_half_width': 0.03,
        'precision_target_met': bool(enough_clusters and half_width <= 0.03),
        'status': 'ESTIMATED' if enough_clusters else 'INSUFFICIENT_PROFILE_CLUSTERS',
        'bootstrap': 'paired profile-cluster resampling, then paired seed resampling within profile/scenario',
        'interpretation': 'PID fixed/retuned baseline proxy; not a power guarantee for an unobserved CNN effect',
    }


def main():
    parser = argparse.ArgumentParser(description='PID-only Stage 4 baseline screening; never reads CNN outcomes')
    parser.add_argument('--splits', default='final,control', help='comma-separated: validation,final,control')
    parser.add_argument('--replicates', type=int, default=DEFAULT_REPLICATES)
    parser.add_argument('--pid-candidates', type=int, default=RETUNE_CANDIDATES)
    parser.add_argument('--bootstrap', type=int, default=DEFAULT_BOOTSTRAP_REPLICATES)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--seed', type=int, default=SCREEN_SEED)
    parser.add_argument('--profiles', help='comma-separated profile names to evaluate within the selected splits')
    parser.add_argument('--profile-index-range', help='zero-based half-open range for control_candidate_NN names, e.g. 48:128')
    parser.add_argument('--profile-index-offset', type=int, default=0)
    parser.add_argument('--retune-seed-base', type=int, default=RETUNE_SEED)
    parser.add_argument('--include-validation-extrapolation', action='store_true',
                        help='also score validation extrapolation profiles for baseline gap denominators')
    parser.add_argument('--merge-existing', help='merge a disjoint existing PID-only report with this run')
    parser.add_argument('--output')
    parser.add_argument('--reclassify-existing', help='reclassify an existing PID-only JSON without rerunning simulations')
    parser.add_argument('--compact', action='store_true',
                        help='omit reproducible per-episode rows after calculating clustered summaries')
    args = parser.parse_args()
    if args.reclassify_existing:
        if args.merge_existing or args.profiles or args.profile_index_range:
            parser.error('reclassification cannot be combined with merge/profile selection')
        with open(args.reclassify_existing, encoding='utf-8') as stream:
            result = reclassify_pid_only_screen(json.load(stream))
        default_output = os.path.join(ROOT, 'diagnostics',
                                      'stage4_pid_only_screen_summary.json' if args.compact
                                      else 'stage4_pid_only_screen_reclassified.json')
    else:
        if args.profiles and args.profile_index_range:
            parser.error('--profiles and --profile-index-range are mutually exclusive')
        profile_names = (tuple(item.strip() for item in args.profiles.split(',') if item.strip())
                         if args.profiles else None)
        if args.profile_index_range:
            try:
                first, stop = (int(value) for value in args.profile_index_range.split(':', 1))
            except ValueError:
                parser.error('--profile-index-range must use START:STOP integers')
            registry = stage4_profile_registry()
            profile_names = tuple(
                profile['name'] for profile in registry['control'].values()
                if profile['name'].startswith('control_candidate_')
                and first <= int(profile['name'].rsplit('_', 1)[1]) < stop)
        result = run_pid_only_screen(tuple(item.strip() for item in args.splits.split(',') if item.strip()),
                                     args.replicates, args.pid_candidates, args.bootstrap, args.seed, args.workers,
                                     profile_names, args.profile_index_offset, args.retune_seed_base,
                                     args.include_validation_extrapolation)
        if args.merge_existing:
            with open(args.merge_existing, encoding='utf-8') as stream:
                result = merge_pid_only_screen_reports(json.load(stream), result)
        else:
            result = reclassify_pid_only_screen(result)
        default_output = os.path.join(ROOT, 'diagnostics',
                                      'stage4_pid_only_screen_merged_summary.json'
                                      if args.merge_existing and args.compact else
                                      'stage4_pid_only_screen_merged.json' if args.merge_existing
                                      else 'stage4_pid_only_screen_summary.json' if args.compact
                                      else 'stage4_pid_only_screen.json')
    if args.compact:
        result = compact_pid_only_screen_report(result)
    try:
        result['git_commit'] = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        result['git_commit'] = None
    output = args.output or default_output
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    with open(output, 'w', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    precision = result.get('h1_precision_proxy_clustered', {})
    precision_status = ('PASS' if precision.get('precision_target_met') else
                        'FAIL' if precision.get('status') == 'ESTIMATED' else 'UNAVAILABLE')
    print(f"profiles={len(result['profiles'])}; control={result['control_pid_only_eligible_profiles']}/"
          f"{result['control_candidate_profiles']} by-scenario={result.get('control_eligible_profiles_by_scenario', {})}; "
          f"validation-control={result.get('validation_control_pid_only_eligible_profiles', 0)}/"
          f"{result.get('validation_control_candidate_profiles', 0)}; "
          f"final-gap={result['final_h2_eligible_profiles_by_scenario']}; "
          f"precision-target={precision_status}; "
          f"clustered-half-width={precision.get('half_width')}")
    print(f"final-by-mechanism={result.get('final_profiles_by_mechanism', {})}")
    print(f"final-minimum-met={result.get('final_minimum_met')}")
    print(f"saved: {output}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())