"""Validation-only nonlinear PID gain-scheduling feasibility benchmark; no training."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np

import closed_loop as CL
import ode_regulators as R
import ode_scenarios as Sc
import plant_equations as O
from config import DELTA, G, N_PARAMS, T_START, T_TOTAL
from hybrid_controller import RLSAdaptivePID
from tools import audit_stage4_a3 as a3
from tools import train_stage4_residual_a2 as a2
from tools.audit_h3_gain_corners import _output_radius, gain_scheduled_pid_matrix
from tools.screen_stage4_baselines import _load_base_pid, _metrics_batch, _response_mask
from tools.stage4_hybrid_benchmark import (DelayedActuator, _measured_k,
                                           _true_k, nominal_rls_reference)

OUTPUT_JSON = os.path.join(ROOT, 'diagnostics', 'stage4_a4_nonlinear_validation.json')
OUTPUT_MD = os.path.join(ROOT, 'docs', 'STAGE4_A4_NONLINEAR_VALIDATION.md')
RAMP_TICKS = 20
INTERPOLATION_FRACTIONS = (0.25, 0.50, 0.75)
PROFILE_GAP_MIN_FRACTION = 0.10
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 9_400_002
DIVERGENCE_Y_LIMIT = 100.0
DIVERGENCE_STATE_LIMIT = 1e12
SCENARIOS = ('S1', 'S2', 'S3', 'S4')


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def interpolate_gains(fixed, retuned, fraction, h3_mapping=False):
    """Interpolate PID gains; H3 mapping updates P/I and deliberately holds D fixed."""
    if not np.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError('gain interpolation fraction must be in [0, 1]')
    result = {}
    for key in ('kp', 'ki', 'kd'):
        source = np.asarray(fixed[key], dtype=float)
        target = source if h3_mapping and key == 'kd' else np.asarray(retuned[key], dtype=float)
        if source.shape != (N_PARAMS,) or target.shape != (N_PARAMS,):
            raise ValueError(f'{key} gains must have shape ({N_PARAMS},)')
        result[key] = (1.0 - fraction) * source + fraction * target
    return result


class GainRampPID:
    """Oracle profile-identified PID with a deterministic linear gain ramp."""

    need_pid = False

    def __init__(self, fixed, retuned, ramp_ticks=RAMP_TICKS, h3_mapping=False):
        if int(ramp_ticks) != ramp_ticks or ramp_ticks < 1:
            raise ValueError('ramp_ticks must be a positive integer')
        self.fixed = {key: np.asarray(value, dtype=float).copy()
                      for key, value in fixed.items()}
        self.target = interpolate_gains(fixed, retuned, 1.0, h3_mapping)
        self.ramp_ticks = int(ramp_ticks)
        self.h3_mapping = bool(h3_mapping)

    def reset(self, batch_size):
        self.pid = R.PID(self.fixed['kp'], self.fixed['ki'], self.fixed['kd'])
        self.pid.reset(batch_size)
        self.gain_history = {}

    def act(self, observations, t=0):
        fraction = min((int(t) + 1) / self.ramp_ticks, 1.0)
        gains = interpolate_gains(self.fixed, self.target, fraction)
        for key, values in gains.items():
            setattr(self.pid, key, values)
        self.gain_history[int(t)] = {key: value.copy() for key, value in gains.items()}
        return self.pid.act(observations, t)


class TraceRLSAdaptivePID(RLSAdaptivePID):
    """RLS PID that retains gain-scale traces for report-only rho diagnostics."""

    def reset(self, batch_size):
        super().reset(batch_size)
        self.gain_history = {}

    def act(self, observations, t=0):
        command = super().act(observations, t)
        self.gain_history[int(t)] = self.gain_scale.copy()
        return command


def _controllers(fixed, retuned, rls_reference, profile):
    entries = {
        'pid_shaft_fixed': R.PID(fixed['kp'], fixed['ki'], fixed['kd']),
        'pid_profile_retuned': R.PID(retuned['kp'], retuned['ki'], retuned['kd']),
        'ideal_full_retune_ramp': GainRampPID(fixed, retuned, RAMP_TICKS),
        'ideal_h3_mapping_ramp': GainRampPID(fixed, retuned, RAMP_TICKS, h3_mapping=True),
        'pid_shaft_rls_adaptive': TraceRLSAdaptivePID(
            R.PID(fixed['kp'], fixed['ki'], fixed['kd']), rls_reference,
            forgetting_factor=0.99, scale_bounds=(0.5, 2.0),
            adaptation_deadband=0.12, excitation_min=0.02,
            initial_covariance=100.0),
    }
    for fraction in INTERPOLATION_FRACTIONS:
        gains = interpolate_gains(fixed, retuned, fraction, h3_mapping=True)
        name = f'h3_gain_interpolation_{fraction:.2f}'
        entries[name] = R.PID(gains['kp'], gains['ki'], gains['kd'])
    return {name: DelayedActuator(
        controller, profile['actuator_delay_ticks'],
        lag_ticks=profile.get('actuator_lag_ticks', 0.0))
        for name, controller in entries.items()}


def _finite_metric(value):
    value = float(value)
    return value if np.isfinite(value) else None


def _run_controller(profile, episode, response, scenario, controller):
    if profile.get('sensor_model') or profile.get('actuator_delay_ticks', 0) != 0 \
            or profile.get('actuator_lag_ticks', 0.0) != 0.0:
        raise ValueError('A2 validation profiles must remain pure extrapolation profiles')
    env = CL.simulate_batch(O.BASE_PRODUCT, episode['D'], episode['noise'], controller,
                            P=episode['P'])
    y = np.asarray(env.Y_TRUE)
    n = np.asarray(env.N)
    u = np.asarray(env.U)
    states = np.asarray(env.S)
    peak_y = np.max(np.abs(y), axis=(1, 2))
    peak_state = np.max(np.abs(states), axis=1)
    finite = (np.isfinite(y).all(axis=(1, 2)) & np.isfinite(n).all(axis=(1, 2))
              & np.isfinite(u).all(axis=(1, 2)) & np.isfinite(states).all(axis=1))
    diverged = (~finite | (peak_y > DIVERGENCE_Y_LIMIT)
                | (peak_state > DIVERGENCE_STATE_LIMIT))
    if finite.all():
        batch_metrics = _metrics_batch(profile, scenario, env, response)
        true_k = _true_k(y)
        measured_k = _measured_k(n)
        k_iae_true = np.abs(true_k[:, T_START:] - G).sum(axis=1)
        k_iae_measured = np.abs(measured_k[:, T_START:] - G).sum(axis=1)
        raw_k_exit = (np.abs(measured_k - G) > DELTA).any(axis=1)
        true_k_peak = np.max(np.abs(true_k - G), axis=1)
        metrics = {
            key: np.asarray(value, dtype=float)
            for key, value in batch_metrics.items()
        }
        metrics['K_IAE_true'] = k_iae_true
        metrics['K_IAE_measured'] = k_iae_measured
        metrics['raw_K_any_outside_band'] = raw_k_exit.astype(float)
        metrics['true_K_peak_error'] = true_k_peak
    else:
        metrics = {key: np.full(len(y), np.nan) for key in
                   ('IAE', 'static', 'Ts', 'OS', 'FA', 'max_u',
                    'K_IAE_true', 'K_IAE_measured', 'raw_K_any_outside_band',
                    'true_K_peak_error')}
    du = np.diff(np.concatenate((np.zeros((len(u), 1, N_PARAMS)), u), axis=1), axis=1)
    metrics['max_du'] = np.max(np.abs(du), axis=(1, 2))
    metrics['peak_abs_y'] = peak_y
    metrics['peak_abs_state'] = peak_state
    metrics['diverged'] = diverged.astype(float)
    return env, metrics


def _append_rows(destination, profile, scenario, controller, seeds, metrics):
    for replicate, seed in enumerate(seeds):
        row = {'profile': profile, 'scenario': scenario, 'controller': controller,
               'replicate': int(replicate), 'seed': int(seed)}
        for key, values in metrics.items():
            row[key] = _finite_metric(values[replicate])
        destination.append(row)


def _capture_gain_history(policy, controller_name, profile, rho_traces):
    inner = policy.controller
    if controller_name == 'pid_shaft_rls_adaptive':
        for tick, scale in inner.gain_history.items():
            rho_traces.setdefault((profile, controller_name, tick), []).append(scale)
    elif hasattr(inner, 'gain_history'):
        for tick, gains in inner.gain_history.items():
            rho_traces.setdefault((profile, controller_name, tick), []).append(gains)


def _screen_baseline_parity(profile, scenario, seeds, metrics, baseline, controller):
    errors = []
    for replicate, seed in enumerate(seeds):
        key = (profile, scenario, replicate, int(seed), controller)
        expected = baseline[key]
        for metric in ('IAE', 'FA'):
            actual = float(metrics[metric][replicate])
            expected_value = float(expected[metric])
            errors.append(abs(actual - expected_value) / max(1.0, abs(expected_value)))
    return max(errors, default=0.0)


def _nested_profile_bootstrap(clusters, metric, candidates, eligible_profiles=None,
                              seed=BOOTSTRAP_SEED, replicates=BOOTSTRAP_REPLICATES):
    if eligible_profiles is None:
        eligible = []
        for profile, values in clusters.items():
            fixed = np.asarray(values['pid_shaft_fixed'][metric], dtype=float)
            retuned = np.asarray(values['pid_profile_retuned'][metric], dtype=float)
            if (np.isfinite(fixed).all() and np.isfinite(retuned).all()
                    and fixed.mean() > 0.0
                    and (fixed.mean() - retuned.mean()) / fixed.mean() >= PROFILE_GAP_MIN_FRACTION):
                eligible.append(profile)
    else:
        eligible = list(eligible_profiles)
    result = {'eligible_profiles': eligible, 'eligible_profile_count': len(eligible),
              'baseline_gap_min_fraction': PROFILE_GAP_MIN_FRACTION,
              'controllers': {}}
    if not eligible:
        return result
    rng = np.random.default_rng(seed)
    controller_names = ['pid_shaft_fixed', 'pid_profile_retuned', *candidates]
    arrays = {profile: {name: np.asarray(clusters[profile][name][metric], dtype=float)
                        for name in controller_names}
              for profile in eligible}
    reference_fixed = np.concatenate([arrays[name]['pid_shaft_fixed'] for name in eligible])
    reference_retuned = np.concatenate([arrays[name]['pid_profile_retuned'] for name in eligible])
    if not (np.isfinite(reference_fixed).all() and np.isfinite(reference_retuned).all()):
        result['status'] = 'UNDEFINED_NONFINITE_BASELINE'
        return result
    baseline_means = {'fixed': float(reference_fixed.mean()),
                      'retuned': float(reference_retuned.mean()),
                      'gap': float(reference_fixed.mean() - reference_retuned.mean())}
    for controller in candidates:
        candidate = np.concatenate([arrays[name][controller] for name in eligible])
        if not np.isfinite(candidate).all():
            result['controllers'][controller] = {
                'gap_closure_ratio_of_means': None,
                'profile_and_seed_paired_bootstrap_ci95': [None, None],
                'status': 'UNDEFINED_NONFINITE_EPISODE',
            }
            continue
        baseline_means_candidate = {
            **baseline_means, 'candidate': float(candidate.mean())}
        denom = baseline_means['gap']
        closure = ((baseline_means['fixed'] - baseline_means_candidate['candidate']) / denom
                   if denom > 1e-12 else None)
        samples = []
        for _ in range(replicates):
            chosen_profiles = rng.integers(0, len(eligible), size=len(eligible))
            fixed_parts, retuned_parts, candidate_parts = [], [], []
            for profile_index in chosen_profiles:
                profile = eligible[int(profile_index)]
                count = len(arrays[profile]['pid_shaft_fixed'])
                seed_indices = rng.integers(0, count, size=count)
                fixed_parts.append(arrays[profile]['pid_shaft_fixed'][seed_indices])
                retuned_parts.append(arrays[profile]['pid_profile_retuned'][seed_indices])
                candidate_parts.append(arrays[profile][controller][seed_indices])
            mean_fixed = float(np.concatenate(fixed_parts).mean())
            mean_retuned = float(np.concatenate(retuned_parts).mean())
            mean_candidate = float(np.concatenate(candidate_parts).mean())
            gap = mean_fixed - mean_retuned
            if gap > 1e-12:
                samples.append((mean_fixed - mean_candidate) / gap)
        result['controllers'][controller] = {
            'fixed_mean': baseline_means['fixed'], 'retuned_mean': baseline_means['retuned'],
            'candidate_mean': baseline_means_candidate['candidate'],
            'eligible_baseline_gap_mean': denom, 'gap_closure_ratio_of_means': closure,
            'profile_and_seed_paired_bootstrap_ci95': (
                np.quantile(samples, (0.025, 0.975)).tolist() if samples else [None, None]),
        }
    return result


def _summarize(rows, controller_names):
    grouped = {}
    for row in rows:
        grouped.setdefault(row['scenario'], {}).setdefault(row['profile'], {}).setdefault(
            row['controller'], []).append(row)
    summaries = {}
    for scenario, profile_data in grouped.items():
        metric_clusters = {}
        profile_means = {}
        for profile, controller_data in profile_data.items():
            profile_means[profile] = {}
            for controller in controller_names:
                episodes = sorted(controller_data[controller], key=lambda item: item['replicate'])
                profile_means[profile][controller] = {
                    metric: [item[metric] for item in episodes]
                    for metric in ('IAE', 'K_IAE_true', 'K_IAE_measured', 'FA',
                                   'static', 'Ts', 'OS', 'max_u', 'max_du',
                                   'raw_K_any_outside_band', 'diverged')}
            for metric in ('IAE', 'K_IAE_true', 'K_IAE_measured'):
                metric_clusters.setdefault(metric, {})[profile] = profile_means[profile]
        output = {'profile_count': len(profile_data), 'controllers': {},
                  'baseline_only_eligible_profiles': None}
        for controller in controller_names:
            episodes = [item for profile in profile_data.values()
                        for item in profile.get(controller, [])]
            output['controllers'][controller] = {
                metric: (float(np.mean([item[metric] for item in episodes
                                        if item.get(metric) is not None]))
                         if any(item.get(metric) is not None for item in episodes) else None)
                for metric in ('IAE', 'K_IAE_true', 'K_IAE_measured', 'FA',
                               'static', 'Ts', 'OS', 'max_u', 'max_du',
                               'raw_K_any_outside_band', 'diverged')
            }
        fixed_summary = output['controllers']['pid_shaft_fixed']
        safety_diagnostics = {}
        for controller, values in output['controllers'].items():
            iae_ratio = (values['IAE'] / fixed_summary['IAE']
                         if fixed_summary['IAE'] not in (None, 0.0) and values['IAE'] is not None
                         else None)
            fa_delta = (values['FA'] - fixed_summary['FA']
                        if values['FA'] is not None and fixed_summary['FA'] is not None else None)
            no_divergence = values['diverged'] == 0.0 if values['diverged'] is not None else None
            safety_diagnostics[controller] = {
                'iae_ratio_vs_fixed_pid': iae_ratio,
                'fa_difference_vs_fixed_pid': fa_delta,
                'no_divergence': no_divergence,
                'within_1_5x_fixed_iae_point_gate': (
                    bool(iae_ratio <= 1.5) if iae_ratio is not None else None),
                'within_plus_0_01_fa_point_gate': (
                    bool(fa_delta <= 0.01) if fa_delta is not None else None),
                'combined_point_gates': bool(no_divergence and iae_ratio <= 1.5 and fa_delta <= 0.01)
                if no_divergence is not None and iae_ratio is not None and fa_delta is not None else None,
            }
        output['nonlinear_safety_point_diagnostic_vs_fixed_pid'] = safety_diagnostics
        iae_clusters = metric_clusters['IAE']
        eligible = []
        for profile, values in iae_clusters.items():
            fixed = np.asarray(values['pid_shaft_fixed']['IAE'], dtype=float)
            retuned = np.asarray(values['pid_profile_retuned']['IAE'], dtype=float)
            if (np.isfinite(fixed).all() and np.isfinite(retuned).all() and fixed.mean() > 0.0
                    and (fixed.mean() - retuned.mean()) / fixed.mean() >= PROFILE_GAP_MIN_FRACTION):
                eligible.append(profile)
        if scenario == 'S4':
            eligible = []
        output['baseline_only_eligible_profiles'] = eligible
        candidates = [name for name in controller_names
                      if name not in ('pid_shaft_fixed', 'pid_profile_retuned')]
        if scenario == 'S4':
            not_applicable = {'eligible_profiles': [], 'eligible_profile_count': 0,
                              'status': 'NOT_APPLICABLE_QUIET_REFERENCE', 'controllers': {}}
            output['IAE_gap_closure'] = dict(not_applicable)
            output['true_K_IAE_gap_closure'] = dict(not_applicable)
            output['measured_K_IAE_gap_closure'] = dict(not_applicable)
        else:
            output['IAE_gap_closure'] = _nested_profile_bootstrap(
                iae_clusters, 'IAE', candidates, eligible_profiles=eligible,
                seed=BOOTSTRAP_SEED + len(summaries))
            output['true_K_IAE_gap_closure'] = _nested_profile_bootstrap(
                metric_clusters['K_IAE_true'], 'K_IAE_true', candidates, eligible_profiles=eligible,
                seed=BOOTSTRAP_SEED + 100 + len(summaries))
            output['measured_K_IAE_gap_closure'] = _nested_profile_bootstrap(
                metric_clusters['K_IAE_measured'], 'K_IAE_measured', candidates, eligible_profiles=eligible,
                seed=BOOTSTRAP_SEED + 200 + len(summaries))
        summaries[scenario] = output
    return summaries


def _rho_report(profiles, controller_names, rho_traces, fixed, retuned_by_profile):
    rows = []
    for profile in profiles:
        name = profile['name']
        x_star, states = O.nominal_program(profile['P'], T_TOTAL, states=True)
        bands = O.band(x_star)
        for tick in (40, 70, 85, 100):
            A, B, C = O.linearize(profile['P'], tick, states[0, tick], bands[0, tick])
            base_policy_gains = {
                'pid_shaft_fixed': fixed,
                'pid_profile_retuned': retuned_by_profile[name],
            }
            for fraction in INTERPOLATION_FRACTIONS:
                base_policy_gains[f'h3_gain_interpolation_{fraction:.2f}'] = interpolate_gains(
                    fixed, retuned_by_profile[name], fraction, h3_mapping=True)
            for mapping, controller in (
                    (False, 'ideal_full_retune_ramp'),
                    (True, 'ideal_h3_mapping_ramp')):
                fraction = min((tick + 1) / RAMP_TICKS, 1.0)
                base_policy_gains[controller] = interpolate_gains(
                    fixed, retuned_by_profile[name], fraction, h3_mapping=mapping)
            rls_parts = rho_traces.get((name, 'pid_shaft_rls_adaptive', tick), [])
            if rls_parts:
                scale = np.median(np.concatenate(
                    [np.asarray(item, dtype=float).reshape(-1, N_PARAMS)
                     for item in rls_parts], axis=0), axis=0)
                base_policy_gains['pid_shaft_rls_adaptive'] = {
                    key: np.asarray(fixed[key]) * scale for key in ('kp', 'ki', 'kd')}
            radius_by_controller = {}
            for controller in controller_names:
                gains = base_policy_gains.get(controller)
                if gains is None:
                    continue
                matrix = gain_scheduled_pid_matrix(A, B, C, gains['kp'], gains['ki'], gains['kd'])
                output_rho, internal_rho, internal_status = _output_radius(matrix, C)
                radius_by_controller[controller] = {
                    'output_rho': float(output_rho), 'internal_rho': float(internal_rho),
                    'internal_status': internal_status,
                }
            best_baseline_rho = max(radius_by_controller['pid_shaft_fixed']['output_rho'],
                                    radius_by_controller['pid_profile_retuned']['output_rho'])
            for controller, values in radius_by_controller.items():
                delta = values['output_rho'] - best_baseline_rho
                rows.append({'profile': name, 'tick': tick, 'controller': controller,
                             **values, 'max_baseline_output_rho': best_baseline_rho,
                             'delta_vs_max_baseline': float(delta),
                             'proposed_relative_rho_pass': bool(delta <= 0.005)})
    return rows


def _rls_gain_scale_summary(rho_traces):
    by_profile = {}
    all_scales = []
    for (profile, controller, _tick), batches in rho_traces.items():
        if controller != 'pid_shaft_rls_adaptive':
            continue
        values = np.concatenate([np.asarray(batch, dtype=float).reshape(-1, N_PARAMS)
                                 for batch in batches], axis=0)
        by_profile.setdefault(profile, []).append(values)
        all_scales.append(values)

    def summarize(values):
        array = np.concatenate(values, axis=0)
        return {
            'sample_count_per_channel': int(len(array)),
            'pooled': {'min': float(array.min()), 'p05': float(np.quantile(array, 0.05)),
                       'median': float(np.median(array)), 'p95': float(np.quantile(array, 0.95)),
                       'max': float(array.max())},
            'by_channel': [
                {'channel': f'x{channel + 1}', 'min': float(column.min()),
                 'median': float(np.median(column)), 'p95': float(np.quantile(column, 0.95)),
                 'max': float(column.max())}
                for channel, column in enumerate(array.T)
            ],
        }

    return {'definition': 'one online RLS multiplier is applied to each channel kp, ki and kd',
            'all_validation_profiles': summarize(all_scales),
            'by_profile': {profile: summarize(values) for profile, values in sorted(by_profile.items())}}


def run_evaluation(screen_path=a2.A2_VALIDATION_SCREEN, profile_limit=None,
                   replicate_limit=None, scenarios=SCENARIOS):
    if os.path.exists(a2.A2_HOLDOUT_REPORT) or os.path.exists(a3.A3_HOLDOUT_MARKER):
        raise RuntimeError('holdout marker/report exists; refusing validation-only benchmark')
    if any(scenario not in SCENARIOS for scenario in scenarios):
        raise ValueError(f'scenarios must be a subset of {SCENARIOS}')
    started = time.perf_counter()
    with open(screen_path, encoding='utf-8') as stream:
        screen = json.load(stream)
    if (screen.get('cnn_weights_loaded') is not False
            or screen.get('cnn_outcomes_evaluated') is not False
            or screen.get('splits') != ['validation']):
        raise ValueError('only the frozen PID-only A2 validation screen is allowed')
    episode, groups, baseline, profiles, profile_hashes = a2._frozen_validation_groups(screen)
    if profile_limit is not None:
        if profile_limit < 1:
            raise ValueError('profile_limit must be positive')
        profile_names = {profile['name'] for profile in profiles[:profile_limit]}
        groups = [group for group in groups if group['profile']['name'] in profile_names]
        profiles = profiles[:profile_limit]
    fixed, fixed_path = _load_base_pid()
    base_params = O.product_params(O.BASE_PRODUCT, 1)
    rls_reference = nominal_rls_reference(base_params)
    names = ('pid_shaft_fixed', 'pid_profile_retuned', 'ideal_full_retune_ramp',
             'ideal_h3_mapping_ramp', 'pid_shaft_rls_adaptive',
             *(f'h3_gain_interpolation_{fraction:.2f}' for fraction in INTERPOLATION_FRACTIONS))
    rows, rho_traces = [], {}
    retuned_by_profile = {}
    baseline_parity_max = {'pid_shaft_fixed': 0.0, 'pid_profile_retuned': 0.0}
    total_groups = len(groups)
    for group_index, group in enumerate(groups, start=1):
        profile = group['profile']
        profile_name, scenario = profile['name'], group['scenario']
        if scenario not in scenarios:
            continue
        screen_profile = next(item for item in screen['profiles']
                              if item['profile'] == profile_name)
        retuned = {key: np.asarray(value, dtype=float)
                   for key, value in screen_profile['retuned_pid_gains'].items()}
        retuned_by_profile[profile_name] = retuned
        part = a3._slice_episode(episode, int(group['start']), int(group['stop']))
        seeds = group['seeds']
        if replicate_limit is not None:
            if replicate_limit < 1 or replicate_limit > len(seeds):
                raise ValueError('replicate_limit must be within the frozen paired seed count')
            seeds = seeds[:replicate_limit]
            part = a3._slice_episode(part, 0, replicate_limit)
        disturbance = Sc.scenario(scenario)
        response = _response_mask(profile, disturbance)
        controllers = _controllers(fixed, retuned, rls_reference, profile)
        for controller_name in names:
            policy = controllers[controller_name]
            env, metrics = _run_controller(profile, part, response, scenario, policy)
            if controller_name in ('pid_shaft_fixed', 'pid_profile_retuned'):
                error = _screen_baseline_parity(profile_name, scenario, seeds,
                                                 metrics, baseline, controller_name)
                baseline_parity_max[controller_name] = max(
                    baseline_parity_max[controller_name], error)
                if error > 1e-8:
                    raise RuntimeError(f'{controller_name} validation replay differs from frozen screen: {error:.3g}')
            _append_rows(rows, profile_name, scenario, controller_name, seeds, metrics)
            _capture_gain_history(policy, controller_name, profile_name, rho_traces)
            del env
        if group_index % 8 == 0:
            print(f'validation profile/scenario groups: {group_index}/{total_groups}', flush=True)
    summaries = _summarize(rows, names)
    rho_rows = _rho_report(profiles, names, rho_traces, fixed, retuned_by_profile)
    rls_gain_scales = _rls_gain_scale_summary(rho_traces)
    return {
        'study': 'H3 nonlinear PID gain-scheduler upper-bound and frozen RLS comparator; validation-only, no training',
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'training_started': False, 'cnn_weights_loaded': False,
        'control_final_opened': False, 'production_weights_modified': False,
        'source': {
            'validation_screen': os.path.relpath(screen_path, ROOT),
            'validation_screen_sha256': _sha256(screen_path),
            'fixed_pid_path': os.path.relpath(fixed_path, ROOT),
            'fixed_pid_sha256': _sha256(fixed_path),
            'git_commit_at_run': subprocess.check_output(
                ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            'profile_fingerprints': profile_hashes,
        },
        'design': {
            'split': 'validation', 'profile_count': len(profiles),
            'paired_replicates_per_profile_scenario': int(replicate_limit or 40),
            'scenarios': list(scenarios), 'gain_ramp_ticks': RAMP_TICKS,
            'gain_ramp_rate': 'linear from fixed to target over 20 ticks; exact profile identity and matched-PID target are oracle information',
            'ideal_full_retune': 'updates kp, ki, kd toward matched retuned PID; privileged upper bound, not H3 network implementability',
            'ideal_h3_mapping': 'updates proportional gain target (equal kp0/kp1 labels) and ki; holds shaft kd fixed, matching the current H3 parameterization',
            'interpolation_fractions': list(INTERPOLATION_FRACTIONS),
            'interpolation_mapping': 'linear interpolation of kp/ki labels between shaft fixed and matched retuned PID; kd held at shaft value',
            'rls_configuration': {'forgetting_factor': 0.99, 'scale_bounds': [0.5, 2.0],
                                  'adaptation_deadband': 0.12, 'excitation_min': 0.02,
                                  'initial_covariance': 100.0,
                                  'reference': 'frozen tick-40 shaft ARX model, identified before validation'},
            'eligibility': 'baseline-only profile inclusion for gap closure requires mean fixed-PID IAE at least 10% above matched retuned PID; no candidate metrics affect eligibility',
            'bootstrap': {'replicates': BOOTSTRAP_REPLICATES,
                          'unit': 'profile clusters, with paired seeds resampled within profile'},
            'divergence_diagnostic': {'nonfinite_state_or_output': True,
                                      'peak_normalized_output_limit': DIVERGENCE_Y_LIMIT,
                                      'peak_internal_state_limit': DIVERGENCE_STATE_LIMIT,
                                      'not_an_official_acceptance_threshold': True},
            'official_acceptance_thresholds_changed': False,
            'ewma_status': 'not used as a gate; raw/true K and raw excursions are reported descriptively',
        },
        'baseline_replay_max_relative_metric_error': baseline_parity_max,
        'rls_gain_scale_summary': rls_gain_scales,
        'summary_by_scenario': summaries,
        'frozen_time_rho_diagnostics': {
            'ticks': [40, 70, 85, 100],
            'method': 'local unsaturated active PID Jacobian; scheduled gains frozen at each tick; actuator delay/lag, saturation, anti-windup switching and profile switching are not certified',
            'rows': rho_rows,
        },
        'episodes': rows,
        'elapsed_seconds': time.perf_counter() - started,
        'limitations': [
            'All A2 validation profiles are synthetic parameter-extrapolation profiles; no physical calibration is claimed.',
            'The ideal scheduler is given the exact profile identity and matched retuned gains; it is a privileged upper bound, not a deployable measurement-only estimator.',
            'The frozen-time rho values are diagnostics only and do not establish switched or nonlinear stability.',
            'Validation is used to evaluate a predeclared baseline comparison, not to open control/final or choose a CNN checkpoint.',
        ],
    }


def render_markdown(report):
    lines = [
        '# H3 nonlinear gain-scheduler feasibility — validation only', '',
        'Training: `false`; CNN weights loaded: `false`; control/final opened: `false`; production weights modified: `false`.',
        f"Validation profiles: `{report['design']['profile_count']}`; paired seeds per profile/scenario: `"
        f"{report['design']['paired_replicates_per_profile_scenario']}`; scenarios: `"
        f"{', '.join(report['design']['scenarios'])}`.",
        '', 'The ideal planner receives exact profile identity and the matched PID gains. It is an optimistic oracle upper bound, not a trained or measurement-only scheduler.', '',
        '## IAE and dynamic-K gap closure', '',
        'A profile enters a gap-closure calculation only when the fixed-PID mean IAE is at least 10% above matched retuned PID, based on the PID-only paired baseline. Confidence intervals resample profile clusters and paired seeds within profile.',
    ]
    for scenario, summary in report['summary_by_scenario'].items():
        lines += ['', f'### {scenario}', '',
                  f"Eligible profile clusters: `{summary['IAE_gap_closure']['eligible_profile_count']}` / `{summary['profile_count']}`.",
                  '', '| Controller | IAE | IAE gap closure [95% CI] | True-K IAE gap closure [95% CI] | FA | Raw-K episode exits | Divergence | max|u| | max|du| |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for controller, values in summary['controllers'].items():
            if scenario == 'S4':
                iae_closure = 'not applicable (quiet reference)'
                k_closure = 'not applicable (quiet reference)'
            elif controller in ('pid_shaft_fixed', 'pid_profile_retuned'):
                iae_closure = 'reference'
                k_closure = 'reference'
            else:
                iae = summary['IAE_gap_closure']['controllers'].get(controller)
                k = summary['true_K_IAE_gap_closure']['controllers'].get(controller)
                iae_closure = _format_closure(iae)
                k_closure = _format_closure(k)
            lines.append(f"| `{controller}` | {_format(values['IAE'])} | {iae_closure} | {k_closure} | "
                         f"{_format(values['FA'])} | {_format(values['raw_K_any_outside_band'])} | "
                         f"{_format(values['diverged'])} | {_format(values['max_u'])} | {_format(values['max_du'])} |")
        lines += ['', 'Validation-only point diagnostics versus fixed shaft PID (not inferential gates):', '',
                  '| Controller | IAE/fixed | ΔFA | No divergence | IAE≤1.5× | ΔFA≤0.01 | Combined |',
                  '|---|---:|---:|:---:|:---:|:---:|:---:|']
        for controller, values in summary['nonlinear_safety_point_diagnostic_vs_fixed_pid'].items():
            lines.append(f"| `{controller}` | {_format(values['iae_ratio_vs_fixed_pid'])} | "
                         f"{_format(values['fa_difference_vs_fixed_pid'])} | "
                         f"{values['no_divergence']} | {values['within_1_5x_fixed_iae_point_gate']} | "
                         f"{values['within_plus_0_01_fa_point_gate']} | {values['combined_point_gates']} |")
    lines += ['', '## RLS adaptation multipliers', '',
              report['rls_gain_scale_summary']['definition'], '',
              '| Scope | Channel | min | median | p95 | max |', '|---|---:|---:|---:|---:|---:|']
    for item in report['rls_gain_scale_summary']['all_validation_profiles']['by_channel']:
        lines.append(f"| all profiles | {item['channel']} | {item['min']:.4g} | "
                     f"{item['median']:.4g} | {item['p95']:.4g} | {item['max']:.4g} |")
    rho_by_controller = {}
    for row in report['frozen_time_rho_diagnostics']['rows']:
        rho_by_controller.setdefault(row['controller'], []).append(row)
    lines += ['', '## Frozen-time rho diagnostic', '',
              'This is not a nonlinear/switching stability certificate. It freezes the local active PID Jacobian at each listed tick; saturation, anti-windup switching, and dynamic scheduling are not covered by this spectral number.', '',
              '| Controller | Output rho min–median–max | Δ vs best PID baseline, max | Proposed relative check |',
              '|---|---:|---:|:---:|']
    for controller, values in rho_by_controller.items():
        radii = [row['output_rho'] for row in values]
        deltas = [row['delta_vs_max_baseline'] for row in values]
        passes = sum(row['proposed_relative_rho_pass'] for row in values)
        lines.append(f"| `{controller}` | {min(radii):.7g} / {np.median(radii):.7g} / {max(radii):.7g} | "
                     f"{max(deltas):+.7g} | {passes}/{len(values)} points |")
    lines += ['', '## Interpretation limits', '']
    lines.extend(f'- {item}' for item in report['limitations'])
    lines += ['', f"Fixed/retuned PID parity against the frozen baseline screen: `{report['baseline_replay_max_relative_metric_error']}`.",
              f"Source validation screen SHA-256: `{report['source']['validation_screen_sha256']}`; code commit at run: `"
              f"{report['source']['git_commit_at_run']}`.", '']
    return '\n'.join(lines)


def _format(value):
    return '—' if value is None else f'{value:.4g}'


def _format_closure(value):
    if not value or value['gap_closure_ratio_of_means'] is None:
        return 'undefined'
    ci = value['profile_and_seed_paired_bootstrap_ci95']
    return f"{value['gap_closure_ratio_of_means']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--screen', default=a2.A2_VALIDATION_SCREEN)
    parser.add_argument('--profile-limit', type=int)
    parser.add_argument('--replicate-limit', type=int)
    parser.add_argument('--scenarios', default=','.join(SCENARIOS))
    parser.add_argument('--output', default=OUTPUT_JSON)
    parser.add_argument('--markdown', default=OUTPUT_MD)
    args = parser.parse_args(argv)
    scenarios = tuple(item.strip() for item in args.scenarios.split(',') if item.strip())
    report = run_evaluation(args.screen, args.profile_limit, args.replicate_limit, scenarios)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, 'w', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    with open(args.markdown, 'w', encoding='utf-8', newline='\n') as stream:
        stream.write(render_markdown(report))
    print(f"saved={os.path.relpath(args.output, ROOT)}; elapsed={report['elapsed_seconds']:.1f}s", flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())