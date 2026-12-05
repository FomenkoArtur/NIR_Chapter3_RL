"""Train/validation-only diagnosis of residual capacity and previous Stage-4 runs.

This utility does not train a model and never evaluates control/final profiles.
The PID-difference oracle is a bounded counterfactual, not a proof of global
unreachability for every possible residual policy.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import date
import hashlib
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import torch

import closed_loop as CL
import ode_regulators as R
import ode_scenarios as Sc
import plant_equations as O
from config import N_PARAMS, T_TOTAL
from hybrid_controller import PIDCNNResidual
from tools.scalability_profiles import measurement_noise, sensor_arguments, stage4_profile_registry
from tools.screen_stage4_baselines import _batch_params, _load_base_pid, _metrics_batch, _pid, _response_mask
from tools.stage4_hybrid_benchmark import (
    CNNResidual,
    DelayedActuator,
    RESIDUAL_ALPHA,
    RESIDUAL_AMPLITUDE_LIMIT,
    RESIDUAL_LOCAL_GAIN_LIMIT,
    profile_fingerprint,
)
from tools.train_stage4_residual import ARCHITECTURES

SCENARIOS = ('S1', 'S2', 'S3', 'S4')
ACTIVE_SCENARIOS = ('S1', 'S2', 'S3')
TRAIN_SEED_BASE = 56_000_000
VALIDATION_SEED_BASE = 57_000_000
ORACLE_REPLICATES = 9
PID_CANDIDATES = 128
DEFAULT_AGGREGATE = os.path.join(ROOT, 'diagnostics', 'stage4_train_validation_aggregate.json')
DEFAULT_PID_SCREEN = os.path.join(ROOT, 'diagnostics', 'stage4_validation_pid_screen_v2.json')
DEFAULT_REPORT = os.path.join(ROOT, 'diagnostics', 'stage4_h2_capacity_diagnostic.json')
DEFAULT_MARKDOWN = os.path.join(ROOT, 'docs', 'STAGE4_H2_DIAGNOSTIC.md')
DEFAULT_PLOT = os.path.join(ROOT, 'diagnostics', 'stage4_h2_training_curves.png')


def project_command_difference(difference, local_jacobian_norm,
                               alpha=RESIDUAL_ALPHA,
                               local_gain_limit=RESIDUAL_LOCAL_GAIN_LIMIT,
                               amplitude_limit=RESIDUAL_AMPLITUDE_LIMIT):
    """Project a requested command difference onto the configured local-gain and amplitude caps."""
    difference = np.asarray(difference, dtype=float)
    local_jacobian_norm = np.asarray(local_jacobian_norm, dtype=float)
    if not np.isfinite(difference).all() or not np.isfinite(local_jacobian_norm).all():
        raise ValueError('oracle inputs must be finite')
    if np.any(local_jacobian_norm < 0.0) or not 0.0 < alpha <= 1.0:
        raise ValueError('invalid local Jacobian norm or alpha')
    if local_gain_limit <= 0.0 or amplitude_limit <= 0.0:
        raise ValueError('residual limits must be positive')
    requested_residual = difference / alpha
    gain_scale = np.minimum(1.0, local_gain_limit / np.maximum(local_jacobian_norm, 1e-12))
    before_amplitude = requested_residual * gain_scale[..., None]
    applied_residual = np.clip(before_amplitude, -amplitude_limit, amplitude_limit)
    command_correction = alpha * applied_residual
    return applied_residual, gain_scale, before_amplitude, command_correction


def gap_closure(fixed_iae, retuned_iae, candidate_iae):
    """Ratio-of-means gap closure; return None if PID references show no positive gap."""
    fixed_iae = np.asarray(fixed_iae, dtype=float)
    retuned_iae = np.asarray(retuned_iae, dtype=float)
    candidate_iae = np.asarray(candidate_iae, dtype=float)
    fixed_mean = float(fixed_iae.mean())
    retuned_mean = float(retuned_iae.mean())
    candidate_mean = float(candidate_iae.mean())
    gap = fixed_mean - retuned_mean
    return {
        'fixed_mean_IAE': fixed_mean,
        'retuned_mean_IAE': retuned_mean,
        'candidate_mean_IAE': candidate_mean,
        'reference_gap': gap,
        'eligible_reference_gap': bool(fixed_mean > 0.0 and gap >= 0.10 * fixed_mean),
        'closure': ((fixed_mean - candidate_mean) / gap) if gap > 0.0 else None,
    }


class PIDDifferenceResidual:
    """Command-matching oracle using PID internal states, constrained to the residual caps."""
    def __init__(self, retuned_pid, alpha=RESIDUAL_ALPHA,
                 local_gain_limit=RESIDUAL_LOCAL_GAIN_LIMIT,
                 amplitude_limit=RESIDUAL_AMPLITUDE_LIMIT):
        self.reference = retuned_pid
        self.alpha = float(alpha)
        self.local_gain_limit = float(local_gain_limit)
        self.amplitude_limit = float(amplitude_limit)
        self.base_pid = None
        self.telemetry = []

    def reset(self, batch_size):
        self.reference.reset(batch_size)
        self.telemetry = []

    def correction(self, observations, tick, u_prev):
        if self.base_pid is None:
            raise RuntimeError('oracle must be attached to the hybrid base PID before use')
        measured = np.asarray(observations, dtype=float)
        base_state, reference_state = deepcopy(self.base_pid), deepcopy(self.reference)
        base_command = base_state.act(measured, tick)
        reference_command = reference_state.act(measured, tick)
        desired = reference_command - base_command

        epsilon = 1e-4
        jacobian_norm_sq = np.zeros(len(measured), dtype=float)
        for channel in range(N_PARAMS):
            plus, minus = measured.copy(), measured.copy()
            plus[:, channel] += epsilon
            minus[:, channel] -= epsilon
            base_plus = deepcopy(self.base_pid).act(plus, tick)
            ref_plus = deepcopy(self.reference).act(plus, tick)
            base_minus = deepcopy(self.base_pid).act(minus, tick)
            ref_minus = deepcopy(self.reference).act(minus, tick)
            derivative_wrt_feature = ((ref_plus - base_plus) - (ref_minus - base_minus)) / (4.0 * epsilon)
            jacobian_norm_sq += np.square(derivative_wrt_feature).sum(axis=1)

        jacobian_norm = np.sqrt(jacobian_norm_sq) / self.alpha
        applied, scale, before_amplitude, command_correction = project_command_difference(
            desired, jacobian_norm, self.alpha, self.local_gain_limit, self.amplitude_limit)
        self.reference.act(measured, tick)
        self.telemetry.append({
            'requested': (desired / self.alpha).copy(),
            'after_local_gain': before_amplitude.copy(),
            'applied': applied.copy(),
            'command_correction': command_correction.copy(),
            'local_jacobian_norm': jacobian_norm.copy(),
            'gain_scale': scale.copy(),
        })
        return command_correction


def _read_json(path):
    with open(path, encoding='utf-8') as stream:
        return json.load(stream)


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _source_fingerprints(aggregate_path, pid_screen_path, history):
    source_paths = (
        'tools/diagnose_stage4_h2.py', 'tools/stage4_hybrid_benchmark.py',
        'hybrid_controller.py', 'rl_core_ode.py', 'config_rl_ode.py',
        'ode_regulators.py', 'plant_equations.py', 'plant_batch.py', 'closed_loop.py',
    )
    source_hashes = {path: _sha256_file(os.path.join(ROOT, path)) for path in source_paths}
    source_hashes[os.path.relpath(aggregate_path, ROOT)] = _sha256_file(aggregate_path)
    source_hashes[os.path.relpath(pid_screen_path, ROOT)] = _sha256_file(pid_screen_path)
    weights = {row['checkpoint_path']: row.get('checkpoint_sha256') for row in history}
    digest = hashlib.sha256()
    for path, value in sorted(source_hashes.items()):
        digest.update(path.encode('utf-8'))
        digest.update(value.encode('ascii'))
    for path, value in sorted(weights.items()):
        digest.update(path.encode('utf-8'))
        digest.update(str(value).encode('ascii'))
    return source_hashes, weights, digest.hexdigest()


def _checkpoint_history(report):
    history = report.get('validation_checkpoint_history', [])
    valid = []
    for row in history:
        if not isinstance(row.get('validation'), dict):
            continue
        if not isinstance(row['validation'].get('gap_closure_by_family'), dict):
            continue
        valid.append(row)
    return valid


def _training_traces(node, path=(), architecture=None, seed=None):
    if isinstance(node, dict):
        arch_value = node.get('architecture_name', node.get('architecture', architecture))
        if isinstance(arch_value, dict):
            arch_value = arch_value.get('variant', architecture)
        seed_value = node.get('seed', seed)
        if 'training_trace' in node and isinstance(node['training_trace'], list):
            yield {
                'architecture': arch_value or 'unknown',
                'seed': int(seed_value) if seed_value is not None else None,
                'path': '.'.join(map(str, path)),
                'trace': node['training_trace'],
            }
        for key, value in node.items():
            key_lower = str(key).lower()
            if key == 'training_trace' or 'control' in key_lower or 'final' in key_lower:
                continue
            yield from _training_traces(value, (*path, key), arch_value, seed_value)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _training_traces(value, (*path, index), architecture, seed)


def _training_curve_rows(report, history=None):
    traces = list(_training_traces(report))
    for item in history or _checkpoint_history(report):
        if isinstance(item.get('training_trace'), list):
            traces.append({
                'architecture': item.get('architecture', 'unknown'),
                'seed': item.get('seed'),
                'path': 'validation_checkpoint_history.training_trace',
                'trace': item['training_trace'],
            })
    rows_by_run = {}
    for trace in traces:
        key = (trace['architecture'], trace['seed'])
        rows = [{
            'architecture': trace['architecture'], 'seed': trace['seed'],
            'trace_path': trace['path'], 'update': int(point['update']),
            'training_return': float(point['return']), 'kl': float(point['kl']),
        } for point in trace['trace']]
        if rows and (key not in rows_by_run or len(rows) > len(rows_by_run[key])):
            rows_by_run[key] = rows
    return [row for rows in rows_by_run.values() for row in rows]


def _training_return_summary(curves):
    grouped = {}
    for row in curves:
        grouped.setdefault((row['architecture'], row['seed']), []).append(row)
    result = []
    for (architecture, seed), rows in grouped.items():
        rows.sort(key=lambda row: row['update'])
        result.append({
            'architecture': architecture, 'seed': seed,
            'first_update': rows[0]['update'], 'first_return': rows[0]['training_return'],
            'last_update': rows[-1]['update'], 'last_return': rows[-1]['training_return'],
            'return_change_first_to_last': rows[-1]['training_return'] - rows[0]['training_return'],
            'update_count': len(rows),
        })
    return result


def _training_trace_availability(curves, history):
    traced = {row['architecture'] for row in curves}
    checkpoints = {}
    for row in history:
        checkpoints.setdefault(row['architecture'], set()).add(int(row['seed']))
    return {
        architecture: {
            'training_return_trace_available': architecture in traced,
            'training_trace_seeds': sorted({row['seed'] for row in curves
                                            if row['architecture'] == architecture}),
            'validation_checkpoint_seeds': sorted(checkpoints.get(architecture, set())),
            'note': ('PPO return trace was not persisted; no reward trend is inferred from checkpoints.'
                     if architecture not in traced else 'Persisted training returns are shown as recorded.'),
        }
        for architecture in ARCHITECTURES
    }


def _allowed_profiles(registry):
    train = list(registry['train'].values())
    validation = [profile for profile in registry['validation'].values()
                  if profile['name'].startswith('validation_extrapolation_')
                  and not profile.get('control_screening_required')
                  and profile.get('validation_role') is None]
    if not train or not validation:
        raise ValueError('train and validation-extrapolation profiles are required')
    if any(profile['split'] != 'train' for profile in train):
        raise ValueError('train diagnosis received a non-train profile')
    if any(profile['split'] != 'validation' for profile in validation):
        raise ValueError('validation diagnosis received a non-validation profile')
    return train, validation


def _seed(split, profile_index, scenario_index, replicate):
    base = TRAIN_SEED_BASE if split == 'train' else VALIDATION_SEED_BASE
    return base + profile_index * 100_000 + scenario_index * 1_000 + replicate


def _retuned_gains(profiles, pid_screen):
    screen_rows = {
        row['profile']: row for row in pid_screen.get('profiles', [])
        if str(row.get('profile', '')).startswith(('validation_extrapolation_', 'validation_extrapolation_a2_'))
    }
    gains = {}
    for index, profile in enumerate(profiles):
        screen = screen_rows.get(profile['name'])
        if screen and isinstance(screen.get('retuned_pid_gains'), dict):
            gains[profile['name']] = screen['retuned_pid_gains']
            continue
        gains_obj = R.tune_pid_for_params(
            profile['P'], n_cand=PID_CANDIDATES, seed=31_000_000 + index,
            actuator_delay=profile.get('actuator_delay_ticks', 0),
            actuator_lag_ticks=profile.get('actuator_lag_ticks', 0.0),
            **sensor_arguments(profile))
        gains[profile['name']] = {'kp': gains_obj.kp.tolist(), 'ki': gains_obj.ki.tolist(),
                                  'kd': gains_obj.kd.tolist()}
    return gains


def _simulate(profile, scenario, seed, controller, gains=None, diagnostics=False):
    disturbance = Sc.scenario(scenario)
    noise = measurement_noise(profile, [seed], T_TOTAL, N_PARAMS)
    response = _response_mask(profile, disturbance)
    params = _batch_params(profile['P'], 1)
    if gains is None:
        from tools.stage4_hybrid_benchmark import _pid as make_pid
        pid = make_pid(_load_base_pid()[0])
        residual = CNNResidual(controller, collect_diagnostics=diagnostics)
        combined = PIDCNNResidual(pid, residual)
        wrapped = DelayedActuator(combined, profile.get('actuator_delay_ticks', 0),
                                  lag_ticks=profile.get('actuator_lag_ticks', 0.0))
        env = CL.simulate_batch(O.BASE_PRODUCT, disturbance, noise, wrapped, P=params,
                                **sensor_arguments(profile))
        metric = _metrics_batch(profile, scenario, env, response)
        return metric, residual

    wrapped = DelayedActuator(controller, profile.get('actuator_delay_ticks', 0),
                              lag_ticks=profile.get('actuator_lag_ticks', 0.0))
    env = CL.simulate_batch(O.BASE_PRODUCT, disturbance, noise, wrapped, P=params,
                            **sensor_arguments(profile))
    return _metrics_batch(profile, scenario, env, response), None


def _pid_controllers(fixed_gains, tuned_gains):
    return _pid(fixed_gains), _pid(tuned_gains)


def _evaluate_oracle(profiles_by_split, fixed_gains, tuned_gains):
    rows = []
    telemetry = []
    for split, profiles in profiles_by_split.items():
        for profile_index, profile in enumerate(profiles):
            for scenario_index, scenario in enumerate(SCENARIOS):
                seeds = [_seed(split, profile_index, scenario_index, replicate)
                         for replicate in range(ORACLE_REPLICATES)]
                disturbance_one = Sc.scenario(scenario)
                disturbance = np.repeat(disturbance_one, ORACLE_REPLICATES, axis=0)
                noise = measurement_noise(profile, seeds, T_TOTAL, N_PARAMS)
                response = _response_mask(profile, disturbance_one)
                params = _batch_params(profile['P'], ORACLE_REPLICATES)
                base, retuned = _pid_controllers(fixed_gains, tuned_gains[profile['name']])
                oracle = PIDDifferenceResidual(_pid(tuned_gains[profile['name']]))
                oracle.base_pid = base
                hybrid = PIDCNNResidual(base, oracle)
                controllers = {
                    'pid_shaft_fixed': DelayedActuator(
                        _pid(fixed_gains), profile.get('actuator_delay_ticks', 0),
                        lag_ticks=profile.get('actuator_lag_ticks', 0.0)),
                    'pid_profile_retuned': DelayedActuator(
                        retuned, profile.get('actuator_delay_ticks', 0),
                        lag_ticks=profile.get('actuator_lag_ticks', 0.0)),
                    'pid_difference_oracle_bounded': DelayedActuator(
                        hybrid, profile.get('actuator_delay_ticks', 0),
                        lag_ticks=profile.get('actuator_lag_ticks', 0.0)),
                }
                metrics = {}
                for label, controller in controllers.items():
                    env = CL.simulate_batch(O.BASE_PRODUCT, disturbance, noise, controller,
                                            P=params, **sensor_arguments(profile))
                    metrics[label] = _metrics_batch(profile, scenario, env, response)
                for replicate, seed in enumerate(seeds):
                    rows.append({
                        'split': split, 'profile': profile['name'],
                        'profile_sha256': profile_fingerprint(profile),
                        'scenario': scenario, 'replicate': replicate, 'seed': seed,
                        **{label: {metric: float(values[replicate]) for metric, values in result.items()}
                           for label, result in metrics.items()},
                    })
                telemetry.extend(oracle.telemetry)
    return rows, _summarize_residual_samples(telemetry)


def _summarize_residual_samples(samples):
    if not samples:
        return {'sample_count': 0}
    requested = np.concatenate([row['requested'].reshape(-1) for row in samples])
    after_gain = np.concatenate([row['after_local_gain'].reshape(-1) for row in samples])
    applied = np.concatenate([row['applied'].reshape(-1) for row in samples])
    command_correction = np.concatenate([
        row.get('command_correction', RESIDUAL_ALPHA * row['applied']).reshape(-1)
        for row in samples
    ])
    norm = np.concatenate([
        row.get('local_jacobian_norm', row.get('local_gain_raw')).reshape(-1) for row in samples
    ])
    scale = np.concatenate([
        row.get('gain_scale', row.get('local_gain_scale')).reshape(-1) for row in samples
    ])
    return {
        'sample_count': int(applied.size),
        'requested_abs_quantiles': {str(q): float(np.quantile(np.abs(requested), q)) for q in (0.5, 0.9, 0.95, 0.99, 1.0)},
        'applied_abs_quantiles': {str(q): float(np.quantile(np.abs(applied), q)) for q in (0.5, 0.9, 0.95, 0.99, 1.0)},
        'command_correction_abs_quantiles': {str(q): float(np.quantile(np.abs(command_correction), q)) for q in (0.5, 0.9, 0.95, 0.99, 1.0)},
        'local_gain_attenuation_fraction': float(np.mean(scale < 1.0 - 1e-9)),
        'amplitude_saturation_fraction_after_gain_projection': float(
            np.mean(np.abs(after_gain) > RESIDUAL_AMPLITUDE_LIMIT + 1e-12)),
        'zero_applied_fraction': float(np.mean(np.abs(applied) <= 1e-12)),
        'raw_local_jacobian_quantiles': {str(q): float(np.quantile(norm, q)) for q in (0.5, 0.9, 0.95, 0.99, 1.0)},
        'gain_scale_quantiles': {str(q): float(np.quantile(scale, q)) for q in (0.5, 0.9, 0.95, 0.99, 1.0)},
    }


def _load_actor(item):
    path = item['checkpoint_path']
    if not os.path.isabs(path):
        path = os.path.join(ROOT, path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"missing registered checkpoint: {item['checkpoint_path']}")
    payload = torch.load(path, map_location='cpu', weights_only=True)
    architecture = payload['architecture']
    actor = __import__('rl_core_ode').ActorCritic(architecture, hybrid=True).cpu().float().eval()
    actor.load_state_dict(payload['state_dict'], strict=True)
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    if item.get('checkpoint_sha256') and digest.hexdigest() != item['checkpoint_sha256']:
        raise ValueError(f"checkpoint hash mismatch: {item['checkpoint_path']}")
    return actor


def _evaluate_checkpoint_on_train(item, profiles, fixed_gains, tuned_gains):
    actor = _load_actor(item)
    rows, residual_samples = [], []
    architecture = item['architecture']
    if architecture not in ARCHITECTURES:
        raise ValueError(f'unknown registered architecture: {architecture}')
    for profile_index, profile in enumerate(profiles):
        for scenario_index, scenario in enumerate(SCENARIOS):
            seed = _seed('train', profile_index, scenario_index, 0)
            fixed, retuned = _pid_controllers(fixed_gains, tuned_gains[profile['name']])
            fixed_metric, _ = _simulate(profile, scenario, seed, fixed, gains=tuned_gains[profile['name']])
            retuned_metric, _ = _simulate(profile, scenario, seed, retuned, gains=tuned_gains[profile['name']])
            candidate_metric, residual = _simulate(profile, scenario, seed, actor, diagnostics=True)
            fixed_iae = float(fixed_metric['IAE'][0])
            retuned_iae = float(retuned_metric['IAE'][0])
            candidate_iae = float(candidate_metric['IAE'][0])
            rows.append({
                'architecture': architecture, 'seed': item['seed'], 'update': item['updates'],
                'profile': profile['name'], 'profile_sha256': profile_fingerprint(profile),
                'scenario': scenario, 'evaluation_seed': seed,
                'fixed_iae': fixed_iae, 'retuned_iae': retuned_iae,
                'candidate_iae': candidate_iae,
                'gap_closure': ((fixed_iae - candidate_iae) / (fixed_iae - retuned_iae)
                                if fixed_iae > retuned_iae else None),
                'reference_gap': fixed_iae - retuned_iae,
                'eligible_by_pid_only_10_percent_rule': bool(
                    fixed_iae > 0.0 and fixed_iae - retuned_iae >= 0.10 * fixed_iae),
                'residual': _summarize_residual_samples(residual.diagnostic_samples),
            })
            residual_samples.extend(residual.diagnostic_samples)
    summary = {}
    for scenario in SCENARIOS:
        subset = [row for row in rows if row['scenario'] == scenario]
        if scenario in ACTIVE_SCENARIOS:
            all_profile_closure = gap_closure(
                [row['fixed_iae'] for row in subset],
                [row['retuned_iae'] for row in subset],
                [row['candidate_iae'] for row in subset])
            eligible = [row for row in subset
                        if row['fixed_iae'] > 0.0
                        and row['reference_gap'] >= 0.10 * row['fixed_iae']]
            closure = gap_closure(
                [row['fixed_iae'] for row in eligible],
                [row['retuned_iae'] for row in eligible],
                [row['candidate_iae'] for row in eligible]) if eligible else {
                    'fixed_mean_IAE': None, 'retuned_mean_IAE': None,
                    'candidate_mean_IAE': None, 'reference_gap': None,
                    'eligible_reference_gap': False, 'closure': None,
                }
            summary[scenario] = {
                **closure,
                'eligible_profile_count': len(eligible),
                'total_profile_count': len(subset),
                'all_profile_unfiltered': all_profile_closure,
            }
        else:
            summary[scenario] = {
                'fixed_mean_IAE': float(np.mean([row['fixed_iae'] for row in subset])),
                'candidate_mean_IAE': float(np.mean([row['candidate_iae'] for row in subset])),
                'not_a_control_or_acceptance_result': True,
            }
    summary['median_gap_closure_S1_S3'] = float(np.median([
        summary[scenario]['closure'] for scenario in ACTIVE_SCENARIOS
        if summary[scenario]['closure'] is not None])) if all(
            summary[scenario]['closure'] is not None for scenario in ACTIVE_SCENARIOS) else None
    summary['residual_distribution_train'] = _summarize_residual_samples(residual_samples)
    summary['profile_count'] = len(profiles)
    summary['replicates_per_profile_scenario'] = 1
    return summary, rows


def _validation_curve(history):
    points = []
    for item in history:
        family = item['validation']['gap_closure_by_family']
        points.append({
            'architecture': item['architecture'], 'seed': int(item['seed']),
            'update': int(item['updates']),
            **{scenario: family.get(scenario) for scenario in ACTIVE_SCENARIOS},
            'median_gap_closure': item['validation'].get('median_gap_closure'),
            'checkpoint_sha256': item.get('checkpoint_sha256'),
            'checkpoint_path': item.get('checkpoint_path'),
        })
    return points


def _oracle_profile_gaps(rows):
    groups = {}
    for row in rows:
        if row['scenario'] not in ACTIVE_SCENARIOS:
            continue
        key = (row['split'], row['profile'], row['scenario'])
        groups.setdefault(key, []).append(row)
    result = []
    for (split, profile, scenario), group in groups.items():
        fixed = [row['pid_shaft_fixed']['IAE'] for row in group]
        retuned = [row['pid_profile_retuned']['IAE'] for row in group]
        oracle = [row['pid_difference_oracle_bounded']['IAE'] for row in group]
        gap = gap_closure(fixed, retuned, oracle)
        gap['relative_reference_gap'] = (gap['reference_gap'] / gap['fixed_mean_IAE']
                                         if gap['fixed_mean_IAE'] > 0.0 else None)
        gap['eligible_by_pid_only_10_percent_rule'] = bool(
            gap['fixed_mean_IAE'] > 0.0 and gap['reference_gap'] >= 0.10 * gap['fixed_mean_IAE'])
        result.append({'split': split, 'profile': profile, 'scenario': scenario, **gap})
    return result


def _aggregate_oracle(rows):
    summary = {}
    profile_gaps = _oracle_profile_gaps(rows)
    for split in ('train', 'validation'):
        split_summary = {}
        for scenario in SCENARIOS:
            subset = [row for row in rows if row['split'] == split and row['scenario'] == scenario]
            controllers = ('pid_shaft_fixed', 'pid_profile_retuned', 'pid_difference_oracle_bounded')
            split_summary[scenario] = {
                label: {metric: float(np.mean([row[label][metric] for row in subset]))
                        for metric in ('IAE', 'static', 'Ts', 'OS', 'FA')}
                for label in controllers
            }
            if scenario in ACTIVE_SCENARIOS:
                split_summary[scenario]['all_profile_gap_closure'] = gap_closure(
                    [row['pid_shaft_fixed']['IAE'] for row in subset],
                    [row['pid_profile_retuned']['IAE'] for row in subset],
                    [row['pid_difference_oracle_bounded']['IAE'] for row in subset])
                eligible = [row for row in profile_gaps
                            if row['split'] == split and row['scenario'] == scenario
                            and row['eligible_by_pid_only_10_percent_rule']]
                split_summary[scenario]['gap_closure_eligible_profiles'] = (
                    gap_closure(
                        [row['fixed_mean_IAE'] for row in eligible],
                        [row['retuned_mean_IAE'] for row in eligible],
                        [row['candidate_mean_IAE'] for row in eligible]) if eligible else {
                            'fixed_mean_IAE': None, 'retuned_mean_IAE': None,
                            'candidate_mean_IAE': None, 'reference_gap': None,
                            'eligible_reference_gap': False, 'closure': None,
                        })
                split_summary[scenario]['gap_closure_eligible_profiles']['eligible_profile_count'] = len(eligible)
                split_summary[scenario]['gap_closure_eligible_profiles']['total_profile_count'] = len(
                    [row for row in profile_gaps if row['split'] == split and row['scenario'] == scenario])
                split_summary[scenario]['gap_closure_eligible_profiles']['median_individual_profile_closure'] = (
                    float(np.median([row['closure'] for row in eligible if row['closure'] is not None]))
                    if eligible else None)
        closures = [split_summary[scenario]['gap_closure_eligible_profiles']['closure']
                    for scenario in ACTIVE_SCENARIOS
                    if split_summary[scenario]['gap_closure_eligible_profiles']['closure'] is not None]
        split_summary['median_gap_closure_S1_S3'] = float(np.median(closures)) if len(closures) == 3 else None
        all_closures = [split_summary[scenario]['all_profile_gap_closure']['closure']
                        for scenario in ACTIVE_SCENARIOS
                        if split_summary[scenario]['all_profile_gap_closure']['closure'] is not None]
        split_summary['median_gap_closure_all_profiles_S1_S3'] = (
            float(np.median(all_closures)) if len(all_closures) == 3 else None)
        split_summary['profile_count'] = len({row['profile'] for row in rows if row['split'] == split})
        split_summary['profile_gaps'] = [row for row in profile_gaps if row['split'] == split]
        split_summary['replicates_per_profile_scenario'] = ORACLE_REPLICATES
        summary[split] = split_summary
    return summary


def _write_plot(report, path):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)
    trace_groups = {}
    for row in report['training_curves']:
        key = (row['architecture'], row['seed'])
        trace_groups.setdefault(key, []).append(row)
    for (architecture, seed), rows in trace_groups.items():
        rows.sort(key=lambda item: item['update'])
        label = f'{architecture} / {seed}'
        axes[0].plot([row['update'] for row in rows], [row['training_return'] for row in rows],
                     marker='o', label=label)

    validation_groups = {}
    for row in report['validation_curves']:
        key = (row['architecture'], row['seed'])
        validation_groups.setdefault(key, []).append(row)
    for (architecture, seed), rows in validation_groups.items():
        rows.sort(key=lambda item: item['update'])
        axes[1].plot([row['update'] for row in rows], [row['median_gap_closure'] for row in rows],
                     marker='o', label=f'{architecture} / {seed}')

    train_groups = {}
    for row in report['checkpoint_diagnostics']:
        key = (row['architecture'], row['seed'])
        train_groups.setdefault(key, []).append(row)
    for (architecture, seed), rows in train_groups.items():
        rows.sort(key=lambda item: item['update'])
        axes[2].plot([row['update'] for row in rows],
                     [row['train_metrics']['median_gap_closure_S1_S3'] for row in rows],
                     marker='o', label=f'{architecture} / {seed}')

    for index, title in enumerate(('PPO training return', 'Validation gap closure', 'Train audit gap closure')):
        axes[index].set_title(title)
        axes[index].set_xlabel('PPO update')
        axes[index].grid(True, alpha=0.3)
        axes[index].legend(fontsize=7, loc='best')
    for axis in axes[1:]:
        axis.axhline(0.30, color='tab:red', linestyle='--', label='q_min = 0.30')
        axis.axhline(0.0, color='black', linewidth=0.8)
    axes[1].set_ylabel('Median gap closure')
    axes[2].set_ylabel('Ratio-of-means closure, PID-eligible train profiles')
    figure.suptitle('Stage 4 diagnostics — training/validation only; not confirmatory')
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _write_markdown(report, path):
    def fmt(value, digits=4):
        return 'n/a' if value is None or not np.isfinite(value) else f'{value:.{digits}f}'
    lines = [
        '# Stage 4: диагностика H2 на train/validation',
        '',
        f"Отчёт собран {report['created_local_date']}; commit `{report.get('git_commit') or 'unknown'}`.",
        'Только train и validation-extrapolation. Control/final CNN-оценки не запускались и не открывались.',
        'Статус preregistration авторский; подтверждение научного руководителя ожидается.',
        '',
        '## Условия и интерпретация',
        '',
        f"Residual caps: амплитуда `{report['residual_caps']['amplitude']}`, alpha `{report['residual_caps']['alpha']}`, "
        f"локальный gain `{report['residual_caps']['local_gain']}` (эффективный предел `{report['residual_caps']['effective_gain']}`); "
        f"max command correction `{report['residual_caps']['command_correction_max']}`.",
        'Command-difference oracle подаёт `u_retuned − u_fixed` и проецирует его на эти caps. Это конкретный counterfactual, '
        'не глобальное доказательство невозможности для любой residual-политики.',
        'Нулевой residual тривиально совпадает с fixed PID; такой H1/stability результат не свидетельствует о полезности H2.',
        '',
        '## Oracle capacity',
        '',
        '| Split | Scenario | Fixed IAE | Retuned IAE | Bounded oracle IAE | Gap closure | Eligible profiles |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for split in ('train', 'validation'):
        for scenario in ACTIVE_SCENARIOS:
            item = report['oracle_summary'][split][scenario]
            closure = item['gap_closure_eligible_profiles']
            lines.append(f"| {split} | {scenario} | {fmt(closure['fixed_mean_IAE'])} | "
                         f"{fmt(closure['retuned_mean_IAE'])} | "
                         f"{fmt(closure['candidate_mean_IAE'])} | "
                         f"{fmt(closure['closure'])} | {closure['eligible_profile_count']}/"
                         f"{closure['total_profile_count']} eligible profiles |")
        lines.append(f"| {split} | **median eligible** | — | — | — | "
                     f"**{fmt(report['oracle_summary'][split]['median_gap_closure_S1_S3'])}** | "
                     f"{report['oracle_summary'][split]['profile_count']} profiles |")
    lines.extend(['', '## Динамика PPO и validation gap', '',
                  'См. JSON-поля `training_curves` и `validation_curves`; `training_return` — фактический PPO return, '
                  'а train gap curve пересчитана на фиксированных профилях train (один парный seed на профиль/сценарий).',
                  'Validation gap взят только из заранее сохранённых extrapolation-метрик; control-поля отброшены.', '',
                  'Для `channel_cnn` PPO return trace не сохранён: график reward отсутствует и вывод о росте награды не делается. '
                  'Train gap при этом пересчитан для каждого доступного CNN checkpoint.', '',
                  '![Диагностические кривые](../diagnostics/stage4_h2_training_curves.png)', '',
                  '| Architecture | Seed | First return | Last return | Change | Updates |',
                  '|---|---:|---:|---:|---:|---:|'])
    for row in report.get('training_return_summary', []):
        lines.append(f"| {row['architecture']} | {row['seed']} | {row['first_return']:.3f} | "
                     f"{row['last_return']:.3f} | {row['return_change_first_to_last']:+.3f} | "
                     f"{row['update_count']} |")
    lines.extend(['',
                  '| Architecture | Seed | Update | Median train gap S1–S3 | Median |r| | P95 |r| | Local gain attenuation | Amplitude saturation |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|'])
    for row in report['checkpoint_diagnostics']:
        stats = row['train_metrics']['residual_distribution_train']
        q = stats.get('applied_abs_quantiles', {})
        lines.append(f"| {row['architecture']} | {row['seed']} | {row['update']} | "
                     f"{fmt(row['train_metrics']['median_gap_closure_S1_S3'])} | "
                     f"{fmt(q.get('0.5'), 5)} | {fmt(q.get('0.95'), 5)} | "
                     f"{fmt(stats.get('local_gain_attenuation_fraction'), 3)} | "
                     f"{fmt(stats.get('amplitude_saturation_fraction_after_gain_projection'), 3)} |")
    lines.extend(['', '## Budget and stopping rule', '',
                  'Недозавершённый `channel_cnn` run seed `9100003` с 5 updates засчитан как использованная 3-я попытка. '
                  'Новых обучений этот анализ не выполнял.',
                  'Если bounded command-difference oracle проходит H2, следующий возможный шаг — только после фиксации '
                  'протокольной поправки A1 (причина, метод imitation-start, дата и commit hash). Если он не проходит, '
                  'фиксируется провал этого oracle при caps; универсальная недостижимость не заявляется.',
                  'Final/control остаются закрытыми до отдельного подтверждения и замороженного кандидата, прошедшего validation.', ''])
    with open(path, 'w', encoding='utf-8', newline='\n') as stream:
        stream.write('\n'.join(lines))


def run_diagnostic(aggregate_path=DEFAULT_AGGREGATE, pid_screen_path=DEFAULT_PID_SCREEN,
                   report_path=DEFAULT_REPORT, markdown_path=DEFAULT_MARKDOWN):
    aggregate = _read_json(aggregate_path)
    pid_screen = _read_json(pid_screen_path)
    registry = stage4_profile_registry()
    train_profiles, validation_profiles = _allowed_profiles(registry)
    profiles_by_split = {'train': train_profiles, 'validation': validation_profiles}
    all_profiles = train_profiles + validation_profiles
    tuned = _retuned_gains(all_profiles, pid_screen)
    fixed_gains, _ = _load_base_pid()

    oracle_rows, oracle_residual_stats = _evaluate_oracle(profiles_by_split, fixed_gains, tuned)
    history = _checkpoint_history(aggregate)
    if not history:
        raise ValueError('aggregate report has no validation-only checkpoint history')

    training_curves = _training_curve_rows(aggregate, history)

    checkpoint_diagnostics = []
    for item in history:
        train_metrics, train_gap_by_profile = _evaluate_checkpoint_on_train(
            item, train_profiles, fixed_gains, tuned)
        checkpoint_diagnostics.append({
            'architecture': item['architecture'], 'seed': int(item['seed']),
            'update': int(item['updates']), 'checkpoint_sha256': item.get('checkpoint_sha256'),
            'checkpoint_path': item.get('checkpoint_path'), 'train_metrics': train_metrics,
            'train_gap_by_profile': train_gap_by_profile,
        })

    report = {
        'study': 'Stage 4 H2 capacity diagnosis; train and validation-extrapolation only',
        'created_local_date': date.today().isoformat(),
        'git_commit': None,
        'preregistration_status': 'authored_before_training; supervisor_confirmation_pending',
        'train_profiles': [{'name': p['name'], 'sha256': profile_fingerprint(p)} for p in train_profiles],
        'validation_extrapolation_profiles': [
            {'name': p['name'], 'sha256': profile_fingerprint(p)} for p in validation_profiles],
        'control_profiles_evaluated': False, 'final_profiles_evaluated': False,
        'new_training_started': False,
        'incomplete_attempt_accounting': {
            'architecture': 'channel_cnn', 'seed': 9_100_003, 'completed_updates': [5],
            'attempt_number': 3, 'budget_status': 'USED_INCOMPLETE_NOT_ELIGIBLE',
        },
        'residual_caps': {
            'alpha': RESIDUAL_ALPHA, 'local_gain': RESIDUAL_LOCAL_GAIN_LIMIT,
            'effective_gain': RESIDUAL_ALPHA * RESIDUAL_LOCAL_GAIN_LIMIT,
            'amplitude': RESIDUAL_AMPLITUDE_LIMIT,
            'command_correction_max': RESIDUAL_ALPHA * RESIDUAL_AMPLITUDE_LIMIT,
        },
        'oracle_definition': 'retuned PID command minus fixed shaft PID command at identical current measurement; '
                             'divide by alpha to obtain residual r, then apply residual-coordinate local-gain and amplitude caps; '
                             'finite-difference local derivative with PID memories fixed',
        'action_scaling': {
            'policy_residual': 'RESIDUAL_MAX * tanh(actor(window))',
            'applied_command': 'sat(u_PID + alpha * r)',
            'local_gain_coordinates': 'residual r, before multiplication by alpha',
            'previous_report_status': 'superseded: external CNN evaluator used HEAD.DU_MAX instead of HYBRID.RESIDUAL_MAX',
        },
        'oracle_is_global_upper_bound': False,
        'oracle_replicates_per_profile_scenario': ORACLE_REPLICATES,
        'oracle_summary': _aggregate_oracle(oracle_rows),
        'oracle_residual_statistics': oracle_residual_stats,
        'oracle_records': oracle_rows,
        'training_curves': training_curves,
        'training_return_summary': _training_return_summary(training_curves),
        'training_trace_availability': _training_trace_availability(training_curves, history),
        'validation_curves': _validation_curve(history),
        'checkpoint_diagnostics': checkpoint_diagnostics,
        'source_validation_checkpoint_count': len(history),
        'source_files_sha256': _source_fingerprints(
            aggregate_path, pid_screen_path, history)[0],
        'checkpoint_sha256_by_path': _source_fingerprints(
            aggregate_path, pid_screen_path, history)[1],
        'analysis_bundle_sha256': _source_fingerprints(
            aggregate_path, pid_screen_path, history)[2],
        'method_notes': [
            'This report supersedes the earlier H2 diagnostic: its external CNN residual action scale differed from PPO RLEnv and overstated the available correction.',
            'Train gap audit is an exploratory fixed-profile panel with one paired noise seed per profile/scenario; it is not acceptance.',
            'Validation gap points use only saved validation-extrapolation family metrics; validation control results are not used.',
            'Residual telemetry describes the learned action on train trajectories; it does not unlock control or final.',
            'A failed command-difference oracle does not prove that no alternative residual policy can meet q_min.',
        ],
    }
    try:
        report['git_commit'] = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)
    with open(report_path, 'w', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    _write_plot(report, DEFAULT_PLOT)
    _write_markdown(report, markdown_path)
    return report


def reaggregate_existing(report_path=DEFAULT_REPORT, markdown_path=DEFAULT_MARKDOWN,
                         aggregate_path=DEFAULT_AGGREGATE):
    """Recompute only profile-eligibility summaries from saved train/validation records."""
    report = _read_json(report_path)
    if report.get('control_profiles_evaluated') or report.get('final_profiles_evaluated'):
        raise ValueError('refusing to reaggregate a report that evaluated locked splits')
    rows = report.get('oracle_records')
    if not rows:
        raise ValueError('report has no saved oracle episodes to reaggregate')
    report['oracle_summary'] = _aggregate_oracle(rows)
    aggregate = _read_json(aggregate_path)
    history = _checkpoint_history(aggregate)
    report['training_curves'] = _training_curve_rows(aggregate, history)
    report['training_return_summary'] = _training_return_summary(report['training_curves'])
    report['training_trace_availability'] = _training_trace_availability(report['training_curves'], history)
    report['validation_curves'] = _validation_curve(history)
    for checkpoint in report.get('checkpoint_diagnostics', []):
        train_rows = checkpoint.get('train_gap_by_profile', [])
        metrics = checkpoint['train_metrics']
        for scenario in SCENARIOS:
            subset = [row for row in train_rows if row['scenario'] == scenario]
            if scenario not in ACTIVE_SCENARIOS:
                continue
            all_profile = gap_closure(
                [row['fixed_iae'] for row in subset],
                [row['retuned_iae'] for row in subset],
                [row['candidate_iae'] for row in subset])
            eligible = [row for row in subset
                        if row['fixed_iae'] > 0.0
                        and row['fixed_iae'] - row['retuned_iae'] >= 0.10 * row['fixed_iae']]
            for row in subset:
                row['eligible_by_pid_only_10_percent_rule'] = bool(
                    row['fixed_iae'] > 0.0
                    and row['fixed_iae'] - row['retuned_iae'] >= 0.10 * row['fixed_iae'])
            selected = gap_closure(
                [row['fixed_iae'] for row in eligible],
                [row['retuned_iae'] for row in eligible],
                [row['candidate_iae'] for row in eligible]) if eligible else {
                    'fixed_mean_IAE': None, 'retuned_mean_IAE': None,
                    'candidate_mean_IAE': None, 'reference_gap': None,
                    'eligible_reference_gap': False, 'closure': None,
                }
            metrics[scenario] = {
                **selected,
                'eligible_profile_count': len(eligible),
                'total_profile_count': len(subset),
                'all_profile_unfiltered': all_profile,
            }
        closures = [metrics[scenario]['closure'] for scenario in ACTIVE_SCENARIOS
                    if metrics[scenario]['closure'] is not None]
        metrics['median_gap_closure_S1_S3'] = (
            float(np.median(closures)) if len(closures) == len(ACTIVE_SCENARIOS) else None)
        metrics['eligible_profile_count_by_scenario'] = {
            scenario: metrics[scenario]['eligible_profile_count'] for scenario in ACTIVE_SCENARIOS}
    report['eligibility_rule'] = (
        'For each profile and scenario, include only if fixed PID mean IAE > retuned PID mean IAE '
        'by at least 10% of fixed PID mean; no CNN metric is used for screening.')
    with open(report_path, 'w', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    _write_plot(report, DEFAULT_PLOT)
    _write_markdown(report, markdown_path)
    return report


def print_saved_summary(report_path=DEFAULT_REPORT):
    report = _read_json(report_path)
    if report.get('control_profiles_evaluated') or report.get('final_profiles_evaluated'):
        raise ValueError('refusing to summarize a report that evaluated locked splits')
    print('Bounded command-difference oracle — ratio-of-means gap closure, eligible PID-only profiles:')
    for split in ('train', 'validation'):
        summary = report['oracle_summary'][split]
        print(f"  {split}: median S1-S3={summary['median_gap_closure_S1_S3']}; "
              f"profiles={summary['profile_count']}; replicates={summary['replicates_per_profile_scenario']}")
        for scenario in ACTIVE_SCENARIOS:
            metric = summary[scenario]['gap_closure_eligible_profiles']
            print(f"    {scenario}: closure={metric['closure']}; eligible="
                  f"{metric['eligible_profile_count']}/{metric['total_profile_count']}; "
                  f"reference_gap={metric['reference_gap']}")
    print('CNN train audit — one paired seed per train profile/scenario; not acceptance:')
    for row in report['checkpoint_diagnostics']:
        metrics = row['train_metrics']
        residual = metrics['residual_distribution_train']
        quantiles = residual.get('applied_abs_quantiles', {})
        closures = ', '.join(f"{scenario}={metrics[scenario]['closure']}"
                             f"({metrics[scenario]['eligible_profile_count']}/"
                             f"{metrics[scenario]['total_profile_count']})"
                             for scenario in ACTIVE_SCENARIOS)
        print(f"  {row['architecture']} seed={row['seed']} update={row['update']}: "
              f"median={metrics['median_gap_closure_S1_S3']}; {closures}; "
              f"|r| p50/p95/max={quantiles.get('0.5')}/{quantiles.get('0.95')}/"
              f"{quantiles.get('1.0')}; gain attenuation="
              f"{residual.get('local_gain_attenuation_fraction')}; amplitude saturation="
              f"{residual.get('amplitude_saturation_fraction_after_gain_projection')}")
    print('Persisted PPO reward trace availability:')
    for architecture, status in report['training_trace_availability'].items():
        print(f"  {architecture}: available={status['training_return_trace_available']}; "
              f"trace_seeds={status['training_trace_seeds']}; "
              f"checkpoint_seeds={status['validation_checkpoint_seeds']}")
    print('Control/final evaluated: False; new training: False')


def main():
    parser = argparse.ArgumentParser(description='Diagnose residual capacity without opening control/final')
    parser.add_argument('--aggregate', default=DEFAULT_AGGREGATE)
    parser.add_argument('--pid-screen', default=DEFAULT_PID_SCREEN)
    parser.add_argument('--output-json', default=DEFAULT_REPORT)
    parser.add_argument('--output-md', default=DEFAULT_MARKDOWN)
    parser.add_argument('--output-plot', default=DEFAULT_PLOT)
    parser.add_argument('--reaggregate-existing', action='store_true',
                        help='recompute profile-eligibility summaries from the saved train/validation diagnostic')
    parser.add_argument('--summary-existing', action='store_true',
                        help='print concise train/validation diagnostics from the saved report')
    args = parser.parse_args()
    if args.summary_existing:
        print_saved_summary(args.output_json)
        return 0
    if args.reaggregate_existing:
        report = reaggregate_existing(args.output_json, args.output_md, args.aggregate)
        print(f"reaggregated saved records; oracle_train_eligible_median="
              f"{report['oracle_summary']['train']['median_gap_closure_S1_S3']}; "
              f"oracle_validation_eligible_median="
              f"{report['oracle_summary']['validation']['median_gap_closure_S1_S3']}; "
              'control/final=False')
        return 0
    report = run_diagnostic(args.aggregate, args.pid_screen, args.output_json, args.output_md)
    if args.output_plot != DEFAULT_PLOT:
        _write_plot(report, args.output_plot)
    print(f"checkpoints={report['source_validation_checkpoint_count']}; "
          f"oracle_train_median_gap={report['oracle_summary']['train']['median_gap_closure_S1_S3']}; "
          f"oracle_validation_median_gap={report['oracle_summary']['validation']['median_gap_closure_S1_S3']}; "
          f"new_training={report['new_training_started']}; control/final=False")
    print(f"saved: {args.output_json}; {args.output_md}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())