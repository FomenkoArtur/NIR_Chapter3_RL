"""Development-only nonlinear H3 gain-corner screen; no CNN training or holdouts."""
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
from tools import audit_h3_dev_gain_targets as target_audit
from tools.audit_h3_gain_corners import _output_radius, gain_scheduled_pid_matrix
from tools.scalability_profiles import measurement_noise, stage4_profile_registry
from tools.screen_stage4_baselines import (_batch_params, _load_base_pid,
                                           _metrics_batch, _response_mask)
from tools.stage4_hybrid_benchmark import (DelayedActuator, _measured_k, _true_k,
                                           nominal_rls_reference)

TARGET_JSON = target_audit.OUTPUT_JSON
OUTPUT_JSON = os.path.join(ROOT, 'diagnostics', 'stage4_a4_dev_corner_screen.json')
OUTPUT_MD = os.path.join(ROOT, 'docs', 'STAGE4_A4_DEV_CORNER_SCREEN.md')
REPLICATES = 6
SEED_BASE = 94_100_000
SCENARIOS = ('S1', 'S2', 'S3', 'S4')
RAMP_TICKS = 20
GAIN_EMA_BETA = 0.20
MAX_LOG_GAIN_STEP = 0.0025
DIVERGENCE_Y_LIMIT = 100.0
DIVERGENCE_STATE_LIMIT = 1e12


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _load_gain_data(path):
    with open(path, encoding='utf-8') as stream:
        report = json.load(stream)
    if report.get('design', {}).get('split') != 'development':
        raise ValueError('gain bounds must be derived exclusively from development profiles')
    if (report.get('cnn_weights_loaded') is not False
            or report.get('control_final_opened') is not False):
        raise ValueError('CNN or holdout outcomes must not be used to derive the gain grid')
    return report


def _make_corner_grid(bounds):
    p_low = np.asarray(bounds['kp_low'], dtype=float)
    p_high = np.asarray(bounds['kp_high'], dtype=float)
    i_low = np.asarray(bounds['ki_low'], dtype=float)
    i_high = np.asarray(bounds['ki_high'], dtype=float)
    for array in (p_low, p_high, i_low, i_high):
        if array.shape != (N_PARAMS,) or not np.isfinite(array).all() or np.any(array <= 0.0):
            raise ValueError('per-channel gain bounds must be positive finite vectors of length 8')
    if np.any(p_low > p_high) or np.any(i_low > i_high):
        raise ValueError('gain bounds must be ordered')
    midpoint_p, midpoint_i = np.sqrt(p_low * p_high), np.sqrt(i_low * i_high)
    corners = []

    def add(name, m0, m1, mi):
        corners.append({'name': name, 'm0': np.asarray(m0, dtype=float),
                         'm1': np.asarray(m1, dtype=float),
                         'mi': np.asarray(mi, dtype=float)})

    add('all_low', p_low.copy(), p_low.copy(), i_low.copy())
    add('all_high', p_high.copy(), p_high.copy(), i_high.copy())
    for parameter, low, high, midpoint in (
            ('m0', p_low, p_high, midpoint_p),
            ('m1', p_low, p_high, midpoint_p),
            ('mi', i_low, i_high, midpoint_i)):
        for channel in range(N_PARAMS):
            for side, endpoint in (('low', low), ('high', high)):
                m0, m1, mi = midpoint_p.copy(), midpoint_p.copy(), midpoint_i.copy()
                {'m0': m0, 'm1': m1, 'mi': mi}[parameter][channel] = endpoint[channel]
                add(f'{parameter}_x{channel + 1}_{side}', m0, m1, mi)
    return corners


def _make_episode(profile, scenario, seeds, profile_index, scenario_index):
    batch = len(seeds)
    params = _batch_params(profile['P'], batch)
    disturbance = np.repeat(Sc.scenario(scenario), batch, axis=0)
    noise = measurement_noise(profile, seeds, T_TOTAL, N_PARAMS)
    response = _response_mask(profile, Sc.scenario(scenario))
    return {'P': params, 'D': disturbance, 'noise': noise, 'response': response,
            'seeds': list(seeds), 'profile_index': profile_index,
            'scenario_index': scenario_index}


def _simulate(profile, episode, regulator):
    env = CL.simulate_batch(O.BASE_PRODUCT, episode['D'], episode['noise'], regulator,
                            P=episode['P'])
    metrics = _metrics_batch(profile, SCENARIOS[episode['scenario_index']], env,
                             episode['response'])
    y = np.asarray(env.Y_TRUE)
    u = np.asarray(env.U)
    states = np.asarray(env.S)
    finite = (np.isfinite(y).all(axis=(1, 2)) & np.isfinite(u).all(axis=(1, 2))
              & np.isfinite(states).all(axis=1))
    diverged = (~finite | (np.max(np.abs(y), axis=(1, 2)) > DIVERGENCE_Y_LIMIT)
                | (np.max(np.abs(states), axis=1) > DIVERGENCE_STATE_LIMIT))
    metrics = {key: np.asarray(value, dtype=float) for key, value in metrics.items()}
    metrics['diverged'] = diverged.astype(float)
    metrics['max_u'] = np.max(np.abs(u), axis=(1, 2))
    du = np.diff(np.concatenate((np.zeros((len(u), 1, N_PARAMS)), u), axis=1), axis=1)
    metrics['max_du'] = np.max(np.abs(du), axis=(1, 2))
    true_k = _true_k(y)
    measured_k = _measured_k(np.asarray(env.N))
    metrics['K_IAE_true'] = np.abs(true_k[:, T_START:] - G).sum(axis=1)
    metrics['K_IAE_measured'] = np.abs(measured_k[:, T_START:] - G).sum(axis=1)
    metrics['raw_K_any_outside_band'] = (np.abs(measured_k - G) > DELTA).any(axis=1).astype(float)
    return metrics, env


def _record_metrics(records, profile, scenario, controller, corner, seeds, metrics):
    for index, seed in enumerate(seeds):
        item = {'profile': profile, 'scenario': scenario, 'controller': controller,
                'corner': corner, 'replicate': index, 'seed': int(seed)}
        for key, values in metrics.items():
            value = float(values[index])
            item[key] = value if np.isfinite(value) else None
        records.append(item)


def _episode_summary(records, profiles, corners):
    grouped = {}
    for row in records:
        grouped.setdefault((row['controller'], row['corner'], row['scenario']), {}) \
            .setdefault(row['profile'], []).append(row)
    summary = {}
    for corner in [None, *[item['name'] for item in corners]]:
        controllers = ('pid_shaft_fixed', 'pid_profile_retuned', 'pid_shaft_rls_adaptive') \
            if corner is None else ('h3_gain_corner',)
        for controller in controllers:
            report = {'by_scenario': {}, 'overall': {}}
            for scenario in SCENARIOS:
                profile_metrics = {}
                for profile in profiles:
                    rows = grouped.get((controller, corner, scenario), {}).get(profile['name'], [])
                    if not rows:
                        continue
                    profile_metrics[profile['name']] = {
                        metric: float(np.mean([row[metric] for row in rows
                                               if row.get(metric) is not None]))
                        if any(row.get(metric) is not None for row in rows) else None
                        for metric in ('IAE', 'K_IAE_true', 'measured_K_IAE', 'FA', 'static',
                                       'Ts', 'OS', 'diverged', 'max_u', 'max_du',
                                       'raw_K_any_outside_band', 'final_m0_scale_mean',
                                       'final_m1_scale_mean', 'final_mi_scale_mean')
                    }
                report['by_scenario'][scenario] = profile_metrics
            summary[(controller, corner)] = report

    baseline_summary = {name: summary[(name, None)] for name in
                        ('pid_shaft_fixed', 'pid_profile_retuned', 'pid_shaft_rls_adaptive')}
    corner_summaries = []
    for corner in corners:
        report = {'corner': corner['name'], 'scenarios': {}, 'nonlinear_safety': {}}
        max_iae_ratio, max_fa_delta, divergence = 0.0, -np.inf, False
        for scenario in SCENARIOS:
            candidate_profiles = summary[('h3_gain_corner', corner['name'])]['by_scenario'][scenario]
            fixed_profiles = baseline_summary['pid_shaft_fixed']['by_scenario'][scenario]
            matched_profiles = baseline_summary['pid_profile_retuned']['by_scenario'][scenario]
            rls_profiles = baseline_summary['pid_shaft_rls_adaptive']['by_scenario'][scenario]
            profile_rows = {}
            for profile in candidate_profiles:
                candidate = candidate_profiles[profile]
                fixed = fixed_profiles.get(profile, {})
                matched = matched_profiles.get(profile, {})
                rls = rls_profiles.get(profile, {})
                if candidate.get('IAE') is not None and fixed.get('IAE') not in (None, 0.0):
                    ratio = candidate['IAE'] / fixed['IAE']
                    max_iae_ratio = max(max_iae_ratio, ratio)
                else:
                    ratio = None
                fa_delta = (candidate['FA'] - fixed['FA']
                            if candidate.get('FA') is not None and fixed.get('FA') is not None else None)
                if fa_delta is not None:
                    max_fa_delta = max(max_fa_delta, fa_delta)
                diverged = bool(candidate.get('diverged') is None or candidate['diverged'] > 0.0)
                divergence = divergence or diverged
                profile_rows[profile] = {
                    'candidate': candidate, 'fixed_pid': fixed, 'matched_pid': matched,
                    'rls_pid': rls, 'iae_ratio_vs_fixed': ratio, 'fa_delta_vs_fixed': fa_delta,
                }
            report['scenarios'][scenario] = profile_rows
        report['nonlinear_safety'] = {
            'max_profile_scenario_iae_ratio_vs_fixed': max_iae_ratio,
            'max_profile_scenario_fa_delta_vs_fixed': max_fa_delta,
            'any_divergence': divergence,
            'iae_le_1_5x_fixed': bool(max_iae_ratio <= 1.5),
            'fa_delta_le_0_01': bool(max_fa_delta <= 0.01),
            'combined_point_gate': bool(not divergence and max_iae_ratio <= 1.5
                                        and max_fa_delta <= 0.01),
            'reachable_final_multiplier_range': {
                metric: [
                    float(min(values)), float(max(values))
                ]
                for metric in ('final_m0_scale_mean', 'final_m1_scale_mean',
                               'final_mi_scale_mean')
                for values in [[
                    row['candidate'][metric]
                    for scenario_rows in report['scenarios'].values()
                    for row in scenario_rows.values()
                    if row['candidate'].get(metric) is not None
                ]]
                if values
            },
            'rho_is_diagnostic_only': True,
        }
        corner_summaries.append(report)
    baseline_result = {}
    for name, report in baseline_summary.items():
        baseline_result[name] = {
            scenario: {
                metric: (float(np.mean([values[metric] for values in profiles_data.values()
                                        if values.get(metric) is not None]))
                         if any(values.get(metric) is not None
                                for values in profiles_data.values()) else None)
                for metric in ('IAE', 'K_IAE_true', 'measured_K_IAE', 'FA', 'static', 'Ts', 'OS',
                               'diverged', 'max_u', 'max_du', 'raw_K_any_outside_band',
                               'final_m0_scale_mean', 'final_m1_scale_mean', 'final_mi_scale_mean')
            }
            for scenario, profiles_data in report['by_scenario'].items()
        }
    return baseline_result, corner_summaries


def _rho_corner_report(profiles, corners, target_by_profile, fixed):
    rows = []
    for profile in profiles:
        name, params = profile['name'], profile['P']
        matched = target_by_profile[name]
        x_star, states = O.nominal_program(params, T_TOTAL, states=True)
        bands = O.band(x_star)
        for tick in (40, 70, 85, 100):
            A, B, C = O.linearize(params, tick, states[0, tick], bands[0, tick])
            fixed_matrix = gain_scheduled_pid_matrix(
                A, B, C, fixed['kp'], fixed['ki'], fixed['kd'])
            matched_matrix = gain_scheduled_pid_matrix(
                A, B, C, matched['kp'], matched['ki'], matched['kd'])
            fixed_rho = _output_radius(fixed_matrix, C)[0]
            matched_rho = _output_radius(matched_matrix, C)[0]
            reference = max(fixed_rho, matched_rho)
            for corner in corners:
                kp = fixed['kp'] * corner['m0']
                ki = fixed['ki'] * corner['mi']
                matrix = gain_scheduled_pid_matrix(A, B, C, kp, ki, fixed['kd'])
                rho = _output_radius(matrix, C)[0]
                rows.append({'profile': name, 'tick': tick, 'corner': corner['name'],
                             'rho_fixed': float(fixed_rho), 'rho_matched': float(matched_rho),
                             'rho_reference_max': float(reference), 'rho_corner': float(rho),
                             'rho_delta_vs_reference': float(rho - reference),
                             'relative_rho_pass': bool(rho <= reference + 0.005),
                             'm1_has_no_zero_error_first_order_effect': True})
    return rows


def run_screen(target_path=TARGET_JSON, replicates=REPLICATES, profile_limit=None,
               corner_limit=None, scenarios=SCENARIOS):
    if int(replicates) < 1:
        raise ValueError('replicates must be positive')
    if any(scenario not in SCENARIOS for scenario in scenarios):
        raise ValueError(f'scenarios must be a subset of {SCENARIOS}')
    started = time.perf_counter()
    targets = _load_gain_data(target_path)
    profiles = sorted(stage4_profile_registry()['development'].values(), key=lambda item: item['name'])
    if profile_limit is not None:
        profiles = profiles[:int(profile_limit)]
    profile_rows = {row['name']: row for row in targets['profiles']}
    bounds = targets['proposed_per_channel_bounds']
    corners = _make_corner_grid(bounds)
    if corner_limit is not None:
        corners = corners[:int(corner_limit)]
    fixed, fixed_path = _load_base_pid()
    fixed = {key: np.asarray(value, dtype=float) for key, value in fixed.items()}
    matched_by_profile = {}
    for profile in profiles:
        row = profile_rows[profile['name']]
        matched_by_profile[profile['name']] = {
            'kp': fixed['kp'] * np.asarray(row['kp_ratio'], dtype=float),
            'ki': fixed['ki'] * np.asarray(row['ki_ratio'], dtype=float),
            'kd': np.asarray(row['retuned_kd'], dtype=float),
        }
    rls_reference = nominal_rls_reference(O.product_params(O.BASE_PRODUCT, 1))
    records, total_groups = [], len(profiles) * len(scenarios)
    for profile_index, profile in enumerate(profiles):
        name = profile['name']
        if profile.get('split') != 'development':
            raise ValueError('non-development profile encountered')
        for scenario_index, scenario in enumerate(scenarios):
            seeds = [SEED_BASE + profile_index * 10_000 + scenario_index * 100 + idx
                     for idx in range(int(replicates))]
            episode = _make_episode(profile, scenario, seeds, profile_index, SCENARIOS.index(scenario))
            delay = int(profile.get('actuator_delay_ticks', 0))
            lag = float(profile.get('actuator_lag_ticks', 0.0))
            response = episode['response']
            for controller_name, gains, controller in (
                    ('pid_shaft_fixed', fixed, R.PID(fixed['kp'], fixed['ki'], fixed['kd'])),
                    ('pid_profile_retuned', matched_by_profile[name],
                     R.PID(matched_by_profile[name]['kp'], matched_by_profile[name]['ki'],
                           matched_by_profile[name]['kd'])),
                    ('pid_shaft_rls_adaptive', fixed,
                     RLSAdaptivePID(R.PID(fixed['kp'], fixed['ki'], fixed['kd']), rls_reference,
                                    forgetting_factor=0.99, scale_bounds=(0.5, 2.0),
                                    adaptation_deadband=0.12, excitation_min=0.02,
                                    initial_covariance=100.0))):
                del gains
                wrapped = DelayedActuator(controller, delay, lag_ticks=lag)
                metrics, _ = _simulate(profile, episode, wrapped)
                _record_metrics(records, name, scenario, controller_name, None, seeds, metrics)

            corner_episode = _make_episode(profile, scenario, seeds * len(corners),
                                           profile_index, SCENARIOS.index(scenario))
            for start in range(0, len(corners), 8):
                chunk = corners[start:start + 8]
                m0 = np.repeat(np.stack([corner['m0'] for corner in chunk]), int(replicates), axis=0)
                m1 = np.repeat(np.stack([corner['m1'] for corner in chunk]), int(replicates), axis=0)
                mi = np.repeat(np.stack([corner['mi'] for corner in chunk]), int(replicates), axis=0)
                class BatchCornerPolicy:
                    need_pid = False

                    def reset(self, batch_count):
                        if batch_count != len(m0):
                            raise ValueError('corner batch mismatch')
                        self.target_log_m0 = np.log(m0)
                        self.target_log_m1 = np.log(m1)
                        self.target_log_mi = np.log(mi)
                        self.log_m0 = np.zeros_like(m0)
                        self.log_m1 = np.zeros_like(m1)
                        self.log_mi = np.zeros_like(mi)
                        self.pid = R.PID(np.broadcast_to(fixed['kp'], m0.shape).copy(),
                                         np.broadcast_to(fixed['ki'], mi.shape).copy(),
                                         np.broadcast_to(fixed['kd'], mi.shape).copy())
                        self.pid.reset(batch_count)

                    def act(self, observations, t=0):
                        from plant_batch import y_from_n
                        def update_log(current, target):
                            smoothed = current + GAIN_EMA_BETA * (target - current)
                            change = np.clip(smoothed - current, -MAX_LOG_GAIN_STEP, MAX_LOG_GAIN_STEP)
                            return current + change

                        self.log_m0 = update_log(self.log_m0, self.target_log_m0)
                        self.log_m1 = update_log(self.log_m1, self.target_log_m1)
                        self.log_mi = update_log(self.log_mi, self.target_log_mi)
                        current_m0, current_m1, current_mi = (
                            np.exp(self.log_m0), np.exp(self.log_m1), np.exp(self.log_mi))
                        error = y_from_n(observations)
                        z = np.clip((np.abs(error) - 0.12) / 0.13, 0.0, 1.0)
                        s = z * z * (3.0 - 2.0 * z)
                        self.pid.kp = fixed['kp'][None, :] * (current_m0 + (current_m1 - current_m0) * s)
                        self.pid.ki = fixed['ki'][None, :] * current_mi
                        return self.pid.act(observations, t)

                candidate = BatchCornerPolicy()
                candidate.batch_size = len(m0)
                wrapped = DelayedActuator(candidate, delay, lag_ticks=lag)
                chunk_episode = _make_episode(profile, scenario,
                                              corner_episode['seeds'][start * replicates:
                                                                      (start + len(chunk)) * replicates],
                                              profile_index, SCENARIOS.index(scenario))
                chunk_episode['P'] = _batch_params(profile['P'], len(m0))
                metrics, _ = _simulate(profile, chunk_episode, wrapped)
                metrics['final_m0_scale_mean'] = np.exp(candidate.log_m0).mean(axis=1)
                metrics['final_m1_scale_mean'] = np.exp(candidate.log_m1).mean(axis=1)
                metrics['final_mi_scale_mean'] = np.exp(candidate.log_mi).mean(axis=1)
                for chunk_index, corner in enumerate(chunk):
                    lo = chunk_index * int(replicates)
                    hi = lo + int(replicates)
                    sliced = {key: value[lo:hi] for key, value in metrics.items()}
                    _record_metrics(records, name, scenario, 'h3_gain_corner', corner['name'],
                                    seeds, sliced)
            print(f'profile={name}, scenario={scenario}: completed; '
                  f'{profile_index * len(scenarios) + scenario_index + 1}/{total_groups}', flush=True)
    baseline, corner_rows = _episode_summary(records, profiles, corners)
    rho_rows = _rho_corner_report(profiles, corners, matched_by_profile, fixed)
    return {
        'study': 'H3 development-only 50-point corner safety screen; no CNN training or holdouts',
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'training_started': False, 'cnn_weights_loaded': False,
        'control_final_opened': False, 'production_weights_modified': False,
        'source': {'development_gain_targets': os.path.relpath(target_path, ROOT),
                   'development_gain_targets_sha256': _sha256(target_path),
                   'fixed_pid_path': os.path.relpath(fixed_path, ROOT),
                   'fixed_pid_sha256': _sha256(fixed_path),
                   'git_commit_at_run': subprocess.check_output(
                       ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()},
        'design': {'split': 'development', 'profile_count': len(profiles),
                   'replicates_per_profile_scenario': int(replicates),
                   'scenarios': list(scenarios), 'corner_count': len(corners),
                   'corner_design': f'{len(corners)} points: all-low/all-high plus one-at-a-time low/high on m0, m1, mi per channel around per-channel log-midpoints; not full 2^24 Cartesian enumeration',
                   'gain_ramp_ticks': RAMP_TICKS,
                   'nonlinear_safety_gates': {'no_divergence': True,
                                              'iae_ratio_vs_fixed_max': 1.5,
                                              'fa_difference_vs_fixed_max': 0.01,
                                              'per_profile_and_scenario_point_gate': True},
                   'rho_rule': 'rho_corner <= max(rho_fixed, rho_matched_pid) + 0.005; diagnostic only, nonlinear gates are primary',
                   'official_thresholds_changed': False},
        'baseline_summary_by_scenario': baseline,
        'corner_results': corner_rows,
        'frozen_time_rho': {'row_count': len(rho_rows), 'relative_rho_pass_count': sum(
            row['relative_rho_pass'] for row in rho_rows), 'rows': rho_rows},
        'elapsed_seconds': time.perf_counter() - started,
        'limitations': ['Synthetic development profiles only; no physical calibration.',
                        'Axis/diagonal corner screen is not the complete 2^24 parameter cube.',
                        'Gain target uses exact development profile retunes; this is a feasibility/safety screen, not an online estimator or CNN evaluation.',
                        'Frozen-time rho does not certify nonlinear or switched-time stability.'],
    }


def render_markdown(report):
    lines = [
        '# H3 development nonlinear corner screen', '',
        f"Status: validation of a predeclared, limited corner grid; training `{report['training_started']}`, "
        f"control/final opened `{report['control_final_opened']}`.",
        f"Profiles `{report['design']['profile_count']}`, corners `{report['design']['corner_count']}`, "
        f"replicates/profile/scenario `{report['design']['replicates_per_profile_scenario']}`.",
        report['design']['corner_design'], '',
        '| Corner | Any divergence | Worst profile/scenario IAE/fixed | Worst ΔFA | IAE gate | FA gate | Combined |',
        '|---|:---:|---:|---:|:---:|:---:|:---:|',
    ]
    for corner in report['corner_results']:
        safe = corner['nonlinear_safety']
        lines.append(f"| `{corner['corner']}` | {safe['any_divergence']} | "
                     f"{safe['max_profile_scenario_iae_ratio_vs_fixed']:.4g} | "
                     f"{safe['max_profile_scenario_fa_delta_vs_fixed']:+.4g} | "
                     f"{safe['iae_le_1_5x_fixed']} | {safe['fa_delta_le_0_01']} | "
                     f"{safe['combined_point_gate']} |")
    lines += ['', '## Realized multipliers after EMA and log-slew limits', '',
              '| Corner | m0 range | m1 range | mi range |', '|---|---:|---:|---:|']
    for corner in report['corner_results']:
        ranges = corner['nonlinear_safety']['reachable_final_multiplier_range']
        lines.append(f"| `{corner['corner']}` | {ranges['final_m0_scale_mean'][0]:.4g}–"
                     f"{ranges['final_m0_scale_mean'][1]:.4g} | "
                     f"{ranges['final_m1_scale_mean'][0]:.4g}–{ranges['final_m1_scale_mean'][1]:.4g} | "
                     f"{ranges['final_mi_scale_mean'][0]:.4g}–{ranges['final_mi_scale_mean'][1]:.4g} |")
    lines += ['', '## Baseline reference', '',
              '| Controller | Scenario | IAE | true-K IAE | FA | divergent fraction |',
              '|---|---|---:|---:|---:|---:|']
    for controller, scenarios in report['baseline_summary_by_scenario'].items():
        for scenario, values in scenarios.items():
            if not any(value is not None for value in values.values()):
                continue
            lines.append(f"| `{controller}` | {scenario} | {_fmt(values['IAE'])} | "
                         f"{_fmt(values['K_IAE_true'])} | {_fmt(values['FA'])} | "
                         f"{_fmt(values['diverged'])} |")
    rho = report['frozen_time_rho']
    lines += ['', '## Relative frozen-time rho diagnostic', '',
              f"Relative rho points passing: `{rho['relative_rho_pass_count']}/{rho['row_count']}`. "
              'This remains diagnostic; the main proposed safety evidence is the nonlinear corner screen.', '',
              '## Limitations', '']
    lines.extend(f'- {item}' for item in report['limitations'])
    lines += ['', f"Source revision: `{report['source']['git_commit_at_run']}`; target artifact SHA-256: "
              f"`{report['source']['development_gain_targets_sha256']}`.", '']
    return '\n'.join(lines)


def _fmt(value):
    return '—' if value is None else f'{value:.4g}'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target-data', default=TARGET_JSON)
    parser.add_argument('--replicates', type=int, default=REPLICATES)
    parser.add_argument('--profile-limit', type=int)
    parser.add_argument('--corner-limit', type=int)
    parser.add_argument('--scenarios', default=','.join(SCENARIOS))
    parser.add_argument('--output', default=OUTPUT_JSON)
    parser.add_argument('--markdown', default=OUTPUT_MD)
    args = parser.parse_args(argv)
    result = run_screen(args.target_data, args.replicates, args.profile_limit,
                        args.corner_limit,
                        tuple(item.strip() for item in args.scenarios.split(',') if item.strip()))
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, 'w', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    with open(args.markdown, 'w', encoding='utf-8', newline='\n') as stream:
        stream.write(render_markdown(result))
    print(f"saved={os.path.relpath(args.output, ROOT)}; elapsed={result['elapsed_seconds']:.1f}s", flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())