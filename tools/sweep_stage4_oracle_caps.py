"""Train/validation-only sweep of bounded PID-difference oracle limits.

This is a counterfactual capacity diagnostic, not a learned-policy result or a
global impossibility proof. Control and final profiles are never selected.
"""
from __future__ import annotations

import argparse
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

import closed_loop as CL
from freq_analysis import classify_state_modes
import ode_scenarios as Sc
import plant_equations as O
from config import N_PARAMS, T_TOTAL
from hybrid_controller import PIDCNNResidual
from plant_batch import S_MIN
from tools.diagnose_stage4_h2 import (
    ACTIVE_SCENARIOS,
    ORACLE_REPLICATES,
    PIDDifferenceResidual,
    _allowed_profiles,
    _retuned_gains,
    _seed,
)
from tools.scalability_profiles import measurement_noise, sensor_arguments, stage4_profile_registry
from tools.screen_stage4_baselines import _batch_params, _load_base_pid, _metrics_batch, _pid, _response_mask
from tools.stage4_hybrid_benchmark import (
    DelayedActuator,
    RESIDUAL_ALPHA,
    RESIDUAL_AMPLITUDE_LIMIT,
    RESIDUAL_LOCAL_GAIN_LIMIT,
    profile_fingerprint,
)

CAP_MULTIPLIERS = (0.5, 1.0, 2.0, 4.0)
STABILITY_TICKS = (40, 70, 85, 100)
BOOTSTRAP_REPLICATES = 5000
BOOTSTRAP_SEED = 58_000_000
DEFAULT_REPORT = os.path.join(ROOT, 'diagnostics', 'stage4_oracle_cap_sweep.json')
DEFAULT_MARKDOWN = os.path.join(ROOT, 'docs', 'STAGE4_ORACLE_CAP_SWEEP.md')
DEFAULT_PID_SCREEN = os.path.join(ROOT, 'diagnostics', 'stage4_validation_pid_screen_v2.json')
Q_MIN = 0.30
RHO_ALLOWANCE = 0.005
SMALL_GAIN_LIMIT = 0.5


def _gain_vector(gains, name):
    value = np.asarray(gains[name], dtype=float).reshape(-1)
    if value.shape != (N_PARAMS,) or not np.isfinite(value).all():
        raise ValueError(f'{name} gains must be finite with {N_PARAMS} channels')
    return value


def _pid_closed_loop_matrix(A, B, C, gains):
    """Active, unsaturated discrete PID loop with integral and derivative memory."""
    A, B, C = (np.asarray(value, dtype=float) for value in (A, B, C))
    kp, ki, kd = (_gain_vector(gains, key) for key in ('kp', 'ki', 'kd'))
    n = A.shape[0]
    if A.shape != (n, n) or B.shape != (n, N_PARAMS) or C.shape != (N_PARAMS, n):
        raise ValueError('incompatible frozen plant matrices')
    integral = slice(n, n + N_PARAMS)
    previous_error = slice(n + N_PARAMS, n + 2 * N_PARAMS)
    matrix = np.zeros((n + 2 * N_PARAMS, n + 2 * N_PARAMS), dtype=float)
    matrix[:n, :n] = A + B @ np.diag(kp + kd) @ C
    matrix[:n, integral] = B
    matrix[:n, previous_error] = -B @ np.diag(kd)
    matrix[integral, :n] = np.diag(ki) @ C
    matrix[integral, integral] = np.eye(N_PARAMS)
    matrix[previous_error, :n] = C
    return matrix


def _effective_oracle_gains(fixed_gains, retuned_gains, local_gain_limit,
                            alpha=RESIDUAL_ALPHA):
    """Return locally blended PID gains and the projection factor.

    Near the origin the command-amplitude clip is inactive. The oracle's
    command difference is locally the difference of the two PID laws; the
    frozen local-gain cap scales that difference by one global factor.
    """
    if not np.isfinite(local_gain_limit) or local_gain_limit <= 0.0:
        raise ValueError('local gain limit must be finite and positive')
    fixed = {key: _gain_vector(fixed_gains, key) for key in ('kp', 'ki', 'kd')}
    retuned = {key: _gain_vector(retuned_gains, key) for key in ('kp', 'ki', 'kd')}
    command_slope_difference = ((retuned['kp'] + retuned['kd'])
                                - (fixed['kp'] + fixed['kd']))
    # PID.act consumes y_from_n(N); d y_from_n / dN at N=0.5 is 4*S_MIN.
    requested_local_gain = (4.0 * S_MIN / alpha) * float(np.linalg.norm(command_slope_difference))
    scale = min(1.0, float(local_gain_limit) / max(requested_local_gain, 1e-12))
    effective = {key: (1.0 - scale) * fixed[key] + scale * retuned[key]
                 for key in ('kp', 'ki', 'kd')}
    return effective, scale, requested_local_gain


def _radii(A, B, C, gains):
    matrix = _pid_closed_loop_matrix(A, B, C, gains)
    output = np.zeros((C.shape[0], matrix.shape[0]), dtype=float)
    output[:, :A.shape[0]] = C
    modes = classify_state_modes(matrix, output)
    return {'full': float(modes['full_radius']), 'output': float(modes['output_radius']),
            'internal': float(modes['internal_radius']),
            'output_status': modes['output_status'], 'internal_status': modes['internal_status']}


def _small_gain_product(A, B, C, fixed_gains, retuned_gains, projection_scale):
    """Frequency-grid small-gain diagnostic for the scaled PID-difference residual."""
    frequencies = np.geomspace(1e-4, np.pi - 1e-4, 256)
    z_values = np.exp(1j * frequencies)
    inverse_z = 1.0 / z_values
    eye = np.eye(A.shape[0])
    sensitivity_norm = 0.0
    residual_norm = 0.0
    fixed = {key: _gain_vector(fixed_gains, key) for key in ('kp', 'ki', 'kd')}
    retuned = {key: _gain_vector(retuned_gains, key) for key in ('kp', 'ki', 'kd')}
    for z, z_inverse in zip(z_values, inverse_z):
        plant = C @ np.linalg.solve(z * eye - A, B)
        controller = np.diag(
            fixed['kp'] + fixed['kd'] * (1.0 - z_inverse)
            + fixed['ki'] / (1.0 - z_inverse))
        delta_controller = np.diag(
            projection_scale * ((retuned['kp'] - fixed['kp'])
                                + (retuned['kd'] - fixed['kd']) * (1.0 - z_inverse)
                                + (retuned['ki'] - fixed['ki']) / (1.0 - z_inverse)))
        try:
            sensitivity = np.linalg.solve(np.eye(N_PARAMS) + plant @ controller, plant)
        except np.linalg.LinAlgError:
            return float('inf'), float('inf'), float('inf')
        sensitivity_norm = max(sensitivity_norm, float(np.linalg.svd(sensitivity, compute_uv=False)[0]))
        residual_norm = max(residual_norm, float(np.linalg.svd(delta_controller, compute_uv=False)[0]))
    return sensitivity_norm, residual_norm, sensitivity_norm * residual_norm


def _stability_sweep(profiles, fixed_gains, tuned_gains):
    rows = []
    for profile in profiles:
        if profile.get('actuator_delay_ticks', 0) or profile.get('actuator_lag_ticks', 0.0):
            raise ValueError('train/validation oracle stability linearization expects no actuator delay or lag')
        nominal, states = O.nominal_program(profile['P'], T_TOTAL, states=True)
        bands = O.band(nominal)
        for tick in STABILITY_TICKS:
            A, B, C = O.linearize(profile['P'], tick, states[0, tick], bands[0, tick])
            pid_radii = _radii(A, B, C, fixed_gains)
            for multiplier in CAP_MULTIPLIERS:
                local_limit = RESIDUAL_LOCAL_GAIN_LIMIT * multiplier
                effective, projection, requested_gain = _effective_oracle_gains(
                    fixed_gains, tuned_gains[profile['name']], local_limit)
                hybrid_radii = _radii(A, B, C, effective)
                sensitivity, residual_norm, small_gain_product = _small_gain_product(
                    A, B, C, fixed_gains, tuned_gains[profile['name']], projection)
                row = {
                    'split': profile['split'], 'profile': profile['name'],
                    'profile_sha256': profile_fingerprint(profile), 'tick': tick,
                    'cap_multiplier': multiplier,
                    'amplitude_limit': RESIDUAL_AMPLITUDE_LIMIT * multiplier,
                    'local_gain_limit': local_limit,
                    'requested_local_gain': requested_gain,
                    'local_gain_projection_scale': projection,
                    'rho_pid': pid_radii['output'], 'rho_hybrid': hybrid_radii['output'],
                    'rho_increase': hybrid_radii['output'] - pid_radii['output'],
                    'rho_pid_full': pid_radii['full'], 'rho_hybrid_full': hybrid_radii['full'],
                    'rho_pid_internal': pid_radii['internal'],
                    'rho_hybrid_internal': hybrid_radii['internal'],
                    'rho_pid_output_status': pid_radii['output_status'],
                    'rho_hybrid_output_status': hybrid_radii['output_status'],
                    'rho_pid_internal_status': pid_radii['internal_status'],
                    'rho_hybrid_internal_status': hybrid_radii['internal_status'],
                    'rho_allowance': RHO_ALLOWANCE,
                    'rho_pass': bool(hybrid_radii['output']
                                     <= pid_radii['output'] + RHO_ALLOWANCE
                                     and hybrid_radii['internal_status'] != 'unstable'),
                    'internal_modes_safe': hybrid_radii['internal_status'] != 'unstable',
                    'small_gain_base_sensitivity_norm': sensitivity,
                    'small_gain_residual_norm': residual_norm,
                    'small_gain_product': small_gain_product,
                    'small_gain_limit_reference': SMALL_GAIN_LIMIT,
                    'small_gain_reference_pass': bool(small_gain_product <= SMALL_GAIN_LIMIT),
                    'linearization': 'active, unsaturated local PID pair; actuator delay/lag absent in these splits',
                }
                rows.append(row)
    return rows


def _simulate(profile, scenario, seeds, controller):
    disturbance_one = Sc.scenario(scenario)
    disturbance = np.repeat(disturbance_one, len(seeds), axis=0)
    noise = measurement_noise(profile, seeds, T_TOTAL, N_PARAMS)
    response = _response_mask(profile, disturbance_one)
    env = CL.simulate_batch(
        O.BASE_PRODUCT, disturbance, noise, controller,
        P=_batch_params(profile['P'], len(seeds)), **sensor_arguments(profile))
    return _metrics_batch(profile, scenario, env, response)


def _profile_rows(profiles_by_split, fixed_gains, tuned_gains):
    rows = []
    residual_telemetry = {str(multiplier): [] for multiplier in CAP_MULTIPLIERS}
    for split, profiles in profiles_by_split.items():
        for profile_index, profile in enumerate(profiles):
            for scenario_index, scenario in enumerate(ACTIVE_SCENARIOS):
                seeds = [_seed(split, profile_index, scenario_index, replicate)
                         for replicate in range(ORACLE_REPLICATES)]
                fixed = _simulate(profile, scenario, seeds,
                                  DelayedActuator(_pid(fixed_gains)))
                retuned_controller = _pid(tuned_gains[profile['name']])
                retuned = _simulate(profile, scenario, seeds,
                                    DelayedActuator(retuned_controller))
                for multiplier in CAP_MULTIPLIERS:
                    base = _pid(fixed_gains)
                    residual = PIDDifferenceResidual(
                        _pid(tuned_gains[profile['name']]),
                        local_gain_limit=RESIDUAL_LOCAL_GAIN_LIMIT * multiplier,
                        amplitude_limit=RESIDUAL_AMPLITUDE_LIMIT * multiplier)
                    residual.base_pid = base
                    hybrid = PIDCNNResidual(base, residual)
                    oracle = _simulate(
                        profile, scenario, seeds,
                        DelayedActuator(hybrid, profile.get('actuator_delay_ticks', 0),
                                        lag_ticks=profile.get('actuator_lag_ticks', 0.0)))
                    telemetry = residual.telemetry
                    residual_telemetry[str(multiplier)].extend(telemetry)
                    for replicate, seed in enumerate(seeds):
                        rows.append({
                            'split': split, 'profile': profile['name'],
                            'profile_sha256': profile_fingerprint(profile),
                            'scenario': scenario, 'replicate': replicate, 'seed': seed,
                            'cap_multiplier': multiplier,
                            'fixed_iae': float(fixed['IAE'][replicate]),
                            'retuned_iae': float(retuned['IAE'][replicate]),
                            'oracle_iae': float(oracle['IAE'][replicate]),
                        })
    return rows, residual_telemetry


def _cluster_bootstrap(groups, seed, replicates=BOOTSTRAP_REPLICATES):
    """Paired two-level bootstrap: resample eligible profiles, then seeds within each."""
    eligible = []
    for profile, values in sorted(groups.items()):
        fixed, retuned, oracle = (np.asarray(values[key], dtype=float)
                                  for key in ('fixed', 'retuned', 'oracle'))
        if fixed.shape != retuned.shape or fixed.shape != oracle.shape or fixed.ndim != 1:
            raise ValueError('paired cluster metrics must be equal-length vectors')
        if fixed.size < 2 or not np.isfinite(np.concatenate((fixed, retuned, oracle))).all():
            raise ValueError('each profile cluster requires at least two finite paired seeds')
        if fixed.mean() > 0.0 and fixed.mean() - retuned.mean() >= 0.10 * fixed.mean():
            eligible.append((profile, fixed, retuned, oracle))
    if not eligible:
        return {'closure': None, 'ci95': [None, None], 'lower_one_sided_95': None,
                'eligible_profile_count': 0, 'total_profile_count': len(groups),
                'valid_bootstrap_fraction': 0.0,
                '_bootstrap_samples': np.full(int(replicates), np.nan)}

    fixed_all = np.concatenate([item[1] for item in eligible])
    retuned_all = np.concatenate([item[2] for item in eligible])
    oracle_all = np.concatenate([item[3] for item in eligible])
    reference_gap = float(fixed_all.mean() - retuned_all.mean())
    point = float((fixed_all.mean() - oracle_all.mean()) / reference_gap) if reference_gap > 0.0 else None
    rng = np.random.default_rng(seed)
    samples = np.full(int(replicates), np.nan, dtype=float)
    cluster_count = len(eligible)
    seed_count = len(eligible[0][1])
    for index in range(int(replicates)):
        selected = rng.integers(0, cluster_count, size=cluster_count)
        fixed_parts, retuned_parts, oracle_parts = [], [], []
        for cluster_index in selected:
            _, fixed, retuned, oracle = eligible[int(cluster_index)]
            seed_indices = rng.integers(0, seed_count, size=seed_count)
            fixed_parts.append(fixed[seed_indices])
            retuned_parts.append(retuned[seed_indices])
            oracle_parts.append(oracle[seed_indices])
        fixed_mean = float(np.concatenate(fixed_parts).mean())
        retuned_mean = float(np.concatenate(retuned_parts).mean())
        oracle_mean = float(np.concatenate(oracle_parts).mean())
        gap = fixed_mean - retuned_mean
        if gap > 0.0:
            samples[index] = (fixed_mean - oracle_mean) / gap
    finite = samples[np.isfinite(samples)]
    if finite.size == 0:
        bounds, lower = [None, None], None
    else:
        bounds = [float(value) for value in np.quantile(finite, (0.025, 0.975))]
        lower = float(np.quantile(finite, 0.05))
    return {
        'closure': point, 'ci95': bounds, 'lower_one_sided_95': lower,
        'reference_gap': reference_gap,
        'eligible_profile_count': cluster_count, 'total_profile_count': len(groups),
        'replicates_per_profile': seed_count,
        'valid_bootstrap_fraction': float(finite.size / len(samples)),
        '_bootstrap_samples': samples,
    }


def _summarize(rows, bootstrap_replicates=BOOTSTRAP_REPLICATES):
    summary = {}
    for split in ('train', 'validation'):
        summary[split] = {}
        for multiplier in CAP_MULTIPLIERS:
            scenario_results = {}
            bootstrap_by_scenario = []
            for scenario_index, scenario in enumerate(ACTIVE_SCENARIOS):
                grouped = {}
                for row in rows:
                    if (row['split'] == split and row['cap_multiplier'] == multiplier
                            and row['scenario'] == scenario):
                        group = grouped.setdefault(row['profile'], {'fixed': [], 'retuned': [], 'oracle': []})
                        group['fixed'].append(row['fixed_iae'])
                        group['retuned'].append(row['retuned_iae'])
                        group['oracle'].append(row['oracle_iae'])
                result = _cluster_bootstrap(
                    grouped,
                    BOOTSTRAP_SEED + (0 if split == 'train' else 1_000_000)
                    + int(multiplier * 100) * 10_000 + scenario_index,
                    replicates=bootstrap_replicates)
                bootstrap_by_scenario.append(result.pop('_bootstrap_samples'))
                scenario_results[scenario] = result
            closures = [scenario_results[scenario]['closure'] for scenario in ACTIVE_SCENARIOS]
            median_point = (float(np.median(closures))
                            if all(value is not None for value in closures) else None)
            lower_bounds = [scenario_results[scenario]['lower_one_sided_95']
                            for scenario in ACTIVE_SCENARIOS]
            family_samples = np.stack(bootstrap_by_scenario)
            valid_columns = np.all(np.isfinite(family_samples), axis=0)
            valid_family_bootstrap = (np.median(family_samples[:, valid_columns], axis=0)
                                      if valid_columns.any() else np.empty(0, dtype=float))
            median_ci = ([float(value) for value in np.quantile(valid_family_bootstrap, (0.025, 0.975))]
                         if valid_family_bootstrap.size else [None, None])
            summary[split][str(multiplier)] = {
                'cap_multiplier': multiplier,
                'amplitude_limit': RESIDUAL_AMPLITUDE_LIMIT * multiplier,
                'local_gain_limit': RESIDUAL_LOCAL_GAIN_LIMIT * multiplier,
                'by_scenario': scenario_results,
                'median_gap_closure_S1_S3': median_point,
                'median_ci95_family_stratified': median_ci,
                'median_bootstrap_valid_fraction': float(
                    valid_family_bootstrap.size / bootstrap_replicates),
                'all_family_lower_95_above_zero': bool(
                    all(value is not None and value > 0.0 for value in lower_bounds)),
                'eligible_profile_counts': {
                    scenario: scenario_results[scenario]['eligible_profile_count']
                    for scenario in ACTIVE_SCENARIOS},
            }
    return summary


def _select_limit(stability_rows):
    result = []
    for multiplier in CAP_MULTIPLIERS:
        cases = [row for row in stability_rows if row['cap_multiplier'] == multiplier]
        rho_pass = bool(cases) and all(row['rho_pass'] for row in cases)
        small_gain_reference_pass = bool(cases) and all(
            row['small_gain_reference_pass'] for row in cases)
        result.append({'cap_multiplier': multiplier, 'case_count': len(cases),
                       'rho_margin_pass': rho_pass,
                       'small_gain_reference_pass': small_gain_reference_pass,
                       'rho_selection_pass': rho_pass,
                       'max_rho_increase': max((row['rho_increase'] for row in cases), default=None),
                       'max_small_gain_product': max(
                           (row['small_gain_product'] for row in cases), default=None),
                       'worst_case': max(cases, key=lambda row: row['rho_increase']) if cases else None})
    allowed = [row['cap_multiplier'] for row in result if row['rho_selection_pass']]
    return result, max(allowed) if allowed else None


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run_sweep(output_json=DEFAULT_REPORT, output_md=DEFAULT_MARKDOWN,
              bootstrap_replicates=BOOTSTRAP_REPLICATES, overwrite=False):
    if not overwrite and (os.path.exists(output_json) or os.path.exists(output_md)):
        raise FileExistsError('refusing to overwrite an existing oracle-cap report; choose new output paths')
    registry = stage4_profile_registry()
    train_profiles, validation_profiles = _allowed_profiles(registry)
    profiles_by_split = {'train': train_profiles, 'validation': validation_profiles}
    profiles = train_profiles + validation_profiles
    with open(DEFAULT_PID_SCREEN, encoding='utf-8') as stream:
        pid_screen = json.load(stream)
    tuned_gains = _retuned_gains(profiles, pid_screen)
    fixed_gains, _ = _load_base_pid()

    stability_rows = _stability_sweep(profiles, fixed_gains, tuned_gains)
    curve, selected = _select_limit(stability_rows)
    oracle_rows, telemetry = _profile_rows(profiles_by_split, fixed_gains, tuned_gains)
    summary = _summarize(oracle_rows, int(bootstrap_replicates))

    validation_ceiling = (summary['validation'][str(selected)]['median_gap_closure_S1_S3']
                          if selected is not None else None)
    report = {
        'study': 'bounded PID-difference oracle cap sweep; train/validation only',
        'created_local_date': date.today().isoformat(), 'git_commit': _git_commit(),
        'preregistration_status': 'author-authored; supervisor confirmation pending',
        'control_profiles_evaluated': False, 'final_profiles_evaluated': False,
        'new_training_started': False, 'production_checkpoint_changed': False,
        'oracle_is_global_upper_bound': False,
        'oracle_interpretation': 'bounded command-matching counterfactual, not an optimal-policy proof',
        'cap_multipliers': list(CAP_MULTIPLIERS), 'residual_alpha': RESIDUAL_ALPHA,
        'base_amplitude_limit': RESIDUAL_AMPLITUDE_LIMIT,
        'base_local_gain_limit': RESIDUAL_LOCAL_GAIN_LIMIT,
        'rho_allowance': RHO_ALLOWANCE, 'q_min': Q_MIN,
        'small_gain_limit': SMALL_GAIN_LIMIT,
        'stability_ticks': list(STABILITY_TICKS),
        'stability_model': (
            'active unsaturated frozen-time linearization of fixed PID plus the locally projected '
            'PID-difference command; amplitude saturation is inactive at zero error, so amplitude limits '
            'affect nonlinear oracle rollouts but not this infinitesimal rho. Rho selection uses the '
            'output-visible radius relative to fixed PID, as preregistered.'),
        'small_gain_note': (
            'Reported as a diagnostic only: the command-matching oracle is a difference of two stateful PID '
            'controllers, not the CNN finite-memory residual transfer. The preregistered CNN small-gain '
            'certificate must be evaluated on any actual A2 CNN candidate and is not inferred from this oracle.'),
        'stability_selection': curve,
        'selected_largest_rho_qualified_multiplier': selected,
        'validation_median_gap_at_selected_limit': validation_ceiling,
        'q_min_reached_by_bounded_oracle_at_selected_limit': bool(
            validation_ceiling is not None and validation_ceiling >= Q_MIN),
        'a2_capacity_decision': (
            'eligible_for_pre-registered A2 amendment; no training authorization implied'
            if validation_ceiling is not None and validation_ceiling >= Q_MIN
            else 'do_not_run A2 under the current cap rule; record H2 negative for this bounded oracle'),
        'bootstrap': {'method': 'paired two-level cluster bootstrap: profiles, then seeds within profile',
                      'replicates': int(bootstrap_replicates), 'confidence_interval': 'two-sided 95%',
                      'one_sided_lower_quantile': 0.05},
        'train_profiles': [{'name': p['name'], 'sha256': profile_fingerprint(p)} for p in train_profiles],
        'validation_extrapolation_profiles': [
            {'name': p['name'], 'sha256': profile_fingerprint(p)} for p in validation_profiles],
        'profile_counts': {'train': len(train_profiles), 'validation': len(validation_profiles)},
        'replicates_per_profile_scenario': ORACLE_REPLICATES,
        'oracle_summary': summary,
        'stability_rows': stability_rows,
        'oracle_rows': oracle_rows,
        'residual_cap_utilization': {
            key: _telemetry_summary(values, float(key)) for key, values in telemetry.items()},
        'source_sha256': {
            path: _sha256(os.path.join(ROOT, path)) for path in (
                'tools/sweep_stage4_oracle_caps.py', 'tools/diagnose_stage4_h2.py',
                'tools/stage4_hybrid_benchmark.py', 'plant_equations.py',
                'plant_batch.py', 'ode_regulators.py', 'tools/scalability_profiles.py',
                'tools/screen_stage4_baselines.py')},
        'pid_screen_sha256': _sha256(DEFAULT_PID_SCREEN),
    }
    os.makedirs(os.path.dirname(os.path.abspath(output_json)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(output_md)), exist_ok=True)
    with open(output_json, 'w', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    _write_markdown(report, output_md)
    return report


def _telemetry_summary(samples, amplitude_limit):
    if not samples:
        return {'sample_count': 0}
    requested = np.concatenate([row['requested'].reshape(-1) for row in samples])
    after_gain = np.concatenate([row['after_local_gain'].reshape(-1) for row in samples])
    applied = np.concatenate([row['applied'].reshape(-1) for row in samples])
    scales = np.concatenate([row['gain_scale'].reshape(-1) for row in samples])
    return {
        'sample_count': int(applied.size),
        'requested_abs_p95': float(np.quantile(np.abs(requested), 0.95)),
        'applied_abs_p95': float(np.quantile(np.abs(applied), 0.95)),
        'applied_abs_max': float(np.max(np.abs(applied))),
        'amplitude_saturation_fraction': float(np.mean(np.abs(after_gain) > amplitude_limit + 1e-12)),
        'local_gain_attenuation_fraction': float(np.mean(scales < 1.0 - 1e-9)),
    }


def _write_markdown(report, path):
    def fmt(value):
        return 'n/a' if value is None else f'{value:.4f}'
    lines = [
        '# Stage 4: sweep пределов bounded PID-difference oracle', '',
        f"Дата: {report['created_local_date']}; commit `{report.get('git_commit') or 'unknown'}`.",
        'Только train и validation-extrapolation; control/final не открывались. Обучение не запускалось.',
        'Результат — потолок конкретного command-matching oracle, не глобальная верхняя граница для всех residual-политик.', '',
        f"Базовые caps: amplitude `{report['base_amplitude_limit']}`, local gain `{report['base_local_gain_limit']}`, "
        f"alpha `{report['residual_alpha']}`; масштабы `{', '.join(map(str, report['cap_multipliers']))}`.",
        'Stability — active unsaturated frozen-time локальная модель PID-пары; amplitude cap не меняет её infinitesimal rho, '
        'но влияет на нелинейные rollout-команды. Rho рассчитана по output-visible модам; full/internal радиусы сохранены в JSON. '
        'Oracle small-gain ниже — диагностическая величина, не CNN-сертификат.', '',
        '| Cap × | Амплитуда | Local gain | Max output Δrho | Max oracle small-gain* | Rho selection | Train median closure (95% CI) | Validation median closure (95% CI) |',
        '|---:|---:|---:|---:|---:|:---:|---:|---:|',
    ]
    for item in report['stability_selection']:
        multiplier = item['cap_multiplier']
        train = report['oracle_summary']['train'][str(multiplier)]['median_gap_closure_S1_S3']
        validation = report['oracle_summary']['validation'][str(multiplier)]['median_gap_closure_S1_S3']
        train_ci = report['oracle_summary']['train'][str(multiplier)]['median_ci95_family_stratified']
        validation_ci = report['oracle_summary']['validation'][str(multiplier)]['median_ci95_family_stratified']
        lines.append(
            f"| {multiplier:g} | {RESIDUAL_AMPLITUDE_LIMIT * multiplier:.3f} | "
            f"{RESIDUAL_LOCAL_GAIN_LIMIT * multiplier:.3f} | {fmt(item['max_rho_increase'])} | "
            f"{fmt(item['max_small_gain_product'])} | "
            f"{'PASS' if item['rho_selection_pass'] else 'FAIL'} | "
            f"{fmt(train)} ({fmt(train_ci[0])}, {fmt(train_ci[1])}) | "
            f"{fmt(validation)} ({fmt(validation_ci[0])}, {fmt(validation_ci[1])}) |")
    lines.extend(['', '## Семейные оценки', '',
                  '| Split | Cap × | S1 closure (95% CI; lower one-sided 95%) | S2 | S3 |',
                  '|---|---:|---:|---:|---:|'])
    for split in ('train', 'validation'):
        for multiplier in CAP_MULTIPLIERS:
            family = report['oracle_summary'][split][str(multiplier)]['by_scenario']
            cells = []
            for scenario in ACTIVE_SCENARIOS:
                item = family[scenario]
                cells.append(f"{fmt(item['closure'])} ({fmt(item['ci95'][0])}, {fmt(item['ci95'][1])}; "
                             f"L95={fmt(item['lower_one_sided_95'])}; n={item['eligible_profile_count']})")
            lines.append(f"| {split} | {multiplier:g} | " + ' | '.join(cells) + ' |')
    lines.extend(['', '## Решение по текущему правилу', '',
                  f"Наибольший rho-допустимый cap multiplier: `{report['selected_largest_rho_qualified_multiplier']}`.",
                  f"Validation median closure при этом пределе: `{fmt(report['validation_median_gap_at_selected_limit'])}`; "
                  f"`q_min={report['q_min']}` reached: `{report['q_min_reached_by_bounded_oracle_at_selected_limit']}`.",
                  f"Вывод: {report['a2_capacity_decision']}.",
                  '* Diagnostic only; it is not the preregistered CNN small-gain result because the oracle is a stateful PID-difference controller.',
                  'A2 требуется отдельная поправка протокола с датой/hash; любой обученный CNN-кандидат обязан пройти собственный frozen-time small-gain gate.',
                  '', 'Control/final outcomes отсутствуют; production checkpoint не менялся.', ''])
    with open(path, 'w', encoding='utf-8', newline='\n') as stream:
        stream.write('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description='Sweep bounded PID-difference oracle caps on train/validation only')
    parser.add_argument('--output-json', default=DEFAULT_REPORT)
    parser.add_argument('--output-md', default=DEFAULT_MARKDOWN)
    parser.add_argument('--bootstrap-replicates', type=int, default=BOOTSTRAP_REPLICATES)
    parser.add_argument('--overwrite-generated-report', action='store_true',
                        help='replace only the explicitly selected report paths')
    args = parser.parse_args()
    if args.bootstrap_replicates < 100:
        parser.error('--bootstrap-replicates must be at least 100')
    report = run_sweep(args.output_json, args.output_md, args.bootstrap_replicates,
                       args.overwrite_generated_report)
    print(f"selected_multiplier={report['selected_largest_rho_qualified_multiplier']}; "
          f"validation_median_closure={report['validation_median_gap_at_selected_limit']}; "
          f"q_min_reached={report['q_min_reached_by_bounded_oracle_at_selected_limit']}; "
          'training=False; control/final=False')
    print(f"saved: {args.output_json}; {args.output_md}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())