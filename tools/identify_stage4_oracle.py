"""Held-out identifiability diagnostic for the A3 PID-difference oracle."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import sys
import subprocess
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import torch

from config import N_PARAMS, T_TOTAL, WINDOW
from tools import audit_stage4_a3 as a3
from tools import train_stage4_residual_a2 as a2
from tools.screen_stage4_baselines import _load_base_pid, _pid
from tools.stage4_hybrid_benchmark import profile_fingerprint

OUTPUT_JSON = os.path.join(ROOT, 'diagnostics', 'stage4_a4_oracle_identifiability.json')
OUTPUT_MD = os.path.join(ROOT, 'docs', 'STAGE4_A4_ORACLE_IDENTIFIABILITY.md')
CODE_FILES = ('tools/identify_stage4_oracle.py', 'tools/audit_stage4_a3.py',
              'tools/train_stage4_residual_a2.py', 'tools/scalability_profiles.py',
              'tools/stage4_hybrid_benchmark.py', 'tools/screen_stage4_baselines.py')
SAMPLE_TICKS = tuple(range(WINDOW - 1, T_TOTAL, 4))
RIDGE_ALPHA = 1.0
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 9_400_001


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def pid_state_history(observations, gains):
    """Return each PID's pre-action I, previous error and previous command."""
    observations = np.asarray(observations, dtype=float)
    if observations.ndim != 3 or observations.shape[2] != N_PARAMS:
        raise ValueError(f'observations must have shape (batch, time, {N_PARAMS})')
    if not np.isfinite(observations).all():
        raise ValueError('observations must be finite')
    pid = _pid(gains)
    pid.reset(len(observations))
    states = np.zeros((len(observations), observations.shape[1], 3 * N_PARAMS), dtype=np.float32)
    commands = np.zeros((len(observations), observations.shape[1], N_PARAMS), dtype=np.float32)
    for tick in range(observations.shape[1]):
        states[:, tick] = np.concatenate((pid.I, pid.e_prev, pid.u), axis=1)
        commands[:, tick] = pid.act(observations[:, tick], tick)
    if not np.isfinite(states).all() or not np.isfinite(commands).all():
        raise FloatingPointError('PID replay produced non-finite states or commands')
    return states, commands


def feature_rows(measurements, commands, fixed_state, retuned_state, target,
                 sample_ticks=SAMPLE_TICKS):
    """Build causal `(N,u)` windows and optional pre-action PID states."""
    measurements = np.asarray(measurements, dtype=float)
    commands = np.asarray(commands, dtype=float)
    fixed_state = np.asarray(fixed_state, dtype=float)
    retuned_state = np.asarray(retuned_state, dtype=float)
    target = np.asarray(target, dtype=float)
    if (measurements.ndim != 3 or measurements.shape[2] != N_PARAMS
            or commands.shape != measurements.shape or target.shape != measurements.shape
            or fixed_state.shape != (*measurements.shape[:2], 3 * N_PARAMS)
            or retuned_state.shape != fixed_state.shape):
        raise ValueError('incompatible trajectory or PID-state shapes')
    if not all(np.isfinite(value).all() for value in
               (measurements, commands, fixed_state, retuned_state, target)):
        raise ValueError('feature inputs and target must be finite')
    ticks = tuple(int(tick) for tick in sample_ticks)
    if not ticks or any(tick < 0 or tick >= measurements.shape[1] for tick in ticks):
        raise ValueError('sample ticks must be a non-empty in-range sequence')
    batch = len(measurements)
    base_rows, fixed_rows, both_rows, target_rows = [], [], [], []
    for tick in ticks:
        n_window = np.zeros((batch, N_PARAMS, WINDOW), dtype=np.float32)
        u_window = np.zeros_like(n_window)
        n_start = max(0, tick - WINDOW + 1)
        observed = measurements[:, n_start:tick + 1].transpose(0, 2, 1)
        n_window[:, :, -observed.shape[2]:] = (observed - 0.5) * 2.0
        u_start = max(0, tick - WINDOW)
        previous = commands[:, u_start:tick].transpose(0, 2, 1)
        if previous.shape[2]:
            u_window[:, :, -previous.shape[2]:] = previous
        base_rows.append(np.concatenate((n_window.reshape(batch, -1),
                                         u_window.reshape(batch, -1)), axis=1))
        fixed_rows.append(fixed_state[:, tick].astype(np.float32, copy=False))
        both_rows.append(np.concatenate((fixed_state[:, tick], retuned_state[:, tick]), axis=1)
                         .astype(np.float32, copy=False))
        target_rows.append(target[:, tick].astype(np.float32, copy=False))
    return {
        'window_n_u': np.concatenate(base_rows),
        'window_n_u_fixed_pid_state': np.concatenate(
            (np.concatenate(base_rows), np.concatenate(fixed_rows)), axis=1),
        'window_n_u_both_pid_states': np.concatenate(
            (np.concatenate(base_rows), np.concatenate(both_rows)), axis=1),
        'target': np.concatenate(target_rows),
    }


def _pilot_trajectory(episode, start, stop, fixed_gains, retuned_gains):
    part = a3._slice_episode(episode, int(start), int(stop))
    run = a3._run_hybrid(part, a3.ZeroResidualPolicy(), torch.device('cpu'),
                         base_gains=fixed_gains)
    measurements, commands = run['N'], run['U']
    fixed_state, replayed_fixed = pid_state_history(measurements, fixed_gains)
    retuned_state, _ = pid_state_history(measurements, retuned_gains)
    requested = np.clip(replayed_fixed, -1.0, 1.0)
    replayed_applied = np.zeros_like(requested)
    previous = np.zeros((len(requested), N_PARAMS), dtype=float)
    slew_limit = float(a2.RL['HYBRID']['ACTUATOR_DU_MAX'])
    for tick in range(requested.shape[1]):
        previous = np.clip(previous + np.clip(requested[:, tick] - previous,
                                              -slew_limit, slew_limit), -1.0, 1.0)
        replayed_applied[:, tick] = previous
    parity = float(np.max(np.abs(replayed_applied - commands)))
    if parity > 1e-6:
        raise RuntimeError(f'fixed PID state replay differs from A3 baseline by {parity:.6g}')
    target = a3._oracle_labels(measurements, fixed_gains, retuned_gains,
                               torch.device('cpu')).reshape(*measurements.shape)
    rows = feature_rows(measurements, commands, fixed_state, retuned_state, target)
    return rows, parity


def _collect_split(split, screen=None):
    a2._configure_a2()
    fixed_gains, _ = _load_base_pid()
    if split == 'train':
        profiles = list(a2.stage4_profile_registry()['train'].values())
        if len(profiles) != 8 or any(profile['split'] != 'train' for profile in profiles):
            raise ValueError('A3 training source must contain exactly eight train profiles')
        episode, groups, retuned_by_profile, fixed_gains = a3._train_suite(profiles)
        retuned_by_profile = {
            name: {key: np.asarray(value, dtype=float) for key, value in gains.items()}
            for name, gains in retuned_by_profile.items()
        }
    elif split == 'validation':
        if not isinstance(screen, dict):
            raise ValueError('validation collection requires the frozen PID-only screen')
        if (screen.get('cnn_weights_loaded') is not False
                or screen.get('cnn_outcomes_evaluated') is not False
                or screen.get('splits') != ['validation']):
            raise ValueError('validation source must be PID-only and validation-only')
        episode, groups, _, profiles, _ = a2._frozen_validation_groups(screen)
        if len(profiles) != 16 or len(groups) != 64:
            raise ValueError('frozen validation must contain 16 profiles and 64 profile/scenario groups')
        retuned_by_profile = {
            row['profile']: {key: np.asarray(value, dtype=float)
                             for key, value in row['retuned_pid_gains'].items()}
            for row in screen['profiles']
        }
    else:
        raise ValueError(f'unsupported split: {split}')

    profile_rows = {}
    max_parity = 0.0
    for index, group in enumerate(groups, start=1):
        profile_name = group['profile']['name']
        rows, parity = _pilot_trajectory(
            episode, group['start'], group['stop'], fixed_gains,
            retuned_by_profile[profile_name])
        max_parity = max(max_parity, parity)
        if profile_name not in profile_rows:
            profile_rows[profile_name] = {key: [] for key in rows}
        for key, value in rows.items():
            profile_rows[profile_name][key].append(value)
        if index % 8 == 0:
            print(f'{split} baseline groups: {index}/{len(groups)}', flush=True)

    profiles_out = {}
    for profile_name, grouped in profile_rows.items():
        profiles_out[profile_name] = {
            key: np.concatenate(parts, axis=0) for key, parts in grouped.items()
        }
    return profiles_out, fixed_gains, max_parity


def _assemble(profiles, feature_set):
    x_rows, y_rows, ranges = [], [], []
    offset = 0
    for name in sorted(profiles):
        item = profiles[name]
        x = item[feature_set]
        y = item['target']
        if len(x) != len(y):
            raise ValueError(f'feature/target length mismatch for profile {name}')
        x_rows.append(x)
        y_rows.append(y)
        ranges.append({'profile': name, 'start': offset, 'stop': offset + len(x)})
        offset += len(x)
    if not x_rows:
        raise ValueError('no profile data supplied')
    return np.concatenate(x_rows).astype(np.float64), np.concatenate(y_rows).astype(np.float64), ranges


def _ridge_fit_predict(train_x, train_y, eval_x, alpha=RIDGE_ALPHA):
    if not np.isfinite(alpha) or alpha <= 0.0:
        raise ValueError('ridge alpha must be finite and positive')
    mean_x = train_x.mean(axis=0)
    scale_x = train_x.std(axis=0)
    scale_x[scale_x < 1e-8] = 1.0
    mean_y = train_y.mean(axis=0)
    normalized_x = (train_x - mean_x) / scale_x
    normalized_eval = (eval_x - mean_x) / scale_x
    gram = normalized_x.T @ normalized_x
    gram.flat[::gram.shape[0] + 1] += alpha
    rhs = normalized_x.T @ (train_y - mean_y)
    coefficients = np.linalg.solve(gram, rhs)
    train_prediction = normalized_x @ coefficients + mean_y
    eval_prediction = normalized_eval @ coefficients + mean_y
    return train_prediction, eval_prediction


def _metric_sufficient(target, prediction, slices):
    summaries = []
    for item in slices:
        y, p = target[item['start']:item['stop']], prediction[item['start']:item['stop']]
        summaries.append({
            'count': len(y),
            'sum_y': y.sum(axis=0),
            'sum_y2': np.square(y).sum(axis=0),
            'sse': np.square(y - p).sum(),
            'sae': np.abs(y - p).sum(),
        })
    return summaries


def _metrics_from_clusters(clusters, indices):
    chosen = [clusters[int(index)] for index in indices]
    count = sum(item['count'] for item in chosen)
    sum_y = sum((item['sum_y'] for item in chosen), np.zeros(N_PARAMS))
    sum_y2 = sum((item['sum_y2'] for item in chosen), np.zeros(N_PARAMS))
    sse = float(sum(item['sse'] for item in chosen))
    sae = float(sum(item['sae'] for item in chosen))
    mean_y = sum_y / count
    sst = float(np.maximum(sum_y2 - 2.0 * mean_y * sum_y + count * mean_y ** 2, 0.0).sum())
    return {'pooled_r2': 1.0 - sse / sst if sst > 1e-15 else None,
            'rmse': float(np.sqrt(sse / (count * N_PARAMS))),
            'mae': float(sae / (count * N_PARAMS))}


def bootstrap_validation(target, predictions, profile_slices,
                         replicates=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED):
    if not predictions or replicates < 100:
        raise ValueError('at least one prediction and 100 bootstrap replicates are required')
    clusters = {name: _metric_sufficient(target, predictions[name], profile_slices)
                for name in predictions}
    cluster_count = len(profile_slices)
    if cluster_count < 2:
        raise ValueError('cluster bootstrap requires at least two validation profiles')
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, cluster_count, size=(replicates, cluster_count))
    metrics = {}
    samples = {}
    for name, profile_stats in clusters.items():
        point = _metrics_from_clusters(profile_stats, np.arange(cluster_count))
        rows = [_metrics_from_clusters(profile_stats, draw) for draw in draws]
        metric_samples = {metric: np.asarray([row[metric] for row in rows], dtype=float)
                          for metric in point}
        metrics[name] = {
            key: {'estimate': value,
                  'cluster_bootstrap_ci95': np.quantile(metric_samples[key], [0.025, 0.975]).tolist()}
            for key, value in point.items()
        }
        samples[name] = metric_samples
    differences = {}
    reference = 'window_n_u'
    for name in predictions:
        if name == reference:
            continue
        delta = samples[name]['pooled_r2'] - samples[reference]['pooled_r2']
        differences[f'{name}_minus_window_n_u_r2'] = {
            'estimate': metrics[name]['pooled_r2']['estimate'] -
                        metrics[reference]['pooled_r2']['estimate'],
            'cluster_bootstrap_ci95': np.quantile(delta, [0.025, 0.975]).tolist(),
        }
    return metrics, differences


def _fit_metrics(feature_sets):
    all_predictions = {}
    train_results = {}
    validation_results = {}
    for name in ('window_n_u', 'window_n_u_fixed_pid_state', 'window_n_u_both_pid_states'):
        x_train, target_train, _ = _assemble(feature_sets['train'], name)
        x_validation, target_validation, slices = _assemble(feature_sets['validation'], name)
        train_prediction, validation_prediction = _ridge_fit_predict(
            x_train, target_train, x_validation, RIDGE_ALPHA)
        all_predictions[name] = validation_prediction
        train_results[name] = a3.regression_summary(
            train_prediction.astype(np.float32), target_train.astype(np.float32))
        validation_results[name] = a3.regression_summary(
            validation_prediction.astype(np.float32), target_validation.astype(np.float32))
        print(f'{name}: train R2={train_results[name]["pooled_r2"]:.4f}, '
              f'validation R2={validation_results[name]["pooled_r2"]:.4f}', flush=True)
        del x_train, x_validation, target_train, target_validation, train_prediction
    _, target_validation, slices = _assemble(feature_sets['validation'], 'window_n_u')
    bootstrap, paired_differences = bootstrap_validation(
        target_validation, all_predictions, slices)
    return train_results, validation_results, bootstrap, paired_differences


def run_diagnostic(screen_path=a2.A2_VALIDATION_SCREEN):
    if os.path.exists(a2.A2_HOLDOUT_REPORT) or os.path.exists(a3.A3_HOLDOUT_MARKER):
        raise RuntimeError('holdout marker/report exists; refusing this development-only diagnostic')
    started = time.perf_counter()
    with open(screen_path, encoding='utf-8') as stream:
        screen = json.load(stream)
    if (screen.get('cnn_weights_loaded') is not False
            or screen.get('cnn_outcomes_evaluated') is not False
            or screen.get('splits') != ['validation']):
        raise ValueError('only the frozen PID-only validation screen is allowed')
    validation_profiles, _, validation_parity = _collect_split('validation', screen)
    train_profiles, fixed_gains, train_parity = _collect_split('train')
    train_hashes = {name: profile_fingerprint(item)
                    for name, item in a2.stage4_profile_registry()['train'].items()}
    validation_registry = {item['name']: item
                          for item in a2.stage4_a2_validation_profiles()}
    validation_hashes = {name: profile_fingerprint(validation_registry[name])
                         for name in validation_profiles}
    if set(train_hashes).intersection(validation_hashes):
        raise ValueError('train and validation profile identities overlap')
    if set(train_hashes.values()).intersection(validation_hashes.values()):
        raise ValueError('train and validation profile fingerprints overlap')
    feature_sets = {'train': train_profiles, 'validation': validation_profiles}
    train_results, validation_results, bootstrap, paired = _fit_metrics(feature_sets)
    validation_seed_ids = {
        int(seed) for row in screen['profiles'] for episode in row['episode_records']
        if episode['controller'] == 'pid_shaft_fixed' for seed in [episode['seed']]
    }
    train_seed_ids = {
        a3.A3_TRAIN_NOISE_SEED + profile_index * 100_000 + scenario_index * 1_000 + repeat
        for profile_index in range(8) for scenario_index in range(4) for repeat in range(6)
    }
    seed_overlap = sorted(train_seed_ids.intersection(validation_seed_ids))
    if seed_overlap:
        raise ValueError('train and validation seed blocks overlap')
    result = {
        'study': 'A3 oracle residual identifiability; grouped train fit and held-out validation only',
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'training_started': False, 'cnn_weights_loaded': False,
        'control_final_opened': False,
        'source': {'validation_screen': os.path.relpath(screen_path, ROOT),
                   'validation_screen_sha256': sha256(screen_path),
                   'a3_oracle_label_function': 'tools.audit_stage4_a3._oracle_labels',
                   'fixed_pid_path': 'tuned/pid_ode.json',
                   'fixed_pid_sha256': sha256(os.path.join(ROOT, 'tuned', 'pid_ode.json'))},
        'design': {'train_profiles': len(train_profiles), 'validation_profiles': len(validation_profiles),
                   'validation_replicates_per_profile_scenario': 40,
                   'sample_ticks': list(SAMPLE_TICKS), 'samples_per_episode': len(SAMPLE_TICKS),
                   'features': {'window_n_u': 'causal 32-tick N window and prior applied-command window',
                                'window_n_u_fixed_pid_state': 'base features plus pre-action fixed PID I, e_prev, u',
                                'window_n_u_both_pid_states': 'base features plus pre-action fixed and retuned PID I, e_prev, u'},
                   'target': 'A3 bounded PIDDifferenceResidual correction divided by residual alpha, reproduced by the exact A3 label function',
                   'ridge_alpha': RIDGE_ALPHA, 'profile_cluster_bootstrap_replicates': BOOTSTRAP_REPLICATES,
                   'profile_fingerprints_disjoint': True, 'train_validation_seed_overlap_count': 0,
                   'train_validation_seed_overlap': seed_overlap},
        'fixed_pid_applied_command_replay_max_abs_error': {
            'train': train_parity, 'validation': validation_parity,
            'tolerance': 1e-6,
        },
        'code_provenance': {
            'git_commit_at_run': subprocess.check_output(
                ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            'source_sha256': {path: sha256(os.path.join(ROOT, path)) for path in CODE_FILES},
        },
        'training_metrics_in_sample': train_results,
        'validation_metrics_held_out': validation_results,
        'validation_profile_cluster_bootstrap': bootstrap,
        'paired_r2_differences_vs_measurements_only': paired,
        'train_profiles': [{'name': name, 'sha256': train_hashes[name],
                            'sample_count': int(len(item['target']))}
                           for name, item in sorted(train_profiles.items())],
        'validation_profiles': [{'name': name, 'sha256': validation_hashes[name],
                                 'sample_count': int(len(item['target']))}
                                for name, item in sorted(validation_profiles.items())],
        'interpretation': 'R2 on held-out profiles measures predictive information under this feature construction. Improvement after adding PID state supports state dependence of the oracle target; low R2 for every set does not prove fundamental non-identifiability. The retuned PID state is replayed on the fixed-PID measurement trajectory, matching the A3 oracle label construction; it is not the state from a separate retuned closed-loop rollout.',
        'elapsed_seconds': time.perf_counter() - started,
    }
    return result


def render_markdown(report):
    rows = []
    for name, values in report['validation_profile_cluster_bootstrap'].items():
        rows.append(f"| `{name}` | {values['pooled_r2']['estimate']:.5f} "
                    f"[{values['pooled_r2']['cluster_bootstrap_ci95'][0]:.5f}, "
                    f"{values['pooled_r2']['cluster_bootstrap_ci95'][1]:.5f}] | "
                    f"{values['rmse']['estimate']:.5f} "
                    f"[{values['rmse']['cluster_bootstrap_ci95'][0]:.5f}, "
                    f"{values['rmse']['cluster_bootstrap_ci95'][1]:.5f}] | "
                    f"{values['mae']['estimate']:.5f} "
                    f"[{values['mae']['cluster_bootstrap_ci95'][0]:.5f}, "
                    f"{values['mae']['cluster_bootstrap_ci95'][1]:.5f}] |")
    delta_rows = [f"| `{name}` | {value['estimate']:.5f} "
                  f"[{value['cluster_bootstrap_ci95'][0]:.5f}, "
                  f"{value['cluster_bootstrap_ci95'][1]:.5f}] |"
                  for name, value in report['paired_r2_differences_vs_measurements_only'].items()]
    channel_rows = []
    for feature_set, values in report['validation_metrics_held_out'].items():
        for channel, r2 in enumerate(values['per_channel_r2'], start=1):
            channel_rows.append(f"| `{feature_set}` | x{channel} | "
                                f"{r2:.5f} | {values['rmse_by_channel'][channel - 1]:.5f} | "
                                f"{values['mae_by_channel'][channel - 1]:.5f} |")
    return '\n'.join([
        '# A3 oracle-residual identifiability diagnostic', '',
        'This is a PID-only development/validation analysis; it does not load CNN weights or access control/final outcomes.',
        f"Generated: `{report['created_at_utc']}`; train profiles `{report['design']['train_profiles']}`, "
        f"held-out validation profiles `{report['design']['validation_profiles']}`; "
        f"samples per profile/scenario episode `{report['design']['samples_per_episode']}`.",
        '', '## Held-out validation metrics', '',
        '| Feature set | Pooled R² (profile-bootstrap 95% CI) | RMSE (95% CI) | MAE (95% CI) |',
        '|---|---:|---:|---:|', *rows, '',
        '## Paired R² improvement versus measurement-window features', '',
        '| Added PID state | ΔR² (profile-bootstrap 95% CI) |', '|---|---:|', *delta_rows, '',
        '## Channel-level validation errors', '',
        '| Feature set | Output | R² | RMSE | MAE |', '|---|---:|---:|---:|---:|', *channel_rows, '',
        '## Interpretation and limitations', '', report['interpretation'],
        'The PID internal state was sampled before the current action. Measurement features use current/past `N` and past applied `u`; no future command or signal enters a row. The target is generated by the exact A3 bounded oracle-label function. Bootstrap resamples profile clusters, not individual time samples, to avoid treating adjacent time points as independent.',
        f"Fixed-PID applied-command replay max error (same saturation/slew): train `"
        f"{report['fixed_pid_applied_command_replay_max_abs_error']['train']:.3g}`, validation `"
        f"{report['fixed_pid_applied_command_replay_max_abs_error']['validation']:.3g}`.",
        f"Code revision at run: `{report['code_provenance']['git_commit_at_run']}`; source SHA-256 values are in the JSON artifact.",
        'This analysis is evidence about predictive sufficiency for this oracle and data distribution, not a proof of fundamental non-identifiability or a controller acceptance result.', '',
    ])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--screen', default=a2.A2_VALIDATION_SCREEN)
    parser.add_argument('--output', default=OUTPUT_JSON)
    parser.add_argument('--markdown', default=OUTPUT_MD)
    args = parser.parse_args(argv)
    report = run_diagnostic(args.screen)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, 'w', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    with open(args.markdown, 'w', encoding='utf-8', newline='\n') as stream:
        stream.write(render_markdown(report))
    score_summary = ', '.join(
        f"{key}: {value['pooled_r2']['estimate']:.4f}"
        for key, value in report['validation_profile_cluster_bootstrap'].items())
    print(f"saved={os.path.relpath(args.output, ROOT)}; validation_R2={{{score_summary}}}", flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())