"""One preregistered A1 imitation-start run; train and validation extrapolation only."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import hw

hw.prepare()

import numpy as np
import torch
import torch.optim as optim

import closed_loop as CL
import ode_regulators as R
import ode_scenarios as Sc
import plant_equations as O
from config import N_PARAMS, T_TOTAL, WINDOW
from config_rl import RL, RL_TRAIN
from rl_core_ode import PPO
from rl_env import _cat_eps, _episode
from tools.scalability_profiles import measurement_noise, sensor_arguments, stage4_profile_registry
from tools.screen_stage4_baselines import _batch_params, _load_base_pid, _pid, _response_mask
from tools.stage4_hybrid_benchmark import RESIDUAL_ALPHA, profile_fingerprint
from tools.stage4_hybrid_stability import analyze_hybrid_stability
from tools.train_stage4_residual import (
    ARCHITECTURES,
    TRAIN_UPDATES,
    VALIDATION_EVERY,
    VALIDATION_REPLICATES,
    VALIDATION_SCENARIOS,
    _checkpoint_hash,
    _config_snapshot,
    evaluate_validation,
)

A1_ID = 'A1_PID_DIFFERENCE_IMITATION_START'
A1_SEED = 9_100_004
A1_TRAIN_NOISE_SEED = 58_000_000
A1_RETUNE_SEED = 32_000_000
A1_TRAIN_REPLICATES = 3
A1_IMITATION_EPOCHS = 20
A1_IMITATION_BATCH = 1024
A1_IMITATION_LR = 1e-3
A1_BOOTSTRAP_SEED = 59_000_000
A1_BOOTSTRAP_REPLICATES = 5000
ACTIVE_SCENARIOS = ('S1', 'S2', 'S3')
TRAIN_SCENARIOS = ('S1', 'S2', 'S3', 'S4')
DEFAULT_SCREEN = os.path.join(ROOT, 'diagnostics', 'stage4_validation_pid_screen_v2.json')
DEFAULT_OUTPUT_DIR = os.path.join(ROOT, 'checkpoints', 'stage4_residual_a1')
DEFAULT_REPORT = os.path.join(ROOT, 'diagnostics', 'stage4_a1_train_validation.json')


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _screen_extrapolation_profiles(screen_report):
    if (screen_report.get('cnn_weights_loaded') or screen_report.get('cnn_outcomes_evaluated')
            or screen_report.get('replicates_per_profile_scenario') != VALIDATION_REPLICATES):
        raise ValueError('A1 requires the frozen nine-seed PID-only validation screen')
    rows = {}
    for row in screen_report.get('profiles', []):
        name = row.get('profile', '')
        if name.startswith('validation_extrapolation_') and not row.get('control_screening_required'):
            rows[name] = row
    if not rows:
        raise ValueError('no validation-extrapolation PID reference rows are available')
    return rows


def residual_imitation_targets(fixed_command, retuned_command, alpha=RESIDUAL_ALPHA,
                               residual_limit=None):
    fixed_command = np.asarray(fixed_command, dtype=float)
    retuned_command = np.asarray(retuned_command, dtype=float)
    residual_limit = (float(RL['HYBRID']['RESIDUAL_MAX']) if residual_limit is None
                      else float(residual_limit))
    if (fixed_command.shape != retuned_command.shape or not np.isfinite(fixed_command).all()
            or not np.isfinite(retuned_command).all() or not 0.0 < alpha <= 1.0
            or residual_limit <= 0.0):
        raise ValueError('invalid paired PID commands or residual target limits')
    requested = (retuned_command - fixed_command) / alpha
    target = np.clip(requested, -residual_limit, residual_limit)
    clipped_fraction = float(np.mean(np.abs(requested) > residual_limit))
    return target, clipped_fraction


def _validation_extrapolation_suite(screen_rows):
    registry = stage4_profile_registry()['validation']
    profiles = [profile for profile in registry.values()
                if profile['name'].startswith('validation_extrapolation_')
                and not profile.get('control_screening_required')
                and profile.get('validation_role') is None]
    if {profile['name'] for profile in profiles} != set(screen_rows):
        raise ValueError('validation-extrapolation profiles differ from the frozen baseline screen')

    parts, groups, baseline = [], [], {}
    offset = 0
    for profile_index, profile in enumerate(profiles):
        screen_profile = screen_rows[profile['name']]
        records = screen_profile.get('episode_records', [])
        for scenario_index, scenario in enumerate(VALIDATION_SCENARIOS):
            scenario_records = [row for row in records
                                if row.get('scenario') == scenario
                                and row.get('controller') in ('pid_shaft_fixed', 'pid_profile_retuned')]
            fixed_records = sorted((row for row in scenario_records
                                    if row['controller'] == 'pid_shaft_fixed'),
                                   key=lambda row: row['replicate'])
            retuned_records = sorted((row for row in scenario_records
                                      if row['controller'] == 'pid_profile_retuned'),
                                     key=lambda row: row['replicate'])
            if len(fixed_records) != VALIDATION_REPLICATES or len(retuned_records) != VALIDATION_REPLICATES:
                raise ValueError(f'validation reference seed count mismatch: {profile["name"]}/{scenario}')
            seeds = [int(row['seed']) for row in fixed_records]
            if seeds != [int(row['seed']) for row in retuned_records]:
                raise ValueError(f'paired baseline seeds differ: {profile["name"]}/{scenario}')
            for row in fixed_records + retuned_records:
                baseline[(profile['name'], scenario, int(row['replicate']), int(row['seed']),
                          row['controller'])] = row

            disturbance_one = Sc.scenario(scenario)
            disturbance = np.repeat(disturbance_one, VALIDATION_REPLICATES, axis=0)
            noise = measurement_noise(profile, seeds, T_TOTAL, N_PARAMS)
            response = _response_mask(profile, disturbance_one)
            params = _batch_params(profile['P'], VALIDATION_REPLICATES)
            affected = np.broadcast_to(response, (VALIDATION_REPLICATES, N_PARAMS)).copy()
            episode = _episode(
                params, disturbance, affected, noise, np.ones(VALIDATION_REPLICATES),
                [f'{profile["name"]}:{scenario}'] * VALIDATION_REPLICATES)
            parts.append(episode)
            groups.append({
                'profile': profile, 'scenario': scenario, 'seeds': seeds,
                'response': response, 'start': offset,
                'stop': offset + VALIDATION_REPLICATES, 'profile_index': profile_index,
            })
            offset += VALIDATION_REPLICATES
    if not parts:
        raise ValueError('validation-extrapolation episode suite is empty')
    episode = parts[0]
    for part in parts[1:]:
        episode = _cat_eps(episode, part)
    return episode, groups, baseline, profiles


def _train_imitation_dataset(train_profiles, fixed_gains, log=print):
    if any(profile['split'] != 'train' for profile in train_profiles):
        raise ValueError('A1 imitation data may contain train profiles only')
    features, targets = [], []
    clipped_count = target_count = 0
    profile_hashes = {}
    residual_max = float(RL['HYBRID']['RESIDUAL_MAX'])

    for profile_index, profile in enumerate(train_profiles):
        profile_hashes[profile['name']] = profile_fingerprint(profile)
        retuned = R.tune_pid_for_params(
            profile['P'], n_cand=128, seed=A1_RETUNE_SEED + profile_index,
            actuator_delay=profile.get('actuator_delay_ticks', 0),
            actuator_lag_ticks=profile.get('actuator_lag_ticks', 0.0),
            **sensor_arguments(profile))
        for scenario_index, scenario in enumerate(TRAIN_SCENARIOS):
            seeds = [A1_TRAIN_NOISE_SEED + profile_index * 100_000
                     + scenario_index * 1_000 + repeat
                     for repeat in range(A1_TRAIN_REPLICATES)]
            disturbance = np.repeat(Sc.scenario(scenario), A1_TRAIN_REPLICATES, axis=0)
            noise = measurement_noise(profile, seeds, T_TOTAL, N_PARAMS)
            params = _batch_params(profile['P'], A1_TRAIN_REPLICATES)
            plant = CL.simulate_batch(
                O.BASE_PRODUCT, disturbance, noise, _pid(fixed_gains), P=params,
                **sensor_arguments(profile))
            observations = plant.N
            base_teacher, tuned_teacher = _pid(fixed_gains), _pid(
                {'kp': retuned.kp.tolist(), 'ki': retuned.ki.tolist(), 'kd': retuned.kd.tolist()})
            base_teacher.reset(A1_TRAIN_REPLICATES)
            tuned_teacher.reset(A1_TRAIN_REPLICATES)
            for tick in range(T_TOTAL - 1):
                indices = np.maximum(np.arange(tick - WINDOW + 1, tick + 1), 0)
                window = observations[:, indices, :].transpose(0, 2, 1)
                features.append(((window - 0.5) * 2.0).astype(np.float32))
                base_command = base_teacher.act(observations[:, tick, :], tick)
                tuned_command = tuned_teacher.act(observations[:, tick, :], tick)
                target, clipped_fraction = residual_imitation_targets(
                    base_command, tuned_command, RESIDUAL_ALPHA, residual_max)
                clipped_count += int(round(clipped_fraction * target.size))
                target_count += target.size
                targets.append(target.astype(np.float32))
        log(f"  A1 imitation profile {profile['name']} collected")

    x = np.concatenate(features, axis=0)
    y = np.concatenate(targets, axis=0)
    return x, y, {
        'profiles': list(profile_hashes), 'profile_fingerprints': profile_hashes,
        'scenarios': list(TRAIN_SCENARIOS), 'replicates_per_profile_scenario': A1_TRAIN_REPLICATES,
        'noise_seed_base': A1_TRAIN_NOISE_SEED, 'retune_seed_base': A1_RETUNE_SEED,
        'retune_pid_candidates_per_profile': 128,
        'supervised_sample_count': int(len(x)), 'target_action_count': int(target_count),
        'fraction_target_amplitude_clipped': float(clipped_count / max(target_count, 1)),
        'training_split_only': True,
    }


def _distill_actor(actor, features, targets, device, log=print):
    x = torch.as_tensor(features, dtype=torch.float32, device=device)
    y = torch.as_tensor(targets, dtype=torch.float32, device=device)
    batch_size = min(A1_IMITATION_BATCH, len(x))
    empty = torch.zeros((batch_size, 0), dtype=torch.float32, device=device)
    optimizer = optim.Adam(actor.parameters(), lr=A1_IMITATION_LR)
    rng = torch.Generator(device=device)
    rng.manual_seed(A1_SEED + 100)
    trace = []
    for epoch in range(A1_IMITATION_EPOCHS):
        order = torch.randperm(len(x), generator=rng, device=device)
        losses = []
        for start in range(0, len(x), batch_size):
            indexes = order[start:start + batch_size]
            xb, yb = x[indexes], y[indexes]
            empty_batch = empty[:len(indexes)]
            prediction = float(RL['HYBRID']['RESIDUAL_MAX']) * torch.tanh(
                actor(xb, empty_batch, None))
            loss = (((prediction - yb) / 0.02) ** 2).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        trace.append({'epoch': epoch + 1, 'mean_loss': float(np.mean(losses))})
        if epoch == 0 or (epoch + 1) % 5 == 0:
            log(f"  A1 imitation epoch={epoch + 1} loss={trace[-1]['mean_loss']:.6f}")
    return trace


def _validation_h2(evaluations, groups, baseline, bootstrap_seed):
    profile_results = []
    for group in groups:
        profile, scenario = group['profile'], group['scenario']
        if scenario not in ACTIVE_SCENARIOS:
            continue
        fixed, retuned = [], []
        for replicate, seed in enumerate(group['seeds']):
            fixed.append(baseline[(profile['name'], scenario, replicate, seed, 'pid_shaft_fixed')]['IAE'])
            retuned.append(baseline[(profile['name'], scenario, replicate, seed, 'pid_profile_retuned')]['IAE'])
        candidate = evaluations[(profile['name'], scenario)]['IAE'].tolist()
        fixed_mean, retuned_mean = float(np.mean(fixed)), float(np.mean(retuned))
        gap = fixed_mean - retuned_mean
        profile_results.append({
            'profile': profile['name'], 'profile_sha256': profile_fingerprint(profile),
            'scenario': scenario, 'fixed_mean_IAE': fixed_mean,
            'retuned_mean_IAE': retuned_mean,
            'candidate_mean_IAE': float(np.mean(candidate)), 'reference_gap': gap,
            'eligible_by_pid_only_10_percent_rule': bool(fixed_mean > 0.0 and gap >= 0.10 * fixed_mean),
            'fixed_episode_IAE': fixed, 'retuned_episode_IAE': retuned,
            'candidate_episode_IAE': candidate,
        })

    rng = np.random.default_rng(bootstrap_seed)
    family = {}
    for scenario in ACTIVE_SCENARIOS:
        eligible = [row for row in profile_results
                    if row['scenario'] == scenario and row['eligible_by_pid_only_10_percent_rule']]
        if not eligible:
            family[scenario] = {'closure': None, 'lower_95': None, 'eligible_profiles': 0,
                                'total_profiles': sum(row['scenario'] == scenario for row in profile_results)}
            continue
        fixed_mean = float(np.mean([row['fixed_mean_IAE'] for row in eligible]))
        retuned_mean = float(np.mean([row['retuned_mean_IAE'] for row in eligible]))
        candidate_mean = float(np.mean([row['candidate_mean_IAE'] for row in eligible]))
        denominator = fixed_mean - retuned_mean
        closure = (fixed_mean - candidate_mean) / denominator if denominator > 0.0 else None
        bootstrap = []
        if len(eligible) >= 2:
            for _ in range(A1_BOOTSTRAP_REPLICATES):
                cluster_indexes = rng.integers(0, len(eligible), size=len(eligible))
                sampled_fixed, sampled_retuned, sampled_candidate = [], [], []
                for cluster_index in cluster_indexes:
                    row = eligible[int(cluster_index)]
                    repeat_indexes = rng.integers(0, len(row['fixed_episode_IAE']),
                                                  size=len(row['fixed_episode_IAE']))
                    sampled_fixed.append(float(np.mean(np.asarray(row['fixed_episode_IAE'])[repeat_indexes])))
                    sampled_retuned.append(float(np.mean(np.asarray(row['retuned_episode_IAE'])[repeat_indexes])))
                    sampled_candidate.append(float(np.mean(np.asarray(row['candidate_episode_IAE'])[repeat_indexes])))
                f, r, c = np.mean(sampled_fixed), np.mean(sampled_retuned), np.mean(sampled_candidate)
                gap = f - r
                if gap > 0.0:
                    bootstrap.append(float((f - c) / gap))
        family[scenario] = {
            'fixed_mean_IAE': fixed_mean, 'retuned_mean_IAE': retuned_mean,
            'candidate_mean_IAE': candidate_mean, 'reference_gap': denominator,
            'closure': float(closure) if closure is not None else None,
            'lower_95': float(np.quantile(bootstrap, 0.05)) if bootstrap else None,
            'eligible_profiles': len(eligible),
            'total_profiles': sum(row['scenario'] == scenario for row in profile_results),
            'bootstrap_replicates': len(bootstrap),
        }
    closures = [family[scenario]['closure'] for scenario in ACTIVE_SCENARIOS]
    median = float(np.median(closures)) if all(value is not None for value in closures) else None
    h2 = bool(median is not None and median >= 0.30
              and all(family[scenario]['closure'] > 0.0
                      and family[scenario]['lower_95'] is not None
                      and family[scenario]['lower_95'] > 0.0
                      for scenario in ACTIVE_SCENARIOS))
    return {'families': family, 'median_gap_closure_S1_S3': median,
            'h2_validation_point_and_cluster_bootstrap_pass': h2,
            'profile_records': profile_results}


def run_a1(screen_report, device, protocol_sha256, output_dir=DEFAULT_OUTPUT_DIR,
           report_path=DEFAULT_REPORT, log=print, screen_path=DEFAULT_SCREEN):
    if not re.fullmatch(r'[0-9a-f]{64}', str(protocol_sha256)):
        raise ValueError('A1 requires the SHA-256 of the frozen protocol addendum')
    protocol_path = os.path.join(ROOT, 'docs', 'PREREGISTRATION_A1.md')
    actual_protocol_sha256 = _sha256(protocol_path)
    if protocol_sha256 != actual_protocol_sha256:
        raise ValueError('protocol SHA-256 does not match docs/PREREGISTRATION_A1.md')
    if os.path.exists(output_dir) or os.path.exists(report_path):
        raise FileExistsError('refusing to overwrite an existing A1 candidate or report')
    screen_rows = _screen_extrapolation_profiles(screen_report)
    validation_episode, validation_groups, validation_baseline, validation_profiles = (
        _validation_extrapolation_suite(screen_rows))
    train_profiles = list(stage4_profile_registry()['train'].values())
    if not train_profiles or any(profile['split'] != 'train' for profile in train_profiles):
        raise ValueError('A1 requires the preregistered train split')
    hw.configure_torch_threads()
    RL['PPO']['N_ENVS'] = {'cpu': 64, 'cuda': 64, 'xpu': 64}
    device = torch.device(device)
    fixed_gains, _ = _load_base_pid()
    architecture = ARCHITECTURES['channel_cnn']
    features, targets, imitation_meta = _train_imitation_dataset(train_profiles, fixed_gains, log)
    trainer = PPO(architecture, RL_TRAIN, device, A1_SEED, log=log, hybrid=True)
    if trainer.n_env != 64:
        raise RuntimeError('A1 PPO budget requires 64 parallel environments')
    imitation_trace = _distill_actor(trainer.ac.actor, features, targets, device, log)

    os.makedirs(output_dir, exist_ok=False)
    os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)
    checkpoints, validation_trace, training_trace = [], [], []
    for update in range(1, TRAIN_UPDATES + 1):
        train_metrics = trainer.iterate()
        training_trace.append({'update': update, 'return': float(train_metrics['ret']),
                               'kl': float(train_metrics['kl'])})
        if update % VALIDATION_EVERY:
            continue
        evaluations = evaluate_validation(trainer.ac, validation_episode, validation_groups, device)
        h2 = _validation_h2(evaluations, validation_groups, validation_baseline,
                            A1_BOOTSTRAP_SEED + update)
        stability = analyze_hybrid_stability(trainer.ac, fixed_gains)
        row = {
            'architecture': 'channel_cnn_a1_imitation_start', 'seed': A1_SEED,
            'update': update, 'training_return': float(train_metrics['ret']),
            'training_kl': float(train_metrics['kl']),
            'validation_h2': h2,
            'stability': stability,
            'stability_gate_pass': bool(stability['combined_pass']),
            'checkpoint_path': None, 'checkpoint_sha256': None,
        }
        checkpoint = {
            'state_dict': {key: value.detach().cpu().clone()
                           for key, value in trainer.ac.state_dict().items()},
            'architecture': architecture, 'hybrid': True,
            'protocol_variant': A1_ID, 'seed': A1_SEED, 'updates': update,
            'git_commit': subprocess.check_output(
                ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            'protocol_sha256': protocol_sha256,
            'config_snapshot': _config_snapshot(architecture),
            'imitation_metadata': imitation_meta,
            'training_return': row['training_return'], 'training_kl': row['training_kl'],
            'validation_h2': h2, 'stability': stability,
            'validation_split': 'validation-extrapolation only; no control/final outcomes',
        }
        checkpoint_path = os.path.join(output_dir, f'channel_cnn_a1_seed{A1_SEED}_update{update}.pt')
        torch.save(checkpoint, checkpoint_path)
        row['checkpoint_path'] = os.path.relpath(checkpoint_path, ROOT)
        row['checkpoint_sha256'] = _checkpoint_hash(checkpoint_path)
        checkpoints.append(row)
        validation_trace.append({
            'update': update,
            'median_gap_closure_S1_S3': h2['median_gap_closure_S1_S3'],
            'gap_closure_by_family': {key: value['closure'] for key, value in h2['families'].items()},
            'lower_95_by_family': {key: value['lower_95'] for key, value in h2['families'].items()},
            'eligible_profile_counts': {key: value['eligible_profiles'] for key, value in h2['families'].items()},
            'stability_gate_pass': row['stability_gate_pass'],
        })
        log(f"A1 PPO update={update} return={row['training_return']:.5f}; "
            f"validation_H2_median={h2['median_gap_closure_S1_S3']}; "
            f"stability={row['stability_gate_pass']}")

    if not checkpoints or training_trace[-1]['update'] != TRAIN_UPDATES:
        raise RuntimeError('A1 did not complete its frozen 20-update budget')
    eligible = [row for row in checkpoints
                if row['stability_gate_pass']
                and row['validation_h2']['h2_validation_point_and_cluster_bootstrap_pass']]
    candidate = max(eligible, key=lambda row: row['validation_h2']['median_gap_closure_S1_S3']) if eligible else None
    report = {
        'study': 'A1 PID-command-difference supervised warm start plus one fixed-budget PPO run',
        'protocol_variant': A1_ID, 'protocol_sha256': protocol_sha256,
        'protocol_path': os.path.relpath(protocol_path, ROOT),
        'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'validation_pid_screen_sha256': _sha256(screen_path),
        'device': str(device), 'cuda_available': bool(torch.cuda.is_available()),
        'authorship_status': 'author-authored; supervisor confirmation pending',
        'seed': A1_SEED, 'architecture': 'channel_cnn',
        'updates': TRAIN_UPDATES, 'environments_per_update': 64,
        'ppo_environment_transitions': TRAIN_UPDATES * 64 * (T_TOTAL - 1),
        'imitation_metadata': imitation_meta, 'imitation_trace': imitation_trace,
        'training_trace': training_trace, 'validation_trace': validation_trace,
        'checkpoints': checkpoints, 'validation_profiles': [
            {'name': profile['name'], 'sha256': profile_fingerprint(profile)}
            for profile in validation_profiles],
        'validation_scenarios': list(VALIDATION_SCENARIOS),
        'control_profiles_evaluated': False, 'final_profiles_evaluated': False,
        'production_weights_changed': False,
        'best_validation_candidate': candidate,
        'candidate_passed_validation_h2_and_stability': candidate is not None,
        'next_required_action': ('A1 candidate is validation-eligible, but H1/control remains locked; do not promote or open final.'
                                 if candidate else 'No A1 validation-qualified candidate; stop and report without opening control/final.'),
    }
    with open(report_path, 'w', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    return report


def main():
    parser = argparse.ArgumentParser(description='Run one A1 imitation-start candidate on train and validation-extrapolation only')
    parser.add_argument('--validation-screen', default=DEFAULT_SCREEN)
    parser.add_argument('--output-dir', default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--report', default=DEFAULT_REPORT)
    parser.add_argument('--protocol-sha256', required=True)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    args = parser.parse_args()
    with open(args.validation_screen, encoding='utf-8') as stream:
        screen = json.load(stream)
    if args.device == 'auto':
        device = hw.pick_device()
    elif args.device == 'cuda':
        if not torch.cuda.is_available():
            parser.error('CUDA was requested but is unavailable')
        device = 'cuda'
    else:
        device = 'cpu'
    report = run_a1(screen, device, args.protocol_sha256, args.output_dir, args.report,
                    screen_path=args.validation_screen)
    candidate = report['best_validation_candidate']
    print(f"candidate_validation_pass={report['candidate_passed_validation_h2_and_stability']}; "
          f"best_update={candidate['update'] if candidate else None}; control/final=False")
    print(f"report={args.report}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())