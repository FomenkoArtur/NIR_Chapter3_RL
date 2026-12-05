"""A2: oracle-command imitation followed by a fixed-budget PPO run.

This entry point refuses to run without a committed A2 protocol and frozen
PID-only validation screen. It cannot consume the control/final outcomes for
training or checkpoint selection.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import date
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

import closed_loop as CL
import ode_scenarios as Sc
import plant_equations as O
from config import N_PARAMS, T_TOTAL, WINDOW
from config_rl import RL, RL_ARCH, RL_TRAIN
from ode_regulators import tune_pid_for_params
from rl_core_ode import ActorCritic, PPO, RLPolicy, hybrid_local_gain_scale
from rl_env import _cat_eps, _episode, to_device
from tools.diagnose_stage4_h2 import ACTIVE_SCENARIOS, PIDDifferenceResidual
from tools.scalability_profiles import (
    measurement_noise,
    stage4_a2_validation_profiles,
    stage4_profile_registry,
)
from tools.screen_stage4_baselines import (
    _batch_params,
    _load_base_pid,
    _pid,
    _response_mask,
)
from tools.stage4_hybrid_benchmark import DelayedActuator, profile_fingerprint, run_benchmark
from tools.stage4_hybrid_stability import analyze_hybrid_stability
from tools.train_stage4_residual import evaluate_validation

A2_ID = 'A2_PROJECTED_ORACLE_IMITATION_PLUS_PPO'
A2_CONSUMED_RUN_SEEDS = (9_200_001,)
A2_RUN_SEEDS = (9_200_002,)
A2_TRAIN_NOISE_SEED = 63_100_000
A2_RETUNE_SEED = 38_000_000
A2_TRAIN_REPLICATES = 6
A2_RETUNE_CANDIDATES = 128
A2_IMITATION_EPOCHS = 20
A2_IMITATION_BATCH = 4096
A2_IMITATION_LR = 1e-3
A2_PPO_UPDATES = 20
A2_EVALUATION_EVERY = 5
A2_VALIDATION_REPLICATES = 40
A2_VALIDATION_SCREEN = os.path.join(ROOT, 'diagnostics', 'stage4_a2_validation_pid_screen_frozen_v2.json')
A2_PROTOCOL = os.path.join(ROOT, 'docs', 'PREREGISTRATION_A2_PATCH1.md')
A2_PRIOR_ATTEMPT_REPORT = os.path.join(ROOT, 'diagnostics', 'stage4_a2_run1_preflight_failure.json')
A2_REPORT = os.path.join(ROOT, 'diagnostics', 'stage4_a2_training_result_patch1.json')
A2_HOLDOUT_REPORT = os.path.join(ROOT, 'diagnostics', 'stage4_a2_control_final_patch1.json')
A2_CHECKPOINT_DIR = os.path.join(ROOT, 'checkpoints', 'stage4_a2_patch1')
A2_SELECTED_WEIGHTS = os.path.join(ROOT, 'controller_rl_a2_candidate_patch1.pt')
RUNS_MAX = 1
RESIDUAL_ALPHA = 0.25
RESIDUAL_CAP_MULTIPLIER = 4.0
RESIDUAL_AMPLITUDE_LIMIT = 0.10 * RESIDUAL_CAP_MULTIPLIER
RESIDUAL_LOCAL_GAIN_LIMIT = 0.25 * RESIDUAL_CAP_MULTIPLIER
Q_MIN = 0.30
BOOTSTRAP_REPLICATES = 5000
BOOTSTRAP_SEED = 64_000_000
TRAIN_SCENARIOS = ('S1', 'S2', 'S3', 'S4')
EVALUATION_SCENARIOS = ('S1', 'S2', 'S3', 'S4')
ARCHITECTURE = {**RL_ARCH, 'variant': 'channel_cnn', 'head': 'residual', 'use_u_prev': False}
A2_RUNTIME_FILES = (
    'tools/train_stage4_residual_a2.py', 'tools/prepare_stage4_a2_validation.py',
    'tools/scalability_profiles.py', 'tools/screen_stage4_baselines.py',
    'tools/diagnose_stage4_h2.py', 'tools/train_stage4_residual.py',
    'tools/stage4_hybrid_benchmark.py', 'tools/stage4_hybrid_stability.py',
    'rl_core_ode.py', 'rl_env.py', 'config_rl_ode.py', 'plant_equations.py',
    'plant_batch.py', 'closed_loop.py', 'ode_regulators.py',
)
A2_SCREEN_SOURCE_FILES = (
    'tools/prepare_stage4_a2_validation.py', 'tools/scalability_profiles.py',
    'tools/screen_stage4_baselines.py', 'tools/stage4_hybrid_benchmark.py',
    'tools/diagnose_stage4_h2.py', 'plant_equations.py', 'plant_batch.py',
    'closed_loop.py', 'ode_regulators.py', 'ode_scenarios.py', 'config.py',
    'gui/ahp_weights.py', 'metrics.py',
)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _protocol_code_commit(protocol):
    match = re.search(r'(?m)^CODE_COMMIT:\s*([0-9a-f]{40})\s*$', protocol)
    if match is None:
        raise RuntimeError('A2 protocol is missing its machine-readable CODE_COMMIT field')
    return match.group(1)


def _validate_screen_source_ancestry(screen_commit, code_commit):
    ancestor = subprocess.run(['git', 'merge-base', '--is-ancestor', screen_commit, code_commit],
                               cwd=ROOT, check=False)
    if ancestor.returncode != 0:
        raise ValueError('frozen PID screen must come from this code lineage')
    source_diff = subprocess.run(
        ['git', 'diff', '--quiet', screen_commit, code_commit, '--', *A2_SCREEN_SOURCE_FILES],
        cwd=ROOT, check=False)
    if source_diff.returncode != 0:
        raise ValueError('PID-screen generation sources changed after the frozen screen commit')


def _configure_a2():
    hybrid = RL['HYBRID']
    hybrid.update({
        'ALPHA': RESIDUAL_ALPHA,
        'RESIDUAL_MAX': RESIDUAL_AMPLITUDE_LIMIT,
        'LOCAL_GAIN_LIMIT': RESIDUAL_LOCAL_GAIN_LIMIT,
        'APPLY_LOCAL_GAIN_LIMIT': True,
        'RESIDUAL_PENALTY': 0.1,
    })
    RL['PPO']['N_ENVS'] = {'cpu': 64, 'cuda': 64, 'xpu': 64}
    RL_TRAIN['BATCH_SIZE'] = min(8192, 64 * (T_TOTAL - 1))


def _load_frozen_protocol(expected_commit=None):
    if not os.path.isfile(A2_PROTOCOL) or not os.path.isfile(A2_VALIDATION_SCREEN):
        raise FileNotFoundError('A2 requires a committed PREREGISTRATION_A2.md and frozen PID-only screen')
    with open(A2_PROTOCOL, encoding='utf-8') as stream:
        protocol = stream.read()
    protocol_commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    code_commit = _protocol_code_commit(protocol)
    tags = subprocess.check_output(
        ['git', 'tag', '--points-at', protocol_commit], cwd=ROOT, text=True).splitlines()
    if 'prereg-A2' not in tags:
        raise RuntimeError('the frozen A2 protocol commit must carry the prereg-A2 tag before training')
    ancestor = subprocess.run(['git', 'merge-base', '--is-ancestor', code_commit, protocol_commit],
                               cwd=ROOT, check=False)
    if ancestor.returncode != 0:
        raise RuntimeError('A2 code commit must be an ancestor of the tagged protocol commit')
    source_diff = subprocess.run(['git', 'diff', '--quiet', code_commit, protocol_commit,
                                  '--', *A2_RUNTIME_FILES], cwd=ROOT, check=False)
    if source_diff.returncode != 0:
        raise RuntimeError('A2 runtime source changed after CODE_COMMIT; freeze a new code commit')
    worktree_diff = subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', *A2_RUNTIME_FILES],
                                   cwd=ROOT, check=False)
    if worktree_diff.returncode != 0:
        raise RuntimeError('A2 runtime source has uncommitted changes')
    if f'VALIDATION_SCREEN_SHA256: {_sha256(A2_VALIDATION_SCREEN)}' not in protocol:
        raise RuntimeError('A2 protocol must bind to the exact frozen PID-only screen before training')
    if expected_commit and expected_commit != protocol_commit:
        raise RuntimeError(f'expected A2 protocol commit {expected_commit} but current HEAD is {protocol_commit}')
    with open(A2_VALIDATION_SCREEN, encoding='utf-8') as stream:
        screen = json.load(stream)
    if screen.get('cnn_weights_loaded') or screen.get('cnn_outcomes_evaluated'):
        raise ValueError('A2 PID screen must not load or evaluate any CNN checkpoint')
    if screen.get('a2_protocol_variant') != A2_ID:
        raise ValueError('A2 PID screen does not match the frozen A2 protocol')
    _validate_screen_source_ancestry(screen.get('git_commit', ''), code_commit)
    if int(screen.get('a2_validation_profile_count', 0)) != 16:
        raise ValueError('frozen A2 screen must cover exactly 16 fresh validation profiles')
    if int(screen.get('replicates_per_profile_scenario', 0)) != A2_VALIDATION_REPLICATES:
        raise ValueError('frozen A2 screen must use exactly 40 paired seeds per profile/scenario')
    return protocol, screen, code_commit, protocol_commit


def _frozen_validation_groups(screen):
    profiles = stage4_a2_validation_profiles()
    screen_profiles = {item['profile']: item for item in screen.get('profiles', [])}
    expected_names = {profile['name'] for profile in profiles}
    if set(screen_profiles) != expected_names:
        raise ValueError('A2 validation screen profile set differs from deterministic fresh split')
    expected_hashes = {profile['name']: profile_fingerprint(profile) for profile in profiles}
    for name, fingerprint in expected_hashes.items():
        if screen_profiles[name]['profile_sha256'] != fingerprint:
            raise ValueError(f'A2 validation fingerprint mismatch for {name}')

    parts, groups, baseline, offset = [], [], {}, 0
    for profile_index, profile in enumerate(profiles):
        records = screen_profiles[profile['name']].get('episode_records', [])
        for scenario_index, scenario in enumerate(EVALUATION_SCENARIOS):
            paired = [row for row in records if row.get('scenario') == scenario
                      and row.get('controller') in ('pid_shaft_fixed', 'pid_profile_retuned')]
            fixed = sorted((row for row in paired if row['controller'] == 'pid_shaft_fixed'),
                           key=lambda row: row['replicate'])
            retuned = sorted((row for row in paired if row['controller'] == 'pid_profile_retuned'),
                             key=lambda row: row['replicate'])
            if len(fixed) != A2_VALIDATION_REPLICATES or len(retuned) != A2_VALIDATION_REPLICATES:
                raise ValueError(f'frozen A2 paired baseline count mismatch: {profile["name"]}/{scenario}')
            seeds = [int(row['seed']) for row in fixed]
            if seeds != [int(row['seed']) for row in retuned]:
                raise ValueError(f'frozen A2 PID seed pairing mismatch: {profile["name"]}/{scenario}')
            for row in fixed + retuned:
                baseline[(profile['name'], scenario, int(row['replicate']), int(row['seed']),
                          row['controller'])] = row
            disturbance_one = Sc.scenario(scenario)
            disturbance = np.repeat(disturbance_one, len(seeds), axis=0)
            params = _batch_params(profile['P'], len(seeds))
            noise = measurement_noise(profile, seeds, T_TOTAL, N_PARAMS)
            response = _response_mask(profile, disturbance_one)
            episode = _episode(params, disturbance, np.broadcast_to(response, (len(seeds), N_PARAMS)).copy(),
                               noise, np.ones(len(seeds)),
                               [f'{profile["name"]}:{scenario}'] * len(seeds))
            parts.append(episode)
            groups.append({'profile': profile, 'scenario': scenario, 'seeds': seeds,
                           'response': response, 'start': offset,
                           'stop': offset + len(seeds), 'profile_index': profile_index,
                           'scenario_index': scenario_index})
            offset += len(seeds)
    combined = parts[0]
    for part in parts[1:]:
        combined = _cat_eps(combined, part)
    return combined, groups, baseline, profiles, expected_hashes


def preflight_a2_validation_screen():
    if not os.path.isfile(A2_VALIDATION_SCREEN):
        raise FileNotFoundError(f'frozen A2 validation screen not found: {A2_VALIDATION_SCREEN}')
    with open(A2_VALIDATION_SCREEN, encoding='utf-8') as stream:
        screen = json.load(stream)
    if screen.get('cnn_weights_loaded') or screen.get('cnn_outcomes_evaluated'):
        raise ValueError('A2 PID screen must not load or evaluate any CNN checkpoint')
    if screen.get('a2_protocol_variant') != A2_ID:
        raise ValueError('A2 PID screen does not match the A2 protocol variant')
    if screen.get('evaluation_class') != 'PREREGISTERED_BASELINE_SCREEN':
        raise ValueError('A2 validation reference must meet the predeclared 40-seed minimum')
    episode, groups, baseline, profiles, fingerprints = _frozen_validation_groups(screen)
    if len(profiles) != 16 or len(groups) != 16 * len(EVALUATION_SCENARIOS):
        raise ValueError('A2 preflight expects 16 profile clusters across S1-S4')
    expected_episodes = 16 * len(EVALUATION_SCENARIOS) * A2_VALIDATION_REPLICATES
    if episode['D'].shape[0] != expected_episodes:
        raise ValueError('A2 validation episode count differs from the frozen design')
    expected_baselines = expected_episodes * 2
    if len(baseline) != expected_baselines:
        raise ValueError('A2 screen must contain fixed and retuned PID records for every paired seed')
    return {'profile_count': len(profiles), 'profile_fingerprints': fingerprints,
            'groups': len(groups), 'paired_seeds_per_group': A2_VALIDATION_REPLICATES,
            'validation_episodes': expected_episodes, 'baseline_records': len(baseline),
            'cnn_weights_loaded': False, 'holdouts_opened': False}


def _cluster_closure(groups, scenario, evaluations, baseline, seed):
    clusters = []
    for group in groups:
        profile = group['profile']
        if group['scenario'] != scenario:
            continue
        name = profile['name']
        fixed = np.asarray([baseline[(name, scenario, replicate, run_seed,
                                      'pid_shaft_fixed')]['IAE']
                            for replicate, run_seed in enumerate(group['seeds'])], dtype=float)
        retuned = np.asarray([baseline[(name, scenario, replicate, run_seed,
                                       'pid_profile_retuned')]['IAE']
                              for replicate, run_seed in enumerate(group['seeds'])], dtype=float)
        if fixed.mean() - retuned.mean() >= 0.10 * fixed.mean():
            candidate = np.asarray(evaluations[(name, scenario)]['IAE'], dtype=float)
            clusters.append((name, fixed, retuned, candidate))
    if not clusters:
        return {'closure': None, 'ci95': [None, None], 'lower_one_sided_95': None,
                'eligible_profiles': [], 'eligible_profile_count': 0, 'valid_bootstrap_fraction': 0.0,
                '_bootstrap_samples': np.full(BOOTSTRAP_REPLICATES, np.nan)}
    fixed_all = np.concatenate([item[1] for item in clusters])
    retuned_all = np.concatenate([item[2] for item in clusters])
    candidate_all = np.concatenate([item[3] for item in clusters])
    gap = float(fixed_all.mean() - retuned_all.mean())
    point = float((fixed_all.mean() - candidate_all.mean()) / gap) if gap > 0 else None
    rng = np.random.default_rng(seed)
    samples = np.full(BOOTSTRAP_REPLICATES, np.nan)
    for index in range(BOOTSTRAP_REPLICATES):
        selected = rng.integers(0, len(clusters), size=len(clusters))
        fixed_parts, retuned_parts, candidate_parts = [], [], []
        for cluster_index in selected:
            _, fixed, retuned, candidate = clusters[int(cluster_index)]
            seed_indices = rng.integers(0, len(fixed), size=len(fixed))
            fixed_parts.append(fixed[seed_indices])
            retuned_parts.append(retuned[seed_indices])
            candidate_parts.append(candidate[seed_indices])
        f_mean = float(np.concatenate(fixed_parts).mean())
        r_mean = float(np.concatenate(retuned_parts).mean())
        c_mean = float(np.concatenate(candidate_parts).mean())
        denominator = f_mean - r_mean
        if denominator > 0.0:
            samples[index] = (f_mean - c_mean) / denominator
    valid = samples[np.isfinite(samples)]
    return {
        'closure': point,
        'ci95': [float(value) for value in np.quantile(valid, (0.025, 0.975))]
        if valid.size else [None, None],
        'lower_one_sided_95': float(np.quantile(valid, 0.05)) if valid.size else None,
        'eligible_profiles': [item[0] for item in clusters],
        'eligible_profile_count': len(clusters),
        'valid_bootstrap_fraction': float(valid.size / BOOTSTRAP_REPLICATES),
        'reference_gap': gap,
        '_bootstrap_samples': samples,
    }


def _h2_metrics(evaluations, groups, baseline, seed):
    families = {
        scenario: _cluster_closure(groups, scenario, evaluations, baseline, seed + index)
        for index, scenario in enumerate(ACTIVE_SCENARIOS)
    }
    points = [families[scenario]['closure'] for scenario in ACTIVE_SCENARIOS]
    lower = [families[scenario]['lower_one_sided_95'] for scenario in ACTIVE_SCENARIOS]
    median = float(np.median(points)) if all(value is not None for value in points) else None
    family_samples = np.stack([families[scenario].pop('_bootstrap_samples')
                               for scenario in ACTIVE_SCENARIOS])
    complete_samples = np.all(np.isfinite(family_samples), axis=0)
    median_samples = (np.median(family_samples[:, complete_samples], axis=0)
                      if complete_samples.any() else np.empty(0, dtype=float))
    enough_profiles = all(families[scenario]['eligible_profile_count'] >= 8
                          for scenario in ACTIVE_SCENARIOS)
    passed = bool(median is not None and median >= Q_MIN and enough_profiles
                  and all(value is not None and value > 0.0 for value in lower))
    return {
        'H2_pass': passed, 'q_min': Q_MIN,
        'minimum_eligible_profiles_per_family': 8,
        'enough_eligible_profiles_per_family': enough_profiles,
        'median_gap_closure_S1_S3': median,
        'median_gap_closure_ci95_family_stratified': (
            [float(value) for value in np.quantile(median_samples, (0.025, 0.975))]
            if median_samples.size else [None, None]),
        'median_ci_bootstrap_valid_fraction': float(median_samples.size / BOOTSTRAP_REPLICATES),
        'family_lower_one_sided_95_all_above_zero': bool(
            all(value is not None and value > 0.0 for value in lower)),
        'by_scenario': families,
        'bootstrap_method': 'paired two-level cluster bootstrap: profiles, then seeds within profile',
        'bootstrap_replicates': BOOTSTRAP_REPLICATES,
        'profile_clusters_per_family': {
            scenario: families[scenario]['eligible_profile_count'] for scenario in ACTIVE_SCENARIOS},
    }


def _imitation_dataset(train_profiles, fixed_gains, seed, log=print):
    features_all, targets_all = [], []
    hashes = {}
    clipped_actions = total_actions = 0
    for profile_index, profile in enumerate(train_profiles):
        hashes[profile['name']] = profile_fingerprint(profile)
        tuned = tune_pid_for_params(
            profile['P'], n_cand=A2_RETUNE_CANDIDATES,
            seed=A2_RETUNE_SEED + profile_index)
        tuned_gains = {key: np.asarray(getattr(tuned, key), dtype=float).tolist()
                       for key in ('kp', 'ki', 'kd')}
        for scenario_index, scenario in enumerate(TRAIN_SCENARIOS):
            seeds = [seed + profile_index * 100_000 + scenario_index * 1_000 + replicate
                     for replicate in range(A2_TRAIN_REPLICATES)]
            disturbance = np.repeat(Sc.scenario(scenario), len(seeds), axis=0)
            noise = measurement_noise(profile, seeds, T_TOTAL, N_PARAMS)
            plant = CL.simulate_batch(
                O.BASE_PRODUCT, disturbance, noise, DelayedActuator(_pid(fixed_gains)),
                P=_batch_params(profile['P'], len(seeds)))
            observations = plant.N
            base_teacher = _pid(fixed_gains)
            base_teacher.reset(len(seeds))
            residual_teacher = PIDDifferenceResidual(
                _pid(tuned_gains), local_gain_limit=RESIDUAL_LOCAL_GAIN_LIMIT,
                amplitude_limit=RESIDUAL_AMPLITUDE_LIMIT, alpha=RESIDUAL_ALPHA)
            residual_teacher.reset(len(seeds))
            for tick in range(T_TOTAL - 1):
                indices = np.maximum(np.arange(tick - WINDOW + 1, tick + 1), 0)
                window = observations[:, indices, :].transpose(0, 2, 1)
                features_all.append(((window - 0.5) * 2.0).astype(np.float32))
                residual_teacher.base_pid = deepcopy(base_teacher)
                command_correction = residual_teacher.correction(
                    observations[:, tick, :], tick, np.zeros_like(observations[:, tick, :]))
                target = command_correction / RESIDUAL_ALPHA
                clipped_actions += int(np.count_nonzero(
                    np.abs(residual_teacher.telemetry[-1]['after_local_gain'])
                    > RESIDUAL_AMPLITUDE_LIMIT))
                total_actions += int(target.size)
                targets_all.append(target.astype(np.float32))
                base_teacher.act(observations[:, tick, :], tick)
        log(f"  A2 imitation targets: {profile['name']}")
    return np.concatenate(features_all), np.concatenate(targets_all), {
        'profiles': list(hashes), 'profile_fingerprints': hashes,
        'scenarios': list(TRAIN_SCENARIOS), 'replicates_per_profile_scenario': A2_TRAIN_REPLICATES,
        'noise_seed_base': seed, 'retune_seed_base': A2_RETUNE_SEED,
        'retuned_pid_candidates_per_profile': A2_RETUNE_CANDIDATES,
        'supervised_sample_count': int(len(features_all) * A2_TRAIN_REPLICATES),
        'target_action_count': total_actions,
        'fraction_target_amplitude_clipped': float(clipped_actions / max(total_actions, 1)),
        'train_split_only': True,
    }


def _imitate(actor_critic, features, targets, device, log=print):
    x = torch.as_tensor(features, dtype=torch.float32, device=device)
    y = torch.as_tensor(targets, dtype=torch.float32, device=device)
    optimizer = torch.optim.Adam(actor_critic.actor.parameters(), lr=A2_IMITATION_LR)
    batch_size = min(A2_IMITATION_BATCH, len(x))
    history = []
    actor_critic.actor.train()
    empty = torch.zeros((batch_size, 0), dtype=torch.float32, device=device)
    for epoch in range(A2_IMITATION_EPOCHS):
        permutation = torch.randperm(len(x), device=device)
        epoch_losses = []
        for start in range(0, len(x), batch_size):
            indices = permutation[start:start + batch_size]
            xb, yb = x[indices], y[indices]
            scale, _, _ = hybrid_local_gain_scale(
                actor_critic.actor, xb, RESIDUAL_LOCAL_GAIN_LIMIT,
                RESIDUAL_AMPLITUDE_LIMIT)
            local_empty = empty if len(xb) == batch_size else torch.zeros(
                (len(xb), 0), dtype=torch.float32, device=device)
            prediction = RESIDUAL_AMPLITUDE_LIMIT * torch.tanh(
                actor_critic.actor(xb, local_empty))
            prediction = torch.clamp(prediction * scale[:, None],
                                     -RESIDUAL_AMPLITUDE_LIMIT, RESIDUAL_AMPLITUDE_LIMIT)
            loss = (((prediction - yb) / 0.02) ** 2).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_critic.actor.parameters(), 1.0)
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(epoch_losses))
        history.append({'epoch': epoch + 1, 'loss': mean_loss})
        if epoch == 0 or (epoch + 1) % 5 == 0:
            log(f'  A2 imitation epoch={epoch + 1} loss={mean_loss:.6f}')
    actor_critic.actor.eval()
    return history


def _validation_h2_screen(screen, groups, profiles):
    hashes = {profile['name']: profile_fingerprint(profile) for profile in profiles}
    if len(hashes) != 16 or len(set(hashes.values())) != 16:
        raise ValueError('A2 requires exactly 16 distinct validation profile clusters')
    summaries = {item['profile']: item for item in screen['profiles']}
    if set(hashes) != set(summaries):
        raise ValueError('frozen validation screen and A2 profile registry do not match exactly')
    return hashes, summaries


def _evaluate_control_final_once(weights_path):
    if os.path.exists(A2_HOLDOUT_REPORT):
        raise FileExistsError('refusing to repeat or overwrite the one-time A2 control/final evaluation')
    checkpoint = torch.load(weights_path, map_location='cpu', weights_only=True)
    actor = ActorCritic(checkpoint['architecture'], hybrid=True).cpu().float().eval()
    actor.load_state_dict(checkpoint['state_dict'], strict=True)
    evaluation = run_benchmark(
        splits=('control', 'final'), eval_replicates=40, calibration_episodes=1000,
        pid_candidates=128, residual_actor=actor, allow_final=True, allow_control=True)
    evaluation['a2_protocol_id'] = A2_ID
    evaluation['a2_protocol_sha256'] = checkpoint['preregistration_sha256']
    evaluation['a2_candidate_sha256'] = _sha256(weights_path)
    evaluation['a2_candidate_training_commit'] = checkpoint['git_commit']
    evaluation['a2_candidate_updates'] = checkpoint['updates']
    evaluation['a2_candidate_seed'] = checkpoint['seed']
    evaluation['holdout_open_count'] = 1
    evaluation['production_checkpoint_changed'] = False
    evaluation['cnn_training_started'] = True
    evaluation['cnn_candidate_selected_on_validation'] = True
    evaluation['control_final_opening_condition'] = 'frozen candidate passed validation H2 and local stability'
    evaluation['hybrid_residual_checkpoint'] = {
        'training_provenance_verified': False,
        'training_provenance_recorded': True,
        'path': os.path.relpath(weights_path, ROOT),
        'sha256': _sha256(weights_path),
        'training_commit': checkpoint['git_commit'],
        'protocol_sha256': checkpoint['preregistration_sha256'],
    }
    with open(A2_HOLDOUT_REPORT, 'x', encoding='utf-8') as stream:
        json.dump(evaluation, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return {'path': os.path.relpath(A2_HOLDOUT_REPORT, ROOT),
            'sha256': _sha256(A2_HOLDOUT_REPORT),
            'profile_count': len(evaluation['profile_setups']),
            'evaluation_replicates': evaluation['evaluation_replicates'],
            'splits': evaluation['splits']}


def _run_one(seed, device, protocol_sha, code_commit,
             validation_episode, groups, baseline, profiles, profile_hashes,
             fixed_gains, train_profiles, checkpoint_dir, log=print):
    torch.manual_seed(seed)
    dataset, targets, dataset_meta = _imitation_dataset(
        train_profiles, fixed_gains, A2_TRAIN_NOISE_SEED + (seed - A2_RUN_SEEDS[0]) * 100_000, log)
    trainer = PPO(ARCHITECTURE, RL_TRAIN, device, seed, log=log, hybrid=True)
    imitation_history = _imitate(trainer.ac, dataset, targets, device, log)
    trainer.ac.log_std.data.fill_(float(RL['HYBRID']['LOG_STD_INIT']))
    trainer.vf_warmup = 0
    validation_trace = []
    checkpoint_rows = []
    best = None
    for update in range(1, A2_PPO_UPDATES + 1):
        train_metrics = trainer.iterate()
        if update % A2_EVALUATION_EVERY:
            continue
        evaluation = evaluate_validation(trainer.ac, validation_episode, groups, device)
        h2 = _h2_metrics(evaluation, groups, baseline,
                         BOOTSTRAP_SEED + seed + update * 100)
        stability = analyze_hybrid_stability(trainer.ac, fixed_gains)
        validation_trace.append({
            'update': update, 'ppo_return': float(train_metrics['ret']),
            'ppo_kl': float(train_metrics['kl']), 'h2': h2,
            'stability': stability,
        })
        snapshot = {key: value.detach().cpu().clone()
                    for key, value in trainer.ac.state_dict().items()}
        checkpoint = {
            'state_dict': snapshot, 'architecture': ARCHITECTURE, 'hybrid': True,
            'a2_protocol_id': A2_ID, 'seed': seed, 'updates': update,
            'git_commit': code_commit, 'preregistration_sha256': protocol_sha,
            'validation_screen_sha256': _sha256(A2_VALIDATION_SCREEN),
            'validation_profile_fingerprints': profile_hashes,
            'config_snapshot': {'rl_hybrid': dict(RL['HYBRID']), 'ppo': dict(RL['PPO']),
                                'train': dict(RL_TRAIN), 'architecture': ARCHITECTURE},
            'training_dataset': dataset_meta, 'imitation_history': imitation_history,
            'validation': {'h2': h2, 'stability': stability},
        }
        name = f'a2_channel_cnn_seed{seed}_update{update}.pt'
        path = os.path.join(checkpoint_dir, name)
        torch.save(checkpoint, path)
        digest = _sha256(path)
        row = {'seed': seed, 'update': update, 'path': os.path.relpath(path, ROOT),
               'sha256': digest, 'h2_pass': h2['H2_pass'],
               'stability_pass': bool(stability['combined_pass']),
               'median_gap_closure': h2['median_gap_closure_S1_S3']}
        checkpoint_rows.append(row)
        if row['h2_pass'] and row['stability_pass']:
            if best is None or (row['median_gap_closure'] or -np.inf) > (
                    best['median_gap_closure'] or -np.inf):
                best = row
        log(f"  A2 seed={seed} update={update} H2={h2['H2_pass']} "
            f"median_gap={h2['median_gap_closure_S1_S3']} stability={stability['combined_pass']}")
    return {
        'seed': seed, 'imitation': dataset_meta,
        'imitation_loss_by_epoch': imitation_history,
        'validation_by_update': validation_trace,
        'checkpoints': checkpoint_rows, 'selected_checkpoint': best,
        'fixed_budget_completed': len(validation_trace) == A2_PPO_UPDATES // A2_EVALUATION_EVERY,
        'best_validation_candidate': best,
    }


def train_a2(expected_commit=None, output_report=A2_REPORT,
             checkpoint_dir=A2_CHECKPOINT_DIR, selected_weights=A2_SELECTED_WEIGHTS,
             log=print):
    if (os.path.exists(output_report) or os.path.exists(checkpoint_dir)
            or os.path.exists(selected_weights) or os.path.exists(A2_HOLDOUT_REPORT)):
        raise FileExistsError('refusing to overwrite an A2 report, checkpoint directory, or selected candidate')
    protocol, screen, code_commit, protocol_commit = _load_frozen_protocol(expected_commit)
    protocol_sha = hashlib.sha256(protocol.encode('utf-8')).hexdigest()
    if not os.path.isfile(A2_PRIOR_ATTEMPT_REPORT):
        raise FileNotFoundError('A2.1 requires the preserved first-attempt failure record')
    with open(A2_PRIOR_ATTEMPT_REPORT, encoding='utf-8') as stream:
        prior_attempt = json.load(stream)
    if (prior_attempt.get('seed') != A2_CONSUMED_RUN_SEEDS[0]
            or prior_attempt.get('ppo_updates_completed') != 0
            or prior_attempt.get('checkpoint_created') is not False):
        raise ValueError('A2.1 prior-attempt record does not match the consumed run')
    fixed_gains, _ = _load_base_pid()
    validation_episode, groups, baseline, profiles, profile_hashes = _frozen_validation_groups(screen)
    profile_hashes, screen_summaries = _validation_h2_screen(screen, groups, profiles)
    if any(screen_summaries[name].get('split') != 'validation' for name in screen_summaries):
        raise ValueError('A2 screen must contain only validation profiles')
    train_profiles = list(stage4_profile_registry()['train'].values())
    if any(profile['split'] != 'train' for profile in train_profiles):
        raise ValueError('A2 imitation may only use train profiles')

    hw.configure_torch_threads()
    _configure_a2()
    device = torch.device(hw.pick_device())
    os.makedirs(os.path.dirname(os.path.abspath(output_report)), exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=False)
    attempts = []
    for seed in A2_RUN_SEEDS[:RUNS_MAX]:
        attempts.append(_run_one(
            seed, device, protocol_sha, code_commit,
            validation_episode, groups, baseline, profiles,
            profile_hashes, fixed_gains, train_profiles, checkpoint_dir, log))
    valid = [item['best_validation_candidate'] for item in attempts
             if item['best_validation_candidate'] is not None]
    selected = (max(valid, key=lambda row: row['median_gap_closure'] or -np.inf)
                if valid else None)
    if selected is not None:
        source = os.path.join(ROOT, selected['path'])
        with open(source, 'rb') as stream:
            checkpoint_bytes = stream.read()
        with open(selected_weights, 'xb') as stream:
            stream.write(checkpoint_bytes)
        selected['selected_weights_path'] = os.path.relpath(selected_weights, ROOT)
        selected['selected_weights_sha256'] = _sha256(selected_weights)
        holdout_result = _evaluate_control_final_once(selected_weights)
    else:
        holdout_result = None

    report = {
        'study': 'A2 oracle-imitation plus PPO; validation-only checkpoint selection',
        'protocol_id': A2_ID, 'protocol_sha256': protocol_sha,
        'preregistration_status': 'authored before training; supervisor confirmation pending',
        'code_commit': code_commit, 'protocol_commit': protocol_commit,
        'git_commit': protocol_commit, 'created_local_date': date.today().isoformat(),
        'device': str(device), 'cuda_available': bool(torch.cuda.is_available()),
        'cnn_training_performed': True, 'protocol_total_run_limit': 2,
        'prior_consumed_run_seeds': list(A2_CONSUMED_RUN_SEEDS),
        'runs_budget_remaining': RUNS_MAX,
        'runs_completed_this_amendment': len(attempts),
        'runs_completed_total': len(A2_CONSUMED_RUN_SEEDS) + len(attempts),
        'prior_attempt_report_sha256': _sha256(A2_PRIOR_ATTEMPT_REPORT),
        'prior_attempt': prior_attempt,
        'updates_per_run': A2_PPO_UPDATES,
        'validation_every_updates': A2_EVALUATION_EVERY,
        'validation_replicates_per_profile_scenario': A2_VALIDATION_REPLICATES,
        'validation_profile_count': len(profiles),
        'validation_profile_fingerprints': profile_hashes,
        'validation_seed_screen_sha256': _sha256(A2_VALIDATION_SCREEN),
        'training_split_profiles': {profile['name']: profile_fingerprint(profile)
                                    for profile in train_profiles},
        'training_noise_seed_base': A2_TRAIN_NOISE_SEED,
        'production_checkpoint_changed': False,
        'control_profiles_evaluated': holdout_result is not None,
        'final_profiles_evaluated': holdout_result is not None,
        'control_final_report': holdout_result,
        'all_training_records_use_train_profiles': True,
        'all_checkpoint_selection_uses_validation_only': True,
        'a2_h2_passed_on_validation': selected is not None,
        'selected_checkpoint': selected,
        'attempts': attempts,
        'next_action': ('review the one-time control/final report; do not retune on holdouts'
                        if selected is not None else
                        'negative H2 outcome; do not open control/final'),
        'source_sha256': {
            relative: _sha256(os.path.join(ROOT, relative)) for relative in (
                'tools/train_stage4_residual_a2.py', 'rl_core_ode.py', 'rl_env.py',
                'tools/stage4_hybrid_stability.py', 'tools/train_stage4_residual.py',
                'tools/scalability_profiles.py', 'tools/screen_stage4_baselines.py')},
    }
    with open(output_report, 'w', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight', action='store_true',
                      help='validate only the frozen 40-seed PID screen; never train or open holdouts')
    mode.add_argument('--expected-commit',
                        help='must match the current A2 protocol commit; its parent is the frozen code commit')
    parser.add_argument('--output-report', default=A2_REPORT)
    parser.add_argument('--checkpoint-dir', default=A2_CHECKPOINT_DIR)
    parser.add_argument('--selected-weights', default=A2_SELECTED_WEIGHTS)
    args = parser.parse_args()
    if args.preflight:
        result = preflight_a2_validation_screen()
        print(f"profiles={result['profile_count']}; groups={result['groups']}; "
              f"episodes={result['validation_episodes']}; baseline_records={result['baseline_records']}; "
              'cnn_loaded=False; holdouts=False')
        return 0
    report = train_a2(args.expected_commit, args.output_report,
                      args.checkpoint_dir, args.selected_weights)
    print(f"runs={report['runs_completed']}; validation_H2={report['a2_h2_passed_on_validation']}; "
          f"control=False; final=False; production_checkpoint_changed=False")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())