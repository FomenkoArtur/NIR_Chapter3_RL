"""Audit the frozen A3 residual pipeline without training or opening holdouts."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import sys
import time
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import hw

hw.prepare()

import numpy as np
import torch
import ode_scenarios as Sc
from config import N_PARAMS, T_TOTAL, WINDOW
from rl_core_ode import ActorCritic, hybrid_local_gain_scale
from rl_env import RLEnv, _episode, _cat_eps, to_device
from tools import train_stage4_residual_a2 as a2
from tools.diagnose_stage4_h2 import PIDDifferenceResidual
from tools.scalability_profiles import measurement_noise
from tools.screen_stage4_baselines import (
    _batch_params,
    _load_base_pid,
    _metrics_batch,
    _pid,
    _response_mask,
)
from tools.train_stage4_residual import _slice_episode

A3_ID = 'A3_RESUMABLE_SUPERVISED_RESIDUAL'
A3_SEED = 9_200_003
A3_TRAIN_NOISE_SEED = 63_300_000

A3_RESUME = os.path.join(ROOT, 'checkpoints', 'stage4_a3_attempt1', 'latest_resume.pt')
A3_REPORT = os.path.join(ROOT, 'diagnostics', 'stage4_a3_training_result.json')
A3_HOLDOUT_MARKER = os.path.join(ROOT, 'diagnostics', 'stage4_a3_holdout_opened.json')
A2_SCREEN = a2.A2_VALIDATION_SCREEN
AUDIT_REPORT = os.path.join(ROOT, 'diagnostics', 'stage4_a3_audit.json')
AUDIT_DOC = os.path.join(ROOT, 'docs', 'STAGE4_A3_AUDIT.md')
SIGN_REPORT = os.path.join(ROOT, 'diagnostics', 'stage4_a3_sign_sweep.json')
SIGN_DOC = os.path.join(ROOT, 'docs', 'STAGE4_A3_SIGN_SWEEP.md')
ORACLE_CAP_REFERENCE = 0.8365
ORACLE_CAP_CI = (0.7885, 0.9587)
ORACLE_SMALL_GAIN_REFERENCE = 0.5
ORACLE_SMALL_GAIN_OBSERVED = 391.8759
SCALES = (-1.0, -0.3, -0.1, 0.1, 0.3, 1.0)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items() if not str(key).startswith('_')}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f'not JSON serializable: {type(value).__name__}')


def residual_action_from_command_correction(command_correction, alpha):
    """Convert command-space Δu to the residual action expected by RLEnv.step."""
    correction = np.asarray(command_correction, dtype=float)
    if not np.isfinite(alpha) or alpha <= 0.0:
        raise ValueError('alpha must be finite and positive')
    if not np.isfinite(correction).all():
        raise ValueError('command correction must be finite')
    return correction / float(alpha)


def regression_summary(prediction, target):
    prediction = np.asarray(prediction, dtype=float)
    target = np.asarray(target, dtype=float)
    if prediction.shape != target.shape or prediction.ndim != 2 or prediction.shape[1] != N_PARAMS:
        raise ValueError(f'prediction and target must both have shape (n, {N_PARAMS})')
    if prediction.size == 0 or not np.isfinite(prediction).all() or not np.isfinite(target).all():
        raise ValueError('regression arrays must be non-empty and finite')
    residual = prediction - target
    centered = target - target.mean(axis=0, keepdims=True)
    ss_res = np.square(residual).sum(axis=0)
    ss_tot = np.square(centered).sum(axis=0)
    per_channel_r2 = np.where(ss_tot > 1e-15, 1.0 - ss_res / np.maximum(ss_tot, 1e-15), np.nan)
    total_ss_res, total_ss_tot = float(ss_res.sum()), float(ss_tot.sum())
    return {
        'sample_count': int(len(target)),
        'pooled_r2': (1.0 - total_ss_res / total_ss_tot) if total_ss_tot > 1e-15 else None,
        'per_channel_r2': [None if not np.isfinite(item) else float(item) for item in per_channel_r2],
        'rmse': float(np.sqrt(np.mean(np.square(residual)))),
        'mae': float(np.mean(np.abs(residual))),
        'rmse_by_channel': np.sqrt(np.mean(np.square(residual), axis=0)).tolist(),
        'mae_by_channel': np.mean(np.abs(residual), axis=0).tolist(),
        'target_rms': float(np.sqrt(np.mean(np.square(target)))),
        'prediction_rms': float(np.sqrt(np.mean(np.square(prediction)))),
    }


def gap_closure(fixed_iae, retuned_iae, candidate_iae):
    fixed = np.asarray(fixed_iae, dtype=float)
    retuned = np.asarray(retuned_iae, dtype=float)
    candidate = np.asarray(candidate_iae, dtype=float)
    if fixed.shape != retuned.shape or fixed.shape != candidate.shape or fixed.ndim != 1:
        raise ValueError('IAE arrays must be paired one-dimensional arrays of equal length')
    if not all(np.isfinite(values).all() for values in (fixed, retuned, candidate)):
        raise ValueError('IAE arrays must be finite')
    denominator = float(fixed.mean() - retuned.mean())
    return {
        'episodes': int(len(fixed)),
        'fixed_iae_mean': float(fixed.mean()),
        'retuned_iae_mean': float(retuned.mean()),
        'candidate_iae_mean': float(candidate.mean()),
        'reference_gap': denominator,
        'closure_ratio_of_means': (float((fixed.mean() - candidate.mean()) / denominator)
                                   if denominator > 1e-12 else None),
        'eligible_gap': bool(denominator > 1e-12),
    }


def scaled_limited_residual(residual, local_norm, output_scale,
                           local_gain_limit, amplitude_limit):
    if (not np.isfinite(output_scale)
            or not np.isfinite(local_gain_limit) or local_gain_limit <= 0.0
            or not np.isfinite(amplitude_limit) or amplitude_limit <= 0.0):
        raise ValueError('output scale must be finite and both limits must be positive')
    factor = torch.as_tensor(output_scale, dtype=residual.dtype, device=residual.device)
    gain = torch.clamp(local_gain_limit /
                       (local_norm * factor.abs()).clamp_min(1e-12), max=1.0)
    return torch.clamp(residual * factor * gain[:, None], -amplitude_limit, amplitude_limit)


def _window_from_n(observations, tick, device):
    indices = np.maximum(np.arange(tick - WINDOW + 1, tick + 1), 0)
    window = (observations[:, indices, :].transpose(0, 2, 1) - 0.5) * 2.0
    return torch.as_tensor(np.ascontiguousarray(window), dtype=torch.float32, device=device)


def _repeat_episode(episode, count):
    result = episode
    for _ in range(count - 1):
        result = _cat_eps(result, episode)
    return result


def _load_a3_actor(device):
    for required in (A3_RESUME, A3_REPORT, A2_SCREEN):
        if not os.path.isfile(required):
            raise FileNotFoundError(required)
    if os.path.exists(A3_HOLDOUT_MARKER):
        raise RuntimeError('A3 holdout marker exists; this audit refuses to inspect further data')
    with open(A3_REPORT, encoding='utf-8') as stream:
        report = json.load(stream)
    if report.get('control_final_opened') is not False:
        raise RuntimeError('A3 report does not certify that control/final remained closed')
    checkpoint = torch.load(A3_RESUME, map_location='cpu', weights_only=False)
    if (checkpoint.get('format') != 'stage4-a3-resume-v1'
            or checkpoint.get('protocol_id') != A3_ID
            or checkpoint.get('completed_epoch') != a2.A2_IMITATION_EPOCHS):
        raise ValueError('resume checkpoint is not the completed A3 attempt-1 supervised state')
    if checkpoint.get('attempt') != 1 or checkpoint.get('seed') != A3_SEED:
        raise ValueError('A3 resume checkpoint seed/attempt differs from the recorded attempt')
    actor = ActorCritic(a2.ARCHITECTURE, hybrid=True).to(device).eval()
    actor.load_state_dict(checkpoint['actor_critic'], strict=True)
    return actor, checkpoint, report


class ZeroResidualPolicy:
    hybrid = True

    def reset(self, _env):
        pass

    def act(self, env):
        return torch.zeros((env.B, N_PARAMS), dtype=env.dt, device=env.dev)


class ScaledActorPolicy:
    hybrid = True

    def __init__(self, actor, scales, holdout_observations=None):
        self.actor = actor.eval()
        self.scales = np.asarray(scales, dtype=float)
        self.holdout_observations = holdout_observations
        self.holdout_prediction = None
        if self.scales.ndim != 1 or not np.isfinite(self.scales).all():
            raise ValueError('scales must be finite')

    def reset(self, env):
        if env.B % len(self.scales):
            raise ValueError('environment batch must contain equally sized scale groups')
        self.base_batch = env.B // len(self.scales)
        if self.holdout_observations is not None and len(self.holdout_observations) != self.base_batch:
            raise ValueError('held-out observations must match one scale group')
        if self.holdout_observations is not None:
            self.holdout_prediction = np.zeros_like(self.holdout_observations, dtype=np.float32)

    def act(self, env):
        features = env.window()
        batch, device = self.base_batch, env.dev
        joined = features
        if self.holdout_observations is not None:
            joined = torch.cat((features, _window_from_n(self.holdout_observations, env.t, device)), dim=0)
        _, local_norm, residual = hybrid_local_gain_scale(
            self.actor.actor, joined, a2.RESIDUAL_LOCAL_GAIN_LIMIT,
            a2.RESIDUAL_AMPLITUDE_LIMIT)
        policy_parts = []
        for index, output_scale in enumerate(self.scales):
            start, stop = index * batch, (index + 1) * batch
            policy_parts.append(scaled_limited_residual(
                residual[start:stop], local_norm[start:stop], float(output_scale),
                a2.RESIDUAL_LOCAL_GAIN_LIMIT, a2.RESIDUAL_AMPLITUDE_LIMIT))
        if self.holdout_observations is not None:
            holdout_start = env.B
            holdout = scaled_limited_residual(
                residual[holdout_start:], local_norm[holdout_start:], 1.0,
                a2.RESIDUAL_LOCAL_GAIN_LIMIT, a2.RESIDUAL_AMPLITUDE_LIMIT)
            self.holdout_prediction[:, env.t] = holdout.detach().cpu().numpy()
        return torch.cat(policy_parts, dim=0).to(env.dt)


class OracleResidualPolicy:
    hybrid = True

    def __init__(self, fixed_gains, retuned_gains):
        self.fixed_gains = fixed_gains
        self.retuned_gains = retuned_gains

    def reset(self, env):
        self.base_pid = _pid(self.fixed_gains)
        self.base_pid.reset(env.B)
        self.oracle = PIDDifferenceResidual(
            _pid(self.retuned_gains), alpha=a2.RESIDUAL_ALPHA,
            local_gain_limit=a2.RESIDUAL_LOCAL_GAIN_LIMIT,
            amplitude_limit=a2.RESIDUAL_AMPLITUDE_LIMIT)
        self.oracle.reset(env.B)
        self.oracle.base_pid = self.base_pid

    def act(self, env):
        observations = env.N[:, env.t].detach().cpu().numpy()
        correction = self.oracle.correction(observations, env.t, self.base_pid.u)
        self.base_pid.act(observations, env.t)
        raw_residual = residual_action_from_command_correction(correction, a2.RESIDUAL_ALPHA)
        return torch.as_tensor(raw_residual, dtype=env.dt, device=env.dev)


def _run_hybrid(episode, policy, device, base_gains=None):
    env = RLEnv(device, reward=False, hybrid=True)
    env.reset(to_device(episode, device))
    if base_gains is not None:
        for name in ('kp', 'ki', 'kd'):
            setattr(env.base_pid, name, torch.as_tensor(base_gains[name], dtype=env.dt, device=device))
    policy.reset(env)
    commands = np.zeros((env.B, T_TOTAL, N_PARAMS), dtype=float)
    with torch.no_grad():
        for tick in range(T_TOTAL):
            action = policy.act(env)
            env.step(action)
            commands[:, tick] = env.u_last.detach().cpu().numpy()
    return {
        'N': env.N.detach().cpu().numpy(),
        'Y_TRUE': env.pb.Y_TRUE.detach().cpu().numpy(),
        'U': commands,
    }


def _metrics(group, run):
    env = SimpleNamespace(B=len(run['U']), Y_TRUE=run['Y_TRUE'], U=run['U'])
    return _metrics_batch(group['profile'], group['scenario'], env, group['response'])


def _store_group_results(target, group, metrics):
    key = (group['profile']['name'], group['scenario'])
    target[key] = metrics


def _validation_baseline(episode, groups, baseline, device, max_groups=None):
    observed, metrics, parity = {}, {}, []
    chosen = groups if max_groups is None else groups[:max_groups]
    for index, group in enumerate(chosen):
        part = _slice_episode(episode, int(group['start']), int(group['stop']))
        run = _run_hybrid(part, ZeroResidualPolicy(), device)
        values = _metrics(group, run)
        _store_group_results(metrics, group, values)
        observed[(group['profile']['name'], group['scenario'])] = run['N']
        if max_groups is None:
            for replicate, seed in enumerate(group['seeds']):
                expected = baseline[(group['profile']['name'], group['scenario'], replicate,
                                     int(seed), 'pid_shaft_fixed')]
                for metric in ('IAE', 'static', 'Ts', 'OS', 'FA', 'max_u'):
                    delta = abs(float(values[metric][replicate]) - float(expected[metric]))
                    scale = max(1.0, abs(float(expected[metric])))
                    parity.append({'profile': group['profile']['name'], 'scenario': group['scenario'],
                                   'seed': int(seed), 'metric': metric, 'absolute_error': delta,
                                   'relative_error': delta / scale})
        if (index + 1) % 8 == 0:
            print(f'fixed PID baseline groups: {index + 1}/{len(chosen)}', flush=True)
    return observed, metrics, parity


def _validation_targets_and_actor(episode, groups, observed, retuned_by_profile,
                                  actor, device, scales, fixed_gains, max_groups=None):
    evaluations = {scale: {} for scale in scales}
    predictions, targets = [], []
    selected = groups if max_groups is None else groups[:max_groups]
    for index, group in enumerate(selected):
        key = (group['profile']['name'], group['scenario'])
        baseline_n = observed[key]
        part = _slice_episode(episode, int(group['start']), int(group['stop']))
        repeated = _repeat_episode(part, len(scales))
        policy = ScaledActorPolicy(actor, scales, baseline_n)
        run = _run_hybrid(repeated, policy, device)
        batch = len(baseline_n)
        for scale_index, output_scale in enumerate(scales):
            sl = slice(scale_index * batch, (scale_index + 1) * batch)
            metrics = _metrics(group, {'Y_TRUE': run['Y_TRUE'][sl], 'U': run['U'][sl]})
            _store_group_results(evaluations[output_scale], group, metrics)
        predictions.append(policy.holdout_prediction.reshape(-1, N_PARAMS))
        targets.append(_oracle_labels(baseline_n, fixed_gains,
                                      retuned_by_profile[group['profile']['name']], device))
        if (index + 1) % 8 == 0:
            print(f'actor scale sweep groups: {index + 1}/{len(selected)}', flush=True)
    pred = np.concatenate(predictions) if predictions else np.empty((0, N_PARAMS))
    target = np.concatenate(targets) if targets else np.empty((0, N_PARAMS))
    return evaluations, regression_summary(pred, target), pred, target


def _oracle_labels(observations, fixed_gains, retuned_gains, device):
    del device
    base = _pid(fixed_gains)
    base.reset(len(observations))
    oracle = PIDDifferenceResidual(
        _pid(retuned_gains), alpha=a2.RESIDUAL_ALPHA,
        local_gain_limit=a2.RESIDUAL_LOCAL_GAIN_LIMIT,
        amplitude_limit=a2.RESIDUAL_AMPLITUDE_LIMIT)
    oracle.reset(len(observations))
    oracle.base_pid = base
    labels = np.zeros((len(observations), T_TOTAL, N_PARAMS), dtype=float)
    for tick in range(T_TOTAL):
        command_correction = oracle.correction(observations[:, tick], tick, base.u)
        labels[:, tick] = residual_action_from_command_correction(command_correction, a2.RESIDUAL_ALPHA)
        base.act(observations[:, tick], tick)
    return labels.transpose(0, 1, 2).reshape(-1, N_PARAMS)


def _validation_oracle(episode, groups, retuned_by_profile, fixed_gains, device, max_groups=None):
    evaluations = {}
    selected = groups if max_groups is None else groups[:max_groups]
    for index, group in enumerate(selected):
        part = _slice_episode(episode, int(group['start']), int(group['stop']))
        policy = OracleResidualPolicy(fixed_gains, retuned_by_profile[group['profile']['name']])
        run = _run_hybrid(part, policy, device)
        _store_group_results(evaluations, group, _metrics(group, run))
        if (index + 1) % 8 == 0:
            print(f'oracle validation groups: {index + 1}/{len(selected)}', flush=True)
    return evaluations


def _validation_seed_subset(episode, groups, baseline, replicates):
    if not 1 <= replicates <= 40:
        raise ValueError('sign-sweep replicate count must be between 1 and the frozen 40')
    parts, subset_groups, subset_baseline = [], [], {}
    offset = 0
    for group in groups:
        part = _slice_episode(episode, int(group['start']), int(group['start']) + replicates)
        parts.append(part)
        selected = {**group, 'start': offset, 'stop': offset + replicates,
                    'seeds': list(group['seeds'][:replicates])}
        subset_groups.append(selected)
        for replicate, seed in enumerate(selected['seeds']):
            for controller in ('pid_shaft_fixed', 'pid_profile_retuned'):
                subset_baseline[(group['profile']['name'], group['scenario'], replicate,
                                 int(seed), controller)] = baseline[(
                                     group['profile']['name'], group['scenario'], replicate,
                                     int(seed), controller)]
        offset += replicates
    combined = parts[0]
    for part in parts[1:]:
        combined = _cat_eps(combined, part)
    return combined, subset_groups, subset_baseline


def run_sign_sweep(device, replicates=2):
    a2._configure_a2()
    with open(A2_SCREEN, encoding='utf-8') as stream:
        screen = json.load(stream)
    episode, groups, baseline, profiles, fingerprints = a2._frozen_validation_groups(screen)
    if len(groups) != 64 or len(profiles) != 16:
        raise ValueError('sign diagnostic must use the frozen validation profile/situation design')
    if os.path.exists(A3_HOLDOUT_MARKER):
        raise RuntimeError('A3 holdout marker is present; refusing sign diagnostic')
    actor, checkpoint, report = _load_a3_actor(device)
    subset, subset_groups, subset_baseline = _validation_seed_subset(
        episode, groups, baseline, replicates)
    signed_scales = (-1.0, -0.3, -0.1, 0.1, 0.3, 1.0)
    evaluations = {scale: {} for scale in signed_scales}
    start = time.perf_counter()
    for index, group in enumerate(subset_groups):
        part = _slice_episode(subset, int(group['start']), int(group['stop']))
        repeated = _repeat_episode(part, len(evaluations))
        run = _run_hybrid(repeated, ScaledActorPolicy(actor, tuple(evaluations)), device)
        batch = int(group['stop']) - int(group['start'])
        for scale_index, scale in enumerate(evaluations):
            selected = slice(scale_index * batch, (scale_index + 1) * batch)
            metrics = _metrics(group, {'Y_TRUE': run['Y_TRUE'][selected], 'U': run['U'][selected]})
            _store_group_results(evaluations[scale], group, metrics)
        if (index + 1) % 8 == 0:
            print(f'signed-scale validation groups: {index + 1}/{len(subset_groups)}', flush=True)
    summaries = {str(scale): _short_h2(value, subset_groups, subset_baseline,
                                       64_200_000 + int((scale + 1.0) * 10_000))
                 for scale, value in evaluations.items()}
    with open(AUDIT_REPORT, encoding='utf-8') as stream:
        full_audit = json.load(stream)
    return {
        'study': 'A3 residual sign diagnostic; frozen validation subset only',
        'a3_status': report.get('a3_status'), 'checkpoint_seed': checkpoint['seed'],
        'checkpoint_epoch': checkpoint['completed_epoch'],
        'control_final_opened': False, 'training_started': False,
        'subset': {'profiles': len(profiles), 'scenario_groups': len(subset_groups),
                   'replicates_per_profile_scenario': replicates,
                   'episodes': int(subset['D'].shape[0]),
                   'seed_rule': 'first fixed seeds of each frozen validation profile/scenario screen',
                   'profile_fingerprints': fingerprints},
        'signed_scale_validation_h2': summaries,
        'positive_scale_full_validation_h2': {
            key: value for key, value in full_audit['actor_scale_sweep_validation'].items()
            if float(key) > 0.0
        },
        'elapsed_seconds': time.perf_counter() - start,
        'interpretation': 'Diagnostic paired subset only: -0.1 has a slightly better point estimate than +0.1 on these two seeds, but every scale fails H2 and the difference is not confirmatory. Larger negative scales are worse. These results do not establish a sign bug or justify checkpoint selection.',
    }


def _train_suite(train_profiles):
    parts, groups, retuned = [], [], {}
    fixed_gains, _ = _load_base_pid()
    offset = 0
    scenarios = ('S1', 'S2', 'S3', 'S4')
    for profile_index, profile in enumerate(train_profiles):
        retuned_pid = a2.tune_pid_for_params(
            profile['P'], n_cand=a2.A2_RETUNE_CANDIDATES,
            seed=a2.A2_RETUNE_SEED + profile_index)
        retuned[profile['name']] = {name: np.asarray(getattr(retuned_pid, name), dtype=float)
                                    for name in ('kp', 'ki', 'kd')}
        for scenario_index, scenario in enumerate(scenarios):
            seeds = [A3_TRAIN_NOISE_SEED + profile_index * 100_000
                     + scenario_index * 1_000 + repeat for repeat in range(6)]
            disturbance_one = Sc.scenario(scenario)
            disturbance = np.repeat(disturbance_one, len(seeds), axis=0)
            params = _batch_params(profile['P'], len(seeds))
            noise = measurement_noise(profile, seeds, T_TOTAL, N_PARAMS)
            response = _response_mask(profile, disturbance_one)
            part = _episode(params, disturbance,
                            np.broadcast_to(response, (len(seeds), N_PARAMS)).copy(),
                            noise, np.ones(len(seeds)),
                            [f'{profile["name"]}:{scenario}'] * len(seeds))
            parts.append(part)
            groups.append({'profile': profile, 'scenario': scenario, 'seeds': seeds,
                           'response': response, 'start': offset, 'stop': offset + len(seeds)})
            offset += len(seeds)
    combined = parts[0]
    for part in parts[1:]:
        combined = _cat_eps(combined, part)
    return combined, groups, retuned, fixed_gains


def _train_closed_loop(actor, device, max_groups=None):
    profiles = list(a2.stage4_profile_registry()['train'].values())
    if len(profiles) != 8:
        raise ValueError('A3 train split must contain eight fixed profiles')
    episode, groups, retuned, fixed_gains = _train_suite(profiles)
    selected = groups if max_groups is None else groups[:max_groups]
    fixed_by_key, retuned_by_key, actor_by_key = {}, {}, {}
    for index, group in enumerate(selected):
        part = _slice_episode(episode, int(group['start']), int(group['stop']))
        fixed_run = _run_hybrid(part, ZeroResidualPolicy(), device)
        retuned_run = _run_hybrid(part, ZeroResidualPolicy(), device,
                                  base_gains=retuned[group['profile']['name']])
        actor_run = _run_hybrid(part, ScaledActorPolicy(actor, (1.0,)), device)
        fixed_by_key[(group['profile']['name'], group['scenario'])] = _metrics(group, fixed_run)['IAE']
        retuned_by_key[(group['profile']['name'], group['scenario'])] = _metrics(group, retuned_run)['IAE']
        actor_by_key[(group['profile']['name'], group['scenario'])] = _metrics(group, actor_run)['IAE']
        if (index + 1) % 8 == 0:
            print(f'train closed-loop groups: {index + 1}/{len(selected)}', flush=True)
    result = {}
    for scenario in ('S1', 'S2', 'S3'):
        fixed_parts, retuned_parts, actor_parts = [], [], []
        for profile in profiles:
            key = (profile['name'], scenario)
            if key not in fixed_by_key:
                continue
            fixed_parts.append(fixed_by_key[key])
            retuned_parts.append(retuned_by_key[key])
            actor_parts.append(actor_by_key[key])
        if fixed_parts:
            result[scenario] = gap_closure(np.concatenate(fixed_parts),
                                           np.concatenate(retuned_parts),
                                           np.concatenate(actor_parts))
    return result


def _short_h2(evaluations, groups, baseline, seed):
    result = a2._h2_metrics(evaluations, groups, baseline, seed)
    return {
        'H2_pass': bool(result.get('H2_pass', False)),
        'median_gap_closure_S1_S3': result.get('median_gap_closure_S1_S3'),
        'gap_closure_by_family': result.get('by_scenario'),
        'eligible_profiles_by_family': result.get('profile_clusters_per_family'),
    }


def run_smoke(device):
    a2._configure_a2()
    with open(A2_SCREEN, encoding='utf-8') as stream:
        screen = json.load(stream)
    episode, groups, _, _, _ = a2._frozen_validation_groups(screen)
    actor, checkpoint, a3_report = _load_a3_actor(device)
    fixed_gains, _ = _load_base_pid()
    group = groups[0]
    part = _slice_episode(episode, int(group['start']), int(group['start']) + 2)
    base = _run_hybrid(part, ZeroResidualPolicy(), device)
    retuned_gains = _retuned_gains(A2_SCREEN, group['profile']['name'])
    oracle = _run_hybrid(part, OracleResidualPolicy(fixed_gains, retuned_gains), device)
    repeated = _repeat_episode(part, len(SCALES))
    scaled_policy = ScaledActorPolicy(actor, SCALES, base['N'])
    actor_run = _run_hybrid(repeated, scaled_policy, device)
    labels = _oracle_labels(base['N'], fixed_gains, retuned_gains, device)
    predictions = scaled_policy.holdout_prediction.reshape(-1, N_PARAMS)
    regression = regression_summary(predictions, labels)
    finite = all(np.isfinite(values).all() for values in
                 (base['N'], oracle['U'], actor_run['Y_TRUE']))
    return {'smoke_only': True, 'training_started': False, 'holdouts_opened': False,
            'groups': 1, 'episodes_per_scale': 2, 'oracle_finite': finite,
            'offline_regression_windows': regression['sample_count'],
            'offline_regression_r2': regression['pooled_r2'],
            'checkpoint_epoch': checkpoint['completed_epoch'],
            'a3_status': a3_report.get('a3_status')}


def _retuned_gains(screen_path, profile_name):
    with open(screen_path, encoding='utf-8') as stream:
        screen = json.load(stream)
    for item in screen['profiles']:
        if item['profile'] == profile_name:
            return {key: np.asarray(value, dtype=float)
                    for key, value in item['retuned_pid_gains'].items()}
    raise KeyError(f'retuned PID gains not found for {profile_name}')


def _run_full(device):
    a2._configure_a2()
    hw.configure_torch_threads()
    with open(A2_SCREEN, encoding='utf-8') as stream:
        screen = json.load(stream)
    episode, groups, baseline, profiles, fingerprints = a2._frozen_validation_groups(screen)
    if len(groups) != 64 or len(profiles) != 16 or episode['D'].shape[0] != 2560:
        raise ValueError('frozen validation must remain the preregistered 16 × 4 × 40 split')
    if os.path.exists(A3_HOLDOUT_MARKER):
        raise RuntimeError('control/final holdout marker is present; refusing A3 audit')
    actor, checkpoint, a3_report = _load_a3_actor(device)
    fixed_gains, fixed_path = _load_base_pid()
    retuned_by_profile = {item['profile']: {
        key: np.asarray(value, dtype=float) for key, value in item['retuned_pid_gains'].items()
    } for item in screen['profiles']}
    start = time.perf_counter()

    fixed_observations, fixed_metrics, parity = _validation_baseline(
        episode, groups, baseline, device)
    parity_max = max((item['relative_error'] for item in parity), default=0.0)
    print(f'fixed PID parity: max relative error={parity_max:.6g}', flush=True)

    actor_evaluations, regression, prediction, target = _validation_targets_and_actor(
        episode, groups, fixed_observations, retuned_by_profile, actor, device,
        SCALES, fixed_gains)
    del prediction, target
    actor_h2 = {scale: _short_h2(values, groups, baseline, 64_000_000 + int(scale * 10_000))
                for scale, values in actor_evaluations.items()}
    oracle_evaluations = _validation_oracle(episode, groups, retuned_by_profile,
                                             fixed_gains, device)
    oracle_h2 = _short_h2(oracle_evaluations, groups, baseline, 64_100_000)

    stored_h2 = checkpoint['validation_summary']['h2']
    stored_scale1 = stored_h2.get('median_gap_closure_S1_S3')
    reproduced_scale1 = actor_h2[1.0].get('median_gap_closure_S1_S3')
    oracle_closure = oracle_h2.get('median_gap_closure_S1_S3')
    scale1_delta = (abs(float(stored_scale1) - float(reproduced_scale1))
                    if stored_scale1 is not None and reproduced_scale1 is not None else None)
    oracle_in_cap_ci = (oracle_closure is not None
                        and ORACLE_CAP_CI[0] <= float(oracle_closure) <= ORACLE_CAP_CI[1])
    baseline_parity_pass = parity_max <= 1e-5
    scale1_reproduction_pass = scale1_delta is not None and scale1_delta <= 1e-5
    oracle_pipeline_pass = bool(oracle_in_cap_ci)

    train_closure = _train_closed_loop(actor, device)
    audit = {
        'study': 'A3 pipeline audit; no training and no holdout access',
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'device': str(device), 'cuda_available': bool(torch.cuda.is_available()),
        'training_started': False, 'control_final_opened': False,
        'validation_design': {'profiles': len(profiles), 'groups': len(groups),
                              'replicates_per_profile_scenario': 40,
                              'episodes': int(episode['D'].shape[0]),
                              'profile_fingerprints': fingerprints},
        'provenance': {
            'a3_status': a3_report.get('a3_status'),
            'a3_attempt': checkpoint.get('attempt'), 'a3_seed': checkpoint.get('seed'),
            'a3_completed_epoch': checkpoint.get('completed_epoch'),
            'resume_sha256': _sha256(A3_RESUME), 'validation_screen_sha256': _sha256(A2_SCREEN),
            'fixed_pid_path': os.path.relpath(fixed_path, ROOT),
            'fixed_pid_sha256': _sha256(fixed_path),
        },
        'pipeline_checks': {
            'fixed_pid_reproduces_frozen_validation_metrics': baseline_parity_pass,
            'fixed_pid_max_relative_metric_error': parity_max,
            'actor_scale_1_reproduces_frozen_a3_h2': scale1_reproduction_pass,
            'actor_scale_1_h2_abs_difference_from_checkpoint': scale1_delta,
            'oracle_4x_closure_within_previous_cap_ci': oracle_pipeline_pass,
            'oracle_4x_closure': oracle_closure,
            'oracle_previous_cap_point_estimate': ORACLE_CAP_REFERENCE,
            'oracle_previous_cap_ci95': list(ORACLE_CAP_CI),
        },
        'frozen_oracle': {
            'validation_h2': oracle_h2,
            'small_gain_diagnostic': {
                'observed': ORACLE_SMALL_GAIN_OBSERVED,
                'reference_limit': ORACLE_SMALL_GAIN_REFERENCE,
                'passes_limit': ORACLE_SMALL_GAIN_OBSERVED <= ORACLE_SMALL_GAIN_REFERENCE,
                'interpretation': 'Stateful PID-difference oracle does not satisfy the predeclared small-gain limit; its cap result is not a CNN stability guarantee.',
            },
        },
        'actor_scale_sweep_validation': {
            str(scale): actor_h2[scale] for scale in SCALES
        },
        'heldout_window_regression': regression,
        'closed_loop_train_gap_closure': train_closure,
        'a3_conclusion': ('TECHNICALLY_VALID_H2_NEGATIVE' if (baseline_parity_pass
                           and scale1_reproduction_pass and oracle_pipeline_pass)
                          else 'PIPELINE_AUDIT_DISCREPANCY_REQUIRES_REVIEW'),
        'elapsed_seconds': time.perf_counter() - start,
    }
    return _jsonable(audit)


def _write_markdown(report):
    checks = report['pipeline_checks']
    scale_rows = []
    for scale, result in report['actor_scale_sweep_validation'].items():
        scale_rows.append(f"| {scale} | {result.get('median_gap_closure_S1_S3')} | {result.get('H2_pass')} |")
    regression = report['heldout_window_regression']
    oracle = report['frozen_oracle']
    train_rows = [f"| {scenario} | {item['fixed_iae_mean']:.5g} | {item['retuned_iae_mean']:.5g} | "
                  f"{item['candidate_iae_mean']:.5g} | {item['closure_ratio_of_means']} |"
                  for scenario, item in report['closed_loop_train_gap_closure'].items()]
    lines = [
        '# Аудит A3: evaluator, oracle и масштаб residual', '',
        f"Сформировано: `{report['created_at_utc']}`. Статус: **{report['a3_conclusion']}**.",
        'Обучение не запускалось; validation использован только для воспроизведения диагностики; control/final не открывались.', '',
        '## Проверки конвейера', '',
        f"- PID baseline parity: `{checks['fixed_pid_reproduces_frozen_validation_metrics']}`, максимальная относительная ошибка `{checks['fixed_pid_max_relative_metric_error']:.3g}`.",
        f"- Повтор scale=1 A3 H2: `{checks['actor_scale_1_reproduces_frozen_a3_h2']}`, абсолютное расхождение `{checks['actor_scale_1_h2_abs_difference_from_checkpoint']}`.",
        f"- Oracle в прежнем 95% cap-интервале: `{checks['oracle_4x_closure_within_previous_cap_ci']}`, закрытие `{checks['oracle_4x_closure']}`; прежняя точка `{ORACLE_CAP_REFERENCE}`.", '',
        '## Выходной масштаб на validation', '',
        '| Множитель выхода | Median gap closure S1–S3 | H2 point gate |', '|---:|---:|:---:|', *scale_rows, '',
        '## Offline regression на замороженных окнах', '',
        f"- Окон: `{regression['sample_count']}`; pooled `R²`: `{regression['pooled_r2']}`; RMSE: `{regression['rmse']:.6g}`; MAE: `{regression['mae']:.6g}`.",
        f"- `R²` по каналам: `{regression['per_channel_r2']}`; RMSE по каналам: `{regression['rmse_by_channel']}`.",
        'Окна получены на траекториях fixed PID; метки — ограниченный residual `PID_retuned − PID_fixed`, преобразованный в action scale A3.', '',
        '## Замкнутый train gap closure', '',
        '| Сценарий | IAE fixed PID | IAE retuned PID | IAE A3 residual | Closure (ratio of means) |',
        '|---|---:|---:|---:|---:|', *train_rows, '',
        '## Oracle и малое усиление', '',
        f"- Повтор oracle через `RLEnv`/validation evaluator: median closure `{oracle['validation_h2'].get('median_gap_closure_S1_S3')}`.",
        f"- Small-gain diagnostic `{ORACLE_SMALL_GAIN_OBSERVED}` при ориентире `{ORACLE_SMALL_GAIN_REFERENCE}`: **FAIL**. Поэтому oracle-cap — только верхняя оценка качества, не допустимая в рамках объявленного small-gain ограничения.", '',
        '## Интерпретация и ограничения', '',
        '- Если все три parity-проверки проходят, A3 сохраняет статус валидного отрицательного результата H2 для аддитивного residual; плохой offline fit указывает на ошибку аппроксимации, а хороший fit при плохом closed-loop требует анализа covariate shift.',
        '- Если baseline, scale=1 reproduction или oracle parity не проходят, вывод A3 не аннулируется автоматически: сначала локализовать доказанную ошибку handoff/evaluator и только затем решать, нужна ли новая техническая поправка протокола.',
        '- Результат относится к цифровому двойнику. Физические данные и CUDA runtime не проверялись; готовность к реальному оборудованию не заявляется.', '',
    ]
    return '\n'.join(lines)


def _write_sign_markdown(report):
    lines = [
        '# A3 residual sign diagnostic', '',
        f"Status: validation-only diagnostic; A3 attempt `{report['checkpoint_seed']}`/epoch `{report['checkpoint_epoch']}`.",
        f"Subset: {report['subset']['profiles']} profiles × 4 S1–S4 scenarios × {report['subset']['replicates_per_profile_scenario']} fixed seeds; {len(report['signed_scale_validation_h2'])} scales, same paired episodes; control/final unopened.",
        '', '| Signed residual scale | Median gap closure S1–S3 | H2 point gate |',
        '|---:|---:|:---:|',
    ]
    for scale, values in report['signed_scale_validation_h2'].items():
        lines.append(f"| {scale} | {values.get('median_gap_closure_S1_S3')} | {values.get('H2_pass')} |")
    lines.extend(['', 'Все signed-scale значения выше рассчитаны на одинаковом paired subset и остаются диагностическими, не confirmatory H2. Положительные значения ниже — прежние полные 40-seed validation estimates.', '',
                  '| Positive residual scale | Full-validation median closure | H2 point gate |', '|---:|---:|:---:|'])
    for scale, values in report['positive_scale_full_validation_h2'].items():
        lines.append(f"| {scale} | {values.get('median_gap_closure_S1_S3')} | {values.get('H2_pass')} |")
    lines.extend(['', report['interpretation'], ''])
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda', 'auto'), default='auto')
    parser.add_argument('--smoke', action='store_true', help='small validation-only wiring check; no training/holdouts')
    parser.add_argument('--sign-sweep', action='store_true', help='validation subset, reversed residual signs only')
    parser.add_argument('--sign-replicates', type=int, default=2)
    parser.add_argument('--render-sign-existing', action='store_true',
                        help='render Markdown from the saved sign-sweep JSON without rerunning simulations')
    parser.add_argument('--output')
    parser.add_argument('--markdown')
    args = parser.parse_args(argv)
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA requested but unavailable')
    device = torch.device('cuda' if args.device == 'cuda' or
                          (args.device == 'auto' and torch.cuda.is_available()) else 'cpu')
    hw.configure_torch_threads()
    if args.render_sign_existing:
        with open(SIGN_REPORT, encoding='utf-8') as stream:
            result = json.load(stream)
        markdown = args.markdown or SIGN_DOC
        with open(markdown, 'w', encoding='utf-8', newline='\n') as stream:
            stream.write(_write_sign_markdown(result))
        print(f"rendered={os.path.relpath(markdown, ROOT)}", flush=True)
        return 0
    if args.smoke:
        result = run_smoke(device)
        print(json.dumps(_jsonable(result), ensure_ascii=False, indent=2))
        return 0 if result['oracle_finite'] else 1
    if args.sign_sweep:
        result = run_sign_sweep(device, args.sign_replicates)
        output = args.output or SIGN_REPORT
        markdown = args.markdown or SIGN_DOC
        os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
        with open(output, 'w', encoding='utf-8', newline='\n') as stream:
            json.dump(_jsonable(result), stream, ensure_ascii=False, indent=2, allow_nan=False)
        with open(markdown, 'w', encoding='utf-8', newline='\n') as stream:
            stream.write(_write_sign_markdown(result))
        print(f"sign diagnostic saved={os.path.relpath(output, ROOT)}", flush=True)
        return 0
    result = _run_full(device)
    output = args.output or AUDIT_REPORT
    markdown = args.markdown or AUDIT_DOC
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    with open(output, 'w', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    with open(markdown, 'w', encoding='utf-8', newline='\n') as stream:
        stream.write(_write_markdown(result))
    print(f"audit={result['a3_conclusion']}; oracle_closure="
          f"{result['pipeline_checks']['oracle_4x_closure']}; "
          f"saved={os.path.relpath(output, ROOT)}", flush=True)
    return 0 if result['a3_conclusion'] == 'TECHNICALLY_VALID_H2_NEGATIVE' else 2


if __name__ == '__main__':
    raise SystemExit(main())