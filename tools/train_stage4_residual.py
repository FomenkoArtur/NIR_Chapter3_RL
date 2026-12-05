"""Train/select the preregistered residual-PID candidates using train/validation only."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import hw

hw.prepare()

import numpy as np
import torch

import ode_scenarios as Sc
import plant_equations as O
from config import N_PARAMS, T_TOTAL
from config_rl import RL, RL_ARCH, RL_TRAIN
from rl_core_ode import ActorCritic, PPO, RLPolicy
from rl_env import _cat_eps, _episode, to_device, run_policy
from tools.scalability_profiles import measurement_noise, stage4_profile_registry
from tools.screen_stage4_baselines import (
    _batch_params,
    _load_base_pid,
    _metrics_batch,
    _response_mask,
    run_pid_only_screen,
)
from tools.stage4_hybrid_benchmark import profile_fingerprint
from tools.stage4_hybrid_stability import analyze_hybrid_stability, SMALL_GAIN_LIMIT, RHO_ALLOWANCE

ARCHITECTURES = {
    'channel_cnn': {**RL_ARCH, 'variant': 'channel_cnn', 'head': 'residual', 'use_u_prev': False},
    'shared_mlp': {'variant': 'shared_mlp', 'head': 'residual', 'hidden': 128, 'skip': 4,
                   'use_u_prev': False},
    'light_residual_cnn': {'variant': 'light_residual_cnn', 'head': 'residual',
                           'channels': 16, 'kernel': 3, 'hidden': 64, 'skip': 4,
                           'use_u_prev': False},
}
TRAIN_SEEDS = (9_100_001, 9_100_002, 9_100_003)
TRAIN_UPDATES = 20
VALIDATION_EVERY = 5
VALIDATION_REPLICATES = 9
VALIDATION_SEED = 50_000_000
VALIDATION_RETUNE_SEED = 35_000_000
VALIDATION_PID_CANDIDATES = 128
VALIDATION_BOOTSTRAP = 5000
VALIDATION_SCENARIOS = ('S1', 'S2', 'S3', 'S4')
ACTIVE_SCENARIOS = ('S1', 'S2', 'S3')
CONTROL_SCENARIOS = ('S1', 'S3')
VALIDATION_BATCH_SIZE = 128
DEFAULT_SCREEN = os.path.join(ROOT, 'diagnostics', 'stage4_validation_pid_screen_v2.json')
DEFAULT_REPORT = os.path.join(ROOT, 'diagnostics', 'stage4_train_validation_report.json')
DEFAULT_CHECKPOINT_DIR = os.path.join(ROOT, 'checkpoints', 'stage4_residual_v1')
ATTEMPT_LEDGER = os.path.join(ROOT, 'diagnostics', 'stage4_training_attempts.json')
TOTAL_TRANSITIONS_PER_RUN = 64 * (T_TOTAL - 1) * TRAIN_UPDATES


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _config_snapshot(architecture):
    return {
        'ppo': dict(RL['PPO']),
        'train': dict(RL_TRAIN),
        'domain_randomization': dict(RL['DR']),
        'reward': dict(RL['REWARD_CH']),
        'hybrid': dict(RL['HYBRID']),
        'architecture': dict(architecture),
        'n_envs_override': {'cpu': 64, 'cuda': 64, 'xpu': 64},
        'fixed_budget': {'updates': TRAIN_UPDATES, 'n_envs': 64,
                         'steps_per_episode': T_TOTAL - 1,
                         'environment_transitions': TOTAL_TRANSITIONS_PER_RUN},
    }


def _jsonable_hash(payload):
    encoded = json.dumps(payload, sort_keys=True, separators=(',', ':'), default=list).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def _write_attempt_ledger(ledger):
    temporary = ATTEMPT_LEDGER + '.tmp'
    with open(temporary, 'w', encoding='utf-8') as stream:
        json.dump(ledger, stream, ensure_ascii=False, indent=2)
    os.replace(temporary, ATTEMPT_LEDGER)


def _load_attempt_ledger():
    if os.path.exists(ATTEMPT_LEDGER):
        with open(ATTEMPT_LEDGER, encoding='utf-8') as stream:
            ledger = json.load(stream)
    else:
        ledger = {'attempts': []}
    checkpoint_root = os.path.join(ROOT, 'checkpoints')
    pattern = re.compile(r'^(channel_cnn|shared_mlp|light_residual_cnn)_seed(\d+)_update(\d+)\.pt$')
    existing = {}
    if os.path.isdir(checkpoint_root):
        for directory, _, filenames in os.walk(checkpoint_root):
            for filename in filenames:
                match = pattern.match(filename)
                if match:
                    key = (match.group(1), int(match.group(2)))
                    existing.setdefault(key, {'paths': [], 'updates': []})['paths'].append(
                        os.path.relpath(os.path.join(directory, filename), ROOT))
                    existing[key]['updates'].append(int(match.group(3)))
    known = {(item['architecture'], int(item['seed'])) for item in ledger['attempts']}
    for (architecture, seed), data in existing.items():
        if (architecture, seed) not in known:
            updates = sorted(set(data['updates']))
            ledger['attempts'].append({
                'architecture': architecture, 'seed': seed,
                'status': ('PREEXISTING_COMPLETE' if TRAIN_UPDATES in updates
                           else 'PREEXISTING_INCOMPLETE'),
                'completed_updates': updates, 'checkpoint_paths': data['paths'],
                'attempt_budget': TRAIN_UPDATES,
            })
    return ledger


def _begin_training_attempt(ledger, architecture, seed):
    existing = [item for item in ledger['attempts'] if item['architecture'] == architecture]
    if any(int(item['seed']) == seed for item in existing):
        raise RuntimeError(f'this architecture/seed was already attempted: {architecture}/{seed}')
    if len(existing) >= 3:
        raise RuntimeError(f'preregistered run limit exceeded for architecture {architecture}')
    item = {'architecture': architecture, 'seed': seed, 'status': 'STARTED',
            'attempt_budget': TRAIN_UPDATES, 'transitions_per_run': TOTAL_TRANSITIONS_PER_RUN}
    ledger['attempts'].append(item)
    _write_attempt_ledger(ledger)
    return item


def prepare_validation_screen(output=DEFAULT_SCREEN, workers=4):
    """Produce baseline-only validation references; never reads CNN weights."""
    if os.path.exists(output):
        raise FileExistsError(f'validation screen already exists; refusing to overwrite: {output}')
    result = run_pid_only_screen(
        splits=('validation',), replicates=VALIDATION_REPLICATES,
        pid_candidates=VALIDATION_PID_CANDIDATES,
        bootstrap_replicates=VALIDATION_BOOTSTRAP, seed=VALIDATION_SEED,
        workers=workers, retune_seed_base=VALIDATION_RETUNE_SEED,
        include_validation_extrapolation=True)
    result['purpose'] = 'validation-only checkpoint selection references; not confirmatory inference'
    result['validation_seed_block'] = VALIDATION_SEED
    result['retune_design_seed_block'] = VALIDATION_RETUNE_SEED
    result['git_commit'] = subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    with open(output, 'w', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    return result


def build_validation_suite(replicates=VALIDATION_REPLICATES, seed=VALIDATION_SEED):
    registry = stage4_profile_registry()['validation']
    parts, groups = [], []
    offset = 0
    for profile_index, profile in enumerate(registry.values()):
        for scenario_index, scenario in enumerate(VALIDATION_SCENARIOS):
            seeds = [seed + profile_index * 100_000 + scenario_index * 1_000 + repeat
                     for repeat in range(replicates)]
            disturbance = np.repeat(Sc.scenario(scenario), replicates, axis=0)
            params = _batch_params(profile['P'], replicates)
            noise = measurement_noise(profile, seeds, T_TOTAL, N_PARAMS)
            response = _response_mask(profile, Sc.scenario(scenario))
            affected = np.broadcast_to(response, (replicates, N_PARAMS)).copy()
            names = [f"{profile['name']}:{scenario}"] * replicates
            episode = _episode(params, disturbance, affected, noise, np.ones(replicates), names)
            parts.append(episode)
            groups.append({
                'profile': profile, 'scenario': scenario, 'seeds': seeds,
                'response': response, 'start': offset, 'stop': offset + replicates,
                'profile_index': profile_index,
            })
            offset += replicates
    if not parts:
        raise RuntimeError('validation registry is empty')
    episode = parts[0]
    for part in parts[1:]:
        episode = _cat_eps(episode, part)
    return episode, groups


def _slice_episode(episode, start, stop):
    part = {'P': {key: value[start:stop] for key, value in episode['P'].items()}}
    for key in ('D', 'noise', 'ns', 'act', 't0', 'quiet'):
        part[key] = episode[key][start:stop]
    part['names'] = episode['names'][start:stop]
    return part


@torch.no_grad()
def evaluate_validation(ac, validation_episode, groups, device):
    policy = RLPolicy(ac, hybrid=True)
    count = validation_episode['D'].shape[0]
    true_outputs = np.empty((count, T_TOTAL, N_PARAMS), dtype=float)
    commands = np.empty((count, T_TOTAL, N_PARAMS), dtype=float)
    for start in range(0, count, VALIDATION_BATCH_SIZE):
        stop = min(start + VALIDATION_BATCH_SIZE, count)
        ep = to_device(_slice_episode(validation_episode, start, stop), device)
        _, u, _, y_true = run_policy(policy, ep, device, return_true=True)
        true_outputs[start:stop] = y_true.detach().cpu().numpy()
        commands[start:stop] = u.detach().cpu().numpy()

    evaluations = {}
    for group in groups:
        start, stop = group['start'], group['stop']
        env = SimpleNamespace(B=stop - start, Y_TRUE=true_outputs[start:stop], U=commands[start:stop])
        metric_arrays = _metrics_batch(group['profile'], group['scenario'], env, group['response'])
        evaluations[(group['profile']['name'], group['scenario'])] = {
            metric: np.asarray(values, dtype=float) for metric, values in metric_arrays.items()
        }
    return evaluations


def _baseline_lookup(screen_report):
    lookup = {}
    profiles = {profile['profile']: profile for profile in screen_report.get('profiles', [])}
    for profile in profiles.values():
        for row in profile.get('episode_records', []):
            lookup[(row['profile'], row['scenario'], row['replicate'], row['seed'], row['controller'])] = row
    return profiles, lookup


def _validation_records(evaluations, groups, screen_report):
    profile_summaries, baseline = _baseline_lookup(screen_report)
    records = []
    for group in groups:
        profile, scenario = group['profile'], group['scenario']
        metrics = evaluations[(profile['name'], scenario)]
        summary = profile_summaries[profile['name']]
        selected_by_scenario = summary.get('control_pid_only_eligible_by_scenario', {})
        for replicate, seed in enumerate(group['seeds']):
            key = (profile['name'], scenario, replicate, seed)
            for controller in ('pid_shaft_fixed', 'pid_profile_retuned'):
                base = baseline.get((*key, controller))
                if base is None:
                    raise ValueError(f'validation screen missing paired baseline row: {key}/{controller}')
                records.append(base)
            records.append({
                'split': 'validation', 'profile': profile['name'],
                'profile_sha256': profile_fingerprint(profile),
                'control_screening_required': bool(profile.get('control_screening_required')),
                'control_profile_selected': bool(summary.get('control_pid_only_eligibility')),
                'control_case_eligible': bool(selected_by_scenario.get(scenario, False)),
                'scenario': scenario, 'replicate': replicate, 'seed': seed,
                'controller': 'pid_shaft_cnn_residual', 'status': 'evaluated',
                **{metric: float(values[replicate]) for metric, values in metrics.items()},
            })
    return records


def _validation_selection_metrics(evaluations, groups, screen_report, stability):
    profile_summaries, baseline = _baseline_lookup(screen_report)
    gap_profiles = {scenario: [] for scenario in ACTIVE_SCENARIOS}
    control_iae_fixed, control_iae_candidate = [], []
    control_static_diff, control_fa_diff = [], []
    for group in groups:
        profile, scenario = group['profile'], group['scenario']
        name = profile['name']
        metrics = evaluations[(name, scenario)]
        summary = profile_summaries[name]
        rows = summary['per_scenario'][scenario]
        if profile.get('validation_role') is None and scenario in ACTIVE_SCENARIOS:
            if rows['h2_baseline_gap']['eligible_by_pid_only_rule']:
                fixed = np.asarray([baseline[(name, scenario, rep, seed, 'pid_shaft_fixed')]['IAE']
                                    for rep, seed in enumerate(group['seeds'])], dtype=float)
                retuned = np.asarray([baseline[(name, scenario, rep, seed, 'pid_profile_retuned')]['IAE']
                                      for rep, seed in enumerate(group['seeds'])], dtype=float)
                candidate = metrics['IAE']
                gap_profiles[scenario].append((fixed, retuned, candidate))
        if profile.get('control_screening_required') and summary.get('control_pid_only_eligibility'):
            if scenario in CONTROL_SCENARIOS and summary.get(
                    'control_pid_only_eligible_by_scenario', {}).get(scenario):
                fixed = np.asarray([baseline[(name, scenario, rep, seed, 'pid_shaft_fixed')]['IAE']
                                    for rep, seed in enumerate(group['seeds'])], dtype=float)
                control_iae_fixed.extend(fixed.tolist())
                control_iae_candidate.extend(metrics['IAE'].tolist())
                fixed_static = np.asarray([baseline[(name, scenario, rep, seed, 'pid_shaft_fixed')]['static']
                                           for rep, seed in enumerate(group['seeds'])], dtype=float)
                control_static_diff.extend((metrics['static'] - fixed_static).tolist())
            if scenario in VALIDATION_SCENARIOS:
                fixed_fa = np.asarray([baseline[(name, scenario, rep, seed, 'pid_shaft_fixed')]['FA']
                                       for rep, seed in enumerate(group['seeds'])], dtype=float)
                control_fa_diff.extend((metrics['FA'] - fixed_fa).tolist())

    family_gap = {}
    for scenario, clusters in gap_profiles.items():
        if clusters:
            fixed_mean = float(np.mean(np.concatenate([item[0] for item in clusters])))
            retuned_mean = float(np.mean(np.concatenate([item[1] for item in clusters])))
            candidate_mean = float(np.mean(np.concatenate([item[2] for item in clusters])))
            denominator = fixed_mean - retuned_mean
            family_gap[scenario] = ((fixed_mean - candidate_mean) / denominator
                                    if denominator > 1e-12 else None)
        else:
            family_gap[scenario] = None
    values = [value for value in family_gap.values() if value is not None]
    gap_median = float(np.median(values)) if values else None
    iae_ratio = (float(np.mean(control_iae_candidate) / max(np.mean(control_iae_fixed), 1e-12))
                 if control_iae_fixed else None)
    static_difference = float(np.mean(control_static_diff)) if control_static_diff else None
    fa_difference = float(np.mean(control_fa_diff)) if control_fa_diff else None
    checks = {
        'IAE_ratio': iae_ratio is not None and iae_ratio <= 1.05,
        'static_difference': static_difference is not None and static_difference <= 0.005,
        'FA_difference': fa_difference is not None and fa_difference <= 0.01,
    }
    excess = (max(0.0, iae_ratio - 1.05) if iae_ratio is not None else 1.0)
    excess += max(0.0, static_difference - 0.005) if static_difference is not None else 1.0
    excess += max(0.0, fa_difference - 0.01) if fa_difference is not None else 1.0
    stability_excess = max(0.0, stability['maximum_rho_increase'] - RHO_ALLOWANCE)
    stability_excess += max(0.0, stability['maximum_small_gain_product'] - SMALL_GAIN_LIMIT)
    return {
        'validation_selection_only': True,
        'control_point_margins': {'IAE_ratio': iae_ratio, 'static_difference': static_difference,
                                  'FA_difference': fa_difference},
        'control_point_noninferiority': checks,
        'control_point_noninferior': all(checks.values()),
        'control_margin_excess': excess,
        'frozen_time_stability': stability,
        'stability_gate_pass': bool(stability['combined_pass']),
        'stability_margin_excess': stability_excess,
        'gap_closure_by_family': family_gap,
        'median_gap_closure': gap_median,
        'selection_rule': 'if control point margins all pass, maximize median validation gap; otherwise minimize total positive margin excess, then maximize gap',
        'validation_control_case_count': len(control_iae_fixed),
        'validation_control_FA_sample_count': len(control_fa_diff),
        'validation_extrapolation_gap_counts': {key: len(value) for key, value in gap_profiles.items()},
    }


def _selection_key(metrics):
    gap = metrics['median_gap_closure']
    gap = -np.inf if gap is None else float(gap)
    if metrics['stability_gate_pass'] and metrics['control_point_noninferior']:
        return (0, -gap, metrics['control_margin_excess'])
    if metrics['stability_gate_pass']:
        return (1, metrics['control_margin_excess'], -gap)
    return (2, metrics['stability_margin_excess'], metrics['control_margin_excess'], -gap)


def _checkpoint_hash(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def run_train_validation(screen_report, device, output_dir=DEFAULT_CHECKPOINT_DIR,
                         report_path=DEFAULT_REPORT, log=print,
                         architecture_names=None, seeds=None):
    if os.path.exists(output_dir):
        raise FileExistsError(f'candidate output directory already exists; refusing to overwrite: {output_dir}')
    if os.path.exists(report_path):
        raise FileExistsError(f'train/validation report already exists; refusing to overwrite: {report_path}')
    if screen_report.get('replicates_per_profile_scenario') != VALIDATION_REPLICATES:
        raise ValueError('validation baseline screen must use the preregistered nine-seed block')
    if (screen_report.get('cnn_weights_loaded') or screen_report.get('cnn_outcomes_evaluated')
            or not screen_report.get('include_validation_extrapolation')
            or screen_report.get('seed_block') != VALIDATION_SEED
            or screen_report.get('retune_seed_base') != VALIDATION_RETUNE_SEED):
        raise ValueError('validation PID screen provenance/seed blocks do not match preregistration')
    registry = stage4_profile_registry()['validation']
    if len(registry) != 72:
        raise ValueError('validation registry size does not match the preregistration')
    episode, groups = build_validation_suite()
    validation_screen_path = os.path.join(ROOT, 'diagnostics', 'stage4_validation_pid_screen_v2.json')
    screen_hash = _sha256(validation_screen_path)
    validation_fingerprints = {profile['name']: profile_fingerprint(profile)
                               for profile in registry.values()}
    baseline_names = {profile['profile'] for profile in screen_report.get('profiles', [])}
    if baseline_names != set(registry):
        raise ValueError('validation PID screen profiles do not match the frozen registry')
    if screen_report.get('validation_control_pid_only_eligible_profiles', 0) < 8:
        raise ValueError('validation control subset has fewer than eight PID-only eligible profile clusters')
    selected_architectures = tuple(architecture_names or ARCHITECTURES)
    selected_seeds = tuple(TRAIN_SEEDS if seeds is None else seeds)
    if not selected_architectures or any(name not in ARCHITECTURES for name in selected_architectures):
        raise ValueError('architecture_names must be a non-empty subset of the preregistered variants')
    if not selected_seeds or any(seed not in TRAIN_SEEDS for seed in selected_seeds):
        raise ValueError('seeds must be a non-empty subset of the preregistered three run seeds')

    hw.configure_torch_threads()
    RL['PPO']['N_ENVS'] = {'cpu': 64, 'cuda': 64, 'xpu': 64}
    fixed_gains, _ = _load_base_pid()
    attempt_ledger = _load_attempt_ledger()
    os.makedirs(output_dir, exist_ok=False)
    os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)
    attempt_ledger = _load_attempt_ledger()
    all_checkpoints, run_summaries = [], []
    for architecture_name in selected_architectures:
        architecture = ARCHITECTURES[architecture_name]
        for seed in selected_seeds:
            attempt = _begin_training_attempt(attempt_ledger, architecture_name, seed)
            log(f'train {architecture_name} seed={seed} on {device}')
            trainer = PPO(architecture, RL_TRAIN, device, seed, log=log, hybrid=True)
            if trainer.n_env != 64:
                raise RuntimeError('hybrid candidate budget requires exactly 64 parallel environments')
            best_for_run = None
            training_trace = []
            for update in range(1, TRAIN_UPDATES + 1):
                metrics = trainer.iterate()
                training_trace.append({'update': update, 'return': float(metrics['ret']),
                                       'kl': float(metrics['kl'])})
                if update % VALIDATION_EVERY:
                    continue
                policy = RLPolicy(trainer.ac, hybrid=True)
                evaluations = evaluate_validation(policy.ac, episode, groups, device)
                stability = analyze_hybrid_stability(trainer.ac, fixed_gains)
                validation_metrics = _validation_selection_metrics(
                    evaluations, groups, screen_report, stability)
                snapshot = {key: value.detach().cpu().clone()
                            for key, value in trainer.ac.state_dict().items()}
                checkpoint = {
                    'state_dict': snapshot,
                    'architecture': architecture,
                    'hybrid': True,
                    'seed': seed,
                    'updates': update,
                    'git_commit': subprocess.check_output(
                        ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                    'config_snapshot': _config_snapshot(architecture),
                    'config_sha256': _jsonable_hash(_config_snapshot(architecture)),
                    'validation_screen_sha256': screen_hash,
                    'validation_profile_fingerprints': validation_fingerprints,
                    'training_return': float(metrics['ret']),
                    'training_kl': float(metrics['kl']),
                    'validation': validation_metrics,
                }
                checkpoint_name = f'{architecture_name}_seed{seed}_update{update}.pt'
                checkpoint_path = os.path.join(output_dir, checkpoint_name)
                torch.save(checkpoint, checkpoint_path)
                row = {
                    'architecture': architecture_name, 'seed': seed, 'updates': update,
                    'training_return': float(metrics['ret']), 'training_kl': float(metrics['kl']),
                    'checkpoint_path': os.path.relpath(checkpoint_path, ROOT),
                    'checkpoint_sha256': _checkpoint_hash(checkpoint_path),
                    'validation': validation_metrics,
                }
                all_checkpoints.append(row)
                if best_for_run is None or _selection_key(validation_metrics) < _selection_key(best_for_run['validation']):
                    best_for_run = row
                log(f"  update={update} return={metrics['ret']:.5f} kl={metrics['kl']:.5f} "
                    f"control_noninferior={validation_metrics['control_point_noninferior']} "
                    f"gap_median={validation_metrics['median_gap_closure']}")
            if not training_trace or training_trace[-1]['update'] != TRAIN_UPDATES:
                raise RuntimeError(f'{architecture_name}/{seed} did not complete the fixed update budget')
            best_for_run['training_trace'] = training_trace
            attempt['status'] = 'COMPLETED_FIXED_BUDGET'
            attempt['validation_best_update'] = best_for_run['updates']
            attempt['checkpoint_sha256'] = best_for_run['checkpoint_sha256']
            _write_attempt_ledger(attempt_ledger)
            run_summaries.append(best_for_run)

    selected = min(run_summaries, key=lambda row: _selection_key(row['validation']))
    selected_source = os.path.join(ROOT, selected['checkpoint_path'])
    selected_path = os.path.join(output_dir, 'residual_candidate_selected.pt')
    shutil.copyfile(selected_source, selected_path)
    selected_hash = _checkpoint_hash(selected_path)
    report = {
        'study': 'Stage 4 residual-PID train/validation selection only; independent control/final CNN outcomes remain locked',
        'protocol_version': 1,
        'cnn_training_performed': True,
        'cnn_control_final_outcomes_evaluated': False,
        'device': str(device), 'cuda_available': bool(torch.cuda.is_available()),
        'environment_transitions_per_run': TOTAL_TRANSITIONS_PER_RUN,
        'updates_per_run': TRAIN_UPDATES, 'environments_per_update': 64,
        'decisions_per_episode': T_TOTAL - 1,
        'seeds': list(selected_seeds), 'architectures': list(selected_architectures),
        'attempt_budget_per_variant': 3, 'attempted_runs': len(selected_architectures) * len(selected_seeds),
        'completed_fixed_budget_runs': len(run_summaries),
        'attempts_by_architecture': {
            name: sum(item['architecture'] == name for item in attempt_ledger['attempts'])
            for name in ARCHITECTURES
        },
        'attempt_ledger_path': os.path.relpath(ATTEMPT_LEDGER, ROOT),
        'attempt_ledger': os.path.relpath(ATTEMPT_LEDGER, ROOT),
        'validation_replicates_per_profile_scenario': VALIDATION_REPLICATES,
        'validation_seed_block': VALIDATION_SEED,
        'validation_pid_screen_commit': screen_report.get('git_commit'),
        'validation_pid_screen_sha256': screen_hash,
        'validation_seed_block_reused_for_paired_PID_reference': True,
        'run_best_checkpoints': run_summaries,
        'all_validation_checkpoints': all_checkpoints,
        'selected_checkpoint': {
            **selected,
            'path': os.path.relpath(selected_path, ROOT),
            'sha256': selected_hash,
            'selection_basis': 'validation-only; no control/final CNN outcome access',
        },
        'next_required_action': 'Stop and report; do not evaluate CNN on independent control/final until explicit author authorization.',
    }
    with open(report_path, 'w', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    return report


def main():
    parser = argparse.ArgumentParser(description='Train three residual architectures using train/validation only')
    parser.add_argument('--validation-smoke', action='store_true',
                        help='run one deterministic zero-residual validation smoke without training')
    parser.add_argument('--selection-smoke', action='store_true',
                        help='run validation metrics/stability with a zero-initialized actor only')
    parser.add_argument('--validation-screen', default=DEFAULT_SCREEN)
    parser.add_argument('--architectures', help='comma-separated subset of preregistered architecture names')
    parser.add_argument('--seeds', help='comma-separated subset of preregistered run seed integers')
    parser.add_argument('--output-dir', default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument('--report', default=DEFAULT_REPORT)
    args = parser.parse_args()
    if args.validation_smoke and args.selection_smoke:
        parser.error('choose only one smoke mode')
    device = torch.device(hw.pick_device())
    if args.selection_smoke:
        with open(args.validation_screen, encoding='utf-8') as stream:
            screen_report = json.load(stream)
        if (screen_report.get('cnn_weights_loaded') or screen_report.get('cnn_outcomes_evaluated')
                or screen_report.get('replicates_per_profile_scenario') != VALIDATION_REPLICATES):
            raise ValueError('selection smoke requires the matching PID-only validation screen')
        hw.configure_torch_threads()
        episode, groups = build_validation_suite()
        actor = ActorCritic(ARCHITECTURES['shared_mlp'], hybrid=True).to(device).eval()
        evaluations = evaluate_validation(actor, episode, groups, device)
        fixed_gains, _ = _load_base_pid()
        stability = analyze_hybrid_stability(actor, fixed_gains)
        selection = _validation_selection_metrics(evaluations, groups, screen_report, stability)
        print(f"validation_groups={len(groups)}; H1_point_pass={selection['control_point_noninferior']}; "
              f"gap_median={selection['median_gap_closure']}; rho_pass={stability['rho_margin_pass']}; "
              f"small_gain_pass={stability['small_gain_pass']}; training_started=False")
        return 0
    if args.validation_smoke:
        episode, groups = build_validation_suite(replicates=1)
        actor = ActorCritic(ARCHITECTURES['shared_mlp'], hybrid=True).to(device).eval()
        evaluations = evaluate_validation(actor, episode, groups, device)
        finite = all(np.isfinite(values['IAE']).all() for values in evaluations.values())
        print(f"validation_groups={len(groups)}; finite_metrics={finite}; training_started=False")
        return 0 if finite else 1
    with open(args.validation_screen, encoding='utf-8') as stream:
        screen_report = json.load(stream)
    architecture_names = (tuple(value.strip() for value in args.architectures.split(',') if value.strip())
                          if args.architectures else None)
    seeds = (tuple(int(value.strip()) for value in args.seeds.split(',') if value.strip())
             if args.seeds else None)
    report = run_train_validation(screen_report, device, args.output_dir, args.report,
                                  architecture_names=architecture_names, seeds=seeds)
    print(f"selected={report['selected_checkpoint']['architecture']} seed="
          f"{report['selected_checkpoint']['seed']} update={report['selected_checkpoint']['updates']} "
          f"sha256={report['selected_checkpoint']['sha256']}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())