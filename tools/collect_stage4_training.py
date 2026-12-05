"""Collect validation-selected run checkpoints; never opens control/final outcomes."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch

from tools.train_stage4_residual import (
    ARCHITECTURES,
    TOTAL_TRANSITIONS_PER_RUN,
    TRAIN_UPDATES,
)

DEFAULT_REPORTS = {
    'shared_mlp': os.path.join(ROOT, 'diagnostics', 'stage4_train_validation_shared_mlp_v1.json'),
    'light_residual_cnn': os.path.join(ROOT, 'diagnostics', 'stage4_train_validation_light_residual_v1.json'),
}
DEFAULT_CHANNEL_DIR = os.path.join(ROOT, 'checkpoints', 'stage4_residual_v1')
DEFAULT_OUTPUT = os.path.join(ROOT, 'diagnostics', 'stage4_train_validation_aggregate.json')


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _selection_key(metrics):
    gap = metrics['median_gap_closure']
    gap = -float('inf') if gap is None else float(gap)
    if metrics['stability_gate_pass'] and metrics['control_point_noninferior']:
        return (0, -gap, metrics['control_margin_excess'])
    if metrics['stability_gate_pass']:
        return (1, metrics['control_margin_excess'], -gap)
    return (2, metrics['stability_margin_excess'], metrics['control_margin_excess'], -gap)


def _verify_candidate(path, expected_hash):
    if not os.path.isfile(path):
        raise FileNotFoundError(f'validation checkpoint is missing: {path}')
    actual = _sha256(path)
    if actual != expected_hash:
        raise ValueError(f'checkpoint SHA-256 mismatch: {path}')
    try:
        return os.path.relpath(path, ROOT)
    except ValueError:
        return os.path.abspath(path)


def _read_architecture_report(path, expected_architecture):
    with open(path, encoding='utf-8') as stream:
        report = json.load(stream)
    if report.get('cnn_control_final_outcomes_evaluated'):
        raise ValueError('training report must not include independent control/final CNN outcomes')
    if report.get('architectures') != [expected_architecture]:
        raise ValueError(f'training report architecture does not match {expected_architecture}')
    return report


def _channel_run_summaries(directory):
    if not os.path.isdir(directory):
        raise FileNotFoundError(f'channel CNN checkpoint directory missing: {directory}')
    pattern = re.compile(r'^channel_cnn_seed(\d+)_update(\d+)\.pt$')
    grouped = {}
    history = []
    incomplete = []
    for filename in sorted(os.listdir(directory)):
        match = pattern.match(filename)
        if not match:
            continue
        seed, update = int(match.group(1)), int(match.group(2))
        path = os.path.join(directory, filename)
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if checkpoint.get('architecture', {}).get('variant') != 'channel_cnn' or not checkpoint.get('hybrid'):
            raise ValueError(f'not a residual channel CNN checkpoint: {path}')
        if checkpoint.get('updates') != update or checkpoint.get('seed') != seed:
            raise ValueError(f'checkpoint filename/metadata mismatch: {path}')
        grouped.setdefault(seed, []).append((update, path, checkpoint))
        checkpoint_hash = _sha256(path)
        history.append({
            'architecture': 'channel_cnn', 'seed': seed, 'updates': update,
            'checkpoint_path': _verify_candidate(path, checkpoint_hash),
            'checkpoint_sha256': checkpoint_hash,
            'git_commit': checkpoint.get('git_commit'),
            'config_sha256': checkpoint.get('config_sha256'),
            'training_return': checkpoint.get('training_return'),
            'training_kl': checkpoint.get('training_kl'),
            'validation': checkpoint['validation'],
        })

    candidates = []
    for seed, checkpoints in sorted(grouped.items()):
        updates = sorted(update for update, _, _ in checkpoints)
        run_complete = TRAIN_UPDATES in updates
        for row in history:
            if row['architecture'] == 'channel_cnn' and row['seed'] == seed:
                row['run_complete'] = run_complete
        if TRAIN_UPDATES not in updates:
            incomplete.append({'architecture': 'channel_cnn', 'seed': seed,
                               'completed_updates': updates, 'status': 'INCOMPLETE_NOT_ELIGIBLE'})
            continue
        complete = [(update, path, checkpoint) for update, path, checkpoint in checkpoints
                    if update <= TRAIN_UPDATES]
        update, path, checkpoint = min(
            complete, key=lambda item: _selection_key(item[2]['validation']))
        checkpoint_hash = _sha256(path)
        candidates.append({
            'architecture': 'channel_cnn', 'seed': seed, 'updates': update,
            'checkpoint_path': _verify_candidate(path, checkpoint_hash),
            'checkpoint_sha256': checkpoint_hash,
            'git_commit': checkpoint.get('git_commit'),
            'config_sha256': checkpoint.get('config_sha256'),
            'validation': checkpoint['validation'],
            'completed_run': True,
            'candidate_source': 'training checkpoint metadata; validation only',
        })
    return candidates, incomplete, history


def collect_reports(channel_checkpoint_dir=DEFAULT_CHANNEL_DIR,
                    architecture_report_paths=None):
    reports = DEFAULT_REPORTS if architecture_report_paths is None else architecture_report_paths
    candidates, incomplete, validation_history = _channel_run_summaries(channel_checkpoint_dir)
    completed_by_architecture = {'channel_cnn': len(candidates)}
    attempts_by_architecture = {'channel_cnn': len(candidates) + len(incomplete)}

    for architecture, path in reports.items():
        source_paths = [path] if isinstance(path, str) else list(path)
        architecture_run_rows = []
        architecture_attempts = 0
        seen_seeds = set()
        for source_path in source_paths:
            report = _read_architecture_report(source_path, architecture)
            run_rows = report.get('run_best_checkpoints', [])
            if not run_rows:
                raise ValueError(f'no complete validation-selected runs in {source_path}')
            for row in run_rows:
                trace = row.get('training_trace', [])
                if (row.get('architecture') != architecture or not trace
                        or trace[-1].get('update') != TRAIN_UPDATES
                        or not 1 <= row.get('updates', 0) <= TRAIN_UPDATES):
                    raise ValueError(f'incomplete/mislabelled run row in {source_path}')
                if row['seed'] in seen_seeds:
                    raise ValueError(f'duplicate training seed for {architecture}: {row["seed"]}')
                seen_seeds.add(row['seed'])
                checkpoint_path = os.path.join(ROOT, row['checkpoint_path'])
                _verify_candidate(checkpoint_path, row['checkpoint_sha256'])
                architecture_run_rows.append({**row, 'completed_run': True,
                                              'candidate_source': 'validation-only per-run checkpoint selection'})
            validation_history.extend({**row, 'run_complete': True}
                                      for row in report.get('all_validation_checkpoints', []))
            architecture_attempts += int(report.get('attempted_runs', len(run_rows)))
        candidates.extend(architecture_run_rows)
        completed_by_architecture[architecture] = len(architecture_run_rows)
        attempts_by_architecture[architecture] = architecture_attempts

    if set(completed_by_architecture) != set(ARCHITECTURES):
        raise ValueError(f"missing architecture reports; complete={completed_by_architecture}")
    if any(value > 3 for value in attempts_by_architecture.values()):
        raise ValueError(f'preregistered maximum of three runs exceeded: {attempts_by_architecture}')
    if any(value < 1 for value in completed_by_architecture.values()):
        raise ValueError(f'each architecture needs at least one complete fixed-budget run: {completed_by_architecture}')

    selected = min(candidates, key=lambda row: _selection_key(row['validation']))
    return {
        'study': 'Stage 4 train/validation architecture selection; control/final CNN outcomes remain locked',
        'architectures': list(ARCHITECTURES),
        'max_runs_per_architecture': 3,
        'attempts_by_architecture': attempts_by_architecture,
        'completed_fixed_budget_runs_by_architecture': completed_by_architecture,
        'completed_environment_transitions': sum(completed_by_architecture.values()) * TOTAL_TRANSITIONS_PER_RUN,
        'incomplete_attempts': incomplete,
        'incomplete_environment_transitions': sum(
            max(item['completed_updates'], default=0) * 64 * 139 for item in incomplete),
        'validation_checkpoints_considered': len(validation_history),
        'validation_checkpoint_history': validation_history,
        'cnn_control_final_outcomes_evaluated': False,
        'candidate_rows': candidates,
        'selected_validation_candidate': selected,
        'status': 'VALIDATION_SELECTED_CONTROL_AND_FINAL_CNN_OUTCOMES_NOT_EVALUATED',
        'next_required_action': 'Stop; request explicit authorization before opening CNN control/final outcomes.',
    }


def main():
    parser = argparse.ArgumentParser(description='Collect validation-only residual candidate checkpoints')
    parser.add_argument('--channel-dir', default=DEFAULT_CHANNEL_DIR)
    parser.add_argument('--shared-mlp-report', action='append')
    parser.add_argument('--light-cnn-report', action='append')
    parser.add_argument('--output', default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = collect_reports(args.channel_dir, {
        'shared_mlp': args.shared_mlp_report or [DEFAULT_REPORTS['shared_mlp']],
        'light_residual_cnn': args.light_cnn_report or [DEFAULT_REPORTS['light_residual_cnn']],
    })
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    selected = result['selected_validation_candidate']
    print(f"selected={selected['architecture']} seed={selected['seed']} update={selected['updates']} "
          f"validation_h1={selected['validation']['control_point_noninferior']} "
          f"validation_gap={selected['validation']['median_gap_closure']}; "
          f"CNN control/final evaluated={result['cnn_control_final_outcomes_evaluated']}")
    print(f"saved: {args.output}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())